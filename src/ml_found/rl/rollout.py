import math
from typing import Any, Iterator, Optional

import numpy as np
import torch
from torch import nn

from ml_found.experiment.seed import (
    decode_state, encode_state, get_rng_state, set_rng_state
)
from ml_found.rl.buffer import ExperienceBuffer
from ml_found.rl.trajectory import (
    DEFAULT_MAX_ROWS, Trajectory, check_max_rows, env_id
)
from ml_found.training.finetune import (
    ACTION_CENTER, ACTION_SCALE, action_range_keys
)

# 環境の乱数を作り直すときに使える NumPy の乱数生成器の種類
BIT_GENERATORS = {
    "MT19937": np.random.MT19937, "PCG64": np.random.PCG64,
    "PCG64DXSM": np.random.PCG64DXSM, "Philox": np.random.Philox,
    "SFC64": np.random.SFC64
}

# 観測と報酬の正規化の Wrapper (NormalizeObservation, NormalizeReward) が
# 持つ, エピソードを越えて続く統計の属性
RUNNING_STATS = ("obs_rms", "return_rms")

# 状態を持つが戻せない Gymnasium の Wrapper と, 戻せない状態
UNSAVED_WRAPPERS = {
    "RecordEpisodeStatistics": (
        "エピソードの統計 (info の episode と数。学習には使わない)"
    )
}

# 連続の行動の方策の対数の標準偏差の範囲 (発散して inf や nan にしないため.
# 標準偏差に掛ける action_scale がある場合は, 掛ける前の値の範囲)
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0

# 学習が進みやすい, 始めの標準偏差に対する行動の範囲の半分の幅の倍率. 倍率が
# MIN_REACH より小さいと試した行動のほとんどが範囲の端になり, MAX_REACH より
# 大きいと範囲の一部しか試さない
MIN_REACH = 1.0
MAX_REACH = 10.0

# 始めの平均が, 標準偏差の何倍より範囲から離れていると, 試した行動がほとんど
# 範囲に入らないか
MAX_AWAY = 3.0


class Exploration:
    def __init__(self, temperature: float = 1.0, epsilon: float = 0.0):
        # 値の範囲の確認
        if not temperature > 0.0:
            raise ValueError(
                f"temperature は 0 より大きくしてください: {temperature}"
            )
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon は 0 以上 1 以下にしてください: {epsilon}")

        # 方策の分布の温度と, 一様に選ぶ割合を保存
        self.temperature = temperature
        self.epsilon = epsilon

    def __repr__(self) -> str:
        """
        設定を文字にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            温度と一様に選ぶ割合
        """
        # ログに残す形
        text = (
            f"Exploration(temperature={self.temperature}, "
            f"epsilon={self.epsilon})"
        )

        return text


def behavior_probs(
    logits: torch.Tensor, exploration: Exploration
) -> torch.Tensor:
    """
    探索の設定を入れた, 行動を選ぶ確率を求める関数

    Parameters
    ----------
    logits: torch.Tensor
        方策のモデルの出力 (行動ごとのスコア. 最後の次元が行動)
    exploration: Exploration
        探索の設定

    Returns
    ----------
    probs: torch.Tensor
        温度で割った softmax と一様な分布を epsilon で混ぜた確率
    """
    # 温度で割った分布と一様な分布の混合
    softmax = nn.Softmax(dim=-1)
    probs = softmax(logits / exploration.temperature)
    n_actions = logits.shape[-1]
    probs = (1.0 - exploration.epsilon) * probs + (
        exploration.epsilon / n_actions
    )

    return probs


def model_scores(model: nn.Module, observation: Any) -> torch.Tensor:
    """
    推論モードのモデルで, 1 件の観測の出力を勾配なしで求める関数

    Parameters
    ----------
    model: nn.Module
        方策のモデル
    observation: Any
        環境の観測

    Returns
    ----------
    output: torch.Tensor
        1 件分の出力 (discrete なら行動ごとのスコア, box なら行動の平均)
    """
    # モデルと同じデバイスで, 推論モードにして勾配を記録せずに計算
    # (1 件の観測の BatchNorm と, Dropout の違いで確率がずれるのを避ける
    # ため. 元のモードに復帰)
    device = model_device(model)
    obs = torch.as_tensor(
        np.asarray(observation, dtype=np.float32), device=device
    )
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(obs.unsqueeze(0))[0]
    finally:
        model.train(training)

    return output


def gaussian_std(model: nn.Module, size: int) -> torch.Tensor:
    """
    連続の行動の方策の標準偏差を, モデルの log_std から求める関数

    行動の範囲が -1 から 1 でない環境では, モデルが平均を元の単位の範囲に
    広げて返し, 範囲の半分の幅を action_scale に, 真ん中を action_center に
    持つと, 標準偏差も同じ幅に広がる (真ん中は計算には使わず, 範囲の違うモデル
    の重みを読んだことを見つけるために持つ). 行動は元の単位のままなので, 環境
    と, 書き出した方策を読む側は変えずに使える

    Parameters
    ----------
    model: nn.Module
        log_std (行動の要素ごとか 1 つの対数の標準偏差) を持つモデル.
        action_scale (要素ごとか 1 つの, 標準偏差に掛ける幅のバッファ) が
        あれば掛ける
    size: int
        行動の要素の数

    Returns
    ----------
    std: torch.Tensor
        要素が size 個の, 行動と同じ単位の標準偏差 (log_std の値は
        LOG_STD_MIN 以上 LOG_STD_MAX 以下に制限し, 勾配は制限せずに通す)
    """
    # log_std の無いモデルと, 要素の数が合わない log_std はエラー
    if not isinstance(getattr(model, "log_std", None), torch.Tensor):
        raise ValueError(
            "連続の行動 (Box) の方策のモデルは、正規分布の対数の標準偏差 "
            "log_std (nn.Parameter) を持ってください。"
        )
    log_std = model.log_std.reshape(-1)
    if log_std.numel() not in (1, size):
        raise ValueError(
            f"log_std の要素の数 {log_std.numel()} は 1 か行動の要素の数 "
            f"{size} にしてください。"
        )

    # 発散して標準偏差が 0 か無限大にならないように, 値は決めた範囲に制限
    # 勾配はそのまま通し (範囲の外に出た log_std も更新で戻れるように).
    # 値は 0 の差だけを足すので, 大きな値や無限大でも桁落ちと nan は無し
    clamped = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
    log_std = clamped.detach() + (
        log_std - log_std.detach()
    ).nan_to_num(0.0)
    std = log_std.exp().expand(size)

    # 平均を行動の範囲に広げて返すモデルは, 標準偏差も同じ幅に拡大
    scale = getattr(model, ACTION_SCALE, None)
    if scale is not None:
        scale = scale.reshape(-1)
        if scale.numel() not in (1, size):
            raise ValueError(
                f"action_scale の要素の数は、1 か行動の要素の数 {size} にしてく"
                f"ださい (今は {scale.numel()})。"
            )
        std = std * scale.to(std)

    return std


def select_action(
    model: nn.Module, observation: Any, exploration: Exploration,
    greedy: bool
) -> tuple[int, float]:
    """
    観測から番号で選ぶ行動を 1 つ選ぶ関数

    Parameters
    ----------
    model: nn.Module
        観測を受け取り, 行動ごとのスコアを返すモデル
    observation: Any
        環境の観測
    exploration: Exploration
        探索の設定 (greedy の場合は使わない)
    greedy: bool
        最もスコアの高い行動を選ぶ場合は True (評価のエピソード)

    Returns
    ----------
    action: int
        選んだ行動の番号 (0 から)
    prob: float
        その行動を選んだ確率 (greedy の場合は 1)
    """
    # 評価は最良の行動, 学習は探索を入れた分布から選択
    logits = model_scores(model, observation)
    if greedy:
        action = int(logits.argmax().item())
        prob = 1.0
        return action, prob
    probs = behavior_probs(logits.float(), exploration)
    action = int(torch.multinomial(probs, 1).item())
    prob = float(probs[action].item())

    return action, prob


def select_box_action(
    model: nn.Module, observation: Any, exploration: Exploration,
    greedy: bool
) -> tuple[np.ndarray, float]:
    """
    観測から連続の行動を, 正規分布の方策で 1 つ選ぶ関数

    Parameters
    ----------
    model: nn.Module
        観測を受け取り行動の平均を返し, log_std を持つモデル
    observation: Any
        環境の観測
    exploration: Exploration
        探索の設定 (温度を標準偏差に掛ける. greedy の場合は使わない)
    greedy: bool
        平均の行動を選ぶ場合は True (評価のエピソード)

    Returns
    ----------
    action: np.ndarray
        選んだ行動 (平らな float32. 空間の範囲で clip する前の値)
    log_prob: float
        その行動を選んだ確率密度の対数 (greedy の場合は 0)
    """
    # 評価は平均の行動, 学習は温度を掛けた標準偏差の正規分布から選択
    mean = model_scores(model, observation).float().reshape(-1)
    if greedy:
        action = mean.cpu().numpy().astype(np.float32)
        log_prob = 0.0
        return action, log_prob
    with torch.no_grad():
        std = gaussian_std(model, mean.numel()).to(mean) * (
            exploration.temperature
        )
        distribution = torch.distributions.Normal(mean, std)
        sample = distribution.sample()
        log_prob = float(distribution.log_prob(sample).sum().item())
    action = sample.cpu().numpy().astype(np.float32)

    return action, log_prob


def to_env_action(action: Any, space: Any) -> Any:
    """
    選んだ行動を, 環境に渡す形にする関数

    Parameters
    ----------
    action: Any
        選んだ行動 (番号か, 平らな連続の行動)
    space: Any
        行動の空間 (box の場合は low, high, shape を持つ)

    Returns
    ----------
    env_action: Any
        番号はそのまま, 連続の行動は空間の範囲で clip して形を戻した値
    """
    # 番号で選ぶ行動はそのまま
    if isinstance(action, (int, np.integer)):
        env_action = action
        return env_action

    # 要素の数の確認と, 空間の範囲 (書き出しの守りの範囲の外側) での clip
    low = np.asarray(space.low, dtype=np.float64).reshape(-1)
    high = np.asarray(space.high, dtype=np.float64).reshape(-1)
    if np.size(action) != low.size:
        raise ValueError(
            f"モデルの出力の要素数 {np.size(action)} が行動の要素数 "
            f"{low.size} と違います。"
        )
    clipped = np.clip(np.asarray(action, dtype=np.float64), low, high)
    env_action = clipped.astype(np.float32).reshape(tuple(space.shape))

    return env_action


def model_device(model: nn.Module) -> torch.device:
    """
    モデルのパラメータがあるデバイスを返す関数

    Parameters
    ----------
    model: nn.Module
        方策のモデル

    Returns
    ----------
    device: torch.device
        最初のパラメータのデバイス, パラメータが無い場合は cpu
    """
    # パラメータの無いモデルは cpu で計算
    parameter = next(model.parameters(), None)
    device = (
        parameter.device if parameter is not None else torch.device("cpu")
    )

    return device


def is_violation(info: Any, safety_key: Optional[str]) -> bool:
    """
    環境の info から安全の違反を読み取る関数

    Parameters
    ----------
    info: Any
        環境の step が返した info
    safety_key: Optional[str]
        違反を表す info のキー, None の場合は数えない

    Returns
    ----------
    violated: bool
        値が 0 より大きい (True を含む) 場合は True
    """
    # キーが無い場合と数えない設定は違反なし
    if safety_key is None or not isinstance(info, dict):
        violated = False
        return violated
    value = info.get(safety_key, 0)
    violated = bool(np.any(np.asarray(value, dtype=np.float64) > 0))

    return violated


def run_episode(
    env: Any, model: nn.Module, buffer: ExperienceBuffer,
    exploration: Exploration, greedy: bool, seed: Optional[int],
    max_steps: Optional[int], safety_key: Optional[str],
    success_key: Optional[str], kind: str = "discrete",
    trajectory: Optional[Trajectory] = None, episode: int = 0
) -> dict[str, Any]:
    """
    Gymnasium の形の環境で 1 エピソードを動かし, 経験を貯める関数

    Parameters
    ----------
    env: Any
        reset(seed=...) が (観測, info) を, step(行動) が (観測, 報酬,
        終了, 打ち切り, info) を返す環境
    model: nn.Module
        方策のモデル
    buffer: ExperienceBuffer
        経験を貯める入れ物
    exploration: Exploration
        探索の設定
    greedy: bool
        最もスコアの高い行動を選ぶ場合は True
    seed: Optional[int]
        reset に渡す乱数の種, None の場合は環境の乱数の続き
    max_steps: Optional[int]
        1 エピソードの歩数の上限, None の場合は環境に任せる
    safety_key: Optional[str]
        安全の違反を表す info のキー
    success_key: Optional[str]
        成功を表す info のキー (最後の歩の値を読む)
    kind: str = "discrete"
        行動の空間の種類 (discrete か box)
    trajectory: Optional[Trajectory] = None
        1 歩ごとの観測, 環境に渡した行動, 報酬, 終わったかを記録する軌跡,
        None の場合は記録しない
    episode: int = 0
        軌跡に書くエピソードの番号

    Returns
    ----------
    stats: dict[str, Any]
        エピソードの報酬の和, 歩数, 安全の違反の数, 成功
    """
    # 環境の初期化と, 終了か打ち切りまでの行動の選択
    observation, info = env.reset(seed=seed)
    if trajectory is not None:
        trajectory.start_episode(episode, seed)
    steps = 0
    done = False
    ended = False
    while not done:
        # 連続の行動は clip する前の値を記録 (選んだ確率密度と合わせるため)
        if kind == "box":
            action, log_prob = select_box_action(
                model, observation, exploration, greedy
            )
        else:
            action, prob = select_action(
                model, observation, exploration, greedy
            )
            log_prob = None
        env_action = to_env_action(action, env.action_space)
        next_observation, reward, terminated, truncated, info = env.step(
            env_action
        )
        if kind == "box":
            buffer.add(
                observation, action, float(reward),
                violation=is_violation(info, safety_key),
                behavior_log_prob=log_prob
            )
        else:
            buffer.add(
                observation, action, float(reward), prob,
                is_violation(info, safety_key)
            )
        steps += 1
        ended = bool(terminated)
        limited = max_steps is not None and steps >= max_steps
        done = ended or bool(truncated) or limited

        # 軌跡には行動の前の観測と, 環境に渡した (clip した) 行動を記録.
        # 歩数の上限で切った歩も打ち切り
        if trajectory is not None:
            trajectory.add(
                observation, env_action, float(reward), ended,
                bool(truncated) or (limited and not ended)
            )
        observation = next_observation

    # 成功を知らせるキーがある場合だけ, 最後の歩の値を成功として記録
    success = None
    if success_key is not None and isinstance(info, dict):
        if success_key in info:
            success = bool(info[success_key])
    # 打ち切りの後の価値を見積もれるように, 終了かと最後の観測も記録
    stats = buffer.end_episode(success, ended, observation)
    if trajectory is not None:
        trajectory.end_episode()

    return stats


def action_kind(env: Any) -> str:
    """
    環境の行動の空間が, 番号で選ぶ形 (Discrete) か連続 (Box) かを返す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境

    Returns
    ----------
    kind: str
        discrete か box (行動の空間を持たない環境は discrete)
    """
    # 行動の空間が無い場合は番号で選ぶ形
    space = getattr(env, "action_space", None)
    if space is None:
        kind = "discrete"
        return kind

    # 0 から始まる Discrete (MultiBinary なども n を持つので, 形が () で
    # あることも確認)
    shape = tuple(getattr(space, "shape", ()) or ())
    if isinstance(getattr(space, "n", None), (int, np.integer)):
        if shape != ():
            raise ValueError(
                "強化学習の補助は、行動を番号で選ぶ環境 (Discrete) か連続の"
                f"行動の環境 (Box) だけに対応します: {space!r}"
            )
        if int(getattr(space, "start", 0)) != 0:
            raise ValueError(
                "強化学習の補助は、行動の番号が 0 から始まる環境だけに"
                f"対応します: {space!r}"
            )
        kind = "discrete"
        return kind

    # 下限と上限と形を持つ Box (形が () の Box は未対応)
    if not (hasattr(space, "low") and hasattr(space, "high")):
        raise ValueError(
            "強化学習の補助は、行動を番号で選ぶ環境 (Discrete) か連続の"
            f"行動の環境 (Box) だけに対応します: {space!r}"
        )
    if not shape:
        raise ValueError(
            "形が () の Box の行動は未対応です。形を (1,) にしてください: "
            f"{space!r}"
        )
    kind = "box"

    return kind


def check_box_model(model: nn.Module, exploration: Exploration) -> None:
    """
    連続の行動の学習に使うモデルと探索の設定を確かめる関数

    Parameters
    ----------
    model: nn.Module
        方策のモデル
    exploration: Exploration
        探索の設定

    Returns
    ----------
    None
    """
    # 標準偏差は学習するモデルの log_std, 一様に選ぶ割合は番号で選ぶ行動だけ
    if not isinstance(getattr(model, "log_std", None), nn.Parameter):
        raise ValueError(
            "連続の行動 (Box) の方策のモデルは、正規分布の対数の標準偏差 "
            "log_std を nn.Parameter で持ってください。"
        )
    if exploration.epsilon > 0.0:
        raise ValueError(
            "連続の行動 (Box) では epsilon は使えません (探索は temperature "
            f"で標準偏差を広げます): {exploration.epsilon}"
        )

    # 行動を広げる幅と真ん中は, 学習では動かない数. 重みのファイルに残す
    # (範囲の違うモデルの重みを読んだことを, 読むときに見つけるため)
    scale = getattr(model, ACTION_SCALE, None)
    if scale is None:
        return
    if not isinstance(scale, torch.Tensor) or not bool(
        (torch.isfinite(scale) & (scale > 0.0)).all()
    ):
        raise ValueError(
            f"{ACTION_SCALE} は、行動の要素ごとの範囲の半分の幅 (0 より大きい"
            f"有限の数) のテンソルにしてください: {scale!r}"
        )
    keys, state = action_range_keys(model), model.state_dict()
    if keys is None or isinstance(scale, nn.Parameter) or not (
        keys[0] in state
    ):
        raise ValueError(
            f"{ACTION_SCALE} は、学習では変わらず、重みのファイルに残る値にして"
            "ください (nn.Parameter ではなく、state_dict に入るバッファ)。"
        )
    if keys[1] not in state or not bool(torch.isfinite(state[keys[1]]).all()):
        raise ValueError(
            f"{ACTION_SCALE} と同じモジュールに、行動の範囲の真ん中 (有限の数) を "
            f"{ACTION_CENTER} という名前で持たせてください (state_dict に入る"
            "バッファ。違う範囲で学習した重みを読んだことを見つけるために使いま"
            "す)。"
        )


def range_messages(
    model: nn.Module, env: Any, exploration: Exploration
) -> list[str]:
    """
    学習を始める前の方策が, 環境の行動の範囲に合っているかを調べる関数

    合っていないと, エラーにならずに報酬が上がらないため. 調べるだけなので,
    始めの行動を計算できないときは何も返さず, 乱数の状態も元に戻す

    Parameters
    ----------
    model: nn.Module
        連続の行動の方策のモデル
    env: Any
        Gymnasium の形の環境
    exploration: Exploration
        探索の設定

    Returns
    ----------
    messages: list[str]
        合っていない要素と, 直し方の文 (合っていれば空)
    """
    # 観測が数の配列の環境だけ, 値が全て 0 の観測で始めの行動を計算 (環境の
    # 乱数を進めないように, 環境は動かさない). 環境に書いた観測の形が実際と違
    # う場合や, 全て 0 の観測だけ計算できないモデルは, 学習は進むので止めない
    shape = getattr(getattr(env, "observation_space", None), "shape", None)
    if shape is None:
        return []
    state = get_rng_state()
    try:
        mean = model_scores(model, np.zeros(shape)).reshape(-1).cpu().numpy()
    except Exception:
        return []
    finally:
        set_rng_state(state)
    low, high = action_ends(env.action_space)
    if mean.size != low.size:
        return []
    with torch.no_grad():
        std = gaussian_std(model, low.size).cpu().numpy() * (
            exploration.temperature
        )

    # 範囲の半分の幅が標準偏差の何倍かと, 平均が範囲の外に大きく離れているか
    # の確認. 幅は両側に端がある要素だけで比べ, 上と下の端が同じ要素は, どの
    # 行動を選んでも変わらないので調べない. 範囲に広げるモデルの始めの倍率は
    # ちょうど 1 なので, 計算の誤差は見逃す
    reach = (high - low) / 2
    closed = np.isfinite(reach) & (reach > 0)
    small = closed & (reach > MAX_REACH * std)
    large = closed & (reach < MIN_REACH * std * (1 - 1e-3))
    away = (high > low) & (
        np.maximum(low - mean, mean - high) > MAX_AWAY * std
    )
    wrong = np.flatnonzero(small | large | away)
    if not wrong.size:
        return []

    # 要素は多くても 3 つまで並べる
    shown = []
    for index in wrong[:3]:
        span = span_text(low[index], high[index])
        faults = [
            f"標準偏差 {std[index]:.3g} が範囲 {span}に対して{size}すぎる"
            for size, found in (("小さ", small), ("大き", large))
            if found[index]
        ]
        if away[index]:
            faults.append(f"平均 {mean[index]:.3g} が範囲 {span}から離れすぎて"
                          "いる")
        shown.append(f"要素 {index} は{'、'.join(faults)}")
    rest = f"、ほか {wrong.size - 3} 個" if wrong.size > 3 else ""
    scale = getattr(model, ACTION_SCALE, None)
    if scale is None:
        advice = widen_advice(bool(closed.all()))
    else:
        # 広げる幅が範囲と合っていれば, 直すのは広げる前の標準偏差
        fits = np.isclose(
            scale.detach().cpu().double().expand(low.size).numpy(), reach,
            rtol=0.01
        )
        advice = scaled_advice(
            bool(((small | large) & ~fits).any()),
            bool(((small | large) & fits).any()), bool(away.any())
        )
    messages = [
        "学習を始める前の方策が選ぶ行動が、環境の行動の範囲に合っていません "
        f"({'、'.join(shown)}{rest}。要素の番号は 0 から)。このままでは報酬が上"
        f"がらないことがあります。{advice}"
    ]

    return messages


def action_ends(space: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    行動の空間の下と上の端を, 1 列に並べて返す関数

    Parameters
    ----------
    space: Any
        連続の行動の空間 (Box)

    Returns
    ----------
    low: np.ndarray
        下の端. 端の無い要素と, 端の代わりに float32 の最大の値を書いた要素は
        -inf
    high: np.ndarray
        上の端 (端の無い要素は inf)
    """
    low, high = (
        np.asarray(end, dtype=np.float64).reshape(-1)
        for end in (space.low, space.high)
    )
    most = float(np.finfo(np.float32).max)
    low = np.where(low <= -most, -np.inf, low)
    high = np.where(high >= most, np.inf, high)

    return low, high


def span_text(low: float, high: float) -> str:
    """
    行動の 1 つの要素の範囲を, 画面に出す文にする関数

    Parameters
    ----------
    low: float
        下の端 (無ければ -inf)
    high: float
        上の端 (無ければ inf)

    Returns
    ----------
    text: str
        範囲と, 後に続く文との間の空白
    """
    if np.isinf(high):
        text = f"({low:g} 以上) "
    elif np.isinf(low):
        text = f"({high:g} 以下) "
    else:
        text = f"{low:g}〜{high:g} "

    return text


def widen_advice(closed: bool) -> str:
    """
    行動を範囲に広げていないモデルの, 直し方の文を返す関数

    Parameters
    ----------
    closed: bool
        全ての要素の範囲に, 違う値の下と上の端があるか

    Returns
    ----------
    advice: str
        画面に出す文
    """
    advice = (
        "モデルの最後で、平均に範囲の半分の幅を掛けて範囲の真ん中を足し、半分の"
        f"幅を {ACTION_SCALE}、真ん中を {ACTION_CENTER} という名前のバッファに"
        "入れてください。"
    )
    if not closed:
        advice += (
            "どちらかの端が無い要素と、上と下の端が同じ要素は、"
            f"{ACTION_SCALE} を 1、{ACTION_CENTER} を範囲の中の値にしてくださ"
            "い。"
        )

    return advice


def scaled_advice(scale: bool, std: bool, center: bool) -> str:
    """
    行動を範囲に広げるモデルの, 直し方の文を返す関数

    Parameters
    ----------
    scale: bool
        広げる幅が範囲と合わない要素があるか
    std: bool
        広げる前の標準偏差が合わない要素があるか
    center: bool
        平均が範囲から離れた要素があるか

    Returns
    ----------
    advice: str
        画面に出す文
    """
    advices = []
    if scale:
        advices.append(
            f"モデルの {ACTION_SCALE} を、範囲の半分の幅にしてください。"
        )
    if std:
        advices.append(
            f"{ACTION_SCALE} は範囲に合っているので、log_std の初期値か、探索の "
            f"temperature を変えてください (log_std が 0 で temperature が 1 な"
            "ら合います)。"
        )
    if center:
        advices.append(
            f"{ACTION_CENTER} が範囲の真ん中になっていて、モデルが返す平均に足し"
            "ているかを確認してください。"
        )
    advice = "".join(advices)

    return advice


def check_count(name: str, value: Any, optional: bool = False) -> None:
    """
    回数の引数が 1 以上の整数 (真偽値を除く) であることを確かめる関数

    Parameters
    ----------
    name: str
        引数の名前
    value: Any
        引数の値
    optional: bool = False
        None を許す場合は True

    Returns
    ----------
    None
    """
    # bool は int の子なので除外
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} は 1 以上の整数にしてください: {value!r}")


def env_rng(env: Any) -> Optional[np.random.Generator]:
    """
    環境の乱数生成器 (Gymnasium の np_random) を取り出す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境 (Wrapper の場合は中の環境の乱数)

    Returns
    ----------
    rng: Optional[np.random.Generator]
        環境の乱数生成器, 持たない場合は None
    """
    # Wrapper も中の環境も同じ乱数を使うので, 中の環境から取得
    unwrapped = getattr(env, "unwrapped", env)
    rng = getattr(unwrapped, "np_random", None)
    if not isinstance(rng, np.random.Generator):
        rng = None

    return rng


def set_env_rng(env: Any, state: dict) -> None:
    """
    環境の乱数生成器を, 保存した状態に戻す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境
    state: dict
        乱数生成器の bit_generator.state

    Returns
    ----------
    None
    """
    # 同じ種類の生成器ならその場で戻し, 違えば同じ種類で作り直して置き換え
    rng = env_rng(env)
    if rng is not None and (
        rng.bit_generator.state.get("bit_generator")
        == state.get("bit_generator")
    ):
        rng.bit_generator.state = state
        return
    bit_generator = BIT_GENERATORS.get(str(state.get("bit_generator")))
    if bit_generator is None or rng is None:
        raise ValueError(
            "環境の乱数 (np_random) を戻せません。再開元と同じ環境にして"
            "ください。"
        )
    generator = bit_generator()
    generator.state = state
    getattr(env, "unwrapped", env).np_random = np.random.Generator(generator)


def env_layers(env: Any) -> list[Any]:
    """
    Wrapper を外側から .env で辿り, 中の環境までの層を並べる関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境

    Returns
    ----------
    layers: list[Any]
        外側から順の層 (最後は unwrapped. 同じものは 1 回だけ)
    """
    # .env を辿り, 最後に unwrapped (辿れなかった場合) を追加
    layers: list[Any] = []
    current = env
    while current is not None and all(
        current is not layer for layer in layers
    ):
        layers.append(current)
        current = vars_of(current).get("env")
    unwrapped = getattr(env, "unwrapped", env)
    if all(unwrapped is not layer for layer in layers):
        layers.append(unwrapped)

    return layers


def vars_of(value: Any) -> dict:
    """
    オブジェクトが自分で持つ属性の辞書を返す関数

    古い Gymnasium の Wrapper は属性を中の環境から転送するので, 転送で
    中の層の属性を外の層のものと取り違えないように, 自分の属性だけを見る

    Parameters
    ----------
    value: Any
        オブジェクト

    Returns
    ----------
    attributes: dict
        __dict__ の中身, 持たない場合は空
    """
    # __dict__ を持たないもの (__slots__ など) は空
    attributes = getattr(value, "__dict__", None)
    if not isinstance(attributes, dict):
        attributes = {}

    return attributes


def has_state_hooks(layer: Any) -> bool:
    """
    層が状態を保存して戻す入口 (state_dict と load_state_dict) を持つかを
    判定する関数

    Parameters
    ----------
    layer: Any
        環境の層

    Returns
    ----------
    stateful: bool
        クラスか自分の属性に両方のメソッドを持つ場合は True
    """
    # 古い Gymnasium の転送で中の層のメソッドを拾わないように,
    # クラスと自分の属性だけを確認
    stateful = all(
        callable(vars_of(layer).get(name, getattr(type(layer), name, None)))
        for name in ("state_dict", "load_state_dict")
    )

    return stateful


def running_stats(layer: Any) -> Optional[dict]:
    """
    観測や報酬の正規化の Wrapper (NormalizeObservation など) が持つ統計を
    写す関数

    Parameters
    ----------
    layer: Any
        環境の層

    Returns
    ----------
    state: Optional[dict]
        RUNNING_STATS の属性ごとの mean, var, count と, 報酬の割引の和
        (discounted_reward), 統計を持たない層は None
    """
    # mean, var, count を持つ統計だけを写す
    attributes = vars_of(layer)
    state: dict[str, Any] = {}
    for name in RUNNING_STATS:
        rms = attributes.get(name)
        if all(hasattr(rms, key) for key in ("mean", "var", "count")):
            state[name] = {
                "mean": np.array(rms.mean, copy=True),
                "var": np.array(rms.var, copy=True),
                "count": float(rms.count)
            }

    # 報酬の正規化は, エピソードを越えて続く割引の和も持つ
    discounted = attributes.get("discounted_reward")
    if state and isinstance(discounted, np.ndarray):
        state["discounted_reward"] = discounted.copy()
    if not state:
        state = None

    return state


def load_running_stats(layer: Any, state: dict) -> None:
    """
    running_stats で写した統計を層に戻す関数

    Parameters
    ----------
    layer: Any
        環境の層
    state: dict
        running_stats の値

    Returns
    ----------
    None
    """
    # 統計の値と, 報酬の割引の和の復元
    attributes = vars_of(layer)
    for name in RUNNING_STATS:
        if name in state and name in attributes:
            rms = attributes[name]
            rms.mean = np.array(state[name]["mean"], copy=True)
            rms.var = np.array(state[name]["var"], copy=True)
            rms.count = float(state[name]["count"])
    if "discounted_reward" in state:
        layer.discounted_reward = np.array(
            state["discounted_reward"], copy=True
        )


def stateful_layers(env: Any) -> dict[int, tuple[Any, str]]:
    """
    状態を保存できる層を, 外側からの深さごとに返す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境

    Returns
    ----------
    layers: dict[int, tuple[Any, str]]
        深さごとの層と種類 (state_dict を持つ層は state_dict, 正規化の
        統計を持つ層は running_stats)
    """
    # 自分の入口を持つ層を優先し, 無ければ正規化の統計を持つ層
    layers = {}
    for depth, layer in enumerate(env_layers(env)):
        if has_state_hooks(layer):
            layers[depth] = (layer, "state_dict")
        elif running_stats(layer) is not None:
            layers[depth] = (layer, "running_stats")

    return layers


def save_env_state(env: Any) -> list[dict]:
    """
    環境の層が持つエピソードを越えて続く状態を, チェックポイントに保存できる
    形で返す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境

    Returns
    ----------
    states: list[dict]
        状態を持つ層ごとの深さ (外側から 0), クラスの名前, 種類, 状態
        (NumPy の配列は保存できる形), 無い場合は空
    """
    # 層ごとに状態を取り出し, 保存できない型はエラー
    states = []
    for depth, (layer, kind) in stateful_layers(env).items():
        value = (
            layer.state_dict() if kind == "state_dict"
            else running_stats(layer)
        )
        states.append({
            "depth": depth, "name": type(layer).__name__, "kind": kind,
            "state": encode_state(
                value, f"env[{depth}] ({type(layer).__name__})",
                "環境の状態"
            )
        })

    return states


def load_env_state(env: Any, states: Optional[list]) -> list[str]:
    """
    save_env_state で保存した状態を, 環境の層に戻す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境
    states: Optional[list]
        save_env_state の値, 保存しなかった場合は None

    Returns
    ----------
    messages: list[str]
        戻せなかった状態についての警告の文
    """
    # 深さとクラスの名前と種類が同じ層にだけ復元
    current = stateful_layers(env)
    saved = {entry["depth"]: entry for entry in states or []}
    messages = []
    for depth in sorted(set(current) | set(saved)):
        layer, kind = current.get(depth, (None, None))
        entry = saved.get(depth)
        name = type(layer).__name__ if layer is not None else None
        matched = entry is not None and (
            (entry["name"], entry["kind"]) == (name, kind)
        )
        if matched:
            value = decode_state(entry["state"])
            if kind == "state_dict":
                layer.load_state_dict(value)
            else:
                load_running_stats(layer, value)
            continue

        # 片方にしか無い (か, 層が違う) 状態の通知
        if layer is not None:
            messages.append(
                f"再開元に環境の {name} の状態が無いので、その状態は戻しません。"
            )
        if entry is not None:
            messages.append(
                f"再開元の環境の {entry['name']} の状態を受け取る層が無いので"
                "戻せません。再開元と同じ Wrapper で包んでください。"
            )

    # 状態を持つのに戻せない Wrapper
    for layer in env_layers(env):
        reason = UNSAVED_WRAPPERS.get(type(layer).__name__)
        if reason is not None:
            messages.append(
                f"{type(layer).__name__} の{reason}は戻せません。"
            )

    return messages


def runs_together(env: Any) -> bool:
    """
    複数のエピソードを同時に進められる環境かを返す関数

    Parameters
    ----------
    env: Any
        Gymnasium の形の環境

    Returns
    ----------
    together: bool
        クラスが run_episodes を持つ (式で書いた環境) なら True. Wrapper で包む
        と, Wrapper の変換を通すために 1 つずつ進める
    """
    together = callable(getattr(type(env), "run_episodes", None))

    return together


class RolloutLoader:
    def __init__(
        self, env: Any, model: nn.Module, episodes: Optional[int] = None,
        steps: Optional[int] = None, batch_episodes: int = 1,
        gamma: float = 0.99, exploration: Optional[Exploration] = None,
        seed: Optional[int] = None, max_episode_steps: Optional[int] = None,
        safety_key: Optional[str] = "cost",
        success_key: Optional[str] = None
    ):
        # エポックの長さはエピソードの数か歩数のどちらか一方
        if (episodes is None) == (steps is None):
            raise ValueError("episodes と steps のどちらか一方を指定してください。")
        check_count("episodes", episodes, optional=True)
        check_count("steps", steps, optional=True)
        check_count("batch_episodes", batch_episodes)
        check_count("max_episode_steps", max_episode_steps, optional=True)
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or (
            not 0.0 <= gamma <= 1.0
        ):
            raise ValueError(f"gamma は 0 以上 1 以下にしてください: {gamma!r}")
        self.kind = action_kind(env)
        if self.kind == "box":
            check_box_model(model, exploration or Exploration())

        # 環境, モデル, エポックの長さ, まとめるエピソードの数を保存
        self.env = env
        self.model = model
        self.episodes = episodes
        self.steps = steps
        self.batch_episodes = batch_episodes

        # 割引率, 探索の設定, 乱数の種, 歩数の上限, info のキーを保存
        self.gamma = gamma
        self.exploration = exploration or Exploration()
        self.seed = seed
        self.max_episode_steps = max_episode_steps
        self.safety_key = safety_key
        self.success_key = success_key

        # 最初の reset だけ種を渡すための目印
        self.seeded = False

    def __len__(self) -> int:
        """
        1 エポックのバッチの数を返す関数 (エピソードの数で決める場合だけ)

        Parameters
        ----------
        None

        Returns
        ----------
        n_batches: int
            1 エポックのバッチの数
        """
        # 歩数で決める場合はエピソードの長さで変わるのでエラー
        if self.episodes is None:
            raise TypeError("steps で決めた RolloutLoader の長さは分かりません。")
        n_batches = math.ceil(self.episodes / self.batch_episodes)

        return n_batches

    def next_seed(self) -> Optional[int]:
        """
        次の reset に渡す乱数の種を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        seed: Optional[int]
            最初の reset だけ種, その後は None (環境の乱数の続き)
        """
        # 最初だけ種を渡して, 後は環境の乱数を続けて使用
        seed = None if self.seeded else self.seed
        self.seeded = True

        return seed

    def start_messages(self) -> list[str]:
        """
        始めから学習するときに, 学習が進まないおそれを知らせる文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        messages: list[str]
            range_messages の文 (番号で選ぶ行動では空. Trainer が警告して
            train.log に残す)
        """
        # 行動の範囲があるのは連続の行動だけ
        messages = [] if self.kind != "box" else range_messages(
            self.model, self.env, self.exploration
        )

        return messages

    def checkpoint_state(self) -> dict:
        """
        再開で戻すための, loader と環境の状態を返す関数

        エピソードは途中で止めずにエポックを区切るので, エポックの終わりの
        環境はエピソードの間にある (次は reset). そのため環境の中の物理の
        状態は持たず, reset に使う環境の乱数と, 環境の層 (Wrapper と中の
        環境) が持つエピソードを越えて続く状態を持つ

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            種を渡したかの目印, 探索の設定, 環境の乱数 (np_random) の状態,
            環境の層の状態 (save_env_state. チェックポイントに安全に保存
            できる形)
        """
        # 環境の乱数は reset した後だけ (前は種を渡す最初の reset から)
        rng = env_rng(self.env) if self.seeded else None
        rng_state = (
            None if rng is None
            else encode_state(rng.bit_generator.state, "np_random")
        )

        # 環境の層が持つ状態 (保存できない型はエラー)
        env_state = save_env_state(self.env)

        state = {
            "seeded": self.seeded,
            "exploration": {
                "temperature": self.exploration.temperature,
                "epsilon": self.exploration.epsilon
            },
            "np_random": rng_state,
            "env": env_state
        }

        return state

    def load_checkpoint_state(self, state: dict) -> list[str]:
        """
        checkpoint_state で保存した状態に, loader と環境を戻す関数

        Parameters
        ----------
        state: dict
            checkpoint_state の値

        Returns
        ----------
        messages: list[str]
            戻せなかった状態と, 再開元の値で上書きした設定についての警告の文
            (Trainer が警告して train.log に残す)
        """
        # 種を渡したかの目印と, 環境の乱数の復元
        messages = []
        self.seeded = bool(state.get("seeded", False))
        hooks = any(
            kind == "state_dict"
            for _, kind in stateful_layers(self.env).values()
        )
        if state.get("np_random") is not None:
            set_env_rng(self.env, decode_state(state["np_random"]))
        elif self.seeded and not hooks:
            # 乱数も state_dict も無い環境は, reset の乱数を戻せないので警告
            messages.append(
                "環境の乱数 (unwrapped.np_random) が見つからず、state_dict も"
                "無いので、環境の乱数は戻せません。再開した学習は通しで学習"
                "した場合と一致しないことがあります。自分で作った Wrapper は "
                "unwrapped で中の環境を返してください。"
            )

        # 探索の設定は, 登録した関数で差し替えた値も続くように再開元のもの
        saved = state.get("exploration")
        if saved is not None:
            exploration = Exploration(
                saved["temperature"], saved["epsilon"]
            )
            if (exploration.temperature, exploration.epsilon) != (
                self.exploration.temperature, self.exploration.epsilon
            ):
                messages.append(
                    f"探索の設定は再開元の {exploration!r} で続けます "
                    f"(今の設定は {self.exploration!r})。"
                )
            self.exploration = exploration

        # 環境の層の状態の復元 (片方にしか無い場合は警告)
        messages += load_env_state(self.env, state.get("env"))

        return messages

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """
        今の方策でエピソードを集め, batch_episodes ごとにバッチを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict[str, torch.Tensor]]
            ExperienceBuffer.to_batch の形のバッチ
        """
        # 推論モード (trainer.eval_train の評価し直し) では, 学習の環境の
        # 乱数を進めて結果を変えてしまうのでエラー
        if not self.model.training:
            raise ValueError(
                "RolloutLoader は学習だけに使えます。trainer.eval_train は "
                "false にし、評価には EvaluationLoader を使ってください。"
            )

        # エピソードの数か歩数がエポックの長さに達するまでの収集
        # 歩数で決める場合は, 達したエピソードの終わりまで
        buffer = ExperienceBuffer(self.gamma)
        n_episodes = 0
        n_steps = 0
        together = runs_together(self.env)
        while True:
            if together:
                # 1 回の更新に使うエピソードを同時に進める
                count = self.batch_episodes if self.episodes is None else min(
                    self.batch_episodes, self.episodes - n_episodes
                )
                stats = self.env.run_episodes(
                    self.model, buffer, self.exploration, False, count,
                    self.next_seed(), self.max_episode_steps,
                    self.safety_key, self.success_key
                )
            else:
                stats = [run_episode(
                    self.env, self.model, buffer, self.exploration, False,
                    self.next_seed(), self.max_episode_steps,
                    self.safety_key, self.success_key, self.kind
                )]
            n_episodes += len(stats)
            n_steps += sum(item["length"] for item in stats)
            finished = (
                n_episodes >= self.episodes if self.episodes is not None
                else n_steps >= self.steps
            )

            # まとめる数に達したか, エポックの最後でバッチを返却
            if finished or len(buffer.episodes) >= self.batch_episodes:
                yield buffer.to_batch()
                buffer.clear()
            if finished:
                break


class EvaluationLoader:
    def __init__(
        self, env: Any, model: nn.Module, episodes: int = 10,
        seed: int = 0, max_episode_steps: Optional[int] = None,
        safety_key: Optional[str] = "cost",
        success_key: Optional[str] = None, record_trajectory: bool = False,
        max_trajectory_rows: int = DEFAULT_MAX_ROWS
    ):
        # エピソードの数, 乱数の種, 歩数の上限と, 行動の形の確認
        check_count("episodes", episodes)
        check_count("max_episode_steps", max_episode_steps, optional=True)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed は整数にしてください: {seed!r}")
        self.kind = action_kind(env)

        # 軌跡を記録するかと歩の数の上限の確認
        if not isinstance(record_trajectory, bool):
            raise ValueError(
                "record_trajectory は真偽値にしてください: "
                f"{record_trajectory!r}"
            )
        check_max_rows(max_trajectory_rows, "max_trajectory_rows")
        if record_trajectory:
            Trajectory(
                max_trajectory_rows, getattr(env, "observation_space", None),
                env.action_space
            ).check_spaces()

        # 評価用の環境, モデル, エピソードの数, 乱数の種を保存
        self.env = env
        self.model = model
        self.episodes = episodes
        self.seed = seed

        # 歩数の上限と info のキーを保存
        self.max_episode_steps = max_episode_steps
        self.safety_key = safety_key
        self.success_key = success_key

        # 軌跡を記録するかと歩の数の上限を保存. 軌跡は最後の評価のもの
        self.record_trajectory = record_trajectory
        self.max_trajectory_rows = max_trajectory_rows
        self.trajectory: Optional[Trajectory] = None

    def __len__(self) -> int:
        """
        1 回の評価のバッチの数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        n_batches: int
            全てのエピソードを 1 つのバッチにまとめるので 1
        """
        # 評価のエピソードはまとめて 1 つのバッチ
        n_batches = 1

        return n_batches

    def checkpoint_state(self) -> dict:
        """
        再開で戻すための, 評価の環境の状態を返す関数

        エピソードごとに決まった種で reset するので環境の乱数は持たず,
        環境の層が持つエピソードを越えて続く状態だけを持つ

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            環境の層の状態 (save_env_state)
        """
        # 環境の層が持つ状態
        state = {"env": save_env_state(self.env)}

        return state

    def load_checkpoint_state(self, state: dict) -> list[str]:
        """
        checkpoint_state で保存した状態に, 評価の環境を戻す関数

        Parameters
        ----------
        state: dict
            checkpoint_state の値

        Returns
        ----------
        messages: list[str]
            戻せなかった状態についての警告の文
        """
        # 環境の層の状態の復元 (片方にしか無い場合は警告)
        messages = load_env_state(self.env, state.get("env"))

        return messages

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """
        毎回同じ種のエピソードを, 最良の行動で動かしてバッチを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict[str, torch.Tensor]]
            全ての評価のエピソードをまとめた 1 つのバッチ
        """
        # 軌跡を記録する設定では, 評価ごとに新しい軌跡
        trajectory = None
        if self.record_trajectory:
            trajectory = Trajectory(
                self.max_trajectory_rows,
                getattr(self.env, "observation_space", None),
                self.env.action_space
            )
            trajectory.source = "evaluation_loader"
            trajectory.env_id = env_id(self.env)

        # エポックの間で比べられるように, エピソードごとに seed + 番号で初期化
        buffer = ExperienceBuffer()
        seeds = [self.seed + index for index in range(self.episodes)]
        if runs_together(self.env):
            self.env.run_episodes(
                self.model, buffer, Exploration(), True, len(seeds), seeds,
                self.max_episode_steps, self.safety_key, self.success_key,
                trajectory
            )
        else:
            for index, seed in enumerate(seeds):
                run_episode(
                    self.env, self.model, buffer, Exploration(), True, seed,
                    self.max_episode_steps, self.safety_key,
                    self.success_key, self.kind, trajectory, index
                )
        batch = buffer.to_batch()
        if trajectory is not None:
            self.trajectory = trajectory

        yield batch
