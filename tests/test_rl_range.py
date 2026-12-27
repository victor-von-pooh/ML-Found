import math
from pathlib import Path
from typing import Callable, Optional
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from ml_found.rl import (
    EvaluationLoader, ReinforceStep, RolloutLoader, export_policy, load_policy,
    make_guards
)
from ml_found.rl.rollout import LOG_STD_MAX, Exploration, gaussian_std
from ml_found.training.finetune import range_difference
from ml_found.training.history import History
from ml_found.training.trainer import Trainer
from test_rl import Space
from test_trainer import make_experiment

# 行動の範囲. 同じ動きの環境で, 行動の単位だけが違う
UNIT = ([-1.0, -1.0], [1.0, 1.0])
MIXED = ([0.0, 0.0], [0.01, 1000.0])


class RangeEnv:
    def __init__(self, low: list[float], high: list[float]):
        # 観測と行動の空間, 環境の乱数と, 環境に渡された行動を保存
        self.observation_space = Space(low=[-1.0], high=[1.0])
        self.action_space = Space(low=low, high=high)
        self.np_random = np.random.default_rng(0)
        self.actions: list[np.ndarray] = []
        self.t = 0

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict]:
        """
        エピソードを始める関数

        Parameters
        ----------
        seed: Optional[int] = None
            乱数の種

        Returns
        ----------
        observation: np.ndarray
            最初の観測
        info: dict
            空の辞書
        """
        # 歩数の初期化
        self.t = 0
        observation = np.array([1.0], dtype=np.float32)
        info: dict = {}

        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        範囲の中の決まった場所に近いほど報酬が大きい 1 歩を進める関数

        Parameters
        ----------
        action: np.ndarray
            元の単位の連続の行動

        Returns
        ----------
        result: tuple[np.ndarray, float, bool, bool, dict]
            観測, 報酬, 終了, 打ち切り, info
        """
        # 端が無い要素は元の値のまま, 他は範囲を -1 から 1 に直して比較
        self.actions.append(np.array(action))
        self.t += 1
        low, high = self.action_space.low, self.action_space.high
        finite = np.isfinite(low) & np.isfinite(high)
        low, high = np.where(finite, low, -1.0), np.where(finite, high, 1.0)
        middle, reach = (low + high) / 2, (high - low) / 2
        place = (np.asarray(action, dtype=np.float64) - middle) / reach
        reward = -float(np.sum((place - np.array([0.5, 0.2])) ** 2))
        observation = np.array([1.0], dtype=np.float32)
        result = (observation, reward, self.t >= 5, False, {})

        return result


class PlainNet(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(PlainNet, self).__init__()

        # 平均が 0 の行動から始まる線形層と, 観測によらない対数の標準偏差
        self.mean = nn.Linear(1, 2)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        mean: torch.Tensor
            行動の平均
        """
        # 線形層で行動の平均
        mean = self.mean(x)

        return mean


class RangeNet(PlainNet):
    def __init__(self, low: list[float], high: list[float]):
        # 親クラスのコンストラクタを呼び出す
        super(RangeNet, self).__init__()

        # 範囲の真ん中と半分の幅 (端が無い要素は広げない)
        low, high = torch.tensor(low), torch.tensor(high)
        finite = torch.isfinite(high - low)
        middle = torch.where(finite, (low + high) / 2, 0.0)
        reach = torch.where(finite, (high - low) / 2, 1.0)
        self.register_buffer("action_center", middle)
        self.register_buffer("action_scale", reach)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        mean: torch.Tensor
            元の単位の範囲に広げた行動の平均
        """
        # -1 から 1 の値を範囲に拡大
        mean = self.action_center + self.action_scale * self.mean(x)

        return mean


class NestedNet(nn.Module):
    def __init__(self, low: list[float], high: list[float]):
        # 親クラスのコンストラクタを呼び出す
        super(NestedNet, self).__init__()

        # ML-Quest が書き出す方策と同じ, 範囲に広げる計算を中に持つ頭と,
        # 外側の対数の標準偏差
        self.actor = RangeNet(low, high)
        del self.actor.log_std
        self.log_std = nn.Parameter(torch.zeros(2))

    @property
    def action_scale(self) -> torch.Tensor:
        """
        行動を広げる幅を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        scale: torch.Tensor
            頭が持つ幅
        """
        scale = self.actor.action_scale

        return scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        mean: torch.Tensor
            元の単位の範囲に広げた行動の平均
        """
        mean = self.actor(x)

        return mean


class FussyNet(PlainNet):
    # 推論でも乱数を使い, 全て 0 の観測を計算できないモデル
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        mean: torch.Tensor
            行動の平均
        """
        x = x + 0.01 * torch.randn_like(x)
        if float(x.abs().max()) < 0.5:
            raise RuntimeError("全て 0 の観測は計算できません。")
        mean = self.mean(x)

        return mean


def train(
    path: Path, model: nn.Module, space: tuple[list, list], text: str = "",
    epochs: int = 6
) -> tuple[History, Path]:
    """
    決まった種で方策を学習する関数

    Parameters
    ----------
    path: Path
        実験のディレクトリ
    model: nn.Module
        方策のモデル
    space: tuple[list, list]
        行動の下限と上限
    text: str = ""
        config の trainer に足す行
    epochs: int = 6
        エポック数

    Returns
    ----------
    history: History
        エポックごとの記録
    run_dir: Path
        実験のディレクトリ
    """
    # 検証の報酬を監視して学習
    experiment = make_experiment(
        path, "optimizer:\n  name: Adam\n  params:\n    lr: 0.03\n"
        f"trainer:\n  epochs: {epochs}\n  monitor: valid/reward\n"
        f"  mode: max\n{text}"
    )
    torch.manual_seed(0)
    trainer = Trainer(model, experiment, ReinforceStep(entropy_coef=0.01))
    history = trainer.fit(
        RolloutLoader(
            RangeEnv(*space), model, episodes=64, batch_episodes=16, seed=0
        ),
        EvaluationLoader(RangeEnv(*space), model, episodes=1)
    )
    run_dir = experiment.run_dir

    return history, run_dir


def test_unit_range_is_unchanged(tmp_path: Path) -> None:
    """
    範囲が -1 から 1 なら, 広げる計算を入れても, 入れないモデルと全ての記録と
    重みが完全に同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    plain, wide = PlainNet(), RangeNet(*UNIT)
    expected, _ = train(tmp_path / "plain", plain, UNIT)
    history, _ = train(tmp_path / "wide", wide, UNIT)
    for name in ("train/loss", "train/reward", "train/entropy",
                 "valid/reward", "valid/entropy"):
        assert history.get(name) == expected.get(name), name
    assert torch.equal(wide.log_std, plain.log_std)
    assert torch.equal(wide.mean.weight, plain.mean.weight)


def test_units_do_not_change_learning(tmp_path: Path) -> None:
    """
    行動ごとに範囲が大きく違っても, -1 から 1 の環境と同じように学習が進み,
    環境には元の単位の行動が渡ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    expected, _ = train(tmp_path / "unit", RangeNet(*UNIT), UNIT, epochs=15)
    model = RangeNet(*MIXED)
    history, _ = train(tmp_path / "mixed", model, MIXED, epochs=15)
    for name in ("train/reward", "valid/reward"):
        assert history.get(name) == pytest.approx(
            expected.get(name), abs=1e-4
        ), name
    assert history.get("valid/reward")[0] < -0.5
    assert max(history.get("valid/reward")) > -0.1

    # エントロピーは単位の分だけ, エポックによらず同じ数がずれる
    shift = math.log(0.005) + math.log(500.0)
    assert history.get("train/entropy") == pytest.approx(
        [value + shift for value in expected.get("train/entropy")], abs=1e-4
    )

    # 広げないモデルでは, 同じ学習の量で 1000 の要素に届かない
    with pytest.warns(UserWarning, match="行動の範囲に合っていません"):
        plain, _ = train(tmp_path / "plain", PlainNet(), MIXED, epochs=15)
    assert max(plain.get("valid/reward")) < -5.0

    # 環境に渡る行動は元の単位で, 範囲の端に張り付かない
    env = RangeEnv(*MIXED)
    torch.manual_seed(0)
    next(iter(RolloutLoader(env, RangeNet(*MIXED), episodes=20)))
    actions = np.stack(env.actions)
    assert np.all((actions >= 0.0) & (actions <= np.float32([0.01, 1000.0])))
    inside = (actions > 0.0) & (actions < np.float32([0.01, 1000.0]))
    assert np.all(inside.mean(axis=0) > 0.5)
    assert np.all(actions.std(axis=0) > [0.002, 200.0])


def test_open_range(tmp_path: Path) -> None:
    """
    片側か両側の端が無い要素は広げず, 今までと同じように学習が進むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    inf = float("inf")
    for low, high in (([0.0, -5.0], [inf, 5.0]), ([-inf, 0.0], [inf, 0.4])):
        model = RangeNet(low, high)
        assert model.action_scale[0] == 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            history, _ = train(
                tmp_path / f"{high[1]}", model, (low, high), epochs=15
            )
        rewards = history.get("valid/reward")
        assert rewards[0] < -0.5
        assert max(rewards) > -0.2


def test_scale_of_std() -> None:
    """
    標準偏差に範囲の幅が掛かることと, 使えない action_scale を拒むことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 対数の標準偏差の上限は, 幅を掛ける前の値に適用
    model = RangeNet(*MIXED)
    assert torch.allclose(
        gaussian_std(model, 2), torch.tensor([0.005, 500.0])
    )
    with torch.no_grad():
        model.log_std.fill_(1e6)
    assert torch.allclose(
        gaussian_std(model, 2),
        math.exp(LOG_STD_MAX) * torch.tensor([0.005, 500.0])
    )

    # 1 つの幅は全ての要素に使い, 数が合わなければエラー
    env = RangeEnv(*MIXED)
    model = PlainNet()
    model.register_buffer("action_scale", torch.tensor(3.0))
    assert torch.allclose(gaussian_std(model, 2), torch.full((2,), 3.0))
    model.action_scale = torch.ones(3)
    with pytest.raises(ValueError, match="action_scale の要素の数"):
        gaussian_std(model, 2)

    # 0 以下, 無限大, 数のままの幅はエラー
    for wrong in (torch.tensor([1.0, 0.0]), torch.tensor([1.0, math.inf])):
        model.action_scale = wrong
        with pytest.raises(ValueError, match="0 より大きい有限の数"):
            RolloutLoader(env, model, episodes=1)
    model = PlainNet()
    model.action_scale = 3.0
    with pytest.raises(ValueError, match="0 より大きい有限の数"):
        RolloutLoader(env, model, episodes=1)

    # 範囲の真ん中が無い, 無限大, 重みのファイルに残らない場合もエラー
    model = PlainNet()
    model.register_buffer("action_scale", torch.ones(2))
    for wrong, kept in ((None, True), (torch.tensor([0.0, math.inf]), True),
                        (torch.zeros(2), False)):
        if wrong is not None:
            model.register_buffer("action_center", wrong, persistent=kept)
        with pytest.raises(ValueError, match="action_center という名前で"):
            RolloutLoader(env, model, episodes=1)

    # 学習で動く幅と, 重みのファイルに残らない幅はエラー
    model = PlainNet()
    model.action_scale = nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="state_dict に入るバッファ"):
        RolloutLoader(env, model, episodes=1)
    model = PlainNet()
    model.register_buffer("action_scale", torch.ones(2), persistent=False)
    with pytest.raises(ValueError, match="state_dict に入るバッファ"):
        RolloutLoader(env, model, episodes=1)


@pytest.mark.parametrize("low, high, found", [
    ([-1.0, -1.0], [1.0, 1.0], None),
    ([-10.0, 2.0], [10.0, 5.0], None),
    ([-math.inf, 0.0], [math.inf, math.inf], None),
    ([-1.0, 0.0], [1.0, 1.0],
     "(要素 1 は標準偏差 1 が範囲 0〜1 に対して大きすぎる。要素の番号は 0 から)"),
    ([-50.0, -1.0], [50.0, 1.0],
     "要素 0 は標準偏差 1 が範囲 -50〜50 に対して小さすぎる"),
    ([-1.0, 100.0], [1.0, 110.0],
     "要素 1 は平均 0 が範囲 100〜110 から離れすぎている"),
    ([5.0, -1.0], [math.inf, 1.0],
     "要素 0 は平均 0 が範囲 (5 以上) から離れすぎている"),
    ([-math.inf, -1.0], [-5.0, 1.0],
     "要素 0 は平均 0 が範囲 (-5 以下) から離れすぎている"),
    # 端の代わりに float32 の最大の値を書いた要素と, 上と下が同じ要素
    ([-3.4028235e38, -1.0], [3.4028235e38, 1.0], None),
    ([100.0, -1.0], [100.0, 1.0], None)
])
def test_message_about_range(
    low: list[float], high: list[float], found: Optional[str]
) -> None:
    """
    始めの行動が範囲に合わない要素だけを知らせることを確かめる関数

    Parameters
    ----------
    low: list[float]
        行動の下限
    high: list[float]
        行動の上限
    found: Optional[str]
        文に入る, 合わない要素の説明. 合っていれば None

    Returns
    ----------
    None
    """
    env = RangeEnv(low, high)
    messages = RolloutLoader(env, PlainNet(), episodes=1).start_messages()
    if found is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert found in messages[0]
        assert messages[0].count("すぎ") == 1

    # 調べるために環境を動かさず, 観測の空間が無い環境では調べない
    assert env.actions == []
    env.observation_space = None
    assert RolloutLoader(env, PlainNet(), episodes=1).start_messages() == []


@pytest.mark.parametrize("low, high", [
    ([0.0, -50.0], [0.01, 50.0]), ([100.0, 0.0], [110.0, 1.0]),
    ([5.0, -50.0], [math.inf, 50.0]), ([-math.inf, 100.0], [-5.0, 110.0]),
    ([100.0, 0.0], [100.0, 0.3]),
    ([-3.4028235e38, 0.0], [3.4028235e38, 1000.0])
])
def test_advice_about_range_works(low: list[float], high: list[float]) -> None:
    """
    知らせた文のとおりにモデルを直すと, 知らせなくなることを確かめる関数

    Parameters
    ----------
    low: list[float]
        行動の下限
    high: list[float]
        行動の上限

    Returns
    ----------
    None
    """
    env = RangeEnv(low, high)
    advice, = RolloutLoader(env, PlainNet(), episodes=1).start_messages()
    assert "半分の幅を action_scale、真ん中を action_center" in advice

    # 半分の幅と真ん中を入れ, 端の無い要素などには 1 と範囲の中の値を入れる
    model = RangeNet(low, high)
    most = float(np.finfo(np.float32).max)
    for index, (bottom, top) in enumerate(zip(low, high)):
        if -most < bottom < top < most:
            continue
        assert "action_scale を 1、action_center を範囲の中の値に" in advice
        model.action_scale[index] = 1.0
        model.action_center[index] = min(max(0.0, bottom), top)
    assert RolloutLoader(env, model, episodes=1).start_messages() == []


def test_advice_for_scaled_model() -> None:
    """
    範囲に広げるモデルでは, 済んだことを勧めず, 合わない原因ごとに直す所を
    知らせることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 始めの標準偏差を決める 2 つの値
    env, first = RangeEnv(*MIXED), "log_std の初期値か、探索の temperature"
    model = RangeNet(*MIXED)
    model.log_std.data.fill_(-3.0)
    advice, = RolloutLoader(env, model, episodes=1).start_messages()
    assert first in advice and "半分の幅" not in advice
    advice, = RolloutLoader(
        env, RangeNet(*MIXED), episodes=1, exploration=Exploration(2.0)
    ).start_messages()
    assert first in advice and "半分の幅" not in advice

    # 範囲と違う幅と, 足していない真ん中
    env = RangeEnv([100.0, -1.0], [110.0, 1.0])
    model = RangeNet([-50.0, -1.0], [50.0, 1.0])
    advice, = RolloutLoader(env, model, episodes=1).start_messages()
    assert "action_scale を、範囲の半分の幅に" in advice
    assert first not in advice
    model = RangeNet([-5.0, -1.0], [5.0, 1.0])
    advice, = RolloutLoader(env, model, episodes=1).start_messages()
    assert "action_center が範囲の真ん中になっていて" in advice
    assert first not in advice and "半分の幅に" not in advice


def test_checking_range_never_changes_training(tmp_path: Path) -> None:
    """
    範囲を調べる計算ができないモデルと環境でも学習が進み, 調べても乱数が
    進まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 全て 0 の観測を計算できないモデル
    history, _ = train(tmp_path / "fussy", FussyNet(), UNIT, epochs=2)
    assert len(history.get("valid/reward")) == 2

    # 環境に書いた観測の形が実際と違う環境
    env = RangeEnv([-50.0, -50.0], [50.0, 50.0])
    env.observation_space = Space(low=[-1.0] * 5, high=[1.0] * 5)
    assert RolloutLoader(env, PlainNet(), episodes=1).start_messages() == []

    # 推論でも乱数を使うモデルを調べても, 次に出る乱数は同じ
    loader = RolloutLoader(RangeEnv(*UNIT), FussyNet(), episodes=1)
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    loader.start_messages()
    assert torch.equal(torch.rand(3), expected)


def test_message_uses_temperature() -> None:
    """
    探索の温度を掛けた標準偏差で, 範囲に合うかを調べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = RangeEnv([-50.0, -50.0], [50.0, 50.0])
    loader = RolloutLoader(
        env, PlainNet(), episodes=1, exploration=Exploration(20.0)
    )
    assert loader.start_messages() == []


def test_resume_keeps_range(tmp_path: Path) -> None:
    """
    再開した学習が通しの学習と同じになり, 行動を広げる幅が違うモデルでは再開
    できないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    full, _ = train(tmp_path / "full", RangeNet(*MIXED), MIXED)
    _, half = train(tmp_path / "half", RangeNet(*MIXED), MIXED, epochs=3)
    text = f"  resume_from: {half / 'last.pt'}\n"
    model = RangeNet(*MIXED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resumed, _ = train(tmp_path / "resumed", model, MIXED, text)
    for name in ("train/loss", "valid/reward", "valid/entropy"):
        assert resumed.get(name) == full.get(name), name

    # 広げるモデルの続きを広げないモデルでは学べず, 逆も学べない
    with pytest.raises(ValueError, match="今のモデル: action_scale なし"):
        train(tmp_path / "lost", PlainNet(), MIXED, text)
    with pytest.warns(UserWarning, match="行動の範囲に合っていません"):
        _, plain = train(tmp_path / "plain", PlainNet(), MIXED, epochs=1)
    text = f"  resume_from: {plain / 'last.pt'}\n"
    with pytest.raises(ValueError, match="学習したとき: action_scale なし"):
        train(tmp_path / "twice", RangeNet(*MIXED), MIXED, text)

    # 広げないモデルどうしの再開は今までと同じで, 範囲の警告も出さない
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train(tmp_path / "same", PlainNet(), MIXED, text, epochs=2)


def test_init_weights_tells_range(tmp_path: Path) -> None:
    """
    前に学習した重みから始めるとき, 行動を広げる幅が違えば知らせ, 今の
    モデルの幅を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ幅なら何も知らせず, 元の方策と同じ行動から始める
    before = RangeNet(*MIXED)
    _, run_dir = train(tmp_path / "before", before, MIXED)
    text = (
        f"  init_weights:\n    path: {run_dir / 'final_model.pt'}\n"
    )
    config = "optimizer:\n  name: Adam\ntrainer:\n  epochs: 1\n" + text
    ones = torch.ones(1, 1)
    model = RangeNet(*MIXED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Trainer(
            model, make_experiment(tmp_path / "same", config), ReinforceStep()
        )
    assert torch.equal(model(ones), before(ones))

    # 範囲が違えば知らせ, 範囲は今のモデルのまま
    other = RangeNet([0.0, 0.0], [0.01, 100.0])
    experiment = make_experiment(tmp_path / "other", config)
    with pytest.warns(UserWarning, match="行動を広げる範囲が違います"):
        Trainer(other, experiment, ReinforceStep())
    assert torch.allclose(other.action_scale, torch.tensor([0.005, 50.0]))
    assert torch.allclose(other.action_center, torch.tensor([0.005, 50.0]))
    assert torch.equal(other.mean.bias, before.mean.bias)
    log = (experiment.run_dir / "train.log").read_text(encoding="utf-8")
    assert (
        "学習したとき: action_scale 0.005, 500、action_center 0.005, 500。"
        "今のモデル: action_scale 0.005, 50、action_center 0.005, 50)" in log
    )

    # 広げないモデルに読む場合も同じ
    with pytest.warns(UserWarning, match="今のモデル: action_scale なし"):
        Trainer(
            PlainNet(), make_experiment(tmp_path / "plain", config),
            ReinforceStep()
        )


@pytest.mark.parametrize("build", [RangeNet, NestedNet])
@pytest.mark.parametrize("now", [
    # 幅が違う範囲と, 幅が同じで真ん中だけが違う範囲
    ([0.0, 0.0], [0.02, 10.0]), ([-0.005, -500.0], [0.005, 500.0])
])
def test_other_range_is_found(
    tmp_path: Path, build: Callable, now: tuple[list, list]
) -> None:
    """
    範囲に広げる計算がモデルの中の頭にあっても, 学習したときと範囲が違えば,
    再開を止め, 前の重みから始めるときは知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    build: Callable
        範囲からモデルを作る関数
    now: tuple[list, list]
        今のモデルの行動の下限と上限

    Returns
    ----------
    None
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, run_dir = train(tmp_path / "old", build(*MIXED), MIXED, epochs=1)
        text = f"  resume_from: {run_dir / 'last.pt'}\n"
        train(tmp_path / "same", build(*MIXED), MIXED, text, epochs=2)
    with pytest.raises(ValueError, match="行動を広げる範囲が違います"):
        train(tmp_path / "resumed", build(*now), now, text, epochs=2)

    model = build(*now)
    expected = {name: value.clone() for name, value in model.named_buffers()}
    experiment = make_experiment(
        tmp_path / "started", "optimizer:\n  name: Adam\ntrainer:\n"
        "  epochs: 1\n  init_weights:\n"
        f"    path: {run_dir / 'final_model.pt'}\n"
    )
    with pytest.warns(UserWarning, match="範囲は今のモデルのものを使う"):
        Trainer(model, experiment, ReinforceStep())
    for name, value in model.named_buffers():
        assert torch.equal(value, expected[name]), name


def test_range_of_weights_without_std() -> None:
    """
    log_std の無い重みでも, 広げる幅が残っていれば範囲の違いを見つけ, どちら
    も無い重みは調べないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    weights = RangeNet([0.0, 0.0], [0.02, 10.0]).state_dict()
    del weights["log_std"]
    model = RangeNet(*MIXED)
    assert "0.01, 5" in range_difference(model, weights)
    assert "今のモデル: action_scale なし" in range_difference(
        PlainNet(), weights
    )
    weights = {name: value for name, value in weights.items()
               if name.startswith("mean")}
    assert range_difference(model, weights) is None

    # 連続の行動の方策でないモデル
    assert range_difference(nn.Linear(1, 2), model.state_dict()) is None


def test_exported_action_is_in_units(tmp_path: Path) -> None:
    """
    書き出した方策が, 学習したモデルの平均と同じ元の単位の行動を返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = RangeNet(*MIXED)
    train(tmp_path / "run", model, MIXED, epochs=15)
    env = RangeEnv(*MIXED)
    directory = export_policy(
        tmp_path / "policy", model, env.observation_space, env.action_space,
        make_guards(env.observation_space, env.action_space)
    )
    policy = load_policy(directory, RangeNet(*MIXED))
    result = policy.act(np.array([1.0], dtype=np.float32))
    with torch.no_grad():
        mean = model(torch.ones(1, 1))[0].numpy()
    assert result["status"] == "ok"
    assert np.array_equal(np.float32(result["action"]), mean)

    # 目標は範囲の 4 分の 3 と 5 分の 3 の所
    assert mean == pytest.approx([0.0075, 600.0], rel=0.2)
