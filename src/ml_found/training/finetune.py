import contextlib
import hashlib
import logging
import pickle
from pathlib import Path
from typing import Any, ContextManager, Optional, Union
import warnings

from omegaconf import DictConfig
import torch
from torch import nn

# 選べる計算の精度 (bf16 は順伝播と loss を自動の混合精度で計算)
PRECISIONS = ("fp32", "bf16")

# エラーメッセージと train.log に並べるキーの数の上限
MAX_LISTED_KEYS = 10

# 学習の後に, 元のモデルから変わった重みだけを保存するファイルの名前と,
# その形のバージョン (形は docs/FORMAT.md の「trained_weights.pt」)
TRAINED_WEIGHTS_FILE = "trained_weights.pt"
TRAINED_WEIGHTS_VERSION = 1

# 連続の行動の方策が, 平均を行動の範囲に広げる幅 (範囲の半分. 標準偏差にも
# 掛ける) と範囲の真ん中を持つバッファと, 対数の標準偏差の名前
ACTION_SCALE = "action_scale"
ACTION_CENTER = "action_center"
LOG_STD = "log_std"

# 行動を広げる範囲が違うときに, 使うモデルの説明
SAME_RANGE = (
    f"{ACTION_SCALE} と {ACTION_CENTER} が学習したときと同じモデル (学習したと"
    "きに無ければ、どちらも持たないモデル)"
)


def autocast_context(
    precision: str, device: torch.device
) -> ContextManager[Any]:
    """
    計算の精度に合わせて自動の混合精度の範囲を作る関数

    Parameters
    ----------
    precision: str
        計算の精度, fp32 か bf16
    device: torch.device
        計算するデバイス

    Returns
    ----------
    context: ContextManager[Any]
        bf16 の場合は torch.autocast, fp32 の場合は何もしない範囲
    """
    # fp32 は普通の計算のまま
    if precision != "bf16":
        context = contextlib.nullcontext()
        return context

    # bf16 は行列の積などを bfloat16 で計算 (重みは float32 のまま)
    context = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    return context


def check_autocast(precision: str, device: torch.device) -> None:
    """
    計算の精度を学習のデバイスで使えるかを確かめる関数

    Parameters
    ----------
    precision: str
        計算の精度, fp32 か bf16
    device: torch.device
        学習に使うデバイス

    Returns
    ----------
    None
    """
    # 知らない値と fp32 は確認不要 (知らない値は check_trainer_config で停止)
    if precision != "bf16":
        return

    # 使えない場合に torch.autocast は警告だけで混合精度を外すことがあるので,
    # 小さな行列の積の結果の型で確認
    reason = None
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        reason = "この GPU は bfloat16 に対応していません"
    else:
        try:
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                a = torch.ones(2, 2, device=device)
                result = a @ a
            if result.dtype != torch.bfloat16:
                reason = "自動の混合精度が bfloat16 で計算しませんでした"
        except (RuntimeError, ValueError) as error:
            reason = f"{type(error).__name__}: {error}"
    if reason is not None:
        raise ValueError(
            f"trainer.precision: bf16 は {device} で使えません ({reason})。"
            "fp32 にしてください。"
        )


def resolve_weights_path(path: str, project_dir: Path) -> Path:
    """
    読む重みのファイルの場所を, プロジェクトのディレクトリから辿って求める関数

    Parameters
    ----------
    path: str
        config に書いた場所
    project_dir: Path
        ML-Found を使っているプロジェクトのディレクトリ

    Returns
    ----------
    resolved: Path
        絶対パスの場所
    """
    # 相対パスは resume_from と同じくプロジェクトのディレクトリから
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = Path(project_dir) / resolved

    return resolved


def read_init_weights(path: str, project_dir: Path) -> tuple[dict, dict]:
    """
    学習を始める前に読む重みのファイルから, 重みの辞書を取り出す関数

    state_dict を保存したファイル (final_model.pt など) と, model を持つ
    ML-Found のファイル (last.pt, best.pt, trained_weights.pt) を読める

    Parameters
    ----------
    path: str
        config の trainer.init_weights.path
    project_dir: Path
        ML-Found を使っているプロジェクトのディレクトリ

    Returns
    ----------
    weights: dict
        キーごとのテンソル (cpu の上. 大きなファイルでも読み込まずに参照)
    omitted: dict
        trained_weights.pt が省いた重みの記録 (weight_record), 他のファイル
        では空
    """
    # ファイルがあることの確認
    resolved = resolve_weights_path(path, project_dir)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"trainer.init_weights.path のファイルがありません: {path!r} "
            "(相対パスはプロジェクトのディレクトリを基準にします)。"
        )

    # 任意のコードが動かないようにテンソルと基本的な型だけを読み込み
    # 大きなファイルでもメモリに読み込まないように参照 (古い形は参照なし)
    # weights_only が拒む型 (読むとコードを動かせる値) を含むファイルはエラー
    not_weights = ValueError(
        "trainer.init_weights.path は state_dict か ML-Found のチェックポイント"
        f"ではありません: {path!r}"
    )
    try:
        try:
            state = torch.load(
                str(resolved), map_location="cpu", weights_only=True, mmap=True
            )
        except RuntimeError:
            state = torch.load(
                resolved, map_location="cpu", weights_only=True
            )
    except pickle.UnpicklingError as error:
        raise not_weights from error

    # ML-Found のチェックポイントと trained_weights.pt はモデルの重みを取り出し
    omitted = {}
    if (
        isinstance(state, dict) and isinstance(state.get("model"), dict)
        and any(key in state for key in ("monitor", "weights_only", "omitted"))
    ):
        if isinstance(state.get("omitted"), dict):
            omitted = state["omitted"]
        state = state["model"]

    # キーが文字で値がテンソルの辞書だけを重みとして受け入れ
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise not_weights
    weights = state

    return weights, omitted


def listed(keys: list[str]) -> str:
    """
    キーを上限の数まで並べた文を作る関数

    Parameters
    ----------
    keys: list[str]
        並べるキー

    Returns
    ----------
    text: str
        上限を超えた分は数だけを添えた文
    """
    # 上限までを並べ, 残りは数だけ
    shown = ", ".join(keys[:MAX_LISTED_KEYS])
    rest = len(keys) - MAX_LISTED_KEYS
    text = shown if rest <= 0 else f"{shown} ほか {rest} 個"

    return text


def last_name(key: str) -> str:
    """
    重みのファイルの名前から, 最後の「.」の後を返す関数

    Parameters
    ----------
    key: str
        state_dict の名前 (方策の頭が中のモデルにあると, actor.action_scale
        のように前に名前が付く)

    Returns
    ----------
    name: str
        最後の「.」の後
    """
    name = key.rsplit(".", 1)[-1]

    return name


def action_range_keys(model: nn.Module) -> Optional[tuple[str, str]]:
    """
    行動を広げる幅と真ん中の, 重みのファイルでの名前を返す関数

    Parameters
    ----------
    model: nn.Module
        方策のモデル

    Returns
    ----------
    keys: Optional[tuple[str, str]]
        action_scale と, 同じ所にある action_center の名前. モデルから
        action_scale を読めないか, 名前の付いたバッファでなければ None
    """
    scale = getattr(model, ACTION_SCALE, None)
    if scale is None:
        return None

    # model.action_scale そのもののバッファを先に探す (ほかの出力を広げる幅も
    # 同じ名前を持つことがあるため)
    found = {key: value for key, value in model.named_buffers()
             if last_name(key) == ACTION_SCALE}
    exact = [key for key, value in found.items() if value is scale]
    if not found:
        return None
    key = (exact or list(found))[0]
    keys = (key, key[:-len(ACTION_SCALE)] + ACTION_CENTER)

    return keys


def range_difference(model: nn.Module, weights: dict) -> Optional[str]:
    """
    連続の行動の方策の重みを読むときに, 行動を広げる範囲の違いを調べる関数

    範囲は学習する重みでないので, 範囲の違うモデルの重みも名前と形がそろって
    読めるが, 同じ観測で選ぶ行動が変わる. 重みに action_scale も log_std も
    無いときは, 行動を広げずに学習した方策か, 方策でないモデルの一部かを見分け
    られないので調べない

    Parameters
    ----------
    model: nn.Module
        重みを読むモデル
    weights: dict
        読む重み (モデルの state_dict と同じ名前)

    Returns
    ----------
    difference: Optional[str]
        重みを学習したときと今の幅と真ん中を並べた文. 同じか, 調べられなけれ
        ば None
    """
    # 連続の行動の方策は, 対数の標準偏差を持つ
    state = model.state_dict()
    if LOG_STD not in map(last_name, state):
        return None
    keys = action_range_keys(model)
    if keys is None:
        # 今のモデルに無い名前の幅は, 重みを学習したときの行動の幅
        keys = next((
            (key, key[:-len(ACTION_SCALE)] + ACTION_CENTER) for key in weights
            if last_name(key) == ACTION_SCALE and key not in state
        ), None)
    if keys is None or keys[0] not in weights and (
        LOG_STD not in map(last_name, weights)
    ):
        return None

    # 学習したときと今の幅と真ん中. 数の細かさ (float32 か float64) の違いは
    # 比べない
    then, now = (
        [part[key].detach().cpu().float().reshape(-1)
         for key in keys if key in part] for part in (weights, state)
    )
    if len(then) == len(now) and all(map(torch.equal, then, now)):
        return None

    # 幅が無いのは, 行動を広げずに学習した方策
    texts = [
        "、".join(
            f"{name} {listed([f'{value:g}' for value in values.tolist()])}"
            for name, values in zip((ACTION_SCALE, ACTION_CENTER), part)
        ) or f"{ACTION_SCALE} なし" for part in (then, now)
    ]
    difference = f"学習したとき: {texts[0]}。今のモデル: {texts[1]}"

    return difference


def load_init_weights(
    model: nn.Module, init_cfg: DictConfig, project_dir: Path,
    logger: Optional[logging.Logger] = None
) -> dict:
    """
    trainer.init_weights の設定で, ファイルの重みの一部をモデルに読む関数

    Parameters
    ----------
    model: nn.Module
        重みを読むモデル
    init_cfg: DictConfig
        config の trainer.init_weights
    project_dir: Path
        ML-Found を使っているプロジェクトのディレクトリ
    logger: Optional[logging.Logger] = None
        読んだ結果を書くロガー

    Returns
    ----------
    report: dict
        読んだキー (loaded), 読まなかったモデルのキー (missing), 使わなかった
        ファイルのキー (unused)
    """
    # ファイルの重みのうち前置きで始まるものを, 前置きを付け替えて選択
    weights, omitted = read_init_weights(init_cfg.path, project_dir)
    source_prefix = init_cfg.source_prefix
    target_prefix = init_cfg.target_prefix
    selected = {
        target_prefix + key[len(source_prefix):]: value
        for key, value in weights.items() if key.startswith(source_prefix)
    }
    if not selected:
        raise ValueError(
            "trainer.init_weights.path に "
            f"{source_prefix!r} で始まる重みがありません。"
        )

    # モデルにあるキーと無いキーに分け, 形の違いはエラー
    model_state = model.state_dict()
    loaded = [key for key in selected if key in model_state]
    unused = [key for key in selected if key not in model_state]
    missing = [key for key in model_state if key not in selected]
    mismatched = [
        f"{key} (ファイル {tuple(selected[key].shape)}、モデル "
        f"{tuple(model_state[key].shape)})"
        for key in loaded if selected[key].shape != model_state[key].shape
    ]
    if mismatched:
        raise ValueError(
            "trainer.init_weights.path の重みの形がモデルと違います: "
            f"{listed(mismatched)}"
        )
    if not loaded:
        raise ValueError(
            "trainer.init_weights.path の重みにモデルと同じ名前のものがありません"
            f" (付け替えた後のキー: {listed(unused)})。source_prefix と "
            "target_prefix を確認してください。"
        )
    if init_cfg.strict and (missing or unused):
        raise ValueError(
            "trainer.init_weights.strict: true ですが、キーがそろいません "
            f"(ファイルに無いモデルの重み: {listed(missing) or '無し'}、"
            f"モデルに無いファイルの重み: {listed(unused) or '無し'})。"
        )

    # ファイルが省いた重みは, 元のモデルが違ってもエラーにならずに結果だけが
    # 変わるので確認 (一部だけを別のモデルに移す使い方もあるので警告だけ)
    records = {
        target_prefix + key[len(source_prefix):]: record
        for key, record in omitted.items() if key.startswith(source_prefix)
    }
    changed = [
        key for key, record in records.items()
        if key in model_state and weight_record(model_state[key]) != record
    ]
    if changed:
        message = (
            f"trainer.init_weights.path ({init_cfg.path!r}) に無い重みが、"
            f"ファイルの重みを学習したときと違います: {listed(changed)}。"
            "別のモデルに一部だけを移すのでなければ、学習したときと同じ元の"
            "モデル (名前とリビジョン、重みの型) を使ってください。"
        )
        warnings.warn(message, stacklevel=3)
        if logger is not None:
            logger.warning(message)

    # 連続の行動の方策は, 行動を広げる範囲が違うと, 元の方策と違う行動から始ま
    # るので警告. 範囲は今のモデルのものを使用
    difference = range_difference(model, selected)
    if difference is not None:
        message = (
            f"trainer.init_weights.path ({init_cfg.path!r}) の方策と今のモデル"
            f"では、行動を広げる範囲が違います ({difference})。重みは読み込み、"
            "範囲は今のモデルのものを使うので、元の方策とは違う行動から始まりま"
            f"す。元の方策の続きから学習する場合は、{SAME_RANGE}を使ってくださ"
            "い。"
        )
        warnings.warn(message, stacklevel=3)
        if logger is not None:
            logger.warning(message)
        loaded = [key for key in loaded
                  if last_name(key) not in (ACTION_SCALE, ACTION_CENTER)]

    # 選んだ重みだけを読み込み, 結果を記録
    model.load_state_dict(
        {key: selected[key] for key in loaded}, strict=False
    )
    if logger is not None:
        logger.info(
            f"trainer.init_weights.path ({init_cfg.path!r}) から {len(loaded)}"
            f" 個の重みを読みました. ファイルに無いモデルの重み "
            f"{len(missing)} 個, 使わなかったファイルの重み {len(unused)} 個"
        )
        if missing:
            logger.info(f"ファイルに無いモデルの重み: {listed(missing)}")
        if unused:
            logger.info(f"使わなかったファイルの重み: {listed(unused)}")
    report = {"loaded": loaded, "missing": missing, "unused": unused}

    return report


def frozen_parameters(model: nn.Module) -> dict[str, list[int]]:
    """
    学習しない (requires_grad が偽の) パラメータの名前と形を集める関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル

    Returns
    ----------
    frozen: dict[str, list[int]]
        state_dict のキーごとの形 (共有したパラメータは全ての名前)
    """
    # 共有したパラメータは state_dict に全ての名前で入るので, 重複も含めて収集
    frozen = {
        name: list(parameter.shape)
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if not parameter.requires_grad
    }

    return frozen


def omit_keys(
    weights: Optional[dict], frozen: dict, prefix: str = ""
) -> Optional[dict]:
    """
    重みの辞書から学習しないパラメータを除く関数

    Parameters
    ----------
    weights: Optional[dict]
        重みの辞書, None の場合はそのまま
    frozen: dict
        frozen_parameters で集めた名前と形
    prefix: str = ""
        重みの辞書のキーの前置き (EMA の module. など)

    Returns
    ----------
    light: Optional[dict]
        学習しないパラメータを除いたコピー (値は共有)
    """
    if weights is None:
        return weights
    omitted = {prefix + name for name in frozen}
    light = {
        key: value for key, value in weights.items() if key not in omitted
    }

    return light


def complete_weights(
    partial: dict, reference: dict, frozen: dict, prefix: str = "",
    label: str = "model"
) -> dict:
    """
    学習するパラメータだけのチェックポイントの重みを, 今のモデルの学習しない
    パラメータで補って全ての重みにする関数

    Parameters
    ----------
    partial: dict
        チェックポイントの重み (学習しないパラメータを除いたもの)
    reference: dict
        今のモデルの state_dict (学習しないパラメータの値に使う)
    frozen: dict
        チェックポイントに残した, 除いたパラメータの名前と形
    prefix: str = ""
        重みの辞書のキーの前置き (EMA の module. など)
    label: str = "model"
        エラーメッセージに出す重みの名前

    Returns
    ----------
    weights: dict
        全ての重み
    """
    # 除いたパラメータは今のモデルにも同じ形で必要
    problems = []
    for name, shape in frozen.items():
        key = prefix + name
        if key not in reference:
            problems.append(f"{key} (今のモデルに無い)")
        elif list(reference[key].shape) != list(shape):
            problems.append(
                f"{key} (再開元 {tuple(shape)}、今のモデル "
                f"{tuple(reference[key].shape)})"
            )
    if problems:
        raise ValueError(
            f"学習するパラメータだけのチェックポイントの {label} を補えません: "
            f"{listed(problems)}"
        )

    # 除いたもの以外で足りない重みは, 再開元に無いのでエラー
    lacking = [
        key for key in reference
        if key not in partial and key[len(prefix):] not in frozen
    ]
    if prefix:
        lacking = [key for key in lacking if key.startswith(prefix)]
    if lacking:
        raise ValueError(
            f"チェックポイントの {label} に重みがありません: {listed(lacking)}"
        )

    # 除いたパラメータを今のモデルの値で補完
    weights = dict(partial)
    for name in frozen:
        key = prefix + name
        if key in weights:
            continue
        weights[key] = reference[key]

    return weights


def unmatched_weights(model: nn.Module, weights: dict) -> str:
    """
    再開元の重みのうち, 今のモデルに合わない所を並べる関数

    Parameters
    ----------
    model: nn.Module
        重みを読むモデル
    weights: dict
        再開元の重み (モデルの state_dict と同じ名前)

    Returns
    ----------
    text: str
        再開元に無い重み, 今のモデルに無い重み, 形の違う重みの順に並べた文
        (名前も形もそろっていれば空)
    """
    state = model.state_dict()
    reshaped = [
        f"{key} (再開元 {tuple(weights[key].shape)}、今のモデル "
        f"{tuple(value.shape)})" for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and isinstance(weights.get(key), torch.Tensor)
        and weights[key].shape != value.shape
    ]
    text = "。".join(
        f"{label}: {listed(keys)}" for label, keys in (
            ("再開元に無い重み", [key for key in state if key not in weights]),
            ("今のモデルに無い重み",
             [key for key in weights if key not in state]),
            ("形の違う重み", reshaped)
        ) if keys
    )

    return text


def weight_record(value: torch.Tensor) -> dict:
    """
    重みが同じかを後で比べるための, 形, 型, 中身の sha256 を求める関数

    Parameters
    ----------
    value: torch.Tensor
        重み

    Returns
    ----------
    record: dict
        形 (shape), 型 (dtype), 中身のバイトの sha256 (sha256)
    """
    # bfloat16 は NumPy に無い型なので, バイトの並びとして読んで計算
    flat = value.detach().cpu().contiguous().reshape(-1)
    content = flat.view(torch.uint8).numpy() if flat.numel() else b""
    record = {
        "shape": list(value.shape), "dtype": str(value.dtype),
        "sha256": hashlib.sha256(content).hexdigest()
    }

    return record


def frozen_records(model: nn.Module) -> dict[str, dict]:
    """
    学習しない (requires_grad が偽の) パラメータの今の値の記録を集める関数

    Parameters
    ----------
    model: nn.Module
        学習を始める前のモデル

    Returns
    ----------
    records: dict[str, dict]
        state_dict のキーごとの, weight_record の記録
    """
    # 値の複製はモデルと同じ大きさのメモリを使うので, sha256 だけを保持
    records = {
        name: weight_record(parameter)
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if not parameter.requires_grad
    }

    return records


def compact_weight(value: torch.Tensor) -> torch.Tensor:
    """
    ファイルに保存する重みを, cpu の上の重みの分だけのテンソルにする関数

    大きなテンソルの一部を指す重みをそのまま保存すると, 指していない部分まで
    ファイルに入る

    Parameters
    ----------
    value: torch.Tensor
        重み

    Returns
    ----------
    compact: torch.Tensor
        cpu の上の同じ値 (元から重みの分だけなら, 複製せずに共有)
    """
    compact = value.detach().cpu()
    if compact.untyped_storage().nbytes() > compact.nbytes:
        compact = compact.clone()

    return compact


def trained_weights(state: dict, records: dict[str, dict]) -> dict:
    """
    元のモデルから変わった重みだけの, trained_weights.pt の中身を作る関数

    今凍結しているかではなく, 値が元のままかで省く. 学習の途中で凍結し直した
    重み, trainer.init_weights や再開元から読んだ重みは, 元のモデルに無い値
    なので残す

    Parameters
    ----------
    state: dict
        学習した後のモデルの state_dict
    records: dict[str, dict]
        学習を始める前に frozen_records で集めた記録

    Returns
    ----------
    content: dict
        形のバージョン (format_version), 残した重み (model), 省いた重みの
        記録 (omitted)
    """
    # 記録と形, 型, 中身が全て同じ重みだけを省略
    omitted = {
        name: record for name, record in records.items()
        if name in state and weight_record(state[name]) == record
    }
    content = {
        "format_version": TRAINED_WEIGHTS_VERSION,
        "model": {
            key: (
                compact_weight(value) if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in state.items() if key not in omitted
        },
        "omitted": omitted
    }

    return content


def read_trained_weights(path: Union[str, Path]) -> dict:
    """
    trained_weights.pt を読み, 形を確かめる関数

    Parameters
    ----------
    path: Union[str, Path]
        読むファイル

    Returns
    ----------
    content: dict
        trained_weights で作った中身 (テンソルは cpu の上. 大きなファイル
        でもメモリに読み込まずに参照)
    """
    # 任意のコードが動かないように, テンソルと基本的な型だけを読み込み
    # (PyTorch 2.2 の mmap は Path を受け付けないので, 文字にして指定)
    try:
        content = torch.load(
            str(path), map_location="cpu", weights_only=True, mmap=True
        )
    except (pickle.UnpicklingError, RuntimeError):
        content = None
    if not isinstance(content, dict) or not all(
        isinstance(content.get(key), dict) for key in ("model", "omitted")
    ):
        raise ValueError(
            f"{path} は、学習で変わった重みだけのファイル "
            f"({TRAINED_WEIGHTS_FILE}) ではないか、途中で切れて壊れている"
            "可能性があります。"
        )

    # 新しい形は, 省いた重みの扱いが変わっているかもしれないので読まない
    version = content.get("format_version")
    if version != TRAINED_WEIGHTS_VERSION:
        raise ValueError(
            f"{path} の形のバージョン {version} は読めません (読めるのは "
            f"{TRAINED_WEIGHTS_VERSION})。ML-Found を新しくしてください。"
        )

    return content


def load_trained_weights(
    model: nn.Module, path: Union[str, Path], check_base: bool = True
) -> dict:
    """
    trained_weights.pt の重みを, 元のモデルに重ねて読む関数

    省いた重みはファイルに無いので, model は学習したときと同じ作り方で, 同じ
    元のモデルから組み立てておく (LoRA なら, 同じ設定の LoRA も入れておく)

    Parameters
    ----------
    model: nn.Module
        重みを重ねるモデル
    path: Union[str, Path]
        trained_weights.pt の場所
    check_base: bool = True
        省いた重みが学習したときの値と同じかも確かめるか. 元のモデルを別の型
        (float32 と bfloat16 など) で読み込んだ場合だけ False にする

    Returns
    ----------
    report: dict
        ファイルから読んだキー (loaded), 元のモデルのまま使うキー (omitted)
    """
    # キーと形がモデルと合うことの確認 (足りない重みを黙って飛ばさない)
    content = read_trained_weights(path)
    weights, omitted = content["model"], content["omitted"]
    reference = model.state_dict()
    shapes = {
        **{key: tuple(record["shape"]) for key, record in omitted.items()},
        **{
            key: tuple(value.shape) for key, value in weights.items()
            if isinstance(value, torch.Tensor)
        }
    }
    problems = [
        f"{key} (モデルに無い)" for key in (*weights, *omitted)
        if key not in reference
    ] + [
        f"{key} (ファイルに無い)" for key in reference
        if key not in weights and key not in omitted
    ] + [
        f"{key} (ファイル {shape}、モデル {tuple(reference[key].shape)})"
        for key, shape in shapes.items()
        if key in reference and tuple(reference[key].shape) != shape
    ]
    if problems:
        raise ValueError(
            f"{path} の重みが、重ねるモデルと合いません: {listed(problems)}。"
            "学習したときと同じ作り方のモデルに重ねてください。"
        )

    # 省いた重みが違うと, エラーにならずに出力だけが変わるので確認
    changed = [
        key for key, record in omitted.items()
        if weight_record(reference[key]) != record
    ] if check_base else []
    if changed:
        raise ValueError(
            f"元のモデルの重みが、学習したときと違います: {listed(changed)}。"
            "学習したときと同じ元のモデル (名前とリビジョン、重みの型) に"
            "重ねてください。"
        )

    # 残した重みだけを読み込み, 結果を返却
    model.load_state_dict(weights, strict=False)
    report = {"loaded": list(weights), "omitted": list(omitted)}

    return report
