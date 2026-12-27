import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np

# torch は値をテンソルにするときだけに使用 (書き方の確認は torch を読まずに
# 済ませる. 画面が, 探す前に書き方を確認できるように)
if TYPE_CHECKING:
    import torch

# 決めるものの種類と, 画面に出す名前
KIND_NAMES = {
    "order": "順番", "integer": "整数", "binary": "するかしないか",
    "choice": "番号の選択", "real": "連続の値"
}

# 種類ごとに, shape のほかに書く項目
KIND_KEYS = {
    "order": ("size",), "integer": ("low", "high"), "binary": (),
    "choice": ("size",), "real": ("low", "high")
}

# 整数の大きさの上限. 式には float32 で渡すので, 1 の違いを表せる 2 の 24 乗
# までにする
MAX_INTEGER = 2 ** 24

# 決めるものの数の上限 (書き間違えた大きさで, メモリを使い切らないように)
MAX_ELEMENTS = 100_000


@dataclass(frozen=True)
class Variable:
    # 名前, 種類, 並びの形, 下限, 上限 (order と choice は 0 から size - 1).
    # 下限と上限は, 要素ごとに違えば, 要素の順に並べた数
    name: str
    kind: str
    shape: tuple[int, ...]
    low: Union[float, tuple[float, ...]]
    high: Union[float, tuple[float, ...]]

    @property
    def count(self) -> int:
        """
        同じ名前で決めるものの数を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            並びの形の要素の数 (order では, 並べ替えの本数)
        """
        count = math.prod(self.shape)

        return count

    def ends(self, index: int) -> tuple[float, float]:
        """
        要素の下限と上限を返す関数

        Parameters
        ----------
        index: int
            要素の番号

        Returns
        ----------
        ends: tuple[float, float]
            下限と上限 (両端を含む)
        """
        low, high = (
            limit[index] if isinstance(limit, tuple) else limit
            for limit in (self.low, self.high)
        )

        return low, high

    @property
    def size(self) -> int:
        """
        並べ替える数か, 選ぶ番号の数を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        size: int
            order は 1 本の並べ替えの長さ, choice は選べる番号の数
        """
        size = int(self.high) + 1

        return size

    @property
    def elements(self) -> int:
        """
        動かせる要素の数を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        elements: int
            order は並べ替えの長さと本数の積, 他は並びの形の要素の数
        """
        elements = self.count * (self.size if self.kind == "order" else 1)

        return elements


def to_integer(value: Any, label: str) -> int:
    """
    整数で書く項目を確認する関数

    Parameters
    ----------
    value: Any
        項目の値
    label: str
        エラーの文に出す, 決めるものと項目の名前

    Returns
    ----------
    checked: int
        整数の値
    """
    # 真偽値と, 整数でない値はエラー
    try:
        if isinstance(value, bool):
            raise TypeError
        checked = operator.index(value)
    except TypeError:
        raise ValueError(
            f"{label} は整数にしてください ({value!r})。"
        ) from None

    return checked


def to_number(value: Any, label: str) -> float:
    """
    数で書く項目を確認する関数

    Parameters
    ----------
    value: Any
        項目の値
    label: str
        エラーの文に出す, 決めるものと項目の名前

    Returns
    ----------
    checked: float
        有限の数
    """
    # 真偽値, 文字列, 無限大, 数でない値はエラー
    try:
        if isinstance(value, (bool, str)):
            raise TypeError
        checked = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{label} は数にしてください ({value!r})。"
        ) from None
    if not math.isfinite(checked):
        raise ValueError(f"{label} は有限の数にしてください ({value!r})。")

    return checked


def check_shape(value: Any, name: str) -> tuple[int, ...]:
    """
    決めるものの並びの形を確認する関数

    Parameters
    ----------
    value: Any
        並びの形 (1 つだけ決める場合は空)
    name: str
        決めるものの名前

    Returns
    ----------
    shape: tuple[int, ...]
        1 以上の整数の並び
    """
    # 整数 1 つと, 文字列は並びの形として受け付けない
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(
            f"{name} の shape は [3, 4] のような整数の並びにしてください "
            f"({value!r})。"
        )
    shape = tuple(to_integer(item, f"{name} の shape") for item in value)
    if any(item < 1 for item in shape):
        raise ValueError(
            f"{name} の shape は 1 以上の整数にしてください ({value!r})。"
        )

    return shape


def check_limits(spec: Mapping, kind: str, name: str) -> tuple:
    """
    決めるものが取れる値の下限と上限を確認する関数

    Parameters
    ----------
    spec: Mapping
        決めるもの 1 つの説明
    kind: str
        決めるものの種類
    name: str
        決めるものの名前

    Returns
    ----------
    limits: tuple
        下限と上限 (両端を含む). 要素ごとに違えば, 要素の順に並べた数
    """
    # 並べ替えと番号の選択は 0 から size - 1 まで, するかしないかは 0 と 1
    if kind in ("order", "choice"):
        size = to_integer(spec["size"], f"{name} の size")
        if size < 2:
            raise ValueError(
                f"{name} の size は 2 以上にしてください ({size})。"
            )
        return 0, size - 1
    if kind == "binary":
        return 0, 1

    # 整数と連続の値は, 書いた下限と上限
    shape = check_shape(spec.get("shape") or (), name)
    low, high = (check_limit(spec[key], kind, shape, f"{name} の {key}")
                 for key in ("low", "high"))
    pairs = np.broadcast_arrays(np.asarray(low), np.asarray(high))
    for bottom, top in zip(*(ends.reshape(-1).tolist() for ends in pairs)):
        if bottom >= top:
            raise ValueError(
                f"{name} の low は high より小さくしてください "
                f"({bottom} と {top})。決まっている値は、決めるものに入れませ"
                "ん。"
            )
        if kind == "integer" and max(abs(bottom), abs(top)) > MAX_INTEGER:
            raise ValueError(
                f"{name} の整数の範囲は、-{MAX_INTEGER} から {MAX_INTEGER} ま"
                "でにしてください。円を千円にするなど、単位を大きくすると収ま"
                "ります。"
            )

    return low, high


def check_limit(
    value: Any, kind: str, shape: tuple[int, ...], label: str
) -> Union[float, tuple[float, ...]]:
    """
    下限か上限を, 1 つの数か, 要素の順に並べた数にする関数

    Parameters
    ----------
    value: Any
        書いた値. 1 つの数か, 並びの形に合う数の並び (後ろの軸の分だけ書け
        ば, 前の軸では同じ数を使う)
    kind: str
        決めるものの種類 (integer か real)
    shape: tuple[int, ...]
        並びの形
    label: str
        エラーの文に出す, 決めるものと項目の名前

    Returns
    ----------
    limit: Union[float, tuple[float, ...]]
        全ての要素に使う数か, 要素の順に並べた数
    """
    convert = to_integer if kind == "integer" else to_number
    if not isinstance(value, (list, tuple, np.ndarray)):
        return convert(value, label)
    try:
        table = np.broadcast_to(np.array(value, dtype=object), shape)
    except ValueError:
        raise ValueError(
            f"{label} の並びの形が、決めるものの形 {list(shape)} に合いませ"
            f"ん ({value!r})。"
        ) from None
    limit = tuple(convert(item, label) for item in table.reshape(-1).tolist())

    return limit


def check_variables(variables: Any) -> dict[str, Variable]:
    """
    決めるものの書き方を確認する関数 (PyTorch を読み込まずに使える)

    Parameters
    ----------
    variables: Any
        名前をキーにした, 決めるものの説明. 説明は kind (種類), shape (並びの
        形, 1 つだけなら書かない) と, 種類ごとの項目を持つ辞書.
        order (0 から size - 1 の並べ替え) と choice (0 から size - 1 の番号)
        は size, integer と real は low と high (両端を含む), binary は
        他の項目を書かない

    Returns
    ----------
    checked: dict[str, Variable]
        名前をキーにした, 決めるもの
    """
    # 1 つも無い場合はエラー
    if not isinstance(variables, Mapping) or not variables:
        raise ValueError("決めるものを 1 つ以上書いてください。")

    # 名前ごとに, 種類と項目の過不足, 値の範囲を確認
    checked = {}
    for name, spec in variables.items():
        if not isinstance(name, str):
            raise ValueError(
                f"決めるものの名前は文字列にしてください ({name!r})。"
            )
        if not isinstance(spec, Mapping):
            raise ValueError(f"{name} の説明は辞書にしてください ({spec!r})。")
        kind = spec.get("kind")
        if not isinstance(kind, str) or kind not in KIND_KEYS:
            names = "、".join(KIND_KEYS)
            raise ValueError(
                f"{name} の kind は {names} のどれかにしてください ({kind!r})。"
            )
        needed = KIND_KEYS[kind]
        missing = [key for key in needed if spec.get(key) is None]
        if missing:
            raise ValueError(
                f"{name} ({KIND_NAMES[kind]}) に {'、'.join(missing)} を"
                "書いてください。"
            )
        extra = [
            str(key) for key in spec if key not in ("kind", "shape", *needed)
        ]
        if extra:
            raise ValueError(
                f"{name} ({KIND_NAMES[kind]}) に {'、'.join(extra)} は"
                "書けません。"
            )
        shape = check_shape(spec.get("shape") or (), name)
        low, high = check_limits(spec, kind, name)
        checked[name] = Variable(name, kind, shape, low, high)

    # 決めるものの数の合計が上限を超える場合はエラー
    total = sum(variable.elements for variable in checked.values())
    if total > MAX_ELEMENTS:
        raise ValueError(
            f"決めるものは合わせて {MAX_ELEMENTS} 個までにしてください "
            f"({total} 個)。"
        )

    return checked


def random_batch(
    variables: dict[str, Variable], rng: np.random.Generator, count: int
) -> dict[str, np.ndarray]:
    """
    無作為に選んだ組を, まとめて作る関数

    Parameters
    ----------
    variables: dict[str, Variable]
        決めるもの
    rng: np.random.Generator
        乱数生成器
    count: int
        作る組の数

    Returns
    ----------
    batch: dict[str, np.ndarray]
        名前ごとの値. 1 つ目の次元が組, 2 つ目の次元が要素 (order は
        2 つ目が本数, 3 つ目が並べ替えの中の位置)
    """
    # 範囲の中で, どの値も同じ確率で選択 (要素ごとに違う下限と上限は, 2 つ目
    # の次元に合う並びで渡す)
    batch = {}
    for name, variable in variables.items():
        shape = (count, variable.count)
        if variable.kind == "order":
            rows = np.broadcast_to(
                np.arange(variable.size), (*shape, variable.size)
            )
            batch[name] = rng.permuted(rows, axis=-1)
        elif variable.kind == "real":
            batch[name] = rng.uniform(variable.low, variable.high, shape)
        else:
            batch[name] = rng.integers(
                variable.low, variable.high, shape, endpoint=True
            )

    return batch


def to_values(
    variables: dict[str, Variable], arrays: dict[str, np.ndarray]
) -> dict[str, "torch.Tensor"]:
    """
    組の値を, 式に渡すテンソルにする関数

    order と choice は添字に使えるように int64, 他は行列の積や平均に使える
    ように既定の浮動小数の型にする

    Parameters
    ----------
    variables: dict[str, Variable]
        決めるもの
    arrays: dict[str, np.ndarray]
        名前ごとの値. 先頭に組の次元を持つ場合は, その次元を残す

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前ごとの, 並びの形のテンソル (order は最後に並べ替えの次元)
    """
    import torch

    # 組の次元があれば残し, 要素の次元を並びの形に変換
    values = {}
    for name, variable in variables.items():
        array = arrays[name]
        tail = 2 if variable.kind == "order" else 1
        lead = array.shape[:array.ndim - tail]
        shape = lead + variable.shape + array.shape[array.ndim - tail + 1:]
        tensor = torch.from_numpy(array.reshape(shape).copy())
        if variable.kind not in ("order", "choice"):
            tensor = tensor.to(torch.get_default_dtype())
        values[name] = tensor

    return values
