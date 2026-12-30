# 1 件の値が範囲全体の図になる使う値の, 図の軸の部分. 始めの温度の並びから棒全体の
# 温度を求める式などは, 範囲を分けた点を 1 件ごとに並べる長い式に書き換えて渡され
# る. 書き換える前の式 (written) と, どの軸で何の座標が動くか (axes) を読み, 見本の
# 説明と図の横軸に出す
from typing import Any, Mapping, NamedTuple, Optional, Sequence

import numpy as np

from ml_modelcontrol.formula.syntax import FormulaError

# axes の 1 行に書く項目
AXIS_KEYS = ("name", "low", "high", "count")


class Axis(NamedTuple):
    # 図の軸 1 つ. 座標の名前, 範囲の下限と上限, 等間隔に並ぶ点の数
    name: str
    low: float
    high: float
    count: int


def axes_of(item: Mapping) -> list[Axis]:
    """
    使う値の設定から, 図の軸を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定

    Returns
    ----------
    axes: list[Axis]
        1 件の値の後ろの軸から順に対応する軸 (書いていなければ空)

    Raises
    ----------
    FormulaError
        書き方が違う場合
    """
    rows = item.get("axes")
    if rows is None:
        return []
    fine = isinstance(rows, (list, tuple)) and all(map(is_axis, rows))
    if not fine or not rows:
        raise FormulaError(
            "axes には、図の軸ごとに [{name: x, low: 0, high: 1, count: 128}] の"
            "ように、座標の名前、範囲、点の数を書いてください。"
        )
    axes = [Axis(*(row[key] for key in AXIS_KEYS)) for row in rows]

    return axes


def is_axis(row: Any) -> bool:
    """
    図の軸 1 つの書き方が合っているかを返す関数

    Parameters
    ----------
    row: Any
        axes の 1 行

    Returns
    ----------
    fine: bool
        合っていれば True
    """
    fine = isinstance(row, Mapping) and {*row} == {*AXIS_KEYS} and all(
        isinstance(row[key], (int, float)) and not isinstance(row[key], bool)
        for key in ("low", "high")
    ) and row["low"] < row["high"] and (
        type(row["count"]) is int and row["count"] > 1
    ) and isinstance(row["name"], str) and bool(row["name"])

    return fine


def check_axes(axes: Sequence[Axis], shape: Sequence[int]) -> None:
    """
    図の軸の点の数が, 計算した値の形と合うかを確かめる関数

    Parameters
    ----------
    axes: Sequence[Axis]
        図の軸 (無ければ空)
    shape: Sequence[int]
        1 件の値の形

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        合わない場合
    """
    counts = [axis.count for axis in axes]
    if counts and [*shape][-len(counts):] != counts:
        raise FormulaError(
            f"axes に書いた点の数 ({' x '.join(map(str, counts))}) が、1 件の値の"
            f"形 ({' x '.join(map(str, shape)) or '1 つの数'}) の後ろの軸と合いま"
            "せん。"
        )


def moves_text(axes: Sequence[Axis], ways: Sequence[str]) -> str:
    """
    どの向きに何の座標が動くかの文を返す関数

    Parameters
    ----------
    axes: Sequence[Axis]
        図の軸 (無ければ空)
    ways: Sequence[str]
        図の後ろの軸から順に対応する, 向きの言葉 (上から下へ など)

    Returns
    ----------
    text: str
        文 (図の軸が無いか, 向きの数より多ければ空)
    """
    if not axes or len(axes) > len(ways):
        return ""
    text = "、".join(
        f"{way} {axis.name} が {axis.low:g} から {axis.high:g} まで"
        for way, axis in zip(ways[-len(axes):], axes)
    ) + "動きます。"

    return text


def range_text(axes: Sequence[Axis]) -> str:
    """
    形を調べた範囲の文を返す関数

    Parameters
    ----------
    axes: Sequence[Axis]
        x, y, z の順の軸

    Returns
    ----------
    text: str
        文. 座標の名前が x, y, z と違えば, 対応も書く
    """
    ranges = "、".join(
        f"{letter if axis.name == letter else f'{letter} ({axis.name})'} が "
        f"{axis.low:.4g} から {axis.high:.4g}"
        for letter, axis in zip("xyz", axes)
    )
    parts = [f"{axis.count - 1}" for axis in axes]
    each = f"軸 1 つにつき {parts[0]} に" if len({*parts}) == 1 else (
        f"順に {'、'.join(parts)} に"
    )
    text = f"{ranges} の範囲を、{each}分けて調べました。"

    return text


def spots_of(axes: Sequence[Axis], count: int) -> Optional[list[float]]:
    """
    線の図の横軸にする, 座標の値を返す関数

    Parameters
    ----------
    axes: Sequence[Axis]
        図の軸 (無ければ空)
    count: int
        線の図の点の数

    Returns
    ----------
    spots: Optional[list[float]]
        座標の値 (図の軸が 1 つでないか, 点の数が違えば None)
    """
    if len(axes) != 1 or axes[0].count != count:
        return None
    spots = np.linspace(axes[0].low, axes[0].high, count).tolist()

    return spots
