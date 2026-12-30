# 座標の式を格子の点で計算したときに, 1 マスより細くて見落とす所を探す部分
import itertools

import numpy as np


def doubtful_cells(values: np.ndarray) -> np.ndarray:
    """
    角の値の符号はそろっているのに, 中で符号が替わる見込みのあるマスを返す関数

    マスより薄い板や細い棒は, 格子の点の値だけでは見つからない. 角の値を, マスの
    外側の隣の点からの傾きで真ん中まで伸ばし, 符号が替わるマスを選ぶ

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値 (3 つか 2 つの軸)

    Returns
    ----------
    cells: np.ndarray
        (マスの数, 軸の数) の, マスの始めの角の番号
    """
    size = [length - 1 for length in values.shape]
    lows = np.full(size, np.inf, dtype=values.dtype)
    highs = -lows
    guess_lows, guess_highs = lows.copy(), highs.copy()

    # 値にならない点と無限大の点の周りは, 傾きが分からないので選ばない
    values = np.where(np.isfinite(values), values, np.nan)
    wide = np.pad(values, 1, mode="reflect", reflect_type="odd")
    for corner in itertools.product((0, 1), repeat=values.ndim):
        guess = values.copy()
        for axis, side in enumerate(corner):
            # 角から見て, マスと反対の側の隣の点
            beyond = [slice(1, -1)] * values.ndim
            beyond[axis] = slice(2, None) if side else slice(0, -2)
            guess += (values - wide[tuple(beyond)]) / 2
        part = tuple(slice(side, length + side)
                     for side, length in zip(corner, size))
        lows = np.minimum(lows, values[part])
        highs = np.maximum(highs, values[part])
        guess_lows = np.minimum(guess_lows, guess[part])
        guess_highs = np.maximum(guess_highs, guess[part])
    cells = np.argwhere(((lows > 0) & (guess_lows < 0))
                        | ((highs < 0) & (guess_highs > 0)))

    return cells


def corner_ends(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    マスごとの, 角の値の最小と最大を返す関数

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値

    Returns
    ----------
    ends: tuple[np.ndarray, np.ndarray]
        最小と最大 (値にならない角があるマスは NaN)
    """
    lows = highs = values
    for axis in range(values.ndim):
        low, high = (np.moveaxis(part, axis, 0) for part in (lows, highs))
        lows = np.moveaxis(np.minimum(low[:-1], low[1:]), 0, axis)
        highs = np.moveaxis(np.maximum(high[:-1], high[1:]), 0, axis)

    return lows, highs


def hidden_cells(
    values: np.ndarray, gaps: np.ndarray, count: int
) -> np.ndarray:
    """
    整数になる式で, 中に別の番号が隠れているかを調べるマスを選ぶ関数

    番号は境目で急に変わるので, 値の傾きからは, マスより細い所を探せない. 違う番
    号の境目を先に選び, 残りは全体から乱数で選ぶ

    Parameters
    ----------
    values: np.ndarray
        格子の点ごとの値 (中で負)
    gaps: np.ndarray
        格子の点ごとの, 左と右の差
    count: int
        選ぶマスの数の上限

    Returns
    ----------
    cells: np.ndarray
        (マスの数, 軸の数) の, マスの始めの角の番号. 角は全て中か, 全て外
    """
    even = np.equal(*corner_ends(values))
    edge = even & np.not_equal(*corner_ends(gaps))
    draws = np.random.default_rng(0)
    first = draws.permutation(np.argwhere(edge))[:count]
    others = draws.integers(0, even.shape, (count - len(first), gaps.ndim))
    cells = np.concatenate([first, others[even[tuple(others.T)]]])

    return cells
