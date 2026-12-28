# 式の形を決めた後に, 式の中の数を合わせる値に合わせる計算. 全体に掛ける数と
# 足す数は 1 回で解き, 中の数は Levenberg-Marquardt 法で少しずつ動かす
from collections.abc import Sequence
from typing import NamedTuple, Optional

import numpy as np

from ml_found.search.trees import (
    NUMBER_POWERS, Node, is_finite, numbers_of, values_of, with_numbers
)

# 中の数を動かす回数の上限と, 1 回の中で動かす幅を狭め直す回数の上限
ROUNDS = 12
RETRIES = 5

# 始めの数で計算できないときに, 数を引き直す回数の上限
REDRAWS = 8

# 値の散らばりが平均に対してこの割合より小さい式は, 行によらず同じ値とみなす
# (差がほとんど丸めになり, 大きな数を掛けて引くだけの式が選ばれるため)
FLAT = 1e-7


class Fit(NamedTuple):
    # ずれの 2 乗の平均, 全体に掛ける数, 足す数, 中の数を合わせた式の木
    loss: float
    scale: float
    shift: float
    node: Node


class Solved(NamedTuple):
    # 中の数を決めたときの, 一番良い Fit の値と, 式の値, 傾き, 行ごとのずれ
    loss: float
    scale: float
    shift: float
    value: np.ndarray
    slope: Optional[np.ndarray]
    gap: np.ndarray


def solved(
    node: Node, numbers: np.ndarray, columns: Sequence[np.ndarray],
    target: np.ndarray
) -> Optional[Solved]:
    """
    中の数を決めた式に, 掛ける数と足す数を合わせる関数

    Parameters
    ----------
    node: Node
        式の木
    numbers: np.ndarray
        中の数
    columns: Sequence[np.ndarray]
        列ごとの値
    target: np.ndarray
        合わせる値

    Returns
    ----------
    found: Optional[Solved]
        合わせた結果 (計算できない行があれば None)
    """
    value, slope = values_of(
        with_numbers(node, iter(numbers)), columns, len(numbers)
    )
    if not is_finite(value):
        return None
    value = np.broadcast_to(value, target.shape)

    # 掛ける数と足す数は, 平均からの差の比で計算
    middle, level = value.mean(), target.mean()
    spread = value - middle
    power = (spread ** 2).mean()
    if not np.isfinite(power):
        return None
    scale = 0.0
    if power > (FLAT * middle) ** 2:
        scale = float((spread * (target - level)).mean() / power)
    shift = float(level - scale * middle)
    gap = scale * value + shift - target
    loss = float((gap ** 2).mean())
    if not np.isfinite(loss):
        return None
    found = Solved(loss, scale, shift, value, slope, gap)

    return found


def fit_numbers(
    node: Node, columns: Sequence[np.ndarray], target: np.ndarray,
    rng: np.random.Generator
) -> Optional[Fit]:
    """
    掛ける数, 足す数, 式の中の数を, 合わせる値に合わせる関数

    Parameters
    ----------
    node: Node
        式の木 (中の数は始めの値に使う)
    columns: Sequence[np.ndarray]
        列ごとの値
    target: np.ndarray
        合わせる値
    rng: np.random.Generator
        始めの数で計算できないときに, 数を引き直す乱数生成器

    Returns
    ----------
    fit: Optional[Fit]
        合わせた結果 (どの数でも計算できなければ None)
    """
    numbers = np.array(numbers_of(node))
    count = len(numbers)
    with np.errstate(all="ignore"):
        now = solved(node, numbers, columns, target)
        for _ in range(REDRAWS if count else 0):
            if now is not None:
                break
            numbers = rng.choice((-1.0, 1.0, 1.0), count) * 10 ** rng.uniform(
                *NUMBER_POWERS, count
            )
            now = solved(node, numbers, columns, target)
        if now is None:
            return None
        if count:
            numbers, now = moved(node, numbers, now, columns, target)
    fit = Fit(now.loss, now.scale, now.shift,
              with_numbers(node, iter(numbers)))

    return fit


def moved(
    node: Node, numbers: np.ndarray, now: Solved,
    columns: Sequence[np.ndarray], target: np.ndarray
) -> tuple[np.ndarray, Solved]:
    """
    式の中の数を, ずれが小さくなる向きに動かす関数

    Parameters
    ----------
    node: Node
        式の木
    numbers: np.ndarray
        始めの数
    now: Solved
        始めの数での結果
    columns: Sequence[np.ndarray]
        列ごとの値
    target: np.ndarray
        合わせる値

    Returns
    ----------
    result: tuple[np.ndarray, Solved]
        動かした数と, その結果
    """
    damping = 1e-2
    for _ in range(ROUNDS):
        if now.loss == 0 or not is_finite(now.slope):
            break

        # 掛ける数と足す数も一緒に動くとして, 中の数を動かす幅を計算
        slopes = np.vstack([
            now.value, np.ones_like(target),
            np.broadcast_to(now.scale * now.slope,
                            (len(numbers), len(target)))
        ])
        curve, slope = slopes @ slopes.T, slopes @ now.gap
        size = np.diag(np.diag(curve) + np.finfo(float).tiny)
        better = None
        for _ in range(RETRIES):
            try:
                step = np.linalg.solve(curve + damping * size, slope)
            except np.linalg.LinAlgError:
                break
            tried = solved(node, numbers - step[2:], columns, target)
            if tried is not None and tried.loss < now.loss:
                better = tried
                break
            damping *= 6
        if better is None:
            break

        # 良くなった分がわずかになれば終了
        numbers, damping = numbers - step[2:], damping * 0.2
        enough = now.loss - better.loss < 1e-6 * now.loss
        now = better
        if enough:
            break

    return numbers, now
