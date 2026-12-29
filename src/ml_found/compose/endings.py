# 値を直接求める課題で, 答えに届く前に学習が終わったかを調べる部分. 学習の途中
# の求める値を 1 回だけ写しておき, 学習の後の値と比べる. 学習の計算は変えない
from typing import (
    TYPE_CHECKING, Any, Iterable, NamedTuple, Optional, Sequence
)

import torch

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 学習がこの割合だけ進んだときの値を写す. 半分だと, その後で答えに届いた課題も
# 途中とみなし, 0.7 からだと, 学習率が小さくて動かないだけの課題を見逃した
SINCE = 0.6

# 写した後に求める値が動いた量 (範囲を -1 から 1 に直した値の, 二乗平均の平方根)
# と, 読む値の変わった割合. 両方がこれより大きければ, 動いている途中とみなす.
# 届いている課題では, 動いた量が 0.004 以下か, 変わった割合が 0.5% 以下だった
MOVED = 0.01
CHANGED = 0.01

# 0 に近づく値 (残ったずれなど) は割合では比べられないので, 最初のエポックの値の
# この割合より小さい変わり方は, 変わっていないとみなす
SMALL = 1e-3

# 写した後に答えに届いて止まった課題を除くために, 残りの後ろ半分でも, 上の 2 つに
# この割合を掛けた量より大きく変わっているかを見る
LATE = 0.1


class Midway(NamedTuple):
    """
    学習の途中で写した求める値

    epoch は写したエポック, values は名前から, 範囲を直した値
    """

    epoch: int
    values: dict[str, torch.Tensor]


class Ending(NamedTuple):
    """
    動いている途中で学習が終わったかの読み方

    note は結果の読み方の文, rows は動いていた値の行. 途中でなければどちらも空
    """

    note: str = ""
    rows: Sequence[dict[str, Any]] = ()


def midway_of(composer: "Composer") -> Optional[Midway]:
    """
    学習が SINCE まで進んでいれば, 求める値を写す関数

    Parameters
    ----------
    composer: Composer
        学習中の Composer

    Returns
    ----------
    midway: Optional[Midway]
        写した値. SINCE より前か, モデルを使う課題では None
    """
    if composer.epoch < SINCE * composer.end_epoch \
            or composer.composition.settings["models"]:
        return None
    midway = Midway(composer.epoch, {
        name: value.detach().clone() for name, value
        in composer.model.unknowns.scaled.items()
    })

    return midway


def is_steady(composer: "Composer", data: Iterable[str]) -> bool:
    """
    学習の終わりに, 求める値がまだ動いているかを調べられる課題かを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    steady: bool
        モデル, 点, データ, 乱数を使う課題は, 答えに届いても値が揺れるので
        False. 条件だけの課題も, 守れていればその値が答えなので False
    """
    composition, joint = composer.composition, composer.model
    moving = composition.moving(data)
    if any(composition.uses(term.formula) & moving
           for term in composition.terms.values()):
        return False
    leader = 0 if composer.starts is None else int(joint.unknowns.leader)
    pressures = joint.pressures
    steady = set(composition.terms) != set(pressures) or any(
        bool(item.broken()[leader]) for item in pressures.values()
    )

    return steady


def gave_up(composer: "Composer") -> bool:
    """
    強さを上げてやり直しても守れない条件が残ったかを返す関数

    エポックを増やしても守れないので, 条件の文だけを伝える

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    gave_up: bool
        残っていれば True
    """
    joint = composer.model
    leader = 0 if composer.starts is None else int(joint.unknowns.leader)
    gave_up = any(
        bool(item.broken()[leader] and item.raised()[leader])
        for item in joint.pressures.values()
    )

    return gave_up


def has_moved(composer: "Composer", midway: Midway) -> bool:
    """
    求める値のどれかが, 写した後に動いたかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    midway: Midway
        学習の途中で写した値

    Returns
    ----------
    moved: bool
        動いた量が MOVED より大きいものがあれば True
    """
    unknowns, moved = composer.model.unknowns, False
    for name, value in unknowns.scaled.items():
        gap = value.detach() - midway.values[name].to(value.device)
        # 始めの値の違う組を同時に解いたときは, 答えに使う組だけを見る
        if composer.starts is not None:
            gap = gap[int(unknowns.leader)]
        moved = moved or float(gap.abs().square().mean().sqrt()) > MOVED

    return moved


def nearest(points: list[tuple[int, float]], epoch: float) -> float:
    """
    エポックに一番近い記録の値を返す関数

    検証を何エポックかごとにする課題では, 写したエポックの記録が無い

    Parameters
    ----------
    points: list[tuple[int, float]]
        エポックと値の並び
    epoch: float
        探すエポック

    Returns
    ----------
    value: float
        値
    """
    _, value = min(points, key=lambda point: abs(point[0] - epoch))

    return value


def is_changed(
    before: float, after: float, first: float, part: float = 1.0
) -> bool:
    """
    読む値が変わったとみなすかを返す関数

    Parameters
    ----------
    before: float
        前の値
    after: float
        後の値
    first: float
        最初のエポックの値
    part: float = 1.0
        境に掛ける割合

    Returns
    ----------
    changed: bool
        変わったとみなすなら True
    """
    size = max(abs(before), abs(after))
    changed = abs(after - before) > part * max(CHANGED * size,
                                               SMALL * abs(first))

    return changed


def changed_reading(
    composer: "Composer", start: int
) -> Optional[dict[str, Any]]:
    """
    学習の終わりに一番大きい割合で変わった, 読む値を返す関数

    確認に使う値を先に見て, 変わったものが無ければ, 小さくする式の値を見る

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    start: int
        求める値を写したエポック

    Returns
    ----------
    reading: Optional[dict[str, Any]]
        名前, 値の種類, 写したエポックと最後のエポック, それぞれの値 (無けれ
        ば None)
    """
    composition, records = composer.composition, composer.history.records
    end = records[-1]["epoch"]
    costs = [name for name in composition.terms
             if name not in composer.model.pressures]
    for kind, names in (("確認に使う値", composition.measures),
                        ("小さくする値", costs)):
        found = []
        for name in names:
            key = f"valid/{name}"
            points = [(row["epoch"], row[key]) for row in records
                      if key in row]
            if not points:
                continue
            before, late, after = (nearest(points, epoch) for epoch
                                   in (start, (start + end) / 2, end))
            first = points[0][1]
            if is_changed(before, after, first) \
                    and is_changed(late, after, first, LATE):
                share = abs(after - before) / max(abs(before), abs(after))
                found.append((share, name, before, after))
        if found:
            _, name, before, after = max(found)
            reading = {"name": name, "kind": kind, "since": start,
                       "until": end, "before": before, "after": after}

            return reading

    return None


def moving_ending(composer: "Composer", data: Iterable[str]) -> Ending:
    """
    求める値が, 動いている途中で学習が終わったかの読み方を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    ending: Ending
        読み方 (途中でなければ空)
    """
    midway = composer.midway
    # 写す前の時点を答えに選んだ課題では, 後の動きは答えと関係が無い
    best = composer.checkpoint.best_epoch
    if midway is None or 0 < best <= midway.epoch \
            or not is_steady(composer, data) or gave_up(composer) \
            or not has_moved(composer, midway):
        return Ending()
    reading = changed_reading(composer, midway.epoch)
    if reading is None:
        return Ending()
    ending = Ending(
        "求める値が動いている途中で学習が終わったので、答えに届いていないかもし"
        f"れません。学習の終わりの 4 割で、{reading['name']} が "
        f"{reading['before']:.4g} から {reading['after']:.4g} に変わっていま"
        "す。エポックを増やして学習し直してください。", [reading]
    )
    composer.logger.warning(ending.note)

    return ending
