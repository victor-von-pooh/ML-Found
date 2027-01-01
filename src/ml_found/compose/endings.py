# 値が良くなる途中で学習が終わったかを調べる部分. 値を直接求める課題では学習の途
# 中の値を 1 回写して後の値と比べ, モデルを学習する課題では確認に使う値の記録を見
# る. モデルと一緒に求める数は, エポックごとに写して動きの向きを見る
import ast
import math
import statistics
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, NamedTuple, Optional, Sequence
)

import torch

from ml_found.compose.definition import learned_models
from ml_found.compose.splitting import DIVIDING

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer
    from ml_found.compose.definition import Composition, Term
    from ml_found.compose.parts import Unknowns

# 学習がこの割合だけ進んだときの値を写す
SINCE = 0.6

# 写した後に求める値が動いた量と, 読む値の変わった割合. 両方がこれより大きけれ
# ば, 動いている途中とみなす
MOVED = 0.01
CHANGED = 0.01

# 0 に近づく値は割合では比べられないので, 最初のエポックの値のこの割合より小さい
# 変わり方は, 変わっていないとみなす
SMALL = 1e-3

# 写した後に止まった課題を除くために, 残りの後ろ半分でも上の 2 つにこの割合を掛
# けた量より大きく変わっているかを見る
LATE = 0.1

# モデルを学習する課題で, 値を見始める所 (学習の長さの割合)
GROWTH_SINCE = 0.4

# その後に値が良くなった量が, 値の大きさのこの割合以上なら, 良くなり続けている途
# 中とみなす
GROWN = 0.03

# 最初の記録から良くなった量の, この割合より小さい良くなり方は数えない
TRIVIAL = 0.002

# 良くなった量が, 揺れ (直線を当てはめた残りの標準偏差) のこの倍に届かなければ,
# たまたまとみなす
SHAKEN = 2

# 値を見るのに要る記録の数と, 前と後の値をならす記録の数の下限と割合
FEWEST = 10
SMOOTHED = 3
SMOOTHED_SHARE = 0.05

# モデルやデータと一緒に求める数の動きを見る区間の境 (学習の長さの割合)
DRIFT_MARKS = (0.4, 0.55, 0.7, 0.85, 1)

# 区間で動いた量が, その間の学習率の合計のこの割合以上なら, 押され続けているとみ
# なす
PUSHED = 0.4

# 揺れているだけの値でも更新が少ないと一方向に進むので, 散らばり
# (1 / sqrt(更新の回数)) のこの倍より小さい動きは数えない
WANDERED = 3


class Midway(NamedTuple):
    """
    学習の途中で写した求める値

    - epoch: 写したエポック
    - values: 名前から, 範囲を直した値
    """

    epoch: int
    values: dict[str, torch.Tensor]


class Ending(NamedTuple):
    """
    値が動いているか, 良くなり続けている途中で学習が終わったかの読み方

    - note: 結果の読み方の文
    - rows: その値の行
    """

    note: str = ""
    rows: Sequence[dict[str, Any]] = ()


class Mark(NamedTuple):
    """
    エポックの終わりに写した, モデルやデータと一緒に求める数

    - epoch, steps: エポックと更新の回数
    - rates: 名前から, それまでの学習率の合計
    - values: 名前から, 範囲を直した値
    """

    epoch: int
    steps: int
    rates: dict[str, float]
    values: dict[str, torch.Tensor]


class Trail:
    """
    モデルやデータと一緒に求める数の, 学習の間の動きを残すもの
    """

    def __init__(self, unknowns: "Unknowns", watched: Iterable[str]):
        """
        写す値を決める関数

        Parameters
        ----------
        unknowns: Unknowns
            求める値
        watched: Iterable[str]
            写す値の名前
        """
        self.scaled = {name: unknowns.scaled[name] for name in watched}
        self.names = {id(value): name for name, value in self.scaled.items()}
        self.steps, self.rates = 0, dict.fromkeys(self.scaled, 0.0)
        self.marks: list[Mark] = []

    def count(self, optimizer: Any) -> None:
        """
        更新 1 回分の学習率を足す関数

        Parameters
        ----------
        optimizer: Any
            値を動かした Optimizer

        Returns
        ----------
        None
        """
        self.steps += 1
        for group in optimizer.param_groups:
            for param in group["params"]:
                name = self.names.get(id(param))
                if name is not None:
                    self.rates[name] += float(group["lr"])

    @torch.no_grad()
    def mark(self, epoch: int) -> None:
        """
        今の値を写す関数

        Parameters
        ----------
        epoch: int
            終わったエポック

        Returns
        ----------
        None
        """
        values = {}
        for name, value in self.scaled.items():
            parts = torch.view_as_real(value) if value.is_complex() else value
            values[name] = parts.flatten().to("cpu", copy=True)
        self.marks.append(Mark(epoch, self.steps, dict(self.rates), values))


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


def is_shaken(composition: "Composition", data: Iterable[str]) -> bool:
    """
    答えに届いた後も, 求める値が揺れる課題かを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    shaken: bool
        揺れる課題なら True
    """
    moving = composition.moving(data)
    shaken = any(composition.uses(term.formula) & moving
                 for term in composition.terms.values())

    return shaken


def moves_model(composition: "Composition", term: "Term") -> bool:
    """
    式の値を小さくするときに, 学習するモデルも動くかを返す関数

    stop で囲んだ部分のモデルは動かない

    Parameters
    ----------
    composition: Composition
        並べた行
    term: Term
        小さくする式か, 満たす式

    Returns
    ----------
    moves: bool
        動くモデルがあれば True
    """
    learned = [name for name
               in learned_models(composition.settings["models"])
               if term.moves is None or name in term.moves]
    waiting, seen = [term.formula.tree], set()
    while waiting:
        tree = waiting.pop()
        name = tree.func.id if isinstance(tree, ast.Call) else (
            tree.id if isinstance(tree, ast.Name) else None
        )
        if name in learned:
            return True
        if isinstance(tree, ast.Call) and name != "stop":
            waiting += [*tree.args, *(item.value for item in tree.keywords)]
        elif name is None:
            waiting += ast.iter_child_nodes(tree)
        elif isinstance(tree, ast.Name) and name not in seen:
            seen.add(name)
            waiting += [part for part, _
                        in composition.book.parts(name, None, "")]

    return False


def telling_names(
    composition: "Composition", unknowns: "Unknowns"
) -> list[str]:
    """
    使う人が答えの大きさを見当付けられる, 1 つの数の名前を集める関数

    モデルと一緒に動く式の中の値は, 始めの値や範囲を書けないので除く

    Parameters
    ----------
    composition: Composition
        並べた行
    unknowns: Unknowns
        求める値

    Returns
    ----------
    names: list[str]
        名前
    """
    names = [name for name, value in unknowns.scaled.items()
             if value.numel() == 1 and composition.remake is None]
    for term in composition.terms.values():
        if term.formula.relation != "==" and moves_model(composition, term):
            used = composition.uses(term.formula)
            names = [name for name in names if name not in used]

    return names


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
        調べられるなら True
    """
    composition, joint = composer.composition, composer.model
    if is_shaken(composition, data):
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
        # 組を同時に解いたときは, 答えに使う組だけを見る
        if composer.starts is not None:
            gap = gap[int(unknowns.leader)]
        moved = moved or float(gap.abs().square().mean().sqrt()) > MOVED

    return moved


def nearest(points: list[tuple[int, float]], epoch: float) -> float:
    """
    エポックに一番近い記録の値を返す関数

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

    確認に使う値を先に見て, 無ければ小さくする式の値を見る

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    start: int
        求める値を写したエポック

    Returns
    ----------
    reading: Optional[dict[str, Any]]
        名前, 値の種類, 写したエポックと最後のエポック, それぞれの値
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
    # 写す前の時点を答えに選んだなら, 後の動きは答えと関係が無い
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


def drifting_ending(composer: "Composer") -> Ending:
    """
    モデルやデータと一緒に求める数が, 同じ向きに動き続けたまま学習が終わったかの
    読み方を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    ending: Ending
        読み方 (途中でなければ空)
    """
    trail = composer.trail
    if trail is None or not trail.marks or gave_up(composer) or (
        type(composer.optimizer).__name__ not in DIVIDING
    ):
        return Ending()
    until = trail.marks[-1].epoch
    marks = [min(trail.marks, key=lambda mark: abs(mark.epoch - part * until))
             for part in DRIFT_MARKS]

    # 終わりの区間より前の時点を答えに選んだなら, 後の動きは関係が無い
    if 0 < composer.checkpoint.best_epoch <= marks[-3].epoch:
        return Ending()
    names = [name for name in trail.scaled if is_drifting(marks, name)]
    if not names:
        return Ending()
    ending = Ending(
        f"求める値の {'、'.join(names)} は学習の終わりまで同じ向きに動き続け"
        "たので、答えに届いていないかもしれません。始めの値 (start) を答えに近"
        "い値にするか、答えの入りそうな範囲を low と high に書いてください。",
        [{"name": name, "kind": "モデルやデータと一緒に求める値"}
         for name in names]
    )
    composer.logger.warning(ending.note)

    return ending


def is_drifting(marks: Sequence[Mark], name: str) -> bool:
    """
    求める数が, 続く区間のどれでも同じ向きに押され続けたかを返す関数

    Parameters
    ----------
    marks: Sequence[Mark]
        区間の境で写した値
    name: str
        求める値の名前

    Returns
    ----------
    drifting: bool
        押され続けていれば True
    """
    pushes = []
    for before, after in zip(marks, marks[1:]):
        room = after.rates[name] - before.rates[name]
        steps = after.steps - before.steps
        if room <= 0:
            return False
        push = (after.values[name] - before.values[name]) / room
        least = max(PUSHED, WANDERED / math.sqrt(steps))
        pushes.append(torch.where(push.abs() >= least, push.sign(), 0))
    start, end = marks[0].values[name], marks[-1].values[name]
    moved = (end - start).abs() > MOVED * end.abs().clamp(min=1)
    held = torch.stack(pushes).sum(0).abs() == len(pushes)
    drifting = bool((held & moved).any())

    return drifting


def goodness_of(
    side: Optional[str], known: Optional[float]
) -> Optional[Callable[[float], float]]:
    """
    確認に使う値を, 大きいほど良い数に直す関数を返す関数

    Parameters
    ----------
    side: Optional[str]
        良い向き (lower か higher. 無ければ None)
    known: Optional[float]
        既に分かっている最良の値 (無ければ None)

    Returns
    ----------
    goodness: Optional[Callable[[float], float]]
        値を直す関数 (向きも分かっている値も無ければ None)
    """
    if side is not None:
        sign = 1 if side == "higher" else -1
        return lambda value: sign * value
    goodness = None if known is None else (
        lambda value: -abs(value - known)
    )

    return goodness


def growth_of(
    points: Sequence[tuple[int, float]], goodness: Callable[[float], float]
) -> Optional[dict[str, float]]:
    """
    値が, 学習の終わりまで良くなり続けていたかを調べる関数

    たまたま良かったエポックを数えないように, 前後の記録でならす

    Parameters
    ----------
    points: Sequence[tuple[int, float]]
        エポックと値の並び
    goodness: Callable[[float], float]
        値を, 大きいほど良い数に直す関数

    Returns
    ----------
    growth: Optional[dict[str, float]]
        since, until, before, after, share を持つ辞書. 良くなり続けていな
        ければ None
    """
    count, values = len(points), [value for _, value in points]
    if count < FEWEST or not all(map(math.isfinite, values)):
        return None
    width = max(int(SMOOTHED_SHARE * count), SMOOTHED)
    middle = round(GROWTH_SINCE * count)
    before, half, after = (
        statistics.fmean(values[end - width:end])
        for end in (middle, (middle + count) // 2, count)
    )
    size = max(abs(before), abs(after))
    gain = goodness(after) - goodness(before)
    total = goodness(after) - goodness(values[0])

    # 見始めてからの揺れを, 直線を当てはめた残りから測る
    epochs = [epoch for epoch, _ in points[middle - 1:]]
    tail = values[middle - 1:]
    slope, start = statistics.linear_regression(epochs, tail)
    shake = statistics.pstdev(
        value - slope * epoch - start for epoch, value in zip(epochs, tail)
    )

    # 途中で止まった値を除くために, 後ろ半分でも良くなっているかを見る
    least = min(max(GROWN * size, TRIVIAL * total), GROWN * total)
    late = goodness(after) - goodness(half)
    if not (0 < gain <= total and gain >= max(least, SHAKEN * shake)
            and late >= LATE * least):
        return None
    growth = {"since": points[middle - 1][0], "until": points[-1][0],
              "before": before, "after": after, "share": gain / size}

    return growth


def growing_ending(composer: "Composer") -> Ending:
    """
    モデルを学習する課題で, 確認に使う値が良くなり続けている途中で学習が終わっ
    たかの読み方を返す関数

    結果が悪いとは限らないので, 警告にはしない

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    ending: Ending
        読み方 (途中でなければ空)
    """
    composition, found = composer.composition, []
    settings, known = composition.settings, composition.known()
    if not learned_models(settings["models"]) or composition.searched:
        return Ending()
    for name in composition.measures:
        key = f"valid/{name}"
        points = [(row["epoch"], row[key]) for row
                  in composer.history.records if key in row]
        goodness = goodness_of(settings["measures"][name].get("better"),
                               known.get(name))
        growth = None if goodness is None else growth_of(points, goodness)
        if growth is not None:
            found.append({"name": name, "kind": "確認に使う値", **growth})

    # 見始める前の時点を答えに選んだなら, 後の値は関係が無い
    best = composer.checkpoint.best_epoch
    found = [row for row in found if not 0 < best <= row["since"]]
    if not found:
        return Ending()
    row = max(found, key=lambda row: row["share"])
    stopper = composer.early_stopping
    way = "エポックを増やして" if stopper is None or not stopper.stopped else (
        "Early Stopping で早く終わったので、待つ回数 (trainer.early_stopping."
        "patience) を増やして"
    )
    ending = Ending(
        f"学習の終わりの {round(10 * (1 - GROWTH_SINCE))} 割でも、"
        f"{row['name']} の検証の値が {row['before']:.4g} から "
        f"{row['after']:.4g} に良くなり続けています。{way}学習し直すと、もっ"
        "と良くなることがあります。", [row]
    )
    composer.logger.info(ending.note)

    return ending
