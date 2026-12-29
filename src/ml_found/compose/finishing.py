# 値を直接求める課題で, 学習の後の値を LBFGS で仕上げる部分. 値ごとの効き方が大きく
# 違う課題では, Adam は一番良い値の手前で止まり, エポックや学習率を増やしても届か
# ないことがある. LBFGS は, 前に動いたときの勾配の変わり方から, 効き方の違いを見積
# もって動く. 条件を前より破らずに良くなったときだけ, 仕上げた値を答えにする
from collections import deque
from functools import partial
import math
from typing import (
    TYPE_CHECKING, Callable, Iterable, Mapping, NamedTuple, Optional
)

import torch
from torch.func import functional_call

from ml_found.compose.endings import is_changed
from ml_found.compose.parts import Unknowns

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 仕上げで式を計算する回数の上限の, 学習の更新の回数に対する割合. 1 回の計算の重さは
# 更新 1 回と同じなので, 時間も学習の 3 割ほどまでになる. 時間で区切ると, PC の速さ
# で答えが変わってしまう
SHARE = 0.3

# 覚えておく, 動いた量と勾配の変わり方の組の数
MEMORY = 20

# 乗数を直すまでの, 続けて動く回数の上限
MOVES = 100

# 初めに動く幅の上限 (範囲を -1 から 1 に直した値). 効き方がまだ分からないため
FIRST = 0.01

# 1 回の動きで, 幅を変えて試す回数の上限と, 小さくなったとみなす, 傾きから見込んだ
# 量に対する割合と, 幅が短過ぎるとみなす傾きの残り
TRIES = 12
ENOUGH = 1e-4
STEEP = 0.9

# 合計が, この割合より小さくしか変わらなければ, 丸め誤差の分とみなす
SMALL = 1e-6

# 合計も勾配も小さくならない動きがこの回数続いたら, 届いたとみなす
QUIET = 5

# 条件をまだ守れていない間は, 勾配が始めのこの割合になったら乗数を直す. 乗数を直す
# と答えが動くので, 細かく合わせても無駄になる
ROUGH = 0.01

# 破った量が, 前に乗数を直したときのこの割合より減らなければ, 強さをこの倍にする
SLOW = 0.25
RAISE = 10.0

# 破った量の, 比べる大きさに対する割合. ROUNDING までは計算の丸め誤差の分, FAR を
# 超えたら守れていないとみなす
ROUNDING = 1e-6
FAR = 1e-3

# 良さがこの割合より大きく変わったときだけ, 仕上げた値を答えにする
GAIN = 1e-4

# 確認に使う値が悪くなったことを伝える境. 変わったとみなす境 (is_changed) の何倍か
# で決め, 値の 1 割ほどになる
WORSE = 10


class Worth(NamedTuple):
    """
    値の良さ

    goal は小さくする式の合計 (無ければ None), broken は条件の名前から破った量,
    sizes は条件の名前から, 破った量と比べる大きさ
    """

    goal: Optional[float]
    broken: dict[str, torch.Tensor]
    sizes: dict[str, float]


class Finish(NamedTuple):
    """
    仕上げの結果

    kept は仕上げた値を答えにしたか, settled はその値がもう動かなくなって終わった
    か, note は結果の読み方の文. 答えにしていなければ, settled は False で note は空
    """

    kept: bool = False
    settled: bool = False
    note: str = ""


class Line(NamedTuple):
    # 名前ごとの値を 1 本の実数の並びにしたもの. shapes は, 名前から, 元の形 (複
    # 素数は, 実部と虚部を並べた軸を最後に足した形) と, 複素数か
    shapes: dict
    flat: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor


class Lost(Exception):
    """
    計算の回数の上限に届いたか, 中断の要求があったことを伝える例外
    """


class Finisher:
    def __init__(self, composer: "Composer"):
        # 学習を終えた Composer と, 仕上げる組の番号 (1 組だけなら None) を保存
        self.composer = composer
        joint = composer.model
        self.row = None if composer.starts is None else int(
            joint.unknowns.leader
        )

        # 今の値と範囲を, 1 本の実数の並びにする
        self.line = lined(joint.unknowns, self.held())
        self.begin, self.low, self.high = self.line[1:]

        # 条件ごとの乗数と強さを用意. 学習の間に上がった強さのままだと, 条件に沿っ
        # てしか動けず, 残りの式がほとんど小さくならないので, 始めの強さに戻す
        self.states = {name: tuple(
            part.clone() if self.row is None else part[self.row].clone()
            for part in (item.value, item.base)
        ) for name, item in joint.pressures.items()}

        # 前に乗数を直したときの, 条件ごとの破った量の最大
        self.last = dict.fromkeys(self.states, math.inf)

        # 学習で 1 度も動かなかった値. 別の答えを探すときに, 動かさない値として入れる
        self.still = torch.zeros_like(self.begin, dtype=torch.bool)

        # 計算した回数と上限
        self.used = 0
        self.most = int(SHARE * composer.global_step)

    def held(self) -> dict[str, torch.Tensor]:
        """
        仕上げる組の, 範囲を直した値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        held: dict[str, torch.Tensor]
            名前から値 (書き換えると, 求める値も変わる)
        """
        held = {
            name: value.detach() if self.row is None
            else value.detach()[self.row]
            for name, value in self.composer.model.unknowns.scaled.items()
        }

        return held

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        1 本の並びを, 名前ごとの値に戻す関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの

        Returns
        ----------
        values: dict[str, torch.Tensor]
            名前から, 範囲を直した値
        """
        values = split(flat, self.line.shapes)

        return values

    def scope(self, flat: torch.Tensor) -> Mapping:
        """
        式に渡す値を用意する関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの

        Returns
        ----------
        scope: Mapping
            式に渡す Scope
        """
        scope = self.composer.composition.scope(self.composer.model, {}, None,
                                                self.named(flat))

        return scope

    def slope(self, flat: torch.Tensor) -> tuple[float, torch.Tensor]:
        """
        学習と同じ合計と, その勾配を計算する関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの

        Returns
        ----------
        slope: tuple[float, torch.Tensor]
            合計と勾配. 計算できなければ, 合計は無限大

        Raises
        ----------
        Lost
            計算の回数の上限に届いた場合と, 中断の要求があった場合
        """
        # 1 回の計算が重い課題で, 止めるまで待たせない
        if self.composer.run_status.stop_requested():
            self.most = self.used
        if self.used >= self.most:
            raise Lost
        self.used += 1
        flat = flat.detach().requires_grad_()
        multipliers = {
            name: partial(functional_call, item, dict(zip(
                ("value", "strength"), self.states[name]
            ))) for name, item in self.composer.model.pressures.items()
        }
        with torch.enable_grad():
            loss = self.composer.composition.losses(
                self.scope(flat), multipliers
            )["loss"]
            slope, = torch.autograd.grad(loss, [flat])
        value = float(loss.detach())
        if not (math.isfinite(value) and bool(slope.isfinite().all())):
            value = math.inf

        return value, slope

    def worth(self, flat: torch.Tensor) -> Worth:
        """
        値の良さを測る関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの

        Returns
        ----------
        worth: Worth
            良さ
        """
        composition, goals, broken, sizes = (
            self.composer.composition, [], {}, {}
        )
        with torch.set_grad_enabled(composition.sloped):
            scope = self.scope(flat)
            for name, term in composition.terms.items():
                if term.formula.relation is None:
                    goals.append(
                        term.weight * float(term.formula.value(scope))
                    )
                    continue
                broken[name] = term.formula.broken(scope).detach().abs()
                spread = self.composer.model.pressures[name].spread
                sizes[name] = max(float(spread), *(
                    float(side.max()) for side in term.formula.sizes(scope)
                ))
        worth = Worth(sum(goals) if goals else None, broken, sizes)

        return worth

    def press(
        self, flat: torch.Tensor, still: bool, sizes: Mapping[str, float]
    ) -> tuple[bool, bool]:
        """
        条件ごとの乗数と強さを, 今の破った量に合わせて直す関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの
        still: bool
            今の乗数では, もう小さくならない値か. 小さくなる途中の値では, 強さを
            変えない
        sizes: Mapping[str, float]
            条件の名前から, 破った量と比べる大きさ

        Returns
        ----------
        pressed: tuple[bool, bool]
            全ての条件を丸め誤差まで守れたか, 強さを上げたか
        """
        composition, joint = self.composer.composition, self.composer.model
        steady, stronger = True, False
        with torch.set_grad_enabled(composition.sloped):
            scope = self.scope(flat)
            for name, (value, strength) in self.states.items():
                formula = composition.terms[name].formula
                limit = joint.pressures[name].limit
                raised = value + strength * formula.gap(scope).detach()
                if formula.relation != "==":
                    raised = torch.relu(raised)
                # <= で余裕があるのに残っている乗数も, 破った量と同じに扱う
                worst = float(((raised - value) / strength).abs().max())
                met = worst <= ROUNDING * sizes[name]
                if still and not met and worst > SLOW * self.last[name]:
                    stronger = stronger or bool((strength < limit).any())
                    strength = torch.minimum(RAISE * strength, limit)
                steady = steady and met
                self.last[name] = worst
                self.states[name] = (raised, strength)

        return steady, stronger

    @torch.no_grad()
    def write(self, flat: torch.Tensor, states: Mapping) -> None:
        """
        仕上げた値と, 条件ごとの乗数を, 求める値に書く関数

        Parameters
        ----------
        flat: torch.Tensor
            全ての値を並べたもの
        states: Mapping
            条件の名前から, 乗数と強さ

        Returns
        ----------
        None
        """
        values = self.named(flat)
        for name, value in self.held().items():
            value.copy_(values[name])
        with torch.set_grad_enabled(self.composer.composition.sloped):
            scope = self.scope(flat)
            broken = {
                name: self.composer.composition.terms[name].formula.broken(
                    scope
                ).detach() for name in states
            }
        for name, parts in states.items():
            item = self.composer.model.pressures[name]
            for held, part in zip((item.value, item.strength), parts):
                (held if self.row is None else held[self.row]).copy_(part)
            item.judge(broken[name], self.row)


def allowed(now: Worth, before: Worth) -> bool:
    """
    どの条件も, 前より大きく破っていないかを返す関数

    Parameters
    ----------
    now: Worth
        仕上げた値の良さ
    before: Worth
        仕上げる前の値の良さ

    Returns
    ----------
    kept: bool
        破った量の最大が, 前の量か丸め誤差の分より小さければ True
    """
    kept = all(
        float(broken.max()) <= max(float(before.broken[name].max()),
                                   ROUNDING * now.sizes[name])
        for name, broken in now.broken.items()
    )

    return kept


def missed(worth: Worth, part: float) -> float:
    """
    条件を破った量の最大を, 比べる大きさに対する割合で合計する関数

    Parameters
    ----------
    worth: Worth
        値の良さ
    part: float
        条件ごとに差し引く割合 (これより小さければ 0)

    Returns
    ----------
    missed: float
        合計
    """
    missed = sum(
        max(float(broken.max()) / worth.sizes[name] - part, 0.0)
        for name, broken in worth.broken.items()
    )

    return missed


def is_better(now: Worth, best: Worth, states: Mapping) -> bool:
    """
    仕上げた値が, 前の値より良いかを返す関数

    条件を破ると, 残りの式は小さくできる. 破った量に乗数の 2 倍を掛けて足し, 破っ
    て得をした分を差し引いて比べる

    Parameters
    ----------
    now: Worth
        仕上げた値の良さ
    best: Worth
        前の値の良さ
    states: Mapping
        条件の名前から, 乗数と強さ

    Returns
    ----------
    better: bool
        良ければ True
    """
    far, near = missed(best, FAR), missed(now, FAR)
    if near > far:
        return False
    if near < far / 2:
        return True
    if now.goal is None:
        after, before = missed(now, ROUNDING), missed(best, ROUNDING)
    else:
        after, before = (worth.goal + sum(
            float((2 * states[name][0].abs() * broken).mean())
            for name, broken in worth.broken.items()
        ) for worth in (now, best))
    better = math.isfinite(after) and before - after > GAIN * abs(before)

    return better


def lined(unknowns: Unknowns, values: Mapping[str, torch.Tensor]) -> Line:
    """
    名前ごとの値と範囲を, 1 本の実数の並びにする関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値 (範囲を読む)
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値

    Returns
    ----------
    line: Line
        並べた値と範囲
    """
    shapes, parts, lows, highs = {}, [], [], []
    for name, value in values.items():
        part, limits = unknowns.bounds(name, value)
        shapes[name] = (part.shape, value.is_complex())
        parts.append(part.reshape(-1))
        for ends, key, end in ((lows, "min", -math.inf),
                               (highs, "max", math.inf)):
            limit = torch.as_tensor(limits.get(key, end)).to(part)
            ends.append(limit.expand(part.shape).reshape(-1))
    line = Line(shapes, torch.cat(parts).clone(), torch.cat(lows),
                torch.cat(highs))

    return line


def split(
    flat: torch.Tensor, shapes: Mapping[str, tuple]
) -> dict[str, torch.Tensor]:
    """
    1 本の並びを, 名前ごとの値に戻す関数

    Parameters
    ----------
    flat: torch.Tensor
        全ての値を並べたもの
    shapes: Mapping[str, tuple]
        名前から, 並べる前の形と, 複素数か

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前から値
    """
    values, start = {}, 0
    for name, (shape, double) in shapes.items():
        part = flat[start:start + shape.numel()].reshape(shape)
        # view_as_complex は, 前に実数の値が奇数個あると使えない
        values[name] = torch.complex(
            part[..., 0], part[..., 1]
        ) if double else part
        start += shape.numel()

    return values


def descend(
    slope: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    flat: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
    pairs: deque, moves: int, rough: float = 0.0
) -> tuple[torch.Tensor, bool]:
    """
    範囲の中で, 値を LBFGS で小さくする関数

    範囲の端で外へ押されている値は, その回は止める

    Parameters
    ----------
    slope: Callable[[torch.Tensor], tuple[float, torch.Tensor]]
        小さくする値と勾配を返すもの
    flat: torch.Tensor
        始めの値
    low: torch.Tensor
        下限
    high: torch.Tensor
        上限
    pairs: deque
        動いた量と勾配の変わり方の組 (書き足す)
    moves: int
        動く回数の上限
    rough: float = 0.0
        勾配が始めのこの割合になったら止まる (0 なら小さくならなくなるまで続ける)

    Returns
    ----------
    found: tuple[torch.Tensor, bool]
        小さくした値と, もう小さくならずに止まったか
    """
    try:
        value, pull = slope(flat)
    except Lost:
        return flat, False
    if not math.isfinite(value):
        return flat, False
    quiet, flattest, first = 0, math.inf, None
    for _ in range(moves):
        free = ~((flat <= low) & (pull > 0) | (flat >= high) & (pull < 0))
        steep = pull * free
        way = -turned(steep, free, pairs)
        if not float(way @ steep) < 0:
            pairs.clear()
            way = -steep
        if not bool(steep.any()):
            return flat, True
        hoped = -float(way @ steep)
        width = 1.0 if pairs else FIRST / float(way.abs().max())
        first = float(steep.norm()) if first is None else first
        try:
            found = stepped(slope, flat, value, steep, way, width, low, high)
        except Lost:
            return flat, False
        if found is None:
            # 見込みの減り方も丸め誤差の分なら, 向きを選び直しても動けない
            if not pairs or hoped <= SMALL * abs(value):
                return flat, True
            pairs.clear()
            continue
        after, less, bent = found
        pairs.append((after - flat, bent - pull))
        left = float((bent * free).norm())
        quiet = 0 if left < 0.5 * flattest or (
            value - less > SMALL * abs(value)
        ) else quiet + 1
        flattest = min(flattest, left)
        flat, value, pull = after, less, bent
        if quiet >= QUIET or left <= rough * first:
            return flat, True

    return flat, False


def turned(
    steep: torch.Tensor, free: torch.Tensor, pairs: Iterable
) -> torch.Tensor:
    """
    前に動いたときの勾配の変わり方から, 勾配を効き方の違いに合わせて直す関数

    Parameters
    ----------
    steep: torch.Tensor
        勾配 (止める値は 0)
    free: torch.Tensor
        動かす値か
    pairs: Iterable
        動いた量と勾配の変わり方の組

    Returns
    ----------
    way: torch.Tensor
        直した勾配. 逆向きに 1 の幅で動くと, 一番小さい所の近くに着く
    """
    way, used, scale = steep.clone(), [], 1.0
    for moved, bent in reversed(pairs):
        moved, bent = moved * free, bent * free
        curve = float(moved @ bent)
        if curve <= 1e-10 * float(moved.norm() * bent.norm()):
            continue
        if not used:
            scale = curve / float(bent @ bent)
        part = float(moved @ way) / curve
        way -= part * bent
        used.append((moved, bent, curve, part))
    way *= scale
    for moved, bent, curve, part in reversed(used):
        way += (part - float(bent @ way) / curve) * moved

    return way


def stepped(
    slope: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    flat: torch.Tensor, value: float, steep: torch.Tensor,
    way: torch.Tensor, width: float, low: torch.Tensor, high: torch.Tensor
) -> Optional[tuple[torch.Tensor, float, torch.Tensor]]:
    """
    決めた向きに, 値が十分に小さくなる幅だけ動く関数

    Parameters
    ----------
    slope: Callable[[torch.Tensor], tuple[float, torch.Tensor]]
        小さくする値と勾配を返すもの
    flat: torch.Tensor
        今の値
    value: float
        今の小さくする値
    steep: torch.Tensor
        今の勾配
    way: torch.Tensor
        動く向き
    width: float
        初めに試す幅
    low: torch.Tensor
        下限
    high: torch.Tensor
        上限

    Returns
    ----------
    found: Optional[tuple[torch.Tensor, float, torch.Tensor]]
        動いた後の値, 小さくする値, 勾配 (小さくならなければ None)
    """
    found, start, failed = None, float(steep @ way), math.inf
    for _ in range(TRIES):
        after = torch.minimum(torch.maximum(flat + width * way, low), high)
        hoped = float(steep @ (after - flat))
        # 動く幅が, 値の丸め誤差より小さい
        if not hoped < 0:
            break
        less, bent = slope(after)
        # 一番小さい所の近くでは, 合計の差が丸め誤差に隠れるので, 傾きが小さくな
        # ったかで決める
        near = less <= value + SMALL * abs(value) and (
            abs(float(bent @ (after - flat))) <= STEEP * abs(hoped)
        )
        if near:
            if found is None or less < found[1]:
                found = (after, less, bent)
            break
        if less <= value + ENOUGH * hoped:
            if found is not None and less >= found[1]:
                break
            found = (after, less, bent)
            # まだ急に下がっている所で止まると, 効き方の違いを測れない
            if float(bent @ way) >= STEEP * start or 2 * width >= failed:
                break
            width *= 2
        elif found is not None:
            break
        else:
            failed = width
            # 山の形を 2 次式とみなした幅 (計算できなければ 10 分の 1)
            gone = less - value - hoped
            fit = -hoped / (2 * gone) if 0 < gone < math.inf else 0.1
            width *= min(max(fit, 0.1), 0.5)

    return found


def watched(composer: "Composer") -> str:
    """
    最良の時点を選ぶ値の名前を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    name: str
        測る式か, 小さくする式の名前 (合計で選ぶ課題では空)
    """
    composition = composer.composition
    name = composition.settings["best"] or (
        composer.trainer_cfg.monitor or ""
    ).removeprefix("valid/")
    if name not in composition.measures and name not in composition.terms:
        name = ""

    return name


def readings(
    finisher: Finisher, name: str, flat: torch.Tensor
) -> tuple[float, float]:
    """
    測る式か小さくする式の, 仕上げる前と後の値を計算する関数

    Parameters
    ----------
    finisher: Finisher
        仕上げに使ったもの
    name: str
        式の名前
    flat: torch.Tensor
        仕上げた値

    Returns
    ----------
    readings: tuple[float, float]
        前の値と後の値
    """
    composition = finisher.composer.composition
    formula = composition.measures.get(name) or (
        composition.terms[name].formula
    )
    with torch.set_grad_enabled(composition.sloped):
        before, after = (float(formula.value(finisher.scope(value)))
                         for value in (finisher.begin, flat))

    return before, after


def is_kept(finisher: Finisher, flat: torch.Tensor) -> bool:
    """
    最良の時点を選ぶ値が, 仕上げる前より悪くなっていないかを返す関数

    Parameters
    ----------
    finisher: Finisher
        仕上げに使ったもの
    flat: torch.Tensor
        仕上げた値

    Returns
    ----------
    kept: bool
        悪くなっていなければ True. 合計で選ぶ課題でも True
    """
    composer = finisher.composer
    settings, name = composer.composition.settings, watched(composer)
    if not name:
        return True
    before, after = readings(finisher, name, flat)
    higher = composer.trainer_cfg.mode == "max"
    if settings["best"]:
        higher = settings["measures"][name]["better"] == "higher"
    kept = after >= before if higher else after <= before

    return kept


def worse_text(
    finisher: Finisher, flat: torch.Tensor, data: Iterable[str]
) -> str:
    """
    仕上げで悪くなった確認に使う値を伝える, 結果の読み方の文を返す関数

    小さくする式が良くなっても, 確認に使う値が良くなるとは限らない (測った値の誤
    差に合わせ込んだときなど)

    Parameters
    ----------
    finisher: Finisher
        仕上げに使ったもの
    flat: torch.Tensor
        仕上げた値
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    text: str
        文 (良し悪しの向きを書いた値に, 大きく悪くなったものが無ければ空)
    """
    composer = finisher.composer
    composition, parts = composer.composition, []
    moving, first = composition.moving(data), composer.history.records[0]
    for name, formula in composition.measures.items():
        better = composition.settings["measures"][name].get("better")
        if better is None or composition.uses(formula) & moving:
            continue
        before, after = readings(finisher, name, flat)
        start = first.get(f"valid/{name}", before)
        if (after < before) == (better == "higher") and is_changed(
            before, after, start, WORSE
        ):
            parts.append(f"{name} は {before:.4g} から {after:.4g} に")
    text = (
        f"ただし、確認に使う値の {'、'.join(parts)}悪くなりました。この値が大事"
        "なら、小さくする式がこの値も良くする形になっているかを確かめてくださ"
        "い。"
    ) if parts else ""

    return text


def can_finish(composer: "Composer", data: Iterable[str]) -> bool:
    """
    学習の後に仕上げられる課題かを返す関数

    同じ値から計算すると, いつも同じ合計になる課題だけを仕上げる

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    able: bool
        モデル, 点, 小分けに渡すデータ, 乱数, 学習の進み具合を使う課題, 式ごとに
        別のものを動かす課題, 勾配を使わない学習, 途中で止めた学習では False
    """
    composition, joint = composer.composition, composer.model
    if composition.settings["models"] or composition.grouped \
            or composition.staged or composition.stopped(composition.terms) \
            or composition.remake is not None or joint.holds is not None \
            or composer.ema_model is not None or not composer.use_gradients \
            or composer.stopped_by_request or composer.partial_weights:
        return False
    moving, name = composition.moving(data), watched(composer)
    formulas = [term.formula for term in composition.terms.values()]
    if name in composition.measures:
        formulas.append(composition.measures[name])
    able = not any(
        composition.uses(formula) & moving for formula in formulas
    ) and all(
        term.formula.relation is None or name in joint.pressures
        for name, term in composition.terms.items()
    )

    return able


def finish_values(composer: "Composer", data: Iterable[str]) -> Finish:
    """
    学習の後の値を LBFGS で仕上げ, 良くなったときだけ答えにする関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer (仕上げた値を書き込む)
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    finish: Finish
        仕上げの結果
    """
    if not can_finish(composer, data):
        return Finish()
    finisher = Finisher(composer)
    before = finisher.worth(finisher.begin)
    # 条件だけの課題では, 守れていればその値が答え
    if before.goal is None and not missed(before, ROUNDING):
        return Finish()

    # 乗数を直しながら, 値がもう動かなくなるまで小さくする
    composer.logger.info(
        "学習した値を LBFGS で仕上げています。式の計算は、多くても "
        f"{finisher.most:,} 回です。"
    )
    flat, pairs = finisher.begin, deque(maxlen=MEMORY)
    best, chosen, states, settled = before, None, {}, False
    rough = ROUGH if finisher.states else 0.0
    while finisher.used < finisher.most and not settled:
        flat, still = descend(finisher.slope, flat, finisher.low,
                              finisher.high, pairs, MOVES, rough)
        now = finisher.worth(flat)
        found = allowed(now, before) and is_better(now, best, finisher.states)
        steady, stronger = finisher.press(flat, still, now.sizes)
        if found:
            best, chosen, states = now, flat, dict(finisher.states)
        if stronger:
            pairs.clear()
        # 条件を守れたら, 動けなくなるまで合わせてから終える
        settled = still and steady and not rough
        rough = 0.0 if steady else ROUGH
    if chosen is None or not is_kept(finisher, chosen):
        return Finish()
    finisher.write(chosen, states)
    finish = Finish(True, settled, finish_text(before, best) + worse_text(
        finisher, chosen, data
    ))

    return finish


def finish_text(before: Worth, after: Worth) -> str:
    """
    仕上げた値を答えにしたことを伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    before: Worth
        仕上げる前の値の良さ
    after: Worth
        仕上げた値の良さ

    Returns
    ----------
    text: str
        文
    """
    if after.goal is None:
        text = "学習の後に LBFGS で仕上げ、条件を破った量が小さくなりました。"
    else:
        text = (
            "学習の後に LBFGS で仕上げました。小さくする式の合計は "
            f"{before.goal:.4g} から {after.goal:.4g} に"
            f"{'下がりました' if after.goal < before.goal else '上がりました'}"
        )
        text += "。" if after.goal < before.goal else (
            "が、守る条件を破った量は小さくなりました。"
        )
    text += "学習の曲線は、仕上げる前の値です。"

    return text
