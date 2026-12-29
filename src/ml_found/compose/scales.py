# 学習の前に, 求める値と式の大きさを測ってそろえる部分. 1 回の更新で動く幅は学
# 習率で決まるので, 範囲の無い求める値は, 答えに近い大きさを 1 として動かす. 条
# 件を守らせる強さは, 条件と残りの式の値の散らばりから決める. どちらも, 式や単
# 位に何倍を掛けても同じ答えに届くようにするため
from collections import deque
import math
from typing import (
    TYPE_CHECKING, Iterable, Mapping, NamedTuple, Optional
)

import torch

from ml_found.compose.checks import untouched
from ml_found.compose.definition import STAGES, Composition
from ml_found.compose.endings import is_steady
from ml_found.compose.finishing import (
    Lost, MEMORY, descend, lined, split
)
from ml_found.compose.parts import Joint, Unknowns
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.scope import Scope

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 求める値の大きさの候補と, 1 つの大きさで値を選ぶ回数. 条件の破れは, 少ない方
# から BEST_DRAWS 組の平均で比べる (1 組だけだと, たまたま合った大きさを選ぶ)
SIZES = tuple(10.0 ** power for power in range(-6, 7))
SIZE_DRAWS = 32
BEST_DRAWS = 8

# 条件の破れの差がこれより小さい大きさどうしは, 同じ良さとみなす
CLOSE = 0.15

# 今の大きさでは左と右が 3 倍より大きく違う条件 (破れが 0.5 より大きい) があり,
# 大きさを替えるとその破れが半分以下になるときだけ, 大きさを替える
BROKEN = 0.5

# 小さくする式の値だけで大きさを決めるときに必要な, 値の幅の何倍の改善か
GAIN = 3

# 始めの値での破れと比べた割合が, この倍までなら同じ良さとみなす
EVEN = 1.1

# 始めの値での破れと比べた割合を測るときに除く, 一番良い組の数. 大き過ぎる大きさ
# でも, たまたま小さい値を引いた組は良く見える
LUCKY = 4

# 満たすのに要る動きが, 一番大きく動かす要素のこの割合より小さい要素は, 始めから
# 満たしているとみなす (丸めの誤差だけの破れに合わせると, ほとんど動けなくなる)
SLIGHT = 1e-3

# 始めの値での破れと比べる要素の, 条件ごとの数の上限. 要素の多い条件では, 等しい
# 間隔で選ぶ
SPOTS = 64

# 残りの式だけを小さくして, 始めの値から動く距離を測るときに, 式を計算する回数の
# 上限
REACHES = 300

# 式の値の散らばりを測るときに, 値を選ぶ回数
SCALE_DRAWS = 32

# 学習の終わりに, 値を動かす力が式の値のこの割合より大きければ, 動いている途中
# とみなす. 式の値が 0 に近い課題では, 散らばりにもう 1 つの割合を掛けて比べる
UNSETTLED = 0.1
FLOOR = 1e-3


class Trial(NamedTuple):
    # 1 つの大きさで選んだ値の結果. 条件ごとの破れと, その平均, 条件の破れの少
    # ない組での残りの式の最小, 残りの式の値の幅と中央値 (モデルを使う課題では,
    # 残りの式の計算が重く, 値もモデルの重みで変わるので, どれも 0). shares は,
    # 始めの値で破った要素ごとの, そのときの破れと比べた割合
    strains: tuple
    strain: float
    rest: float
    width: float
    middle: float
    shares: torch.Tensor


class Pull:
    def __init__(
        self, composition: Composition, joint: Joint, names: Iterable[str],
        batch: Mapping
    ):
        # 並べた行, 求める値, 1 回分の値と, 乗数を使わない残りの式の名前を保存
        self.composition, self.joint, self.batch = composition, joint, batch
        self.terms = [name for name in composition.terms
                      if name not in names]

        # 動かす値だけを, 1 本の実数の並びにする. ほかの値は始めの値のまま
        self.begin = begin_of(joint.unknowns)
        self.line = lined(joint.unknowns, {
            name: self.begin[name] for name in joint.unknowns.loose()
        })

        # 計算した回数
        self.used = 0

    def slope(self, flat: torch.Tensor) -> tuple[float, torch.Tensor]:
        """
        残りの式の合計と, その勾配を計算する関数

        Parameters
        ----------
        flat: torch.Tensor
            範囲の片側か両側が無い値を並べたもの

        Returns
        ----------
        slope: tuple[float, torch.Tensor]
            合計と勾配. 計算できなければ, 合計は無限大

        Raises
        ----------
        Lost
            計算の回数の上限に届いた場合
        """
        if self.used >= REACHES:
            raise Lost
        self.used += 1
        flat = flat.detach().requires_grad_()
        values = {**self.begin, **split(flat, self.line.shapes)}
        with untouched(self.joint), torch.enable_grad():
            scope = self.composition.scope(
                self.joint, self.batch, self.composition.generator("train"),
                values
            )
            # 動かす値をどの式も使わないときは, 0 を足して勾配を 0 にする
            cost = cost_of(self.composition, scope, self.terms)
            cost = cost + 0 * flat.sum()
            slope, = torch.autograd.grad(cost, [flat])
        value = float(cost.detach())
        if not (math.isfinite(value) and bool(slope.isfinite().all())):
            value = math.inf

        return value, slope

    def reach(self) -> dict[str, float]:
        """
        条件を外して残りの式だけを小さくすると, 始めの値からどれだけ動くかを返す関数

        値を乱数で選んで試すと, 要素の多い値では, 全ての要素が良い向きに動く組がほ
        とんど無い. 勾配で動かして測る

        Parameters
        ----------
        None

        Returns
        ----------
        reach: dict[str, float]
            求める値の名前から, 一番大きく動いた要素の動いた距離
        """
        found, _ = descend(self.slope, self.line.flat, self.line.low,
                           self.line.high, deque(maxlen=MEMORY), REACHES)
        moved = split((found - self.line.flat).abs(), self.line.shapes)
        reach = {name: float(part.abs().max())
                 for name, part in moved.items()}

        return reach


class Scales(NamedTuple):
    # 条件ごとの値の散らばりと, 同じものを動かす残りの式の散らばり. 全ての残り
    # の式の散らばりと, 勾配のノルム
    gaps: dict
    rests: dict
    rest: float
    slope: float


def fit_sizes(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, seed: int
) -> dict:
    """
    範囲の片側か両側が無い求める値の大きさを, 学習の前に決める関数

    大きさを 10 倍ずつ変えて値を選び, 条件の破れが今よりはっきり小さくなる大き
    さがあれば替える. 初めに全ての値を同じ大きさで比べ, 次に 1 つずつ比べ直す.
    大きさは, 名前ごとに 1 つ. 要素ごとに決めるには, 要素の数だけ試すことになる

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値. 求める値の大きさを書き換える
    names: Iterable[str]
        乗数を使う満たす式の名前
    batch: Mapping
        大きさを測るときに使う, 1 回分の値
    seed: int
        乱数の種

    Returns
    ----------
    sizes: dict
        求める値の名前から, 1 として動かす大きさ
    """
    unknowns = joint.unknowns
    loose, names = unknowns.loose(), list(names)
    sizes = {name: 1.0 for name in loose}
    begin = {name: value.detach() for name, value in unknowns.actual().items()
             if name in unknowns.begun}

    # 始めの値を引いて決める値は, 小さくすると始めの値の違いも消えるので, 全ての
    # 値に始めの値を書いた課題だけで, 始めの値からの直しに合わせて小さくする
    near = unknowns.begun.issuperset(loose)
    opening, reach = {}, {}
    if near and loose:
        opening = opening_of(composition, joint, names, batch)
        if not is_heavy(composition, names):
            reach = Pull(composition, joint, names, batch).reach()
    groups, finer = [loose] if loose else [], False
    if len(loose) > 1:
        groups += [[name] for name in loose]
    for group in groups:
        found = {}
        for size in SIZES:
            unknowns.assign({**sizes, **dict.fromkeys(group, size)})
            found[size] = trial_of(composition, joint, names, batch, begin,
                                   opening, generator_of("size", seed))
        now = sizes[group[0]]
        size = chosen_size(found, now)
        if finer and size == now:
            size = widest_size(found, now)
        elif reach and size <= now and found[now].width > 0:
            size = finer_size(found, now, max(reach[name] for name in group))
            finer = group is groups[0] and size < now
        sizes.update(dict.fromkeys(group, size))
    unknowns.assign(dict.fromkeys(loose, 1.0))
    unknowns.resize(sizes)

    return sizes


def chosen_size(found: Mapping[float, Trial], now: float) -> float:
    """
    試した結果から, 1 として動かす大きさを選ぶ関数

    Parameters
    ----------
    found: Mapping[float, Trial]
        大きさから, 試した結果
    now: float
        今の大きさ. ほかの大きさがはっきり良くなければ, これを使う

    Returns
    ----------
    size: float
        選んだ大きさ
    """
    best = min(found.values(), key=lambda trial: trial.strain)
    close = [size for size in found
             if found[size].strain <= best.strain + CLOSE]
    size = now
    if any(before > BROKEN and after <= before / 2 for before, after
           in zip(found[now].strains, best.strains)):
        size = min(close, key=lambda size: abs(math.log10(size / now)))

    # 大きくするときは, 同じ良さの中で 1 つ上を使う. 答えより小さい大きさでは
    # 動く幅が足りず届かないが, 何倍か大きくても届く
    if size > now:
        size = min((item for item in close if item > size), default=size)

    # 条件の破れでは決まらないときは, 残りの式がはるかに小さくなる, より大きい
    # 大きさがあれば使う. 小さい方には替えない (0 の近くは, 始めの値の違いが
    # 消えて動き出せないことがある)
    far = min(close, key=lambda size: found[size].rest)
    gain = found[size].rest - found[far].rest
    if size in close and far > size and gain > GAIN * found[size].width:
        size = far

    return size


def finer_size(
    found: Mapping[float, Trial], now: float, reach: float
) -> float:
    """
    書いた始めの値からの直しが今の大きさよりはるかに小さければ, 小さくする関数

    今の大きさのままだと, 初めの何回かの更新で直しの何倍も動き, 近くの良い答えか
    ら離れる. 谷の多い課題では, 離れた先の悪い答えに止まる

    Parameters
    ----------
    found: Mapping[float, Trial]
        大きさから, 試した結果
    now: float
        今の大きさ
    reach: float
        残りの式だけを小さくしたときに, 始めの値から動く距離

    Returns
    ----------
    size: float
        選んだ大きさ (小さくする理由が無ければ, 今の大きさ)
    """
    sizes = [size for size in found if size <= now]
    levels, size = levels_of(found, now), sizes[0]

    # 始めの値で条件を全て満たしていて, 残りの式も動かさなければ, 直しの大きさを測
    # れない
    if not levels and not reach:
        return now

    # 小さい側から見て, 破れが最初に最も小さくなる大きさと, 同じ良さで続く大きさの
    # 上の端. もっと大きい大きさでも, 値が振り切れて破れが小さく見えることがある
    # ので, 一度悪くなった先は使わない
    if levels:
        row = [levels[item] for item in sizes]
        end = next((turn for turn in range(len(row) - 1)
                    if row[turn + 1] > EVEN * row[turn]), len(row) - 1)
        least = min(row[:end + 1])
        size = sizes[next((turn for turn in range(row.index(least), end)
                           if row[turn + 1] > EVEN * least), end)]

    # 答えより小さい大きさでは届かないことがあるので, 1 つ上を使う. 残りの式を小
    # さくするのに, もっと遠くまで動く必要があれば, その距離に合わせる. 届かないま
    # ま学習を終えると, 最後の仕上げが遠くの別の答えまで一度に動くことがある
    size = min((item for item in sizes if item > size), default=now)
    size = max(size, min((item for item in sizes if item >= reach),
                         default=now))

    # 今の大きさで動いても, 残りの式が始めの値よりはるかに悪くならなければ, 良
    # い答えから離れる心配が無い
    if not is_far_worse(found, now, size):
        size = now

    return size


def widest_size(found: Mapping[float, Trial], now: float) -> float:
    """
    小さくした値を, 良さが変わらない一番大きい大きさに戻す関数

    全ての値を同じ大きさで比べて小さくするので, 小さくする必要の無い値も含まれる

    Parameters
    ----------
    found: Mapping[float, Trial]
        大きさから, 試した結果
    now: float
        今の大きさ

    Returns
    ----------
    size: float
        選んだ大きさ (今の大きさから 1 まで)
    """
    levels, size = levels_of(found, now), now
    limit = EVEN * levels.get(now, 0)
    for item in (item for item in found if now < item <= 1):
        if levels.get(item, 0) > limit or is_far_worse(found, item, now):
            break
        size = item

    return size


def is_far_worse(
    found: Mapping[float, Trial], large: float, small: float
) -> bool:
    """
    大きい方で動くと, 残りの式が始めの値よりはるかに悪くなるかを返す関数

    Parameters
    ----------
    found: Mapping[float, Trial]
        大きさから, 試した結果
    large: float
        大きい方の大きさ
    small: float
        小さい方の大きさ

    Returns
    ----------
    worse: bool
        悪くなる量の中央値が, 小さい方の GAIN 倍を超えるか. 一番小さい大きさで
        は始めの値からほとんど動かないので, その値を始めの値での値とみなす
    """
    start = found[min(found)].middle
    lost = [found[size].middle - start for size in (large, small)]
    worse = lost[0] > GAIN * max(lost[1], 0)

    return worse


def levels_of(found: Mapping[float, Trial], now: float) -> dict[float, float]:
    """
    大きさごとに, 始めの値での破れと比べた割合を平均する関数

    Parameters
    ----------
    found: Mapping[float, Trial]
        大きさから, 試した結果
    now: float
        今の大きさ

    Returns
    ----------
    levels: dict[float, float]
        大きさから割合. 始めの値と同じだけ破れば 0.5 で, 満たせば 0, はるかに大
        きく破れば 1 (始めの値で破った条件が無ければ空)
    """
    table = torch.stack([trial.shares for trial in found.values()])
    if not table.shape[1]:
        return {}

    # 求める値を動かしても変わらない要素と, 始めから満たしているとみなす要素を除く
    needs = 1 / table[list(found).index(now)].clamp(min=SLIGHT) - 1
    moved = table.max(0).values - table.min(0).values > SLIGHT
    needs = torch.where(moved, needs, 0.0)
    told = moved & (needs >= SLIGHT * needs.max())
    levels = {size: float(row[told].mean())
              for size, row in zip(found, table) if told.any()}

    return levels


def begin_of(unknowns: Unknowns) -> dict[str, torch.Tensor]:
    """
    始めの値を, 1 組分だけ返す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値 (始めの値を何通りも試すときは, 今の一番良い組を使う)

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値
    """
    values = {name: unknowns.inward(name, value.detach())
              for name, value in unknowns.actual().items()}

    return values


def opening_of(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping
) -> dict:
    """
    始めの値で破っている条件の要素と, その破れの量を集める関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    names: Iterable[str]
        乗数を使う満たす式の名前
    batch: Mapping
        大きさを測るときに使う, 1 回分の値

    Returns
    ----------
    opening: dict
        条件の名前から, 要素の番号と, 破った量 (破っていない条件は含めない)
    """
    opening, values = {}, begin_of(joint.unknowns)
    with untouched(joint), torch.set_grad_enabled(composition.sloped):
        scope = composition.scope(joint, batch,
                                  composition.generator("train"), values)
        for name in names:
            amounts = amounts_of(composition, scope, name)
            spots = ((amounts > 0) & amounts.isfinite()).nonzero()[:, 0]
            spots = spots[::max(1, math.ceil(len(spots) / SPOTS))]
            if len(spots):
                opening[name] = (spots, amounts[spots])

    return opening


def amounts_of(
    composition: Composition, scope: Scope, name: str
) -> torch.Tensor:
    """
    条件を破った量を, 要素の順に並べる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    scope: Scope
        式に渡す Scope
    name: str
        条件の名前

    Returns
    ----------
    amounts: torch.Tensor
        要素ごとの, 破った量の絶対値
    """
    amounts = composition.terms[name].formula.broken(
        composition.scope_of(name, scope)
    ).detach().abs().reshape(-1)

    return amounts


def trial_of(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, begin: Mapping[str, torch.Tensor],
    opening: Mapping[str, tuple], generator: torch.Generator
) -> Trial:
    """
    今の大きさで値を何組か選び, 条件の破れと残りの式の値をまとめる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    names: Iterable[str]
        乗数を使う満たす式の名前
    batch: Mapping
        大きさを測るときに使う, 1 回分の値
    begin: Mapping[str, torch.Tensor]
        始めの値を書いた名前から, 元の単位での始めの値
    opening: Mapping[str, tuple]
        始めの値で破っている条件の名前から, 要素の番号と, 破った量
    generator: torch.Generator
        乱数生成器

    Returns
    ----------
    trial: Trial
        まとめた結果 (どの組も計算できなければ, 値は無限大)
    """
    names, found = list(names), []
    terms = [name for name in composition.terms if name not in names]
    heavy = is_heavy(composition, names)
    for turn in range(SIZE_DRAWS):
        values = trial_values(joint.unknowns, begin, generator, turn % 2 == 1)
        with untouched(joint), torch.set_grad_enabled(composition.sloped):
            scope = composition.scope(joint, batch,
                                      composition.generator("train"), values)
            strains = [float(composition.terms[name].formula.strain(
                composition.scope_of(name, scope)
            ).mean()) for name in names]
            rest = 0.0 if heavy else float(
                cost_of(composition, scope, terms).detach()
            )
            shares = [torch.zeros(0)]
            for name, (spots, before) in opening.items():
                amounts = amounts_of(composition, scope, name)[spots]
                shares.append((amounts / (amounts + before)).cpu())
        if all(map(math.isfinite, [*strains, rest])):
            found.append((sum(strains) / max(1, len(strains)), strains, rest,
                          torch.cat(shares)))
    if not found:
        count = sum(len(spots) for spots, _ in opening.values())
        return Trial((1.0,) * len(names), math.inf, math.inf, math.inf,
                     math.inf, torch.ones(count))
    best = sorted(found, key=lambda item: item[0])[:BEST_DRAWS]
    strains = tuple(sum(parts) / len(best)
                    for parts in zip(*(item[1] for item in best)))
    rests = sorted(item[2] for item in found)

    # 要素ごとに良い組を選ぶ. 要素の多い条件では, 全ての要素が同時に良くなる組は
    # ほとんど無い
    shares = torch.stack([item[3] for item in found]).nan_to_num(1.0)
    trial = Trial(
        strains, sum(strains) / max(1, len(strains)),
        min(item[2] for item in found if item[0] <= best[0][0] + CLOSE),
        rests[-1] - rests[0], rests[len(rests) // 2],
        shares.sort(0).values[min(LUCKY, len(found) - 1):][:BEST_DRAWS].mean(0)
    )

    return trial


def is_heavy(composition: Composition, names: Iterable[str]) -> bool:
    """
    残りの式の値を, 大きさを決めるのに使わない課題かを返す関数

    モデルを使う課題では, 計算が重く, 値もモデルの重みで変わる. 動かすものを分け
    た課題と stop を使う課題では, 合計が良し悪しを表さない

    Parameters
    ----------
    composition: Composition
        並べた行
    names: Iterable[str]
        乗数を使う満たす式の名前

    Returns
    ----------
    heavy: bool
        使わない課題か
    """
    terms = [name for name in composition.terms if name not in names]
    heavy = bool(composition.settings["models"] or composition.grouped
                 or composition.stopped(terms))

    return heavy


def trial_values(
    unknowns: Unknowns, begin: Mapping[str, torch.Tensor],
    generator: torch.Generator, together: bool
) -> dict:
    """
    大きさを試すための値を 1 組選ぶ関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    begin: Mapping[str, torch.Tensor]
        始めの値を書いた名前から, 元の単位での始めの値
    generator: torch.Generator
        乱数生成器
    together: bool
        範囲の無い値の全ての要素を, ほぼ同じ値にするか. 要素の多い値の平均は,
        要素ごとに選ぶと, どの大きさでも 0 に近いままになるため

    Returns
    ----------
    values: dict
        名前から, 範囲を -1 から 1 に直した値
    """
    values = unknowns.draw(generator)
    for name in unknowns.loose():
        away = values[name] - unknowns.edge(name)
        if together:
            away = 0.9 * away.reshape(-1)[0] + 0.1 * away
        base = unknowns.inward(name, begin[name]) if name in begin else (
            unknowns.edge(name)
        )
        values[name] = base + away

    return values


def cost_of(
    composition: Composition, scope: Scope, names: Iterable[str]
) -> torch.Tensor:
    """
    式の, 重みを掛けた合計を計算する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    scope: Scope
        式に渡す Scope
    names: Iterable[str]
        合計する式の名前

    Returns
    ----------
    cost: torch.Tensor
        合計 (式が無ければ 0)
    """
    cost = sum((composition.terms[name].weight
                * composition.terms[name].formula.value(
                    composition.scope_of(name, scope)
                ) for name in names), torch.zeros(()))

    return cost


def scales_of(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, seed: int
) -> Scales:
    """
    範囲の中で無作為に選んだ値で, 条件と残りの式の大きさを測る関数

    学習の進み具合で変わる式がある課題では, 途中の時点でも測り, 時点ごとに一番
    大きい値を使う. 条件が始めは無いのと同じ (いつも 0) 課題で, 終わりの大きさ
    を見落とさないため

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    names: Iterable[str]
        乗数を使う満たす式の名前
    batch: Mapping
        大きさを測るときに使う, 1 回分の値
    seed: int
        乱数の種

    Returns
    ----------
    scales: Scales
        測った大きさ
    """
    names, parts = list(names), []
    for stage in STAGES if composition.staged else (1.0,):
        parts.append(scales_at(composition, joint, names, batch, seed, stage))

    # いつも 0 の式は大きさが決まらないので, 1 とする
    scales = Scales(
        {name: max(part.gaps[name] for part in parts) or 1.0
         for name in names},
        {name: max(part.rests[name] for part in parts) or 1.0
         for name in names},
        max(part.rest for part in parts) or 1.0,
        max(part.slope for part in parts)
    )

    return scales


def scales_at(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, seed: int, stage: float
) -> Scales:
    """
    学習の 1 つの時点で, 条件と残りの式の大きさを測る関数

    競い合う式は, 足すと打ち消し合う. 動かすものが違う式と, stop を使う式のある
    課題の式は, 分けて測る

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    names: Iterable[str]
        乗数を使う満たす式の名前
    batch: Mapping
        大きさを測るときに使う, 1 回分の値
    seed: int
        乱数の種
    stage: float
        学習の進み具合 (0 から 1)

    Returns
    ----------
    scales: Scales
        測った大きさ (いつも 0 の式では 0)
    """
    names, generator = list(names), generator_of("scale", seed)
    sides = []
    for moves, terms in composition.groups().items():
        terms = [name for name in terms if name not in names]
        parts = [terms] if not composition.stopped(terms) else [
            [name] for name in terms
        ]
        sides += [(moves, part) for part in parts if part]
    sides = sides or [(None, [])]
    gaps, slopes = {name: [] for name in names}, []
    costs: list = [[] for _ in sides]
    for _ in range(SCALE_DRAWS):
        values = {name: value.requires_grad_() for name, value
                  in joint.unknowns.draw(generator).items()}
        # モデルの状態と, 学習で引く乱数は変えない
        with untouched(joint):
            scope = composition.scope(joint, batch,
                                      composition.generator("train"), values,
                                      stage)
            for name in names:
                gap = composition.terms[name].formula.gap(
                    composition.scope_of(name, scope)
                ).detach()
                gaps[name].append(gap)
            parts = []
            for (moves, terms), rows in zip(sides, costs):
                cost = cost_of(composition, scope, terms)
                rows.append(cost.detach())
                parts.append((cost, moved_parts(joint, values, moves)))
            slopes.append(slope_of(parts))

    spreads: dict = {}
    for (moves, _), rows in zip(sides, costs):
        spreads[moves] = math.hypot(spreads.get(moves, 0.0), spread_of(rows))
    whole = math.hypot(*spreads.values())
    slopes = sorted(slope for slope in slopes if math.isfinite(slope))
    scales = Scales(
        {name: spread_of(rows) for name, rows in gaps.items()},
        {name: spreads.get(composition.terms[name].moves, whole)
         for name in names},
        whole, slopes[len(slopes) // 2] if slopes else 0.0
    )

    return scales


def moved_parts(
    joint: Joint, values: Mapping[str, torch.Tensor],
    moves: Optional[Iterable[str]]
) -> list:
    """
    式が動かすものを, 選んだ値とモデルの重みから集める関数

    Parameters
    ----------
    joint: Joint
        学習するモデルと求める値
    values: Mapping[str, torch.Tensor]
        求める値の名前から, 選んだ値
    moves: Optional[Iterable[str]]
        動かすものの名前 (None なら全て)

    Returns
    ----------
    parts: list
        選んだ値と, 学習するパラメータ
    """
    moves = [*values, *joint.networks] if moves is None else moves
    parts = [values[name] for name in moves if name in values]
    parts += joint.movable([name for name in moves if name in joint.networks])

    return parts


def slope_of(costs: Iterable[tuple[torch.Tensor, list]]) -> float:
    """
    動かすものごとの, 値の勾配を合わせたノルムを計算する関数

    Parameters
    ----------
    costs: Iterable[tuple[torch.Tensor, list]]
        1 つの数と, その式が動かすものの組

    Returns
    ----------
    slope: float
        勾配のノルム (動かすものに依らなければ 0)
    """
    found: dict = {}
    for cost, parts in costs:
        if not cost.requires_grad or not parts:
            continue
        slopes = torch.autograd.grad(cost, parts, retain_graph=True,
                                     allow_unused=True)
        for part, slope in zip(parts, slopes):
            if slope is not None:
                found[id(part)] = found.get(id(part), 0) + slope
    slope = math.sqrt(sum(float(slope.abs().square().sum())
                          for slope in found.values()))

    return slope


def spread_of(values: Iterable[torch.Tensor]) -> float:
    """
    何組かの値の散らばりを, 1 つの数で返す関数

    中央値からの差の中央値なので, 一部の組だけの極端な値に引っ張られない. 計算
    できない値 (NaN と無限大) は除く

    Parameters
    ----------
    values: Iterable[torch.Tensor]
        組ごとの値 (どの組も同じ形)

    Returns
    ----------
    spread: float
        散らばり. どの組も同じ値なら, その値の大きさ
    """
    rows = torch.stack([
        (torch.view_as_real(value) if value.is_complex() else value)
        .detach().cpu().double().reshape(-1) for value in values
    ])
    rows = torch.where(rows.isfinite(), rows, math.nan)
    away = (rows - rows.nanmedian(0).values).abs()

    # 要素ごとの散らばりの中央値. 半分より多くの組で同じ値になる要素は, 差の平
    # 均で測る
    for sizes in (away.nanmedian(0).values, away.nanmean(0),
                  rows.abs().nanmedian(0).values):
        sizes = sizes[sizes > 0]
        if len(sizes):
            return float(sizes.median())

    return 0.0


def unsettled_names(
    composer: "Composer", data: Iterable[str], rest: float
) -> list[str]:
    """
    範囲の無い求める値のうち, まだ動いている途中のものを返す関数

    大きさの違い過ぎる値を範囲を書かずに一緒に求めると, 答えに届かないまま学習
    が終わることがある. 答えに届いていれば, 値を動かす力 (値と勾配の積) は 0 に
    近い

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前
    rest: float
        学習の前に測った, 残りの式の散らばり

    Returns
    ----------
    names: list[str]
        求める値の名前. モデル, 点, データ, 乱数を使う課題では調べない (空)
    """
    composition, joint = composer.composition, composer.model
    unknowns = joint.unknowns
    if not unknowns.loose() or not is_steady(composer, data):
        return []

    # 始めの値の違う組を同時に解いたときは, 一番良い組の値と勾配を使う
    values = dict(unknowns.scaled.items())
    with torch.enable_grad():
        if composer.starts is None:
            loss = composition.losses(composition.scope(joint, {}),
                                      joint.pressures)["loss"]
        else:
            loss, _, _ = composer.starts.losses(joint, {})
        slopes = torch.autograd.grad(loss, list(values.values()),
                                     allow_unused=True)
    least = UNSETTLED * (abs(float(loss.detach())) + FLOOR * rest)
    names = []
    for (name, value), slope in zip(values.items(), slopes):
        if name not in unknowns.loose() or slope is None:
            continue
        pull = ((value - unknowns.edge(name)) * slope).detach().abs()
        if composer.starts is not None:
            pull = pull[int(unknowns.leader)]
        if float(pull.max()) > least:
            names.append(name)

    return names
