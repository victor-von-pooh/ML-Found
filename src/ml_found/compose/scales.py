# 学習の前に, 求める値と式の大きさを測ってそろえる部分. 1 回の更新で動く幅は学
# 習率で決まるので, 範囲の無い求める値は, 答えに近い大きさを 1 として動かす. 条
# 件を守らせる強さは, 条件と残りの式の値の散らばりから決める. どちらも, 式や単
# 位に何倍を掛けても同じ答えに届くようにするため
import math
from typing import (
    TYPE_CHECKING, Iterable, Mapping, NamedTuple, Optional
)

import torch

from ml_found.compose.checks import untouched
from ml_found.compose.definition import STAGES, Composition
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

# 式の値の散らばりを測るときに, 値を選ぶ回数
SCALE_DRAWS = 32

# 学習の終わりに, 値を動かす力が式の値のこの割合より大きければ, 動いている途中
# とみなす. 式の値が 0 に近い課題では, 散らばりにもう 1 つの割合を掛けて比べる
UNSETTLED = 0.1
FLOOR = 1e-3


class Trial(NamedTuple):
    # 1 つの大きさで選んだ値の結果. 条件ごとの破れと, その平均, 条件の破れの少
    # ない組での残りの式の最小, 残りの式の値の幅 (モデルを使う課題では, 残りの
    # 式の計算が重く, 値もモデルの重みで変わるので, どちらも 0)
    strains: tuple
    strain: float
    rest: float
    width: float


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
    さがあれば替える. 初めに全ての値を同じ大きさで比べ, 次に 1 つずつ比べ直す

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
    groups = [loose] if loose else []
    if len(loose) > 1:
        groups += [[name] for name in loose]
    for group in groups:
        found = {}
        for size in SIZES:
            unknowns.assign({**sizes, **dict.fromkeys(group, size)})
            found[size] = trial_of(composition, joint, names, batch, begin,
                                   generator_of("size", seed))
        sizes.update(dict.fromkeys(group, chosen_size(found, sizes[group[0]])))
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


def trial_of(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, begin: Mapping[str, torch.Tensor],
    generator: torch.Generator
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
    generator: torch.Generator
        乱数生成器

    Returns
    ----------
    trial: Trial
        まとめた結果 (どの組も計算できなければ, 値は無限大)
    """
    # 動かすものを分けた課題と stop を使う課題では, 残りの式の合計が良し悪しを表
    # さないので比べない
    names, found = list(names), []
    terms = [name for name in composition.terms if name not in names]
    heavy = (composition.settings["models"] or composition.grouped
             or composition.stopped(terms))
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
        if all(map(math.isfinite, [*strains, rest])):
            found.append((sum(strains) / max(1, len(strains)), strains, rest))
    if not found:
        return Trial((1.0,) * len(names), math.inf, math.inf, math.inf)
    best = sorted(found, key=lambda item: item[0])[:BEST_DRAWS]
    strains = tuple(sum(parts) / len(best)
                    for parts in zip(*(item[1] for item in best)))
    rests = [rest for _, _, rest in found]
    trial = Trial(
        strains, sum(strains) / max(1, len(strains)),
        min(rest for strain, _, rest in found if strain <= best[0][0] + CLOSE),
        max(rests) - min(rests)
    )

    return trial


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
    unknowns, moving = joint.unknowns, composition.moving(data)
    if not unknowns.loose() or any(
        composition.uses(term.formula) & moving
        for term in composition.terms.values()
    ):
        return []

    # 条件だけの課題では, 守れていれば, その値が答え
    leader = 0 if composer.starts is None else int(unknowns.leader)
    pressures = joint.pressures
    if set(composition.terms) == set(pressures) and not any(
        bool(item.broken()[leader]) for item in pressures.values()
    ):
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
            pull = pull[leader]
        if float(pull.max()) > least:
            names.append(name)

    return names
