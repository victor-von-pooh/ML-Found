# 始めの値だけが違う組を同時に解き, 一番良い組を選ぶ部分. 山や谷の多い課題は
# 始めの値によって違う答えに止まり, 1 組だけでは良い答えに届いたかが分からない.
# 組は 1 つ目の軸に並べ, 式は 1 組のときと同じ物を torch.vmap で計算する
from functools import partial
import math
from typing import Callable, Iterable, Mapping, Optional

import torch
from torch.func import functional_call

from ml_found.compose.definition import Composition
from ml_found.compose.parts import Joint
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError

# 条件を守ったとみなす破った量の, 比べる値の大きさに対する割合. 乗数で満たす
# 条件には, 丸めの誤差より大きい破れが残り, その量は組ごとに違う. 0 だけを
# 守ったとみなすと, 破れの小ささだけで, 小さくする値の悪い組を選んでしまう
SLACK = 1e-4

# 学習しながら強さを決める条件で, 守ったとみなす破った量の, 比べる値の大きさに対
# する割合. 範囲の点ごとの条件は, 乗数で満たす条件ほど細かくは守れない. わずかに破
# ると小さくする値も同じくらい良くなるので, 差がこの割合より小さい組は同じ良さとみ
# なし, 破った量の小さい方を選ぶ
HELD_SLACK = 0.01

# 比べる値の片側が 0 の条件で, 値の大きさの目安を測る組の数の上限
SCALE_GROUPS = 16

# まとめて計算した値が 1 組ずつの値と合うかを試す組の数と, 許す差の割合
TRIAL_GROUPS = 3
AGREEMENT = 1e-3


class Starts:
    def __init__(self, composition: Composition, joint: Joint, batch: Mapping):
        # 並べた行を保存
        self.composition = composition

        # 学習の前の値から, 満たす式ごとの大きさの目安と, まとめて計算できる
        # かを決める
        self.together = False
        self.scales: dict = {}
        self.scales = self.measure_scales(joint, batch)
        self.together = self.agrees(joint, batch)

    def each(
        self, function: Callable[..., dict], *inputs: Mapping,
        generator: Optional[torch.Generator] = None
    ) -> dict:
        """
        組ごとに同じ計算をして, 結果を 1 つ目の軸に並べる関数

        Parameters
        ----------
        function: Callable[..., dict]
            1 組分の値を受け取り, 名前から値の辞書を返す計算
        inputs: Mapping
            名前から, 1 つ目の軸に組を並べた値
        generator: Optional[torch.Generator] = None
            計算の中で使う乱数生成器 (None なら学習の乱数)

        Returns
        ----------
        results: dict
            名前から, 組の順に並べた値 (乱数は, どの組も同じ値を引く)
        """
        if self.together:
            results = torch.vmap(function, randomness="same")(*inputs)
            return results

        # まとめて計算できない式では, 組ごとに乱数を戻しながら 1 組ずつ計算
        before = (torch.get_rng_state() if generator is None
                  else generator.get_state())
        rows = []
        for index in range(len(next(iter(inputs[0].values())))):
            if generator is None:
                torch.set_rng_state(before)
            else:
                generator.set_state(before)
            rows.append(function(*(
                {name: value[index] for name, value in item.items()}
                for item in inputs
            )))
        results = {name: torch.stack([row[name] for row in rows])
                   for name in rows[0]}

        return results

    def losses(
        self, joint: Joint, batch: Mapping, progress: float = 1.0
    ) -> tuple[torch.Tensor, dict, dict]:
        """
        全ての組を同時に小さくする loss と, 記録に使う値を計算する関数

        値を計算できない組は, ほかの組を止めないように loss から除く

        Parameters
        ----------
        joint: Joint
            学習する求める値
        batch: Mapping
            引いた点
        progress: float = 1.0
            学習の進み具合

        Returns
        ----------
        losses: tuple[torch.Tensor, dict, dict]
            loss (値は一番良い組の合計, 勾配は組ごとの合計の勾配), その組の
            式ごとの値, 式ごとに合計へ足す値 (組の合計)

        Raises
        ----------
        FormulaError
            全ての組で値を計算できない場合
        """
        scaled = {name: fenced(value)
                  for name, value in joint.unknowns.scaled.items()}
        found = self.each(
            partial(self.loss_of, joint, batch, None, progress=progress),
            scaled, *pressure_states(joint)
        )
        self.record(joint, batch, found)
        fine = found["loss"].detach().isfinite()
        if not fine.any():
            raise FormulaError(lost_text(len(fine)))
        totals = {name: torch.where(fine, value, torch.zeros_like(value)).sum()
                  for name, value in found.items()}

        # 記録には, 一番良い組の値を使う. その組が計算できなくなっていれば,
        # 残りの組の中で合計が最も小さい組の値にする
        shown = int(joint.unknowns.leader)
        if not fine[shown]:
            shown = int(torch.where(fine, found["loss"], math.inf).argmin())
        values = {name: value[shown].detach() for name, value in found.items()
                  if "/" not in name}
        loss = totals["loss"] - totals["loss"].detach() + values.pop("loss")
        shares = {name.split("/", 1)[1]: value
                  for name, value in totals.items() if "/" in name}

        return loss, values, shares

    def loss_of(
        self, joint: Joint, batch: Mapping,
        generator: Optional[torch.Generator], scaled: Mapping,
        pulls: Mapping, strengths: Mapping, progress: float = 1.0
    ) -> dict:
        """
        1 組分の, 小さくする値を計算する関数

        Parameters
        ----------
        joint: Joint
            学習する求める値
        batch: Mapping
            引いた点
        generator: Optional[torch.Generator]
            式の中の乱数の生成器
        scaled: Mapping
            組の, 範囲を -1 から 1 に直した値
        pulls: Mapping
            満たす式の名前から, 組の乗数
        strengths: Mapping
            満たす式の名前から, 組の強さ
        progress: float = 1.0
            学習の進み具合

        Returns
        ----------
        found: dict
            loss (合計) と式ごとの値. 動かすものを式ごとに決めた課題では,
            share/ と式の名前から, 合計に足す値も入れる. 学習しながら強さを決
            める条件があれば, gap/ と式の名前から, 左と右の差も入れる
        """
        scope = self.composition.scope(joint, batch, generator, scaled,
                                       progress)
        multipliers = {
            name: partial(functional_call, multiplier,
                          {"value": pulls[name], "strength": strengths[name]})
            for name, multiplier in joint.pressures.items()
        }
        gaps = {}

        def pressed(name: str, gap: torch.Tensor) -> torch.Tensor:
            """
            学習しながら強さを決める条件の, 小さくする値を計算する関数

            Parameters
            ----------
            name: str
                条件の名前
            gap: torch.Tensor
                左と右の差

            Returns
            ----------
            value: torch.Tensor
                条件を守らせるために足す値
            """
            hold, gaps[name] = joint.holds.named[name], gap.detach()
            value = hold.pressed(gap, hold.made(batch), pulls[name],
                                 strengths[name])

            return value

        if joint.holds is not None:
            multipliers.update({name: partial(pressed, name)
                                for name in joint.holds.names})
        found = self.composition.losses(scope, multipliers)
        if self.composition.grouped:
            shares = self.composition.shares(scope, found, multipliers)
            found.update({f"share/{name}": value
                          for name, value in shares.items()})
        found.update({f"gap/{name}": gap for name, gap in gaps.items()})

        return found

    def record(self, joint: Joint, batch: Mapping, found: dict) -> None:
        """
        学習しながら強さを決める条件の, 組ごとの破った量を記録する関数

        Parameters
        ----------
        joint: Joint
            学習する求める値
        batch: Mapping
            引いた点
        found: dict
            loss_of の結果を組の順に並べたもの. 左と右の差は取り除く

        Returns
        ----------
        None
        """
        if joint.holds is None:
            return
        for name, hold in joint.holds.named.items():
            hold.record(found.pop(f"gap/{name}"), hold.made(batch))
        joint.holds.record(torch.stack([
            self.composition.goal(found, apart).detach()
            for apart in joint.holds.apart
        ]))

    def gaps(
        self, joint: Joint, names: Iterable[str], progress: float = 1.0,
        values: Optional[Mapping[str, torch.Tensor]] = None
    ) -> dict:
        """
        満たす式の左と右の差を, 組ごとに計算する関数

        Parameters
        ----------
        joint: Joint
            学習する求める値
        names: Iterable[str]
            満たす式の名前
        progress: float = 1.0
            学習の進み具合
        values: Optional[Mapping[str, torch.Tensor]] = None
            組を 1 つ目の軸に並べた, 差を計算する値 (None なら今の値)

        Returns
        ----------
        gaps: dict
            名前から, 組を 1 つ目の軸に並べた差
        """
        names = list(names)

        def gaps_of(scaled: Mapping) -> dict:
            """
            1 組分の差を計算する関数

            Parameters
            ----------
            scaled: Mapping
                組の, 範囲を -1 から 1 に直した値

            Returns
            ----------
            gaps: dict
                名前から差
            """
            scope = self.composition.scope(joint, {}, None, scaled, progress)
            gaps = {name: self.composition.terms[name].formula.gap(scope)
                    for name in names}

            return gaps

        gaps = self.each(gaps_of, dict(
            (joint.unknowns.scaled if values is None else values).items()
        ))

        return gaps

    def judge(
        self, joint: Joint, batch: Mapping, generator: torch.Generator
    ) -> dict:
        """
        組ごとの良さを測り, 一番良い組を決める関数

        条件を守った組の中で, 小さくする値の合計 (best を書いた課題では, その
        測る式) が最も良い組を選ぶ. 守った組が無ければ, 破った量が最も小さい
        組を選ぶ. 学習しながら強さを決める条件があれば, 良さがほぼ同じ組の中か
        ら, 破った量が最も小さい組を選ぶ

        Parameters
        ----------
        joint: Joint
            測る求める値
        batch: Mapping
            検証の点
        generator: torch.Generator
            検証の乱数生成器

        Returns
        ----------
        found: dict
            leader (一番良い組の番号), lost (値を計算できない組の数) と, 組の
            順に並べた値. broken (守ったとみなす量を超えて破った量), total (小
            さくする値の合計), worst (最も大きく破った量), goal (組を選ぶ値),
            measure/ と測る式の名前から, その値

        Raises
        ----------
        FormulaError
            全ての組で値を計算できない場合
        """
        with torch.set_grad_enabled(self.composition.sloped):
            found = self.each(
                partial(self.worth_of, joint, batch, generator),
                dict(joint.unknowns.scaled.items()), generator=generator
            )
        found = {name: value.detach().tolist()
                 for name, value in found.items()}

        # 値を計算できない組は, 条件を守っていても, どの組よりも悪いとみなす
        # (選ぶと, 検証の loss が計算できずに学習が止まるため)
        fine = [all(map(math.isfinite, values)) for values in zip(
            found["broken"], found["total"], found["goal"]
        )]
        if not any(fine):
            raise FormulaError(lost_text(len(fine)))
        found["lost"] = fine.count(False)
        best = self.composition.settings["best"]
        higher = best is not None and "higher" == (
            self.composition.settings["measures"][best].get("better")
        )
        orders = [
            (broken, -goal if higher else goal)
            for broken, goal in zip(found["broken"], found["goal"])
        ]
        usable = [index for index, usable in enumerate(fine) if usable]
        leader = min(usable, key=orders.__getitem__)
        if joint.holds is not None:
            broken, goal = orders[leader]
            near = [index for index in usable if orders[index][0] == broken
                    and orders[index][1] - goal <= HELD_SLACK * abs(goal)]
            leader = min(near, key=found["worst"].__getitem__)
        found["leader"] = leader

        return found

    def worth_of(
        self, joint: Joint, batch: Mapping, generator: torch.Generator,
        scaled: Mapping
    ) -> dict:
        """
        1 組分の良さを測る関数

        Parameters
        ----------
        joint: Joint
            測る求める値
        batch: Mapping
            検証の点
        generator: torch.Generator
            検証の乱数生成器
        scaled: Mapping
            組の, 範囲を -1 から 1 に直した値

        Returns
        ----------
        worth: dict
            broken, total, worst, goal (best の測る式か, 書いていなければ
            total) と, 測る式の値
        """
        composition = self.composition
        scope = composition.scope(joint, batch, generator, scaled)
        zero = torch.zeros((), device=scope.device)
        broken, total, worst = zero, zero, zero
        for name, term in composition.terms.items():
            if term.formula.relation is None:
                total = total + term.weight * term.formula.value(scope)
                continue
            amount = term.formula.broken(scope).abs()
            excess = torch.relu(amount - self.slack(joint, name, scope))
            broken = broken + term.weight * (excess ** 2).mean()
            worst = torch.maximum(worst, amount.max())
        measures = composition.measured(scope, final=False)
        best = composition.settings["best"]
        worth = {
            "broken": broken, "total": total, "worst": worst,
            "goal": total if best is None else measures[best],
            **{f"measure/{name}": value for name, value in measures.items()}
        }

        return worth

    def slack(self, joint: Joint, name: str, scope: Scope) -> torch.Tensor:
        """
        条件を守ったとみなす破った量を, 要素ごとに決める関数

        1 つの条件に, 大きさの違う上限が並ぶことがある. 全体の大きさから決め
        ると, 小さい側の違反を見逃す. 範囲の点ごとの条件では, 点によって比べる
        値が 0 に近づくので, 全ての点の中で一番大きいものから決める

        Parameters
        ----------
        joint: Joint
            測る求める値
        name: str
            満たす式の名前
        scope: Scope
            組の値を引くもの

        Returns
        ----------
        slack: torch.Tensor
            量. 片側が 0 の所は, 条件に書いた量か, 学習の前の値の大きさから
            決める
        """
        left, right = self.composition.terms[name].formula.sizes(scope)
        scale, share = self.scales[name], SLACK
        if joint.holds is not None and name in joint.holds.names:
            left, right, scale = (item.amax(0, keepdim=True) if item.ndim
                                  else item for item in (left, right, scale))
            share = HELD_SLACK
        slack = share * torch.where((left > 0) & (right > 0),
                                    torch.maximum(left, right), scale)

        return slack

    def measure_scales(self, joint: Joint, batch: Mapping) -> dict:
        """
        満たす式の値の大きさの目安を, 学習の前の値から測る関数

        Parameters
        ----------
        joint: Joint
            学習する前の求める値
        batch: Mapping
            検証の点

        Returns
        ----------
        scales: dict
            満たす式の名前から, 要素ごとの, 条件に書いた量. 書いていない所は,
            左右の大きい方の絶対値の中央値 (0 か, 計算できない所は 1)
        """
        generator = generator_of("scale")

        def sizes_of(scaled: Mapping) -> dict:
            """
            1 組分の, 左右の大きい方の絶対値を計算する関数

            Parameters
            ----------
            scaled: Mapping
                組の, 範囲を -1 から 1 に直した値

            Returns
            ----------
            sizes: dict
                満たす式の名前から大きさ
            """
            scope = self.composition.scope(joint, batch, generator, scaled)
            sizes = {name: torch.maximum(*term.formula.sizes(scope))
                     for name, term in self.composition.terms.items()
                     if term.formula.relation is not None}

            return sizes

        scaled = {name: value.detach()[:SCALE_GROUPS]
                  for name, value in joint.unknowns.scaled.items()}
        with torch.set_grad_enabled(self.composition.sloped):
            sizes = self.each(sizes_of, scaled, generator=generator)
            scope = self.composition.scope(joint, batch, generator, {
                name: value[0] for name, value in scaled.items()
            })
        scales = {}
        for name, size in sizes.items():
            # nanmedian は, 古い PyTorch では Mac の GPU で計算できない
            known = torch.where(size.isfinite(), size, math.nan).cpu()
            middle = known.nanmedian(dim=0).values.nan_to_num(nan=0.0)
            middle = torch.where(middle > 0, middle, 1.0).to(size.device)

            # 条件に書いた量があれば, その量と比べる. 範囲の広い課題では学習の
            # 前の値が大き過ぎ, 体積を 500 にする条件で体積が 0 の組も守ったこ
            # とになるため
            amount = self.composition.written(name, scope)
            scales[name] = torch.where(amount.isfinite(), amount, middle)

        return scales

    def agrees(self, joint: Joint, batch: Mapping) -> bool:
        """
        まとめて計算した値と勾配が, 1 組ずつの値と合うかを返す関数

        Parameters
        ----------
        joint: Joint
            学習する前の求める値
        batch: Mapping
            検証の点

        Returns
        ----------
        agrees: bool
            合えば True. 合わないか, まとめて計算できない式があれば False
        """
        alone = self.trial(joint, batch, False)
        # まとめて計算できない式で起きるエラーの種類は, 式によって違う
        try:
            grouped = self.trial(joint, batch, True)
        except Exception:
            return False
        agrees = all(map(close, alone, grouped))

        return agrees

    def trial(
        self, joint: Joint, batch: Mapping, together: bool
    ) -> list[torch.Tensor]:
        """
        始めの数組で, 値と勾配を計算する関数

        Parameters
        ----------
        joint: Joint
            学習する前の求める値
        batch: Mapping
            検証の点
        together: bool
            まとめて計算するか

        Returns
        ----------
        results: list[torch.Tensor]
            組の順に並べた値と勾配
        """
        states = [{name: value.detach()[:TRIAL_GROUPS]
                   for name, value in item.items()}
                  for item in (joint.unknowns.scaled, *pressure_states(joint))]
        for value in states[0].values():
            value.requires_grad_()
        self.together = together
        generator = generator_of("trial")
        found = self.each(partial(self.loss_of, joint, batch, generator),
                          *states, generator=generator)
        slopes = torch.autograd.grad(
            found["loss"].sum(), list(states[0].values()), allow_unused=True
        )
        generator = generator_of("trial")
        with torch.set_grad_enabled(self.composition.sloped):
            worth = self.each(
                partial(self.worth_of, joint, batch, generator), states[0],
                generator=generator
            )
        results = [value.detach() for value in (*found.values(),
                                                *worth.values(), *slopes)
                   if value is not None]

        return results


def lost_text(count: int) -> str:
    """
    全ての組で式の値を計算できなくなったときの文を返す関数

    Parameters
    ----------
    count: int
        組の数

    Returns
    ----------
    text: str
        画面に出す文
    """
    text = (
        f"始めの値の違う {count:,} 組の全てで、式の値が NaN か無限大になりまし"
        "た。0 で割る所や、log と sqrt に 0 以下の値が入る所が無いかを確認して"
        "ください。求める値の low と high を、計算できる範囲に狭めると直せます。"
        "学習の途中で起きたときは、学習率を下げてください。"
    )

    return text


def pressure_states(joint: Joint) -> tuple[dict, dict]:
    """
    満たす式の乗数と強さを, 名前ごとに返す関数

    Parameters
    ----------
    joint: Joint
        学習する求める値

    Returns
    ----------
    states: tuple[dict, dict]
        満たす式の名前から, 組を 1 つ目の軸に並べた乗数と強さ
    """
    held = {} if joint.holds is None else joint.holds.named
    states = (
        {**{name: item.value for name, item in joint.pressures.items()},
         **{name: hold.multiplier() for name, hold in held.items()}},
        {name: item.strength
         for name, item in {**joint.pressures, **held}.items()}
    )

    return states


def fenced(value: torch.Tensor) -> torch.Tensor:
    """
    計算できない勾配を, その組だけ 0 にして通す値を返す関数

    1 つの組の勾配が NaN になっても, 残りの組の学習を続けられるように

    Parameters
    ----------
    value: torch.Tensor
        組を 1 つ目の軸に並べた求める値

    Returns
    ----------
    fence: torch.Tensor
        値は同じで, 勾配だけを直すもの
    """
    fence = value.view_as(value)
    if fence.requires_grad:
        fence.register_hook(finite_slope)

    return fence


def finite_slope(slope: torch.Tensor) -> torch.Tensor:
    """
    NaN か無限大のある組の勾配を, 0 にする関数

    Parameters
    ----------
    slope: torch.Tensor
        組を 1 つ目の軸に並べた勾配

    Returns
    ----------
    slope: torch.Tensor
        直した勾配
    """
    fine = slope.isfinite().reshape(len(slope), -1).all(1)
    slope = torch.where(fine.reshape(-1, *[1] * (slope.ndim - 1)), slope,
                        torch.zeros_like(slope))

    return slope


def close(one: torch.Tensor, other: torch.Tensor) -> bool:
    """
    2 通りに計算した値が合うかを返す関数

    Parameters
    ----------
    one: torch.Tensor
        値
    other: torch.Tensor
        別の方法で計算した値

    Returns
    ----------
    close: bool
        計算できない所が同じで, 残りの差が AGREEMENT の割合までなら True
    """
    fine = one.isfinite()
    if not torch.equal(fine, other.isfinite()):
        return False
    one, other = one[fine], other[fine]
    if not one.numel():
        return True
    close = bool((one - other).abs().max() <= (
        AGREEMENT * one.abs().max() + 1e-6
    ))

    return close


def clip_groups(
    slopes: Iterable[torch.Tensor], limit: Optional[float]
) -> torch.Tensor:
    """
    組ごとに勾配のノルムを求め, 上限があれば組ごとにクリップする関数

    全ての組のノルムでまとめてクリップすると, 勾配の大きい組が残りの組の歩幅
    まで縮める

    Parameters
    ----------
    slopes: Iterable[torch.Tensor]
        求める値ごとの, 組を 1 つ目の軸に並べた勾配
    limit: Optional[float]
        ノルムの上限 (None なら求めるだけ)

    Returns
    ----------
    norms: torch.Tensor
        クリップ前の, 組ごとのノルム
    """
    slopes = list(slopes)
    norms = torch.stack([
        torch.linalg.vector_norm(slope.reshape(len(slope), -1), dim=1)
        for slope in slopes
    ]).norm(dim=0)
    if limit is not None:
        rate = (limit / (norms + 1e-6)).clamp(max=1.0)
        for slope in slopes:
            slope.mul_(rate.reshape(-1, *[1] * (slope.ndim - 1)))

    return norms
