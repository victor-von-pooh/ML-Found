# 測ったデータから求めた値が, 1 つに決まっているかを調べる部分. 2 つの値の比だ
# けが式に効く課題などでは, 同じくらい合う答えがいくつもあり, 始めの値によって
# 違う答えに止まる. 結果には 1 組の値だけが出るので, 使う人は本当の値と受け取っ
# てしまう
#
# 調べ方は, 別の答えを実際に作ってみること. 1 つの値をずらして止め, 残りの値を
# 合わせ直す. それでも小さくする式の値が増えなければ, その値はデータから決まっ
# ていない. ずらす値は, 答えの近くで式の値が一番変わりにくい向きから選ぶ
#
# 調べるのは, データとの差を小さくする式だけの課題. 費用を小さくする課題や条件
# を守らせる課題では, 同じ良さの答えがいくつもあっておかしくない
import ast
from collections import deque
import logging
import math
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Mapping, NamedTuple, Optional,
    Sequence
)

from ml_modelcontrol.formula.compute import compute, tensor_of
from ml_modelcontrol.formula.syntax import FormulaError
import torch

from ml_found.compose.finishing import (
    MEMORY, MOVES, Finisher, Lost, can_finish, descend
)
from ml_found.compose.flat import Finder, FlatTerm
from ml_found.compose.unmoved import still_marks
from ml_found.compose.uses import use_formulas

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer
    from ml_found.compose.definition import Composition

# 式を計算する回数の上限の, 学習の更新の回数に対する割合. 1 回の計算の重さは更
# 新 1 回と同じなので, 時間も学習の 2 割ほどまでになる. 足りなければ, 何も伝え
# ずに終える. 値 1 つにつき 1 回は計算するので, 値がとても多い課題は始めから調
# べない (複素数は 2 個と数える)
SHARE = 0.2
MOST_VALUES = 500

# 変わりにくい向きを探すときに, 値を 1 つずつ動かす幅 (範囲を -1 から 1 に直し
# た値)
NUDGE = 0.01

# 1 つの値をずらす幅. 範囲の 1 割, 2 割, 4 割, 8 割と広げ, 一番遠い答えを例に使
# う. 0.2 が範囲の 1 割にあたる (範囲を -1 から 1 に直した値のため)
SHIFTS = (0.2, 0.4, 0.8, 1.6)

# 式の値の増え方が, 元の値のこの割合か, 残りの値を合わせ直さないときの増え方の
# この割合より小さければ, 同じくらい合う答えとみなす. 後の割合は, 誤差の無い
# データで元の値がほぼ 0 になる課題のため
SAME = 0.01
TINY = 1e-6

# 比べる数が多い課題では, SAME の代わりに, SIGNS を数の個数で割った割合を使う.
# 値を標準誤差の 2 倍ずらすと, 差の 2 乗の平均は 4 / 個数, 差の大きさの平均はそ
# の半分の割合だけ増える. 測定が多ければ値は細かく決まるので, 1% 増える答えは,
# 決まった値から大きく外れている. 単精度の丸め誤差に近い割合 (FINEST) より小さ
# くはしない
SIGNS = 4
FINEST = 1e-5

# ずらした値と一緒に変わったとみなす量の, ずらした幅に対する割合と, 文に 1 つず
# つ並べる数の上限
FOLLOWED = 0.1
SHOWN = 3

# 2 つの値の比や和が変わっていないとみなす, 片方だけを変えたときの変わり方に対
# する割合
KEPT = 0.02

# 学習の後に使う値が 2 つの答えで同じとみなす, 値の散らばりに対する差の割合. 測
# 定の誤差に隠れる差 (SAME) は, 使う値では数 % までになる
ALIKE = 0.05

# 評価の表の kind. 結論を作る側も, この文字で行を見分ける
LOOSE = "決まらない値"
DECIDED = "決まっている値"


class Another(NamedTuple):
    """
    同じくらい合う別の答え

    rows は, 変わった値ごとの name (名前), kind (LOOSE), value (結果の値),
    another (別の答えの値), usable (学習の後に使う値が, どちらの答えでもほとん
    ど同じか). 2 つの値の比や和などが決まっていれば, その行 (kind は DECIDED)
    が続く. note は, 結果の読み方の文
    """

    rows: list[dict[str, Any]]
    note: str


class Element(NamedTuple):
    # 値 1 つの名前, 結果の値, 別の答えの値, 変わった量 (範囲を -1 から 1 に直
    # した値. 2 つの値の比などでは, 片方だけを変えたときに対する割合)
    name: str
    value: Any
    another: Any
    moved: float


class Fitting(Finder):
    # データとの差を小さくする式を見つけるもの. 答えの側は, 件ごとに変わらなく
    # てもよい (繰り返しで計算した温度の全てと, 測った温度の列との差など)
    def is_moving(self, tree: ast.AST) -> bool:
        """
        件ごとに変わる値か, 学習で変わる値かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の一部

        Returns
        ----------
        moving: bool
            データか求める値を使うか
        """
        moving = self.is_learned(tree) or super(
            Fitting, self
        ).is_moving(tree)

        return moving

    def inner(
        self, tree: ast.expr, close: Callable[[ast.expr], ast.expr],
        power: Optional[int]
    ) -> Optional[FlatTerm]:
        """
        大きさか 2 乗を取る差の, 答えを替えた式を作る関数

        y - a * x - b のように続けて引いた式も, 答えの側と測った側に分ける. 決ま
        った数の項があれば分けない. x + a + b - 4 の 4 は目標の数のことが多く,
        測った側に移すと, 目標に近づける課題まで測定に合わせる課題とみなす

        Parameters
        ----------
        tree: ast.expr
            差か, 差の大きさ
        close: Callable[[ast.expr], ast.expr]
            替えた式に, 外側の計算を付ける関数
        power: Optional[int]
            平均を求める式で, 足りない累乗 (足りていれば None)

        Returns
        ----------
        found: Optional[FlatTerm]
            答えを替えた式 (差でなければ None)
        """
        parts = self.addends(tree, 1)
        sides = [[item for item in parts if self.is_learned(item[1]) == side]
                 for side in (True, False)]
        answer, known = sides
        if answer and known and all(
            super(Fitting, self).is_moving(item) for _, item in known
        ):
            tree = ast.BinOp(added(answer), ast.Sub(), added(
                [(-sign, item) for sign, item in known]
            ))
        found = super(Fitting, self).inner(tree, close, power)

        return found

    def addends(
        self, tree: ast.expr, sign: int
    ) -> list[tuple[int, ast.expr]]:
        """
        足し算と引き算でつないだ式を, 1 つずつに分ける関数

        Parameters
        ----------
        tree: ast.expr
            式
        sign: int
            式の全体に掛かる符号 (1 か -1)

        Returns
        ----------
        parts: list[tuple[int, ast.expr]]
            符号と式の組
        """
        found = self.written(tree)
        if isinstance(found, ast.BinOp) and isinstance(
            found.op, (ast.Add, ast.Sub)
        ):
            right = -sign if isinstance(found.op, ast.Sub) else sign
            parts = [*self.addends(found.left, sign),
                     *self.addends(found.right, right)]
        else:
            parts = [(sign, tree)]

        return parts

    def gaps(self, tree: ast.expr) -> list[FlatTerm]:
        """
        データとの差だけを小さくする式の, 差を返す関数

        Parameters
        ----------
        tree: ast.expr
            小さくする式

        Returns
        ----------
        gaps: list[FlatTerm]
            データとの差か, その足し算なら, 足した差の全て. ほかの式なら空
        """
        tree = self.written(tree)
        if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add):
            sides = [self.gaps(tree.left), self.gaps(tree.right)]
            gaps = sum(sides, []) if all(sides) else []
        else:
            found = self.find(tree)
            gaps = [] if found is None else [found]

        return gaps


def added(parts: Sequence[tuple[int, ast.expr]]) -> ast.expr:
    """
    符号の付いた式を足し合わせる関数

    Parameters
    ----------
    parts: Sequence[tuple[int, ast.expr]]
        符号 (1 か -1) と式の組

    Returns
    ----------
    tree: ast.expr
        足し算と引き算でつないだ式
    """
    (sign, tree), *rest = parts
    if sign < 0:
        tree = ast.UnaryOp(ast.USub(), tree)
    for sign, item in rest:
        tree = ast.BinOp(tree, ast.Add() if sign > 0 else ast.Sub(), item)

    return tree


def measured_gaps(
    composition: "Composition"
) -> list[tuple[ast.expr, FlatTerm]]:
    """
    測ったデータとの差だけを小さくする課題の, 差を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    gaps: list[tuple[ast.expr, FlatTerm]]
        小さくする式と, その中の差. 守る条件か, データとの差でない式があれば空
    """
    finder, gaps = Fitting(composition, composition.handed), []
    for term in composition.terms.values():
        found = [] if term.formula.relation else finder.gaps(term.formula.tree)
        if not found:
            return []
        gaps += [(term.formula.tree, gap) for gap in found]

    return gaps


def same_share(finisher: Finisher) -> float:
    """
    同じくらい合うとみなす, 式の値の増え方の割合を返す関数

    Parameters
    ----------
    finisher: Finisher
        学習を終えた値を持つもの

    Returns
    ----------
    share: float
        比べる数が多いほど小さい割合
    """
    composition = finisher.composer.composition
    count, signs = 0, SIGNS
    with torch.set_grad_enabled(composition.sloped):
        scope = finisher.scope(finisher.begin)
        for tree, gap in measured_gaps(composition):
            if ast.dump(gap.tree) != ast.dump(gap.square):
                # 差の大きさの平均か, 2 乗の平均の平方根
                signs = SIGNS / 2
            # 1 つの数と測った列を比べる式では, 答えの側は 1 個なので, 測った列
            # の長さで数える
            used = composition.reached(tree) & {*composition.handed}
            count += max(tensor_of(compute(gap.answer, scope)).numel(), *(
                len(composition.fixed[name]) for name in used
                if tensor_of(composition.fixed[name]).ndim
            ), 1)
    share = min(SAME, max(signs / count, FINEST))

    return share


def another_answer(
    composer: "Composer", data: Iterable[str],
    before: Mapping[str, torch.Tensor]
) -> Optional[Another]:
    """
    同じくらい合う別の答えを探す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer (求めた値は変えない)
    data: Iterable[str]
        小分けに渡したデータの名前
    before: Mapping[str, torch.Tensor]
        学習を始める直前の値 (1 度も動かなかった値を見分けるため)

    Returns
    ----------
    another: Optional[Another]
        別の答え (見つからないか, 調べない課題なら None)
    """
    if not can_finish(composer, data) or not measured_gaps(
        composer.composition
    ):
        return None
    finisher = Finisher(composer)
    if len(finisher.begin) > MOST_VALUES:
        return None
    finisher.most = int(SHARE * composer.global_step)
    finisher.still = still_line(finisher, still_marks(composer, before))
    try:
        found = farthest(finisher)
    except Lost:
        found = None
    if found is None:
        return None
    flat, lead, value, total = found
    elements = changed(finisher, flat, lead)
    kept = kept_of(*elements) if len(elements) == 2 else None
    usable = keeps_uses(finisher, flat)
    told = [(LOOSE, item) for item in elements]
    if kept is not None:
        told.append((DECIDED, kept))
    another = Another(
        [{"name": item.name, "kind": kind, "value": plain(item.value),
          "another": plain(item.another), "usable": usable}
         for kind, item in told],
        another_text(finisher, elements, kept, value, total)
        + advice_text(len(elements), usable)
    )
    composer.logger.log(logging.INFO if usable else logging.WARNING,
                        another.note)

    return another


def still_line(
    finisher: Finisher, marks: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """
    1 度も動かなかった要素を, 全ての値を並べた形にする関数

    Parameters
    ----------
    finisher: Finisher
        学習を終えた値を持つもの
    marks: Mapping[str, torch.Tensor]
        名前から, 要素ごとに, 動かなかったら True (still_marks の結果)

    Returns
    ----------
    still: torch.Tensor
        値ごとに, 動かなかったら True (複素数は, 実部と虚部の両方)
    """
    parts = []
    for name, (shape, double) in finisher.line.shapes.items():
        if name not in marks:
            mark = torch.zeros(shape, dtype=torch.bool)
        else:
            mark = marks[name][..., None] if double else marks[name]
        parts.append(mark.expand(shape).reshape(-1).to(finisher.begin.device))
    still = torch.cat(parts)

    return still


def farthest(
    finisher: Finisher
) -> Optional[tuple[torch.Tensor, int, float, float]]:
    """
    1 つの値を少しずつ遠くへずらし, 同じくらい合う一番遠い答えを返す関数

    Parameters
    ----------
    finisher: Finisher
        学習を終えた値と, 計算の回数の上限を持つもの

    Returns
    ----------
    found: Optional[tuple[torch.Tensor, int, float, float]]
        別の答え (全ての値を並べたもの), ずらした値の番号, 式の合計の結果の値と
        別の答えの値. 範囲の 1 割もずらせなければ None

    Raises
    ----------
    Lost
        答えを 1 つも見つけないうちに, 計算の回数の上限に届いた場合
    """
    # まだ小さくなる途中の値では, 残りの値を合わせ直すと小さくなって当たり前な
    # ので, 先に一番小さい所まで動かして, 結果の値と比べる
    low, high = finisher.low, finisher.high
    given, _ = finisher.slope(finisher.begin)
    base, _ = descend(finisher.slope, finisher.begin, low, high,
                      deque(maxlen=MEMORY), MOVES)
    least, pull = finisher.slope(base)
    share = same_share(finisher)
    way = flattest(finisher, base, pull, least, share)
    if way is None or not math.isfinite(given):
        return None
    found = None
    for side in sides_of(finisher, base, way):
        found = walked(finisher, base, way, side, given, least, share)
        if found is not None:
            break

    return found


def sides_of(
    finisher: Finisher, base: torch.Tensor, way: torch.Tensor
) -> tuple[float, float]:
    """
    値をずらす側を, 広く動ける順に返す関数

    2 つの抵抗の和だけが決まる課題などでは, 片方を大きくすると, もう片方が範囲の
    下の端に当たる. 一緒に動く値の余りも合わせて比べる

    Parameters
    ----------
    finisher: Finisher
        求める値の範囲を持つもの
    base: torch.Tensor
        式の値が一番小さくなった所
    way: torch.Tensor
        式の値が一番変わりにくい向き

    Returns
    ----------
    sides: tuple[float, float]
        先に試す側 (1 なら way の向き, -1 なら逆) と, もう片方の側
    """
    moved = way.abs() >= FOLLOWED
    above, below = finisher.high - base, base - finisher.low
    ahead, behind = (
        float((torch.where(way * side > 0, above, below) / way.abs())[
            moved
        ].min()) for side in (1, -1)
    )
    sides = (1.0, -1.0) if ahead >= behind else (-1.0, 1.0)

    return sides


def walked(
    finisher: Finisher, base: torch.Tensor, way: torch.Tensor, side: float,
    given: float, least: float, share: float
) -> Optional[tuple[torch.Tensor, int, float, float]]:
    """
    1 つの値を片方の側へ少しずつ遠くへずらし, 同じくらい合う一番遠い答えを返す関
    数

    Parameters
    ----------
    finisher: Finisher
        計算の回数の上限を持つもの
    base: torch.Tensor
        式の値が一番小さくなった所
    way: torch.Tensor
        式の値が一番変わりにくい向き (一番大きく動く値が 1. その値をずらす)
    side: float
        ずらす側 (1 か -1)
    given: float
        結果の値の, 式の合計
    least: float
        base の式の合計
    share: float
        同じくらい合うとみなす, 式の合計の増え方の割合

    Returns
    ----------
    found: Optional[tuple[torch.Tensor, int, float, float]]
        farthest と同じ. この側へ範囲の 1 割もずらせなければ None

    Raises
    ----------
    Lost
        答えを 1 つも見つけないうちに, 計算の回数の上限に届いた場合
    """
    lead = int(way.abs().argmax())
    up, down = (float(room) for room in (finisher.high[lead] - base[lead],
                                         base[lead] - finisher.low[lead]))
    room = up if side > 0 else down
    unit = 1.0 if math.isfinite(up + down) else (
        max(1.0, abs(float(base[lead])))
    )

    found, start = None, base
    for part in SHIFTS:
        shift = min(part * unit, room)
        if shift < SHIFTS[0] * unit:
            break
        try:
            flat, total, limit = shifted(finisher, base, start, way, lead,
                                         side * shift, least, share)
        except Lost:
            if found is None:
                raise
            break
        # 一番小さい所に届いていなければ, 結果の値も別の答えと同じほど合わない
        if not abs(total - least) <= limit or given - least > max(
            limit, SAME * abs(least)
        ):
            break
        found, start = (flat, lead, given, total), flat
        if shift == room:
            break

    return found


def flattest(
    finisher: Finisher, base: torch.Tensor, pull: torch.Tensor, least: float,
    share: float
) -> Optional[torch.Tensor]:
    """
    答えの近くで, 式の値が一番変わりにくい向きを返す関数

    値を 1 つずつ少し動かしたときの勾配の変わり方から決める. 範囲の端で外へ押さ
    れている値は動かさない. 学習で 1 度も動かなかった値と, 並べた値のうちの効かな
    い値は, unmoved.py が理由と一緒に伝えるので, その値も動かさない

    Parameters
    ----------
    finisher: Finisher
        計算の回数の上限を持つもの
    base: torch.Tensor
        式の値が一番小さくなった所
    pull: torch.Tensor
        その所の勾配
    least: float
        その所の式の合計
    share: float
        同じくらい合うとみなす, 式の合計の増え方の割合

    Returns
    ----------
    way: Optional[torch.Tensor]
        一番大きく動く値を 1 とした向き. 動かせる値が無ければ None

    Raises
    ----------
    Lost
        計算の回数の上限に届いた場合
    """
    rows, raised = [], share * abs(least)
    for index in range(len(base)):
        side = 1 if base[index] + NUDGE <= finisher.high[index] else -1
        moved = base.clone()
        moved[index] += side * NUDGE
        value, slope = finisher.slope(moved)
        if not math.isfinite(value):
            return None
        rows.append((slope - pull) / (side * NUDGE))
        raised = max(raised, value - least)
    pressed = ((base <= finisher.low) & (pull > 0)
               | (base >= finisher.high) & (pull < 0)) & (
        pull.abs() * SHIFTS[0] > raised
    )
    bends = torch.stack(rows).double().cpu()
    single = [shape.numel() == 1 + double
              for shape, double in finisher.line.shapes.values()
              for _ in range(shape.numel())]
    free = [index for index, row in enumerate(bends)
            if not (pressed[index] or finisher.still[index])
            and (single[index] or bool(row.any()))]
    if not free:
        return None
    bends = bends[free][:, free]
    _, ways = torch.linalg.eigh((bends + bends.T) / 2)
    way = torch.zeros_like(base)
    way[free] = ways[:, 0].to(base)
    way = way / way[way.abs().argmax()]

    return way


def shifted(
    finisher: Finisher, base: torch.Tensor, start: torch.Tensor,
    way: torch.Tensor, lead: int, shift: float, least: float, share: float
) -> tuple[torch.Tensor, float, float]:
    """
    1 つの値をずらして止め, 残りの値を合わせ直す関数

    Parameters
    ----------
    finisher: Finisher
        計算の回数の上限を持つもの
    base: torch.Tensor
        式の値が一番小さくなった所
    start: torch.Tensor
        前に見つけた別の答え (無ければ base)
    way: torch.Tensor
        式の値が一番変わりにくい向き
    lead: int
        ずらす値の番号
    shift: float
        base からずらす幅
    least: float
        base の式の合計
    share: float
        同じくらい合うとみなす, 式の合計の増え方の割合

    Returns
    ----------
    found: tuple[torch.Tensor, float, float]
        合わせ直した値, その式の合計, 同じくらい合うとみなす増え方の上限

    Raises
    ----------
    Lost
        計算の回数の上限に届いた場合
    """
    alone = base.clone()
    alone[lead] = base[lead] + shift
    worse, _ = finisher.slope(alone)
    limit = max(share * abs(least), TINY * abs(worse - least))

    low, high = finisher.low.clone(), finisher.high.clone()
    low[lead] = high[lead] = alone[lead]
    start = start + (alone[lead] - start[lead]) * way
    start = torch.minimum(torch.maximum(start, low), high)
    flat, _ = descend(finisher.slope, start, low, high, deque(maxlen=MEMORY),
                      MOVES)
    total, _ = finisher.slope(flat)

    return flat, total, limit


def changed(
    finisher: Finisher, flat: torch.Tensor, lead: int
) -> list[Element]:
    """
    別の答えで変わった値を, ずらした値, 大きく変わった値の順に並べる関数

    Parameters
    ----------
    finisher: Finisher
        結果の値を持つもの
    flat: torch.Tensor
        別の答え (全ての値を並べたもの)
    lead: int
        ずらした値の番号

    Returns
    ----------
    elements: list[Element]
        ずらした値と, 一緒に変わった値
    """
    unknowns = finisher.composer.model.unknowns
    sides = [finisher.named(value) for value in (finisher.begin, flat)]
    first = finisher.begin.clone()
    first[lead] = math.inf
    leads = finisher.named(first)
    before, after = (unknowns.actual(side) for side in sides)
    elements = []
    for name, value in before.items():
        gaps = (sides[1][name] - sides[0][name]).abs()
        for spot in [tuple(spot) for spot in
                     torch.ones(value.shape).nonzero().tolist()]:
            text = ", ".join(map(str, spot))
            elements.append((
                not bool(torch.isfinite(leads[name][spot].abs())),
                Element(f"{name}[{text}]" if value.numel() > 1 else name,
                        value[spot].item(), after[name][spot].item(),
                        float(gaps[spot]))
            ))
    elements.sort(key=lambda item: (not item[0], -item[1].moved))
    least = FOLLOWED * elements[0][1].moved
    elements = [item for first, item in elements
                if first or item.moved >= least]

    return elements


def keeps_uses(finisher: Finisher, flat: torch.Tensor) -> bool:
    """
    学習の後に使う値が, 結果の値と別の答えでほとんど同じかを返す関数

    人の特徴と物の特徴の掛け算で点を当てる課題などでは, 特徴の 1 つずつは決まら
    ないが, 当てた点は決まる

    Parameters
    ----------
    finisher: Finisher
        結果の値を持つもの
    flat: torch.Tensor
        別の答え (全ての値を並べたもの)

    Returns
    ----------
    kept: bool
        渡したデータで計算した使う値が全て同じなら True. 使う値が無いか, 計算で
        きなければ False
    """
    composition = finisher.composer.composition
    formulas = use_formulas(composition)
    sides = []
    with torch.set_grad_enabled(composition.sloped):
        for values in (finisher.begin, flat):
            # 乱数を使う値も, 2 つの答えで同じ乱数から計算して比べる
            with torch.random.fork_rng(devices=[]):
                scope = finisher.scope(values)
                try:
                    sides.append([
                        tensor_of(compute(formula.tree, scope)).detach()
                        for _, formula in formulas
                    ])
                except (FormulaError, TypeError):
                    return False
    kept = bool(formulas) and all(map(is_alike, *sides))

    return kept


def is_alike(value: torch.Tensor, another: torch.Tensor) -> bool:
    """
    2 つの答えで計算した値が, ほとんど同じかを返す関数

    Parameters
    ----------
    value: torch.Tensor
        結果の値で計算したもの
    another: torch.Tensor
        別の答えで計算したもの

    Returns
    ----------
    alike: bool
        差が, 値の散らばり (全て同じ値なら, 値の大きさ) に比べて小さければ True
    """
    if value.shape != another.shape or not value.numel():
        return False
    spread = float((value - value.mean()).abs().square().mean().sqrt())
    size = float(value.abs().square().mean().sqrt())
    gap = float((another - value).abs().square().mean().sqrt())

    # 丸め誤差だけの散らばりとは比べない
    alike = gap <= ALIKE * (spread if spread > TINY * size else size)

    return alike


def another_text(
    finisher: Finisher, elements: list[Element], kept: Optional[Element],
    value: float, total: float
) -> str:
    """
    値が 1 つに決まらないことを, 別の答えの例で伝える文を返す関数

    Parameters
    ----------
    finisher: Finisher
        求める値の範囲を持つもの
    elements: list[Element]
        変わった値 (ずらした値が先頭)
    kept: Optional[Element]
        データから決まっている, 2 つの値の比や和など (無ければ None)
    value: float
        結果の値の, 小さくする式の合計
    total: float
        別の答えの, 小さくする式の合計

    Returns
    ----------
    text: str
        結果の読み方の文
    """
    lead, *others = elements
    unknowns = finisher.composer.model.unknowns
    ranged = lead.name.split("[")[0] not in unknowns.loose()
    share = f" (範囲の {lead.moved / 2:.0%})" if ranged else ""
    names = "、".join(item.name for item in elements)
    changes = "、".join(
        f"{item.name} を {number_text(item.value)} から "
        f"{number_text(item.another)} に" for item in others
    )
    if len(others) > SHOWN:
        # 1 つずつの値は, 評価の表に並べる
        names = f"{lead.name} など {len(elements):,} 個"
        changes = f"残りの {len(others):,} 個も合わせて"
    rest = f"、{changes}変えれば" if others else ""
    decided = "" if kept is None else (
        f"データから決まっているのは、{kept.name} = {number_text(kept.value)} だ"
        "けです。"
    )
    text = (
        f"求める値の {names} は、渡したデータだけでは 1 つに決まりませ"
        f"ん。例えば、{lead.name} を {number_text(lead.value)} から "
        f"{number_text(lead.another)}{share} に変えても{rest}、小さくする式の値"
        f"はほとんど変わりません ({value:.4g} と {total:.4g})。{decided}"
    )

    return text


def advice_text(count: int, usable: bool) -> str:
    """
    値が 1 つに決まらないときに, 次にできることを伝える文を返す関数

    Parameters
    ----------
    count: int
        変わった値の数
    usable: bool
        学習の後に使う値が, 別の答えでもほとんど同じか

    Returns
    ----------
    text: str
        文
    """
    if count > 1:
        which = "どちらか" if count == 2 else "どれか"
        advice = (
            f"{which}を分かっている数にするか、値を見分けられる別の測定を足し"
            "てください。"
        )
    else:
        advice = "この値が効く別の測定を足してください。"

    # 渡したデータに無い組み合わせで同じになるかは, 確認していないので断る
    text = (
        "学習の後に使う値は、渡したデータではどちらの答えでもほとんど同じなの"
        "で、そのまま使えます。求めた値そのものを読み取りたいときや、渡したデー"
        f"タに無い組み合わせに使うときは、{advice}"
        if usable else advice
    )

    return text


def kept_of(first: Element, second: Element) -> Optional[Element]:
    """
    2 つの値が一緒に変わったときに, 変わらなかった比, 積, 和, 差を返す関数

    Parameters
    ----------
    first: Element
        1 つ目の値
    second: Element
        2 つ目の値

    Returns
    ----------
    kept: Optional[Element]
        名前が式 (a / b など) で, 値が 2 つの答えで計算したもの. どれも変わって
        いるか, 複素数なら None
    """
    before, after = (first.value, second.value), (first.another,
                                                  second.another)
    if any(isinstance(item, complex) for item in (*before, *after)):
        return None
    found = []
    for sign, count in (("/", lambda a, b: a / b if b else math.nan),
                        ("*", lambda a, b: a * b), ("+", lambda a, b: a + b),
                        ("-", lambda a, b: a - b)):
        start, end = count(*before), count(*after)
        alone = abs(count(after[0], before[1]) - start)
        if alone and abs(end - start) <= KEPT * alone:
            found.append((abs(end - start) / alone, sign, start, end))
    if not found:
        return None
    share, sign, start, end = min(found)
    kept = Element(f"{first.name} {sign} {second.name}", start, end, share)

    return kept


def number_text(value: Any) -> str:
    """
    値を, 文に書く桁の数にする関数

    Parameters
    ----------
    value: Any
        実数か複素数

    Returns
    ----------
    text: str
        有効数字 4 桁の数
    """
    return f"{value:.4g}"


def plain(value: Any) -> Any:
    """
    値を, 表に書ける形にする関数

    Parameters
    ----------
    value: Any
        実数か複素数

    Returns
    ----------
    plain: Any
        実数はそのまま, 複素数は文字
    """
    return number_text(value) if isinstance(value, complex) else value
