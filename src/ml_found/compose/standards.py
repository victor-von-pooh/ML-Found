# 自動で組むモデルが受け取る値と, 答えの大きさを, 学習の前に測ってそろえる部分.
# 300 前後の温度や 0.01 ほどの波形をそのまま渡すか答えさせると, 学ぶのがとても遅い
# か, いつも平均を答える所で止まる
#
# 測るのは学習用のデータだけ. 決めた平均と幅は, モデルの入口と出口の部品
# (op.Standardize) に入れる. 重みと一緒に保存されるので, 推論でも, 途中からの再開
# でも, 良かった時点の重みに戻しても, 学習のときと同じ値で計算できる
#
# 大きさが 1 ほどの列には何もしない. ほかに, 次の値にも何もしない
# - 学習するモデルや求める値から計算する値 (ほかのモデルが作った特徴など). 学習の
#   間に大きさが変わるので, 学習の前に測った大きさは合わない. 本物と作り物の両方を
#   受け取るモデルでは, 本物だけで測る. 作り物は, 学習が進むと本物の大きさに近づく
#   ため. 繰り返しで自分の答えをまた受け取るモデルでは測らない
# - 範囲の点 (座標). 範囲を書けば, モデルが -1 から 1 に直す
# - 整数の番号
# - 前に学習した重みと一緒に, 平均と幅も読んだモデル
#
# 答えは, モデルの値がそのまま正解と比べられている所だけでそろえる (mse(f(x), y) な
# ど). 正解は, データか乱数から計算する値に限る. 受け取った値に足してから比べる形,
# 方程式の残差, 確率や種類を答える形では, モデルの値の大きさを正解から決められない
import ast
from functools import partial
import math
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Iterator, NamedTuple, Optional
)

import torch
from torch import nn

from ml_found.compose.answers import AnswerSite, answers_in, wanted
from ml_found.compose.checks import untouched
from ml_found.compose.flat import Finder, flat_terms
from ml_found.compose.sequences import MASK
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.book import STEP, Loop
from ml_modelcontrol.formula.compute import compute, plain_tensor
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError
from ml_modelcontrol.model import GraphModel
from ml_modelcontrol.ops import Standardize

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 大きさが 1 ほどとみなす幅の範囲と, 平均が 0 から離れてもよい量 (幅の何倍か).
# 外れている列だけをそろえる. 0 と 1 の印の幅は 1/2 以下なので, 1 の割合に関わら
# ず, いつもそろえる
NARROW, WIDE, APART = 1 / 2, 2.0, 3.0

# 答えの列は, 幅が EVEN になるようにそろえる. モデルが 1 回の更新で動かす量は答え
# の大きさに依らないので, 幅が大きいほど学ぶのが遅い. 小さすぎると, 答えが先に正解
# へ近づき, 一緒に求める値が決まる前に止まる. 4 つの課題で答えの幅を 0.0003 から 20
# まで変えると, 誤差の一番小さい幅は 0.01 から 2 まで, 課題ごとに違った. 1/2 なら,
# 一番悪い課題でも, その課題の一番小さい誤差の 3 倍以内に収まる. 1 では 4 倍になる
#
# 幅が SMALL から WIDE までの列は触らない. 大きさが 1 ほどの課題の結果を変えないた
# め. そのままの誤差は, 1/2 にそろえたときの 3.3 倍までだった
SMALL, EVEN = 1 / 4, 1 / 2

# 正解との差を小さくする式の, 学習を始める前の値が, そろえるとこの倍より大きくなる
# なら, そろえない. 層に切片の無いモデル (複素数のモデルなど) に小さい値を渡すと,
# 出す値も小さく, 正解も小さければ始めから近い. そろえると 1 ほどの値から始まり,
# 小さい値まで下げることに更新を使い切る. そろえて良くなる課題では 1.34 倍までし
# か増えず, 悪くなる課題では 5,000 倍になった
LOOSE = 4.0

# ほとんどが同じ値で, たまに違う列 (めったに 1 にならない印, 盤面の 1 か所だけの印
# など) の, そろえた後の違う値の大きさ. 幅がとても小さいので, 幅で割ると 1 が 10
# や 100 になり, 件の少ない違う値の側を学べなくなる. 印では, 1 の割合が 7 % より
# 少ないと, 幅の代わりにこちらで割る
RARE = 4.0

# 測る件の数. 全体から同じ間隔で選ぶ
ITEMS = 512

# 幅が, 平均のこの割合より小さい列と, 一番広い列のこの割合より小さい列は, いつも同
# じ値とみなす. 割ると, 計算の誤差や, 学習の後に来る少し違う値がとても大きくなるの
# で, 割らない. 値が 0 から離れていれば平均だけを引く. いつも 300 の列を渡すと, ほ
# かの列からも学べなくなるため
FLAT, THIN = 1e-5, 1e-7


class Site(NamedTuple):
    # モデルを呼ぶ所. 渡す値の式と, 呼ぶ所を囲む繰り返し
    args: tuple[ast.expr, ...]
    loop: Optional[Loop]


class Decided(NamedTuple):
    # 大きさが 1 から離れていた値について決めたこと. モデルと部品 (ノード) の名前, 渡
    # す式か答えの式, 測った平均と幅, そろえない理由 (そろえたら空)
    model: str
    node: str
    value: str
    mean: Optional[torch.Tensor] = None
    scale: Optional[torch.Tensor] = None
    reason: str = ""


class Asked(NamedTuple):
    # 大きさを測る値. 渡す式か答えの式, 1 回分の値を順に返す関数, 測った量の入れ物
    value: str
    values: Callable[[Scope], Iterator[Optional[torch.Tensor]]]
    sizes: "Sizes"


class Sizes:
    def __init__(self, unit: Standardize):
        # 値をそろえる部品を保存
        self.unit = unit

        # 数えた値の数, 合計, 2 乗の合計の入れ物と, 複素数かを用意
        self.count = self.total = self.square = torch.zeros(
            (), dtype=torch.float64
        )
        self.complex = False

        # 列ごとのいつもの値と, それと違う値の数, 離れ方の 2 乗の合計
        self.usual: Optional[torch.Tensor] = None
        self.others = self.apart = self.count

    def add(self, value: Optional[torch.Tensor]) -> None:
        """
        1 回分の値を, 列かチャンネルごとに足す関数

        数でない値 (値の無い件の NaN など) は数えない. 整数の番号と, 列の数が部品
        と違う値は足さない (違うことは, モデルが計算するときに伝える)

        Parameters
        ----------
        value: Optional[torch.Tensor]
            渡す値. None なら足さない

        Returns
        ----------
        None
        """
        if value is None or not (
            value.is_floating_point() or value.is_complex()
        ):
            return
        size, place = self.unit.mean.numel(), -1 - self.unit.trailing
        if self.unit.mean.dim():
            if value.dim() < -place or value.shape[place] != size:
                return
            value = value.movedim(place, -1)
        self.complex = value.is_complex()
        rows = value.detach().cpu().reshape(-1, size).to(
            torch.complex128 if self.complex else torch.float64
        )
        known = rows.isfinite()
        rows = torch.where(known, rows, 0)
        self.count = self.count + known.sum(dim=0)
        self.square = self.square + rows.abs().square().sum(dim=0)

        # 複素数は平均を引かずに大きさだけをそろえ, 向きを変えない
        if not self.complex:
            self.total = self.total + rows.sum(dim=0)

        # いつもの値は, 始めの 1 回分の中央値 (複素数は 0). 半分より多くが同じ値の
        # 列では, その値になる. ほかの列では, 中央値からの離れ方は幅の √2 倍までな
        # ので, RARE で割ると幅より小さく, 割る数は変わらない
        if self.usual is None:
            self.usual = rows.new_zeros(size) if self.complex else torch.where(
                known, rows, torch.nan
            ).nanmedian(dim=0).values.nan_to_num()
        gap = torch.where(known, rows - self.usual, 0).abs()
        self.others = self.others + (gap > 0).sum(dim=0)
        self.apart = self.apart + gap.square().sum(dim=0)

    def found(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """
        引く平均と割る幅を返す関数

        答えの列は, 幅が SMALL から WIDE までなら幅で割らず, 平均が 0 から離れてい
        るときに平均だけをそろえる

        Parameters
        ----------
        None

        Returns
        ----------
        found: Optional[tuple[torch.Tensor, torch.Tensor]]
            列かチャンネルごとの, 引く平均と割る数. 大きさが 1 ほどの列は 0 と 1.
            全ての列がそうか, 1 度も足していないときは None
        """
        if not self.count.dim():
            return None
        count = self.count.clamp(min=1)
        mean = (self.total / count).expand(self.square.shape)
        scale = (self.square / count - mean.square()).clamp(min=0).sqrt()
        still = scale <= torch.maximum(FLAT * mean.abs(), THIN * scale.max())
        inverse = self.unit.inverse
        sized = (scale <= (SMALL if inverse else NARROW)) | (scale > WIDE)
        shifted = mean.abs() > APART * scale
        far = torch.where(still, mean.abs() > WIDE, sized | shifted)
        if not far.any():
            return None
        apart = (self.apart / self.others.clamp(min=1)).sqrt()
        mean = torch.where(far, mean, 0)
        split = (sized if inverse else far) & ~still
        scale = torch.maximum(scale, apart / RARE) / (EVEN if inverse else 1)
        scale = torch.where(split, scale, 1.0)

        return mean, scale


def standards_in(network: nn.Module) -> dict[str, Standardize]:
    """
    モデルの, 入口と出口で値の大きさをそろえる部品を集める関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    units: dict[str, Standardize]
        ノードの名前から部品. 入口のものから並べる. ML-ModelControl の定義から作っ
        たモデルでなければ空
    """
    if not isinstance(network, GraphModel):
        return {}
    units = {name: unit for name, unit in network.nodes.items()
             if isinstance(unit, Standardize)}

    return units


def entries_in(network: nn.Module) -> dict[str, str]:
    """
    受け取る値から, その値をそろえる部品を引けるようにする関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    entries: dict[str, str]
        受け取る値の名前から, ノードの名前
    """
    nodes = {name: network.spec["nodes"][name]["inputs"]
             for name in standards_in(network)}
    entries = {source: name for name, source in nodes.items()
               if source in network.input_names}

    return entries


def exit_of(network: nn.Module) -> Optional[str]:
    """
    答えを元の単位に戻す部品を探す関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    name: Optional[str]
        ノードの名前. 値を 2 つ以上出すモデルと, 部品の無いモデルでは None
    """
    units = standards_in(network)
    if not units or len(network.spec["outputs"]) != 1:
        return None
    name, = network.spec["outputs"].values()

    return name if name in units and units[name].inverse else None


class Sites:
    def __init__(self, composition: "Composition", names: Iterable[str]):
        # 並べた行と, 探すモデルの名前, 見つけた呼ぶ所, 調べ終えた行を保存
        self.book = composition.book
        self.names = {*names}
        self.found: dict[str, list[Site]] = {name: [] for name in self.names}
        self.seen: set = set()

        # 小さくする式と満たす式からたどる
        for term in composition.terms.values():
            self.visit(term.formula.tree, None)

    def visit(self, tree: ast.AST, loop: Optional[Loop]) -> None:
        """
        式の中で, モデルを呼ぶ所を探す関数

        途中の量と繰り返しの式も, 1 回ずつたどる

        Parameters
        ----------
        tree: ast.AST
            式
        loop: Optional[Loop]
            式を囲む繰り返し

        Returns
        ----------
        None
        """
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for node in calls:
            if node.func.id in self.names:
                self.found[node.func.id].append(Site(tuple(node.args), loop))
        heads = {id(node.func) for node in calls}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and id(node) not in heads:
                self.follow(node.id, loop)

    def follow(self, name: str, loop: Optional[Loop]) -> None:
        """
        名前の指す行の式をたどる関数

        Parameters
        ----------
        name: str
            名前
        loop: Optional[Loop]
            名前を使う式を囲む繰り返し

        Returns
        ----------
        None
        """
        book = self.book
        name = book.outputs.get(name, name)
        if (name, loop) in self.seen or name not in book:
            return
        self.seen.add((name, loop))
        if name in book.rows:
            self.visit(book.rows[name], loop)
        elif name in book.models:
            # 括弧なしで書いたモデルには, 決めた名前の値を渡す
            inputs = book.models[name]
            if name in self.names and inputs:
                self.found[name].append(Site(tuple(
                    ast.Name(item, ast.Load()) for item in inputs
                ), loop))
            for item in inputs:
                self.follow(item, loop)
        elif book.owners[name] is not loop:
            owner = book.owners[name]
            for start in owner.starts.values():
                self.visit(start, loop)
            for following in owner.nexts.values():
                self.visit(following, owner)


def measurable(
    composition: "Composition", finder: Finder, tree: ast.expr
) -> bool:
    """
    学習の前に測った大きさを, 学習の間も使える値かを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    finder: Finder
        値が何で変わるかを調べるもの
    tree: ast.expr
        モデルに渡す値の式

    Returns
    ----------
    measurable: bool
        学習するモデルと求める値を使わず, 範囲の点だけから計算する値でもないなら
        True
    """
    places = {*composition.places}
    used = composition.reached(tree)
    ready = not finder.is_learned(tree) and (
        not used & places or bool(used & (finder.moving - places))
    )

    return ready


def scopes_of(
    composition: "Composition", scope: Scope, site: Site, tree: ast.expr
) -> list[Scope]:
    """
    渡す値を計算する Scope を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    scope: Scope
        1 回分の値を引く Scope
    site: Site
        モデルを呼ぶ所
    tree: ast.expr
        渡す値の式

    Returns
    ----------
    scopes: list[Scope]
        繰り返しの中で変わる値なら, 始めと中ほどと終わりの回の Scope
    """
    loop, used = site.loop, composition.reached(tree)
    states = [] if loop is None else [
        name for name in loop.starts if name in used
    ]
    if loop is None or not states and STEP not in used:
        return [scope]
    turns = sorted({0, loop.steps // 2, loop.steps - 1})
    scopes = [scope.child({
        **{name: scope[name][turn] for name in states}, STEP: turn
    }) for turn in turns]

    return scopes


def written(places: list[tuple[Site, ast.expr]]) -> str:
    """
    モデルに渡す値を, 問題に書いた式の形で返す関数

    Parameters
    ----------
    places: list[tuple[Site, ast.expr]]
        モデルを呼ぶ所と, 渡す値の式

    Returns
    ----------
    text: str
        式 (いくつかの所で違う値を渡すなら並べる)
    """
    text = "、".join(dict.fromkeys(ast.unparse(tree) for _, tree in places))

    return text


def ends(values: torch.Tensor) -> list[float]:
    """
    列ごとの数の, 一番小さい数と大きい数を返す関数

    Parameters
    ----------
    values: torch.Tensor
        数の並び

    Returns
    ----------
    ends: list[float]
        小さい数と大きい数 (有効数字 4 桁)
    """
    ends = [float(f"{float(value):.4g}")
            for value in (values.min(), values.max())]

    return ends


def without_padding(
    composition: "Composition", scope: Scope, tree: ast.expr,
    value: torch.Tensor
) -> Optional[torch.Tensor]:
    """
    長さをそろえるために足した 0 を除いて返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    scope: Scope
        1 回分の値を引く Scope
    tree: ast.expr
        モデルに渡す値の式
    value: torch.Tensor
        式の値

    Returns
    ----------
    value: Optional[torch.Tensor]
        長さの違う列 (sequences の行) を使う式なら, 足した位置を除き, 残りを 1 列
        に並べた値. 足した位置が, 値のどこにあるか分からなければ None
    """
    used = composition.reached(tree)
    masks = [scope[name + MASK] for name in composition.settings["sequences"]
             if name in used]
    if not masks:
        return value
    if any(mask.shape != value.shape[:2] for mask in masks):
        return None
    value = value[torch.stack(masks).bool().all(dim=0).to(value.device)]

    return value


def gaps(
    composition: "Composition", joint: "Joint", batch: Any, seed: int,
    names: Iterable[str]
) -> dict[str, float]:
    """
    正解との差を小さくする式の, 今の重みでの値を計算する関数

    いつも同じ 1 回分と同じ乱数で計算し, モデルの状態は変えない

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習を始める前のモデルと求める値
    batch: Any
        1 回分の値
    seed: int
        実験の種
    names: Iterable[str]
        式の名前

    Returns
    ----------
    values: dict[str, float]
        式の名前から値 (計算できない式は入れない)
    """
    generator, values = generator_of("standards", seed), {}
    with untouched(joint), torch.set_grad_enabled(composition.sloped):
        scope = composition.scope(
            joint, composition.prepared(joint, batch, generator), generator,
            progress=0.0
        )
        for name in names:
            try:
                values[name] = float(composition.terms[name].formula.value(
                    composition.scope_of(name, scope)
                ))
            except FormulaError:
                continue

    return values


def worse_text(before: dict[str, float], after: dict[str, float]) -> str:
    """
    そろえると始めの誤差が大きく増える式があれば, その理由の文を返す関数

    Parameters
    ----------
    before: dict[str, float]
        そろえる前の, 式の名前から値
    after: dict[str, float]
        そろえた後の, 式の名前から値

    Returns
    ----------
    text: str
        理由. 増える式が無ければ空の文字. 0 以下の値と有限でない値からは, 何倍に
        なったかが分からないので, そろえる前がそうなら比べない
    """
    for name, old in before.items():
        new = after.get(name, math.nan)
        if 0 < old < math.inf and not new <= LOOSE * old:
            return (
                f"そろえると、学習を始める前の「{name}」の値が {old:.3g} から "
                f"{new:.3g} に増えるため"
            )

    return ""


def standardize(
    composition: "Composition", joint: "Joint", loader: Any,
    data: Iterable[str], seed: int
) -> list[Decided]:
    """
    受け取る値と正解の平均と幅を学習用のデータで測り, モデルの入口と出口に入れる
    関数

    そろえる値が無ければ, モデルは 1 つも変わらない. 測るときに引く乱数で, 学習で
    引く乱数が変わることもない

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習を始める前のモデルと求める値 (入口と出口の部品に平均と幅を入れる)
    loader: Any
        学習用の値を順に返すもの (loaders_of が返す train)
    data: Iterable[str]
        渡したデータの名前
    seed: int
        実験の種

    Returns
    ----------
    decided: list[Decided]
        大きさが 1 から離れていた値と, 測れなかった値ごとの, 決めたこと
    """
    data = [*data]
    asked = {**asked_answers(composition, joint, data),
             **asked_inputs(composition, joint, data)}
    if not asked:
        return []

    # 平均と幅を測る
    decided, generator = [], generator_of("standards", seed)
    with untouched(joint), torch.set_grad_enabled(composition.sloped):
        for batch in loader.glance(ITEMS):
            made = composition.prepared(joint, batch, generator)
            scope = composition.scope(joint, made, generator, progress=0.0)
            for key in [*asked]:
                value, values, sizes = asked[key]
                try:
                    for each in values(scope):
                        sizes.add(each)
                except FormulaError as error:
                    # 測れなくても, 今までと同じように学習はできる
                    decided.append(Decided(
                        *key, value, reason=f"大きさを測れないため: {error}"
                    ))
                    del asked[key]

    # 平均と幅を入れて, 始めの誤差が大きく増えるものは元に戻す
    found = {key: item.sizes.found() for key, item in asked.items()}
    found = {key: sizes for key, sizes in found.items() if sizes is not None}
    names = [*flat_terms(composition, data)] if found else []
    first = next(iter(loader.glance(ITEMS)))
    reasons = settle(joint, found, partial(gaps, composition, joint, first,
                                           seed, names))
    decided += [Decided(*key, asked[key].value, *found[key], reasons[key])
                for key in found]

    return decided


def settle(
    joint: "Joint",
    found: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]],
    measure: Callable[[], dict[str, float]]
) -> dict[tuple[str, str], str]:
    """
    平均と幅を入れ, 始めの誤差が大きく増えるものは元に戻す関数

    始めは全てを一緒に入れて比べ, 増えるときだけ, モデルごと, 部品ごとに分けて比べ
    る. 大きい値を受け取って大きい答えを出すモデルに出口だけを入れるか, 温度を答え
    るモデルにだけ入れて, その温度を受け取るモデルには入れないと, 全てを入れれば増
    えない誤差が大きく増えるため

    Parameters
    ----------
    joint: Joint
        学習を始める前のモデルと求める値
    found: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]]
        モデルと部品のノードの名前から, 平均と幅. 部品ごとに分けたときは, この順
        に入れる
    measure: Callable[[], dict[str, float]]
        正解との差を小さくする式の, 今の値を返す関数

    Returns
    ----------
    reasons: dict[tuple[str, str], str]
        モデルと部品のノードの名前から, 元に戻した理由. 戻していなければ空の文字
    """
    groups, reasons = [[*found]] if found else [], {}
    while groups:
        group, before = groups.pop(0), measure()
        for key in group:
            fill(joint, *key, *found[key])
        text = worse_text(before, measure())
        if text:
            for key in group:
                fill(joint, *key, torch.zeros(1), torch.ones(1))
        if not text or len(group) == 1:
            reasons.update(dict.fromkeys(group, text))
            continue
        models = [*dict.fromkeys(name for name, _ in group)]
        groups = ([[key for key in group if key[0] == name]
                   for name in models] if len(models) > 1
                  else [[key] for key in group]) + groups

    return reasons


def asked_inputs(
    composition: "Composition", joint: "Joint", data: Iterable[str]
) -> dict[tuple[str, str], Asked]:
    """
    大きさを測る, モデルに渡す値を選ぶ関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習を始める前のモデルと求める値
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    asked: dict[tuple[str, str], Asked]
        モデルと, 入口の部品の名前から, 測る値. 前に学習した重みと一緒に平均と幅を
        読んだモデルと, 追いかけるモデルは入れない. 値を今のモデルで作り替える課題
        (remake) では, どの値がモデルの出した値かを式から見分けられないので, 何も
        選ばない
    """
    if composition.remake is not None:
        return {}
    finder = Finder(composition, data)
    entries = {name: entries_in(network)
               for name, network in joint.networks.items()
               if name not in joint.follows and standards_in(network)}
    sites, asked = Sites(composition, entries).found, {}
    for name, inputs in entries.items():
        network = joint.networks[name]
        names = [*(composition.book.takes.get(name) or network.input_names)]
        for item, node in inputs.items():
            if network.nodes[node].settled:
                continue
            places = [
                (site, site.args[names.index(item)]) for site in sites[name]
                if len(site.args) == len(names)
            ]
            places = [(site, tree) for site, tree in places
                      if measurable(composition, finder, tree)]
            if places:
                asked[name, node] = Asked(
                    written(places), partial(given_values, composition,
                                             places),
                    Sizes(network.nodes[node])
                )

    return asked


def given_values(
    composition: "Composition", places: list[tuple[Site, ast.expr]],
    scope: Scope
) -> Iterator[Optional[torch.Tensor]]:
    """
    モデルに渡す値を, 1 回分の件で計算して順に返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    places: list[tuple[Site, ast.expr]]
        モデルを呼ぶ所と, 渡す値の式
    scope: Scope
        1 回分の値を引く Scope

    Returns
    ----------
    values: Iterator[Optional[torch.Tensor]]
        渡す値. 長さをそろえるために足した 0 が分からない値は None
    """
    for site, tree in places:
        for inner in scopes_of(composition, scope, site, tree):
            yield without_padding(composition, inner, tree,
                                  plain_tensor(compute(tree, inner)))


def asked_answers(
    composition: "Composition", joint: "Joint", data: Iterable[str]
) -> dict[tuple[str, str], Asked]:
    """
    大きさを測る, 正解と比べる答えを選ぶ関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習を始める前のモデルと求める値
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    asked: dict[tuple[str, str], Asked]
        モデルと, 出口の部品の名前から, 測る値. 前に学習した重みと一緒に平均と幅を
        読んだモデルと, 値を今のモデルで作り替える課題のモデルは入れない
    """
    if composition.remake is not None:
        return {}
    asked = {}
    for name, sites in answers_in(composition, data).items():
        if name not in joint.networks:
            continue
        network = joint.networks[name]
        node = exit_of(network)
        if node is None or network.nodes[node].settled:
            continue
        texts = dict.fromkeys(ast.unparse(site.call) for site in sites)
        asked[name, node] = Asked(
            "、".join(texts), partial(wanted_values, composition, sites),
            Sizes(network.nodes[node])
        )

    return asked


def wanted_values(
    composition: "Composition", sites: list[AnswerSite], scope: Scope
) -> Iterator[torch.Tensor]:
    """
    モデルが出すべき値を, 1 回分の件で計算して順に返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    sites: list[AnswerSite]
        モデルの値を正解と比べる所
    scope: Scope
        1 回分の値を引く Scope

    Returns
    ----------
    values: Iterator[torch.Tensor]
        モデルの値と同じ形の正解. 正解と比べない所は NaN
    """
    for site in sites:
        yield wanted(composition.terms[site.term].formula, site,
                     composition.scope_of(site.term, scope))


def fill(
    joint: "Joint", name: str, node: str, mean: torch.Tensor,
    scale: torch.Tensor
) -> None:
    """
    モデルと, そのモデルを追いかけるモデルに, 同じ平均と幅を入れる関数

    Parameters
    ----------
    joint: Joint
        学習を始める前のモデルと求める値
    name: str
        モデルの名前
    node: str
        部品のノードの名前
    mean: torch.Tensor
        平均
    scale: torch.Tensor
        幅

    Returns
    ----------
    None
    """
    names = [name, *(follower for follower, (leader, _)
                     in joint.follows.items() if leader == name)]
    for each in names:
        unit = joint.networks[each].nodes[node]
        unit.fill(mean.expand(unit.mean.numel()),
                  scale.expand(unit.mean.numel()))


def standard_rows(
    joint: "Joint", decided: Iterable[Decided]
) -> list[dict[str, Any]]:
    """
    入口と出口でそろえる値の一覧を, run.json に残す形で返す関数

    学習を始めるときに呼ぶ. 再開元か, 始めに読んだ重みの平均と幅で, 学習の前に測っ
    た値が置き換わっていれば, 置き換わった後の値を返す

    Parameters
    ----------
    joint: Joint
        重みを読み終えたモデルと求める値
    decided: Iterable[Decided]
        学習の前に決めたこと

    Returns
    ----------
    rows: list[dict[str, Any]]
        値ごとの, model (モデルの名前), place (渡す値は input, 答えは output),
        value (渡す値か答えの式), used (そろえたか), mean と scale (列ごとの平均と
        幅の, 一番小さい数と大きい数. 測れなければ None), reason (そろえない理由.
        そろえたら None)
    """
    rows, told = [], {(item.model, item.node): item for item in decided}
    for name, network in joint.networks.items():
        if name in joint.follows:
            continue
        for node, unit in standards_in(network).items():
            found = told.get((name, node))
            used = bool((unit.mean != 0).any() or (unit.scale != 1).any())
            if found is None and not used:
                continue
            mean, scale = (unit.mean, unit.scale) if used else (
                found.mean, found.scale
            )
            rows.append({
                "model": name, "place": "output" if unit.inverse else "input",
                "value": node if found is None else found.value, "used": used,
                "mean": None if mean is None else ends(mean),
                "scale": None if scale is None else ends(scale),
                "reason": None if used else found.reason or (
                    "読んだ重みが、そろえずに学習したものであるため"
                )
            })

    return rows
