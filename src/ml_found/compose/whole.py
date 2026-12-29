# 測る式の値を, 分割の全件で計算する部分. 何件かずつに分けて計算した値から,
# 1 件ごとに決まる部分だけをつなげ, 全件が必要な計算 (相関や中央の値など) に
# 渡す. 平均, 合計, 最大, 最小は, 分けて計算した値から求められるのでつなげない
# (言語モデルの出力のような大きな値を, 全件分は持てないため)
import ast
import copy
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

import torch

from ml_found.compose.checks import place_name, unfinished_text
from ml_found.compose.pieces import (
    CLOUDS, FIXED, PLACE, WHOLE, Coupled, Reader, check_joined, check_single,
    inputs_of, named, replaced
)
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.compute import (
    Formula, check_count, compute, plain_tensor, shape_text, tensor_of
)
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError, formula_names

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# つなげる値の合計の上限 (バイト). 計算機のメモリを使い切る前に断る
SIZE_LIMIT = 4 * 10 ** 9

# 全ての値を 1 つの数にまとめる関数のうち, 分けて計算した値から全件の値を
# 求められるものと, その求め方
FOLDS = {
    "mean": "average", "mse": "average", "mae": "average", "huber": "average",
    "ce": "average", "bce": "average", "kl": "average", "gauss_kl": "average",
    "chamfer": "average", "sum": "add", "count": "add", "max": "most",
    "min": "least"
}

# cross entropy で数えない位置の番号
IGNORED = -100


class Division:
    # 1 つの測る式を, 分けて計算する部分と, 全件が揃ってから計算する部分に
    # 分けたもの
    def __init__(self, formula: Formula, reader: Reader):
        # 分けて計算する部分 (名前から, 式と, つなげる軸かまとめ方) と, 全件
        # が揃ってから計算する途中の量を用意
        self.parts: dict = {}
        self.middles: dict = {}
        self.reader = reader

        # 全件が揃ってから計算する式 (元の式の, 1 件ごとに決まる部分を, その
        # 値の名前に替えたもの) を保存
        self.formula = copy.copy(formula)
        try:
            self.formula.tree = (
                self.cut(formula.tree) if formula.relation is None
                else replaced(formula.tree, self.cut)
            )
        except Coupled:
            # 分けられない式は, データをつなげて始めから計算する
            names = frozenset().union(*(
                reader.scope.book.reach(name)
                for name in formula_names(formula.tree)
            ))
            check_joined(names, formula.tree, reader)
            self.parts = {
                name: (ast.Name(id=name, ctx=ast.Load()),
                       PLACE if name in reader.numbered else 0)
                for name in sorted(names & reader.rows)
            }
            self.middles, self.formula.tree = {}, formula.tree
        del self.reader

    def cut(self, tree: ast.expr) -> ast.expr:
        """
        式の中の, 分けて計算できる部分を, その値の名前に替える関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        made: ast.expr
            全件が揃ってから計算する式
        """
        side = self.reader.side(tree)
        if side == FIXED:
            made = tree
        elif side not in (WHOLE, PLACE):
            made = self.part(tree, side)
        elif isinstance(tree, ast.Name) and tree.id in self.reader.numbered:
            made = self.part(tree, PLACE)
        elif isinstance(tree, ast.Name):
            made = self.cut_name(tree)
        elif is_foldable(tree, self.reader):
            made = self.part(tree, FOLDS[tree.func.id])
        elif is_product(tree):
            made = self.product(tree)
        else:
            made = replaced(tree, self.cut)

        return made

    def product(self, tree: ast.BinOp) -> ast.Name:
        """
        全件が必要な行列の積を, 両側とは別の途中の量にする関数 (積の大きさを,
        計算する前に確かめるため)

        Parameters
        ----------
        tree: ast.BinOp
            行列の積

        Returns
        ----------
        name: ast.Name
            積の名前
        """
        made = replaced(tree, self.cut)
        self.middles.update({
            named(side).id: side for side in (made.left, made.right)
            if not isinstance(side, ast.Name)
        })
        name = named(made)
        self.middles[name.id] = replaced(made, named)

        return name

    def part(self, tree: ast.expr, way: Any) -> ast.Name:
        """
        分けて計算する部分に加える関数

        Parameters
        ----------
        tree: ast.expr
            式の一部
        way: Any
            つなげる軸の番号か, まとめ方 (FOLDS の値) か, PLACE

        Returns
        ----------
        name: ast.Name
            値の名前
        """
        name = named(tree)
        self.parts[name.id] = (tree, way)

        return name

    def cut_name(self, tree: ast.Name) -> ast.Name:
        """
        全件が必要な途中の量とモデルの出力を, 全件が揃ってから計算する関数

        Parameters
        ----------
        tree: ast.Name
            途中の量か, モデルか, その出力の名前

        Returns
        ----------
        tree: ast.Name
            同じ名前
        """
        scope = self.reader.scope
        if tree.id in scope.book.rows:
            self.middles[tree.id] = self.cut(scope.book.rows[tree.id])
        else:
            for item in inputs_of(tree.id, scope):
                self.cut(item)

        return tree


class Gauge:
    # 測る式を, 分割の全件で計算するもの
    def __init__(
        self, composition: "Composition", joint: "Joint",
        generator: torch.Generator, names: Iterable[str], rounds: int
    ):
        # 並べた行, 測るモデルと求める値, 乱数生成器, 測る式, データを分けて
        # 計算する回数を保存
        self.composition = composition
        self.joint = joint
        self.generator = generator
        self.formulas = {name: composition.measures[name] for name in names}
        self.rounds = rounds

        # 件に依らない値を持つ Scope と, 分けて計算した値, 全件をつなげたとき
        # の大きさの入れ物を用意
        self.base: Optional[Scope] = None
        self.kept: dict = {}
        self.sizes: dict = {}

        # 今の回で選んだ件の番号と, 1 回に渡した中での位置を指す番号の入れ物
        self.index: Optional[torch.Tensor] = None
        self.numbered: Mapping[str, Any] = {}

    def add(self, batch: Mapping[str, Any], scope: Scope) -> None:
        """
        1 回分の値から, 分けて計算できる部分を計算して残す関数

        件に依らない値は 1 回だけ計算し, 分けた回の間で同じものを使う. 途中
        の量に書いた乱数が, 回によって違う値にならない. 範囲から引いた点も,
        始めの回の点を使い続ける. 点の数が, データを分けた回数で変わらない

        Parameters
        ----------
        batch: Mapping[str, Any]
            名前から, 1 回分のデータと点の値
        scope: Scope
            小さくする式を計算した Scope. 点も乱数も無い課題では値が同じなの
            で, 計算したモデルの出力を使い回す

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            計算できないか, つなげる値が大きすぎる場合
        """
        composition = self.composition
        self.index = getattr(batch, "index", None)
        self.numbered = getattr(batch, "numbered", {})
        points = {name: value for name, value in batch.items()
                  if name in composition.places}
        rows = {name: value for name, value in batch.items()
                if name not in points}
        if self.index is not None:
            # 件と一緒に行を選んだ値も, 件ごとに変わる
            rows.update({name: scope.values[name]
                         for name in composition.followed})
        if self.base is None:
            self.base = composition.scope(self.joint, points, self.generator)
        if points or composition.book.random:
            scope = self.base.child(rows)
        done, divisions = set(), composition.divisions
        for name, formula in self.formulas.items():
            try:
                if name not in divisions:
                    divisions[name] = Division(
                        formula, reader_of(scope, rows, self.numbered)
                    )
                for text, (tree, way) in divisions[name].parts.items():
                    if text not in done:
                        done.add(text)
                        self.keep(text, tree, way, scope)
            except FormulaError as error:
                raise FormulaError(f"「{name}」の式: {error}") from error

    def keep(self, text: str, tree: ast.expr, way: Any, scope: Scope) -> None:
        """
        1 つの部分の値を計算して残す関数

        Parameters
        ----------
        text: str
            部分の名前
        tree: ast.expr
            部分の式
        way: Any
            つなげる軸の番号か, まとめ方か, PLACE
        scope: Scope
            1 回分の値を引く Scope

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            計算できないか, つなげる値が大きすぎる場合
        """
        if way == PLACE:
            # 値をつなげずに, 全件が揃ってから, 選んだ順の番号で取り直す
            found = self.index
        elif isinstance(way, str):
            found = folded(tree, scope)
        else:
            value = compute(tree, scope)
            check_single(text, value)
            # GPU のメモリに溜めないように CPU に移す. 番号に使えるように, 整数
            # は整数のまま残す
            found = plain_tensor(value).detach().cpu()
            # 半精度で計算したモデルの出力も, まとめる計算は普通の精度で行う
            if found.dtype in (torch.float16, torch.bfloat16):
                found = found.float()
            self.sizes[text] = (
                found.numel() * found.element_size() * self.rounds
            )
            size = sum(self.sizes.values())
            if size > SIZE_LIMIT:
                largest = max(self.sizes, key=self.sizes.get)
                raise FormulaError(
                    f"「{largest}」などの値を全件分つなげると約 "
                    f"{size / 1e9:,.0f} GB になり、メモリに載りません。"
                    "mean(…, dim=1) などで 1 件に 1 つの値にしてから使うか、"
                    "検証とテストの件数を減らしてください。"
                )
        self.kept.setdefault(text, []).append(found)

    def fill(self) -> None:
        """
        始めの回の値を繰り返して, 全件と同じ件数にする関数 (学習の前に, 全件
        での計算を短い時間で試すため)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        self.kept = {
            text: values[:1] * (self.rounds - len(values)) + values
            for text, values in self.kept.items()
        }

    def values(self) -> dict:
        """
        全件の値から, 測る式の値を計算する関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: dict
            測る式の名前から値

        Raises
        ----------
        FormulaError
            計算できない場合
        """
        values = {}
        for name in self.formulas:
            try:
                division = self.composition.divisions[name]
                values[name] = self.value(division).detach()
            except FormulaError as error:
                raise FormulaError(
                    f"「{name}」の式: {error}測る式は、検証とテストのデータを"
                    "全件まとめて計算します。大きすぎるときは、データの件数を"
                    "減らしてください。"
                ) from error

        return values

    def value(self, division: Division) -> torch.Tensor:
        """
        1 つの測る式を, 残した値から計算する関数

        Parameters
        ----------
        division: Division
            分けた式

        Returns
        ----------
        value: torch.Tensor
            測る式の値
        """
        given = {
            text: self.joined(text, way).to(self.base.device)
            for text, (_, way) in division.parts.items()
        }
        for name, tree in division.middles.items():
            scope = self.base.child(given)
            if is_product(tree):
                left, right = (plain_tensor(scope[side.id])
                               for side in (tree.left, tree.right))
                check_count("@", *left.shape[:-1], *right.shape[1:][-1:])
            given[name] = compute(tree, scope)
        value = division.formula.value(self.base.child(given))

        return value

    def joined(self, text: str, way: Any) -> torch.Tensor:
        """
        分けて計算した値から, 全件の値を求める関数

        Parameters
        ----------
        text: str
            部分の名前
        way: Any
            つなげる軸の番号か, まとめ方か, PLACE

        Returns
        ----------
        value: torch.Tensor
            全件の値
        """
        kept = self.kept[text]
        if way == PLACE:
            value = self.numbered[text][torch.cat(kept)]
        elif isinstance(way, str):
            value = total(kept, way)
        else:
            value = joined_rows(text, kept, way)

        return value


def gauge_of(
    composition: "Composition", joint: "Joint", generator: torch.Generator,
    rounds: int, final: bool
) -> Optional[Gauge]:
    """
    測る式を, 分割の全件で計算するものを作る関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        測るモデルと求める値
    generator: torch.Generator
        乱数生成器
    rounds: int
        データを分けて計算する回数
    final: bool
        学習の後だけに測る式も計算するか

    Returns
    ----------
    gauge: Optional[Gauge]
        全件で計算するもの. 1 回で全件を渡すなら None
    """
    if rounds < 2:
        return None
    names = [name for name in composition.measures
             if final or name not in composition.finals]
    gauge = Gauge(composition, joint, generator, names, rounds)

    return gauge


def reader_of(
    scope: Scope, rows: Iterable[str], numbered: Iterable[str] = ()
) -> Reader:
    """
    式の分け方を調べるときに値を引くものを作る関数

    測る値が変わらないように, 測るときとは別の乱数を引く

    Parameters
    ----------
    scope: Scope
        1 回分の値を引く Scope
    rows: Iterable[str]
        件ごとに値が変わる名前
    numbered: Iterable[str] = ()
        そのうちの, 1 回に渡した中での位置を指す番号の名前

    Returns
    ----------
    reader: Reader
        式の分け方を調べるもの
    """
    reader = Reader(
        Scope(scope.values, scope.book, scope.networks,
              generator_of("pieces"), scope.device, skips=scope.skips), rows,
        numbered=numbered
    )

    return reader


def is_foldable(tree: ast.expr, reader: Reader) -> bool:
    """
    分けて計算した値から, 全件の値を求められるかを返す関数

    Parameters
    ----------
    tree: ast.expr
        全件が必要な式
    reader: Reader
        式の分け方を調べるもの

    Returns
    ----------
    foldable: bool
        1 件ごとに決まる値の, 全ての平均, 合計, 最大, 最小なら True. 点の集ま
        りどうしの距離は, 件ごとの点の集まりを比べるときだけ
    """
    foldable = (
        isinstance(tree, ast.Call) and tree.func.id in FOLDS
        and not tree.keywords
        and all(reader.side(part) not in (WHOLE, PLACE) for part in tree.args)
        # max(a, b) は, 2 つの値の位置ごとの大きい方なので除く
        and not (tree.func.id in ("max", "min") and len(tree.args) > 1)
        and not (tree.func.id in CLOUDS and reader.cloud_back(tree) is None)
    )

    return foldable


def is_product(tree: ast.expr) -> bool:
    """
    行列の積かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式

    Returns
    ----------
    found: bool
        積なら True
    """
    found = isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.MatMult)

    return found


def folded(tree: ast.Call, scope: Scope) -> tuple:
    """
    1 つの数にまとめる関数の値と, 平均するときの重みを計算する関数

    Parameters
    ----------
    tree: ast.Call
        関数の式
    scope: Scope
        1 回分の値を引く Scope

    Returns
    ----------
    found: tuple
        値と, 数えた値の数 (ce は正解の番号のある位置, 条件を渡した kl は
        成り立つ位置だけを, 点の集まりどうしの距離は件を数える)
    """
    # 引数を先に計算して使い回す (モデルを 2 回計算しないように)
    given = {ast.unparse(part): compute(part, scope) for part in tree.args}
    made = replaced(tree, named)
    value = tensor_of(compute(made, scope.child(given))).detach()
    inputs = [tensor_of(given[ast.unparse(part)]) for part in tree.args]
    if tree.func.id == "ce":
        count = int((inputs[1] != IGNORED).sum())
    elif tree.func.id in CLOUDS:
        # 値の数で数えると, 件に依らない大きな点の集まりと比べたときに, 件の少な
        # い最後の回も同じ重みになる
        count = torch.broadcast_shapes(
            *(item.shape[:-2] for item in inputs)
        ).numel()
    elif len(inputs) == 3:
        count = int((inputs[2] != 0).sum())
    else:
        count = max(item.numel() for item in inputs)
    found = value, count

    return found


def total(found: list, way: str) -> torch.Tensor:
    """
    分けて計算した値から, 全件の値を求める関数

    Parameters
    ----------
    found: list
        値と, 数えた値の数の並び
    way: str
        average, add, most, least のどれか

    Returns
    ----------
    value: torch.Tensor
        全件で計算した値
    """
    sample = found[0][0]
    # 数える位置の無かった回は, 平均に入れない (値が NaN になるため)
    counted = [pair for pair in found if pair[1] or way != "average"] or found
    values = torch.stack([value for value, _ in counted]).cpu()
    values = values.to(torch.promote_types(values.dtype, torch.float64))
    if way == "average":
        weights = torch.tensor([count for _, count in counted],
                               dtype=torch.float64)
        value = (values * weights).sum() / weights.sum()
    elif way == "add":
        value = values.sum()
    else:
        value = values.amax() if way == "most" else values.amin()
    value = value.to(sample.device, sample.dtype)

    return value


def joined_rows(text: str, values: list, axis: int) -> torch.Tensor:
    """
    分けて計算した値を, 件の軸でつなげる関数

    Parameters
    ----------
    text: str
        値の名前
    values: list
        分けて計算した値
    axis: int
        件が並ぶ軸

    Returns
    ----------
    joined: torch.Tensor
        全件の値

    Raises
    ----------
    FormulaError
        件のほかの軸の長さが, 分けた回ごとに違う場合
    """
    shapes = {(*value.shape[:axis], *value.shape[axis + 1:]): value
              for value in values}
    if len(shapes) > 1:
        listed = "、".join(shape_text(value)
                          for value in list(shapes.values())[:2])
        raise FormulaError(
            f"「{text}」の長さが件ごとに違うので、全件をつなげられません "
            f"(形は {listed} など)。mean(…, dim=1) などで 1 件に 1 つの値に"
            "してから使ってください。"
        )
    joined = torch.cat(values, dim=axis)

    return joined


def whole_errors(
    composition: "Composition", joint: "Joint", loader: Any, split: str
) -> list[str]:
    """
    測る式を, 分割の全件で計算できるかを確かめる関数

    始めと最後の回だけを計算し, 始めの回の値を繰り返して全件と同じ件数にする.
    同じ件を繰り返すと計算できない式 (逆行列など) もあるので, 計算できない
    ときは, 実際の全件で確かめ直す

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loader: Any
        分割の値を順に返すもの
    split: str
        分割の名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    samples = loader.samples()
    errors = gauge_errors(composition, joint, [samples[0], samples[-1]],
                          len(loader), split)
    if errors:
        errors = gauge_errors(composition, joint, loader, len(loader), split)

    return errors


def gauge_errors(
    composition: "Composition", joint: "Joint", batches: Iterable[Mapping],
    rounds: int, split: str
) -> list[str]:
    """
    分けて渡した値から測る式を計算し, 計算できない所を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    batches: Iterable[Mapping]
        引いた点とデータを, 分けて渡すもの
    rounds: int
        分割を分けて計算する回数 (渡した回が少なければ, 始めの回を繰り返す)
    split: str
        分割の名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    place = f"{place_name(split)}の全件"
    gauge = gauge_of(composition, joint, generator_of("trial"), rounds,
                     final=True)
    try:
        with torch.set_grad_enabled(composition.sloped):
            for batch in batches:
                generator = generator_of("trial")
                made = composition.prepared(joint, batch, generator)
                gauge.add(made, composition.scope(joint, made, generator))
            gauge.fill()
            values = gauge.values()
    except FormulaError as error:
        return [f"{place}で計算すると、{error}"]
    errors = [unfinished_text(name, f" ({place})")
              for name, value in values.items() if not torch.isfinite(value)]

    return errors
