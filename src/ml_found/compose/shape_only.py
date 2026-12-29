# 学習の後に使う値の式から, 乱数の形を決めるためだけに使うデータを外す部分.
# noise(動き) は動きの値を使わないので, noise(zeros(件数, 2)) と書いても同じ値に
# なり, 動きの列を渡さなくても新しいデータで計算できる
import ast
import copy
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from ml_found.compose.sequences import Padded
from ml_found.compose.uses import COUNT, Viewer, changed_axes
from ml_modelcontrol.formula.book import STEP, Book
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import DRAWS, FormulaError

# 渡した値の形だけを使う, 乱数を引く関数
LIKES = ("noise", "uniform_noise")


class Likes(ast.NodeTransformer):
    # LIKES の関数に渡した式を替えるもの. change は渡した式を受け取り, 替わりの
    # 式を返す (None なら替えない)
    def __init__(self, change: Callable[[ast.expr], Optional[ast.expr]]):
        # 替わりの式を作る関数を保存
        self.change = change

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        LIKES の関数の呼び出しなら, 渡した式を替える関数

        Parameters
        ----------
        node: ast.Call
            関数の呼び出し

        Returns
        ----------
        made: ast.AST
            替えた呼び出しか, 中の式を同じように調べた呼び出し
        """
        made = self.change(node.args[0]) if node.func.id in LIKES else None
        if made is not None:
            return ast.Call(node.func, [made], [])

        return self.generic_visit(node)

    def text_of(self, tree: ast.expr, text: str) -> str:
        """
        式を替えた文を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木 (変えない)
        text: str
            書いてある式

        Returns
        ----------
        made: str
            替えた式 (替える所が無ければ, 書いてあるまま)
        """
        changed = self.visit(copy.deepcopy(tree))
        same = ast.dump(changed) == ast.dump(tree)
        made = text if same else ast.unparse(changed)

        return made


@dataclass(frozen=True)
class Written:
    # 定義に書く, 使う値の式と, 途中の量の式と, 繰り返し
    formula: Formula
    values: dict[str, str]
    loops: dict[str, dict]

    # 計算に要る名前 (モデルと関数も含む) と, 形だけに使うので外した名前
    used: frozenset
    left_out: tuple[str, ...] = ()


def written_of(
    viewer: Viewer, formula: Formula,
    change: Callable[[ast.expr], Optional[ast.expr]] = lambda tree: None
) -> Written:
    """
    使う値の式と, その計算に要る途中の量と繰り返しの式を並べる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formula: Formula
        使う値の式
    change: Callable[[ast.expr], Optional[ast.expr]] = lambda tree: None
        LIKES の関数に渡した式を替えるもの (書かなければ, 書いてあるまま)

    Returns
    ----------
    written: Written
        並べたもの
    """
    composition, likes = viewer.composition, Likes(change)
    book, settings = composition.book, composition.settings
    needed = composition.uses(formula)
    values = {name: likes.text_of(book.rows[name], str(text))
              for name, text in settings["values"].items() if name in needed}
    loops = {name: {"steps": int(item["steps"]), "state": {
        state: {part: likes.text_of(trees[state], str(row[part]))
                for part, trees in (("start", book.loops[name].starts),
                                    ("next", book.loops[name].nexts))}
        for state, row in item["state"].items()
    }} for name, item in settings["loops"].items()
             if needed & {*item["state"]}}
    models = settings["models"]
    text = likes.text_of(formula.tree, formula.text)
    made = formula if text == formula.text else Formula(text, models,
                                                        mixed=True)
    written = Written(made, values, loops, composition.reached(
        made.tree, Book(models, values, loops)
    ))

    return written


def without_shapes(
    viewer: Viewer, formula: Formula, given: frozenset
) -> Written:
    """
    乱数の形を決めるためだけに使うデータを外した, 使う値の式を返す関数

    使う値の式と, 途中の量と, 繰り返しの全てで, 1 か所でも値を使うデータは外さ
    ない

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formula: Formula
        データから決まる式
    given: frozenset
        渡すデータの名前

    Returns
    ----------
    written: Written
        並べたもの (外せるデータが無いか, 形を件数と数で書けなければ, 書いてあ
        るまま. 件ごとに長さが違うデータがあると, 形は数で書けない)
    """
    composition, plain = viewer.composition, written_of(viewer, formula)
    named = {*composition.fixed, *composition.settings["unknowns"], *given}
    uneven = any(isinstance(value, Padded)
                 for value in viewer.data.tensors.values())
    if viewer.loose or uneven or COUNT in named:
        return plain

    # 形だけを使う所を 0 に替えても残る名前は, 値を使う
    valued = written_of(viewer, formula, lambda tree: ast.Constant(0))
    left_out = given & plain.used - valued.used

    def sized(tree: ast.expr) -> Optional[ast.expr]:
        # 外すデータから作る値だけを, 同じ形の 0 の表に替える. 乱数から作る値の
        # ように, その値も形だけに使うデータで決まるなら, 中の式の方を替える
        inner = written_of(viewer, Formula(
            ast.unparse(tree), composition.settings["models"], mixed=True
        ), lambda item: ast.Constant(0))
        return zeros_like(viewer, tree) if left_out & inner.used else None

    if not left_out:
        return plain
    try:
        written = written_of(viewer, formula, sized)
    except FormulaError:
        return plain
    written = Written(written.formula, written.values, written.loops,
                      written.used, tuple(sorted(left_out)))

    return written


def zeros_like(viewer: Viewer, tree: ast.expr) -> ast.expr:
    """
    式の値と同じ形の 0 の表を, 件数を使って書く関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    tree: ast.expr
        形だけを使う式の構文木

    Returns
    ----------
    zeros: ast.expr
        例: zeros(件数, 2)

    Raises
    ----------
    FormulaError
        形を件数と数だけで書けない場合
    """
    composition, text = viewer.composition, ast.unparse(tree)
    formula = Formula(text, composition.settings["models"], mixed=True)

    # 繰り返しの中の値は, 取り出して計算すると形が変わる. 乱数を引く式を替える
    # と, 後に引く乱数が変わる
    if composition.uses(formula) & {STEP, *composition.book.owners, *DRAWS}:
        raise FormulaError(f"{text} の形は、件数と数だけで書けません。")
    more, fewer = (viewer.value(formula, viewer.scope(
        viewer.picked(None, torch.zeros(count, dtype=torch.long)), count,
        torch.Generator().manual_seed(0)
    )) for count in (3, 2))
    axes = changed_axes(more.shape, fewer.shape, count=3)
    if axes is None or not more.ndim or more.dtype != torch.float32:
        raise FormulaError(f"{text} の形は、件数と数だけで書けません。")
    zeros = ast.Call(ast.Name("zeros", ast.Load()), [
        ast.Name(COUNT, ast.Load()) if axis in axes else ast.Constant(size)
        for axis, size in enumerate(more.shape)
    ], [])

    return zeros
