# cross entropy で数える所 (番号が -100 でない所) が, 学習の前に試す件と, 分割の全体
# にあるかを調べる部分. 数える所の無い件では値も勾配も 0 になるので, その件だけで試
# すと, 式の間違いを見つけられない. 分割の全体に無ければ, loss が 0 のまま学習が進む
import ast
from itertools import chain
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from ml_found.compose.checks import place_name
from ml_found.compose.streams import generator_of
from ml_found.compose.whole import IGNORED
from ml_modelcontrol.formula.compute import compute, tensor_of
from ml_modelcontrol.formula.syntax import FormulaError, formula_names

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint


def counted_batch(
    composition: "Composition", joint: "Joint", loader: Any, split: str
) -> tuple[Mapping, list[str]]:
    """
    式を試す 1 回分の値として, cross entropy で数える所のある件を選ぶ関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loader: Any
        分割の値を順に返すもの (loaders_of が返すもの)
    split: str
        分割の名前

    Returns
    ----------
    result: tuple[Mapping, list[str]]
        選んだ 1 回分の値と, 分割の全体に数える所が無い式を伝える文 (無ければ
        空). どの式にも数える所がある回が無ければ, 始めの回
    """
    first, targets = loader.samples()[0], label_trees(composition)
    if not targets:
        return first, []

    # 普通は始めの回に数える所があるので, 残りの件を読まずに終わる
    waiting = set(range(len(targets)))
    for batch in chain([first], loader.spans()):
        found = counted_places(
            composition, joint, [tree for _, tree in targets], batch
        )
        if len(found) == len(targets):
            return batch, []
        waiting -= found
        if not waiting:
            return first, []
    errors = [uncounted_text(composition, *targets[index], split)
              for index in sorted(waiting)]

    return first, [*dict.fromkeys(errors)]


def label_trees(composition: "Composition") -> list[tuple[str, ast.expr]]:
    """
    小さくする式の中の cross entropy の, 番号の式を集める関数

    モデルか求める値で決まる番号は, 学習で変わる (自信のある答えだけを正解とみなす
    式では, 始めは数える所が無い) ので除く

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    targets: list[tuple[str, ast.expr]]
        小さくする式の名前と, 番号の式
    """
    settings, rows = composition.settings, composition.book.rows
    moving = {*settings["models"], *settings["unknowns"]}
    targets = []
    for name, term in composition.terms.items():
        trees = [term.formula.tree, *(
            rows[row] for row in sorted(composition.names_in(term.formula))
            if row in rows
        )]
        targets += [
            (name, node.args[1]) for node in chain(*map(ast.walk, trees))
            if isinstance(node, ast.Call) and node.func.id == "ce"
            and moving.isdisjoint(composition.reached(node.args[1]))
        ]

    return targets


def uncounted_text(
    composition: "Composition", name: str, tree: ast.expr, split: str
) -> str:
    """
    分割の全体に数える所が無いことと, 次にすることを伝える文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    name: str
        小さくする式の名前
    tree: ast.expr
        番号の式
    split: str
        分割の名前

    Returns
    ----------
    text: str
        直す所の文
    """
    # 数えない所の印は「数える所 = 1 - (mask == 255)」のような, 値を比べる途中の量に
    # 書く
    rows, given = composition.book.rows, composition.settings["values"]
    names = frozenset().union(*map(composition.book.reach,
                                   formula_names(tree)))
    kept = [
        f"「{row} = {given.get(row) or ast.unparse(rows[row])}」"
        for row in sorted(names) if row in rows and any(
            isinstance(node, ast.Compare) for node in ast.walk(rows[row])
        )
    ]
    place = place_name(split)
    text = (
        f"「{name}」の式の ce で数える所が、{place}のデータに 1 つもありません "
        f"(番号が {IGNORED} の所は数えません)。"
    ) + (
        f"数えない所は{'と'.join(kept)}で決めています。種類の番号まで除いていれば"
        f"、この行を直してください。合っていれば、{place}のデータの正解が全て数えな"
        "い所なので、"
        if kept else f"番号の「{ast.unparse(tree)}」が全て {IGNORED} なので、"
    ) + f"正解を付けた件を{place}のデータに入れてください。"
    if split != "train":
        text += "データの分け方 (割合か乱数の種) を変えると入ることもあります。"

    return text


def counted_places(
    composition: "Composition", joint: "Joint", trees: Iterable[ast.expr],
    batch: Mapping
) -> set[int]:
    """
    1 回分の値で, 数える所のある番号の式を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    trees: Iterable[ast.expr]
        番号の式
    batch: Mapping
        引いた点とデータ

    Returns
    ----------
    found: set[int]
        数える所のある式の, 並びの中の番号. 計算できない式は, 直す所を後の確認が伝
        えるので, 数える所があるとみなす
    """
    generator, found = generator_of("trial"), set()
    made = composition.prepared(joint, batch, generator)
    scope = composition.scope(joint, made, generator)
    for index, tree in enumerate(trees):
        try:
            counted = bool((tensor_of(compute(tree, scope)) != IGNORED).any())
        except FormulaError:
            counted = True
        if counted:
            found.add(index)

    return found
