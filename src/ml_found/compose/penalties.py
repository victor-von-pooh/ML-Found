# 小さくする式の中で, 求める値を, 守れていれば 0 に切れる罰にだけ使っているかを, 式の
# 形から調べる部分. relu(1 - 厚さ) のような罰は, 0 に切れて勾配が無い所がもう一番良
# い. 測った値に合わせる式の中の relu や min と, 値を計算せずに見分ける
import ast
from typing import TYPE_CHECKING

from ml_modelcontrol.formula.syntax import constant_number

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition

# 1 つ目の値が 0 なら 0 になる関数と, 0 を渡すと罰になる関数
KEPT = {"mean", "sum", "max", "abs", "sqrt", "norm"}
CUTTING = {"max", "min", "clip", "where"}


def is_penalty(
    composition: "Composition", tree: ast.AST, name: str, parted: bool = True
) -> bool:
    """
    求める値を, 0 に切れる罰にだけ使う式かを返す関数

    Parameters
    ----------
    composition: Composition
        名前の表を持つもの
    tree: ast.AST
        小さくする式か, その一部
    name: str
        求める値の名前
    parted: bool = True
        足し算と引き算でつないだ式を, 1 つずつに分けて調べるか. (測った値 - relu(k))^2
        のように, 足した後に 2 乗などをする式は, 罰ではないので分けない

    Returns
    ----------
    penalty: bool
        罰にだけ使うか, 1 度も使わなければ True
    """
    if name not in composition.reached(tree):
        return True
    if isinstance(tree, ast.Name):
        rows = composition.book.rows
        return tree.id in rows and is_penalty(composition, rows[tree.id],
                                              name, parted)
    if isinstance(tree, ast.UnaryOp):
        return is_penalty(composition, tree.operand, name, parted)
    if isinstance(tree, ast.BinOp):
        sides = [is_penalty(composition, side, name, parted)
                 for side in (tree.left, tree.right)]
        if isinstance(tree.op, (ast.Add, ast.Sub)):
            return parted and all(sides)
        if isinstance(tree.op, ast.Mult):
            # 掛ける値のどれかが 0 なら, 全体も 0
            uses = [name in composition.reached(side)
                    for side in (tree.left, tree.right)]
            return any(used and side for used, side in zip(uses, sides))
        if isinstance(tree.op, ast.Div):
            return sides[0] and name in composition.reached(tree.left)
        return isinstance(tree.op, ast.Pow) and name not in (
            composition.reached(tree.right)
        ) and is_penalty(composition, tree.left, name, False)
    called = tree.func.id if isinstance(tree, ast.Call) and isinstance(
        tree.func, ast.Name
    ) else None
    cut = called == "relu" or isinstance(tree, ast.Compare) or (
        called in CUTTING and any(constant_number(item) == 0
                                  for item in tree.args)
    )
    penalty = cut or called in KEPT and len(tree.args) == 1 and is_penalty(
        composition, tree.args[0], name, parted and called in ("mean", "sum")
    )

    return penalty
