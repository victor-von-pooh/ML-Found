# 満たす式を破った量を, 比べる値の大きさに対する割合にする部分. 破った量だけで
# は, 需要 850 に 0.00006 足りないのと, 幅 0.0001 を 0.00006 破ったのを見分けら
# れないため
#
# 比べる値の大きさは, 式の左と右の値の大きい方にする. a - b == 0 のように片側へ
# 寄せた式でも a == b と同じ割合になるように, 足し引きする値を 1 つずつ見る.
# 1 つの条件に大きさの違う上限が並ぶ ([50, 1000000000] など) ことがあるので, 割
# 合は要素ごとに計算して最も大きいものを取る. 座標の点ごとに計算する方程式は,
# 値が 0 を横切る点で割合だけが大きくならないように, 全ての点の大きさで割る
import ast
from typing import TYPE_CHECKING, Mapping, Optional

import torch

from ml_found.formula import Formula, compute, tensor_of
from ml_found.formula_syntax import DRAWS

if TYPE_CHECKING:
    from ml_found.compose.scope import Scope

# 片側が 0 の条件 (x >= 0 など) で, もう片側もほぼ 0 とみなす値. 比べる大きさが
# 無いので割合を決めない
NEAR_ZERO = 1e-6


def breach_share(
    formula: Formula, scope: "Scope", rows: Mapping[str, ast.AST],
    pooled: bool
) -> Optional[float]:
    """
    満たす式を破った量の, 比べる値の大きさに対する割合を返す関数

    Parameters
    ----------
    formula: Formula
        満たす式
    scope: Scope
        名前から値を引くもの
    rows: Mapping[str, ast.AST]
        途中の量の名前から構文木
    pooled: bool
        座標の点ごとに計算する式か (全ての点の大きさで割る)

    Returns
    ----------
    share: Optional[float]
        要素ごとの割合の最大 (守っていれば 0, 計算できない値があれば nan).
        破った所の比べる値がどれもほぼ 0 なら None
    """
    broken = formula.broken(scope).detach().abs()
    left, right = (
        side_size(side, scope, rows, broken.shape, pooled)
        for side in (formula.tree.left, formula.tree.comparators[0])
    )
    size = torch.maximum(left, right)
    if not torch.isfinite(broken).all() or not torch.isfinite(size).all():
        return float("nan")
    if not (broken > 0).any():
        return 0.0

    # 0 と比べる値もほぼ 0 の所は, 割合を決めずに除く
    empty = (torch.minimum(left, right) == 0) & (size <= NEAR_ZERO)
    kept = (broken > 0) & ~empty
    share = float((broken[kept] / size[kept]).max()) if kept.any() else None

    return share


def side_size(
    tree: ast.AST, scope: "Scope", rows: Mapping[str, ast.AST],
    shape: torch.Size, pooled: bool
) -> torch.Tensor:
    """
    満たす式の片側で足し引きする値の, 絶対値の最大を要素ごとに返す関数

    Parameters
    ----------
    tree: ast.AST
        片側の構文木
    scope: Scope
        名前から値を引くもの
    rows: Mapping[str, ast.AST]
        途中の量の名前から構文木
    shape: torch.Size
        左右の差の形
    pooled: bool
        1 つ目の軸 (座標の点) の中の最大にそろえるか

    Returns
    ----------
    size: torch.Tensor
        shape に広げた大きさ
    """
    sizes = [
        torch.broadcast_to(tensor_of(compute(part, scope)).detach().abs(),
                           shape)
        for part in added_parts(tree, rows)
    ]
    size = torch.stack(sizes).amax(0)
    if pooled and size.ndim:
        size = size.amax(0, keepdim=True).expand(shape)

    return size


def added_parts(
    tree: ast.AST, rows: Mapping[str, ast.AST]
) -> list[ast.AST]:
    """
    足し算と引き算でつないだ値を, 1 つずつの式に分ける関数

    Parameters
    ----------
    tree: ast.AST
        構文木
    rows: Mapping[str, ast.AST]
        途中の量の名前から構文木

    Returns
    ----------
    parts: list[ast.AST]
        式 (足し引きの無い式では, その式だけ)
    """
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, (ast.Add, ast.Sub)):
        parts = [*added_parts(tree.left, rows), *added_parts(tree.right, rows)]
    elif isinstance(tree, ast.UnaryOp):
        parts = added_parts(tree.operand, rows)
    elif isinstance(tree, ast.Name) and tree.id in rows and not draws(
        rows[tree.id]
    ):
        parts = added_parts(rows[tree.id], rows)
    else:
        parts = [tree]

    return parts


def draws(tree: ast.AST) -> bool:
    """
    式の中で乱数を引くかを返す関数 (計算し直すと違う値になるため)

    Parameters
    ----------
    tree: ast.AST
        構文木

    Returns
    ----------
    drawn: bool
        乱数の関数を使っていれば True
    """
    drawn = any(isinstance(node, ast.Name) and node.id in DRAWS
                for node in ast.walk(tree))

    return drawn
