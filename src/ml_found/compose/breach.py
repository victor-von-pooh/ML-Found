# 満たす式を破った量を, 比べる値の大きさに対する割合にする部分. 割る大きさは,
# 片側が決まった値 (求める値, モデル, 乱数に依らない値) なら左と右の値の大きい方,
# どちらも動く値なら打ち消し合う前の大きさ (Sizer が求める) にする
import ast
import math
import operator
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

import torch

from ml_modelcontrol.formula.compute import (
    COMPUTERS, Formula, aligned, compute, index_value, matrix_product,
    tensor_of, with_axis
)
from ml_modelcontrol.formula.syntax import DRAWS, option_value

if TYPE_CHECKING:
    from ml_modelcontrol.formula.scope import Scope

# これ以下の値を 0 とみなす (sin(pi) などが丸めで 0 にならないため)
NEAR_ZERO = 1e-6

# 2 つの大きさをまとめる計算 (累乗は大きさが釣り合わないので入れない)
COMBINED = {
    ast.Add: operator.add, ast.Sub: operator.add, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.MatMult: matrix_product
}

# 足した値の合計を求めるときに, 中へ入る計算
ACTIONS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}

# 値を足し合わせるか並べ替えるだけの関数と, 大きさに替えて渡す引数の数
SUMS = {"sum": 1, "mean": 1, "sum_at": 1, "cumsum": 1, "trace": 1,
        "transpose": 1, "conv": 2, "einsum": None}

# 隣の値との差を取る関数. 中身の並び全体の最大を大きさにする
SHIFTS = ("diff",)


def breach_share(
    formula: Formula, scope: "Scope", rows: Mapping[str, ast.AST],
    pooled: bool, fixed: tuple[bool, bool]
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
        座標の点ごとに計算する式か
    fixed: tuple[bool, bool]
        左と右がそれぞれ, 学習で動かない決まった値か

    Returns
    ----------
    share: Optional[float]
        要素ごとの割合の最大 (守っていれば 0, 計算できない値があれば nan,
        比べる値がどれもほぼ 0 なら None)
    """
    broken = formula.broken(scope).detach().abs()
    values, sizer = formula.sizes(scope), Sizer(scope, rows)
    whole, size = (
        torch.maximum(*(
            torch.broadcast_to(sizer.size(side, wide), broken.shape)
            for side in (formula.tree.left, formula.tree.comparators[0])
        )) for wide in (True, False)
    )
    if any(fixed):
        size = torch.maximum(*values)
    if not all(torch.isfinite(item).all() for item in (broken, size, whole)):
        return float("nan")
    if not (broken > 0).any():
        return 0.0

    # 決まった値が 0 の要素と, 点ごとに計算する式
    for value, still in zip(values, fixed):
        if still:
            top = float(value.max()) if formula.relation == "==" else 1.0
            zero = value <= NEAR_ZERO * max(1.0, top)
            size = torch.where(zero, whole.max(), size)
    if pooled and whole.ndim:
        size = torch.maximum(size, whole.amax(0, keepdim=True))

    # 0 と比べる値もほぼ 0 の所は, 割合を決めずに除く
    empty = torch.minimum(*values) <= NEAR_ZERO * size
    kept = (broken > 0) & ~(empty & (size <= NEAR_ZERO))
    share = float((broken[kept] / size[kept]).max()) if kept.any() else None

    return share


class Sizer:
    def __init__(self, scope: "Scope", rows: Mapping[str, ast.AST]):
        # 名前から値を引くものと, 途中の量の構文木を保存
        self.scope, self.rows = scope, rows

        # 一度求めた途中の量の大きさを残す入れ物を用意 (計算が増えないように)
        self.kept: dict = {}

    def size(self, tree: ast.AST, wide: bool) -> torch.Tensor:
        """
        打ち消し合う前の値の大きさを, 式の中へ入って求める関数

        - 足し算と引き算は和, 掛け算と行列の積は積, ほかの関数は値の絶対値
        - 割り算は分子の大きさを分母の絶対値で割り, 合計などは中身を渡す

        Parameters
        ----------
        tree: ast.AST
            構文木
        wide: bool
            番号で選ぶ所と diff を, 並び全体の最大にするか

        Returns
        ----------
        size: torch.Tensor
            大きさ
        """
        if isinstance(tree, ast.Name) and tree.id in self.rows and not draws(
            self.rows[tree.id]
        ):
            if (tree.id, wide) not in self.kept:
                self.kept[tree.id, wide] = self.size(self.rows[tree.id], wide)
            size = self.kept[tree.id, wide]
        elif isinstance(tree, ast.UnaryOp):
            size = self.size(tree.operand, wide)
        elif isinstance(tree, ast.BinOp) and type(tree.op) in COMBINED:
            size = COMBINED[type(tree.op)](
                self.size(tree.left, wide),
                self.absolute(tree.right) if isinstance(tree.op, ast.Div)
                else self.size(tree.right, wide)
            )
        elif isinstance(tree, ast.Subscript):
            size = self.chosen(tree, wide)
        elif isinstance(tree, ast.Call) and tree.func.id in SUMS:
            size = self.summed(tree, wide)
        elif wide and isinstance(tree, ast.Call) and tree.func.id in SHIFTS:
            inner = self.size(tree.args[0], wide)
            size = torch.full_like(self.absolute(tree), float(inner.max()))
        else:
            size = self.absolute(tree)

        return size

    def absolute(self, tree: ast.AST) -> torch.Tensor:
        """
        式の値の絶対値を返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木

        Returns
        ----------
        size: torch.Tensor
            絶対値
        """
        # 式に書いた数は cpu にあるので, ほかの値と同じ機器に移して比較
        size = tensor_of(compute(tree, self.scope)).detach().abs().to(
            self.scope.device
        )

        return size

    def chosen(self, tree: ast.Subscript, wide: bool) -> torch.Tensor:
        """
        番号や範囲で選んだ値の大きさを返す関数

        Parameters
        ----------
        tree: ast.Subscript
            添字の付いた式
        wide: bool
            選ぶ前の並び全体の最大にするか

        Returns
        ----------
        size: torch.Tensor
            大きさ
        """
        value = compute(tree.value, self.scope)
        if not isinstance(value, torch.Tensor):
            # 値の組 (svd の結果など) から 1 つを選ぶ場合
            return self.absolute(tree)
        inner = torch.broadcast_to(self.size(tree.value, wide), value.shape)
        size = inner[index_value(tree.slice, self.scope)]
        if wide:
            size = torch.full_like(size, float(inner.max()))

        return size

    def summed(self, tree: ast.Call, wide: bool) -> torch.Tensor:
        """
        合計などの関数に, 中身の大きさを渡して計算する関数

        Parameters
        ----------
        tree: ast.Call
            SUMS にある関数の呼び出し
        wide: bool
            番号で選ぶ所と diff を, 並び全体の最大にするか

        Returns
        ----------
        size: torch.Tensor
            大きさ
        """
        count = SUMS[tree.func.id]
        inputs: list[Any] = []
        for place, item in enumerate(tree.args):
            value = compute(item, self.scope)
            if isinstance(value, torch.Tensor) and (
                count is None or place < count
            ):
                value = torch.broadcast_to(self.size(item, wide), value.shape)
            inputs.append(value)
        options = {item.arg: option_value(item.value)
                   for item in tree.keywords}
        keepdim = options.pop("keepdim", False)
        size = tensor_of(COMPUTERS[tree.func.id](*inputs, **options))
        if keepdim:
            size = with_axis(size, inputs, options.get("dim"))

        return size


def written_amount(
    formula: Formula, scope: "Scope", rows: Mapping[str, ast.AST],
    fixed: Callable[[ast.AST], bool]
) -> torch.Tensor:
    """
    条件に書いた量の大きさを, 要素ごとに返す関数

    pi * r^2 * h = 500 と pi * r^2 * h - 500 = 0 は, どちらも 500 になる

    Parameters
    ----------
    formula: Formula
        満たす式
    scope: Scope
        名前から値を引くもの
    rows: Mapping[str, ast.AST]
        途中の量の名前から構文木
    fixed: Callable[[ast.AST], bool]
        構文木が, 学習で動かない値だけでできているかを返す関数

    Returns
    ----------
    amount: torch.Tensor
        左と右の差に足した, 動かない値の絶対値 (ほぼ 0 の所は無限大)
    """
    left, right = (
        fixed_part(side, scope, rows, fixed)
        for side in (formula.tree.left, formula.tree.comparators[0])
    )
    gap = formula.gap(scope).detach()
    amount = tensor_of(aligned(operator.sub, left, right)).detach().abs().to(
        gap.device
    )
    top = float(amount.max()) if formula.relation == "==" else 1.0
    amount = torch.where(amount > NEAR_ZERO * max(1.0, top), amount,
                         math.inf).expand(gap.shape)

    return amount


def fixed_part(
    tree: ast.AST, scope: "Scope", rows: Mapping[str, ast.AST],
    fixed: Callable[[ast.AST], bool]
) -> Any:
    """
    式に足した, 学習で動かない値の合計を返す関数

    Parameters
    ----------
    tree: ast.AST
        構文木
    scope: Scope
        名前から値を引くもの
    rows: Mapping[str, ast.AST]
        途中の量の名前から構文木
    fixed: Callable[[ast.AST], bool]
        構文木が, 学習で動かない値だけでできているかを返す関数

    Returns
    ----------
    part: Any
        合計 (足した値が無ければ 0)
    """
    inner = partial(fixed_part, scope=scope, rows=rows, fixed=fixed)
    part: Any = 0.0
    if fixed(tree):
        part = compute(tree, scope)
    elif isinstance(tree, ast.Name) and tree.id in rows:
        part = inner(rows[tree.id])
    elif isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.USub):
        part = -inner(tree.operand)
    elif isinstance(tree, ast.BinOp):
        # 差の全体に数を掛けた式では, 足した値にも同じ数が掛かる
        sides = {
            ast.Add: (True, True), ast.Sub: (True, True),
            ast.Mult: (fixed(tree.right), fixed(tree.left)),
            ast.Div: (fixed(tree.right), False)
        }.get(type(tree.op), (False, False))
        if any(sides):
            part = aligned(ACTIONS[type(tree.op)], *(
                inner(side) if entered else compute(side, scope)
                for side, entered in zip((tree.left, tree.right), sides)
            ))

    return part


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
