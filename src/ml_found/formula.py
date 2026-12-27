# 1 行の式で書いた, 小さくするもの, 満たす式, 測る値の計算. 書き方の決まりは
# formula_syntax.py. 構文木をたどって計算し, eval と exec は使わない
import ast
import math
import operator
import re
from functools import partial, reduce
from itertools import combinations
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

import torch
from torch import nn

from ml_found.formula_syntax import (
    DRAWS, FormulaError, constant_number, parse_formula, relation_of,
    weighted_condition
)

if TYPE_CHECKING:
    from ml_found.compose.scope import Scope

# 単位行列の行の数の上限 (書き間違いでメモリを使い切らないように)
MAX_EYE = 4096

OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod
}
COMPARISONS = {
    ast.Eq: operator.eq, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge
}

# 式の計算で起きるエラー (モデルの中で起きたものも, 式の文に直して伝える)
FAILURES = (RuntimeError, LookupError, TypeError, ValueError, ArithmeticError,
            AttributeError)

# PyTorch と Python のエラーの文に出てくる語と, 画面に出す文. 上から順に探す
REASONS = (
    ("same device|two devices", "CPU と GPU の値が混ざっています。"),
    ("out of memory|can't allocate", "メモリが足りません。"),
    ("same dtype|expected .* dtype|non-complex|to be real|must be real|"
     "not supported for complex|floating point or complex",
     "値の種類 (実数、複素数、整数) が、この計算に合いません。"),
    ("Dimension out of range|Dimension specified as",
     "dim= に書いた番号の軸がありません。"),
    ("[Rr]esult too large|result out of range|exponentiation|unpacking|"
     "[Oo]verflow|too large|too big", "数が大きすぎます。"),
    ("^Target .* out of bounds",
     "ce に渡した番号が、クラスの数の範囲にありません。"),
    ("out of bounds|out of range|too many indices",
     "[ ] の中の番号に当たる値がありません。"),
    ("slice step", "[ ] の中の範囲の書き方が合いません。"),
    ("singular", "逆行列の無い行列です。"),
    ("must match|mismatch|cannot be multiplied|same shape|broadcast|"
     "expanded size|same size|to have size|to match|square matri|dimension",
     "値の形が合いません。"),
    ("division|modulo|negative power", "0 で割っています。"),
    ("more than 1 value per channel",
     "BatchNorm のあるモデルは、1 件だけでは計算できません。1 か所での値は、"
     "at(u, x=0) のように書いてください。"),
    ("'(int|float|complex)' object|not (int|float|complex)$|"
     "unsupported operand",
     "1 つの数では計算できません。変数かデータの名前を書いてください。"),
)


class ShapeError(ValueError):
    # 値の形の違いのエラー (文は, そのまま画面に出す)
    pass


def compute(tree: ast.AST, scope: "Scope") -> Any:
    """
    構文木をたどって, 式の値を計算する関数

    Parameters
    ----------
    tree: ast.AST
        parse_formula の結果か, その一部
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        値 (tensor か数)

    Raises
    ----------
    FormulaError
        形が合わないなど, 計算できない場合 (どの部分かを文に含む)
    """
    try:
        value = apply_node(tree, scope)
    except FormulaError:
        raise
    except FAILURES as error:
        raise failure(ast.unparse(tree), tree, scope, error) from error

    return value


def failure(
    text: str, tree: ast.AST, scope: "Scope", error: Exception
) -> FormulaError:
    """
    計算のエラーを, 式のどこで起きたかが分かるエラーにする関数

    Parameters
    ----------
    text: str
        計算できなかった部分の式
    tree: ast.AST
        その構文木
    scope: Scope
        名前から値を引くもの
    error: Exception
        起きたエラー

    Returns
    ----------
    failed: FormulaError
        画面に出す文のエラー
    """
    failed = FormulaError(
        f"「{text}」を計算できません{shapes_text(tree, scope)}。"
        f"{reason_text(error)}{scope.note}"
    )

    return failed


def reason_text(error: Exception) -> str:
    """
    計算のエラーの理由を, 画面に出す文にする関数

    Parameters
    ----------
    error: Exception
        PyTorch か Python のエラー

    Returns
    ----------
    text: str
        理由の文 (知らないエラーなら, 元の文を添える)
    """
    if isinstance(error, ShapeError):
        return str(error)
    detail = str(error).splitlines()[0] if str(error) else ""
    for words, text in REASONS:
        if re.search(words, detail):
            return text
    text = f"エラーの文: {type(error).__name__} {detail}".rstrip()

    return text


def apply_node(tree: ast.AST, scope: "Scope") -> Any:
    """
    数, 名前, 演算, 比べる式, 関数, 添字の 1 つを計算する関数

    Parameters
    ----------
    tree: ast.AST
        計算する節
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        値
    """
    if isinstance(tree, ast.Constant):
        value = tree.value
    elif isinstance(tree, ast.Name):
        value = scope[tree.id]
    elif isinstance(tree, ast.BinOp):
        left, right = compute(tree.left, scope), compute(tree.right, scope)
        function = (
            power if isinstance(tree.op, ast.Pow)
            else matrix_product if isinstance(tree.op, ast.MatMult)
            else OPERATIONS[type(tree.op)]
        )
        value = aligned(function, left, right)
    elif isinstance(tree, ast.UnaryOp):
        inner = compute(tree.operand, scope)
        value = -inner if isinstance(tree.op, ast.USub) else inner
    elif isinstance(tree, ast.Compare):
        left = compute(tree.left, scope)
        right = compute(tree.comparators[0], scope)
        if not isinstance(tree.ops[0], ast.Eq):
            check_order(left, right)
        found = aligned(COMPARISONS[type(tree.ops[0])], left, right)
        # 掛け算や平均にそのまま使えるように 0 と 1 にする
        value = (
            found.to(torch.get_default_dtype())
            if isinstance(found, torch.Tensor) else float(found)
        )
    elif isinstance(tree, ast.Subscript):
        value = compute(tree.value, scope)[index_value(tree.slice, scope)]
    elif tree.func.id == "at":
        # 座標の値を替えて, 中の式の全体を計算し直す
        places = {item.arg: compute(item.value, scope)
                  for item in tree.keywords}
        value = compute(tree.args[0], scope.moved(places))
    elif tree.func.id == "eye":
        value = identity(compute(tree.args[0], scope), scope.device)
    else:
        name = tree.func.id
        inputs = [compute(item, scope) for item in tree.args]
        options = {item.arg: constant_number(item.value)
                   for item in tree.keywords}
        value = (
            scope.called(name, inputs) if name in scope.book.models
            else scope.draw(name, inputs) if name in DRAWS
            else COMPUTERS[name](*inputs, **options)
        )

    return value


def aligned(function: Callable, left: Any, right: Any) -> Any:
    """
    2 つの値を計算し, 形の書き間違いで件どうしが混ざる場合を断る関数

    Parameters
    ----------
    function: Callable
        二項演算
    left: Any
        左の値
    right: Any
        右の値

    Returns
    ----------
    value: Any
        計算した値
    """
    if function is not matrix_product:
        check_spread(left, right)
    value = function(left, right)

    return value


def check_spread(*values: Any) -> None:
    """
    位置ごとに計算する値の形が, 広げても件どうしを混ぜないことを確かめる関数

    Parameters
    ----------
    values: Any
        一緒に計算する値

    Returns
    ----------
    None

    Raises
    ----------
    ShapeError
        (件数, 1) と (件数,) のように, 軸の数の違う値が掛け合わさって
        広がる場合 (エラーにならずに, 別の件どうしを計算してしまうため)
    """
    tensors = [value for value in values
               if isinstance(value, torch.Tensor) and value.ndim]
    for left, right in combinations(tensors, 2):
        if left.ndim == right.ndim:
            continue
        spread = torch.broadcast_shapes(left.shape, right.shape)
        if math.prod(spread) > max(left.numel(), right.numel()):
            raise ShapeError(
                "計算する 2 つの値の形が合いません "
                f"({shape_text(left)} と {shape_text(right)})。"
                f"{axis_advice(left, right)}"
            )


def axis_advice(first: torch.Tensor, second: torch.Tensor) -> str:
    """
    軸の数の違う 2 つの値の, そろえ方を伝える文を返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        もう 1 つの値

    Returns
    ----------
    text: str
        直し方と例 (軸の数が同じなら空)
    """
    small, large = sorted((first, second), key=torch.Tensor.dim)
    if small.ndim == large.ndim:
        return ""
    text = "軸の数をそろえてください。"
    if large.shape == (*small.shape, 1):
        text += (f"例: 形が {shape_text(large)} の値の後ろに "
                 f"[{':, ' * small.ndim}0] を付けると、形が "
                 f"{shape_text(small)} になります。")
    elif small.ndim == 1 and large.ndim == 2 and large.shape[1] == 1:
        text += (f"例: 形が {len(small)} の値を 1 × {len(small)} にします。"
                 "数の並びなら [[1, 2]] のように [ ] を二重に書き、求める値"
                 f"なら大きさを 1 × {len(small)} と書きます。")

    return text


def check_order(*values: Any) -> None:
    """
    大小を比べる値に, 複素数が無いことを確かめる関数

    Parameters
    ----------
    values: Any
        比べる値

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        複素数がある場合
    """
    if any(tensor_of(value).is_complex() for value in values):
        raise FormulaError(
            "複素数の大小は比べられません。abs( ) などで実数にしてください。"
        )


def matrix_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """
    実数, 整数, 複素数が混ざってもよい行列の積を計算する関数

    Parameters
    ----------
    left: torch.Tensor
        左の値
    right: torch.Tensor
        右の値

    Returns
    ----------
    result: torch.Tensor
        積 (片方が複素数なら複素数, 片方が実数なら実数)
    """
    dtype = torch.promote_types(left.dtype, right.dtype)
    result = left.to(dtype) @ right.to(dtype)

    return result


def together(*values: Any) -> list[torch.Tensor]:
    """
    位置ごとに計算する値を, 同じデバイスと型の tensor にそろえる関数

    Parameters
    ----------
    values: Any
        数か tensor

    Returns
    ----------
    tensors: list[torch.Tensor]
        そろえた値. 数は, 並べた tensor のデバイスと型に合わせる
    """
    check_spread(*values)
    given = [tensor_of(value) for value in values
             if isinstance(value, (torch.Tensor, complex))]
    dtypes = [item.dtype for item in given] or [torch.get_default_dtype()]
    dtype = reduce(torch.promote_types, dtypes)
    device = next((item.device for item in given
                   if item.device.type != "cpu"), None)
    tensors = [torch.as_tensor(value, dtype=dtype, device=device)
               for value in values]

    return tensors


def shape_text(value: torch.Tensor) -> str:
    """
    形を画面に出す文にする関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    text: str
        例: 3 × 2
    """
    text = " × ".join(map(str, value.shape)) or "1 つの数"

    return text


def shapes_text(tree: ast.AST, scope: "Scope") -> str:
    """
    計算できなかった部分が使う値の形を, エラーに添える文にする関数

    Parameters
    ----------
    tree: ast.AST
        計算できなかった節
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    text: str
        例: (x の形は 3 × 2). まだ計算していない途中の量は含まない
    """
    names = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]
    # 括弧なしで書いたモデルは, 渡す値の形を添える
    book = scope.book
    for name in list(names):
        names.extend(book.models.get(book.outputs.get(name, name), ()))
    values = {**scope.kept, **scope.values}
    text = "、".join(
        f"{name} の形は {shape_text(values[name])}"
        for name in dict.fromkeys(names)
        if isinstance(values.get(name), torch.Tensor)
    )

    return f" ({text})" if text else ""


def index_value(index: ast.AST, scope: "Scope") -> Any:
    """
    添字の値を計算する関数

    Parameters
    ----------
    index: ast.AST
        添字
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    value: Any
        整数, 範囲, 番号の tensor と, その組
    """
    if isinstance(index, ast.Tuple):
        value = tuple(index_value(item, scope) for item in index.elts)
    elif isinstance(index, ast.Slice):
        ends = (index.lower, index.upper, index.step)
        value = slice(*(None if end is None else whole(compute(end, scope))
                        for end in ends))
    else:
        value = whole(compute(index, scope))

    return value


def whole(value: Any) -> Any:
    """
    添字に使える整数か, 番号の tensor にする関数

    Parameters
    ----------
    value: Any
        計算した添字

    Returns
    ----------
    index: Any
        整数か, 整数の tensor

    Raises
    ----------
    FormulaError
        整数でない場合
    """
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            raise FormulaError(
                "[ ] の中には整数か、番号の並びを書いてください。"
            )
        index = value
    elif isinstance(value, (int, float)) and float(value).is_integer():
        index = int(value)
    else:
        raise FormulaError("[ ] の中には整数か、番号の並びを書いてください。")

    return index


def power(left: Any, right: Any) -> Any:
    """
    べき乗を計算する関数

    Parameters
    ----------
    left: Any
        元の値
    right: Any
        指数

    Returns
    ----------
    value: Any
        べき乗
    """
    # 数どうしは小数で計算 (9**9**9 のような整数は, 計算が終わらないため)
    if isinstance(left, int) and isinstance(right, int):
        value = float(left) ** right
    else:
        value = left ** right

    return value


def tensor_of(value: Any) -> torch.Tensor:
    """
    数も tensor として扱えるようにする関数

    Parameters
    ----------
    value: Any
        数か tensor

    Returns
    ----------
    tensor: torch.Tensor
        小数か複素数の tensor
    """
    tensor = torch.as_tensor(value)
    if not (tensor.is_floating_point() or tensor.is_complex()):
        tensor = tensor.to(torch.get_default_dtype())

    return tensor


def derivative(value: Any, *places: torch.Tensor) -> torch.Tensor:
    """
    式を座標で微分する関数

    1 件ごとの値は, その件の座標だけで決まるとみなす (点を並べて計算する
    モデルの出力がこれに当たる)

    Parameters
    ----------
    value: Any
        微分する値. 1 つの数か, 1 件に 1 つの値
    places: torch.Tensor
        微分する座標. 2 つ以上なら, 前から順に微分

    Returns
    ----------
    slope: torch.Tensor
        座標と同じ形の微分した値

    Raises
    ----------
    FormulaError
        微分できない値で微分する場合と, 1 件に 2 つ以上の値を微分する場合
        (列ごとの微分が足されて, 別の値になるため), 勾配を計算しない状態の
        場合 (微分が全て 0 になるため)
    """
    if not torch.is_grad_enabled():
        raise FormulaError(
            "勾配を計算しない状態 (torch.no_grad など) では d を計算できません。"
        )
    slope = tensor_of(value)
    for index, place in enumerate(places):
        if not isinstance(place, torch.Tensor) or not place.requires_grad:
            raise FormulaError(
                "d の 2 つ目からは、微分できる座標か変数の名前を書いてください。"
            )
        if place.is_complex():
            raise FormulaError(
                "複素数の変数では微分できません。実部と虚部に分けてください。"
            )
        count = len(place) if place.ndim else 1
        if slope.numel() != 1 and (
            slope.numel() != count or len(slope) != count
        ):
            raise FormulaError(
                "d で微分できるのは、1 つの数か、1 件に 1 つの値だけです "
                f"(微分する値の形は {shape_text(slope)}、座標の形は "
                f"{shape_text(place)})。"
                + ("d(d(u, p)[:, 0:1], p)" if index else "d(u[:, 0:1], x)")
                + " のように、列を 1 つ選んでから微分してください。"
            )
        # 複素数の値は, 実部と虚部を別々に微分
        slope = (
            torch.complex(slope_of(slope.real, place),
                          slope_of(slope.imag, place))
            if slope.is_complex() else slope_of(slope, place)
        )

    return slope


def slope_of(value: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
    """
    実数の値を 1 つの座標で微分する関数

    Parameters
    ----------
    value: torch.Tensor
        微分する値
    place: torch.Tensor
        座標

    Returns
    ----------
    slope: torch.Tensor
        微分した値 (座標に依らない値なら 0)
    """
    slope = None
    if value.requires_grad:
        slope = torch.autograd.grad(
            value, place, torch.ones_like(value), create_graph=True,
            allow_unused=True
        )[0]
    if slope is None:
        slope = torch.zeros_like(place)

    return slope


def reduced(function: Callable, value: Any, dim: Any = None) -> torch.Tensor:
    """
    平均や合計のように, 全体か 1 つの軸をまとめる関数

    Parameters
    ----------
    function: Callable
        PyTorch の関数 (値と, 任意で dim を渡せるもの)
    value: Any
        まとめる値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    result: torch.Tensor
        まとめた値
    """
    tensor = tensor_of(value)
    result = (
        function(tensor) if dim is None else function(tensor, dim=int(dim))
    )

    return result


def norm(value: Any, dim: Any = None) -> torch.Tensor:
    """
    長さ (2 乗の合計の平方根) を計算する関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    length: torch.Tensor
        長さ
    """
    length = root(reduced(torch.sum, squared(value), dim))

    return length


def root(value: torch.Tensor) -> torch.Tensor:
    """
    0 の所の勾配を 0 にした平方根を計算する関数

    小さい値を足して勾配を有限にすると, nm を m で書いたような小さい距離が
    足した値に埋もれるので, 0 の所だけを分ける

    Parameters
    ----------
    value: torch.Tensor
        0 以上の値

    Returns
    ----------
    result: torch.Tensor
        平方根
    """
    positive = value > 0
    inside = torch.where(positive, value, torch.ones_like(value))
    result = torch.where(positive, inside.sqrt(), torch.zeros_like(value))

    return result


def squared(value: Any) -> torch.Tensor:
    """
    大きさの 2 乗を計算する関数 (複素数なら実部と虚部の 2 乗の和)

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    square: torch.Tensor
        実数の 2 乗
    """
    tensor = tensor_of(value)
    square = (
        tensor.real ** 2 + tensor.imag ** 2 if tensor.is_complex()
        else tensor ** 2
    )

    return square


def extreme(
    whole_function: Callable, pair_function: Callable, *values: Any,
    dim: Any = None
) -> torch.Tensor:
    """
    1 つの値の中の最大か最小か, 並べた値の位置ごとの最大か最小を返す関数

    Parameters
    ----------
    whole_function: Callable
        torch.amax か torch.amin
    pair_function: Callable
        torch.maximum か torch.minimum
    values: Any
        値
    dim: Any = None
        まとめる軸 (値が 1 つのときだけ)

    Returns
    ----------
    result: torch.Tensor
        最大か最小
    """
    check_order(*values)
    if len(values) == 1:
        result = reduced(whole_function, values[0], dim)
        return result
    if dim is not None:
        raise FormulaError(
            "max と min に値を 2 つ以上並べるときは、dim を書けません。"
        )
    result = reduce(pair_function, together(*values))

    return result


def log_sum_exp(value: Any, dim: Any = None) -> torch.Tensor:
    """
    exp の合計の log を, 桁あふれしないように計算する関数

    Parameters
    ----------
    value: Any
        値
    dim: Any = None
        まとめる軸 (None なら全体)

    Returns
    ----------
    result: torch.Tensor
        exp の合計の log
    """
    tensor = tensor_of(value)
    result = (
        torch.logsumexp(tensor.flatten(), 0) if dim is None
        else torch.logsumexp(tensor, int(dim))
    )

    return result


def on_tensor(function: Callable, value: Any) -> torch.Tensor:
    """
    PyTorch の関数を, 数にも掛けられるようにして呼ぶ関数

    Parameters
    ----------
    function: Callable
        要素ごとの関数
    value: Any
        数か tensor

    Returns
    ----------
    result: torch.Tensor
        関数の値
    """
    result = function(tensor_of(value))

    return result


def along(
    function: Callable, default: Any, value: Any, dim: Any = None
) -> torch.Tensor:
    """
    1 つの軸に沿って計算する関数 (軸を書かなければ最後の軸)

    Parameters
    ----------
    function: Callable
        値と軸を受け取る関数
    default: Any
        書かないときの軸
    value: Any
        値
    dim: Any = None
        軸

    Returns
    ----------
    result: torch.Tensor
        計算した値
    """
    result = function(tensor_of(value), int(default if dim is None else dim))

    return result


def sorted_values(value: torch.Tensor, dim: int) -> torch.Tensor:
    """
    小さい順に並べた値を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値
    dim: int
        並べる軸

    Returns
    ----------
    result: torch.Tensor
        並べた値
    """
    result = torch.sort(value, dim=dim).values

    return result


def transform(
    function: Callable, value: torch.Tensor, dim: int
) -> torch.Tensor:
    """
    大きさを保つフーリエ変換を計算する関数

    Parameters
    ----------
    function: Callable
        torch.fft.fft か torch.fft.ifft
    value: torch.Tensor
        値
    dim: int
        変換する軸

    Returns
    ----------
    result: torch.Tensor
        変換した値
    """
    result = function(value, dim=dim, norm="ortho")

    return result


def roll(value: Any, count: Any, dim: Any = None) -> torch.Tensor:
    """
    端をつないでずらす関数

    Parameters
    ----------
    value: Any
        値 (番号の並びも可)
    count: Any
        ずらす数
    dim: Any = None
        ずらす軸 (None なら最後の軸)

    Returns
    ----------
    result: torch.Tensor
        ずらした値
    """
    result = torch.roll(value, int(count), int(-1 if dim is None else dim))

    return result


def clip(value: Any, low: Any, high: Any) -> torch.Tensor:
    """
    範囲に収める関数

    Parameters
    ----------
    value: Any
        値
    low: Any
        下限
    high: Any
        上限

    Returns
    ----------
    result: torch.Tensor
        収めた値
    """
    result = extreme(torch.amin, torch.minimum,
                     extreme(torch.amax, torch.maximum, value, low), high)

    return result


def choose(condition: Any, yes: Any, no: Any) -> torch.Tensor:
    """
    条件が成り立つ所と, 成り立たない所の値を選ぶ関数

    Parameters
    ----------
    condition: Any
        条件 (0 は成り立たない)
    yes: Any
        成り立つ所の値
    no: Any
        成り立たない所の値

    Returns
    ----------
    result: torch.Tensor
        選んだ値
    """
    flags, chosen, other = together(condition, yes, no)
    result = torch.where(flags != 0, chosen, other)

    return result


def distances(first: Any, second: Any = None) -> torch.Tensor:
    """
    点どうしの距離を計算する関数

    Parameters
    ----------
    first: Any
        点の集まり (点の数, 次元)
    second: Any = None
        もう 1 つの点の集まり (None なら first の中の 2 点の組)

    Returns
    ----------
    result: torch.Tensor
        first の全ての 2 点の組の距離の並びか, (first の数, second の数) の
        距離の表

    Raises
    ----------
    FormulaError
        点の集まりの形でない場合
    """
    for points in (first, first if second is None else second):
        if not isinstance(points, torch.Tensor) or points.ndim != 2:
            raise FormulaError(
                "dist には、行が点、列が座標の表 (点の数 × 次元) を渡してくだ"
                "さい。"
            )
    if second is None:
        left, right = torch.triu_indices(
            len(first), len(first), 1, device=first.device
        )
        gap = first[left] - first[right]
    else:
        gap = first[:, None] - second[None]
    result = root(squared(gap).sum(-1))

    return result


def chamfer(first: Any, second: Any) -> torch.Tensor:
    """
    点の集まりどうしの近さ (Chamfer distance) を計算する関数

    Parameters
    ----------
    first: Any
        点の集まり (点の数, 次元)
    second: Any
        もう 1 つの点の集まり

    Returns
    ----------
    result: torch.Tensor
        両側から見た, 一番近い点までの距離の 2 乗の平均の和
    """
    table = distances(first, second) ** 2
    result = table.amin(1).mean() + table.amin(0).mean()

    return result


def same_shape(first: Any, second: Any) -> tuple:
    """
    比べる 2 つの値の形がそろっていることを確かめる関数

    Parameters
    ----------
    first: Any
        値
    second: Any
        比べる値 (数なら, どの形にも合う)

    Returns
    ----------
    pair: tuple
        tensor にした 2 つの値

    Raises
    ----------
    ShapeError
        形が違う場合 (広げて計算すると, 別の件どうしを比べてしまうため)
    """
    pair = tensor_of(first), tensor_of(second)
    if pair[1].ndim and pair[0].ndim and pair[0].shape != pair[1].shape:
        raise ShapeError(
            "比べる 2 つの値の形が違います "
            f"({shape_text(pair[0])} と {shape_text(pair[1])})。"
            f"{axis_advice(*pair)}"
        )

    return pair


def gap_loss(function: Callable, first: Any, second: Any) -> torch.Tensor:
    """
    差から loss を計算する関数

    Parameters
    ----------
    function: Callable
        差から, 要素ごとの実数の loss を返す関数
    first: Any
        値
    second: Any
        比べる値

    Returns
    ----------
    loss: torch.Tensor
        平均の loss
    """
    left, right = same_shape(first, second)
    loss = function(left - right).mean()

    return loss


def huber(gap: torch.Tensor) -> torch.Tensor:
    """
    Huber loss を要素ごとに計算する関数

    Parameters
    ----------
    gap: torch.Tensor
        差

    Returns
    ----------
    loss: torch.Tensor
        1 までは 2 乗の半分, 1 からは直線の loss
    """
    size = gap.abs()
    loss = torch.where(size < 1, 0.5 * size ** 2, size - 0.5)

    return loss


def cross_entropy(logits: Any, target: Any) -> torch.Tensor:
    """
    cross entropy を計算する関数

    Parameters
    ----------
    logits: Any
        最後の軸がクラスか語彙の値
    target: Any
        正しい番号. -100 の所は数えない

    Returns
    ----------
    loss: torch.Tensor
        平均の loss
    """
    index = target.long()
    if index.ndim == logits.ndim and index.shape[-1] == 1:
        index = index[..., 0]
    loss = nn.CrossEntropyLoss()(
        logits.reshape(-1, logits.shape[-1]), index.reshape(-1)
    )

    return loss


def binary_cross_entropy(logits: Any, target: Any) -> torch.Tensor:
    """
    binary cross entropy を計算する関数

    Parameters
    ----------
    logits: Any
        シグモイドに通す前の値
    target: Any
        0 か 1

    Returns
    ----------
    loss: torch.Tensor
        平均の loss
    """
    left, right = together(*same_shape(logits, target))
    loss = nn.BCEWithLogitsLoss()(left, right.expand_as(left))

    return loss


def divergence(teacher: Any, logits: Any) -> torch.Tensor:
    """
    手本の分布から見た KL divergence を計算する関数

    Parameters
    ----------
    teacher: Any
        手本の logits
    logits: Any
        モデルの logits

    Returns
    ----------
    loss: torch.Tensor
        最後の軸で合計し, 残りで平均した KL divergence
    """
    left, right = same_shape(teacher, logits)
    wanted, given = left.log_softmax(-1), right.log_softmax(-1)
    loss = (wanted.exp() * (wanted - given)).sum(-1).mean()

    return loss


def gaussian_divergence(mean: Any, log_variance: Any) -> torch.Tensor:
    """
    正規分布と標準正規分布の KL divergence を計算する関数

    Parameters
    ----------
    mean: Any
        平均
    log_variance: Any
        分散の log

    Returns
    ----------
    loss: torch.Tensor
        要素ごとの KL divergence の平均
    """
    left, right = same_shape(mean, log_variance)
    loss = 0.5 * (left ** 2 + right.exp() - 1 - right).mean()

    return loss


def contrast(
    first: Any, second: Any, temperature: Any = None
) -> torch.Tensor:
    """
    InfoNCE を計算する関数

    Parameters
    ----------
    first: Any
        表現 (件数, 次元)
    second: Any
        同じ件の, もう 1 つの表現
    temperature: Any = None
        温度 (None なら 0.1)

    Returns
    ----------
    loss: torch.Tensor
        両側から見た loss の平均
    """
    left, right = same_shape(first, second)
    table = directions(left) @ directions(right).T / (
        0.1 if temperature is None else temperature
    )
    index = torch.arange(len(table), device=table.device)
    loss = (cross_entropy(table, index) + cross_entropy(table.T, index)) / 2

    return loss


def directions(value: torch.Tensor) -> torch.Tensor:
    """
    最後の軸の長さを 1 にした値を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    result: torch.Tensor
        向きだけの値 (長さが 0 の所は 0 のまま)
    """
    length = root(squared(value).sum(-1, keepdim=True))
    result = value / torch.where(length > 0, length, torch.ones_like(length))

    return result


def cosine(first: Any, second: Any) -> torch.Tensor:
    """
    最後の軸のコサイン類似度を計算する関数 (複素数なら複素数の値)

    Parameters
    ----------
    first: Any
        値
    second: Any
        比べる値

    Returns
    ----------
    result: torch.Tensor
        コサイン類似度
    """
    left, right = same_shape(first, second)
    result = (directions(left) * directions(right).conj()).sum(-1)

    return result


def joined(function: Callable, first: Any, second: Any) -> torch.Tensor:
    """
    2 つの実数の値から複素数を作る関数

    Parameters
    ----------
    function: Callable
        torch.complex か torch.polar
    first: Any
        実部か大きさ
    second: Any
        虚部か位相

    Returns
    ----------
    result: torch.Tensor
        複素数
    """
    left, right = torch.broadcast_tensors(*together(first, second))
    result = function(left, right)

    return result


def stopped(value: Any) -> torch.Tensor:
    """
    勾配を流さない値を返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    result: torch.Tensor
        同じ値
    """
    result = tensor_of(value).detach()

    return result


def identity(size: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    単位行列を返す関数

    Parameters
    ----------
    size: Any
        行と列の数
    device: Optional[torch.device] = None
        作るデバイス (None なら CPU)

    Returns
    ----------
    result: torch.Tensor
        単位行列

    Raises
    ----------
    FormulaError
        行の数が 1 から MAX_EYE までの整数でない場合
    """
    if isinstance(size, torch.Tensor) or not (
        1 <= size <= MAX_EYE and int(size) == size
    ):
        raise FormulaError(
            f"eye の括弧の中には、1 から {MAX_EYE} までの整数を書いてください。"
        )
    result = torch.eye(int(size), device=device)

    return result


# 関数の名前から, 計算する関数 (名前は formula_syntax.py の FUNCTIONS と同じ.
# Scope を使う at と eye は apply_node の中で扱う)
COMPUTERS = {
    "d": derivative,
    "mean": partial(reduced, torch.mean), "sum": partial(reduced, torch.sum),
    "prod": partial(reduced, torch.prod), "var": partial(reduced, torch.var),
    "std": partial(reduced, torch.std),
    "max": partial(extreme, torch.amax, torch.maximum),
    "min": partial(extreme, torch.amin, torch.minimum),
    "norm": norm, "logsumexp": log_sum_exp,
    "count": partial(reduced, torch.sum),
    "abs": partial(on_tensor, torch.abs),
    "sqrt": partial(on_tensor, torch.sqrt),
    "exp": partial(on_tensor, torch.exp),
    "log": partial(on_tensor, torch.log),
    "sin": partial(on_tensor, torch.sin),
    "cos": partial(on_tensor, torch.cos),
    "tan": partial(on_tensor, torch.tan),
    "atan2": lambda up, side: torch.atan2(*together(up, side)),
    "sinh": partial(on_tensor, torch.sinh),
    "cosh": partial(on_tensor, torch.cosh),
    "tanh": partial(on_tensor, torch.tanh),
    "sigmoid": partial(on_tensor, torch.sigmoid),
    "relu": partial(on_tensor, torch.relu),
    "softplus": partial(on_tensor, nn.Softplus()),
    "softmax": partial(along, torch.softmax, -1),
    "sign": partial(on_tensor, torch.sign),
    "round": partial(on_tensor, torch.round),
    "clip": clip, "where": choose,
    "real": partial(on_tensor, torch.real),
    "imag": partial(on_tensor, torch.imag),
    "conj": partial(on_tensor, torch.conj),
    "angle": partial(on_tensor, torch.angle),
    "complex": partial(joined, torch.complex),
    "polar": partial(joined, torch.polar),
    "roll": roll,
    "diff": partial(along, lambda value, dim: torch.diff(value, dim=dim), -1),
    "cumsum": partial(along, torch.cumsum, -1),
    "sort": partial(along, sorted_values, -1),
    "fft": partial(along, partial(transform, torch.fft.fft), -1),
    "ifft": partial(along, partial(transform, torch.fft.ifft), -1),
    "fft2": partial(on_tensor, partial(torch.fft.fft2, norm="ortho")),
    "ifft2": partial(on_tensor, partial(torch.fft.ifft2, norm="ortho")),
    "transpose": lambda value: value.transpose(-1, -2),
    "trace": lambda value: value.diagonal(dim1=-2, dim2=-1).sum(-1),
    "det": torch.linalg.det, "logdet": torch.logdet,
    "inv": torch.linalg.inv,
    "dist": distances, "chamfer": chamfer,
    "mse": partial(gap_loss, squared), "mae": partial(gap_loss, torch.abs),
    "huber": partial(gap_loss, huber),
    "ce": cross_entropy, "bce": binary_cross_entropy, "kl": divergence,
    "gauss_kl": gaussian_divergence, "nce": contrast, "cosine": cosine,
    "stop": stopped
}


class Formula:
    def __init__(
        self, text: str, models: Iterable[str] = (), mixed: bool = False
    ):
        # 書いた式と, 読んだ構文木を保存
        self.text = text
        self.tree = parse_formula(text, models, mixed)

        # 重みを掛けた条件なら, 重みを分けて保存
        self.weight = weighted_condition(self.tree)
        if self.weight is not None:
            self.tree = self.tree.right

        # 満たす式なら, 比べる記号を保存 (小さくする式なら None)
        self.relation = relation_of(self.tree)

    def value(self, scope: "Scope") -> torch.Tensor:
        """
        式の値を 1 つの実数にして返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        value: torch.Tensor
            小さくする式と測る式の値. 満たす式なら, 破った量の 2 乗の平均
            (式に書いた重みを掛ける)

        Raises
        ----------
        FormulaError
            計算できないか, 1 つの実数にならない場合
        """
        if self.relation is not None:
            value = squared(self.broken(scope)).mean()
            return value if self.weight is None else self.weight * value
        try:
            value = tensor_of(compute(self.tree, scope))
        except FormulaError:
            raise
        except FAILURES as error:
            raise failure(self.text, self.tree, scope, error) from error
        if value.numel() != 1:
            raise FormulaError(
                f"「{self.text}」の値が 1 つの数になりません (形は "
                f"{shape_text(value)})。mean( ) か sum( ) で囲んでください。"
            )
        if value.is_complex():
            raise FormulaError(
                f"「{self.text}」の値が複素数です。abs( ) か real( ) で実数に"
                "してください。"
            )
        value = value.reshape(())

        return value

    def gap(self, scope: "Scope") -> torch.Tensor:
        """
        満たす式の左と右の差を, 0 以下なら満たす向きにして返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        gap: torch.Tensor
            差 (== では, 0 のときだけ満たす)

        Raises
        ----------
        FormulaError
            左と右の形が合わないか, 複素数の大小を比べている場合
        """
        left = compute(self.tree.left, scope)
        right = compute(self.tree.comparators[0], scope)
        try:
            gap = tensor_of(aligned(operator.sub, left, right))
        except FormulaError:
            raise
        except FAILURES as error:
            raise failure(self.text, self.tree, scope, error) from error
        if gap.is_complex() and self.relation != "==":
            raise FormulaError(
                f"「{self.text}」は複素数の大小を比べています。abs( ) などで"
                "実数にしてください。"
            )
        gap = -gap if self.relation == ">=" else gap

        return gap

    def broken(self, scope: "Scope") -> torch.Tensor:
        """
        満たす式を破った量を, 要素ごとに返す関数

        Parameters
        ----------
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        amount: torch.Tensor
            破った量 (満たす所は 0)
        """
        gap = self.gap(scope)
        amount = gap if self.relation == "==" else torch.relu(gap)

        return amount
