# 式の形を探すときに使う, 式の木. 節を入れ子にした組 (tuple) で表す. 列は
# ("x", 番号), 数は ("c", 値), 四則は ("+", 左, 右), 関数は ("sin", 中).
# 累乗 ("^", 中, 整数) は, 見つけた式を書くときだけに使用
import math
import random
from collections.abc import Iterator, Sequence
from typing import Any, Optional

import numpy as np

# 式の木の 1 つの節
Node = tuple[Any, ...]

# 四則と, 使える関数. 平方根と対数は, 探す間だけ中の絶対値で計算する
# (中が負になる定数で計算が止まると, そこから先の良い式に届かないため)
OPERATORS = ("+", "-", "*", "/")
FUNCTIONS = ("sqrt", "sin", "cos", "exp", "log")

# 中の符号で計算できるかが決まる関数
SIGNED = ("sqrt", "log")

# 新しく作る節の割合. 列か数で終える割合, その中で列にする割合, 関数にする割合
LEAF_RATE = 0.3
COLUMN_RATE = 0.75
FUNCTION_RATE = 0.25

# 新しい数の大きさの範囲 (10 の累乗)
NUMBER_POWERS = (-1.0, 1.3)


def is_leaf(node: Node) -> bool:
    """
    列か数の節かを返す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    leaf: bool
        中に節が無ければ True
    """
    leaf = node[0] in ("x", "c")

    return leaf


def children_of(node: Node) -> tuple[Node, ...]:
    """
    すぐ下の節を返す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    children: tuple[Node, ...]
        下の節 (列と数では空. 累乗の整数は節に数えない)
    """
    if is_leaf(node):
        return ()
    children = node[1:2] if node[0] == "^" else node[1:]

    return children


def with_children(node: Node, children: Sequence[Node]) -> Node:
    """
    すぐ下の節を全て入れ替える関数

    Parameters
    ----------
    node: Node
        列と数以外の節
    children: Sequence[Node]
        新しい下の節

    Returns
    ----------
    changed: Node
        入れ替えた節 (累乗の整数は元のまま)
    """
    changed = (node[0], *children)
    if node[0] == "^":
        changed = (*changed, node[2])

    return changed


def size_of(node: Node) -> int:
    """
    式の長さを数える関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    size: int
        列, 数, 四則, 累乗, 関数の数の合計 (2.1 * x^2 / z なら 7)
    """
    size = 1 + (node[0] == "^") + sum(map(size_of, children_of(node)))

    return size


def shape_of(node: Node) -> str:
    """
    数の値を除いた, 式の形を表す文字を返す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    shape: str
        形が同じなら同じになる文字 (足す順と掛ける順の違いは区別しない)
    """
    if node[0] == "x":
        shape = f"x{node[1]}"
    elif node[0] == "c":
        shape = "c"
    else:
        parts = [shape_of(child) for child in children_of(node)]
        if node[0] in ("+", "*"):
            parts.sort()
        shape = f"{node[0]}({','.join(parts)})"

    return shape


def numbers_of(node: Node) -> list[float]:
    """
    式の中の数を, 左から順に返す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    numbers: list[float]
        数の値
    """
    if node[0] == "c":
        return [node[1]]
    numbers = [value for child in children_of(node)
               for value in numbers_of(child)]

    return numbers


def with_numbers(node: Node, numbers: Iterator[float]) -> Node:
    """
    式の中の数を, 左から順に入れ替える関数

    Parameters
    ----------
    node: Node
        式の木
    numbers: Iterator[float]
        新しい数

    Returns
    ----------
    changed: Node
        数を入れ替えた式の木
    """
    if node[0] == "c":
        return ("c", float(next(numbers)))
    if node[0] == "x":
        return node
    changed = with_children(node, [with_numbers(child, numbers)
                                   for child in children_of(node)])

    return changed


def without_ones(node: Node) -> Node:
    """
    1 を掛けるだけの所を消す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    short: Node
        同じ値の式の木
    """
    if is_leaf(node):
        return node
    parts = [without_ones(child) for child in children_of(node)]
    if node[0] == "*" and parts[0] == ("c", 1.0):
        return parts[1]
    short = with_children(node, parts)

    return short


def spots_of(
    node: Node, path: tuple[int, ...] = ()
) -> Iterator[tuple[tuple[int, ...], Node]]:
    """
    全ての節を, 場所と一緒に返す関数

    Parameters
    ----------
    node: Node
        式の木
    path: tuple[int, ...] = ()
        この節の場所

    Returns
    ----------
    spots: Iterator[tuple[tuple[int, ...], Node]]
        場所 (上から何番目の節に下りるかの並び) と節
    """
    yield path, node
    for index, child in enumerate(children_of(node), 1):
        yield from spots_of(child, (*path, index))


def replaced(node: Node, path: tuple[int, ...], new: Node) -> Node:
    """
    1 か所の節を入れ替える関数

    Parameters
    ----------
    node: Node
        式の木
    path: tuple[int, ...]
        入れ替える場所
    new: Node
        新しい節

    Returns
    ----------
    changed: Node
        入れ替えた式の木
    """
    if not path:
        return new
    first = path[0]
    changed = (
        *node[:first], replaced(node[first], path[1:], new),
        *node[first + 1:]
    )

    return changed


def is_nested(node: Node, inside: bool = False) -> bool:
    """
    関数の中に別の関数がある式かを返す関数

    sin(exp(x)) のような式は, 値が近いだけの式になりやすく, 物の決まりを表す
    式にはほとんど出てこないので, 探す範囲から外す

    Parameters
    ----------
    node: Node
        式の木
    inside: bool = False
        関数の中の節か

    Returns
    ----------
    nested: bool
        関数の中に関数があれば True
    """
    is_function = node[0] in FUNCTIONS
    nested = (is_function and inside) or any(
        is_nested(child, inside or is_function)
        for child in children_of(node)
    )

    return nested


def grown(
    rng: random.Random, count: int, functions: Sequence[str], depth: int,
    sizes: Sequence[float]
) -> Node:
    """
    無作為な式を作る関数

    Parameters
    ----------
    rng: random.Random
        乱数生成器
    count: int
        列の数
    functions: Sequence[str]
        使う関数
    depth: int
        下に重ねる段の数の上限 (0 なら列か数だけ)
    sizes: Sequence[float]
        列ごとの値の大きさ (新しい数を, 値と近い大きさにするため)

    Returns
    ----------
    node: Node
        式の木
    """
    if depth == 0 or rng.random() < LEAF_RATE:
        if rng.random() < COLUMN_RATE:
            node = ("x", rng.randrange(count))
        else:
            number = rng.choice((-1, 1, 1)) * 10 ** rng.uniform(
                *NUMBER_POWERS
            )
            node = ("c", number * rng.choice((1.0, rng.choice(sizes))))
    elif functions and rng.random() < FUNCTION_RATE:
        node = (rng.choice(functions),
                grown(rng, count, functions, depth - 1, sizes))
    else:
        node = (rng.choice(OPERATORS),
                *(grown(rng, count, functions, depth - 1, sizes)
                  for _ in range(2)))

    return node


def changed_at_random(
    node: Node, rng: random.Random, count: int, functions: Sequence[str],
    sizes: Sequence[float]
) -> Node:
    """
    無作為に選んだ 1 か所を変える関数

    Parameters
    ----------
    node: Node
        元の式の木
    rng: random.Random
        乱数生成器
    count: int
        列の数
    functions: Sequence[str]
        使う関数
    sizes: Sequence[float]
        列ごとの値の大きさ

    Returns
    ----------
    changed: Node
        変えた式の木
    """
    path, spot = rng.choice(list(spots_of(node)))
    kind = rng.random()

    # 作り直す, 節を消す, 節を足す, 種類を替えるのどれか
    if kind < 0.25:
        new = grown(rng, count, functions, 2, sizes)
    elif kind < 0.45 and not is_leaf(spot):
        new = rng.choice(children_of(spot))
    elif kind < 0.7:
        pair = [spot, grown(rng, count, functions, 0, sizes)]
        rng.shuffle(pair)
        new = (rng.choice(OPERATORS), *pair)
        if functions and rng.random() < 0.35:
            new = (rng.choice(functions), spot)
    elif is_leaf(spot):
        new = grown(rng, count, functions, 0, sizes)
    elif spot[0] in FUNCTIONS:
        new = (rng.choice(functions), spot[1])
    else:
        new = (rng.choice(OPERATORS), *spot[1:])
    changed = replaced(node, path, new)

    return changed


def size_near(value: Any) -> float:
    """
    値の大きさの目安を返す関数

    Parameters
    ----------
    value: Any
        数か配列

    Returns
    ----------
    size: float
        2 乗の平均の平方根 (0 か, 計算できない値があれば 1)
    """
    size = float(np.sqrt(np.mean(np.square(value))))
    size = size if size > 0 and math.isfinite(size) else 1.0

    return size


def neighbors_of(
    node: Node, columns: Sequence[np.ndarray], functions: Sequence[str]
) -> Iterator[Node]:
    """
    1 か所だけ変えた式を全て作る関数

    無作為に変えるだけでは, 良い式のすぐ隣にある正しい式を引き当てるまでに
    何万回もかかることがあるので, 良い式の隣は順に全て試す

    Parameters
    ----------
    node: Node
        元の式の木
    columns: Sequence[np.ndarray]
        列ごとの値
    functions: Sequence[str]
        使う関数

    Returns
    ----------
    neighbors: Iterator[Node]
        変えた式の木
    """
    names = [("x", index) for index in range(len(columns))]
    for path, spot in spots_of(node):
        # 足し引きする数は, 横の値と同じ大きさから始める (列の単位が違っても,
        # 数を合わせられるように)
        near = ("c", size_near(values_of(spot, columns)[0]))
        leaves = [*names, ("c", 1.0)]

        # 関数か四則で包むか, 2 乗にした節
        news = [(name, spot) for name in functions]
        for name in OPERATORS:
            others = [*names, near] if name in ("+", "-") else leaves
            news += [(name, spot, leaf) for leaf in others]
            if name in ("-", "/"):
                news += [(name, leaf, spot) for leaf in others]
        news.append(("*", spot, spot))

        # 列, 四則, 関数を替えるか, 節を消した節
        if is_leaf(spot):
            news += [leaf for leaf in leaves if leaf != spot]
        else:
            kinds = functions if spot[0] in FUNCTIONS else OPERATORS
            news += [(name, *spot[1:]) for name in kinds if name != spot[0]]
            news += children_of(spot)
        for new in news:
            yield replaced(node, path, new)


def values_of(
    node: Node, columns: Sequence[np.ndarray], total: int = 0
) -> tuple[Any, Optional[np.ndarray]]:
    """
    式の値と, 式の中の数を動かしたときの値の傾きを計算する関数

    計算できない所は, エラーにせず nan か inf になる. 警告は呼ぶ側で止める

    Parameters
    ----------
    node: Node
        式の木
    columns: Sequence[np.ndarray]
        列ごとの値
    total: int = 0
        式の中の数の個数 (0 なら傾きを計算しない)

    Returns
    ----------
    result: tuple[Any, Optional[np.ndarray]]
        値と, (数の個数, 行の数) に広げられる傾き (動かす数が無ければ None)
    """
    order = iter(range(total))

    def visit(node: Node) -> tuple[Any, Optional[np.ndarray]]:
        """
        1 つの節の値と傾きを計算する関数

        Parameters
        ----------
        node: Node
            節

        Returns
        ----------
        result: tuple[Any, Optional[np.ndarray]]
            値と傾き
        """
        name = node[0]
        if name == "x":
            return columns[node[1]], None
        if name == "c":
            slope = None
            if total:
                slope = np.zeros((total, 1))
                slope[next(order)] = 1.0
            return np.float64(node[1]), slope
        inner, slope = visit(node[1])
        if name in OPERATORS:
            other, tilt = visit(node[2])
            return joined(name, (inner, slope), (other, tilt))
        value, rate = applied(node, inner)
        slope = None if slope is None else slope * rate

        return value, slope

    result = visit(node)

    return result


def joined(name: str, left: tuple, right: tuple) -> tuple:
    """
    四則の値と傾きを計算する関数

    Parameters
    ----------
    name: str
        OPERATORS のどれか
    left: tuple
        左の値と傾き
    right: tuple
        右の値と傾き

    Returns
    ----------
    result: tuple
        値と傾き
    """
    (one, slope), (two, tilt) = left, right
    if name == "+":
        value, rates = one + two, (1.0, 1.0)
    elif name == "-":
        value, rates = one - two, (1.0, -1.0)
    elif name == "*":
        value, rates = one * two, (two, one)
    else:
        value = one / two
        rates = 1.0 / two, -value / two
    parts = [part * rate for part, rate in zip((slope, tilt), rates)
             if part is not None]
    result = value, (sum(parts[1:], parts[0]) if parts else None)

    return result


def applied(node: Node, inner: Any) -> tuple:
    """
    関数か累乗の値と, 中の値を動かしたときの傾きを計算する関数

    Parameters
    ----------
    node: Node
        関数か累乗の節
    inner: Any
        中の値

    Returns
    ----------
    result: tuple
        値と傾き
    """
    name = node[0]
    if name == "sin":
        result = np.sin(inner), np.cos(inner)
    elif name == "cos":
        result = np.cos(inner), -np.sin(inner)
    elif name == "exp":
        value = np.exp(inner)
        result = value, value
    elif name == "log":
        result = np.log(np.abs(inner)), 1.0 / inner
    elif name == "sqrt":
        value = np.sqrt(np.abs(inner))
        result = value, 0.5 * np.sign(inner) / value
    else:
        power = node[2]
        result = inner ** power, power * inner ** (power - 1)

    return result


def upright(node: Node, columns: Sequence[np.ndarray]) -> Optional[Node]:
    """
    平方根と対数の中が負の値になる式を, 正の値になる式に直す関数

    Parameters
    ----------
    node: Node
        探すときの式の木 (平方根と対数の中は絶対値で計算)
    columns: Sequence[np.ndarray]
        列ごとの値

    Returns
    ----------
    fixed: Optional[Node]
        値を変えずに, 絶対値を取らなくても計算できるようにした式の木. 行に
        よって符号が違えば, 1 つの式で書けないので None
    """
    if is_leaf(node):
        return node
    parts = [upright(child, columns) for child in children_of(node)]
    if any(part is None for part in parts):
        return None
    if node[0] in SIGNED:
        inner = np.asarray(values_of(parts[0], columns)[0])
        if (inner < 0).all():
            part = parts[0]
            parts = [("-", part[2], part[1]) if part[0] == "-"
                     else ("*", ("c", -1.0), part)]
        elif (inner < 0).any():
            return None
    fixed = with_children(node, parts)

    return fixed


def is_wave(node: Node) -> bool:
    """
    sin か cos の中に数がある式かを返す関数

    振動の速さは, 始めの値によって違う所に落ち着くので, 同じ形の式を何度か
    試す

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    wave: bool
        当てはまれば True
    """
    wave = any(spot[0] in ("sin", "cos") and numbers_of(spot)
               for _, spot in spots_of(node))

    return wave


def is_finite(value: Any) -> bool:
    """
    全ての値が有限の数かを返す関数

    Parameters
    ----------
    value: Any
        数か配列

    Returns
    ----------
    finite: bool
        nan も inf も無ければ True
    """
    finite = math.isfinite(value) if np.ndim(value) == 0 else bool(
        np.isfinite(value).all()
    )

    return finite
