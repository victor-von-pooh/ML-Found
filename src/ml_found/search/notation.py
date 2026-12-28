# 見つけた式を, 人が書くのと同じ形にそろえて文字にする部分. 式の木を, 係数と
# 累乗の積を足し合わせた形に展開してから, 分子と分母に分けて組み立て直す
import math
from collections.abc import Mapping, Sequence
from functools import reduce
from typing import Any

from ml_found.search.trees import (
    FUNCTIONS, Node, children_of, is_leaf, size_of, with_children
)

# 積. 部品と累乗の組を並べたもの. 部品は, 列の節か, 関数や 1 つの項にならない
# 和の (名前, 中の和の印). 和は, 積から係数の辞書
Product = tuple[tuple[Any, float], ...]
Sum = dict[Product, float]

# 掛け合わせたときに, 0 とみなす係数の割合
TINY = 1e-12

# 式の文字の中で, 先に計算する順. 数字が大きいほど先
RANKS = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


class Unwritable(ValueError):
    # 展開した形では書けない式 (0 で割る所や, 平方根の中が負の数になる所)
    pass


def product_of(powers: Mapping[Any, float]) -> Product:
    """
    部品ごとの累乗から, 並びのそろった積を作る関数

    Parameters
    ----------
    powers: Mapping[Any, float]
        部品から累乗

    Returns
    ----------
    product: Product
        0 乗を除いて並べた積
    """
    product = tuple(sorted(
        ((part, power) for part, power in powers.items() if power), key=repr
    ))

    return product


def without_zeros(total: Mapping[Product, float]) -> Sum:
    """
    打ち消し合って 0 になった項を除く関数

    Parameters
    ----------
    total: Mapping[Product, float]
        和

    Returns
    ----------
    kept: Sum
        残った項

    Raises
    ----------
    Unwritable
        係数が大きすぎて計算できない場合
    """
    if not all(map(math.isfinite, total.values())):
        raise Unwritable("係数が大きすぎて書けません。")
    top = max(map(abs, total.values()), default=0.0)
    kept = {product: value for product, value in total.items()
            if abs(value) > TINY * top}

    return kept


def multiplied(one: Sum, two: Sum) -> Sum:
    """
    2 つの和を掛けて展開する関数

    Parameters
    ----------
    one: Sum
        1 つ目の和
    two: Sum
        2 つ目の和

    Returns
    ----------
    total: Sum
        展開した和
    """
    total: Sum = {}
    for left, first in one.items():
        for right, second in two.items():
            powers = dict(left)
            for part, power in right:
                powers[part] = powers.get(part, 0.0) + power
            product = product_of(powers)
            total[product] = total.get(product, 0.0) + first * second
    total = without_zeros(total)

    return total


def raised(total: Sum, power: float, divides: bool) -> Sum:
    """
    和の逆数か平方根を作る関数

    2 つ以上の項があれば, 全ての項に共通する部品を外に出し, 残りの和を 1 つの
    部品として扱う (a / b + 1 の逆数は b / (a + b) になる)

    Parameters
    ----------
    total: Sum
        和
    power: float
        -1 (逆数) か 0.5 (平方根)
    divides: bool
        残りの和の係数も外に出すか

    Returns
    ----------
    result: Sum
        1 つの項だけの和

    Raises
    ----------
    Unwritable
        0 の逆数か, 負の数の平方根になる場合
    """
    if not total:
        raise Unwritable("0 の逆数は書けません。")
    parts = {part for product in total for part, _ in product}
    shared = {
        part: min(dict(product).get(part, 0.0) for product in total)
        for part in parts
    }
    rest = multiplied(total, {
        product_of({part: -count for part, count in shared.items()}): 1.0
    })

    # 外に出す係数. 残りは, 定数の項か一番複雑な項が正になるようにする
    lead = () if () in rest else max(rest, key=lambda item: (
        sum(abs(count) for _, count in item), repr(item)
    ))
    factor = 1.0
    if len(rest) == 1:
        factor = rest[lead]
    elif divides:
        widest = max(rest, key=lambda item: (len(item), repr(item)))
        factor = abs(rest[widest])
    if len(rest) > 1 and power == -1:
        factor = math.copysign(factor, rest[lead])
    if factor < 0 and power != -1:
        raise Unwritable("負の数の平方根は書けません。")
    powers = {part: count * power for part, count in shared.items()}
    if len(rest) > 1:
        powers["sum", frozen(rest, factor)] = power
    result = {product_of(powers): factor ** power}

    return result


def frozen(total: Sum, factor: float = 1.0) -> tuple:
    """
    和を, 部品の印として使える並びにする関数

    Parameters
    ----------
    total: Sum
        和
    factor: float = 1.0
        全ての係数を割る数

    Returns
    ----------
    key: tuple
        積と係数の並び (同じ和なら同じ並び)
    """
    key = tuple(sorted(((product, float(f"{value / factor:.12g}"))
                        for product, value in total.items()), key=repr))

    return key


def expanded(node: Node, divides: bool) -> Sum:
    """
    式の木を, 積の和に展開する関数

    Parameters
    ----------
    node: Node
        式の木
    divides: bool
        分母と平方根の中の和から, 係数を外に出すか

    Returns
    ----------
    total: Sum
        展開した和 (0 なら空)

    Raises
    ----------
    Unwritable
        展開した形では書けない場合
    """
    name = node[0]
    if name == "x":
        return {((node, 1.0),): 1.0}
    if name == "c":
        return {(): node[1]} if node[1] else {}
    inner = expanded(node[1], divides)
    if name in FUNCTIONS:
        return function_sum(name, inner, divides)
    if name == "^":
        return reduce(multiplied, [inner] * node[2])
    other = expanded(node[2], divides)
    if name == "*":
        total = multiplied(inner, other)
    elif name == "/":
        total = multiplied(inner, raised(other, -1, divides))
    else:
        total = dict(inner)
        sign = 1 if name == "+" else -1
        for product, value in other.items():
            total[product] = total.get(product, 0.0) + sign * value
        total = without_zeros(total)

    return total


def function_sum(name: str, inner: Sum, divides: bool) -> Sum:
    """
    関数の節を, 積の和にする関数

    Parameters
    ----------
    name: str
        FUNCTIONS のどれか
    inner: Sum
        中の和
    divides: bool
        平方根の中の和から, 係数を外に出すか

    Returns
    ----------
    total: Sum
        関数の節を表す和

    Raises
    ----------
    Unwritable
        計算できない値になる場合
    """
    # 中が数だけなら計算した数
    if not set(inner) - {()}:
        try:
            value = getattr(math, name)(inner.get((), 0.0))
        except (ValueError, OverflowError) as error:
            raise Unwritable(f"{name} を計算できません。") from error
        return {(): value} if value else {}
    if name == "sqrt":
        return raised(inner, 0.5, divides)

    # 半周ずれた波は符号を替えた波に, sin(-x) は -sin(x), cos(-x) は cos(x)
    # に統一
    sign = 1.0
    if name in ("sin", "cos"):
        turns = round(inner.get((), 0.0) / math.pi)
        if turns:
            inner = without_zeros({**inner, (): inner[()] - turns * math.pi})
            sign = -1.0 if turns % 2 else 1.0
        if all(value < 0 for key, value in inner.items() if key):
            inner = {product: -value for product, value in inner.items()}
            sign *= -1.0 if name == "sin" else 1.0
    total = {(((name, frozen(inner)), 1.0),): sign}

    return total


def rebuilt(total: Mapping[Product, float]) -> Node:
    """
    積の和を, 式の木に組み立て直す関数

    Parameters
    ----------
    total: Mapping[Product, float]
        和

    Returns
    ----------
    node: Node
        正の項を先に, 複雑な項から順に並べた式の木
    """
    # 引き算から始まらないように, 正の項を先にした順
    terms = sorted(total.items(), key=lambda item: (
        item[1] < 0, -sum(abs(power) for _, power in item[0]), repr(item[0])
    ))
    if not terms:
        return ("c", 0.0)
    node = term_node(*terms[0])
    for product, value in terms[1:]:
        name = "-" if value < 0 else "+"
        node = (name, node, term_node(product, abs(value)))

    return node


def term_node(product: Product, value: float) -> Node:
    """
    係数の付いた積を, 分子と分母に分けた式の木にする関数

    Parameters
    ----------
    product: Product
        積
    value: float
        係数

    Returns
    ----------
    node: Node
        式の木
    """
    # 2 で割り切れない累乗は, 平方根の中にまとめる
    whole = {part: power for part, power in product if power % 1 == 0}
    half = {part: power * 2 for part, power in product if power % 1}
    tops, bottoms = split_powers(whole)
    if half:
        inner = split_powers(half)
        if inner[0]:
            tops.append(("sqrt", quotient(*inner)))
        else:
            bottoms.append(("sqrt", quotient(inner[1], [])))
    if value != 1 or not tops:
        tops.insert(0, ("c", value))
    node = quotient(tops, bottoms)

    return node


def split_powers(powers: Mapping[Any, float]) -> tuple[list, list]:
    """
    部品ごとの累乗を, 分子と分母の節に分ける関数

    Parameters
    ----------
    powers: Mapping[Any, float]
        部品から, 整数の累乗

    Returns
    ----------
    sides: tuple[list, list]
        分子の節と, 分母の節
    """
    sides: tuple[list, list] = [], []
    for part, power in powers.items():
        if part[0] == "x":
            node = part
        else:
            inner = rebuilt(dict(part[1]))
            node = inner if part[0] == "sum" else (part[0], inner)
        count = int(abs(power))
        sides[power < 0].append(node if count == 1 else ("^", node, count))

    return sides


def quotient(tops: Sequence[Node], bottoms: Sequence[Node]) -> Node:
    """
    分子と分母の節を, 1 つの式の木にする関数

    Parameters
    ----------
    tops: Sequence[Node]
        分子に掛ける節 (1 つ以上)
    bottoms: Sequence[Node]
        分母に掛ける節 (無ければ空)

    Returns
    ----------
    node: Node
        式の木
    """
    node = reduce(lambda one, two: ("*", one, two), tops)
    if bottoms:
        node = ("/", node, reduce(lambda one, two: ("*", one, two), bottoms))

    return node


def signed(node: Node) -> Node:
    """
    負の数を足し引きする所を, 正の数の引き算か足し算に書き換える関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    node: Node
        同じ値の式の木
    """
    if is_leaf(node):
        return node
    if node[0] in FUNCTIONS or node[0] == "^":
        return with_children(node, [signed(node[1])])
    name, left, right = node[0], signed(node[1]), signed(node[2])
    if name == "+" and left[0] == "c" and left[1] < 0:
        name, left, right = "-", right, ("c", -left[1])
    elif name in ("+", "-"):
        head = right[1] if right[0] == "*" else right
        if head[0] == "c" and head[1] < 0:
            name = "-" if name == "+" else "+"
            head = ("c", -head[1])
            right = ("*", head, right[2]) if right[0] == "*" else head
    node = name, left, right

    return node


def rebuilt_forms(node: Node) -> list[Node]:
    """
    全体を展開して組み立て直した形を返す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    forms: list[Node]
        係数を外に出さない形と, 出した形 (書けない形は除く)
    """
    forms = []
    for divides in (False, True):
        try:
            forms.append(rebuilt(expanded(node, divides)))
        except (Unwritable, OverflowError, ZeroDivisionError):
            continue

    return forms


def shortest_parts(node: Node) -> Node:
    """
    下の節から順に, その節だけを展開した形の方が短ければ置き換える関数

    全体を展開すると (x - 20) * exp(…) が 2 つの項に分かれて長くなる式でも,
    exp の中の数を 1 つにまとめられる

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    short: Node
        同じ値の式の木 (長さが同じなら展開した形)
    """
    if is_leaf(node):
        return node
    node = with_children(node, [shortest_parts(child)
                                for child in children_of(node)])
    short = min([*rebuilt_forms(node), node], key=size_of)

    return short


def neat_forms(node: Node) -> list[Node]:
    """
    同じ値になる, 読みやすい形の候補を返す関数

    Parameters
    ----------
    node: Node
        探して見つけた式の木

    Returns
    ----------
    forms: list[Node]
        全体を展開した形, 節ごとに短くした形, 元の形
    """
    forms = [*rebuilt_forms(node), signed(shortest_parts(node)),
             signed(node)]

    return forms


def number_text(value: float) -> str:
    """
    数を式に書く文字にする関数

    Parameters
    ----------
    value: float
        数

    Returns
    ----------
    text: str
        元の値に戻る, 最も短い文字 (3.0 は 3)
    """
    text = repr(float(value)).removesuffix(".0")

    return text


def written(
    node: Node, names: Sequence[str], rank: int = 0, first: bool = True
) -> str:
    """
    式の木を文字にする関数

    Parameters
    ----------
    node: Node
        式の木
    names: Sequence[str]
        列の名前
    rank: int = 0
        外側の計算の順 (これより後に計算する式は括弧で囲む)
    first: bool = True
        式か括弧の先頭か (先頭でない負の数は括弧で囲む)

    Returns
    ----------
    text: str
        式 (累乗は ^, 平方根は sqrt)
    """
    name = node[0]
    if name == "x":
        return names[node[1]]
    if name == "c":
        text = number_text(node[1])
        return text if first or node[1] >= 0 else f"({text})"
    if name in FUNCTIONS:
        return f"{name}({written(node[1], names)})"
    level = RANKS[name]
    wrapped = rank > level
    first = first or wrapped
    if name == "^":
        text = f"{written(node[1], names, level + 1, False)}^{node[2]}"
    elif name == "*" and node[1] == ("c", -1.0):
        # -1 を掛けた式は, - だけを付けて書く
        text = f"-{written(node[2], names, level, False)}"
        wrapped = wrapped or not first
    else:
        after = level + (name in ("-", "/"))
        text = (f"{written(node[1], names, level, first)} {name} "
                f"{written(node[2], names, after, False)}")
    text = f"({text})" if wrapped else text

    return text
