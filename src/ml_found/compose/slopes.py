# いつも 0 になる微分を, 学習の前に見つける部分. d(u(0), x) のように x に依ら
# ない値を x で微分しても, 計算はエラーにならずに 0 のまま進むため. 計算はしな
# いので PyTorch を読まない
import ast
from typing import Iterable

from ml_found.compose.book import Book


def slope_errors(
    trees: Iterable[tuple[str, ast.AST]], book: Book
) -> list[str]:
    """
    いつも 0 になる微分を, 直し方と一緒に返す関数

    Parameters
    ----------
    trees: Iterable[tuple[str, ast.AST]]
        行の名前と, その式の構文木
    book: Book
        モデル, 途中の量, 繰り返しの定義

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors, found = [], {}
    for name, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.func.id != "d":
                continue
            moving = moving_names(node.args[0], book, found)
            still = [item.id for item in node.args[1:]
                     if isinstance(item, ast.Name) and item.id not in moving]
            if still:
                errors.append(
                    f"「{name}」の式: {ast.unparse(node)} は {still[0]} に依ら"
                    "ないので、いつも 0 です。"
                    f"{slope_advice(node, still[0], book)}"
                )
    errors = list(dict.fromkeys(errors))

    return errors


def moving_names(tree: ast.AST, book: Book, found: dict) -> frozenset:
    """
    式の値を変える全ての名前を返す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    book: Book
        モデル, 途中の量, 繰り返しの定義
    found: dict
        途中の量などの名前から, 調べた結果 (呼ぶたびに書き足す)

    Returns
    ----------
    names: frozenset
        名前 (at で値を決めた座標は, 元の値に依らないので除く)
    """
    if isinstance(tree, ast.Name):
        if tree.id not in found:
            row = book.rows.get(tree.id)
            found[tree.id] = book.reach(tree.id) if row is None else (
                moving_names(row, book, found) | {tree.id}
            )
        return found[tree.id]
    names, children = frozenset(), list(ast.iter_child_nodes(tree))
    if isinstance(tree, ast.Call):
        children = [*tree.args, *(item.value for item in tree.keywords)]
        if tree.func.id == "at":
            names = moving_names(children.pop(0), book, found) - {
                item.arg for item in tree.keywords
            }
    for child in children:
        names |= moving_names(child, book, found)

    return names


def slope_advice(node: ast.Call, place: str, book: Book) -> str:
    """
    いつも 0 になる微分の, 直し方を返す関数

    Parameters
    ----------
    node: ast.Call
        d の節
    place: str
        値が依らない座標の名前
    book: Book
        モデルの定義

    Returns
    ----------
    text: str
        座標を決めてから微分した式なら, 微分してから座標を決める式. ほかは
        微分する値の選び方
    """
    value = node.args[0]
    name = value.func.id if isinstance(value, ast.Call) else ""
    inner, given = name, []
    if name == "at":
        inner = ast.unparse(value.args[0])
        given = [(item.arg, item.value) for item in value.keywords]
    elif name in book.models:
        names = book.models[name]
        if not names and len(value.args) == 1:
            names, inner = (place,), f"{name}({place})"
        if len(names) == len(value.args):
            given = list(zip(names, value.args))
    fixed = {key: ast.unparse(item) for key, item in given}
    if place not in fixed:
        return (
            f"{place} から計算した値を微分してください。決めた場所での傾きは、"
            f"at(d(u, {place}), {place}=0) のように書けます。"
        )
    slope = ", ".join([inner, *map(ast.unparse, node.args[1:])])
    places = ", ".join(f"{key}={text}" for key, text in fixed.items()
                       if key != text)
    text = (f"{place} = {fixed[place]} での傾きは at(d({slope}), {places}) と"
            "書いてください。")

    return text
