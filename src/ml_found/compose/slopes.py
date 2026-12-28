# いつも 0 になる微分を, 学習の前に見つける部分. d(u(0), x) のように x に依ら
# ない値を x で微分しても, 計算はエラーにならずに 0 のまま進むため. 計算はしな
# いので PyTorch を読まない
#
# 微分が 0 になる値でも, 書いた人の意図と合うかで 2 つに分ける
#
# - 0 として進める: 1 つの数 (決まった数か, 求める値) と, ほかの座標だけで書い
#   た値. 式の形を見れば x に依らないと分かり, 0 が数学として正しい. 文献の
#   d(k, x) * d(u, x) + k * d(u, x, x) を, k を決まった数や, 別の向きだけに変わ
#   る式にして解くときに出てくる
# - 止める: 0 が, 求めたかった傾きではない見込みの高い値
#   - モデルの出力と at: d(u(0), x) は, x = 0 での傾きのつもりで書くことが多
#     い. 入力に無い座標での微分は, 入力の書き忘れと見分けられない
#   - 2 つ以上の数の並び: 格子の上の値のつもりでも, どの x の値かを持たない
#   - 繰り返しの状態: 時刻とともに進む値でも, 時刻の座標とはつながっていない
#   - データの列: x と一緒に変わる測った値でも, 変わり方が分からない. 本当の
#     傾きは 0 ではないので, 0 で進めると違う答えになる
#   - x から計算した値での微分: d(x, r) の r = sqrt(x^2 + y^2) のように, 本当は
#     一緒に変わる座標がある
#   - 微分を 0 にすると学習する値が残らない式: 何も学べない
import ast
from typing import Any, Callable, Iterable, Optional

from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.syntax import DRAWS

# 中の値が 0 なら, 結果も 0 になる関数
ZERO_KEEPERS = ("at", "sum", "mean", "abs")


class Slopes:
    def __init__(
        self, book: Book, places: Iterable[str], unknowns: Iterable[str],
        data: Iterable[str], single: Callable[[ast.AST], bool]
    ):
        # モデル, 途中の量, 繰り返しの定義と, 式の値が 1 つの数かを返す関数を
        # 保存
        self.book = book
        self.single = single

        # ほかの値に依らずに動く座標 (データの列のうち, 微分に使うものも含む)
        # と, ほかのデータの列の名前を保存
        self.columns = frozenset(data)
        self.free = frozenset(places) | (book.slopes & self.columns)
        self.data = self.columns - self.free

        # 学習で変わる名前と, 値の中にあれば止める名前を保存
        self.learned = frozenset([*book.models, *book.outputs, *unknowns])
        self.doubtful = self.data | frozenset([
            *book.models, *book.outputs, *book.owners, *DRAWS, "at"
        ])

        # 名前と構文の節ごとに, 調べた結果の入れ物を用意 (途中の量が何段も重な
        # っても, 同じ行を調べ直さないため)
        self.found: dict = {}
        self.names: dict = {}
        self.plains: dict = {}

    def check(
        self, aims: Iterable[tuple[str, ast.AST]],
        rows: Iterable[tuple[str, ast.AST]]
    ) -> tuple[list[str], list[str]]:
        """
        いつも 0 になる微分を, 止めるものと, 0 として進めるものに分ける関数

        Parameters
        ----------
        aims: Iterable[tuple[str, ast.AST]]
            小さくする式, 満たす式, 測る式の名前と構文木
        rows: Iterable[tuple[str, ast.AST]]
            途中の量と繰り返しの名前と構文木

        Returns
        ----------
        errors: list[str]
            直す所の文 (無ければ空)
        notes: list[str]
            0 として進める所を伝える文 (無ければ空)
        """
        errors, notes, zeros, aims = [], [], {}, list(aims)
        for name, tree in [*aims, *rows]:
            for node in ast.walk(tree):
                still = self.still(node)
                if not still:
                    continue
                if not all(self.harmless(node.args[0], place)
                           for place in still):
                    errors.append(self.error(name, node, still[0]))
                    continue
                zeros[ast.unparse(node)] = node
                notes.append(
                    f"「{name}」の式の {written(node)} は、0 として計算します "
                    f"({written(node.args[0])} は {still[0]} に依らない値です)"
                    f"。{varied(node.args[0], still[0])}"
                )

        # 0 になる微分を除くと, 学習する値が残らない式
        for name, tree in aims:
            node = self.first_zero(tree, zeros)
            if node is None:
                continue
            names = self.rest(tree, zeros, {})
            if names is None or not names & self.learned:
                value, place = node.args[0], self.still(node)[0]
                errors.append(
                    f"「{name}」の式: {written(node)} は 0 です ("
                    f"{written(value)} は {place} に依らない値です)。0 にする"
                    "と式に学習する値が残らないので、学習できません。式を確認し"
                    f"てください。{varied(value, place)}"
                )
        errors, notes = list(dict.fromkeys(errors)), list(dict.fromkeys(notes))

        return errors, notes

    def still(self, node: ast.AST) -> list[str]:
        """
        微分する値が依らない座標を返す関数

        Parameters
        ----------
        node: ast.AST
            構文の節

        Returns
        ----------
        still: list[str]
            座標の名前 (d の節でなければ空)
        """
        if not isinstance(node, ast.Call) or node.func.id != "d":
            return []
        moving = moving_names(node.args[0], self.book, self.found)
        still = [item.id for item in node.args[1:]
                 if isinstance(item, ast.Name) and item.id not in moving]

        return still

    def harmless(self, tree: ast.AST, place: str) -> bool:
        """
        0 として進めてよい微分かを返す関数

        Parameters
        ----------
        tree: ast.AST
            微分する値
        place: str
            値が依らない座標の名前

        Returns
        ----------
        harmless: bool
            1 つの数と, ほかの座標だけで書いた値なら True
        """
        used = self.used(tree)
        derived = place in self.book and bool(used & self.free)
        harmless = not (used & self.doubtful or derived) and self.plain(tree)

        return harmless

    def used(self, tree: ast.AST) -> frozenset:
        """
        式に出てくる値, モデル, 関数の名前を, 途中の量の先まで返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木

        Returns
        ----------
        names: frozenset
            名前
        """
        if tree not in self.names:
            names = {node.id for node in ast.walk(tree)
                     if isinstance(node, ast.Name)}
            self.names[tree] = frozenset(names).union(*(
                self.used(self.book.rows[name]) for name in names
                if name in self.book.rows
            ))

        return self.names[tree]

    def plain(self, tree: ast.AST) -> bool:
        """
        1 つの数と座標だけで書いた値かを返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木

        Returns
        ----------
        plain: bool
            座標を使わない所の値が, どれも 1 つの数なら True
        """
        if tree in self.plains:
            return self.plains[tree]
        if not self.used(tree) & self.free:
            plain = self.single(tree)
        elif isinstance(tree, ast.Name):
            plain = tree.id in self.free or (
                self.plain(self.book.rows[tree.id])
            )
        else:
            plain = all(map(self.plain, parts_of(tree)))
        self.plains[tree] = plain

        return plain

    def rest(self, tree: ast.AST, zeros: dict, kept: dict) -> Any:
        """
        微分を 0 にした後の式に残る名前を返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木
        zeros: dict
            0 として進める微分の, 式の文字から節
        kept: dict
            途中の量の名前から, 調べた結果 (呼ぶたびに書き足す)

        Returns
        ----------
        names: Any
            値に関わる名前の frozenset (値がいつも 0 なら None)
        """
        if isinstance(tree, ast.Name):
            name = tree.id
            if name not in kept:
                row = self.book.rows.get(name)
                kept[name] = self.book.reach(name) if row is None else (
                    self.rest(row, zeros, kept)
                )
            return kept[name]
        if ast.unparse(tree) in zeros:
            return None
        parts = [self.rest(part, zeros, kept) for part in parts_of(tree)]
        lost = [part is None for part in parts]
        if any(lost) and vanishes(tree, lost):
            return None
        called = [tree.func.id] if isinstance(tree, ast.Call) else []
        names = frozenset(called).union(*(
            part for part in parts if part is not None
        ))

        return names

    def first_zero(self, tree: ast.AST, zeros: dict) -> Optional[ast.AST]:
        """
        式の中で最初に見つかる, 0 として進める微分を返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木
        zeros: dict
            0 として進める微分の, 式の文字から節

        Returns
        ----------
        node: Optional[ast.AST]
            微分の節 (途中の量の先にも無ければ None)
        """
        trees = [tree, *(self.book.rows[name] for name in self.used(tree)
                         if name in self.book.rows)]
        node = next((
            zeros[ast.unparse(node)] for tree in trees
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node) in zeros
        ), None)

        return node

    def blind(self, tree: ast.AST, place: str) -> list[str]:
        """
        微分する値の中の, 座標を受け取らないモデルを返す関数

        Parameters
        ----------
        tree: ast.AST
            微分する値
        place: str
            値が依らない座標の名前

        Returns
        ----------
        models: list[str]
            モデルの名前 (u(0) のように, 受け取る座標を決めた値で渡したモデル
            が 1 つでもあれば空)
        """
        used = self.used(tree)
        models = [name for name in self.book.models if name in used or any(
            owner == name for output, owner in self.book.outputs.items()
            if output in used
        )]

        # 入力の名前を決めていないモデルは, 渡した値の座標を見る
        given = {name: set(self.book.models[name]) for name in models}
        for root in [tree, *(self.book.rows[name] for name in used
                             if name in self.book.rows)]:
            for node in ast.walk(root):
                called = node.func.id if isinstance(node, ast.Call) else ""
                if called in given and not self.book.models[called]:
                    given[called].update(*(
                        self.used(item) & self.free for item in node.args
                    ))
        if any(not names or place in names for names in given.values()):
            models = []

        return models

    def sources(self, tree: ast.AST, place: str) -> list[str]:
        """
        微分する値と一緒に変わる, 計算した値の元の座標を返す関数

        Parameters
        ----------
        tree: ast.AST
            微分する値
        place: str
            値が依らない名前 (途中の量のこともある)

        Returns
        ----------
        sources: list[str]
            place を計算した座標の名前 (座標そのものなら空. 微分する値がどの
            座標にも依らないときも空)
        """
        row = self.book.rows.get(place)
        base = frozenset() if row is None else self.free & (
            moving_names(row, self.book, self.found)
        )
        moving = moving_names(tree, self.book, self.found)
        sources = sorted(base) if base & moving else []

        return sources

    def error(self, name: str, node: ast.Call, place: str) -> str:
        """
        いつも 0 になる微分の, 直す所の文を返す関数

        Parameters
        ----------
        name: str
            行の名前
        node: ast.Call
            d の節
        place: str
            値が依らない座標の名前

        Returns
        ----------
        text: str
            画面に出す文
        """
        value, slope = node.args[0], written(node)
        measured = sorted(self.used(value) & self.data)
        blind = " と ".join(self.blind(value, place))
        sources = self.sources(value, place)
        if measured:
            column = measured[0]
            shared = "" if place in self.columns else (
                f"{place} も {column} と同じデータの列にして、"
            )
            text = (
                f"「{name}」の式: {slope} は求められません。{column} はデータ"
                f"の列なので、{place} によってどう変わるかが分かりません。"
                f"{shared}u({place}) = {column} のようにモデルを {column} に合"
                f"わせる式を足し、d(u, {place}) と書いてください。"
            )
        elif sources:
            names = " と ".join(sources)
            text = (
                f"「{name}」の式: {place} は {names} から計算した値なので、"
                f"{slope} は求められません。{names} での微分を使って書いてくだ"
                "さい。"
            )
        elif blind:
            text = (
                f"「{name}」の式: {blind} は {place} を受け取らないので、"
                f"{slope} はいつも 0 です。{place} でも変わる値にするなら、"
                f"{blind} の入力に {place} を足してください。変わらないのが正し"
                "ければ、この項を消してください。"
            )
        else:
            text = (
                f"「{name}」の式: {written(value)} は {place} に依らないので、"
                f"{slope} はいつも 0 です。"
                f"{slope_advice(node, place, self.book)}"
            )

        return text


def written(tree: ast.AST) -> str:
    """
    構文木を, 画面に出す式の文字に戻す関数

    Parameters
    ----------
    tree: ast.AST
        構文木

    Returns
    ----------
    text: str
        式 (べき乗は ^ で書く)
    """
    text = ast.unparse(tree).replace(" ** ", "^")

    return text


def varied(value: ast.AST, place: str) -> str:
    """
    0 として計算した値を, 座標によって変わる値にする書き方を返す関数

    Parameters
    ----------
    value: ast.AST
        微分した値
    place: str
        値が依らない座標の名前

    Returns
    ----------
    text: str
        画面に出す文
    """
    text = written(value)
    if isinstance(value, ast.Name):
        advice = (f"{text} を {place} によって変わる値にしたいときは、{text} を "
                  f"{place} の式かモデルで書いてください。")
    else:
        advice = (f"{place} によって変わる値にしたいときは、{text} の中に "
                  f"{place} の式かモデルを入れてください。")

    return advice


def vanishes(tree: ast.AST, lost: list[bool]) -> bool:
    """
    内側の値の一部が 0 のとき, 節の値も 0 になるかを返す関数

    Parameters
    ----------
    tree: ast.AST
        構文の節
    lost: list[bool]
        parts_of の順に, 内側の値がいつも 0 なら True

    Returns
    ----------
    vanished: bool
        0 になるなら True (exp(0) のように 0 でなくなる関数では False)
    """
    kind = type(tree.op) if isinstance(tree, (ast.BinOp, ast.UnaryOp)) else (
        None
    )
    if kind in (ast.Mult, ast.MatMult):
        vanished = any(lost)
    elif kind in (ast.Div, ast.Pow):
        vanished = lost[0]
    elif kind is None:
        vanished = lost[0] and isinstance(tree, ast.Call) and (
            tree.func.id in ZERO_KEEPERS
        )
    else:
        vanished = all(lost)

    return vanished


def parts_of(tree: ast.AST) -> list[ast.expr]:
    """
    節の値を決める, 1 つ内側の式を返す関数

    Parameters
    ----------
    tree: ast.AST
        構文の節

    Returns
    ----------
    parts: list[ast.expr]
        式 (呼び出しでは括弧の中の値だけ, 添字では選ばれる値だけ)
    """
    if isinstance(tree, ast.Call):
        parts = [*tree.args, *(item.value for item in tree.keywords)]
    elif isinstance(tree, ast.Subscript):
        parts = [tree.value]
    else:
        parts = [part for part in ast.iter_child_nodes(tree)
                 if isinstance(part, ast.expr)]

    return parts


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
        inner = written(value.args[0])
        given = [(item.arg, item.value) for item in value.keywords]
    elif name in book.models:
        names = book.models[name]
        if not names and len(value.args) == 1:
            names, inner = (place,), f"{name}({place})"
        if len(names) == len(value.args):
            given = list(zip(names, value.args))
    fixed = {key: written(item) for key, item in given}
    if place not in fixed:
        return (
            f"{place} から計算した値を微分してください。決めた場所での傾きは、"
            f"at(d(u, {place}), {place}=0) のように書けます。"
        )
    slope = ", ".join([inner, *map(written, node.args[1:])])
    places = ", ".join(f"{key}={text}" for key, text in fixed.items()
                       if key != text)
    text = (f"{place} = {fixed[place]} での傾きは at(d({slope}), {places}) と"
            "書いてください。")

    return text
