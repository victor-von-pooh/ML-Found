# 学習の間は変わらない値 (数, 表, 式) を, 学習の前に 1 回だけ計算する部分
import ast
import copy
from typing import Any, Container, Mapping, Optional

import torch

from ml_found.compose.ranges import outside_text, shape_of, spots_text
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.book import STEP, Book, draws_any
from ml_modelcontrol.formula.compute import compute, shape_text, tensor_of
from ml_modelcontrol.formula.scope import RowError, Scope
from ml_modelcontrol.formula.syntax import (
    CONSTANTS, FormulaError, formula_names, parse_formula
)


def constants_of(
    settings: Mapping[str, Any], given: Optional[Mapping[str, Any]] = None,
    draw: int = 0
) -> dict:
    """
    決まっている値を, 書いた形に合わせて計算する関数

    式の中の乱数は, 実験の種を変えても同じ値にする. 学習のばらつきを見るとき
    に, 解く課題 (観測の雑音や隠した正解) まで変わらないようにするため

    Parameters
    ----------
    settings: Mapping[str, Any]
        名前から, 数, 入れ子のリストの表, 式の文字 (ほかの決まっている値と,
        渡したデータを使える)
    given: Optional[Mapping[str, Any]] = None
        件に依らず毎回渡すデータ
    draw: int = 0
        乱数の番号 (乱数を変えて計算し直すときだけ, 0 でない数)

    Returns
    ----------
    values: dict
        名前から値 (渡したデータも含む)

    Raises
    ----------
    FormulaError
        表の形がそろわないか, 式を計算できない場合
    """
    values = dict(given or {})
    texts = {name: item for name, item in settings.items()
             if isinstance(item, str)}
    values.update({name: table_of(name, item)
                   for name, item in settings.items() if name not in texts})
    scope = Scope(values, Book(rows=texts), generator=generator_of(
        "constant", draw
    ))
    for name in texts:
        try:
            value = scope[name]
        except RowError:
            raise
        except FormulaError as error:
            raise FormulaError(f"「{name}」の式: {error}") from error
        values[name] = value.detach() if isinstance(value, torch.Tensor) else (
            value
        )

    return values


def table_of(name: str, item: Any) -> Any:
    """
    数の表を tensor にする関数

    Parameters
    ----------
    name: str
        値の名前 (エラーの文に使う)
    item: Any
        数か, 入れ子のリスト

    Returns
    ----------
    table: Any
        数はそのまま, リストは tensor (整数だけなら, 番号に使える整数)

    Raises
    ----------
    FormulaError
        行の長さがそろわないか, 数でないものが入っている場合
    """
    if isinstance(item, (int, float, torch.Tensor)):
        return item
    try:
        table = torch.tensor(item)
    except (TypeError, ValueError, RuntimeError):
        table = None
    if table is None or not table.numel():
        raise FormulaError(
            f"「{name}」の表を読めません。数だけを入れ、行の長さをそろえて"
            "ください。例: [[0, 1], [1, 0]]。"
        )

    return table


def settled(
    item: Any, fixed: Mapping[str, Any],
    generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """
    数か, 決まっている値だけを使う式の値を返す関数

    Parameters
    ----------
    item: Any
        数, 表, 式の文字
    fixed: Mapping[str, Any]
        使える値
    generator: Optional[torch.Generator] = None
        式の中の乱数の生成器

    Returns
    ----------
    value: torch.Tensor
        値
    """
    if isinstance(item, str):
        item = compute(parse_formula(item, mixed=True),
                       Scope(fixed, generator=generator))
    value = torch.as_tensor(table_of("値", item)).detach().cpu()

    return value


def begun_rows(
    unknowns: Mapping[str, Mapping], book: Book, fixed: Mapping[str, Any]
) -> dict:
    """
    求める値の始めの値の式が使う途中の量と, 繰り返しで進める値を計算する関数

    始めの値の違う組を何通り作っても, 長い繰り返しの計算は 1 回で済ませる

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        名前から設定
    book: Book
        途中の量と繰り返しの式
    fixed: Mapping[str, Any]
        決まっている値と, 件に依らず毎回渡すデータ

    Returns
    ----------
    values: dict
        始めの値の式に書いた途中の量と状態の名前から, その値

    Raises
    ----------
    FormulaError
        学習の間に変わる値か, 計算のたびに引き直す乱数を使う場合
    """
    wanted, every = [], set()
    for name, item in unknowns.items():
        if not isinstance(item.get("start"), str):
            continue
        for used in formula_names(parse_formula(item["start"], mixed=True)):
            if used not in book.rows and used not in book.owners:
                continue
            reason = moving_reason(used, book, fixed)
            if reason:
                raise FormulaError(f"「{name}」の始めの値: {reason}")
            wanted.append(used)
            every.update(needed_trees(used, book))
    scope = Scope(fixed, kept_book(book, every))
    with torch.no_grad():
        values = {used: scope[used] for used in wanted}

    return values


def needed_trees(name: str, book: Book) -> dict[str, list]:
    """
    途中の量か状態を計算するのに要る名前と, その式を集める関数

    同じ繰り返しで進める状態でも, 計算に使わないものは含めない. 記録を足した道と,
    求める値で進める道が, 同じ回数の 1 つの繰り返しに入ることがあるため

    Parameters
    ----------
    name: str
        途中の量か, 繰り返しの状態の名前
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    trees: dict[str, list]
        名前から, 式の構文木 (途中の量は 1 つ, 状態は始めの値と次の値, 計算しない
        名前とモデルは空)
    """
    trees, waiting = {}, [name]
    while waiting:
        item = waiting.pop()
        if item in trees:
            continue
        loop = book.owners.get(item)
        trees[item] = (
            [book.rows[item]] if item in book.rows
            else [] if loop is None else [loop.starts[item], loop.nexts[item]]
        )
        waiting += [child for tree in trees[item]
                    for child in (*formula_names(tree),
                                  *called_models(tree, book))]

    return trees


def called_models(tree: ast.expr, book: Book) -> list[str]:
    """
    式が関数のように呼ぶモデルの名前を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: list[str]
        モデルの名前
    """
    names = [node.func.id for node in ast.walk(tree)
             if isinstance(node, ast.Call) and node.func.id in book.models]

    return names


def kept_book(book: Book, names: Container[str]) -> Book:
    """
    繰り返しの状態を, 使うものだけに減らした写しを作る関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    names: Container[str]
        残す状態の名前

    Returns
    ----------
    kept: Book
        状態を減らした写し
    """
    kept = copy.copy(book)
    kept.loops, kept.found = {}, {}
    for key, loop in book.loops.items():
        kept.loops[key] = copy.copy(loop)
        kept.loops[key].starts, kept.loops[key].nexts = (
            {state: tree for state, tree in trees.items() if state in names}
            for trees in (loop.starts, loop.nexts)
        )
    kept.owners = {state: loop for loop in kept.loops.values()
                   for state in loop.starts}

    return kept


def moving_reason(name: str, book: Book, fixed: Mapping[str, Any]) -> str:
    """
    途中の量を学習の前に計算できない理由を返す関数

    Parameters
    ----------
    name: str
        途中の量か, 繰り返しの状態の名前
    book: Book
        途中の量と繰り返しの式
    fixed: Mapping[str, Any]
        決まっている値と, 件に依らず毎回渡すデータ

    Returns
    ----------
    reason: str
        使えない理由の文 (計算できるなら空)
    """
    needed = needed_trees(name, book)
    moving = next((item for item in sorted(needed) if not (
        needed[item] or item in fixed or item in CONSTANTS or item == STEP
    )), "")
    reason = ""
    if moving:
        what = f"モデル {moving}" if moving in book.models else moving
        reason = (
            f"{name} の計算には、学習の前に決まらない {what} が要るので、使え"
            "ません。使えるのは、決まっている値と、件に依らず毎回渡すデータと、"
            "それだけから計算する値です。"
        )
    elif STEP in kept_book(book, needed).reach(name):
        reason = (
            f"{name} は、今の回数の {STEP} を使うので、繰り返しの中でだけ計算す"
            "る値です。始めの値には使えません。"
        )
    elif draws_any(tree for trees in needed.values() for tree in trees):
        reason = (
            f"{name} は、計算のたびに引き直す乱数を使うので使えません。乱数を足"
            "すなら、始めの値の式に直接書いてください。"
        )

    return reason


def starts_of(
    unknowns: Mapping[str, Mapping], fixed: Mapping[str, Any], seed: int
) -> dict:
    """
    求める値の始めの値を計算する関数

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        名前から設定
    fixed: Mapping[str, Any]
        使える値
    seed: int
        式の中の乱数の種

    Returns
    ----------
    starts: dict
        始めの値を書いた名前から, 求める値と同じ形の値

    Raises
    ----------
    FormulaError
        形が合わないか, 範囲の外の場合
    """
    generator = generator_of("start", seed)
    starts = {}
    for name, item in unknowns.items():
        if item.get("start") is None:
            continue
        try:
            value = settled(item["start"], fixed, generator)
        except FormulaError as error:
            raise FormulaError(f"「{name}」の始めの値: {error}") from error
        starts[name] = start_of(name, item, value)

    return starts


def start_of(name: str, item: Mapping, value: torch.Tensor) -> torch.Tensor:
    """
    計算した始めの値を, 求める値と同じ形にする関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の設定
    value: torch.Tensor
        計算した値

    Returns
    ----------
    value: torch.Tensor
        求める値と同じ形の値

    Raises
    ----------
    FormulaError
        形が合わないか, 値が欠けているか, 範囲の外の場合 (文に, 直し方を入れる)
    """
    shape = tuple(shape_of(item))
    kind = torch.complex64 if item.get("complex") else (
        torch.get_default_dtype()
    )
    if value.is_complex() and not kind.is_complex:
        raise FormulaError(
            f"「{name}」の始めの値が複素数です。実部だけを使うときは real( ) で"
            "囲み、複素数の値を求めるときは complex: true と書いてください。"
        )
    try:
        value = tensor_of(value).to(kind)
        # [0.5] のような 1 個の並びも, 1 つの数の始めの値として使う
        if not shape and value.numel() == 1:
            value = value.reshape(shape)
        value = value.expand(shape).clone()
    except RuntimeError as error:
        # 表の列 1 つは, 1 行に 1 つの値でも (件数 × 1) で渡る
        fix = "始めの値の最後に [:, 0] を付けて" if (
            shape and tuple(value.shape) == (*shape[:1], 1)
        ) else "始めの値か、求める値の形を直して"
        raise FormulaError(
            f"「{name}」の始めの値の形 ({shape_text(value)}) が、求める値の形 ("
            f"{' × '.join(map(str, shape)) or '1 つの数'}) に合いません。{fix}"
            "、そろえてください。"
        ) from error
    broken = ~value.isfinite()
    if broken.any():
        raise FormulaError(
            f"「{name}」の始めの値が、有限の数になりません"
            f"{spots_text(name, broken)}。入れたデータに値の欠けた行があれば、"
            "埋めるか除いてください。無ければ、0 で割る所や、負の数の log か sqr"
            "t が無いかを確認してください。"
        )
    outside = outside_text(name, item, value)
    if outside:
        raise FormulaError(outside)

    return value
