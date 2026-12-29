# 学習の間は変わらない値 (数, 表, 式) を, 学習の前に 1 回だけ計算する部分
from typing import Any, Mapping, Optional

import torch

from ml_found.compose.ranges import outside_text, shape_of, spots_text
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.compute import compute, shape_text, tensor_of
from ml_modelcontrol.formula.scope import RowError, Scope
from ml_modelcontrol.formula.syntax import FormulaError, parse_formula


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
