# 求める値の行と列と, 番号が指すものに, 使う人の言葉の名前を付ける部分. 装置の
# 配置や回る順のように求めた値そのものが答えの課題では, 何の値かが分かる表で受け
# 取る
from collections import Counter
import math
from typing import Any, Mapping, Optional

import torch

from ml_found.compose.plan import kind_of

# 行と列の名前を並べる項目と, 番号が指すものの名前を並べる項目
LABELS, NAMES = ("rows", "columns"), "names"

# 答えが 0 から数えた番号になる求める値の種類
NUMBERED = ("order", "choice")

# 行の名前を並べる列の見出し
ROW_TITLE = "名前"


def first_number(unknowns: Mapping[str, Mapping]) -> int:
    """
    結果の表の行と列に付ける, 始めの番号を返す関数

    答えが 0 から数えた番号になる課題で, 表の行を 1 から数えると, 「3」という
    答えを 3 行目と読み違える. その課題では, 表の番号も 0 から数える

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        求める値の行

    Returns
    ----------
    first: int
        順番か番号の求める値があれば 0, 無ければ 1
    """
    first = 0 if any(
        kind_of(item) in NUMBERED for item in unknowns.values()
    ) else 1

    return first


def is_labeled(item: Mapping) -> bool:
    """
    行か列か, 番号が指すものに名前を付けた求める値かを返す関数

    Parameters
    ----------
    item: Mapping
        求める値の設定

    Returns
    ----------
    labeled: bool
        rows, columns, names のどれかを書いていれば True
    """
    labeled = any(item.get(key) is not None for key in (*LABELS, NAMES))

    return labeled


def shape_of(item: Mapping) -> tuple:
    """
    求める値の形を返す関数

    Parameters
    ----------
    item: Mapping
        求める値の設定

    Returns
    ----------
    shape: tuple
        形 (順番は, 並べる数が最後の軸になる)
    """
    if kind_of(item) == "order":
        shape = (*(item.get("shape") or ()), item["order"])
    else:
        shape = tuple(item.get("shape") or (1,))

    return shape


def table_size(item: Mapping) -> Optional[tuple[int, int]]:
    """
    名前の数に合う, 表の行と列の数を返す関数

    形のどこかで軸を 2 つに分け, 前の軸を行, 後ろの軸を列に並べる. 計算を
    そろえるために [1, 5, 2] と書いた値も, 5 行 2 列の表にできる

    Parameters
    ----------
    item: Mapping
        求める値の設定

    Returns
    ----------
    size: Optional[tuple[int, int]]
        行と列の数 (合う分け方が無ければ None)
    """
    shape = shape_of(item)
    wanted = [None if item.get(key) is None else len(item[key])
              for key in LABELS]
    sizes = [(math.prod(shape[:cut]), math.prod(shape[cut:]))
             for cut in range(1, len(shape) + 1)] + [(1, math.prod(shape))]
    size = next((
        size for size in sizes
        if all(want in (None, have) for want, have in zip(wanted, size))
    ), None)

    return size


def label_errors(unknowns: Mapping[str, Mapping]) -> list[str]:
    """
    行と列と, 番号が指すものの名前の, 書き方と数の間違いを返す関数

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        求める値の行

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in unknowns.items():
        if not is_labeled(item):
            continue
        faults = pointed_errors(name, item)
        for key in (*LABELS, NAMES):
            labels = item.get(key)
            if labels is None:
                continue
            if not isinstance(labels, (list, tuple)) or not labels or any(
                isinstance(label, (list, tuple, Mapping)) or label is None
                for label in labels
            ):
                faults.append(
                    f"「{name}」の {key} には、名前を [東, 西] のように並べて"
                    f"書いてください ({labels})。"
                )
                continue
            same = [label for label, count
                    in Counter(map(str, labels)).items() if count > 1]
            if same:
                advice = "見分けられる名前にしてください。" if key != NAMES else (
                    "どちらのことか分からないので、名前が重ならない別の列を使う"
                    "か、「店 1」「店 2」のように番号を付けてください。"
                )
                faults.append(
                    f"「{name}」の {key} に、同じ名前が 2 つ以上あります "
                    f"({'、'.join(same)})。{advice}"
                )
        if not faults and table_size(item) is None:
            shape = shape_of(item)
            sides = [size for size in shape if size > 1] or [1]
            texts = [f"{key} が {len(item[key]):,} 個" for key in LABELS
                     if item.get(key) is not None]
            faults.append(
                f"「{name}」に付けた名前の数が、値の形 "
                f"({' × '.join(map(str, shape))}) に合いません。rows は "
                f"{sides[0]:,} 個、columns は {math.prod(sides[1:]):,} 個に"
                f"してください (今は {'、'.join(texts)})。"
            )
        errors.extend(faults)

    return errors


def pointed_errors(name: str, item: Mapping) -> list[str]:
    """
    番号が指すものの名前を, 書ける求める値かと, 数の間違いを返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の設定

    Returns
    ----------
    errors: list[str]
        直す所の文 (names を書いていないときと, 間違いが無いときは空)
    """
    names, kind = item.get(NAMES), kind_of(item)
    errors = []
    if names is None:
        return errors
    if kind not in NUMBERED:
        errors.append(
            f"「{name}」の names は、順番 (order) か番号 (choice) の求める値"
            "だけに書けます。行の名前は rows に、列の名前は columns に書いて"
            "ください。"
        )
    elif isinstance(names, (list, tuple)) and names and (
        isinstance(item[kind], int) and len(names) != item[kind]
    ):
        # 数が違うと, 番号と名前がずれたまま気付けないことがある (order と
        # choice が整数でない間違いは, 別に伝える)
        errors.append(
            f"「{name}」の names は {len(names):,} 個ですが、{kind} は "
            f"{item[kind]:,} です。番号 0 から順に、{item[kind]:,} 個の名前を"
            "並べてください。"
        )

    return errors


def named_values(item: Mapping, title: str, values: torch.Tensor) -> dict:
    """
    番号の列の横に置く, 番号が指すものの名前の列を返す関数

    Parameters
    ----------
    item: Mapping
        求める値の設定
    title: str
        番号の列の見出し
    values: torch.Tensor
        番号の列 (使う値の式では, 番号も小数で持つ)

    Returns
    ----------
    columns: dict
        見出しから名前の並び (names を書いていなければ空)
    """
    names = item.get(NAMES)
    columns = {} if names is None else {
        f"{title} (名前)": [str(names[round(index)])
                               for index in values.tolist()]
    }

    return columns


def row_title(columns: Mapping[str, Any]) -> str:
    """
    行の名前を並べる列の, ほかの列と重ならない見出しを返す関数

    Parameters
    ----------
    columns: Mapping[str, Any]
        表のほかの列

    Returns
    ----------
    title: str
        見出し
    """
    title = ROW_TITLE
    while title in columns:
        title = f"行の{title}"

    return title


def labeled_columns(
    name: str, item: Mapping, value: torch.Tensor, first: int = 1
) -> dict[str, Any]:
    """
    求めた値を, 名前を付けた列に分ける関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の設定 (rows, columns, names のどれかがある)
    value: torch.Tensor
        求めた値
    first: int = 1
        名前の無い列に付ける, 始めの番号

    Returns
    ----------
    columns: dict[str, Any]
        見出しから, 1 行目からの値. 行の名前があれば先頭の列に置き, 複素数は
        実部と虚部に分ける. 番号の列の横には, 番号が指すものの名前を置く
    """
    rows, count = table_size(item)
    table = value.reshape(rows, count)
    titles = list(map(str, item.get("columns") or (
        [name] if count == 1
        else [f"{name} {index + first}" for index in range(count)]
    )))
    columns: dict[str, Any] = {}
    for index, title in enumerate(titles):
        column = table[:, index]
        if column.is_complex():
            columns[f"{title} (実部)"] = column.real
            columns[f"{title} (虚部)"] = column.imag
        else:
            columns[title] = column
            columns.update(named_values(item, title, column))
    if item.get("rows") is not None:
        columns = {row_title(columns): list(map(str, item["rows"])), **columns}

    return columns
