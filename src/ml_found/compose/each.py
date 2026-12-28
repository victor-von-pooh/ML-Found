# 件と 1 つずつ対応すると書いた求める値 (each) の, 行の数を補う部分. 学習用の件数は
# 分ける割合で変わるので, 数を書かなくてよいようにする
from typing import Any, Mapping, Optional

from ml_found.compose.checks import rows_of


def fill_rows(
    definition: Mapping, tensors: Optional[Mapping[str, Mapping]],
    given: Optional[Mapping]
) -> tuple[dict, list[str]]:
    """
    件ごとの求める値の形の先頭に, 件の数を足す関数

    Parameters
    ----------
    definition: Mapping
        config の compose
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    given: Optional[Mapping]
        件に依らず毎回渡すデータ

    Returns
    ----------
    result: tuple[dict, list[str]]
        形を補った定義と, 直す所の文 (無ければ空). 補った値の each は, true の代
        わりに件の数にする
    """
    unknowns = dict(definition.get("unknowns") or {})
    names = [name for name, item in unknowns.items()
             if item.get("each") is True]
    if not names:
        return dict(definition), []
    count, reason = row_count(tensors, given)
    if count is None:
        errors = [f"「{name}」の each は、件の数だけ値を求める印です。{reason}"
                  for name in names]
        return dict(definition), errors
    for name in names:
        item = unknowns[name]
        unknowns[name] = {**item, "each": count,
                          "shape": [count, *(item.get("shape") or [])]}
    filled = {**definition, "unknowns": unknowns}

    return filled, []


def row_count(
    tensors: Optional[Mapping[str, Mapping]], given: Optional[Mapping]
) -> tuple[Optional[int], str]:
    """
    件ごとの求める値の, 行の数を返す関数

    Parameters
    ----------
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    given: Optional[Mapping]
        件に依らず毎回渡すデータ

    Returns
    ----------
    result: tuple[Optional[int], str]
        学習用の件数か, 毎回渡す表の行の数. 決められなければ None と, その理由
    """
    way = "each を消して、shape の先頭に件の数を書いてください。"
    if tensors:
        return rows_of(next(iter(tensors["train"].values()))), ""
    counts = {name: rows_of(value) for name, value in (given or {}).items()}
    counts = {name: count for name, count in counts.items() if count}
    if not counts:
        return None, f"データが無いので、件の数が決まりません。{way}"
    if len(set(counts.values())) > 1:
        listed = "、".join(f"{name} は {count:,} 行"
                          for name, count in counts.items())
        return None, (
            f"表によって行の数が違う ({listed}) ので、件の数が決まりません。{way}"
        )

    return next(iter(counts.values())), ""
