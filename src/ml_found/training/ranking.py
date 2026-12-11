import math
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def check_k(k: Any) -> int:
    """
    上位から数える品物の数 K を確かめる関数

    Parameters
    ----------
    k: Any
        上位から数える品物の数

    Returns
    ----------
    checked: int
        1 以上の整数の K
    """
    # 真偽値, 整数でない値, 0 以下の値はエラー
    if isinstance(k, bool):
        raise ValueError(f"k は 1 以上の整数にしてください ({k!r})。")
    try:
        checked = operator.index(k)
    except TypeError:
        raise ValueError(f"k は 1 以上の整数にしてください ({k!r})。") from None
    if checked < 1:
        raise ValueError(f"k は 1 以上の整数にしてください ({k!r})。")

    return checked


def to_items(value: Any, name: str, ordered: bool) -> list:
    """
    1 人のユーザーの品物を確かめて Python の値の並びにする関数

    Parameters
    ----------
    value: Any
        リスト, タプル, 1 次元の NumPy の配列かテンソル (順の要らない
        場合は集合も)
    name: str
        エラーメッセージに出す名前
    ordered: bool
        順位の順の並びが要る場合は True (集合はエラー)

    Returns
    ----------
    items: list
        品物の並び (NumPy の配列とテンソルは Python の数に写す)
    """
    # NumPy の配列とテンソルの 1 次元の確認
    if isinstance(value, (np.ndarray, torch.Tensor)):
        if value.ndim != 1:
            raise ValueError(
                f"{name}は 1 次元にしてください ({tuple(value.shape)})。"
            )
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        items = value.tolist()
        return items

    # 文字列と, 順の要る場合の集合はエラー
    allowed = (list, tuple) if ordered else (list, tuple, set, frozenset)
    if isinstance(value, (str, bytes)) or not isinstance(value, allowed):
        kinds = "リストかタプル" if ordered else "集合、リストかタプル"
        raise ValueError(
            f"{name}は{kinds}、1 次元の NumPy の配列かテンソルにしてください "
            f"({type(value).__name__})。"
        )
    items = list(value)

    return items


def user_pairs(top: Any, relevant: Any) -> list[tuple[Any, Any]]:
    """
    ユーザーごとの並べた品物と正解の組を作る関数

    Parameters
    ----------
    top: Any
        ユーザーごとの並べた品物の並びか, ユーザーから並べた品物への辞書
    relevant: Any
        ユーザーごとの正解の品物の並びか, ユーザーから正解の品物への辞書

    Returns
    ----------
    pairs: list[tuple[Any, Any]]
        数える候補のユーザーごとの (並べた品物, 正解) の組. 辞書の場合は
        並べた品物の辞書のユーザーだけで, 正解の無いユーザーは空の正解
    """
    # 辞書どうしの, 並べた品物の辞書のユーザーでの組
    top_map = isinstance(top, Mapping)
    relevant_map = isinstance(relevant, Mapping)
    if top_map and relevant_map:
        pairs = [(items, relevant.get(user, ())) for user, items in
                 top.items()]
        return pairs
    if top_map or relevant_map:
        raise ValueError(
            "並べたアイテムと正解は、両方とも辞書か、両方とも並びにしてください。"
        )

    # 並びどうしの, 同じ位置のユーザーでの組
    for value, name in [(top, "並べたアイテム"), (relevant, "正解")]:
        if isinstance(value, (str, bytes)) or not isinstance(
            value, (list, tuple)
        ):
            raise ValueError(
                f"{name}はユーザーごとの値のリストかタプル、または辞書に"
                f"してください ({type(value).__name__})。"
            )
    if len(top) != len(relevant):
        raise ValueError(
            f"並べたアイテムと正解のユーザーの数が違います ({len(top)} と "
            f"{len(relevant)})。"
        )
    pairs = list(zip(top, relevant))

    return pairs


def item_set(items: list) -> set:
    """
    品物の並びを集合にする関数

    Parameters
    ----------
    items: list
        品物の並び

    Returns
    ----------
    unique: set
        品物の集合
    """
    # 集合にできない品物 (リストなど) はエラー
    try:
        unique = set(items)
    except TypeError as error:
        raise ValueError(
            f"アイテムは番号や名前のような値にしてください ({error})。"
        ) from None

    return unique


def check_repeated(ranked: list, k: int) -> None:
    """
    上位 K 件の中に同じ品物が 2 度無いことを確かめる関数

    Parameters
    ----------
    ranked: list
        1 人のユーザーの上位 K 件の品物
    k: int
        上位から数える品物の数

    Returns
    ----------
    None
    """
    # 集合にできるかの確認と, 前の順位と同じ品物のエラー
    item_set(ranked)
    earlier = set()
    for item in ranked:
        if item in earlier:
            raise ValueError(
                f"上位 {k} 件の中に同じアイテムが 2 度あります ({item!r})。"
            )
        earlier.add(item)


def user_hits(
    top: Any, relevant: Any, k: int
) -> list[tuple[list[int], int]]:
    """
    数えるユーザーごとに, 上位 K 件の正解の順位と正解の数を求める関数

    Parameters
    ----------
    top: Any
        ユーザーごとの並べた品物 (順位の順)
    relevant: Any
        ユーザーごとの正解の品物
    k: int
        上位から数える品物の数

    Returns
    ----------
    hits: list[tuple[list[int], int]]
        正解のあるユーザーごとの, 上位 K 件の正解の順位 (1 から) と正解の数
    """
    # K の確認とユーザーごとの組
    k = check_k(k)
    pairs = user_pairs(top, relevant)

    # 正解のあるユーザーごとの, 上位 K 件の正解の順位と正解の数
    hits = []
    for ranked, wanted in pairs:
        ranked = to_items(ranked, "ユーザーごとの並べたアイテム", True)[:k]
        wanted = item_set(to_items(wanted, "ユーザーごとの正解", False))
        check_repeated(ranked, k)
        if not wanted:
            continue
        places = [rank for rank, item in enumerate(ranked, 1)
                  if item in wanted]
        hits.append((places, len(wanted)))

    return hits


def recall_at_k(top: Any, relevant: Any, k: int) -> float:
    """
    推薦の上位 K 件の Recall@K を数える関数

    Parameters
    ----------
    top: Any
        ユーザーごとの並べた品物 (順位の順) の並びか, ユーザーから並べた品物
        への辞書
    relevant: Any
        ユーザーごとの正解の品物の並びか, ユーザーから正解の品物への辞書
        (top と同じ形)
    k: int
        上位から数える品物の数

    Returns
    ----------
    value: float
        上位 K 件に入った正解の数を正解の全数で割った値の, 正解のある
        ユーザーの平均. 数えるユーザーがいない場合は 0
    """
    # ユーザーごとの値の平均
    hits = user_hits(top, relevant, k)
    if not hits:
        return 0.0
    recalls = [len(places) / total for places, total in hits]
    value = float(sum(recalls) / len(recalls))

    return value


def ndcg_at_k(top: Any, relevant: Any, k: int) -> float:
    """
    推薦の上位 K 件の NDCG@K を数える関数

    Parameters
    ----------
    top: Any
        ユーザーごとの並べた品物 (順位の順) の並びか, ユーザーから並べた品物
        への辞書
    relevant: Any
        ユーザーごとの正解の品物の並びか, ユーザーから正解の品物への辞書
        (top と同じ形)
    k: int
        上位から数える品物の数

    Returns
    ----------
    value: float
        上位 K 件の正解の順位 r ごとの 1 / log2(r + 1) の和を, 正解を
        上から min(K, 正解の数) 件並べたときの和で割った値の, 正解の
        あるユーザーの平均. 数えるユーザーがいない場合は 0
    """
    # ユーザーごとの DCG と理想の DCG の比の平均
    k = check_k(k)
    hits = user_hits(top, relevant, k)
    if not hits:
        return 0.0
    gains = []
    for places, total in hits:
        dcg = sum(1.0 / math.log2(rank + 1) for rank in places)
        ideal = sum(1.0 / math.log2(rank + 1)
                    for rank in range(1, min(k, total) + 1))
        gains.append(dcg / ideal)
    value = float(sum(gains) / len(gains))

    return value
