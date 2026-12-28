# 立体の格子の値や, 繰り返しの回ごとの画像のように, 1 件の軸が 3 つか 4 つの値を,
# 縦と横の前の軸に沿って選んだ断面に分ける部分. 配列のファイルだけでは, コードを
# 書かずに中を見られないので, 断面を並べた絵も残す
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ml_found.compose.uses import Shown

# 1 段に並べる断面の数の上限と, 1 枚の絵に並べる段の数の目安
SHEETS, ROWS = 8, 8

# 断面にする縦と横の長さの下限と, 1 つずつの絵にするチャンネルの数の上限
SHEET_SIDE, CHANNELS = 8, 4


def is_layered(shape: tuple[int, ...]) -> bool:
    """
    断面の絵にできる形かを返す関数

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件分の値の形

    Returns
    ----------
    layered: bool
        (奥行き, 縦, 横) か, 先頭にチャンネルの軸のある形なら True. 縦か横の短
        い値 (回, 点, 座標 と並ぶ動きの記録など) は, 絵にしても読めない
    """
    layered = len(shape) in (3, 4) and min(shape[-2:]) >= SHEET_SIDE and (
        len(shape) == 3 or shape[0] <= CHANNELS
    )

    return layered


def sheet_places(count: int) -> list[int]:
    """
    並べる断面の番号を, 両端を含めて同じ間隔で選ぶ関数

    Parameters
    ----------
    count: int
        断面の数

    Returns
    ----------
    places: list[int]
        0 から数えた番号 (小さい順. SHEETS 個まで)
    """
    if count <= SHEETS:
        places = list(range(count))
    else:
        places = [round(index * (count - 1) / (SHEETS - 1))
                  for index in range(SHEETS)]

    return places


def sheets_text(count: int, first: int) -> str:
    """
    どの断面をどう並べたかの文を返す関数

    Parameters
    ----------
    count: int
        断面の数
    first: int
        番号を何から数えるか

    Returns
    ----------
    text: str
        文
    """
    places = sheet_places(count)
    numbers = "、".join(str(place + first) for place in places)
    whole = "" if len(places) == count else f" (全部で {count:,} 枚)"
    text = (f"縦と横の前の軸の {numbers} 番目の断面{whole}を、左から並べていま"
            "す。")

    return text


def sheet_rows(
    shown: list["Shown"], first: int
) -> tuple[dict[str, torch.Tensor], int]:
    """
    値を, 件と値とチャンネルごとの断面の並びに分ける関数

    Parameters
    ----------
    shown: list[Shown]
        並べる値 (先頭の軸に件が並び, 1 件の形は同じ)
    first: int
        件とチャンネルの番号を何から数えるか

    Returns
    ----------
    rows: dict[str, torch.Tensor]
        段の名前から, (断面, 1, 縦, 横) の値. 比べやすいように, 同じ件の値を
        続けて並べる
    count: int
        並べた件の数
    """
    # 段が多いと読めないので, 並べる値とチャンネルの多い課題では件を減らす
    shape = shown[-1].value.shape[1:]
    channels = shape[0] if len(shape) == 4 else 1
    count = min(
        *(len(item.value) for item in shown),
        max(1, ROWS // (len(shown) * channels))
    )
    places = sheet_places(shape[-3])
    rows: dict = {}
    for index in range(count):
        for item in shown:
            value, title = item.value[index].cpu(), item.title
            if value.is_complex():
                value, title = value.abs(), f"{title} (大きさ)"
            if count > 1:
                title = f"{index + first} 件目の {title}"
            layers = value.float().reshape(channels, *shape[-3:])
            for channel in range(channels):
                name = f"{title} {channel + first}" if channels > 1 else title
                rows[name] = layers[channel][places][:, None]

    return rows, count
