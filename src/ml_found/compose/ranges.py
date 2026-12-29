# 求める値の範囲 (low と high) を読む部分. 全ての要素に使う 1 つの数でも, 要素
# ごとに違う数の並びでも書ける. 並びは, 式の計算と同じように後ろの軸から合わせ
# るので, 24 時間 × 3 つの発電所の値に, 発電所ごとの 3 つの数だけを書ける
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import torch

# 数の範囲か, 要素ごとの範囲の端 (書いていなければ None)
Limit = Union[None, float, torch.Tensor]

# 直す所を, 何か所まで並べて伝えるか
SHOWN_PLACES = 3


def limit_of(item: Mapping, key: str) -> Limit:
    """
    求める値の行から, 下限か上限を読む関数

    Parameters
    ----------
    item: Mapping
        求める値の行 (書き方は確かめたもの)
    key: str
        low か high

    Returns
    ----------
    limit: Limit
        全ての要素に使う数か, 要素ごとの数 (書いていなければ None)
    """
    value = item.get(key)
    if isinstance(value, (list, tuple)):
        return torch.tensor(plain(value))

    return None if value is None else float(value)


def plain(value: Any) -> Any:
    """
    文字として読まれた数 (1e-3 など) も, 数に直した並びを返す関数

    Parameters
    ----------
    value: Any
        数か, 入れ子の並び

    Returns
    ----------
    numbers: Any
        同じ形の数
    """
    if isinstance(value, (list, tuple)):
        return [plain(part) for part in value]

    return float(value)


def shape_of(item: Mapping) -> list[int]:
    """
    求める値の形を返す関数

    Parameters
    ----------
    item: Mapping
        求める値の設定

    Returns
    ----------
    shape: list[int]
        書いた形. [] は 1 つの数で, 書いていなければ 1 個の並び (前に書き出した
        config と, 途中の保存の形を変えないため)
    """
    shape = item.get("shape")
    shape = [1] if shape is None else [int(size) for size in shape]

    return shape


def place_text(name: str, place: Iterable[int]) -> str:
    """
    要素の場所を, 文に入れる形にする関数

    Parameters
    ----------
    name: str
        求める値の名前
    place: Iterable[int]
        軸ごとの番号 (0 から数える)

    Returns
    ----------
    text: str
        式で書くときの場所 (並びの軸が 1 つなら, 何番目かも)
    """
    place = [int(index) for index in place]
    text = f"{name}[{', '.join(map(str, place))}]"
    if len(place) == 1:
        text = f"{place[0] + 1} 番目 ({text})"

    return text


def places_text(places: Sequence[str], count: Optional[int] = None) -> str:
    """
    直す所を並べて, 文に入れる形にする関数

    Parameters
    ----------
    places: Sequence[str]
        直す所
    count: Optional[int] = None
        直す所の数 (書かなければ, places の数). 初めの何か所かだけを渡すときに書く

    Returns
    ----------
    text: str
        初めの SHOWN_PLACES か所と, 残りの数
    """
    count = len(places) if count is None else count
    text = "、".join(places[:SHOWN_PLACES])
    if count > SHOWN_PLACES:
        text += f"、ほか {count - SHOWN_PLACES} か所"

    return text


def shown(value: Any) -> str:
    """
    書いた値を, 文に入れる形にする関数

    Parameters
    ----------
    value: Any
        config に書いた値

    Returns
    ----------
    text: str
        値の文字 (何も書いていなければ「空」)
    """
    text = "空" if value is None else str(value)

    return text


def range_errors(unknowns: Mapping) -> list[str]:
    """
    求める値の範囲の, 形と大きさの間違いを返す関数

    Parameters
    ----------
    unknowns: Mapping
        求める値の行

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in unknowns.items():
        shape, limits = shape_of(item), {}
        ways = f"求める値と同じ形か、最後の軸の {shape[-1]} 個の数" if (
            shape
        ) else "1 つの数"
        for key in ("low", "high"):
            try:
                limit = limit_of(item, key)
                limits[key] = None if limit is None else (
                    torch.as_tensor(limit).expand(shape)
                )
            except (RuntimeError, ValueError):
                errors.append(
                    f"「{name}」の {key} の並びの形が、求める値の形 "
                    f"({' × '.join(map(str, shape)) or '1 つの数'}) に合いませ"
                    f"ん。{ways}で書いてください。"
                )
        if len(limits) == 2:
            errors += order_errors(name, item, limits["low"], limits["high"])

    return errors


def order_errors(
    name: str, item: Mapping, low: Limit, high: Limit
) -> list[str]:
    """
    下限と上限の大小と, 対数の範囲で探すときの書き忘れの間違いを返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の行
    low: Limit
        要素ごとの下限 (書いていなければ None)
    high: Limit
        要素ごとの上限 (書いていなければ None)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    if None not in (item.get("low"), item.get("high")):
        listed = any(isinstance(item[key], (list, tuple))
                     for key in ("low", "high"))
        wrong = (~(low < high)).nonzero().tolist()
        if wrong and not listed:
            errors.append(f"{name} の範囲は、下限を上限より小さくしてください "
                          f"({item['low']} と {item['high']})。")
        elif wrong:
            places = places_text([
                f"{place_text(name, place)} は {float(low[tuple(place)]):g} "
                f"と {float(high[tuple(place)]):g}" for place in wrong
            ])
            errors.append(f"{name} の範囲は、下限を上限より小さくしてください "
                          f"({places})。")

    if item.get("log"):
        if item.get("complex"):
            errors.append(f"{name} は複素数なので、対数の範囲では探せません。"
                          "log を消してください。")
        elif low is None or not bool((low > 0).all()):
            errors.append(f"{name} を対数の範囲で探すには、下限を 0 より"
                          "大きくしてください。")
        elif high is None:
            errors.append(f"{name} を対数の範囲で探すには、上限 (high) も"
                          "書いてください。")

    return errors


def outside_text(name: str, item: Mapping, value: torch.Tensor) -> str:
    """
    始めの値が範囲の外にあるときの文を返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の行
    value: torch.Tensor
        始めの値 (求める値と同じ形)

    Returns
    ----------
    text: str
        直す所の文 (範囲の中なら空)
    """
    parts = torch.view_as_real(value).movedim(-1, 0) if (
        value.is_complex()
    ) else value[None]
    outside = torch.zeros(value.shape, dtype=torch.bool)
    for key, sign in (("low", 1), ("high", -1)):
        limit = limit_of(item, key)
        if limit is not None:
            outside |= (sign * parts < sign * torch.as_tensor(limit)).any(0)
    if not outside.any():
        return ""
    limits = [item.get(key) for key in ("low", "high")]
    listed = any(isinstance(limit, (list, tuple)) for limit in limits)
    if listed:
        where = ""
    elif None in limits:
        where = f" ({limits[0]} 以上) " if limits[1] is None else (
            f" ({limits[1]} 以下) "
        )
    else:
        where = f" ({limits[0]} から {limits[1]}) "
    fix = "始めの値を範囲の中の値に"
    if isinstance(item.get("start"), str) and not (
        listed or item.get("complex")
    ):
        # データから計算した値は, 範囲の端に寄せる関数で囲めば収まる
        call = "min" if limits[0] is None else "max"
        inner = ", ".join(str(limit) for limit in limits
                          if limit is not None)
        fix = (f"始めの値の式を {call if None in limits else 'clip'}(式, "
               f"{inner}) のように囲んで、範囲の中に")
    text = (
        f"「{name}」の始めの値が、書いた範囲{where}の外にあります"
        f"{spots_text(name, outside)}。範囲を広げるか、{fix}してください。"
    )

    return text


def spots_text(name: str, found: torch.Tensor) -> str:
    """
    求める値の一部だけに直す所があるときに, その場所を括弧に入れる関数

    Parameters
    ----------
    name: str
        求める値の名前
    found: torch.Tensor
        要素ごとの, 直す所か (1 つ以上が True)

    Returns
    ----------
    text: str
        例: " (p[3, 0]、p[5, 1])". 全ての要素に当てはまるなら空
    """
    if found.all():
        return ""

    # 100 万件の値でも遅くならないように, 文に出す所だけを取り出す
    spots = found.nonzero()
    places = [place_text(name, place)
              for place in spots[:SHOWN_PLACES].tolist()]
    text = f" ({places_text(places, len(spots))})"

    return text
