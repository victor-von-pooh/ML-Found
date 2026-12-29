# 学習の間, 式の値に 1 度も影響しなかった求める値を調べる部分. 学習に使う件に出てこ
# ない種類の係数などは, 始めの乱数のまま結果の表に並び, 求めた値と見分けられない
from typing import TYPE_CHECKING, Mapping

import torch

from ml_found.compose.labels import first_number
from ml_found.compose.parts import Unknowns

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 文に名前か番号を並べる数の上限
SHOWN = 5


def beginning_of(unknowns: Unknowns) -> dict[str, torch.Tensor]:
    """
    学習を始める直前の求める値を写す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前から, 範囲を直した値 (1 つの数と, データの 1 件ごとの値は除く. どちら
        も, 一部だけが動かないことを伝える表にならない)
    """
    values = {
        name: value.detach().clone() for name, value in unknowns.scaled.items()
        if value.ndim and not unknowns.settings[name].get("each")
    }

    return values


def at_ends(
    unknowns: Unknowns, name: str, value: torch.Tensor
) -> torch.Tensor:
    """
    範囲の端にある要素を調べる関数

    端で始めた値は, 端の外へ動こうとしている間も, 端から動かない

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    name: str
        名前
    value: torch.Tensor
        範囲を直した値

    Returns
    ----------
    held: torch.Tensor
        要素ごとに, 端にあれば True (複素数は, 実部か虚部のどちらかが端のとき)
    """
    low, high = unknowns.ends(name, value.device) \
        if name in unknowns.loose() else (-1.0, 1.0)
    held = torch.zeros(value.shape, dtype=torch.bool, device=value.device)
    for part in (value.real, value.imag) if value.is_complex() else (value,):
        if low is not None:
            held |= part <= low
        if high is not None:
            held |= part >= high

    return held


def unmoved_note(
    composer: "Composer", before: Mapping[str, torch.Tensor]
) -> str:
    """
    学習で 1 度も動かなかった求める値を伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    before: Mapping[str, torch.Tensor]
        学習を始める直前の値 (beginning_of の結果)

    Returns
    ----------
    note: str
        文 (無ければ空. 全ての要素が動かなかった値は, 学習が進まなかったなど別の理
        由なので, 伝えない)
    """
    unknowns, parts = composer.model.unknowns, []
    for name, begun in before.items():
        value = unknowns.scaled[name].detach()
        still = (value == begun.to(value.device)) & ~at_ends(
            unknowns, name, value
        )
        if composer.starts is not None:
            # 1 つ目の軸は, 始めの値の違う組
            still = still[int(unknowns.leader)]
        if still.ndim and still.any() and not still.all():
            parts.append(f"{name} の{still_text(unknowns, name, still)}")
    if not parts:
        return ""
    note = (
        f"求める値の {'、'.join(parts)}は、学習の間に式の値を 1 度も変えなかった"
        "ので、始めの値のままです。求めた値としては使えません。学習に使う件に出て"
        "こない種類の値や、式で使わない番号の値で起きます。"
    )
    composer.logger.warning(note)

    return note


def still_text(unknowns: Unknowns, name: str, still: torch.Tensor) -> str:
    """
    1 度も動かなかった要素を, 行か列の名前か, 個数で表す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    name: str
        名前
    still: torch.Tensor
        要素ごとに, 動かなかったら True

    Returns
    ----------
    text: str
        例: 「 鉄、銅 (4 個のうち 2 個) 」「 12 個の値のうち 3 個」
    """
    item, table = unknowns.settings[name], still.reshape(len(still), -1).cpu()
    first = first_number(unknowns.settings)
    for key, marks in (("rows", table), ("columns", table.T)):
        whole = marks.all(dim=1)
        if key == "columns" and item.get(key) is None or not torch.equal(
            marks, whole[:, None].expand_as(marks)
        ):
            continue
        names = item.get(key) or [f"番号 {index + first}"
                                  for index in range(len(whole))]
        found = [str(names[index]) for index in whole.nonzero()[:, 0]]
        more = f" など {len(found):,} 個" if len(found) > SHOWN else ""
        text = f" {'、'.join(found[:SHOWN])}{more} "
        return text
    text = f" {still.numel():,} 個の値のうち {int(still.sum()):,} 個"

    return text
