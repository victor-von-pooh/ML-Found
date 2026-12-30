# 3 つの軸を持つ配列 (材料の置き方を求めた密度の表や, モデルが出す立体など) から
# 立体の表面を, 縦と横の 2 つの軸を持つ配列から平面の形の輪郭を取り出して残す部分
#
# 値は 1 マスの真ん中のものとみなし, 端のマスは外側の面まで同じ値が続くとみなす.
# 立体では, 配列の軸を並びの順に x, y, z にする. 平面の形は, 画像として見たとき
# と同じ向きになるように, 横を x, 縦を下からの y にする
from typing import TYPE_CHECKING, Union

import numpy as np
import torch

from ml_found.compose.solids import Body, save_body, spread_text
from ml_found.compose.spread import range_text
from ml_found.compose.uses import FIXED, Found, Use, voxels_of
from ml_modelcontrol.formula.syntax import FormulaError
from ml_modelcontrol.shapes import Cells, Outline, Points, Span, Surface

if TYPE_CHECKING:
    from ml_found.compose.figures import Album

# 取り出した形の体積と, 条件を満たすマスの体積の合計との差が, この割合を超えたら,
# 説明に書く
TOLD = 0.1


class Voxels(Body):
    # 3 つか 2 つの軸を持つ配列の値から, 立体の表面か平面の形の輪郭を取り出す部分
    def __init__(self, use: Use, gaps: np.ndarray):
        # 式の差の値 (条件を満たす側で負) から, 形を取り出すものを保存. 1 件の値
        # が座標の範囲全体の図になる式では, 範囲のとおりの座標にする
        self.cells = Points(gaps, use.formula.relation, [
            Span(axis.name, axis.low, axis.high) for axis in use.axes
        ]) if use.axes else Cells(gaps, use.formula.relation, use.widths)
        super(Voxels, self).__init__(use, self.cells.axes)

        # 番号どうしを == で比べる式 (分類の結果など) は, 等しいマスの集まりを中
        # の詰まった立体にする
        self.alike, self.solid = self.cells.alike, self.cells.solid

    def is_shaped(self) -> bool:
        """
        形が決まるかを, 面を取り出す前に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        shaped: bool
            決まるなら True
        """
        shaped = self.cells.is_shaped()

        return shaped

    def grid(self) -> np.ndarray:
        """
        格子の点ごとの値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: np.ndarray
            軸ごとに並ぶ値. 条件を満たす側で負になる
        """
        # 細い所のある配列では, 1 マスを分けた格子に替わる
        values = self.cells.grid()
        self.axes = self.cells.axes

        return values

    def range_text(self) -> str:
        """
        配列の軸と, 1 マスの大きさの文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            文
        """
        if self.use.axes:
            text = range_text(self.use.axes)
            if self.alike:
                text += f"値が等しい所を、{self.filling}にしています。"
            return text
        sizes = self.cells.values.shape
        widths = [f"{width:.4g}" for width in self.cells.widths]
        cell = widths[0] if len({*widths}) == 1 else " x ".join(widths)
        ranges = "、".join(
            f"{letter} が 0 から {size * width:.4g}"
            for letter, size, width in zip("xyz", sizes, self.cells.widths)
        )
        placed = (
            f"配列 (縦 {sizes[1]} x 横 {sizes[0]}) を画像と同じ向きに置き、横を x"
            "、縦を下からの y にしました。"
        ) if self.flat else (
            f"配列の 3 つの軸 ({' x '.join(map(str, sizes))}) を、並びの順に x、"
            "y、z にしました。"
        )
        text = f"{placed}1 マスの大きさは {cell} なので、{ranges} です。"
        if self.alike:
            text += f"等しいマスの集まりを、{self.filling}にしています。"

        return text

    def loss_text(
        self, values: np.ndarray, found: Union[Surface, Outline]
    ) -> str:
        """
        元の形と違う所があることを伝える文を返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値 (使わない)
        found: Union[Surface, Outline]
            取り出した面か輪郭

        Returns
        ----------
        text: str
            文 (無ければ空)
        """
        share, text = self.cells.share(found), ""
        if abs(share - 1) > TOLD:
            thin, narrow = ("所は角が落ち", "すき間は角が埋まり") if self.flat else (
                "所は細くなり", "すき間は狭くなり"
            )
            text = (
                f"幅が 1 マスか 2 マスの{thin if share < 1 else narrow}、"
                f"{'面積' if self.flat else '体積'}は条件を満たすマスの合計の "
                f"{share:.0%} です。"
            ) + (
                "軸 1 つを分ける数を増やすと、差が小さくなります。"
                if self.use.axes else
                "もっと細かい配列で求めると、差が小さくなります。"
            )
        broken = int(np.isnan(self.cells.gaps).sum())
        if broken:
            text += f"値にならないマスが {broken:,} 個あり、外とみなしました。"

        return text

    def empty_text(self) -> str:
        """
        形が決まらないことを伝える文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            直す所の文
        """
        spread = spread_text(self.use, self.cells.gaps)
        if not spread:
            text = "どのマスでも値になりませんでした。"
        elif not self.solid:
            text = f"値が等しくなる所がありません ({spread})。"
        elif (self.cells.values < 0).all():
            text = f"全てのマスが条件を満たすので、形が決まりません ({spread})。"
        else:
            text = f"条件を満たすマスがありません ({spread})。"
        if spread:
            text += "比べる数を変えてください。"

        return text


def save_voxels(
    album: "Album", found: Found, label: str, count: int
) -> None:
    """
    配列が決める立体か平面の形を, 件ごとの図とファイルにして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    found: Found
        計算した結果
    label: str
        見本の名前
    count: int
        残す件の数の上限

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        どの件でも形が決まらない場合
    """
    use = album.viewer.uses[found.name]
    items = voxels_of(found, use.shape)[:count]
    single = found.kind == FIXED and (
        found.shown[-1].value.ndim == use.shape.size
    )

    # 取り出した面を件の数だけ同時に持つとメモリが足りなくなるので, 先に形が決ま
    # るかだけを調べ, 後で 1 件ずつ取り出して残す
    places = ["" if single else place_text(album, found, index)
              for index in range(len(items))]
    missing = [missing_text(use, gaps) for gaps in items]
    if all(missing):
        raise FormulaError(missing[0])

    # 形が決まらなかった件は, 残した始めの図で伝える
    note = "".join(f"{place}は、{text}" for place, text in zip(places, missing)
                   if text)
    for index, (place, text) in enumerate(zip(places, missing)):
        if text:
            continue
        names = found.name, label if single else f"{label}_{index + 1}"
        save_voxel(album, Voxels(use, items[index].cpu().numpy()), names,
                   (place, note))
        note = ""


def missing_text(use: Use, gaps: torch.Tensor) -> str:
    """
    1 件の配列で形が決まらないときに, 理由の文を返す関数

    Parameters
    ----------
    use: Use
        使う値の式
    gaps: torch.Tensor
        1 件の, 軸ごとに並ぶ式の差の値

    Returns
    ----------
    text: str
        文 (形が決まるなら空)
    """
    body = Voxels(use, gaps.cpu().numpy())
    text = "" if body.is_shaped() else body.empty_text()

    return text


def save_voxel(
    album: "Album", body: Voxels, names: tuple[str, str],
    words: tuple[str, str]
) -> None:
    """
    形が決まる 1 件を取り出し, 図と STL か DXF のファイルにして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    body: Voxels
        1 件の配列
    names: tuple[str, str]
        使う値の名前と, 見本の名前
    words: tuple[str, str]
        何の何件目かの文と, 図の説明に足す文

    Returns
    ----------
    None
    """
    values = body.grid()
    save_body(album, body, values, body.extracted(values), names, *words)


def place_text(album: "Album", found: Found, index: int) -> str:
    """
    形が何の何件目かの文を返す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    found: Found
        計算した結果
    index: int
        0 から数えた件の番号

    Returns
    ----------
    text: str
        文
    """
    matched = found.kind != FIXED or found.matched
    text = album.source_text(
        found._replace(total=0), [found.name], 1, index
    ) if matched else (
        f"先頭の軸の {index + 1} 番目" if album.first
        else f"先頭の軸で 0 から数えて {index} 番"
    )

    return text
