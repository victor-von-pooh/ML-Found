# 3 つの軸を持つ配列 (材料の置き方を求めた密度の表や, モデルが出す立体など) から,
# 立体の表面を取り出して残す部分
#
# 値は 1 マスの真ん中のものとみなし, 端のマスは外側の面まで同じ値が続くとみなす.
# 配列の軸は, 並びの順に x, y, z にする
from typing import TYPE_CHECKING

import numpy as np
import torch

from ml_found.compose.solids import Body, save_body, spread_text
from ml_found.compose.surfaces import Surface
from ml_found.compose.uses import FIXED, MOST_CELLS, Found, Use, voxels_of
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.figures import Album

# 細い所のある配列で, 1 マスを分ける数. 1 マスか 2 マスの棒は, 角が丸くなって大き
# く細るので, 間の値を比例で補ってから取り出す
FINER = 3

# 取り出した形の体積と, 条件を満たすマスの体積の合計との差の割合. 分けて取り出し
# 直す差と, 説明に書く差
UNEVEN, TOLD = 0.05, 0.1


class Voxels(Body):
    # 3 つの軸を持つ配列の値から, 立体の表面を取り出す部分
    def __init__(self, use: Use, gaps: np.ndarray):
        # 式の差の値 (条件を満たす側で負) と, 1 マスの大きさを保存. 大きな配列で
        # メモリを使い切らないように, 途中の値も 32 bit で持つ
        self.gaps = np.asarray(gaps, dtype=np.float32)
        self.widths = use.widths or (1, 1, 1)
        super(Voxels, self).__init__(use, self.places(1))

        # 整数どうしを == で比べる式 (分類した番号など) は, 等しいマスの集まりを
        # 中の詰まった立体にする
        whole = bool((self.gaps == np.round(self.gaps)).all())
        self.alike = whole and not self.solid
        self.solid = self.solid or whole
        self.values = self.signed(whole)

    def signed(self, whole: bool) -> np.ndarray:
        """
        条件を満たすマスで必ず負になる値を返す関数

        差が 0 のマスも条件を満たすが, 面を取り出す部分は, 負の値だけを中とみな
        す

        Parameters
        ----------
        whole: bool
            全ての値が整数か

        Returns
        ----------
        values: np.ndarray
            マスごとの値
        """
        gaps = self.gaps
        if self.alike or self.solid and not (gaps < 0).any():
            # 差が 0 か, 0 でないかだけで決まる式では, マスの境目を面にする
            values = np.where(gaps == 0, np.float32(-0.5), np.float32(0.5))
        elif whole:
            values = gaps - 0.5
        elif self.solid:
            values = np.where(gaps == 0, -np.finfo(gaps.dtype).tiny, gaps)
        else:
            values = gaps

        return values

    def is_shaped(self) -> bool:
        """
        形が決まるかを, 面を取り出す前に返す関数

        外側にも 1 マス分を足して取り出すので, 条件を満たすマスと満たさないマス
        の両方があれば, 境目に必ず面ができる

        Parameters
        ----------
        None

        Returns
        ----------
        shaped: bool
            決まるなら True
        """
        inside = self.values < 0
        shaped = bool(inside.any() and not inside.all())

        return shaped

    def places(self, parts: int) -> list[np.ndarray]:
        """
        軸ごとの, 格子の座標を返す関数

        Parameters
        ----------
        parts: int
            1 マスを分ける数

        Returns
        ----------
        axes: list[np.ndarray]
            端の面と, マスの真ん中から次の真ん中までを分けた点の座標
        """
        axes = [
            np.concatenate([[0], np.linspace(
                0.5, size - 0.5, (size - 1) * parts + 1
            ), [size]]) * width
            for size, width in zip(self.gaps.shape, self.widths)
        ]

        return axes

    def grid(self) -> np.ndarray:
        """
        格子の点ごとの値を返す関数

        取り出した形の体積が, 条件を満たすマスの合計と違うときは, 1 マスを分けた
        格子に替える

        Parameters
        ----------
        None

        Returns
        ----------
        values: np.ndarray
            3 つの軸に並ぶ値. 条件を満たす側で負になる
        """
        values = np.pad(self.values, 1, mode="edge")
        fine = max(self.values.shape) * FINER <= MOST_CELLS
        if fine and abs(self.share(self.surface(values)) - 1) > UNEVEN:
            values = self.values
            for axis in range(3):
                values = finer(values, axis)
            values = np.pad(values, 1, mode="edge")
            self.axes = self.places(FINER)

        return values

    def share(self, surface: Surface) -> float:
        """
        取り出した形の体積の, 条件を満たすマスの体積の合計に対する割合を返す関数

        Parameters
        ----------
        surface: Surface
            取り出した面

        Returns
        ----------
        share: float
            割合 (面だけの式と, 条件を満たすマスが無いときは 1)
        """
        size = (self.values < 0).sum() * np.prod(self.widths)
        share = surface.volume() / float(size) if self.solid and size else 1.0

        return share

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
        sizes = self.values.shape
        widths = [f"{width:.4g}" for width in self.widths]
        cell = widths[0] if len({*widths}) == 1 else " x ".join(widths)
        ranges = "、".join(
            f"{letter} が 0 から {size * width:.4g}"
            for letter, size, width in zip("xyz", sizes, self.widths)
        )
        text = (f"配列の 3 つの軸 ({' x '.join(map(str, sizes))}) を、並びの順に "
                f"x、y、z にしました。1 マスの大きさは {cell} なので、{ranges} で"
                "す。")
        if self.alike:
            text += "等しいマスの集まりを、中の詰まった立体にしています。"

        return text

    def loss_text(self, values: np.ndarray, surface: Surface) -> str:
        """
        元の形と違う所があることを伝える文を返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値 (使わない)
        surface: Surface
            取り出した面

        Returns
        ----------
        text: str
            文 (無ければ空)
        """
        share, text = self.share(surface), ""
        if abs(share - 1) > TOLD:
            text = (
                f"幅が 1 マスか 2 マスの"
                f"{'所は細く' if share < 1 else 'すき間は狭く'}なり、体積は条件"
                f"を満たすマスの合計の {share:.0%} です。もっと細かい配列で求める"
                "と、差が小さくなります。"
            )
        broken = int(np.isnan(self.gaps).sum())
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
        spread = spread_text(self.use, self.gaps)
        if not spread:
            text = "どのマスでも値になりませんでした。"
        elif not self.solid:
            text = f"値が等しくなる所がありません ({spread})。"
        elif (self.values < 0).all():
            text = f"全てのマスが条件を満たすので、形が決まりません ({spread})。"
        else:
            text = f"条件を満たすマスがありません ({spread})。"
        if spread:
            text += "比べる数を変えてください。"

        return text


def finer(values: np.ndarray, axis: int) -> np.ndarray:
    """
    隣どうしの値の間を, 比例で補う関数

    Parameters
    ----------
    values: np.ndarray
        マスごとの値
    axis: int
        補う軸

    Returns
    ----------
    joined: np.ndarray
        補った値
    """
    values = np.moveaxis(values, axis, 0)
    first, last = values[:-1], values[1:]

    # 元の値はそのまま使う (隣が値にならないマスでも, 値が消えないように)
    parts = [first, *(first + (last - first) * part / FINER
                      for part in range(1, FINER))]
    joined = np.stack(parts, axis=1).reshape(-1, *values.shape[1:])
    joined = np.moveaxis(np.concatenate([joined, values[-1:]]), 0, axis)

    return joined


def save_voxels(
    album: "Album", found: Found, label: str, count: int
) -> None:
    """
    配列が決める立体を, 件ごとの図と STL のファイルにして残す関数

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
    single = found.kind == FIXED and found.shown[-1].value.ndim == 3
    use, items = album.viewer.uses[found.name], voxels_of(found)[:count]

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
        1 件の, 3 つの軸に並ぶ式の差の値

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
    形が決まる 1 件の立体を取り出し, 図と STL のファイルにして残す関数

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
    save_body(album, body, values, body.surface(values), names, *words)


def place_text(album: "Album", found: Found, index: int) -> str:
    """
    立体が何の何件目かの文を返す関数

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
    text = album.source_text(found._replace(total=0), [found.name],
                             f"{index + 1} 件目") if matched else (
        f"先頭の軸の {index + 1} 番目"
    )

    return text
