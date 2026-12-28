# 学習の後に使う値の式が決める平面の形の輪郭を, 中を塗った図と DXF (図面) のファイ
# ルにして実験に残す部分
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import numpy as np
import torch

from ml_found.compose.outlines import Outline

if TYPE_CHECKING:
    from ml_found.compose.figures import Album
    from ml_found.compose.solids import Body

# 図の 1 辺の画素の数と, 形の色
PIXELS, COLOR = 600, (0.35, 0.55, 0.85)


def save_drawing(
    album: "Album", body: "Body", values: np.ndarray, outline: Outline,
    names: tuple[str, str], place: str, told: tuple[str, str]
) -> None:
    """
    取り出した平面の形 1 つを, 中を塗った図と DXF のファイルにして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    body: Body
        形にする式と格子
    values: np.ndarray
        格子の点ごとの値
    outline: Outline
        取り出した輪郭
    names: tuple[str, str]
        使う値の名前と, 見本の名前
    place: str
        何の何件目か (件の無い値なら空)
    told: tuple[str, str]
        図の説明の, 始めと終わりに書く文

    Returns
    ----------
    None
    """
    name, label = names
    notes = drawing_notes(body, values, outline)
    album.save_file(
        label, drawing_of(outline, body.solid),
        f"{told[0]}{notes}図面 (DXF) では、座標の 1 を 1 mm とみなします。"
        f"{told[1]}", kind="image"
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "outline.dxf"
        outline.save_dxf(path)
        album.save_file(
            f"{label}_dxf", path,
            f"{name}{f' ({place})' if place else ''} の DXF (図面) のファイルです"
            f" ({lines_text(outline, body.solid)})。{notes}座標の 1 を 1 mm とみ"
            "なしています。元の値の単位が m だと 1,000 分の 1 の大きさの図面にな"
            "るので、座標か 1 マスの大きさ (cell) を mm に直してください。"
        )


def drawing_notes(
    body: "Body", values: np.ndarray, outline: Outline
) -> str:
    """
    取り出した輪郭を使う前に知っておくことの文を返す関数

    Parameters
    ----------
    body: Body
        形にする式と格子
    values: np.ndarray
        格子の点ごとの値
    outline: Outline
        取り出した輪郭

    Returns
    ----------
    text: str
        文 (無ければ空)
    """
    text = ""
    if body.solid and body.ends_inside(values):
        text = "形が範囲の端まで届いているので、端を直線で閉じました。"
    elif not outline.is_closed():
        text = ("線が範囲の端で切れていて、閉じた形になっていません。= を <= か "
                ">= に替えて中の側を決めると、端も閉じた形になります。")
    if body.solid:
        areas = outline.areas()
        text += split_text(areas[areas > 0], "形", "面積")
    text += body.loss_text(values, outline)

    return text


def split_text(amounts: np.ndarray, part: str, amount: str) -> str:
    """
    いくつに分かれているかと, 一番大きなものの割合の文を返す関数

    Parameters
    ----------
    amounts: np.ndarray
        1 つずつの体積か面積 (大きい順)
    part: str
        1 つを何と呼ぶか
    amount: str
        体積か面積か

    Returns
    ----------
    text: str
        文 (1 つだけなら空)
    """
    if len(amounts) < 2:
        return ""

    # 残りが小さな粒だけのときに, 100% と書いて 1 つに見せない
    share = amounts[0] / amounts.sum()
    said = f"{share:.1%}" if share < 0.9995 else "99.9% 以上"
    text = (f"つながっていない {len(amounts):,} 個の{part}に分かれています (一番"
            f"大きな{part}は、{amount}の {said})。")

    return text


def lines_text(outline: Outline, solid: bool) -> str:
    """
    線の本数と形の大きさの文を返す関数

    Parameters
    ----------
    outline: Outline
        取り出した輪郭
    solid: bool
        中を塗った形か (線だけの式でないか)

    Returns
    ----------
    text: str
        文
    """
    areas, (width, height) = outline.areas(), outline.sizes()
    holes = int((areas < 0).sum())
    text = f"線 {len(outline.lines):,} 本"
    if solid:
        text = "閉じた" + text
        text += f"、うち穴の線 {holes:,} 本" if holes else ""
        text += f"、面積 {areas.sum():.4g}"
    text += f"、線の長さの合計 {outline.length():.4g}、横 {width:.4g}、縦 {height:.4g}"

    return text


def drawing_of(outline: Outline, solid: bool) -> torch.Tensor:
    """
    輪郭を, 中を塗って, 縦横の比を変えずに描いた図を返す関数

    Parameters
    ----------
    outline: Outline
        取り出した輪郭
    solid: bool
        中を塗るか

    Returns
    ----------
    picture: torch.Tensor
        (3, 縦, 横) の 0 から 1 の色
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Curve

    # 穴の線は逆回りなので, 1 つの道にまとめると, 穴の中は塗られない
    curve = Curve.make_compound_path(*(
        Curve(np.concatenate([line.points, line.points[:1]]), closed=True)
        if line.closed else Curve(line.points) for line in outline.lines
    ))
    figure = Figure(figsize=(PIXELS / 100,) * 2, dpi=100,
                    layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    axes.add_patch(PathPatch(
        curve, facecolor=COLOR if solid else "none", edgecolor="black",
        linewidth=1
    ))
    points = np.concatenate([line.points for line in outline.lines])
    lows, highs = points.min(axis=0), points.max(axis=0)
    room = max(highs - lows) * 0.05
    axes.set(xlabel="x", ylabel="y", aspect="equal",
             xlim=(lows[0] - room, highs[0] + room),
             ylim=(lows[1] - room, highs[1] + room))
    axes.grid(alpha=0.3)
    axes.set_axisbelow(True)
    canvas.draw()
    colors = np.asarray(canvas.buffer_rgba())[..., :3].copy()
    picture = torch.from_numpy(colors).permute(2, 0, 1).float() / 255

    return picture
