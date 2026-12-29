# 学習の後に使う値のうち, 道とみなすと書いた点の並び (通った道, 手先の軌跡など) を,
# 1 列目を横, 2 列目を縦にした図にして実験に残す部分. 番号を横にした線の図では,
# 道の形が見えない
from itertools import combinations
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence

import numpy as np
import torch

from ml_found.compose.uses import DATA, DRAWN, Found, pieces_of
from ml_found.utils.plotting import FONTS, usable_fonts
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ml_found.compose.figures import Album

# 図 1 つの 1 辺の画素の数と, 点を 1 つずつ描く点の数の上限
PIXELS, DOTTED = 600, 100

# 順番の無い点の集まりの, 点の数の上限ごとの点の大きさ (多いほど小さくして, 重なっ
# て塗りつぶされないようにする)
SIZES = {100: 8, 1_000: 4, math.inf: 2}

# 線の色と, 説明に書く色の名前. 始めの色を使う値に使う
COLORS = {"tab:blue": "青", "tab:orange": "橙", "tab:green": "緑",
          "tab:red": "赤", "tab:purple": "紫", "tab:brown": "茶",
          "tab:pink": "桃色", "tab:gray": "灰色"}


class Route(NamedTuple):
    # 図に描く点の並び 1 つ. 見出し, (点の数, 列の数) の値, 線でつなぐか. 使う値を
    # 線でつながない図は, 順番の無い点の集まり (clouds.py)
    title: str
    points: np.ndarray
    lined: bool


def save_routes(
    album: "Album", found: Found, label: str, text: str, count: int
) -> None:
    """
    点の並びを, 道の形の図にして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    found: Found
        計算した結果
    label: str
        見本の名前の始め
    text: str
        説明の始めに書く, 使う値の名前と式
    count: int
        図にする件の数

    Returns
    ----------
    None
    """
    pieces = pieces_of(found, found.shown[-1].value)
    names = axis_names(album, found)
    for index, piece in enumerate(pieces[:count]):
        if len(piece) < 2:
            # 行の数が件ごとに違うデータの, 点が 1 つの件
            continue
        routes = routes_at(found, index, piece)
        place = place_text(album, found, index, len(pieces))
        album.save_file(
            f"{label}_path" if len(pieces) == 1
            else f"{label}_path_{index + 1}",
            pixels_of(routes, names),
            f"{text}。{f'{place}。' if place else ''}"
            f"{told_text(routes, names)}", kind="image"
        )


def routes_at(
    found: Found, index: int, piece: torch.Tensor
) -> list[Route]:
    """
    図 1 つに描く点の並びを返す関数

    Parameters
    ----------
    found: Found
        計算した結果
    index: int
        何本目の道か (0 から)
    piece: torch.Tensor
        使う値の, その道の値

    Returns
    ----------
    routes: list[Route]
        使う値と, 列の数が同じ並べる値. 点の数が使う値と違う値 (障害物の位置な
        ど) は, 道とは限らないので線でつながない
    """
    routes = [Route(found.name, numbers_of(piece), True)]
    for item in found.shown[:-1]:
        others = pieces_of(found, item.value)
        if len(others) == 1:
            other = others[0]
        elif index < len(others):
            other = others[index]
        else:
            continue
        if other.ndim == 2 and other.shape[-1] == piece.shape[-1] and (
            not other.is_complex()
        ):
            routes.append(Route(item.title, numbers_of(other),
                                len(other) == len(piece)))

    return routes[:len(COLORS)]


def numbers_of(value: torch.Tensor) -> np.ndarray:
    """
    図に描く数にする関数

    Parameters
    ----------
    value: torch.Tensor
        点の並び

    Returns
    ----------
    numbers: np.ndarray
        倍精度の値
    """
    numbers = value.detach().cpu().double().numpy()

    return numbers


def axis_names(album: "Album", found: Found) -> list[str]:
    """
    図の軸に書く, 列の名前を返す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    found: Found
        計算した結果

    Returns
    ----------
    names: list[str]
        列の名前 (付けていなければ「1 列目」など)
    """
    width = found.shown[-1].value.shape[-1]
    names = album.names_of(found, found.name) or []
    if len(names) != width:
        names = [f"{index + 1} 列目" for index in range(width)]

    return list(map(str, names))


def place_text(album: "Album", found: Found, index: int, total: int) -> str:
    """
    図にした道が, 何の何件目かの文を返す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    found: Found
        計算した結果
    index: int
        何本目の道か (0 から)
    total: int
        道の数

    Returns
    ----------
    text: str
        文 (「。」で閉じない. 件の無い 1 本だけの道なら空)
    """
    titles = [item.title for item in found.shown]
    if found.sizes is not None or found.kind in (DATA, DRAWN):
        return album.source_text(found, titles, 1, index)
    text = album.source_text(found, titles, len(found.shown[-1].value))
    if total > 1:
        text = "。".join(filter(None, [
            text, f"{total:,} 本のうちの {index + 1} 本目です"
        ]))

    return text


def told_text(routes: Sequence[Route], names: Sequence[str]) -> str:
    """
    図の読み方の文を返す関数

    Parameters
    ----------
    routes: Sequence[Route]
        描いた点の並び (始めが使う値)
    names: Sequence[str]
        列の名前

    Returns
    ----------
    text: str
        「。」で閉じた文
    """
    sides = [f"横軸が「{across}」で縦軸が「{up}」"
             for across, up in combinations(names, 2)]
    text = f"{sides[0]}です。" if len(sides) == 1 else (
        f"左から順に、{'、'.join(sides)}の向きです。"
    )
    text += "縦と横の目盛りの幅は同じです。"
    if routes[0].lined:
        text += "丸が始めの点、四角が終わりの点です。"
    if len(routes) > 1:
        text += "、".join(
            f"{color}の{'線' if route.lined else '点'}が「{route.title}」"
            for route, color in zip(routes, COLORS.values())
        ) + "です。"
    lost = sum(int((~np.isfinite(route.points)).any(axis=1).sum())
               for route in routes)
    if lost:
        text += f"値にならない点 ({lost:,} 個) は描いていません。"

    return text


def pixels_of(
    routes: Sequence[Route], names: Sequence[str]
) -> torch.Tensor:
    """
    点の並びを描いた図の, 画素の色を返す関数

    Parameters
    ----------
    routes: Sequence[Route]
        描く点の並び (始めが使う値)
    names: Sequence[str]
        列の名前

    Returns
    ----------
    picture: torch.Tensor
        (3, 縦, 横) の 0 から 1 の色
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    # 日本語の字体が無い PC では, 四角の並ぶ字を書かない (見本の説明で読める)
    fonts = usable_fonts()
    known = any(font in fonts for font in FONTS[1:])
    with rc_context({"font.family": fonts or ["sans-serif"]}):
        figure = figure_of(routes, names, known)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
    colors = np.asarray(canvas.buffer_rgba())[..., :3].copy()
    picture = torch.from_numpy(colors).permute(2, 0, 1).float() / 255

    return picture


def written(text: str, known: bool) -> str:
    """
    図に書ける文字だけの名前を返す関数

    Parameters
    ----------
    text: str
        名前
    known: bool
        日本語の字体があるか

    Returns
    ----------
    text: str
        名前 (書けない文字があれば空)
    """
    return text if known or text.isascii() else ""


def figure_of(
    routes: Sequence[Route], names: Sequence[str], known: bool = True
) -> "Figure":
    """
    点の並びを, 縦横の比を変えずに描く関数

    Parameters
    ----------
    routes: Sequence[Route]
        描く点の並び (始めが使う値)
    names: Sequence[str]
        列の名前 (3 つなら, 2 つずつの組を横に並べる)
    known: bool = True
        日本語の字体があるか (無ければ, 英数字だけの名前を書く)

    Returns
    ----------
    figure: Figure
        図

    Raises
    ----------
    FormulaError
        どの点も値にならなかった場合
    """
    from matplotlib.figure import Figure

    # どの向きも同じ幅の正方形の枠にすると, 縦横の比が変わらない
    points = np.concatenate([route.points for route in routes])
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise FormulaError("どの点でも値になりませんでした。")
    lows, highs = points.min(axis=0), points.max(axis=0)
    middle, half = (lows + highs) / 2, (highs - lows).max() * 0.55 or 1.0

    pairs = list(combinations(range(len(names)), 2))
    figure = Figure(figsize=(PIXELS * len(pairs) / 100, PIXELS / 100),
                    dpi=100, layout="constrained")
    for order, (across, up) in enumerate(pairs, 1):
        axes = figure.add_subplot(1, len(pairs), order)
        for route, color in zip(routes, COLORS):
            # 使う値を, 並べる値の上に描く
            style: dict[str, Any] = {
                "color": color, "label": written(route.title, known),
                "zorder": 3 if route is routes[0] else 2
            }
            if not routes[0].lined:
                size = next(size for most, size in SIZES.items()
                            if len(route.points) <= most)
                style.update(linestyle="none", marker=".", markersize=size)
            elif not route.lined:
                style.update(linestyle="none", marker="x")
            elif len(route.points) <= DOTTED:
                style.update(marker=".")
            axes.plot(route.points[:, across], route.points[:, up], **style)

        if routes[0].lined:
            mark_ends(axes, routes[0].points[:, [across, up]], known)
        axes.set(
            xlabel=written(names[across], known),
            ylabel=written(names[up], known), aspect="equal",
            xlim=(middle[across] - half, middle[across] + half),
            ylim=(middle[up] - half, middle[up] + half)
        )
        axes.grid(alpha=0.3)
        if axes.get_legend_handles_labels()[0]:
            axes.legend(loc="best")

    return figure


def mark_ends(axes: "Axes", points: np.ndarray, known: bool) -> None:
    """
    道の始めと終わりの点に印を付ける関数

    Parameters
    ----------
    axes: Axes
        描く枠
    points: np.ndarray
        使う値の, 横と縦の 2 列
    known: bool
        日本語の字体があるか

    Returns
    ----------
    None
    """
    # 同じ点でも両方見えるように, 大きさと塗り方を変える
    color = next(iter(COLORS))
    axes.plot(*points[0], "o", markersize=12, color=color, fillstyle="none",
              markeredgewidth=2, label=written("始め", known), zorder=3)
    axes.plot(*points[-1], "s", markersize=7, color=color,
              label=written("終わり", known), zorder=3)
