# 学習の後に使う値のうち, chamfer で比べる点の集まり (作った点群など) を, 点の位置に
# 1 つずつ点を描いた図にして実験に残す部分. 点の順には意味が無いので, 番号を横にし
# た線の図では形が見えない
import ast
from typing import TYPE_CHECKING, Optional

import torch

from ml_found.compose.routes import (
    Route, axis_names, numbers_of, pixels_of, place_text, told_text
)
from ml_found.compose.uses import (
    DATA, FIXED, PLACES, WIDTHS, Found, Part, Shown, Viewer, pieces_of,
    read_formula
)
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.figures import Album

# 1 件が 1 つの点のデータを, 1 つの形とみなして重ねるときの, 点の数の上限
GATHERED_POINTS = 2_000


def save_clouds(
    album: "Album", found: Found, label: str, text: str, count: int
) -> set[str]:
    """
    点の集まりとして比べる値を, 点の位置の図にして残す関数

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
    drawn: set[str]
        図に描いた値の見出し (点の集まりでなければ空)
    """
    viewer = album.viewer
    rivals = None if viewer.uses[found.name].path else (
        rivals_of(viewer, viewer.uses[found.name].formula)
    )
    pieces = pieces_of(found, found.shown[-1].value)
    if rivals is None or not all(map(is_cloud, pieces[:count])):
        return set()
    others = found.shown[:-1] + [
        item for formula in rivals
        for item in rival_values(viewer, found, formula, count)
    ]
    names, drawn = axis_names(album, found), set()
    for index, piece in enumerate(pieces[:count]):
        clouds = [Route(found.name, numbers_of(piece), False)]
        for item in others:
            parts = [item.value] if item.value.ndim == 2 else [*item.value]
            part = parts[index if len(parts) > 1 else 0] if (
                len(parts) in (1, len(pieces))
            ) else None
            if part is not None and is_cloud(part) and (
                part.shape[-1] == piece.shape[-1]
            ):
                clouds.append(Route(item.title, numbers_of(part), False))
        drawn.update(cloud.title for cloud in clouds)
        place = place_text(album, found, index, len(pieces))
        album.save_file(
            f"{label}_cloud" if len(pieces) == 1
            else f"{label}_cloud_{index + 1}",
            pixels_of(clouds, names),
            f"{text}。{f'{place}。' if place else ''}"
            f"{told_text(clouds, names)}", kind="image"
        )

    return drawn


def is_cloud(piece: torch.Tensor) -> bool:
    """
    点の位置の図にできる値かを返す関数

    Parameters
    ----------
    piece: torch.Tensor
        1 件分の値

    Returns
    ----------
    cloud: bool
        実数の (点の数, 2 か 3) なら True
    """
    cloud = (piece.ndim == 2 and piece.shape[-1] in WIDTHS and len(piece) > 1
             and not piece.is_complex())

    return cloud


def rivals_of(viewer: Viewer, formula: Formula) -> Optional[list[Formula]]:
    """
    値を点の集まりとみなすときに, 比べる相手の式を返す関数

    点を並べ替えても値が変わらない chamfer で比べる値だけを, 順番の無い点の集まり
    とみなす. 形だけでは, 時刻の順に並ぶ座標や, 位置でない 3 つの値と見分けられな
    い

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formula: Formula
        使う値の式

    Returns
    ----------
    rivals: Optional[list[Formula]]
        課題の式の中で, chamfer で比べる相手 (使う値を chamfer に渡す式が無けれ
        ば None)
    """
    composition = viewer.composition
    rows = composition.book.rows
    trees = [*(term.formula.tree for term in composition.terms.values()),
             *(item.tree for item in composition.measures.values()),
             *rows.values()]
    own = ast.dump(followed(formula.tree, rows))
    rivals: Optional[dict] = None
    for call in (node for tree in trees for node in ast.walk(tree)):
        if not isinstance(call, ast.Call) or call.func.id != "chamfer":
            continue
        for one, other in (call.args, call.args[::-1]):
            if ast.dump(followed(one, rows)) == own:
                rivals = rivals or {}
                rivals[ast.unparse(other).replace("**", "^")] = None
    models = composition.settings["models"]

    return None if rivals is None else [
        read_formula(text, models) for text in rivals
    ]


def followed(tree: ast.expr, rows: dict[str, ast.expr]) -> ast.expr:
    """
    途中の量の名前だけの式を, その量の式に替える関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    rows: dict[str, ast.expr]
        途中の量の名前から式の構文木

    Returns
    ----------
    tree: ast.expr
        替えた式 (名前だけの式でなければ, 渡した式のまま)
    """
    seen: set[str] = set()
    while isinstance(tree, ast.Name) and tree.id in rows and (
        tree.id not in seen
    ):
        seen.add(tree.id)
        tree = rows[tree.id]

    return tree


def rival_values(
    viewer: Viewer, found: Found, formula: Formula, count: int
) -> list[Shown]:
    """
    比べる相手の値を, 使う値と同じ件で計算する関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    found: Found
        使う値を計算した結果
    formula: Formula
        比べる相手の式
    count: int
        使う値の件の数

    Returns
    ----------
    shown: list[Shown]
        相手の値 1 つ (使う値と一緒に計算したものと, 件ごとに決まらないものは空)
    """
    title = formula.text
    if any(title == item.title for item in found.shown):
        return []
    try:
        part = Part(title, formula, viewer.kind(formula))
        if part.kind == FIXED:
            value = viewer.value(formula, viewer.scope({}, 1)).cpu()
            return [Shown(title, value)]
        if part.kind == PLACES or part.kind == DATA and (
            viewer.data is None or viewer.loose
        ):
            # 1 件が何行かになるデータは, どの行がどの件かを点の図に描けない
            return []
        size = count
        if part.kind == DATA:
            most = GATHERED_POINTS if found.kind == FIXED else count
            size = min(most, viewer.count)
        rows = None if part.kind == DATA else {}
        axis = viewer.item_axis(part, rows, size, False)
        shown = viewer.batched([part], {title: axis}, rows, size)
    except FormulaError:
        # 相手だけを取り出すと件ごとに決まらない式は, 使う値だけを描く
        return []

    return shown
