# 学習の後に使う値の式が決める立体の表面を, 影を付けた図と STL のファイルにして実
# 験に残す部分
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Sequence, Union

import numpy as np
import torch

from ml_found.compose.drawings import COLOR, save_drawing, split_text
from ml_found.compose.outlines import Outline, outline_of
from ml_found.compose.surfaces import (
    Surface, doubtful_cells, hidden_cells, surface_of
)
from ml_found.compose.uses import DATA, OUTLINE, Use, Viewer
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.figures import Album
    from ml_found.compose.voxels import Voxels

# 1 回に計算する点の数. 格子の全ての点を一度に渡すと, モデルの途中の値でメモリが
# 足りなくなる
CHUNK = 65_536

# 1 マスより細い所を探すときに, 調べるマスの数の上限と, 1 マスの中で軸 1 つに置く
# 点の数
CHECKED, INNER = 4_096, 4

# 番号の式 (分類の結果など) かを調べる点の数と, 比べる隣の点を範囲に対してずらす割
# 合. 格子の点だけだと, x == y のような線の式も, 範囲の書き方によって全て整数になる
PROBES, NUDGE = 4_096, 0.01

# 整数を番号とみなす, 値の幅の上限と, 隣も同じ値になる割合の下限. 桁の大きい値
# (Pa で書いた応力など) も, 小数の桁が足りずに全て整数になるが, 幅は広く, 隣とは違
# う値になる
NARROW, LEAST_KEPT = 64, 0.5

# 図に描く三角形の数の上限と, 超えたときに格子を粗くする倍率, 粗くしても残す軸 1
# つの分け方の数
DRAWN_FACES, STEPS, LEAST_DRAWN = 200_000, (2, 4), 16

# 図の 1 辺の画素の数, 見る向き (見上げる角と回す角), 光の来る向き
PIXELS, ANGLES, LIGHT = 600, (25, -60), (0.3, -0.5, 0.8)


class Body:
    # 立体か平面の形にする式と, 値を計算した格子
    def __init__(self, use: Use, axes: Sequence[np.ndarray]):
        # 使う値の式と, 軸ごとの格子の座標を保存
        self.use = use
        self.axes = axes

        # 平面の形か (立体でないか) と, 中の詰まった形か (式が不等号か) を保存
        self.flat = use.shape is OUTLINE
        self.solid = use.formula.relation != "=="

        # 等しい所を中の詰まった形にするときに, 説明に書く言葉を用意
        self.filling = "中を塗った形" if self.flat else "中の詰まった立体"

    def extracted(self, values: np.ndarray) -> Union[Surface, Outline]:
        """
        格子の点ごとの値から, 残す面か輪郭を取り出す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値. 条件を満たす側で負になる

        Returns
        ----------
        found: Union[Surface, Outline]
            取り出した面か輪郭
        """
        take = outline_of if self.flat else surface_of
        found = take(values, self.axes, self.solid)

        return found

    def is_empty(
        self, values: np.ndarray, found: Union[Surface, Outline]
    ) -> bool:
        """
        形が決まらなかったかを返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値
        found: Union[Surface, Outline]
            取り出した面か輪郭

        Returns
        ----------
        empty: bool
            面も線も無いか, 全ての点が中なら True
        """
        parts = found.lines if self.flat else found.faces
        empty = not len(parts) or self.solid and (values < 0).all()

        return bool(empty)

    def ends_inside(self, values: np.ndarray) -> bool:
        """
        条件を満たす点が, 範囲の端にもあるかを返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値

        Returns
        ----------
        inside: bool
            あれば True
        """
        inside = any(
            (values.take(end, axis=axis) < 0).any()
            for axis in range(values.ndim) for end in (0, -1)
        )

        return inside

    def coarse(self, values: np.ndarray, surface: Surface) -> Surface:
        """
        図に描ける数の三角形になるまで, 格子を粗くして取り出し直す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値
        surface: Surface
            全ての点から取り出した面

        Returns
        ----------
        drawn: Surface
            図に描く面
        """
        drawn = surface
        for step in STEPS:
            if len(drawn.faces) <= DRAWN_FACES:
                break
            lasts = [len(axis) - 1 for axis in self.axes]
            chosen = [
                np.linspace(0, last, max(last // step, min(
                    last, LEAST_DRAWN
                )) + 1).round().astype(int) for last in lasts
            ]
            drawn = surface_of(
                values[np.ix_(*chosen)],
                [axis[places] for axis, places in zip(self.axes, chosen)],
                self.solid
            )

        return drawn


class Field(Body):
    # 座標の式を格子の点で計算し, 立体の表面か平面の形の輪郭を取り出す部分
    def __init__(self, viewer: Viewer, name: str):
        # 使う値を計算するものと, 3 つか 2 つの軸を保存
        self.viewer = viewer
        self.spans = viewer.spans(name)
        use = viewer.uses[name]
        super(Field, self).__init__(use, [
            np.linspace(span.low, span.high, use.cells + 1)
            for span in self.spans
        ])

        # 整数どうしを == で比べる式は, 配列と同じように, 等しい所を中の詰まった
        # 形にする
        self.whole = self.is_whole()
        self.alike = self.whole and not self.solid
        self.solid = self.solid or self.whole

        # 格子の点ごとの, 左と右の差 (grid が計算する)
        self.gaps = np.empty(0, dtype=np.float32)

    def is_whole(self) -> bool:
        """
        左と右の差が, 場所ごとに同じ整数の続く番号になる式かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        whole: bool
            乱数で選んだ点の値が番号なら True
        """
        lows, highs = np.transpose([(axis[0], axis[-1]) for axis in self.axes])
        steps = (highs - lows) * NUDGE
        points = np.random.default_rng(0).uniform(
            lows, highs - steps, (PROBES, len(steps))
        )
        pairs = self.gaps_at(np.concatenate([points, points + steps]))
        pairs = pairs.reshape(2, PROBES)
        first, second = pairs[:, np.isfinite(pairs).all(axis=0)]
        whole = len(first) > 0 and is_numbered(first, first, second)

        return whole

    def measured(self, points: np.ndarray) -> np.ndarray:
        """
        点ごとの, 条件を満たす側で必ず負になる値を計算する関数

        Parameters
        ----------
        points: np.ndarray
            (点の数, 軸の数) の座標

        Returns
        ----------
        values: np.ndarray
            点ごとの値
        """
        values = self.signed(self.gaps_at(points))

        return values

    def signed(self, gaps: np.ndarray) -> np.ndarray:
        """
        左と右の差を, 条件を満たす側で必ず負になる値にする関数

        Parameters
        ----------
        gaps: np.ndarray
            左と右の差

        Returns
        ----------
        values: np.ndarray
            値. 整数になる式では, 番号の差の大きさに依らず, 点と点の真ん中が境
            目になるように, 中と外の 2 つの値だけにする
        """
        values = gaps
        if self.whole:
            inside = gaps == 0 if self.alike else gaps <= 0
            values = np.where(inside, np.float32(-0.5), np.float32(0.5))
            values[np.isnan(gaps)] = np.nan
        elif self.solid:
            # <= と >= は等しい所も満たすので, ちょうど 0 の点も中に入れる
            values = np.where(gaps == 0, -np.finfo(gaps.dtype).tiny, gaps)

        return values

    def gaps_at(self, points: np.ndarray) -> np.ndarray:
        """
        点ごとの式の左と右の差を, 何点かずつ計算する関数

        Parameters
        ----------
        points: np.ndarray
            (点の数, 軸の数) の座標

        Returns
        ----------
        gaps: np.ndarray
            点ごとの差. 条件を満たす側で負か 0 になる
        """
        viewer = self.viewer
        generator = viewer.composition.generator(viewer.split)
        parts = []
        for part in torch.as_tensor(points).split(CHUNK):
            count = len(part)
            value = viewer.value(self.use.formula, viewer.scope(
                self.rows(part), count, generator
            ))
            parts.append(value.reshape(count).float().cpu())
        gaps = torch.cat(parts).numpy()

        return gaps

    def rows(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        点の座標を, 式に渡す名前ごとの値に分ける関数

        Parameters
        ----------
        points: torch.Tensor
            (点の数, 軸の数) の座標

        Returns
        ----------
        rows: dict[str, torch.Tensor]
            名前から値. 形の軸でない座標は範囲の真ん中
        """
        count, rows = len(points), {}
        for name, item in self.viewer.composition.places.items():
            rows[name] = torch.full((count, item["size"]),
                                    (item["low"] + item["high"]) / 2)
        for axis, (name, column, *_) in enumerate(self.spans):
            if name not in rows:
                held = self.viewer.full.tensors[name]
                rows[name] = torch.empty(count, *held.shape[1:])
            rows[name].reshape(count, -1)[:, column] = points[:, axis]

        return rows

    def grid(self) -> np.ndarray:
        """
        格子の点ごとの式の値を計算する関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: np.ndarray
            軸ごとに並ぶ値. 条件を満たす側で負になる
        """
        # 点の座標も, 全ての点の分を一度に作るとメモリを使うので, 分けて作る
        shape = tuple(map(len, self.axes))
        numbers = np.arange(np.prod(shape))
        self.gaps = np.concatenate([
            self.gaps_at(np.stack([
                axis[place] for axis, place
                in zip(self.axes, np.unravel_index(part, shape))
            ], axis=1))
            for part in np.split(numbers, range(CHUNK, len(numbers), CHUNK))
        ]).reshape(shape)
        values = self.signed(self.gaps)

        return values

    def is_lossy(self, values: np.ndarray) -> bool:
        """
        格子の 1 マスより細くて, 取り出せない所があるかを返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値

        Returns
        ----------
        lossy: bool
            角の値の符号がそろっているマスの中で, 符号が替われば True
        """
        cells = hidden_cells(values, self.gaps, CHECKED) if self.whole else (
            doubtful_cells(values)
        )
        chosen = np.random.default_rng(0).permutation(len(cells))[:CHECKED]
        cells = cells[chosen]
        if not len(cells):
            return False
        count = values.ndim
        inner = (np.stack(np.meshgrid(*[np.arange(INNER)] * count), axis=-1)
                 .reshape(-1, count) + 0.5) / INNER
        places = (cells[:, None] + inner).reshape(-1, count)
        points = np.stack([
            np.interp(place, np.arange(len(axis)), axis)
            for place, axis in zip(places.T, self.axes)
        ], axis=1)
        around = np.repeat(values[tuple(cells.T)] < 0, len(inner))
        lossy = bool(((self.measured(points) < 0) != around).any())

        return lossy

    def range_text(self) -> str:
        """
        形を調べた範囲の文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            文. データの名前や列を使う軸には, 図の x, y, z との対応も書く
        """
        names = [span.name for span in self.spans]
        titles = [
            name if names.count(name) == 1 else f"{name} {span.column + 1}"
            for name, span in zip(names, self.spans)
        ]
        ranges = "、".join(
            f"{letter if title == letter else f'{letter} ({title})'} が "
            f"{span.low:.4g} から {span.high:.4g}"
            for letter, title, span in zip("xyz", titles, self.spans)
        )
        text = (f"{ranges} の範囲を、軸 1 つにつき {self.use.cells} に分けて調べ"
                "ました。")
        if self.viewer.kind(self.use.formula) == DATA:
            text += ("範囲は、データの最小から最大に、両側へ 1 割ずつ足したもの"
                     "です。")
        if self.alike:
            text += f"値が等しい所を、{self.filling}にしています。"

        return text

    def loss_text(
        self, values: np.ndarray, found: Union[Surface, Outline]
    ) -> str:
        """
        元の形と違う所があることを伝える文を返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値
        found: Union[Surface, Outline]
            取り出した面か輪郭 (使わない)

        Returns
        ----------
        text: str
            文 (無ければ空)
        """
        text = ""
        if self.is_lossy(values):
            widths = [(span.high - span.low) / self.use.cells
                      for span in self.spans]
            text = (
                f"1 マス (幅 {max(widths):.3g}) より細い所があり、その一部が消え"
                "ています。" + ("分ける数を増やすと残ります。"
                               if self.use.cells < self.use.shape.most
                               else "範囲を狭めると残ります。")
            )
        broken = int(np.isnan(values).sum())
        if broken:
            text += f"値にならない点が {broken:,} 個あり、外とみなしました。"

        return text

    def empty_text(self, values: np.ndarray) -> str:
        """
        範囲の中に表面が無いことを伝える文を返す関数

        Parameters
        ----------
        values: np.ndarray
            格子の点ごとの値

        Returns
        ----------
        text: str
            直す所の文
        """
        spread = spread_text(self.use, self.gaps)
        if not spread:
            text = "どの点でも値になりませんでした。"
        elif not self.solid:
            part = "線" if self.flat else "表面"
            text = (f"この範囲に、{part}がありません ({spread})。{part}の両側で"
                    "正と負に分かれる式にするか、範囲を変えてください。")
        elif (values < 0).all():
            text = (f"範囲の全ての点が条件を満たすので、形が決まりません ("
                    f"{spread})。範囲を広げるか、比べる数を変えてください。")
        else:
            text = (f"この範囲に、条件を満たす点がありません ({spread})。範囲か"
                    "、比べる数を変えてください。")

        return text


def save_solid(album: "Album", name: str, label: str) -> None:
    """
    座標の式が決める立体か平面の形を, 図と STL か DXF のファイルにして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    name: str
        使う値の名前
    label: str
        見本の名前

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        範囲の中に表面も線も無い場合
    """
    body = Field(album.viewer, name)
    values = body.grid()
    found = body.extracted(values)
    if body.is_empty(values, found):
        raise FormulaError(body.empty_text(values))
    save_body(album, body, values, found, (name, label))


def save_body(
    album: "Album", body: Union[Field, "Voxels"], values: np.ndarray,
    found: Union[Surface, Outline], names: tuple[str, str],
    place: str = "", note: str = ""
) -> None:
    """
    取り出した立体か平面の形 1 つを, 図と STL か DXF のファイルにして残す関数

    Parameters
    ----------
    album: Album
        使う値の見本を残していく部分
    body: Union[Field, Voxels]
        形にする式と格子
    values: np.ndarray
        格子の点ごとの値
    found: Union[Surface, Outline]
        取り出した面か輪郭
    names: tuple[str, str]
        使う値の名前と, 見本の名前
    place: str = ""
        何の何件目か (件の無い値なら空)
    note: str = ""
        図の説明に足す文

    Returns
    ----------
    None
    """
    name, label = names
    text = f"{name} ({body.use.formula.text.replace('==', '=')})"
    told = (f"{text}。{f'{place}。' if place else ''}{body.range_text()}", note)
    if body.flat:
        save_drawing(album, body, values, found, names, place, told)
        return
    surface, notes = found, notes_text(body, values, found)
    album.save_file(label, picture_of(body.coarse(values, surface)),
                    f"{told[0]}{notes}{told[1]}", kind="image")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "surface.stl"
        surface.save_stl(path)
        album.save_file(
            f"{label}_stl", path,
            f"{name}{f' ({place})' if place else ''} の STL のファイルです ("
            f"{size_text(surface)})。{notes}座標の数をそのまま書いています。STL "
            "には単位が無く、1 を 1 mm として開くソフトが多いので、開いた後に大"
            "きさを確認してください。"
        )


def is_numbered(
    gaps: np.ndarray, first: np.ndarray, second: np.ndarray
) -> bool:
    """
    比べる値の差が, 場所ごとに決まる番号 (分類の結果など) の差かを返す関数

    Parameters
    ----------
    gaps: np.ndarray
        左と右の差
    first: np.ndarray
        隣どうしを比べる, 選んだ点の差
    second: np.ndarray
        選んだ点の隣の差

    Returns
    ----------
    numbered: bool
        全ての値が整数で, 値の幅が狭いか, 隣も同じ値なら True (値にならない所
        があれば False)
    """
    if not (gaps == np.round(gaps)).all():
        return False

    # 外側を 0 にした応力のように, 1 つの値だけが広く続くこともあるので, 割合は値
    # の種類ごとに求めて平均する
    kinds = np.unique(first, return_inverse=True)[1]
    shares = np.bincount(kinds, first == second) / np.bincount(kinds)
    numbered = bool(np.ptp(gaps) <= NARROW or shares.mean() >= LEAST_KEPT)

    return numbered


def spread_text(use: Use, values: np.ndarray) -> str:
    """
    比べる式の, 左の値から右の値を引いた数の範囲を書いた文を返す関数

    Parameters
    ----------
    use: Use
        使う値の式
    values: np.ndarray
        条件を満たす側で負になる値

    Returns
    ----------
    text: str
        文 (値になる所が無ければ空)
    """
    held = values[np.isfinite(values)]
    if not len(held):
        return ""
    low, high = float(held.min()), float(held.max())
    if use.formula.relation == ">=":
        low, high = -high, -low
    text = f"左から右を引いた値は {low:.3g} から {high:.3g} です"

    return text


def notes_text(
    body: Union[Field, "Voxels"], values: np.ndarray, surface: Surface
) -> str:
    """
    取り出した形を使う前に知っておくことの文を返す関数

    Parameters
    ----------
    body: Union[Field, Voxels]
        立体にする式と格子
    values: np.ndarray
        格子の点ごとの値
    surface: Surface
        取り出した面

    Returns
    ----------
    text: str
        文 (無ければ空)
    """
    text = ""
    if body.solid and body.ends_inside(values):
        text = "形が範囲の端まで届いているので、端を平らな面でふさぎました。"
    elif not surface.is_closed():
        text = ("面が範囲の端で切れていて、閉じた立体になっていません。= を <= か"
                " >= に替えて中の側を決めると、端をふさいだ立体になります。")
    text += piece_text(surface) + body.loss_text(values, surface)

    return text


def piece_text(surface: Surface) -> str:
    """
    いくつの塊に分かれているかと, 中の空洞の数を伝える文を返す関数

    塊どうしは離れているので, 1 つの部品として作れない. 斜め上からの図では, 小さ
    い塊や中の空洞に気付けない

    Parameters
    ----------
    surface: Surface
        取り出した面

    Returns
    ----------
    text: str
        文 (1 つの塊で, 空洞が無ければ空)
    """
    volumes = surface.pieces()
    if not surface.is_closed():
        text = f"面が {len(volumes):,} 枚に分かれています。" if (
            len(volumes) > 1
        ) else ""
        return text
    text = split_text(volumes[volumes > 0], "塊", "体積")
    holes = int((volumes < 0).sum())
    if holes:
        text += f"外からふさがった空洞が、中に {holes:,} 個あります。"

    return text


def size_text(surface: Surface) -> str:
    """
    三角形の数, 体積, 表面積を並べた文を返す関数

    Parameters
    ----------
    surface: Surface
        取り出した面

    Returns
    ----------
    text: str
        文 (閉じていない面では, 体積を書かない)
    """
    volume = f"体積 {surface.volume():.4g}、" if surface.is_closed() else ""
    text = (f"三角形 {len(surface.faces):,} 枚、{volume}表面積 "
            f"{surface.area():.4g}")

    return text


def picture_of(surface: Surface) -> torch.Tensor:
    """
    面に影を付けて斜め上から見た図を描く関数

    Parameters
    ----------
    surface: Surface
        描く面

    Returns
    ----------
    picture: torch.Tensor
        (3, 縦, 横) の 0 から 1 の色
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # 面の向きと光の向きから明るさを決める. 開いた面の裏側は, 見る側を向いた面
    # とみなす
    elevation, turn = np.radians(ANGLES)
    toward = np.array([np.cos(elevation) * np.cos(turn),
                       np.cos(elevation) * np.sin(turn), np.sin(elevation)])
    normals = surface.normals()
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-30)
    normals *= np.where(normals @ toward < 0, -1, 1)[:, None]
    light = np.array(LIGHT) / np.linalg.norm(LIGHT)
    shades = 0.35 + 0.65 * (normals @ light).clip(0, 1)

    # 形の大きさに合わせた枠に, 縦横の比を変えずに描く
    figure = Figure(figsize=(PIXELS / 100,) * 2, dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(projection="3d")
    axes.add_collection3d(Poly3DCollection(
        surface.corners(), facecolors=np.outer(shades, COLOR), linewidths=0,
        antialiaseds=False
    ))
    lows, highs = surface.points.min(axis=0), surface.points.max(axis=0)
    room = max(highs - lows) * 0.05
    axes.set(
        xlabel="x", ylabel="y", zlabel="z", xlim=(lows[0] - room,
                                                   highs[0] + room),
        ylim=(lows[1] - room, highs[1] + room),
        zlim=(lows[2] - room, highs[2] + room)
    )
    axes.set_box_aspect(highs - lows + 2 * room)
    axes.view_init(*ANGLES)
    canvas.draw()
    colors = np.asarray(canvas.buffer_rgba())[..., :3].copy()
    picture = torch.from_numpy(colors).permute(2, 0, 1).float() / 255

    return picture
