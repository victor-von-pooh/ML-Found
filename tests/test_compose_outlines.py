"""
学習の後に使う値の式と配列が決める平面の形を, 図と DXF のファイルにして残すテス
ト. 残した DXF を読み直し, 線が閉じているかと, 面積と大きさを正しい値と比べる
"""

import math
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml_found.compose import definition_errors
from ml_found.compose.outlines import Line, Outline, outline_of, thinned
from ml_found.compose.surfaces import hidden_cells
from ml_found.compose.uses import FLAT_CELLS, MOST_FLAT_CELLS
from test_compose import learn
from test_compose_uses import sample, use_names_in

# 格子の座標. -1 から 1 を 200 に分ける
LINE = np.linspace(-1, 1, 201)

# 原点からの距離の式
LENGTH = "sqrt(x^2 + y^2)"

# 分類した番号の式と, 番号が替わる x の値
NUMBER = "argmax(f(x, y), dim=1)"
EDGES = (-0.3, 0.42)


class Drawing(NamedTuple):
    # 読み直した DXF. 線ごとの点の座標と, 閉じているか
    lines: list
    closed: list

    def area(self) -> float:
        """
        線が囲む面積の合計を返す関数 (穴の線は負)

        Parameters
        ----------
        None

        Returns
        ----------
        area: float
            合計
        """
        area = 0.0
        for points in self.lines:
            x, y = points.T
            area += float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2

        return area

    def bounds(self) -> list[float]:
        """
        全ての点の, x と y の最小と最大を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        bounds: list[float]
            x の最小, y の最小, x の最大, y の最大
        """
        points = np.concatenate(self.lines)
        bounds = [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]

        return bounds


class Disc(nn.Module):
    # 座標から, 半径 0.6 の円までの距離 (中で負) を返すモデル
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Disc, self).__init__()

        # 学習する値の無い課題にしないための, 足しても 0 の重みを用意
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        円までの距離を返す関数

        Parameters
        ----------
        x: torch.Tensor
            1 つ目の座標
        y: torch.Tensor
            2 つ目の座標

        Returns
        ----------
        output: torch.Tensor
            距離
        """
        output = torch.sqrt(x ** 2 + y ** 2) - 0.6 + 0 * self.shift

        return output


class Bands(nn.Module):
    # x の 3 つの帯で, 渡した番号の値が一番大きくなるモデル
    def __init__(self, numbers: Sequence[int]):
        # 親クラスのコンストラクタを呼び出す
        super(Bands, self).__init__()

        # 足しても 0 の重みと, 左の帯から並べた番号を用意
        self.shift = nn.Parameter(torch.zeros(1))
        self.numbers = torch.tensor(numbers)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        番号ごとの値を返す関数

        Parameters
        ----------
        x: torch.Tensor
            1 つ目の座標
        y: torch.Tensor
            2 つ目の座標 (使わない)

        Returns
        ----------
        output: torch.Tensor
            (点の数, 3) の値
        """
        band = (x > EDGES[0]).long() + (x > EDGES[1]).long()
        output = torch.eye(3)[self.numbers[band.flatten()]] + 0 * self.shift

        return output


class Masker(nn.Module):
    # 渡した長さの帯が 1 の画像を返すモデル
    def __init__(self, channels: Optional[int] = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Masker, self).__init__()

        # 足しても 0 の重みと, チャンネルの数 (None ならチャンネルの軸が無い)
        self.shift = nn.Parameter(torch.zeros(1))
        self.channels = channels

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        件ごとの画像を返す関数

        Parameters
        ----------
        z: torch.Tensor
            (件の数, 1) の帯の長さ

        Returns
        ----------
        images: torch.Tensor
            (件の数, チャンネルの数, 20, 30) の値
        """
        inside = torch.arange(30) < z.reshape(-1, 1, 1)
        images = inside.expand(-1, 20, -1).float() + 0 * self.shift
        if self.channels:
            images = images[:, None].repeat(1, self.channels, 1, 1)

        return images


def read_dxf(path: Path) -> Drawing:
    """
    DXF の折れ線を読み直す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    drawing: Drawing
        読んだ線
    """
    rows = path.read_text(encoding="ascii").splitlines()
    rows = list(zip(map(int, rows[::2]), rows[1::2]))
    assert rows[-1] == (0, "EOF") and (1, "AC1009") in rows
    lines: list = []
    closed, name = [], ""
    for code, value in rows[rows.index((2, "ENTITIES")):]:
        if code == 0:
            name = value
            lines += [[]] if name == "POLYLINE" else []
        elif name == "POLYLINE" and code == 70:
            closed.append(value == "1")
        elif name == "VERTEX" and code in (10, 20):
            lines[-1].append(float(value))
    drawing = Drawing([np.array(line).reshape(-1, 2) for line in lines],
                      closed)

    return drawing


def shaped(uses: dict, **parts: Any) -> dict:
    """
    平面の形の式を使う値に書いた課題の定義を作る関数

    Parameters
    ----------
    uses: dict
        使う値の名前から式 (式だけなら, 輪郭を取り出す)
    parts: Any
        ほかの項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "places": {"x": [-1, 1], "y": [-1, 1]}, "models": {"f": {}},
        "points": 16, "check_points": 16, "steps": 1,
        "terms": {"差": {"formula": "mean(f(x, y)^2)"}},
        "uses": {
            name: item if isinstance(item, dict)
            else {"formula": item, "outline": True}
            for name, item in uses.items()
        }, **parts
    }

    return definition


def test_lines_around_forms() -> None:
    """
    外側の線は左回り, 穴の線は右回りで閉じ, まっすぐな所の点を間引いても面積が合
    うことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y = np.meshgrid(LINE, LINE, indexing="ij")
    length = np.sqrt(x ** 2 + y ** 2)
    ring = np.maximum(length - 0.8, 0.3 - length)
    corner = np.sqrt((x - 1) ** 2 + (y - 1) ** 2) - 0.2
    outline = outline_of(np.minimum(ring, corner), [LINE, LINE], solid=True)
    assert outline.is_closed()
    assert outline.areas() == pytest.approx([
        math.pi * 0.64, math.pi * 0.01, -math.pi * 0.09
    ], rel=3e-3)
    assert outline.sizes() == pytest.approx([1.8, 1.8], abs=1e-3)
    assert max(len(line.points) for line in outline.lines) < 150

    # まっすぐな辺は, 両端の角だけになる
    box = outline_of(np.maximum(abs(x) - 0.5, abs(y) - 0.25), [LINE, LINE],
                     solid=True)
    line, = box.lines
    assert len(line.points) <= 8
    assert box.areas() == pytest.approx([0.5], rel=1e-3)
    assert box.length() == pytest.approx(3, rel=1e-2)
    half, = outline_of(x, [LINE, LINE], solid=True).lines
    assert sorted(map(tuple, half.points.round(9).tolist())) == [
        (-1, -1), (-1, 1), (0, -1), (0, 1)
    ]


def test_open_lines_and_missing_values() -> None:
    """
    範囲の端で切れる線は開いたままにし, 値にならない点は外とみなすことを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x, y = np.meshgrid(LINE, LINE, indexing="ij")
    outline = outline_of(x - y / 2, [LINE, LINE])
    line, = outline.lines
    assert not outline.is_closed() and len(line.points) == 2
    assert outline.length() == pytest.approx(math.hypot(1, 2), rel=1e-6)
    assert len(outline.areas()) == 0

    values = np.full((6, 6), -1.0)
    values[2, 3], values[5, 5] = math.nan, math.inf
    outline = outline_of(values, [np.arange(6.0)] * 2, solid=True)
    assert outline.areas() == pytest.approx([25 - 0.125, -0.5])


def test_thinning_keeps_the_shape() -> None:
    """
    間引いた線が, 元の点から許すずれより離れないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    turn = np.linspace(0, 6, 4_000)
    points = np.stack([turn * np.cos(turn), turn * np.sin(turn)], axis=1)
    line = thinned(points, 0.01)
    assert not line.closed and len(line.points) < 100
    ends = np.interp(turn, turn[[
        int(np.hypot(*(points - point).T).argmin()) for point in line.points
    ]], np.arange(len(line.points)))
    first = np.floor(ends).astype(int).clip(max=len(line.points) - 2)
    way = line.points[first + 1] - line.points[first]
    away = points - line.points[first]
    gaps = abs(way[:, 0] * away[:, 1] - way[:, 1] * away[:, 0])
    assert (gaps / np.hypot(*way.T)).max() <= 0.01 + 1e-9


def test_small_and_large_numbers_are_written(tmp_path: Path) -> None:
    """
    小さい数と大きい数も, 指数を使わずに 10 桁まで書くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    points = np.array([[0, 1.234567891e-7], [12_345_678.25, 0], [-3.5, 1e6]])
    Outline([Line(points, True)]).save_dxf(tmp_path / "a.dxf")
    assert "e" not in (tmp_path / "a.dxf").read_text().replace("Line", "")
    drawing = read_dxf(tmp_path / "a.dxf")
    assert drawing.lines[0] == pytest.approx(points, rel=1e-9)
    assert drawing.closed == [True]


def test_forms_are_saved(tmp_path: Path) -> None:
    """
    式が決める平面の形が, 図と DXF に残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, shaped({
        "円": "f(x, y) <= 0",
        "輪": f"abs({LENGTH} - 0.5) <= 0.2",
        "外側": "f(x, y) >= 0",
        "線": "f(x, y) == 0",
        "切れた線": {"formula": "x == y / 2", "outline": 16}
    }), {"f": Disc()}, epochs=1)[1]
    assert use_names_in(run_dir) == {
        f"use_{index}{end}" for index in range(1, 6) for end in ("", "_dxf")
    }
    disc = math.pi * 0.36
    areas = [disc, math.pi * 0.4, 4 - disc, disc]
    told = [("閉じた線 1 本、面積 1.131、", ""),
            ("閉じた線 2 本、うち穴の線 1 本、面積 1.257、", ""),
            ("閉じた線 2 本、うち穴の線 1 本、", "端を直線で閉じました"),
            ("(線 1 本、線の長さの合計 3.77、横 1.2、縦 1.2)", ""),
            ("(線 1 本、線の長さの合計 2.236、", "閉じた形になっていません")]
    for index, (words, note) in enumerate(told, 1):
        item, path = sample(run_dir, f"use_{index}_dxf")
        assert item["kind"] == "file" and path.suffix == ".dxf"
        assert words in item["caption"] and note in item["caption"]
        assert "座標の 1 を 1 mm とみなしています" in item["caption"]
        drawn, _ = sample(run_dir, f"use_{index}")
        assert "座標の 1 を 1 mm とみなします" in drawn["caption"]
        drawing = read_dxf(path)
        assert drawing.closed == [index < 5] * (2 if index in (2, 3) else 1)
        if index < 5:
            assert drawing.area() == pytest.approx(areas[index - 1], rel=2e-3)

        item, path = sample(run_dir, f"use_{index}")
        cells = FLAT_CELLS if index < 5 else 16
        assert (f"x が -1 から 1、y が -1 から 1 の範囲を、軸 1 つにつき {cells}"
                " に分けて") in item["caption"]
        assert note in item["caption"]
        # 中を塗るのは, 比べる式だけ
        pixels = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
        blue = (pixels[:, 2] > pixels[:, 0].astype(int) + 60).mean()
        assert (blue > 0.1) == (index < 4)


def test_arrays_keep_their_direction(tmp_path: Path) -> None:
    """
    配列の形は, 画像として見たときと同じ向きで, 1 マスの大きさのとおりになること
    を確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 左上から始まる, 横 6 マス, 縦 4 マスの長方形と, 離れた 1 マス
    form = torch.zeros(20, 30)
    form[2:6, 3:9] = 1
    apart = form.clone()
    apart[15, 25] = 1
    definition = {
        "unknowns": {"k": {}}, "steps": 1,
        "terms": {"差": {"formula": "(k - 1)^2"}},
        "uses": {
            "形": {"formula": "b >= 0.5", "outline": True, "cell": [2, 0.5]},
            "2 つ": {"formula": "a >= 0.5", "outline": True},
            "番号": {"formula": "b == 1", "outline": True},
            "2 枚": {"formula": "stack(b, a, dim=0) >= 0.5", "outline": True}
        }
    }
    run_dir = learn(tmp_path, definition, given={"b": form, "a": apart},
                    epochs=1)[1]
    assert use_names_in(run_dir) == {
        f"use_{name}{end}" for name in ("1", "2", "3", "4_1", "4_2")
        for end in ("", "_dxf")
    }
    item, path = sample(run_dir, "use_1_dxf")
    drawing = read_dxf(path)
    assert drawing.bounds() == pytest.approx([6, 7, 18, 9])
    assert drawing.area() == pytest.approx(6 * 4 - 0.5)
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert ("配列 (縦 20 x 横 30) を画像と同じ向きに置き、横を x、縦を下からの y"
            " にしました。1 マスの大きさは 2 x 0.5 なので、x が 0 から 60、y が "
            "0 から 10 です。") in caption
    item, path = sample(run_dir, "use_2_dxf")
    assert read_dxf(path).bounds() == pytest.approx([3, 4, 26, 18])
    assert ("つながっていない 2 個の形に分かれています (一番大きな形は、面積の "
            "97.9%)。") in item["caption"]
    assert read_dxf(sample(run_dir, "use_3_dxf")[1]).area() == pytest.approx(
        23.5
    )
    assert "中を塗った形にしています" in sample(run_dir, "use_3")[0]["caption"]
    assert "先頭の軸の 2 番目" in sample(run_dir, "use_4_2")[0]["caption"]


@pytest.mark.parametrize("channels", [1, None])
def test_models_make_outlines(
    tmp_path: Path, channels: Optional[int]
) -> None:
    """
    モデルが出すマスクは始めの何件かを 1 件ずつ残し, 形の無い件を伝えることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    channels: Optional[int]
        チャンネルの数 (None なら軸が無い)

    Returns
    ----------
    None
    """
    lengths = torch.tensor([[6.0], [0.0], [30.0], [12.0], [9.0]])
    tensors = {split: {"z": lengths} for split in ("train", "valid", "test")}
    definition = shaped({"帯": "G(z) >= 0.5"}, models={"G": {}}, terms={
        "差": {"formula": "mean(G(z)^2)"}
    })
    del definition["places"], definition["points"]
    del definition["check_points"]
    run_dir = learn(tmp_path, definition, {"G": Masker(channels)},
                    tensors=tensors, epochs=1)[1]
    assert use_names_in(run_dir) == {
        f"use_1_{item}{end}" for item in (1, 4) for end in ("", "_dxf")
    }
    item, path = sample(run_dir, "use_1_4_dxf")
    assert read_dxf(path).area() == pytest.approx(12 * 20)
    assert "テスト用の 4 件目" in item["caption"]
    caption = sample(run_dir, "use_1_1")[0]["caption"]
    assert "テスト用の 2 件目は、条件を満たすマスがありません" in caption
    assert "テスト用の 3 件目は、全てのマスが条件を満たすので" in caption


@pytest.mark.parametrize("use, words", [
    ({"formula": "f(x, y)", "outline": True},
     "f(x, y) == 0 (線だけ) か f(x, y) <= 0 (中を塗った形) のように"),
    ({"formula": "f(x, y) <= 0", "outline": True, "surface": True},
     "どちらか 1 つだけを書いてください"),
    ({"formula": "f(x, y) <= 0", "outline": MOST_FLAT_CELLS + 1},
     f"outline には、true か、軸 1 つを分ける数 (8 から {MOST_FLAT_CELLS}"),
    ({"formula": "f(x, y) <= 0", "outline": True, "beside": ["x"]},
     "beside を消してください"),
    ({"formula": "f(x, y) <= t", "outline": True},
     "座標が 2 つ必要です (この式の座標は 3 つ)。座標の 1 つに f(x, y, 0.5) の"),
    ({"formula": "x <= 0", "outline": True}, "x, y の範囲を決めて、f(x, y) の"),
    ({"formula": "f(x, y) <= 0", "outline": True, "cell": 2},
     "座標の範囲で決まるので、cell を消してください"),
    ({"formula": "b <= 0", "outline": True, "cell": [1, 1, 2]},
     "[1, 2.5] のように x, y の順に並べます"),
    ({"formula": "b <= 0", "outline": 64}, "outline には true を書いてください"),
    ({"formula": "reshape(stack(b, b, dim=0), 1, 2, 4, 6) <= 0",
      "outline": True},
     "1 件に 2 つの軸の配列が 2 個あるので"),
    ({"formula": "b[0] <= 0", "outline": True},
     "1 件が 2 つの軸を持つ配列の式にしてください (この式の値の形は 6)"),
    ({"formula": "b <= 0", "cell": 2}, "outline: true も書いてください")
])
def test_outline_errors(use: dict, words: str) -> None:
    """
    輪郭を決められない書き方を, 学習の前に理由と一緒に止めることを確認する関数

    Parameters
    ----------
    use: dict
        使う値の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = shaped({"形": use}, places={
        "x": [-1, 1], "y": [-1, 1], "t": [0, 1]
    })
    errors = definition_errors(definition, {"f": Disc()},
                               given={"b": torch.zeros(4, 6)})
    assert len(errors) == 1, errors
    assert "「形」" in errors[0] and words in errors[0]


@pytest.mark.parametrize("numbers", [(0, 1, 2), (0, 2, 1), (2, 0, 1)])
def test_numbered_areas(tmp_path: Path, numbers: tuple) -> None:
    """
    座標ごとに分類した番号を == で比べる式が, 両側の番号の大きさに依らず, 中を
    塗った形になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    numbers: tuple
        左の帯から並べた番号

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, shaped({
        **{f"番号 {number}": f"{NUMBER} == {number}" for number in range(3)},
        "1 以上": f"{NUMBER} >= 1"
    }), {"f": Bands(numbers)}, epochs=1)[1]
    ends = np.array([-1, *EDGES, 1])
    areas = dict(zip(numbers, 2 * np.diff(ends)))
    wanted = [areas[0], areas[1], areas[2], areas[1] + areas[2]]
    for index, area in enumerate(wanted, 1):
        item, path = sample(run_dir, f"use_{index}_dxf")
        drawing = read_dxf(path)
        assert all(drawing.closed)
        # 境目は, 番号の替わる 2 つの点の真ん中になる
        assert drawing.area() == pytest.approx(area, abs=2 * 2 / FLAT_CELLS)
        caption = sample(run_dir, f"use_{index}")[0]["caption"]
        assert ("値が等しい所を、中を塗った形にしています" in caption) == (
            index < 4
        )
        assert "消えています" not in caption


def test_whole_numbers_of_formulas(tmp_path: Path) -> None:
    """
    どの点でも整数になる式だけを塗った形にし, 格子の点でだけ整数になる式は線の
    ままにすることを確認する関数. 1 マスより細くて消えた番号も伝える

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 左の広い所と, 0.17 の近くの幅 0.04 の帯が 2 になる番号
    thin = "where(abs(x - 0.17) <= 0.02, 2, where(x <= -0.5, 2, 1)) == 2"
    run_dir = learn(tmp_path, shaped({
        "四捨五入": "round(2 * x) == 1", "切り捨て": "floor(3 * x) == 1",
        "符号": "sign(f(x, y)) == -1",
        "線": {"formula": "16 * x == 16 * y", "outline": 32},
        "粗い": {"formula": thin, "outline": 16},
        "細かい": {"formula": thin, "outline": 256}
    }), {"f": Disc()}, epochs=1)[1]
    drawings = [read_dxf(sample(run_dir, f"use_{index}_dxf")[1])
                for index in range(1, 7)]
    assert drawings[3].closed == [False]
    areas = [drawing.area() for drawing in drawings]
    assert areas[:3] == pytest.approx([1, 2 / 3, math.pi * 0.36], rel=1e-2)
    assert areas[5] == pytest.approx(1.08, abs=0.02)
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in range(1, 7)]
    assert ["値が等しい所を" in caption for caption in captions] == [
        True, True, True, False, True, True
    ]
    assert ["その一部が消えています" in caption for caption in captions] == [
        False, False, False, False, True, False
    ]


def test_large_values_are_not_numbers(tmp_path: Path) -> None:
    """
    小数の桁が足りずに全ての点で整数になる, 桁の大きい値の式を, 番号と取り違えず
    に線のままにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # f は原点からの距離から 0.6 を引いた値. どの式も半径 0.8 の円になる. 外側を 0
    # にした式は, 0 に変わる半径 0.9 の縁にも線が引かれる
    run_dir = learn(tmp_path, shaped({
        "応力": "200000000000 * f(x, y) == 40000000000",
        "差の小さい応力": "100000000 + 10000 * f(x, y) == 100002000",
        "割り算の後": "(200000000000 * f(x, y) - 40000000000) / 1024 == 0",
        "外が 0": "where(abs(f(x, y) - 0.1) <= 0.2, 200000000000 * f(x, y), 0)"
                  " == 40000000000",
        "番号": "1000000 * round(f(x, y) + 0.3) == 0"
    }), {"f": Disc()}, epochs=1)[1]
    told = ["値が等しい所を" in sample(run_dir, f"use_{index}")[0]["caption"]
            for index in range(1, 6)]
    assert told == [False, False, False, False, True]
    drawings = [read_dxf(sample(run_dir, f"use_{index}_dxf")[1])
                for index in range(1, 6)]
    masked = drawings.pop(3)
    assert [drawing.area() for drawing in drawings] == pytest.approx(
        [math.pi * 0.64] * 4, rel=1e-2
    )
    assert len(masked.lines) == 2
    assert masked.bounds() == pytest.approx([-0.9, -0.9, 0.9, 0.9], abs=0.01)


def test_hidden_cells() -> None:
    """
    番号の境目のマスを先に選び, 残りは, 角が全て中か全て外のマスから選ぶことを
    確認する関数. 値にならない点の周りは選ばない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    gaps = np.zeros((40, 40), dtype=np.float32)
    gaps[10:], gaps[20:], gaps[25, 5] = 1, 3, np.nan
    values = np.where(np.isnan(gaps), gaps, np.where(gaps == 0, -0.5, 0.5))
    cells = hidden_cells(values, gaps, 30)
    assert len(cells) == 30 and set(cells[:, 0]) == {19}
    cells = hidden_cells(values, gaps, 2_000)
    assert (cells[:39, 0] == 19).all() and len(cells) > 1_500
    assert 9 not in cells[:, 0] and {0, 38} <= set(cells[:, 0])
