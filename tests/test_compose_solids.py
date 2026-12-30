"""
学習の後に使う値の式が決める立体を, 図と STL のファイルにして残すテスト. 残した
STL を読み直し, 体積と範囲を正しい値と比べる
"""

import math
from pathlib import Path

from PIL import Image
import numpy as np
import pytest
import torch
from torch import nn

from ml_found.compose import definition_errors
from ml_found.compose.solids import piece_text
from ml_found.compose.thin import doubtful_cells
from ml_found.compose.uses import CELLS, LEAST_CELLS, MOST_CELLS
from ml_modelcontrol.shapes import surface_of
from ml_modelcontrol.shapes.surfaces import RECORD
from test_compose import learn
from test_compose_uses import sample, use_names_in

# 立体の軸の範囲. 球の半径と体積
SPACE = {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]}
BALL = 0.7
BALL_SIZE = 4 / 3 * math.pi * BALL ** 3

# 球の中心からの距離の式
LENGTH = "sqrt(x^2 + y^2 + z^2)"


class Ball(nn.Module):
    # 座標から, 球の表面までの距離 (中で負) を返すモデル
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Ball, self).__init__()

        # 学習する値の無い課題にしないための, 足しても 0 の重みを用意
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """
        球の表面までの距離を返す関数

        Parameters
        ----------
        x: torch.Tensor
            1 つ目の座標
        y: torch.Tensor
            2 つ目の座標
        z: torch.Tensor
            3 つ目の座標

        Returns
        ----------
        output: torch.Tensor
            (点の数, 1) の距離
        """
        length = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
        output = length - BALL + 0 * self.shift

        return output


def shaped(uses: dict, **parts: dict) -> dict:
    """
    立体の式を使う値に書いた課題の定義を作る関数

    Parameters
    ----------
    uses: dict
        使う値の名前から式
    parts: dict
        ほかの項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "places": SPACE, "models": {"f": {}}, "points": 16, "steps": 1,
        "check_points": 16, "terms": {"差": {"formula": "mean(f(x, y, z)^2)"}},
        "uses": {
            name: text if isinstance(text, dict)
            else {"formula": text, "surface": 32}
            for name, text in uses.items()
        }, **parts
    }

    return definition


def read_stl(path: Path) -> tuple[float, np.ndarray]:
    """
    STL を読み直し, 体積と範囲を測る関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    volume: float
        囲む体積
    bounds: np.ndarray
        (2, 3) の, 座標ごとの最小と最大
    """
    corners = np.frombuffer(path.read_bytes()[84:], RECORD)["corners"]
    corners = corners.astype(float)
    volume = float((corners[:, 0] * np.cross(
        corners[:, 1], corners[:, 2]
    )).sum() / 6)
    points = corners.reshape(-1, 3)
    bounds = np.stack([points.min(axis=0), points.max(axis=0)])

    return volume, bounds


def test_forms_are_saved(tmp_path: Path) -> None:
    """
    式が決める形の体積と向きが正しく, 図と STL が残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, shaped({
        "表面": "f(x, y, z) == 0",
        "形": f"{LENGTH} <= {BALL}",
        "逆向き": f"{BALL} - {LENGTH} >= 0",
        "柱": "x^2 + y^2 <= 0.25",
        "外側": f"{LENGTH} >= {BALL}"
    }), {"f": Ball()}, epochs=1)
    assert use_names_in(run_dir) == {
        f"use_{index}{end}" for index in range(1, 6) for end in ("", "_stl")
    }
    sizes = [BALL_SIZE, BALL_SIZE, BALL_SIZE, math.pi * 0.25 * 2,
             8 - BALL_SIZE]
    for index, size in enumerate(sizes, 1):
        item, path = sample(run_dir, f"use_{index}_stl")
        assert item["kind"] == "file" and path.suffix == ".stl"
        assert read_stl(path)[0] == pytest.approx(size, rel=1e-2), index
        assert "1 を 1 mm として開く" in item["caption"]

        item, path = sample(run_dir, f"use_{index}")
        assert item["kind"] == "image"
        assert "x が -1 から 1、y が -1 から 1、z が -1 から 1 の範囲を、軸 1 つに"\
               "つき 32 に分けて" in item["caption"]
        # 白い所と, 影で色の違う面がある
        pixels = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
        blue = pixels[pixels[:, 2] > pixels[:, 0] + 60]
        assert len(blue) > 5_000 and np.ptp(blue[:, 2]) > 60

    # 端で切れた形だけに, ふさいだことを書く
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in range(1, 6)]
    assert ["端を平らな面でふさぎました" in caption for caption in captions] == [
        False, False, False, True, True
    ]
    assert captions[0].startswith("表面 (f(x, y, z) = 0)。")
    assert composer.model.networks["f"].training is False


def test_open_surface_is_told(tmp_path: Path) -> None:
    """
    端で切れた面が開いたまま残り, 体積を書かずに理由を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, shaped({"地面": "z == 0.3 * x * y"}),
                    {"f": Ball()}, epochs=1)[1]
    item, path = sample(run_dir, "use_1_stl")
    assert "範囲の端で切れていて、閉じた立体になっていません" in item["caption"]
    assert "体積" not in item["caption"] and "表面積" in item["caption"]
    bounds = read_stl(path)[1]
    assert bounds[:, 2] == pytest.approx([-0.3, 0.3], abs=0.03)


def test_whole_numbers_make_a_solid(tmp_path: Path) -> None:
    """
    どの点でも整数になる値を == で比べる式が, 中の詰まった立体になることを確認す
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, shaped({
        "球": {"formula": "sign(f(x, y, z)) == -1", "surface": 64},
        "面": "f(x, y, z) == 0"
    }), {"f": Ball()}, epochs=1)[1]
    volume = read_stl(sample(run_dir, "use_1_stl")[1])[0]
    assert volume == pytest.approx(4 / 3 * math.pi * BALL ** 3, rel=2e-2)
    told = "値が等しい所を、中の詰まった立体にしています"
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in (1, 2)]
    assert [told in caption for caption in captions] == [True, False]


def test_thin_parts_are_told(tmp_path: Path) -> None:
    """
    1 マスより薄くて消えた所だけを伝え, 分ける数を増やすと残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 球と, 格子の点の間に入る厚さ 0.02 の板 (1 マスは 0.0625)
    thin = (f"min(stack({LENGTH} - 0.4, max(stack(abs(z - 0.53) - 0.01, "
            "abs(x) - 0.6, abs(y) - 0.6), dim=0)), dim=0) <= 0")
    run_dir = learn(tmp_path, shaped({
        "粗い": thin, "細かい": {"formula": thin, "surface": 128},
        "球": f"{LENGTH} <= 0.4"
    }), {"f": Ball()}, epochs=1)[1]
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in (1, 2, 3)]
    assert ["その一部が消えています" in caption for caption in captions] == [
        True, False, False
    ]
    assert "分ける数を増やすと残ります" in captions[0]
    tops = [read_stl(sample(run_dir, f"use_{index}_stl")[1])[1][1, 2]
            for index in (1, 2)]
    assert tops == pytest.approx([0.4, 0.54], abs=0.01)


def test_pieces_are_told(tmp_path: Path) -> None:
    """
    離れた塊の数と中の空洞の数を, 図と STL の説明に書くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    apart = "min(stack(abs(x + 0.5), abs(x - 0.5), dim=0), dim=0)"
    run_dir = learn(tmp_path, shaped({
        "2 つ": f"({apart})^2 + y^2 + z^2 <= 0.09",
        "中が空": f"abs({LENGTH} - 0.6) <= 0.2",
        "1 つ": f"{LENGTH} <= 0.5",
        "2 枚の面": "abs(z) == 0.5"
    }), {"f": Ball()}, epochs=1)[1]
    told = [
        "つながっていない 2 個の塊に分かれています (一番大きな塊は、体積の 50."
        "0%)。", "外からふさがった空洞が、中に 1 個あります。", "",
        "面が 2 枚に分かれています。"
    ]
    for index, words in enumerate(told, 1):
        for end in ("", "_stl"):
            caption = sample(run_dir, f"use_{index}{end}")[0]["caption"]
            assert words in caption
            assert ("分かれて" in caption or "空洞" in caption) == bool(words)


def test_small_grains_are_told() -> None:
    """
    残りが小さな粒だけでも, 分かれていることが割合から読み取れることを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    axes = [np.arange(40.0)] * 3
    x, y, z = np.meshgrid(*axes, indexing="ij")
    block = np.sqrt((x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2) - 15
    for size, words in ((3, "99.3%"), (0.6, "99.9% 以上")):
        grain = np.sqrt((x - 4) ** 2 + (y - 4) ** 2 + (z - 4) ** 2) - size
        surface = surface_of(np.minimum(block, grain), axes, solid=True)
        assert f"2 個の塊に分かれています (一番大きな塊は、体積の {words})。" in (
            piece_text(surface))


def test_points_give_the_range(tmp_path: Path) -> None:
    """
    座標がデータの列なら, 最小から最大に両側 1 割を足した範囲を調べることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    points = torch.randn(300, 3, generator=torch.Generator().manual_seed(0))
    points = BALL * points / points.norm(dim=1, keepdim=True)
    tensors = {split: dict(zip(("横", "奥", "高さ"), points.split(1, dim=1)))
               for split in ("train", "valid", "test")}
    definition = shaped({"表面": "f(横, 奥, 高さ) == 0"}, places={}, terms={
        "差": {"formula": "mean(f(横, 奥, 高さ)^2)"}
    })
    run_dir = learn(tmp_path, definition, {"f": Ball()}, tensors=tensors,
                    epochs=1)[1]
    assert read_stl(sample(run_dir, "use_1_stl")[1])[0] == pytest.approx(
        BALL_SIZE, rel=1e-2
    )
    low, high = points[:, 0].min(), points[:, 0].max()
    room = 0.1 * (high - low)
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert (f"x (横) が {low - room:.4g} から {high + room:.4g}、y (奥) が "
            in caption)
    assert "両側へ 1 割ずつ足したものです" in caption

    # 1 つの列に 3 つの座標がある点でも同じ
    definition = shaped({"表面": "sqrt(sum(p^2, dim=1)) == 0.7"}, places={},
                        models={}, unknowns={"k": {}},
                        terms={"差": {"formula": "mean((k - p)^2)"}})
    run_dir = learn(tmp_path / "joined", definition, tensors={
        split: {"p": points} for split in ("train", "valid", "test")
    }, epochs=1)[1]
    assert read_stl(sample(run_dir, "use_1_stl")[1])[0] == pytest.approx(
        BALL_SIZE, rel=1e-2
    )
    assert "x (p 1) が" in sample(run_dir, "use_1")[0]["caption"]


@pytest.mark.parametrize("text, words", [
    (f"{LENGTH} == 3", "表面がありません (左から右を引いた値は -3 から -1.27"),
    (f"{LENGTH} <= -1", "条件を満たす点がありません (左から右を引いた値は 1 から"),
    ("sign(x) == 5", "条件を満たす点がありません (左から右を引いた値は -6 から -4"),
    (f"{LENGTH} >= -1", "全ての点が条件を満たすので、形が決まりません (左から右"),
    ("abs(f(x, y, z)) == 0", "正と負に分かれる式にするか")
])
def test_missing_surface(tmp_path: Path, text: str, words: str) -> None:
    """
    範囲の中に表面が無ければ, 理由をログに書き, 学習の結果は残すことを確認する関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    text: str
        式
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, shaped({"形": text}), {"f": Ball()},
                    epochs=1)[1]
    assert use_names_in(run_dir) == set()
    told = "".join(path.read_text(encoding="utf-8")
                   for path in run_dir.rglob("*.log"))
    assert "使う値「形」の見本を残せませんでした" in told and words in told


@pytest.mark.parametrize("use, words", [
    ({"formula": "f(x, y, z)", "surface": True}, "比べる形で書いてください"),
    ({"formula": "f(x, y, z) == 0", "surface": True, "beside": ["x"]},
     "beside を消してください"),
    ({"formula": "f(x, y, z) == 0", "surface": MOST_CELLS + 1},
     f"軸 1 つを分ける数 ({LEAST_CELLS} から {MOST_CELLS} の整数)"),
    ({"formula": "f(x, y, z) == 0", "surface": "yes"}, "surface には、true"),
    ({"formula": "f(x, y, z) - mean(f(x, y, z)) <= 0", "surface": True},
     "ほかの点の値も使って"),
    ({"formula": "cat(x, y, z, dim=1) <= 0", "surface": True},
     "1 点の値が 3 個あるので"),
    ({"formula": "normal(件数, 1) <= 0", "surface": True},
     "座標が 3 つ必要です (この式の座標は 0 つ)")
])
def test_solid_errors(use: dict, words: str) -> None:
    """
    表面を決められない式を, 学習の前に理由と一緒に止めることを確認する関数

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
    errors = definition_errors(shaped({"形": use}), {"f": Ball()})
    assert len(errors) == 1, errors
    assert "「形」" in errors[0] and words in errors[0]


def test_number_of_places() -> None:
    """
    座標が 2 つの課題を断り, 時刻もある課題では使う 3 つを選ぶことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    use = {"形": "x^2 + y^2 <= 0.25"}
    flat = shaped(use, places={"x": [-1, 1], "y": [-1, 1]}, models={},
                  unknowns={"k": {}},
                  terms={"差": {"formula": "mean((k - x * y)^2)"}})
    errors = definition_errors(flat)
    assert len(errors) == 1 and "この式の座標は 2 つ" in errors[0]

    moving = shaped({"形": "f(x, y, z) <= 0"},
                    places={"t": [0, 1], **SPACE})
    assert definition_errors(moving, {"f": Ball()}) == []
    moving["uses"]["形"]["formula"] = "x^2 + y^2 <= 0.25"
    assert "この式の座標は 2 つ" in definition_errors(
        moving, {"f": Ball()}
    )[0]


def test_surface_is_off_by_default() -> None:
    """
    surface を書かない比べる式と, false を書いた式は, 今までどおり点ごとの 0 と 1
    になることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for item in ({}, {"surface": False}):
        use = {"formula": "f(x, y, z) <= 0", "beside": ["x"], **item}
        assert definition_errors(shaped({"中": use}), {"f": Ball()}) == []
    assert CELLS == 128


def test_doubtful_cells() -> None:
    """
    格子の点の間に入る板と棒のあるマスだけを選ぶことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    line = np.linspace(-1, 1, 33)
    x, y, z = np.meshgrid(line, line, line, indexing="ij")
    ball = np.sqrt(x ** 2 + y ** 2 + z ** 2) - 0.4
    assert len(doubtful_cells(ball)) == 0

    plate = np.minimum(ball, np.abs(z - 0.53) - 0.01)
    assert {*doubtful_cells(plate)[:, 2].tolist()} == {24}
    pole = np.minimum(ball, np.maximum(np.abs(x - 0.53), np.abs(y)
                                       - 0.02) - 0.01)
    assert {*doubtful_cells(pole)[:, 0].tolist()} == {24}

    # 値にならない点と無限大の点の周りでは, 警告を出さずに飛ばす
    with np.errstate(all="raise"):
        plate[:, :, 25], plate[:4] = np.inf, np.nan
        assert len(doubtful_cells(plate)) == 0

    # 中の詰まった所にある細い溝も選ぶ
    slit = np.maximum(ball, 0.01 - np.abs(z - 0.03))
    assert {*doubtful_cells(slit)[:, 2].tolist()} == {16}
