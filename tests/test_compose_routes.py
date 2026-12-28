"""
点の並びを道の形の図にする部分と, 使う値の列に付ける名前のテスト. 図は, 描いた点
の位置, 枠の範囲, 印を見る
"""
from pathlib import Path
from typing import Optional

from PIL import Image
import numpy as np
import pytest
import torch
from torch import nn

from ml_found import load_evaluations, load_samples
from ml_found.compose import definition_errors
from ml_found.compose.figures import columns_of
from ml_found.compose.routes import Route, figure_of, told_text
from test_compose import learn
from test_compose_calculator import calculate

# ハンドルを切りながら進む台車. 棚は, よけて通る物の位置
CART = {
    "constants": {"棚": [[0.5, 0.4], [2, 1.5]]},
    "loops": {"20 回": {"steps": 20, "state": {
        "向き": {"start": "0", "next": "向き + 0.1"},
        "x": {"start": "0", "next": "x + 0.1 * cos(向き)"},
        "y": {"start": "0", "next": "y + 0.1 * sin(向き)"}
    }}},
    "values": {"手本": "stack(x, 0.5 * y, dim=1)"},
    "measures": {"着いた横": {"formula": "x[-1]"}}
}
TRACK = "stack(x, y, dim=1)"


def cart_run(folder: Path, **uses: dict) -> tuple[dict, dict, Path]:
    """
    台車の計算をして, 残した見本と評価を返す関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    uses: dict
        使う値の名前から設定

    Returns
    ----------
    found: tuple[dict, dict, Path]
        名前から見本, 名前から評価, 実験のディレクトリ
    """
    run_dir = calculate(folder, {**CART, "uses": uses})
    samples = {item["name"]: item for item in load_samples(run_dir)}
    tables = {item["name"]: item for item in load_evaluations(run_dir)}

    return samples, tables, run_dir


def test_track_is_saved_as_its_shape(tmp_path: Path) -> None:
    """
    道とみなすと書いた値だけを, 今までの線の図と表に足して道の形の図でも残し,
    列に付けた名前を表と説明に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # config は名前の順に書かれるので, 番号もその順になる
    samples, tables, run_dir = cart_run(tmp_path, **{
        "A": {"formula": TRACK, "path": True, "columns": ["横", "縦"],
              "beside": ["手本", "棚"]},
        "B": {"formula": TRACK, "columns": ["横", "縦"]},
        "C": {"formula": f"stack({TRACK}, 2 * {TRACK}, dim=0)", "path": True}
    })
    assert sorted(name for name in samples if "path" in name) == [
        "use_1_path", "use_3_path_1", "use_3_path_2"
    ]
    item = samples["use_1_path"]
    assert (item["kind"], item["title"]) == ("image", "A")
    assert item["caption"].startswith(
        f"A = {TRACK}。横軸が「横」で縦軸が「縦」です。縦と横の目盛りの幅は同じで"
        "す。丸が始めの点、四角が終わりの点です。青の線が「A」、橙の線が「手本」、"
        "緑の点が「棚」です。"
    )
    with Image.open(run_dir / "samples" / item["file"]) as picture:
        assert picture.size == (600, 600)
    text = samples["use_3_path_2"]["caption"]
    assert "2 本目です。横軸が「1 列目」で縦軸が「2 列目」です。" in text

    # 今までの線の図と表も残る. 棚は行の数が違うので, 別の表になる
    assert list(tables["use_1"]["rows"][0]) == [
        "番号", "手本 横", "手本 縦", "A 横", "A 縦"
    ]
    assert list(tables["use_2"]["rows"][0]) == ["番号", "B 横", "B 縦"]
    assert {"use_1", "use_1_beside_1", "use_2"} <= {*samples}
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "見本を残せませんでした" not in log


def test_figure_keeps_the_shape() -> None:
    """
    描いた点の位置が値と同じで, 縦と横の目盛りの幅がそろい, 始めと終わりに違う印
    が付くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    track = np.array([[0.0, 0], [4, 1], [np.nan, 1], [4, 2], [8, 2]])
    posts = np.array([[1.0, 3], [2, 3]])
    routes = [Route("道", track, True), Route("棚", posts, False)]
    axes, = figure_of(routes, ["x", "高さ"]).axes
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("x", "高さ")
    assert axes.get_aspect() == 1
    (left, right), (low, high) = axes.get_xlim(), axes.get_ylim()
    assert right - left == pytest.approx(high - low)
    assert left < 0 and right > 8 and low < 0 and high > 3
    lines = {line.get_label(): line for line in axes.get_lines()}
    assert [*lines] == ["道", "棚", "始め", "終わり"]
    np.testing.assert_array_equal(lines["道"].get_xydata(), track)
    np.testing.assert_array_equal(lines["棚"].get_xydata(), posts)
    assert lines["道"].get_linestyle() == "-"
    assert lines["棚"].get_linestyle() == "None"
    np.testing.assert_array_equal(lines["始め"].get_xydata(), track[:1])
    np.testing.assert_array_equal(lines["終わり"].get_xydata(), track[-1:])
    assert lines["始め"].get_marker() != lines["終わり"].get_marker()
    assert "値にならない点 (1 個) は描いていません。" in told_text(
        routes, ["x", "高さ"]
    )

    # 日本語の字体が無い PC では, 書けない名前を書かない
    axes, = figure_of(routes, ["x", "高さ"], known=False).axes
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("x", "")
    assert axes.get_legend() is None


def test_solid_track_is_seen_from_three_sides() -> None:
    """
    3 列の道を, 2 列ずつの 3 つの向きから, 同じ幅の枠に描くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    track = np.array([[0.0, 5, 1], [2, 5, 1], [2, 5, 9]])
    figure = figure_of([Route("手先", track, True)], ["x", "y", "z"])
    names = [(axes.get_xlabel(), axes.get_ylabel()) for axes in figure.axes]
    assert names == [("x", "y"), ("x", "z"), ("y", "z")]
    for axes, sides in zip(figure.axes, ([0, 1], [0, 2], [1, 2])):
        np.testing.assert_array_equal(axes.get_lines()[0].get_xydata(),
                                      track[:, sides])
        assert np.ptp(axes.get_xlim()) == pytest.approx(8.8)
        assert np.ptp(axes.get_ylim()) == pytest.approx(8.8)
    text = told_text([Route("手先", track, True)], ["x", "y", "z"])
    assert text.startswith("左から順に、横軸が「x」で縦軸が「y」、横軸が「x」で")
    assert "横軸が「y」で縦軸が「z」の向きです。" in text

    # 動かない道でも, 幅の無い枠にしない
    axes, = figure_of([Route("点", np.ones((3, 2)), True)], ["x", "y"]).axes
    assert np.ptp(axes.get_xlim()) == 2


def test_track_of_each_item_is_saved(tmp_path: Path) -> None:
    """
    モデルが 1 件ごとに出す道を, 1 件ずつの図にして正解と重ね, 時刻の座標から決ま
    る道は 1 枚の図にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"出発": torch.rand(count, 2, generator=generator),
                       "正解": torch.rand(count, 3, 2, generator=generator)}
               for split, count in (("train", 8), ("test", 6))}
    _, run_dir = learn(tmp_path, {
        "places": {"t": [0, 1]}, "unknowns": {"幅": {}},
        "models": {"f": {}},
        "terms": {"ずれ": {"formula": "mse(f(出発), 正解) + 幅[0]^2"}},
        "uses": {
            "道": {"formula": "f(出発)", "path": True, "beside": ["正解"],
                  "columns": ["横", "縦"]},
            "輪": {"formula": "cat(cos(6 * t), sin(6 * t) + 幅[0], dim=1)",
                  "path": True}
        }
    }, {"f": nn.Sequential(nn.Linear(2, 6), nn.Unflatten(1, (3, 2)))},
        tensors=tensors, epochs=1)
    samples = {item["name"]: item for item in load_samples(run_dir)}
    assert sorted(name for name in samples if "path" in name) == [
        *(f"use_1_path_{index}" for index in range(1, 5)), "use_2_path"
    ]
    text = samples["use_1_path_2"]["caption"]
    assert "道 = f(出発)。テスト用の 2 件目。横軸が「横」で縦軸が「縦」" in text
    assert "青の線が「道」、橙の線が「正解」です。" in text
    with open(run_dir / "samples" / samples["use_1"]["file"],
              encoding="utf-8-sig") as file:
        titles = file.readline().strip().split(",")
    assert titles[:3] == ["件", "正解 1-横", "正解 1-縦"]
    assert titles[-1] == "道 3-縦"


@pytest.mark.parametrize("use, words", [
    ({"formula": "x", "path": True}, "(今は 21)。横と縦の値が別々なら、stack"),
    ({"formula": "stack(x, y)", "path": True}, "(今は 2 × 21)"),
    ({"formula": "x[-1]", "path": True}, "(今は 1 個の数)"),
    ({"formula": TRACK, "path": "はい"}, "true か false を書いてください"),
    ({"formula": TRACK, "columns": "x"}, "[横, 縦] のように並べて"),
    ({"formula": TRACK, "columns": ["x", "x"]}, "同じ名前が 2 つ以上"),
    ({"formula": TRACK, "columns": ["x"]}, "1 個ですが、値の列は 2 個です")
])
def test_values_that_are_not_tracks_are_told(use: dict, words: str) -> None:
    """
    道の図にできない値と, 列に合わない名前を, 計算の前に伝えることを確かめる関数

    Parameters
    ----------
    use: dict
        使う値の設定
    words: str
        伝える文に入る言葉

    Returns
    ----------
    None
    """
    error, = definition_errors({**CART, "uses": {"通った道": use}})
    assert error.startswith("使う値「通った道」") and words in error


@pytest.mark.parametrize("formula, words", [
    ("stack(x, y, dim=1)", "有限の数になりません。"),
    ("stack(x, y)", "(今は 2 × 401)")
])
def test_broken_track_is_told_once(formula: str, words: str) -> None:
    """
    計算の途中で値が壊れる道に path を書いても, 直す所の文が 1 つだけになることを
    確かめる関数

    Parameters
    ----------
    formula: str
        使う値の式
    words: str
        伝える文に入る言葉

    Returns
    ----------
    None
    """
    error, = definition_errors({"loops": {"400 回": {"steps": 400, "state": {
        "x": {"start": "1", "next": "3 * x"},
        "y": {"start": "1", "next": "y + 1"}
    }}}, "uses": {"通った道": {"formula": formula, "path": True,
                               "columns": ["x", "y"] if "dim" in formula
                               else None}}})
    assert "通った道" in error and words in error


@pytest.mark.parametrize("names, titles", [
    (None, ["道 1", "道 2"]), (["x", "y"], ["道 x", "道 y"]),
    (["x", "y", "z"], ["道 1", "道 2"])
])
def test_columns_take_written_names(
    names: Optional[list], titles: list
) -> None:
    """
    名前の数が列の数と同じときだけ, 番号の代わりに名前を付けることを確かめる関数

    Parameters
    ----------
    names: Optional[list]
        列の名前
    titles: list
        付くはずの見出し

    Returns
    ----------
    None
    """
    assert [*columns_of("道", torch.zeros(3, 2), 1, names)] == titles
