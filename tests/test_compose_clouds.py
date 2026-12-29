"""
chamfer で比べる点の集まりを, 点の位置の図にする部分のテスト. 図は, 描いた点の位置
と, 線でつながないことを見る
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ml_found import load_evaluations, load_samples
from ml_found.compose import clouds
from ml_found.compose.routes import Route, figure_of, told_text
from test_compose import learn

# 幅から, 点の集まりを作る課題. 正解は点の数が違う
MADE = {
    "models": {"f": {}}, "values": {"形": "f(幅)"},
    "terms": {"近さ": {"formula": "chamfer(形, 正解)"}},
}


def clouds_run(folder: Path, definition: dict, points: int = 20) -> tuple:
    """
    点の集まりを作る学習をして, 残した見本と評価と, 図に描いた点を返す関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    definition: dict
        課題の式と使う値
    points: int = 20
        モデルが 1 件ごとに出す点の数

    Returns
    ----------
    found: tuple
        名前から見本, 名前から評価, 実験のディレクトリ, 図 1 つごとの, 描いた値
        の見出しから点
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {
        "幅": torch.rand(count, 1, generator=generator),
        "正解": torch.rand(count, 30, 3, generator=generator),
        "重心": torch.rand(count, 3, generator=generator)
    } for split, count in (("train", 8), ("test", 6))}
    drawn = []

    def keep(routes: list, names: list) -> torch.Tensor:
        assert not any(route.lined for route in routes)
        drawn.append({route.title: route.points for route in routes})
        return torch.zeros(3, 8, 8)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(clouds, "pixels_of", keep)
        _, run_dir = learn(folder, definition, {
            name: nn.Sequential(nn.Linear(1, points * 3),
                                nn.Unflatten(1, (points, 3)))
            for name in definition.get("models", {})
        }, tensors=tensors, epochs=1)
    samples = {item["name"]: item for item in load_samples(run_dir)}
    tables = {item["name"]: item for item in load_evaluations(run_dir)}
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "見本を残せませんでした" not in log

    return samples, tables, drawn, tensors["test"]


@pytest.mark.parametrize("formula", ["形", "f(幅)"])
def test_clouds_of_each_item_are_drawn(tmp_path: Path, formula: str) -> None:
    """
    chamfer に渡す値は, 途中の量の名前で書いても式で書いても, 始めの 4 件までの点
    の図になる. 点の数の違う相手も同じ件どうしで重ね, 番号を横にした線の図は残さ
    ない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        使う値の式

    Returns
    ----------
    None
    """
    samples, tables, drawn, given = clouds_run(tmp_path, {
        **MADE, "uses": {"作った形": {"formula": formula}}
    })
    assert [name for name in samples if name.startswith("use")] == [
        f"use_1_cloud_{index}" for index in range(1, 5)
    ]
    assert not [name for name in tables if name.startswith("use")]
    for index, item in enumerate(drawn):
        assert [*item] == ["作った形", "正解"]
        assert item["作った形"].shape == (20, 3)
        np.testing.assert_allclose(item["正解"], given["正解"][index].numpy())
    text = samples["use_1_cloud_2"]["caption"]
    assert "テスト用の 2 件目。左から順に、横軸が「1 列目」で縦軸が" in text
    assert "青の点が「作った形」、橙の点が「正解」です。" in text
    assert "始めの点" not in text


def test_other_values_keep_their_figures(tmp_path: Path) -> None:
    """
    chamfer に渡さない値は, 同じ形でも今までの線の図のままにする. 道とみなすと書い
    た値も, 点の図にしない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    samples, tables, drawn, _ = clouds_run(tmp_path, {**MADE, "uses": {
        "ずらした形": {"formula": "形 + 1"},
        "道": {"formula": "形", "path": True}
    }})
    assert not drawn
    assert {"use_1_1", "use_2_1"} <= {*tables}
    assert "use_2_path_1" in samples


def test_one_shape_is_drawn_with_all_points(tmp_path: Path) -> None:
    """
    1 つの形を求める課題では, 求めた点と, 1 行が 1 つの点のデータを 1 枚に描き, 点の
    位置の表も残す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    samples, _, [item], given = clouds_run(tmp_path, {
        "unknowns": {"点": {"shape": [5, 3], "start": "normal(5, 3)"}},
        "terms": {"近さ": {"formula": "chamfer(点, 重心)"}},
        "uses": {"求めた点": {"formula": "点"}}
    })
    assert {"use_1", "use_1_cloud"} <= {*samples}
    assert item["求めた点"].shape == (5, 3)
    np.testing.assert_allclose(item["重心"], given["重心"].numpy())


def test_cloud_figure_has_no_lines() -> None:
    """
    点の集まりは, 線でつながず, 始めと終わりの印も付けずに, 3 つの向きから描く. 点
    が多いほど小さい点にする

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    many, few = np.random.default_rng(0).uniform(size=(2_000, 3)), np.eye(3)
    routes = [Route("形", few, False), Route("正解", many, False)]
    figure = figure_of(routes, ["x", "y", "z"])
    for axes, sides in zip(figure.axes, ([0, 1], [0, 2], [1, 2])):
        small, large = axes.get_lines()[::-1]
        assert [small.get_label(), large.get_label()] == ["正解", "形"]
        assert {small.get_linestyle(), large.get_linestyle()} == {"None"}
        assert small.get_markersize() < large.get_markersize()
        np.testing.assert_array_equal(large.get_xydata(), few[:, sides])
    assert "終わりの点" not in told_text(routes, ["x", "y", "z"])
