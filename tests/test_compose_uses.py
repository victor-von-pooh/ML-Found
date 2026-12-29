"""
学習の後に使う値 (compose の uses) の見本を, 実験に残すテスト. 残した図と表の値
を, 学習を終えたモデルで直接計算した値と比べる
"""

import csv
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import numpy as np
import pytest
import torch
from torch import nn

from ml_found import load_evaluations
from ml_found.compose import definition_errors
from ml_found.compose.figures import (
    CURVE_ROWS, items_text, joined_picture, number_text, numbered, shortened,
    way_of
)
from ml_found.compose.uses import LISTED
from ml_found.experiment.results import load_samples
from test_compose import evaluation, learn, solution
from test_compose_graphs import Passing, Rows, networks_of_roads
from test_compose_tuning import (
    INPUTS, TEXT, Reader, counted, split_questions
)

# 画像を少ない数に縮めて戻す課題
IMAGES = {
    "models": {"E": {}, "G": {}},
    "terms": {"戻す誤差": {"formula": "mse(G(E(image)), image)"}}
}


# 出発点かどうかだけから, 道の網の頂点ごとの道のりを当てる課題
GUESS = {
    "models": {"L": {}},
    "terms": {"差": {
        "formula": "mean((L(stack(出発点, dim=1))[:, 0] - 答え)^2)"
    }}
}


class Shaken(nn.Module):
    # 渡した値に, モデルの中で引いた雑音を足して返すモデル
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """
        雑音を足して返す関数

        Parameters
        ----------
        value: torch.Tensor
            値

        Returns
        ----------
        output: torch.Tensor
            雑音を足した値
        """
        output = value + torch.randn_like(value)

        return output


def image_nets() -> dict:
    """
    8 × 8 の画像を 3 つの数に縮めるモデルと, 戻すモデルを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    nets: dict
        名前からモデル
    """
    torch.manual_seed(0)
    nets = {
        "E": nn.Sequential(nn.Flatten(), nn.Linear(64, 3)),
        "G": nn.Sequential(nn.Linear(3, 64), nn.Sigmoid(),
                           nn.Unflatten(1, (1, 8, 8)))
    }

    return nets


def image_tensors() -> dict:
    """
    分割ごとの, 0 から 1 の小さい画像を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    tensors: dict
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {
        split: {"image": torch.rand(count, 1, 8, 8, generator=generator)}
        for split, count in (("train", 12), ("valid", 6), ("test", 6))
    }

    return tensors


def sample(run_dir: Path, name: str) -> tuple[dict, Path]:
    """
    実験に残した見本の項目とファイルを返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        見本の名前

    Returns
    ----------
    found: tuple[dict, Path]
        一覧の項目と, ファイル
    """
    item = next(item for item in load_samples(run_dir)
                if item["name"] == name)
    found = item, run_dir / "samples" / item["file"]

    return found


def table(run_dir: Path, name: str) -> tuple[list, np.ndarray]:
    """
    実験に残した CSV の表を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        見本の名前

    Returns
    ----------
    found: tuple[list, np.ndarray]
        列の名前と, 数の表
    """
    path = sample(run_dir, name)[1]
    with open(path, encoding="utf-8-sig", newline="") as file:
        head, *rows = csv.reader(file)
    found = head, np.array(rows, dtype=float)

    return found


def use_names_in(run_dir: Path) -> set:
    """
    使う値の見本として残した, 評価と見本の名前を集める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    names: set
        名前
    """
    names = {item["name"] for item in (*load_evaluations(run_dir),
                                       *load_samples(run_dir))
             if item["name"].startswith("use_")}

    return names


def test_data_uses(tmp_path: Path) -> None:
    """
    データを渡す式の値が, 絵, 表, 線の図で残ることと, 使う値を書いても学習の
    結果が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors, image = image_tensors(), image_tensors()["test"]["image"]
    definition = {**IMAGES, "uses": {
        "戻した画像": {"formula": "G(E(image))"},
        "縮めた数": {"formula": "E(image)", "beside": ["mean(E(image), dim=1)"]},
        "信号": {"formula": "complex(G(E(image))[:, 0, 0], image[:, 0, 0])"},
        "暗い所": {"formula": "0.5 * (G(E(image)) < 0.5)"}
    }}
    composer, run_dir = learn(tmp_path / "a", definition, image_nets(),
                              tensors=tensors, epochs=2)
    _, plain_dir = learn(tmp_path / "b", IMAGES, image_nets(),
                         tensors=tensors, epochs=2)
    assert evaluation(run_dir, "terms")["rows"] == (
        evaluation(plain_dir, "terms")["rows"]
    )
    assert use_names_in(plain_dir) == set()
    assert use_names_in(run_dir) == {
        "use_1", "use_2", *(f"use_3_{index}" for index in range(1, 5)),
        "use_4"
    }
    # 画面の見出しは, 使う人が付けた名前
    assert {(item["name"][:5], item["title"]) for item
            in (*load_evaluations(run_dir), *load_samples(run_dir))
            if item["name"].startswith("use_")} == {
        (f"use_{index}", name)
        for index, name in enumerate(definition["uses"], 1)
    }
    nets = composer.model.networks
    with torch.no_grad():
        codes = nets["E"](image)
        restored = nets["G"](codes)

    # 絵の上の段が渡した画像, 下の段が戻した画像 (8 × 8 を 16 倍)
    item, path = sample(run_dir, "use_1")
    assert item["split"] == "test"
    for words in ("戻した画像 = G(E(image))", "上から image、戻した画像",
                  "テスト用の 1〜4 件目"):
        assert words in item["caption"]
    pixels = np.asarray(Image.open(path).convert("L")) / 255
    assert pixels.shape == (2 * 128 + 4, 4 * 128 + 3 * 4)
    drawn = pixels[8:128:16, 132 + 8:132 + 128:16]
    np.testing.assert_allclose(drawn, image[1, 0].numpy(), atol=0.01)
    drawn = pixels[132 + 8:132 + 128:16, 8:128:16]
    np.testing.assert_allclose(
        drawn, restored[0, 0].numpy(), atol=0.01
    )

    # 表は, テスト用の全ての件
    head, rows = table(run_dir, "use_2")
    assert head == ["件", "mean(E(image), dim=1)", "縮めた数 1", "縮めた数 2",
                    "縮めた数 3"]
    np.testing.assert_allclose(rows[:, 2:], codes.numpy(), rtol=1e-5)
    np.testing.assert_allclose(rows[:, 1], codes.mean(1).numpy(), rtol=1e-4)

    # 複素数は実部と虚部
    curve = evaluation(run_dir, "use_3_2")
    assert curve["epoch"] == evaluation(run_dir, "terms")["epoch"]
    assert (curve["kind"], curve["x"]) == ("curve", "番号")
    assert "テスト用の 2 件目" in curve["description"]
    assert [row["信号 (実部)"] for row in curve["rows"]] == pytest.approx(
        restored[1, 0, 0].tolist(), rel=1e-5
    )
    assert [row["信号 (虚部)"] for row in curve["rows"]] == pytest.approx(
        image[1, 0, 0].tolist()
    )

    # 重みを掛けた条件も, 書いたままの値 (0 か 0.5)
    pixels = np.asarray(Image.open(sample(run_dir, "use_4")[1]).convert("L"))
    np.testing.assert_allclose(
        pixels[132 + 8::16, 8:128:16] / 255,
        0.5 * (restored[0, 0].numpy() < 0.5), atol=0.02
    )


def test_progress_and_solve_uses(tmp_path: Path) -> None:
    """
    使う値を学習の進み具合が 1 のときの値で計算することと, 件ごとに解いた方程式
    の答えが, 直接解いた値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    tensors = {split: {"A": 3 * torch.eye(3) + 0.3 * torch.randn(count, 3, 3),
                       "b": torch.randn(count, 3)}
               for split, count in (("train", 12), ("test", 7))}
    definition = {
        "models": {"F": {}},
        "values": {"解": "solve(A, F(b))",
                   "混ぜた": "progress * 解 + (1 - progress) * b"},
        "terms": {"誤差": {"formula": "mse(混ぜた, b)"}},
        "uses": {"直に": {"formula": "progress * 解", "beside": ["混ぜた"]},
                 "途中": {"formula": "at(混ぜた, progress=0.5)"},
                 "ゆらした": {"formula": "0 * 解 + uniform_noise(b)"}}
    }
    composer, run_dir = learn(tmp_path, definition, {"F": nn.Linear(3, 3)},
                              tensors=tensors, epochs=1, batch_size=5)
    tables, b = tensors["test"]["A"], tensors["test"]["b"]
    with torch.no_grad():
        solved = torch.linalg.solve(
            tables, composer.model.networks["F"](b)[:, :, None]
        )[:, :, 0]
    rows = table(run_dir, "use_1")[1]
    np.testing.assert_allclose(rows[:, 1:4], solved.numpy(), atol=1e-5)
    np.testing.assert_allclose(rows[:, 4:], solved.numpy(), atol=1e-5)
    rows = table(run_dir, "use_2")[1]
    np.testing.assert_allclose(rows[:, -3:], (0.5 * (solved + b)).numpy(),
                               atol=1e-5)
    rows = table(run_dir, "use_3")[1][:, -3:]
    assert rows.min() >= 0 and rows.max() < 1 and len(np.unique(rows)) == 21


def test_drawn_and_loop_uses(tmp_path: Path) -> None:
    """
    雑音から作る値と, 繰り返しで進む値の見本を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    nets = {"G": nn.Linear(2, 2)}
    points = torch.randn(40, 2)
    definition = {
        "models": {"G": {}},
        "values": {"作った": "G(normal(32, 2))"},
        "loops": {"進む": {"steps": 20, "state": {
            "s": {"start": "x", "next": "s + 0.1 * G(s)"}
        }}},
        "terms": {"差": {"formula": "mean(dist(作った, x)) + mean(s**2)"}},
        "uses": {"点": {"formula": "G(normal(件数, 2))", "beside": ["x"]},
                 "決めた数": {"formula": "作った"},
                 "道のり": {"formula": "s"}}
    }
    composer, run_dir = learn(
        tmp_path, definition, nets,
        tensors={"train": {"x": points}, "test": {"x": points[:7]}}, epochs=1
    )
    # 件数はデータの件とそろえ, 式に数を書いた値は書いた数まで
    head, rows = table(run_dir, "use_1")
    assert head == ["件", "x 1", "x 2", "点 1", "点 2"] and len(rows) == 7
    assert "点は作った 1〜7 件目、xはテスト用の" in (
        sample(run_dir, "use_1")[0]["caption"]
    )
    assert len(table(run_dir, "use_2")[1]) == 32

    # 時刻の軸が前にあっても, 1 件ごとの道のりになる
    curve = evaluation(run_dir, "use_3_3")
    assert curve["columns"] == ["番号", "道のり 1", "道のり 2"]
    assert len(curve["rows"]) == 21
    assert curve["rows"][0]["道のり 2"] == pytest.approx(float(points[2, 1]))
    state = points[2]
    with torch.no_grad():
        for _ in range(20):
            state = state + 0.1 * composer.model.networks["G"](state)
    assert curve["rows"][-1]["道のり 1"] == pytest.approx(float(state[0]),
                                                      rel=1e-4)


def test_place_uses(tmp_path: Path) -> None:
    """
    座標から決まる値を, 格子の図と点ごとの表にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    nets = {"u": nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))}
    definition = {
        "places": {"x": [0, 1], "t": [0, 2],
                   "p": {"low": -1, "high": 1, "size": 2}},
        "models": {"u": {}}, "points": 32, "steps": 2, "check_points": 32,
        "values": {"答え": "x * t", "v": "u(cat(x, t, p, dim=1))"},
        "terms": {"差": {"formula": "mse(v, 答え)"}},
        "uses": {"値": {"formula": "v", "beside": ["答え"]}}
    }
    composer, run_dir = learn(tmp_path, definition, nets, epochs=1)
    head, rows = table(run_dir, "use_1_values")
    assert head == ["x", "t", "答え", "値"] and len(rows) == 128 ** 2
    np.testing.assert_allclose(rows[:, 2], rows[:, 0] * rows[:, 1], atol=1e-5)
    given = torch.tensor(rows[[5, 700], :2], dtype=torch.float32)
    given = torch.cat([given, torch.zeros(2, 2)], dim=1).requires_grad_()
    out = composer.model.networks["u"](given)
    np.testing.assert_allclose(rows[[5, 700], 3], out.detach()[:, 0],
                               rtol=1e-4)
    item, path = sample(run_dir, "use_1")
    caption = item["caption"]
    assert "p 1 が 0、p 2 が 0 のとき" in caption
    assert "縦が x (上ほど大きい)、横が t" in caption
    assert "左から 答え、値" in caption

    # 答えの x * t は, 右上が一番大きく, 左と下の端が一番小さい
    pixels = np.asarray(Image.open(path).convert("L")).astype(int)
    assert pixels.shape == (128, 2 * 128 + 4)
    assert (pixels[:, 128:132] == 255).all()
    answer = pixels[:, :128]
    assert answer[0, 127] == answer.max() > answer[127, 127] + 50


def test_slope_uses(tmp_path: Path) -> None:
    """
    場所を決めた座標は動かさず, 微分した値も残せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    nets = {"u": nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))}
    definition = {
        "places": {"x": [0, 1], "t": [0, 2]}, "points": 32, "steps": 2,
        "models": {"u": {"inputs": ["both"]}},
        "values": {"both": "cat(x, t, dim=1)"},
        "terms": {"差": {"formula": "mean((u - x * t)**2)"}},
        "uses": {"端の傾き": {"formula": "at(d(u, x), x=0)"}}
    }
    composer, run_dir = learn(tmp_path, definition, nets, epochs=1)
    # 微分は使う値の式だけにあるので, 学習では計算しない
    assert not composer.composition.sloped
    curve = evaluation(run_dir, "use_1")
    assert (curve["columns"], curve["x"]) == (["t", "端の傾き"], "t")
    row = curve["rows"][30]
    given = torch.tensor([[0.0, row["t"]]], requires_grad=True)
    out = composer.model.networks["u"](given).sum()
    slope = torch.autograd.grad(out, given)[0][0, 0]
    assert row["端の傾き"] == pytest.approx(float(slope), rel=1e-4)


def test_unknown_uses(tmp_path: Path) -> None:
    """
    求めた値だけから決まる値を, 全て残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"shape": [3, 2], "low": 0, "high": 1},
                     "力": {"shape": [20], "low": -1, "high": 1},
                     "形": {"shape": [16, 16], "low": 0, "high": 1}},
        "terms": {"大きさ": {
            "formula": "mean((p - 0.5)**2) + mean((力 - 0.2)**2) + mean(形**2)"
        }},
        "uses": {"場所": {"formula": "100 * p"},
                 "速さ": {"formula": "cumsum(力)", "beside": ["力", "p"]},
                 "模様": {"formula": "形"}, "一番": {"formula": "max(p)"}}
    }
    composer, run_dir = learn(tmp_path, definition, epochs=2)
    found = composer.model.unknowns.actual()
    head, rows = table(run_dir, "use_1")
    assert head == ["番号", "場所 1", "場所 2"]
    np.testing.assert_allclose(rows[:, 1:], 100 * found["p"].detach().numpy(),
                               rtol=1e-5)

    # 行の数が同じ値は, 1 つの図と表に並べる
    head, rows = table(run_dir, "use_2")
    assert head == ["番号", "力", "速さ"] and len(rows) == 20
    np.testing.assert_allclose(rows[:, 1].cumsum(), rows[:, 2], atol=1e-5)
    curve = evaluation(run_dir, "use_2")
    assert (curve["kind"], curve["columns"]) == ("curve", head)
    assert table(run_dir, "use_2_beside_1")[0] == ["番号", "p 1", "p 2"]
    assert sample(run_dir, "use_3_picture")[0]["kind"] == "image"
    item, path = sample(run_dir, "use_3")
    np.testing.assert_allclose(np.load(path), found["形"].detach().numpy())
    assert "模様 = 形。16 × 16 の" in item["caption"]
    assert table(run_dir, "use_4")[1].shape == (1, 2)


def test_searched_uses(tmp_path: Path) -> None:
    """
    試しながら探す課題でも, 使う値の見本を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = {"train": {"値段": torch.tensor([6.0, 10.0, 12.0]),
                         "重さ": torch.tensor([1.0, 2.0, 3.0])}}
    definition = {
        "unknowns": {"入れる": {"shape": [3], "binary": True}},
        "terms": {"利益": {"formula": "-sum(値段 * 入れる)"},
                  "重さ": {"formula": "sum(重さ * 入れる) <= 5"}},
        "search": {"budget": 200},
        "uses": {"入れる物": {"formula": "入れる"}}
    }
    definition["terms"]["上限"] = definition["terms"].pop("重さ")
    _, run_dir = learn(tmp_path, definition, tensors={
        **tensors, "test": tensors["train"]
    }, epochs=1)
    np.testing.assert_array_equal(table(run_dir, "use_1")[1],
                                  [[1, 0], [2, 1], [3, 1]])
    assert "最良とは限りません" in sample(run_dir, "use_1")[0]["caption"]


# 物を選んで袋に入れる課題. 回る順番も決める
PACKING = {
    "unknowns": {"入れる": {"shape": [6], "binary": True,
                         "rows": ["本", "鍋", "傘", "茶", "靴", "紙"]},
                "順番": {"order": 6}, "幅": {"low": 0, "high": 1}},
    "terms": {"利益": {"formula": "0.001 * mean(cumsum(重さ[順番])) + 幅^2 - "
                                "sum(値段 * 入れる)"},
              "上限": {"formula": "sum(重さ * 入れる) <= 7"}},
    "search": {"budget": 100}
}
GOODS = {"値段": torch.tensor([6.0, 10.0, 12.0, 3.0, 8.0, 1.0]),
         "重さ": torch.tensor([1.0, 2.0, 3.0, 1.0, 4.0, 2.0]),
         "大きさ": torch.arange(12.0).reshape(6, 2)}


def test_answers_beside_data(tmp_path: Path) -> None:
    """
    求める値の行とデータの件が対応する課題で, 求めた値の横にデータの列を並べた
    表が残り, 値がどちらも同じ件のものになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {**PACKING, "values": {
        "順位": "argsort(順番)", "全体": "sum(cumsum(重さ[順番]))"
    }, "uses": {
        "入れる物": {"formula": "入れる", "beside": [
            "値段", "重さ", "sum(重さ * 入れる)"
        ]},
        "払う値段": {"formula": "値段 * 入れる"},
        "合計": {"formula": "sum(値段 * 入れる)"},
        "割合": {"formula": "値段 / sum(値段)", "beside": []},
        "回る順": {"formula": "順番", "beside": ["重さ[順番]"]},
        "並べた値段": {"formula": "値段[順番]"},
        "着く時刻": {"formula": "cumsum(重さ[順番])[argsort(順番)]",
                 "beside": ["値段"]},
        "二倍": {"formula": "2 * 値段"},
        "回る番": {"formula": "順位", "beside": ["値段"]},
        "分け前": {"formula": "値段 * 全体 + 順位"},
        "安い順": {"formula": "sort(値段)", "beside": ["値段", "入れる"]}
    }}, tensors={"train": GOODS, "test": GOODS}, epochs=1)
    answer = composer.model.unknowns.actual()
    kept, order = answer["入れる"].numpy(), answer["順番"].numpy()
    price, weight = GOODS["値段"].numpy(), GOODS["重さ"].numpy()

    # 求める値の行に付けた名前も並ぶ
    item, path = sample(run_dir, "use_1")
    with path.open(encoding="utf-8-sig") as file:
        lines = list(csv.reader(file))
    assert lines[0] == ["件 (0 から)", "名前", "値段", "重さ", "入れる物"]
    assert [line[1] for line in lines[1:]] == (
        PACKING["unknowns"]["入れる"]["rows"]
    )
    np.testing.assert_allclose(
        [[float(cell) for cell in line[2:]] for line in lines[1:]],
        np.stack([price, weight, kept], 1)
    )
    assert "1 行が 1 件です (テスト用の全 6 件)。求めた値も、" in (
        item["caption"]
    )

    # 全体で 1 つになる値は, 決まった 1 つの値として残す
    total = table(run_dir, "use_1_beside_1")[1]
    np.testing.assert_allclose(total, [[0, (weight * kept).sum()]])
    np.testing.assert_allclose(table(run_dir, "use_3")[1],
                               [[0, (price * kept).sum()]])
    assert "テスト用の 6 件を全て使って計算した値です" in (
        sample(run_dir, "use_3")[0]["caption"]
    )
    head, rows = table(run_dir, "use_2")
    assert head == ["件 (0 から)", "値段", "払う値段"]
    np.testing.assert_allclose(rows[:, 2], price * kept)
    np.testing.assert_allclose(table(run_dir, "use_4")[1][:, 1],
                               price / price.sum(), rtol=1e-6)

    # 順番の並びの値には, 件の順の値を黙って並べない
    head, rows = table(run_dir, "use_5")
    assert head == ["番号 (0 から)", "重さ[順番]", "回る順"]
    np.testing.assert_allclose(rows[:, 1:], np.stack([weight[order], order],
                                                     1))
    assert "重さ[順番]は、テスト用の 6 件を" in (
        sample(run_dir, "use_5")[0]["caption"]
    )
    assert table(run_dir, "use_6")[0] == ["番号 (0 から)", "並べた値段"]
    head, rows = table(run_dir, "use_7")
    assert head == ["件 (0 から)", "値段", "着く時刻"]
    np.testing.assert_allclose(rows[order, 2], weight[order].cumsum())
    assert table(run_dir, "use_8")[0] == ["件 (0 から)", "値段", "二倍"]
    head, rows = table(run_dir, "use_9")
    assert head == ["件 (0 から)", "値段", "回る番"]
    np.testing.assert_allclose(rows[order, 2], range(6))
    assert table(run_dir, "use_10")[0] == ["件 (0 から)", "値段", "分け前"]

    # 並べ替えた値と並べた表を, 1 行が 1 件とは言わない
    head, rows = table(run_dir, "use_11")
    assert head == ["番号 (0 から)", "値段", "入れる", "安い順"]
    np.testing.assert_allclose(rows[:, 3], np.sort(price))
    assert "1 行が 1 件" not in sample(run_dir, "use_11")[0]["caption"]


@pytest.mark.parametrize("use, words", [
    ({"formula": "順番", "beside": ["値段"]}, "値段[順番]、件ごとの順位は"),
    ({"formula": "値段", "beside": ["順番"]}, "行の意味が違う"),
    ({"formula": "入れる", "beside": ["値段[順番]", "重さ"]}, "行の意味が違う"),
    ({"formula": "入れる[:4]", "beside": ["値段"]},
     "beside の「値段」: 「答え」は 4 行、これは 6 行で"),
    ({"formula": "値段 * 入れる[:4]"}, "計算できません"),
    ({"formula": "入れる", "beside": ["値だん"]},
     "beside の「値だん」: 値だん という名前がありません")
])
def test_answer_errors(use: dict, words: str) -> None:
    """
    求める値と行の合わないデータの組を, 探す前に止めることを確かめる関数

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
    errors = definition_errors({**PACKING, "uses": {"答え": use}},
                               tensors={"train": GOODS, "test": GOODS})
    assert len(errors) == 1 and "「答え」" in errors[0], errors
    assert words in errors[0], errors


# 行がデータの件と対応するかを確かめる課題. 緯度と経度で回る順を決める, 荷物を車
# に載せる (荷物も車も 6), 一番重い車を軽くする (どの車も同じ重さになる), 人に
# 仕事を 1 つずつ割り当てる, 時刻ごとに充電する
ANSWERS = {
    "回る": {
        "unknowns": {"順番": {"order": 6}},
        "terms": {"道のり": {"formula": (
            "sum(((緯度[順番] - roll(緯度[順番], 1))^2 + (経度[順番] - "
            "roll(経度[順番], 1))^2)^0.5)"
        )}}
    },
    "載せる": {
        "unknowns": {"車": {"shape": [6], "choice": 6},
                    "上限": {"shape": [6], "low": 0, "high": 900}},
        "constants": {"容量": "300 + arange(6)"},
        "terms": {"上限の合計": {"formula": "sum(上限)"},
                  "守る": {"formula": "sum_at(荷物, 車, 6) <= 上限"},
                  "容量まで": {"formula": "sum_at(荷物, 車, 6) <= 容量"}}
    },
    "分ける": {
        "unknowns": {"車": {"shape": [6], "choice": 6}},
        "terms": {"一番重い車": {"formula": "max(sum_at(荷物, 車, 6))"}},
        "search": {"budget": 4000}
    },
    "割り当てる": {
        "unknowns": {"仕事": {"order": 6}},
        "terms": {"費用": {"formula": "sum(費用[arange(6), 仕事])"}}
    },
    "充電する": {
        "unknowns": {"充電": {"shape": [6], "low": 0, "high": 3}},
        "terms": {"電気代": {"formula": "sum(荷物 * 充電)"},
                  "足りる": {"formula": "cumsum(充電 - 0.001 * 荷物) >= 0"}}
    },
    "拠点を開く": {
        "unknowns": {"開く": {"shape": [6], "binary": True},
                    "担当": {"shape": [6], "choice": 6}},
        "constants": {"固定費": [20, 5, 9, 14, 7, 30]},
        "terms": {
            "運ぶ": {"formula": "sum(荷物 * 費用[arange(6), 担当])"},
            "開ける": {"formula": "sum(固定費 * 開く)"},
            "開いた所": {"formula": "開く[担当] >= 1"}
        }
    },
    "車を出す": {
        "unknowns": {"車": {"shape": [6], "choice": 6},
                    "出す": {"shape": [6], "binary": True}},
        "constants": {
            f"c{index}": f"{index + 1} + arange(6)^{index + 1}"
            for index in range(6)
        },
        "terms": {
            "費用": {"formula": "sum(荷物 * (c0 + c1 * c2)[車]) + "
                              "sum((c3 + c4 * c5) * 出す)"},
            "出した車": {"formula": "sum_at(荷物, 車, 6) <= 700 * 出す"}
        }
    },
    "仕事を頼む": {
        "unknowns": {"担当": {"shape": [6], "choice": 6}},
        "terms": {"払う": {"formula": "sum(荷物 * 緯度[担当])"}}
    }
}
PLACED = {
    "緯度": torch.tensor([35.681, 35.690, 35.658, 35.710, 35.665, 35.698]),
    "経度": torch.tensor([139.767, 139.7, 139.745, 139.811, 139.73, 139.774]),
    "荷物": torch.tensor([100.01, 100.02, 100.05, 100.03, 100.04, 100.0]),
    "同じ": torch.full((6,), 2.0),
    "費用": torch.tensor([
        [9.0, 1.0, 9.0, 9.0, 9.0, 9.0], [9.0, 9.0, 1.0, 9.0, 9.0, 9.0],
        [9.0, 9.0, 9.0, 1.0, 9.0, 9.0], [9.0, 9.0, 9.0, 9.0, 1.0, 9.0],
        [9.0, 9.0, 9.0, 9.0, 9.0, 1.0], [1.0, 9.0, 9.0, 9.0, 9.0, 9.0]
    ])
}


def passed(way: str) -> dict:
    """
    同じ表を, 分割に分けたデータか, 分けずに毎回渡す値にする関数

    Parameters
    ----------
    way: str
        tensors (分割に分ける) か given (毎回渡す. 画面から書き出した課題の渡し
        方)

    Returns
    ----------
    values: dict
        学習の関数に渡す名前と値
    """
    values = {"given": PLACED} if way == "given" else {
        "tensors": {"train": PLACED, "test": PLACED}
    }

    return values


@pytest.mark.parametrize("way", ["tensors", "given"])
@pytest.mark.parametrize("problem, formula, beside, matched", [
    ("回る", "順番", "緯度[順番]", False), ("回る", "順番", "同じ[順番]", False),
    ("回る", "argsort(順番)", "緯度", True),
    ("回る", "緯度[順番]", None, False),
    ("分ける", "sum_at(荷物, 車, 6)", "荷物", False),
    ("分ける", "sum_at(同じ, 車, 6)", "同じ", False),
    ("載せる", "車", "荷物", True), ("載せる", "上限", "荷物", False),
    ("載せる", "容量[車]", "荷物", True), ("載せる", "容量", "荷物", False),
    ("割り当てる", "仕事", "荷物", True),
    ("割り当てる", "費用[arange(6), 仕事]", "荷物", True),
    ("割り当てる", "argsort(仕事)", "荷物", False),
    ("割り当てる", "mean(費用, dim=0)", "荷物", False),
    ("充電する", "充電", "荷物", True), ("充電する", "荷物 * 充電", None, True),
    ("充電する", "cumsum(充電)", "荷物", False),
    ("拠点を開く", "開く", "荷物", False),
    ("拠点を開く", "固定費 * 開く", "荷物", False),
    ("拠点を開く", "担当", "荷物", True),
    ("拠点を開く", "開く[担当]", "荷物", True),
    ("車を出す", "出す", "荷物", False), ("車を出す", "車", "荷物", True),
    ("車を出す", "c0 * 出す", "荷物", False),
    # 緯度は人ごと, 荷物は仕事ごとの値で, 1 行が 1 件の表ではない
    ("仕事を頼む", "担当", "緯度", False)
])
def test_rows_of_items(
    tmp_path: Path, problem: str, formula: str, beside: Optional[str],
    matched: bool, way: str
) -> None:
    """
    値の行がデータの件と対応するときだけ, 1 行が 1 件と書くことを確かめる関数

    件の数とほかの物の数が同じ課題, 決まっている値の種類が多い課題, 大きさに比べ
    て差の小さい緯度や重さ, 全ての行が同じ値になるデータでも, 取り違えないことを
    見る

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    problem: str
        課題の名前
    formula: str
        使う値の式
    beside: Optional[str]
        横に並べる式 (None なら書かない)
    matched: bool
        1 行が 1 件か
    way: str
        データの渡し方

    Returns
    ----------
    None
    """
    use = {"formula": formula, **({} if beside is None else {
        "beside": [beside]
    })}
    composer, run_dir = learn(tmp_path, {
        "search": {"budget": 30}, **ANSWERS[problem], "uses": {"答え": use}
    }, epochs=1, **passed(way))
    head, rows = table(run_dir, "use_1")
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert ("1 行が 1 件です" in caption) == matched, caption
    assert ("テスト用の" in caption) == (way == "tensors"), caption

    # 番号の答えと読み違えないように, 番号を求める課題は表も 0 から数える
    first = 1 if problem == "充電する" else 0
    title = "件" if matched else "番号"
    assert head[0] == (title if first else f"{title} (0 から)"), head
    assert rows[:, 0].tolist() == [first + index for index in range(6)]
    if matched:
        assert ("1〜6 件目" if first else "全 6 件") in caption, caption

    # 表の値は, 答えとデータから直に計算した値と同じ
    answer = {name: value.numpy() for name, value
              in composer.model.unknowns.actual().items()}
    data = {name: value.numpy() for name, value in PLACED.items()}
    if formula in answer:
        np.testing.assert_allclose(rows[:, -1], answer[formula])
    if beside in data:
        np.testing.assert_allclose(rows[:, -2], data[beside], rtol=1e-6)
    if problem == "分ける":
        np.testing.assert_allclose(rows[:, -1], rows[0, -1], rtol=1e-3)
    if formula.startswith("費用["):
        np.testing.assert_allclose(
            rows[:, -1], data["費用"][np.arange(6), answer["仕事"]]
        )


@pytest.mark.parametrize("way", ["tensors", "given"])
def test_names_in_uses(tmp_path: Path, way: str) -> None:
    """
    使う値の表でも, 順番と番号の横に, 番号が指すものの名前を並べることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    way: str
        データの渡し方

    Returns
    ----------
    None
    """
    people = ["佐藤", "鈴木", "田中", "高橋", "伊藤", "渡辺"]
    definition = {
        **ANSWERS["拠点を開く"], "search": {"budget": 30},
        "uses": {"答え": {"formula": "担当", "beside": ["荷物"]},
                 "始めの 1 つ": {"formula": "担当[:1]"}}
    }
    definition["unknowns"] = {
        **definition["unknowns"],
        "担当": {"shape": [6], "choice": 6, "names": people}
    }
    composer, run_dir = learn(tmp_path, definition, epochs=1, **passed(way))
    with open(sample(run_dir, "use_1")[1], encoding="utf-8-sig",
              newline="") as file:
        head, *rows = csv.reader(file)
    assert head == ["件 (0 から)", "荷物", "答え", "答え (名前)"]
    answer = composer.model.unknowns.actual()["担当"].tolist()
    assert [row[2:] for row in rows] == [
        [str(index), people[index]] for index in answer
    ]
    caption = sample(run_dir, "use_1")[0]["caption"]
    where = "テスト用の全 6 件" if way == "tensors" else "全 6 件"
    assert f"1 行が 1 件です ({where})。" in caption, caption

    # 求める値を使って計算した値には, 名前を付けない
    assert table(run_dir, "use_2")[0] == ["番号 (0 から)", "始めの 1 つ"]


@pytest.mark.parametrize("values, text", [
    ((1,), "1 件目"), ((4,), "1〜4 件目"), ((1, 2), "3 件目"),
    ((7, None, 0, 7), "全 7 件"), ((200, None, 0, 1500), "始めの 200 件"),
    ((1, 2, 0, 7), "0 から数えて 2 番の件"), ((4, None, 0), "4 件")
])
def test_items_text(values: tuple, text: str) -> None:
    """
    どの件かの文が, 件を何から数えるかで変わることを確かめる関数

    Parameters
    ----------
    values: tuple
        件の数, 1 件だけのときの番号, 何から数えるか, データの件の数
    text: str
        文

    Returns
    ----------
    None
    """
    assert items_text(*values) == text


@pytest.mark.parametrize("way", ["tensors", "given"])
@pytest.mark.parametrize("problem, formula, beside, words", [
    ("回る", "緯度[順番]", "緯度", "並べた順の値は 緯度[順番]、件ごとの順位は"),
    ("回る", "順番", "荷物", "並べた順の値は 荷物[順番]、件ごとの順位は"),
    ("回る", "2 * 荷物", "順番", "並べた順の値は (2 * 荷物)[順番]、")
])
def test_reordered_rows(
    problem: str, formula: str, beside: str, words: str, way: str
) -> None:
    """
    順番に並べた値と件の順の値の組を, 並べようとしたデータの名前の入った直し方
    と一緒に, 探す前に止めることを確かめる関数

    Parameters
    ----------
    problem: str
        課題の名前
    formula: str
        使う値の式
    beside: str
        横に並べる式
    words: str
        文に入る言葉
    way: str
        データの渡し方

    Returns
    ----------
    None
    """
    errors = definition_errors({
        **ANSWERS[problem], "search": {"budget": 30},
        "uses": {"答え": {"formula": formula, "beside": [beside]}}
    }, **passed(way))
    assert len(errors) == 1 and words in errors[0], errors


@pytest.mark.parametrize("way", ["tensors", "given"])
@pytest.mark.parametrize("formula, beside, matched", [
    ("割合", "利回り", True), ("割合 * 利回り", None, True),
    # 期ごとの上限は, 銘柄と同じ 6 つでも, 銘柄の順の値ではない
    ("上限", "利回り", False), ("cumsum(割合)", "利回り", False)
])
def test_rows_of_solved_items(
    tmp_path: Path, formula: str, beside: Optional[str], matched: bool,
    way: str
) -> None:
    """
    勾配で解く配分の課題でも, 求めた割合の横に銘柄ごとのデータを並べ, 1 行が 1
    件かを取り違えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    formula: str
        使う値の式
    beside: Optional[str]
        横に並べる式 (None なら書かない)
    matched: bool
        1 行が 1 件か
    way: str
        データの渡し方

    Returns
    ----------
    None
    """
    returns = torch.tensor([0.02, 0.09, 0.03, 0.05, 0.01, 0.06])
    data = {"利回り": returns, "危険": returns.sqrt()}
    use = {"formula": formula, **({} if beside is None else {
        "beside": [beside]
    })}
    _, run_dir = learn(tmp_path, {
        "unknowns": {"割合": {"shape": [6], "low": 0, "high": 1},
                    "上限": {"shape": [6], "low": 0, "high": 1}},
        "terms": {
            "差": {"formula": "mean((割合 - 10 * 利回り)^2)"},
            "期": {"formula": "mean((上限 - sum(危険 * 割合))^2)"}
        },
        "uses": {"答え": use}
    }, epochs=600, rate=0.03, **({"given": data} if way == "given" else {
        "tensors": {"train": data, "test": data}
    }))
    rows = table(run_dir, "use_1")[1]
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert ("1 行が 1 件です" in caption) == matched, caption
    share, answer = 10 * returns.numpy(), rows[:, -1]
    if matched:
        np.testing.assert_allclose(rows[:, -2], returns, rtol=1e-6)
        np.testing.assert_allclose(
            answer, share if formula == "割合" else share * returns.numpy(),
            atol=2e-3
        )


@pytest.mark.parametrize("formula", ["遠さ", "遠さ / sum(遠さ)", "店"])
def test_all_handed_rows_are_kept(tmp_path: Path, formula: str) -> None:
    """
    毎回渡す表が長くても, 答えの表を途中で切らずに全ての行を残すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    formula: str
        使う値の式

    Returns
    ----------
    None
    """
    stores = torch.rand(450, 2, generator=torch.Generator().manual_seed(0))
    _, run_dir = learn(tmp_path, {
        "unknowns": {"倉庫": {"shape": [2], "low": 0, "high": 1}},
        "values": {"遠さ": "sum((店 - 倉庫)^2 + 1e-6, dim=1)^0.5"},
        "terms": {"平均": {"formula": "mean(遠さ)"}},
        "uses": {"答え": {"formula": formula}}
    }, given={"店": stores}, epochs=1)
    assert len(table(run_dir, "use_1")[1]) == 450
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert "1 行が 1 件です (1〜450 件目)" in caption, caption


@pytest.mark.parametrize("given, places", [
    # 行の数がそろわない表と, 範囲の座標のある課題では, 今までどおり件とみなさない
    ({"店": torch.rand(6, 2), "上限": torch.ones(4)}, {}),
    ({"店": torch.rand(6, 2), "上限": torch.tensor(1.0)}, {}),
    ({"店": torch.rand(6, 2)}, {"t": [0, 1]})
])
def test_other_handed_values(
    tmp_path: Path, given: dict, places: dict
) -> None:
    """
    件とみなせない毎回渡す値は, 件の番号を付けずに残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    given: dict
        毎回渡す値
    places: dict
        範囲から引く座標

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {
        "places": places,
        "unknowns": {"倉庫": {"shape": [2], "low": 0, "high": 1}},
        "terms": {"平均": {"formula": "mean((店 - 倉庫)^2)" + (
            " + 0 * mean(t)" if places else ""
        )}},
        "uses": {"差": {"formula": "店 - 倉庫"}}
    }, given=given, epochs=1)
    head, rows = table(run_dir, "use_1")
    assert head[0] == "番号" and len(rows) == 6


def test_handed_values_in_drawn_uses(tmp_path: Path) -> None:
    """
    雑音から作る式に毎回渡す並びを混ぜても, 並びの長さを作る件の数と取り違えない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    center = torch.tensor([1.0, 2.0, 3.0])
    _, run_dir = learn(tmp_path, {
        "models": {"G": {}},
        "terms": {"差": {"formula": "mean(G(normal(64, 3) + 中心)^2)"}},
        "uses": {"作った値": {"formula": "G(normal(件数, 3) + 中心)"}}
    }, {"G": nn.Linear(3, 2)}, given={"中心": center}, epochs=1)
    head, rows = table(run_dir, "use_1")
    assert head[0] == "件" and len(rows) == LISTED


@pytest.mark.skipif(not torch.backends.mps.is_available(),
                    reason="Mac の GPU がある環境だけで確かめる")
def test_rows_of_items_on_gpu(tmp_path: Path) -> None:
    """
    倍精度の値を作れない Mac の GPU で学習しても, 求めた値の横にデータを並べた表
    を残せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {
        "unknowns": {"割合": {"shape": [6], "low": 0, "high": 1}},
        "terms": {"差": {"formula": "mean((割合 - 緯度 + 35)^2)"}},
        "uses": {"答え": {"formula": "割合", "beside": ["荷物"]}}
    }, given=PLACED, epochs=1, device="mps")
    assert "1 行が 1 件です" in sample(run_dir, "use_1")[0]["caption"]


def test_codes_beside_images(tmp_path: Path) -> None:
    """
    画像 1 枚ごとの潜在変数から戻した画像と元の画像を, 1 枚の絵に並べて残すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    images = torch.rand(9, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    network = nn.Sequential(nn.Linear(4, 64), nn.Unflatten(1, (1, 8, 8)))
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"z": {"shape": [9, 4]}}, "models": {"G": {}},
        "terms": {"戻す誤差": {"formula": "mse(G(z), image)"}},
        "uses": {"戻した画像": {"formula": "G(z)", "beside": ["image"]}}
    }, {"G": network}, tensors={
        "train": {"image": images}, "valid": {"image": images[:5]}
    }, epochs=5)
    item, path = sample(run_dir, "use_1_picture")
    assert "上から image、戻した画像。左から 学習用の 1〜4 件目。" in (
        item["caption"]
    )
    assert Image.open(path).size[0] > Image.open(path).size[1]
    kept = np.load(sample(run_dir, "use_1")[1])
    with torch.no_grad():
        codes = composer.model.unknowns.actual()["z"]
        made = composer.model.networks["G"](codes)
    np.testing.assert_allclose(kept, made, atol=1e-5)


@pytest.mark.parametrize("formula, right", [
    ("sort(時刻)", False), ("argsort(時刻)", False),
    ("F(時刻) - sort(時刻, dim=0)", False), ("sort(波, dim=1)", True),
    ("F(時刻) + noise(時刻)", True)
])
def test_sorted_items(formula: str, right: bool) -> None:
    """
    データが始めから小さい順に並んでいても, 件の間で並べ替える式を止めることを
    確かめる関数

    Parameters
    ----------
    formula: str
        使う値の式
    right: bool
        1 件ずつ決まる式か

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    data = {"時刻": torch.linspace(0, 1, 12)[:, None],
            "波": torch.randn(12, 5)}
    if formula in ("sort(時刻)", "argsort(時刻)"):
        data["時刻"] = data["時刻"][:, 0]
        nets = {"F": nn.Linear(5, 5)}
        term = "mse(F(波), 波) + 0 * mean(時刻)"
    else:
        nets, term = {"F": nn.Linear(1, 1)}, "mse(F(時刻), 時刻) + 0 * mean(波)"
    errors = definition_errors({
        "models": {"F": {}}, "terms": {"差": {"formula": term}},
        "uses": {"答え": {"formula": formula, "beside": []}}
    }, nets, tensors={"train": data, "test": data})
    if right:
        assert errors == []
    else:
        assert len(errors) == 1 and "ほかの件の値も使って" in errors[0], errors


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("formula, right", [
    # 件の間で一番近い相手か, 一番遠い相手を選ぶ式
    ("max(S, dim=1)", False), ("max(-S, dim=1)", False),
    ("min(S, dim=1)", False), ("za - zb[argmax(S, dim=1)]", False),
    # 同じ値どうしを比べる式と, 一番大きい件や小さい件にそろえる式
    ("max(h @ transpose(h), dim=1)", False),
    ("max(P(h) @ transpose(P(h)), dim=1)", False),
    ("exp(h) / max(exp(h), dim=0)", False),
    ("exp(h) / min(exp(h), dim=0)", False),
    # 1 件の中だけで選ぶ式
    ("max(za * zb, dim=1)", True), ("sort(h, dim=1)", True),
    ("sum(S * eye(件数), dim=1)", True), ("P(h + noise(h))", True)
])
def test_rows_chosen_among_items(
    formula: str, right: bool, paired: bool
) -> None:
    """
    選ばれた相手がたまたま自分自身でも, 件の間で選ぶ式を止め, 1 件の中だけで選ぶ
    式は止めないことを確かめる関数

    Parameters
    ----------
    formula: str
        使う値の式
    right: bool
        1 件だけで計算しても同じ値になるか
    paired: bool
        公開のモデルのように, 学習の前から, どの件でも自分の組が一番近いか

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    data = {split: {name: torch.randn(size, 6, generator=generator)
                    for name in ("h", "g")}
            for split, size in (("train", 12), ("valid", 6), ("test", 6))}
    torch.manual_seed(0)
    nets = {"P": nn.Linear(6, 8), "Q": nn.Linear(6, 8)}
    if paired:
        nets["Q"].load_state_dict(nets["P"].state_dict())
        for values in data.values():
            values["g"] = values["h"].clone()
    errors = definition_errors({
        "models": {"P": {}, "Q": {}},
        "values": {"za": "P(h) / norm(P(h), dim=1, keepdim=True)",
                   "zb": "Q(g) / norm(Q(g), dim=1, keepdim=True)",
                   "S": "za @ transpose(zb)"},
        "terms": {"近づける": {
            "formula": "mean(logsumexp(S, dim=1) - sum(za * zb, dim=1))"
        }},
        "uses": {"値": {"formula": formula, "beside": []}}
    }, nets, tensors=data)
    if right:
        assert errors == []
    else:
        assert len(errors) == 1 and "ほかの件の値も使って" in errors[0], errors


def test_same_draws_beside(tmp_path: Path) -> None:
    """
    途中の量に乱数を使う課題で, 並べて見せる値が使う値の計算に使ったものと同じ
    乱数になり, 1 回に渡す件数より多くの件も残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    points = torch.randn(17, 2)
    definition = {
        "models": {"G": {}},
        "values": {"t": "sigmoid(noise(x[:, :1]))", "e": "noise(x)",
                   "xt": "sqrt(1 - t) * x + sqrt(t) * e"},
        "terms": {"差": {"formula": "mse(G(xt, t), e)"}},
        "uses": {"雑音": {"formula": "G(xt, t)",
                        "beside": ["x", "e", "xt", "t"]},
                 "同じ雑音": {"formula": "G(xt, t)"}}
    }

    class Guess(nn.Module):
        def __init__(self):
            super().__init__()
            self.line = nn.Linear(3, 2)

        def forward(self, value: torch.Tensor, time: torch.Tensor
                    ) -> torch.Tensor:
            """
            雑音を加えた点と時刻から, 雑音を当てる関数

            Parameters
            ----------
            value: torch.Tensor
                雑音を加えた点
            time: torch.Tensor
                時刻

            Returns
            ----------
            guess: torch.Tensor
                当てた雑音
            """
            return self.line(torch.cat([value, time], dim=1))

    composer, run_dir = learn(
        tmp_path, definition, {"G": Guess()}, epochs=1, batch_size=3,
        tensors={"train": {"x": points}, "test": {"x": points[:7]}}
    )
    head, rows = table(run_dir, "use_1")
    assert head == ["件", "x 1", "x 2", "e 1", "e 2", "xt 1", "xt 2", "t",
                    "雑音 1", "雑音 2"]
    x, e, xt, t, guess = np.split(rows[:, 1:], [2, 4, 6, 7], axis=1)
    np.testing.assert_allclose(x, points[:7].numpy(), rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(1 - t) * x + np.sqrt(t) * e, xt,
                               atol=1e-5)
    given = torch.tensor(np.hstack([xt, t]), dtype=torch.float32)
    with torch.no_grad():
        out = composer.model.networks["G"].line(given)
    np.testing.assert_allclose(guess, out.numpy(), atol=1e-5)

    # 測る値と同じ乱数なので, 表から計算した値は残した値と同じ
    row = evaluation(run_dir, "terms")["rows"][0]
    assert ((guess - e) ** 2).mean() == pytest.approx(row["value"], rel=1e-4)

    # beside を省いても同じ
    head, rows = table(run_dir, "use_2")
    assert head == ["件", "xt 1", "xt 2", "同じ雑音 1", "同じ雑音 2"]
    np.testing.assert_allclose(rows[:, 1:3], xt, atol=1e-5)
    np.testing.assert_allclose(rows[:, 3:], guess, atol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_small_batches(tmp_path: Path, batch_size: int) -> None:
    """
    1 回に渡す件数が少なくても, 見本に全ての件を残し, ほかの件の値に依る式を
    止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    batch_size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    tensors = image_tensors()
    definition = {**IMAGES, "uses": {"縮めた数": {
        "formula": "E(image)", "beside": ["image[:, 0, 0]", "G(E(image))"]
    }}}
    composer, run_dir = learn(tmp_path, definition, image_nets(), epochs=1,
                              tensors=tensors, batch_size=batch_size)
    image = tensors["test"]["image"]
    with torch.no_grad():
        codes = composer.model.networks["E"](image)
    head, rows = table(run_dir, "use_1")
    assert len(head) == 1 + 8 + 3
    np.testing.assert_allclose(rows[:, -3:], codes.numpy(), rtol=1e-4)
    assert "縮めた数 = E(image)。1 行が 1 件です (テスト用の 1〜6 件目)" in (
        sample(run_dir, "use_1")[0]["caption"]
    )

    # 1 件しか無い分割があっても, ほかの分割で確認
    tensors["test"] = {"image": image[:1]}
    for text, words in (("E(image) - mean(E(image), dim=0)", "ほかの件の値も"),
                        ("mean(E(image), dim=0)", "件ごとの値になりません")):
        definition["uses"] = {"答え": {"formula": text}}
        errors = definition_errors(definition, image_nets(), tensors)
        assert len(errors) == 1 and words in errors[0]


def test_sequence_uses(tmp_path: Path) -> None:
    """
    長さの違う列と, 学習の前に作り替えて足した値も, 使う値の式で使えることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = split_questions(16, answer=lambda digit, _: [digit])
    definition = {
        "sequences": TEXT, "models": {"lm": {"inputs": INPUTS}},
        "terms": {"次": {"formula": "ce(lm, text_labels)"}},
        "uses": {"次の番号": {"formula": "argmax(lm, dim=-1)"},
                 "答えの確からしさ": {"formula": "logp(lm, text_labels)",
                              "beside": ["length", "pick(lm)[:, 0]"]}}
    }
    composer, run_dir = learn(tmp_path, definition, {"lm": Reader()},
                              tensors=tensors, epochs=1, batch_size=3,
                              remake=counted)
    network = composer.model.networks["lm"].eval()
    texts = [[*ask, *say] for ask, say in zip(tensors["test"]["ask"],
                                              tensors["test"]["say"])]
    rows = table(run_dir, "use_1")[1][:, 1:]
    head, scores = table(run_dir, "use_2")
    assert head == ["件", "length", "pick(lm)[:, 0]", "答えの確からしさ"]
    assert len(rows) == len(scores) == len(texts)
    for index, text in enumerate(texts):
        # 入力は最後の番号を除いた列, 正解は 1 つ先の番号
        given = torch.tensor([text[:-1]])
        with torch.no_grad():
            logits = network(torch.ones_like(given), given)["logits"][0]
        assert rows[index, :len(given[0])].tolist() == (
            logits.argmax(-1).tolist()
        )
        assert scores[index, 1] == len(given[0])
        wanted = sum(
            float(logits.log_softmax(-1)[place - 1, text[place]])
            for place in range(len(tensors["test"]["ask"][index]), len(text))
        )
        assert scores[index, 3] == pytest.approx(wanted, rel=1e-3)


def road_splits(count: int = 7) -> dict:
    """
    大きさの違う道の網を, 分割ごとに作る関数

    Parameters
    ----------
    count: int = 7
        網の数

    Returns
    ----------
    tensors: dict
        分割の名前から, 網を 1 件とするデータ. 大きさは網ごとの頂点の数, 所属は
        頂点がどの網のものか
    """
    tensors = {}
    for seed, split in enumerate(("train", "valid", "test")):
        roads = networks_of_roads(count, 4, 9, seed)
        sizes = [len(item) for item in roads["答え"].values]
        tensors[split] = {
            **roads, "大きさ": torch.tensor(sizes),
            "所属": Rows([torch.zeros(size, dtype=torch.long)
                          for size in sizes], [1] * count)
        }

    return tensors


def test_graph_uses(tmp_path: Path) -> None:
    """
    1 枚のグラフを 1 件とするデータの, グラフごとの値が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = road_splits()
    definition = {**GUESS, "uses": {"平均の道のり": {
        "formula": "sum_at(答え, 所属, 大きさ) / 大きさ", "beside": ["大きさ"]
    }}}
    _, run_dir = learn(tmp_path, definition, {"L": nn.Linear(1, 1)},
                       tensors=tensors, epochs=1, batch_size=3)
    head, rows = table(run_dir, "use_1")
    assert head == ["件", "大きさ", "平均の道のり"]
    lengths = tensors["test"]["答え"].values
    np.testing.assert_allclose(rows[:, 2], [float(item.mean())
                                            for item in lengths], rtol=1e-5)
    np.testing.assert_array_equal(rows[:, 1], list(map(len, lengths)))


def test_vertex_uses(tmp_path: Path) -> None:
    """
    頂点ごとの値と辺ごとの値が, グラフを 1 枚ずつ計算した値と同じになり, 件と
    番号の付いた表と線の図で残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors, nets = road_splits(), {"P": Passing()}
    definition = {
        "models": {"P": {}},
        "values": {"道のり": "P(出発点, src, dst)[:, 0]"},
        "terms": {"差": {"formula": "mean((道のり - 答え)^2)"}},
        "uses": {
            "予測": {"formula": "道のり", "beside": ["答え", "答え - 道のり"]},
            "通る道": {"formula": "道のり[src] + 道"},
            "組": {"formula": "stack(道のり, 出発点, dim=1)", "beside": []},
            "道": {"formula": "道", "beside": ["src", "dst"]},
            "波": {"formula": "complex(道, 道のり[src])", "beside": ["src"]}
        }
    }
    composer, run_dir = learn(tmp_path, definition, nets, tensors=tensors,
                              epochs=1, batch_size=3)
    head, rows = table(run_dir, "use_1")
    assert head == ["件", "番号 (0 から)", "答え", "答え - 道のり", "予測"]
    test, net = tensors["test"], composer.model.networks["P"]
    names = ("出発点", "src", "dst", "答え", "道")
    start, passed = 0, 0
    ends = table(run_dir, "use_2")
    # 並べる値を省くと, 式に直に書いたデータのうち行の数が同じもの
    assert ends[0] == ["件", "番号 (0 から)", "道", "src", "通る道"]
    for index in range(7):
        first, src, dst, answer, road = (test[name].values[index]
                                         for name in names)
        with torch.no_grad():
            wanted = net(first, src, dst)[:, 0]
        part = rows[start:start + len(answer)]
        start += len(answer)
        assert set(part[:, 0]) == {index + 1}
        np.testing.assert_array_equal(part[:, 1], range(len(answer)))
        np.testing.assert_allclose(part[:, 2], answer, rtol=1e-5)
        np.testing.assert_allclose(part[:, 4], wanted, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(part[:, 3], answer - wanted, rtol=1e-3,
                                   atol=1e-4)
        edges = ends[1][passed:passed + len(src)]
        passed += len(src)
        np.testing.assert_array_equal(edges[:, 3], src)
        np.testing.assert_allclose(edges[:, 4], wanted[src] + road, rtol=1e-3,
                                   atol=1e-4)
    assert (start, passed) == (len(rows), len(ends[1]))
    assert table(run_dir, "use_3")[0][2:] == ["組 1", "組 2"]
    # 辺の両端の番号は, 線の図には入れない
    assert evaluation(run_dir, "use_4_1")["columns"] == [head[1], "道"]
    assert evaluation(run_dir, "use_5_1")["columns"] == [
        head[1], "波 (実部)", "波 (虚部)"
    ]
    # 辺の両端は, 何枚目のグラフでも, その中の頂点の番号
    np.testing.assert_array_equal(table(run_dir, "use_4")[1][:, 3],
                                  torch.cat(test["dst"].values))

    # 始めの 4 枚の線の図. 説明に, 件と番号の数え方を書く
    curve = evaluation(run_dir, "use_1_2")
    assert (curve["x"], curve["columns"]) == (head[1], head[1:])
    second = rows[rows[:, 0] == 2]
    assert [row["予測"] for row in curve["rows"]] == pytest.approx(
        list(second[:, 4]), rel=1e-4
    )
    assert "テスト用の 2 件目" in curve["description"]
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert "1〜7 件目" in caption and "件の中の上からの順" in caption
    assert "use_1_5" not in use_names_in(run_dir)


def test_vertex_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    行が多いときは, 上限までの件か行だけを残し, 切ったことを説明に書くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする

    Returns
    ----------
    None
    """
    tensors = road_splits()
    sizes = [len(item) for item in tensors["test"]["答え"].values]
    definition = {**GUESS, "uses": {"差": {
        "formula": "L(stack(出発点, dim=1))[:, 0] - 答え", "beside": ["答え"]
    }}}
    # 値の 2 列と, 番号と名前の 3 列分を数える
    for limit, items, count in ((5 * sum(sizes[:3]) + 1, 3, sum(sizes[:3])),
                                (15, 1, 3)):
        monkeypatch.setattr("ml_found.compose.uses.NUMBERS", limit)
        _, run_dir = learn(tmp_path / str(limit), definition,
                           {"L": nn.Linear(1, 1)}, tensors=tensors, epochs=1)
        rows = table(run_dir, "use_1")[1]
        assert len(rows) == count and set(rows[:, 0]) == {*range(1, items + 1)}
        item = sample(run_dir, "use_1")[0]
        caption = item["caption"]
        assert item["partial"] is True
        assert "全部で 7 件あるうちの、始めの件だけ" in caption
        assert (f"{sizes[0]} 行のうち始めの 3 行だけ" in caption) == (
            count == 3
        )


def test_vertex_draws(tmp_path: Path) -> None:
    """
    頂点ごとに乱数を足す式を残せることと, 試すたびに同じ乱数で比べて, 件を
    またぐ式だけを止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors, nets = road_splits(), {"L": nn.Linear(1, 1)}
    noisy = "答え + 0.1 * noise(答え)"
    definition = {**GUESS, "values": {"揺れ": noisy}, "uses": {"揺らした道": {
        "formula": "揺れ", "beside": ["揺れ - 答え"]
    }}}
    _, run_dir = learn(tmp_path, definition, nets, tensors=tensors, epochs=1)
    rows = table(run_dir, "use_1")[1]
    answer = torch.cat(tensors["test"]["答え"].values)
    np.testing.assert_allclose(rows[:, 3] - rows[:, 2], answer, atol=1e-4)
    assert 0.05 < rows[:, 2].std() < 0.15
    definition["uses"] = {"値": {"formula": f"{noisy} - mean(noise(答え))"}}
    errors = definition_errors(definition, nets, tensors)
    assert len(errors) == 1 and "ほかの件の値も使って" in errors[0]


@pytest.mark.parametrize("item, words", [
    # ほかのグラフの値に依る式
    ({"formula": "sum_at(答え, 所属, 大きさ) - mean(答え)"},
     "ほかの件の値も使って"),
    ({"formula": "答え - max(答え)"}, "ほかの件の値も使って"),
    ({"formula": "dist(stack(答え, dim=1), stack(答え, dim=1))"},
     "値の形が変わります"),
    # 頂点ごとの値の横に, 辺ごとの値とグラフごとの値
    ({"formula": "答え", "beside": ["出発点", "道"]}, "beside の「道」"),
    ({"formula": "答え", "beside": ["大きさ"]}, "行の数が違うので"),
    ({"formula": "大きさ", "beside": ["答え"]}, "行の数が違うので"),
    # 作った値の横に, 頂点ごとの値
    ({"formula": "normal(件数, 1)", "beside": ["答え"]}, "行の数が違うので"),
    # モデルの中で引く乱数
    ({"formula": "Q(答え)"}, "モデルの中で乱数を引いている")
])
def test_vertex_errors(item: dict, words: str) -> None:
    """
    グラフのデータで残せない式を, 学習の前に断ることを確かめる関数

    Parameters
    ----------
    item: dict
        使う値の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {**GUESS, "models": {"L": {}, "Q": {}},
                  "uses": {"値": item}}
    nets = {"L": nn.Linear(1, 1), "Q": Shaken()}
    errors = definition_errors(definition, nets, road_splits())
    assert len(errors) == 1 and words in errors[0]


def test_graph_chosen_among_items() -> None:
    """
    確かめる始めの 4 件のうち, 両端のグラフが一番大きいときも, ほかのグラフの値を
    使う式を止めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors, nets = road_splits(), {"L": nn.Linear(1, 1)}
    for values in tensors.values():
        values["重さ"] = torch.tensor([9.0, 4.0, 5.0, 9.0, 4.0, 5.0, 6.0])
    definition = {**GUESS, "uses": {"値": {
        "formula": "重さ - max(重さ)", "beside": []
    }}}
    errors = definition_errors(definition, nets, tensors)
    assert len(errors) == 1 and "ほかの件の値も使って" in errors[0], errors
    definition["uses"]["値"]["formula"] = "重さ - 2"
    assert definition_errors(definition, nets, tensors) == []


def test_single_edges(tmp_path: Path) -> None:
    """
    始めの何件かの辺が 1 本でも, 後の件の辺を落とさずに残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    roads = [torch.rand(count) for count in (1, 1, 1, 1, 3, 2)]
    tensors = {split: {"道": Rows(roads), "数": torch.arange(6.0)}
               for split in ("train", "valid", "test")}
    definition = {
        "unknowns": {"w": {"shape": []}},
        "terms": {"差": {"formula": "mean((w * 道 - 1)^2)"}},
        "uses": {"長さ": {"formula": "2 * 道"}, "数の倍": {"formula": "2 * 数"}}
    }
    _, run_dir = learn(tmp_path, definition, tensors=tensors, epochs=1)
    head, rows = table(run_dir, "use_1")
    assert head[:2] == ["件", "番号 (0 から)"]
    assert list(rows[:, 0]) == [1, 2, 3, 4, 5, 5, 5, 6, 6]
    np.testing.assert_allclose(rows[:, -1], 2 * torch.cat(roads), rtol=1e-5)
    head, rows = table(run_dir, "use_2")
    assert head[0] == "件" and list(rows[:, -1]) == [0, 2, 4, 6, 8, 10]


def test_beside_caption(tmp_path: Path) -> None:
    """
    使う値と別の表に分けた値の説明に, その値の式を書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**IMAGES, "uses": {"戻した画像": {
        "formula": "G(E(image))", "beside": ["E(image)"]
    }}}
    _, run_dir = learn(tmp_path, definition, image_nets(), epochs=1,
                       tensors=image_tensors())
    assert "戻した画像 = G(E(image))" in sample(run_dir, "use_1")[0]["caption"]
    assert sample(run_dir, "use_1_beside_1")[0]["caption"].startswith(
        "E(image) (「戻した画像」と並べる値)。1 行が 1 件です"
    )


@pytest.mark.parametrize("text", [
    "x * N(x, y)", "sin(pi * x) * N(x, y)", "x * (1 - x) * y * N(x, y)",
    "sin(3 * pi * (x + 1)) * y"
])
def test_moving_places(tmp_path: Path, text: str) -> None:
    """
    範囲の真ん中や端で 0 になる式でも, 2 つの座標を動かした色の図になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    text: str
        使う値の式

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    nets = {"N": nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))}
    definition = {
        "places": {"x": [-1, 1], "y": [-1, 1]}, "points": 32, "steps": 2,
        "check_points": 32, "models": {"N": {"inputs": ["x", "y"]}},
        "terms": {"差": {"formula": "mean((N(x, y) - x * y)**2)"}},
        "uses": {"答え": {"formula": text}}
    }

    class Joined(nn.Module):
        def __init__(self, network: nn.Module):
            super().__init__()
            self.network = network

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """
            2 つの座標を並べて渡す関数

            Parameters
            ----------
            x: torch.Tensor
                1 つ目の座標
            y: torch.Tensor
                2 つ目の座標

            Returns
            ----------
            value: torch.Tensor
                モデルの出力
            """
            return self.network(torch.cat([x, y], dim=1))

    _, run_dir = learn(tmp_path, definition, {"N": Joined(nets["N"])},
                       epochs=1)
    assert sample(run_dir, "use_1")[0]["kind"] == "image"
    assert table(run_dir, "use_1_values")[0] == ["x", "y", "答え"]


def test_reshaped_uses() -> None:
    """
    モデルが長さ 1 の軸を消すときと, 渡した中で一番長いものに長さをそろえる
    ときに, 形が変わることを伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    class Squeezed(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            """
            長さが 1 の軸を全て消す関数

            Parameters
            ----------
            value: torch.Tensor
                値

            Returns
            ----------
            value: torch.Tensor
                軸を消した値
            """
            return value.squeeze()

    class Trimmed(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            """
            渡した中で一番長い列の長さで切る関数

            Parameters
            ----------
            value: torch.Tensor
                0 で長さをそろえた列

            Returns
            ----------
            value: torch.Tensor
                短くした値
            """
            return value[:, :int((value != 0).sum(1).max())]

    lengths = torch.tril(torch.ones(4, 6))
    for network, rows in ((Squeezed(), lengths[:, None]),
                          (Trimmed(), lengths)):
        definition = {
            "models": {"N": {}, "L": {}},
            "terms": {"差": {"formula": "mean((L(列) - 1)**2)"}},
            "uses": {"答え": {"formula": "N(列)"}}
        }
        errors = definition_errors(
            definition, {"N": network, "L": nn.Linear(6, 1)},
            {name: {"列": rows} for name in ("train", "test")}
        )
        assert len(errors) == 1, errors
        assert "1 件だけで計算すると、値の形が変わります" in errors[0]


def test_model_with_draws() -> None:
    """
    中で乱数を引くモデルを止めず, 確認の後も乱数の並びが変わらないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    class Noisy(nn.Module):
        def __init__(self):
            super().__init__()
            self.line = nn.Linear(3, 3)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            """
            平均に雑音を足して返す関数

            Parameters
            ----------
            value: torch.Tensor
                値

            Returns
            ----------
            value: torch.Tensor
                雑音を足した値
            """
            value = self.line(value)
            return value + torch.randn_like(value)

    points = torch.randn(8, 3)
    definition = {
        "models": {"V": {}}, "terms": {"差": {"formula": "mse(V(x), x)"}},
        "uses": {"答え": {"formula": "V(x)"}}
    }
    tensors = {"train": {"x": points}, "test": {"x": points}}
    network, state = Noisy(), torch.get_rng_state()
    assert definition_errors(definition, {"V": network}, tensors) == []
    assert torch.equal(torch.get_rng_state(), state)
    definition["uses"]["答え"]["formula"] = "V(x) - mean(V(x), dim=0)"
    errors = definition_errors(definition, {"V": network}, tensors)
    assert len(errors) == 1 and "ほかの件の値も使って" in errors[0]


def test_failed_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    見本を作る所でどのエラーが起きても, 学習の結果とほかの見本を残し, 理由を
    ログに書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数を差し替える道具

    Returns
    ----------
    None
    """
    def fail(*_: Any) -> None:
        """
        いつもエラーになる関数

        Parameters
        ----------
        _: Any
            渡された値 (使わない)

        Returns
        ----------
        None
        """
        raise RuntimeError("メモリが足りません")

    monkeypatch.setattr("ml_found.compose.figures.joined_picture", fail)
    definition = {**IMAGES, "uses": {
        "戻した画像": {"formula": "G(E(image))"},
        "縮めた数": {"formula": "E(image)"}
    }}
    _, run_dir = learn(tmp_path, definition, image_nets(), epochs=1,
                       tensors=image_tensors())
    assert evaluation(run_dir, "terms")["rows"]
    assert use_names_in(run_dir) == {"use_2"}
    text = "".join(path.read_text(encoding="utf-8")
                   for path in run_dir.rglob("*.log"))
    assert (
        "使う値「戻した画像」の見本を残せませんでした: RuntimeError: メモリが足り"
        "ません"
    ) in text and "Traceback" in text


def test_several_starts(tmp_path: Path) -> None:
    """
    始めの値の違う組を同時に解く課題では, 選んだ組の値を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"shape": [3, 2], "low": -1, "high": 1}},
        "terms": {"谷": {"formula": "mean((p**2 - 0.5)**2 + 0.1 * p)"}},
        "starts": 5, "uses": {"場所": {"formula": "100 * p"}}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    np.testing.assert_allclose(table(run_dir, "use_1")[1][:, 1:],
                               100 * np.array(solution(run_dir)["p"]),
                               rtol=1e-5)


def test_followed_model_in_uses() -> None:
    """
    使う値の式だけに出てくるモデルを, 使っていないと言わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    nets = {**image_nets(), "平均": image_nets()["G"]}
    definition = {**IMAGES, "models": {
        **IMAGES["models"], "平均": {"follows": "G", "rate": 0.9}
    }}
    errors = definition_errors(definition, nets, image_tensors())
    assert len(errors) == 1 and "「平均」は、どの式にも出てきません" in errors[0]
    definition["uses"] = {"絵": {"formula": "平均(E(image))"}}
    assert definition_errors(definition, nets, image_tensors()) == []


@pytest.mark.parametrize("use, words", [
    # ほかの件の値に依る式
    ({"formula": "E(image) - mean(E(image), dim=0)"},
     "ほかの件の値も使って計算しているので、1 件だけで計算すると答えが変わり"),
    ({"formula": "image - image[0]"}, "ほかの件の値も使って"),
    ({"formula": "sort(E(image), dim=0)"}, "sort(…, dim=0) のように"),
    ({"formula": "dist(E(image), E(image))"}, "1 件だけで計算すると、値の形が"),
    ({"formula": "cumsum(E(image), dim=0)"}, "ほかの件の値も使って"),
    ({"formula": "noise(image) + image / max(image)"}, "ほかの件の値も使って"),
    ({"formula": "mean(E(image))"}, "件ごとの値になりません (全ての件を"),
    ({"formula": "image[0]"}, "決まった件の値になっています"),
    # ほかの件に引いた乱数に依る式
    ({"formula": "G(normal(件数, 3)) - mean(G(normal(件数, 3)), dim=0)"},
     "ほかの件の値も使って"),
    ({"formula": "image + noise(image) - mean(noise(image), dim=0)"},
     "ほかの件の値も使って"),
    ({"formula": "mean(G(normal(件数, 3)), dim=0)"}, "件ごとの値になりません"),
    # 並べて見せる値も, 同じ確認をする
    ({"formula": "G(E(image))", "beside": ["image / max(image)"]},
     "beside の「image / max(image)」: ほかの件の値も使って"),
    ({"formula": "G(E(image))", "beside": ["max(image)"]},
     "beside の「max(image)」: 件ごとの値になりません"),
    # 書き間違い
    ({"formula": "G(E(imege))"},
     "imege という名前がありません。使える名前: 件数、image、x、t、E、G、"
     "progress (学習の進み具合)。"),
    ({"formula": "G(E(image)"}, "読めません"),
    ({"formula": "G(E(image))", "beside": "image"}, "[受け, 正解] のように"),
    ({"formula": "G(E(image))", "beside": ["正解"]},
     "beside の「正解」: 正解 という名前がありません"),
    ({"formula": "G(E(image))", "beside": ["2"]}, "並べられません"),
    ({"formula": "G(E(image))", "kind": "image"}, "kind という項目はありません"),
    ({"beside": ["image"]}, "formula を書いてください"),
    ({"formula": "x * E(image)"}, "範囲から引く座標 (x) の両方は使えません")
])
def test_use_errors(use: dict, words: str) -> None:
    """
    使えない式を, 学習の前に理由と一緒に止めることを確かめる関数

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
    definition = {**IMAGES, "places": {"x": [0, 1], "t": [0, 1]},
                  "uses": {"答え": use}}
    errors = definition_errors(definition, image_nets(), image_tensors())
    assert len(errors) == 1, errors
    assert "「答え」" in errors[0] and words in errors[0]


@pytest.mark.parametrize("shape, kind, way", [
    ((), torch.float32, ("table",)), ((15,), torch.float32, ("table",)),
    ((16,), torch.float32, ("curve", 16)),
    ((8,), torch.complex64, ("curve", 8)),
    ((3, 3), torch.float32, ("table",)),
    ((2, 50), torch.float32, ("curve", 50)),
    ((50, 2), torch.float32, ("curve", 50)),
    ((28, 28), torch.float32, ("image", 28, 28)),
    ((3, 32, 24), torch.float32, ("image", 32, 24)),
    ((2, 8, 8), torch.complex64, ("image", 8, 8)),
    ((16, 8, 8), torch.float32, ("sheets", 16, 8, 8)),
    ((3, 8, 8, 8), torch.float32, ("sheets", 3, 8, 8, 8)),
    ((1, 12, 12, 12), torch.complex64, ("sheets", 1, 12, 12, 12)),
    # チャンネルが多すぎる立体と, 回, 点, 座標 と並ぶ動きの記録
    ((5, 8, 8, 8), torch.float32, ("file", 5, 8, 8, 8)),
    ((50, 20, 3), torch.float32, ("file", 50, 20, 3)),
    ((2, 2, 2, 8, 8), torch.float32, ("file", 2, 2, 2, 8, 8))
])
def test_way(shape: tuple, kind: Any, way: tuple) -> None:
    """
    1 件分の形から, 見せ方が決まることを確かめる関数

    Parameters
    ----------
    shape: tuple
        1 件分の形
    kind: Any
        値の型
    way: tuple
        期待する見せ方

    Returns
    ----------
    None
    """
    assert way_of(torch.zeros(shape, dtype=kind)) == way


@pytest.mark.parametrize("values, words, lost", [
    ([0.0, 1.2], "黒が 0、白が 1 です。はみ出した値は黒か白にしています。", None),
    ([-0.1, 0.9], "黒が 0、白が 1 です。はみ出した値は黒か白にしています。", None),
    ([0.45, 0.55], "黒が 0、白が 1 です。", None),
    ([0.3, 0.3], "黒が 0、白が 1 です。", None),
    ([-3.0, 5.0], "黒が -3、白が 5 です。", None),
    ([-0.19, 0.2], "黒が -0.19、白が 0.2 です。", None),
    ([-0.25, 0.9], "黒が -0.25、白が 0.9 です。", None),
    ([0.0, 0.05], "黒が 0、白が 0.05 です。", None),
    ([2.0, float("nan")], "値にならない所 (32 か所) は黒にしています", 0.0)
])
def test_picture_brightness(
    values: list, words: str, lost: Optional[float]
) -> None:
    """
    絵の明るさの決め方を文で伝え, 値にならない所があっても描けることを確かめる
    関数

    Parameters
    ----------
    values: list
        左半分と右半分の値
    words: str
        文に入る言葉
    lost: Optional[float]
        値にならない所の明るさ (無ければ None)

    Returns
    ----------
    None
    """
    image = torch.tensor(values).repeat_interleave(4).expand(1, 1, 8, 8)
    picture, text = joined_picture({"絵": image})
    assert words in text
    assert bool(picture.isfinite().all()) and 0 <= float(picture.min())
    assert float(picture.max()) <= 1
    if lost is not None:
        assert float(picture[0, 0, -1]) == lost


def test_use_name() -> None:
    """
    図や表で見分けられない名前の使う値を止め, 途中の量をそのまま残すときは同じ
    名前にできることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {**IMAGES, "values": {"縮めた": "E(image)"},
                  "uses": {"縮めた": {"formula": "縮めた"}}}
    assert definition_errors(definition, image_nets(), image_tensors()) == []
    for name in ("image", "ｉｍａｇｅ", "縮めた", "G"):
        definition["uses"] = {name: {"formula": "G(縮めた)"}}
        errors = definition_errors(definition, image_nets(), image_tensors())
        assert len(errors) == 1 and "別の名前にしてください" in errors[0]
    assert numbered("件", 2, {"件": [7, 8]}) == {
        "件 (上から)": [1, 2], "件": [7, 8]
    }


def test_number_text() -> None:
    """
    表の数を, 計算の精度までの桁で書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert number_text(torch.tensor(0.1)) == "0.1"
    assert number_text(torch.tensor(1 / 3, dtype=torch.float64)) == (
        "0.333333333333333"
    )
    assert number_text(torch.tensor(True)) == "1"
    assert number_text(12) == "12"

    # 倍精度に直したデータは元の桁で書き, 大きい数の桁は落とさない
    assert number_text(torch.tensor(1.59).double()) == "1.59"
    assert number_text(torch.tensor(1234567.5).double()) == "1234567.5"
    assert number_text(torch.tensor(2.0**30).double()) == "1073741824"
    assert number_text(torch.tensor(1e300, dtype=torch.float64)) == "1e+300"
    assert number_text(torch.tensor(1e-5).double()) == "1e-05"


def test_long_wave_is_drawn_whole(tmp_path: Path) -> None:
    """
    長い波形の図は, 始めだけにせず, 始めから終わりまでの高さが分かる行に減らすことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 終わりの近くに, 1 点だけの高い山がある波
    count = 3 * CURVE_ROWS + 7
    wave = torch.sin(torch.arange(count) / 3).repeat(8, 1, 1)
    wave[:, :, -5] = 9.0
    short = wave[:, :, -CURVE_ROWS:]
    torch.manual_seed(0)
    _, run_dir = learn(
        tmp_path, {
            "models": {"G": {}}, "terms": {"差": {"formula": "mse(G(x), x)"}},
            "uses": {"長い波": {"formula": "2 * x"},
                     "短い波": {"formula": "2 * y"}}
        }, {"G": nn.Conv1d(1, 1, 3, padding=1)},
        tensors={name: {"x": wave, "y": short}
                 for name in ("train", "valid", "test")}, epochs=1
    )
    curve = evaluation(run_dir, "use_1_1")
    rows = curve["rows"]
    assert len(rows) == CURVE_ROWS
    assert (rows[0]["番号"], rows[-1]["番号"]) == (1, count)
    values = torch.tensor([row["長い波"] for row in rows])
    assert values.max() == 18 and values[-2:].max() == 18
    # どこを見ても, 波の高さは元のまま
    for part in values[:-2].split(100):
        assert part.max() > 1.9 and part.min() < -1.9
    assert curve["description"].endswith(
        f"。{count:,} 点を 1,000 の区間に分けて、区間ごとの最小と最大を描いてい"
        "ます。"
    )

    # 上限までの波は, そのまま
    curve = evaluation(run_dir, "use_2_1")
    assert [row["短い波"] for row in curve["rows"]] == pytest.approx(
        (2 * short[0, 0]).tolist()
    )
    assert "区間" not in curve["description"]


def test_shortened_columns() -> None:
    """
    区間ごとの最小と最大を元の順に並べ, 計算できなかった値を避けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    nan = float("nan")
    table = shortened({
        "番号": [1, 2, 3, 4, 5, 6, 7], "山": [0, 5, -1, 2, 3, 9, 4],
        "欠けた": [nan, 1.0, 2.0, nan, nan, nan, nan]
    }, 2)
    assert table["番号"] == [1, 3, 4, 7]
    assert table["山"] == [5, -1, 2, 9]
    assert table["欠けた"][:2] == [1.0, 2.0]
    assert all(value != value for value in table["欠けた"][2:])
