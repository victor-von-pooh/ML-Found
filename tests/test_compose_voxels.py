"""
3 つの軸を持つ配列 (求めた密度の表, モデルが出す立体など) が決める形を, 図と STL
のファイルにして残すテスト. 残した STL を読み直し, 体積と範囲を, 条件を満たすマス
から決まる値と比べる
"""

import gc
import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest
import torch
from torch import nn

from ml_found.compose import definition_errors, uses, voxels
from ml_found.compose.figures import PICTURED
from test_compose import learn
from test_compose_outlines import read_dxf
from test_compose_solids import read_stl
from test_compose_uses import sample, use_names_in

# 配列の大きさ
SIZE = (12, 16, 20)


def block(*ranges: tuple[int, int], size: tuple = SIZE) -> torch.Tensor:
    """
    決めた範囲のマスだけが 1 の配列を作る関数

    Parameters
    ----------
    ranges: tuple[int, int]
        軸ごとの, 始めと終わりの番号
    size: tuple = SIZE
        配列の大きさ

    Returns
    ----------
    values: torch.Tensor
        0 と 1 の配列
    """
    values = torch.zeros(size)
    values[tuple(slice(*part) for part in ranges)] = 1

    return values


def solved(uses: dict, **parts: Any) -> dict:
    """
    求める値だけの課題に, 使う値を足した定義を作る関数

    Parameters
    ----------
    uses: dict
        使う値の名前から式 (式だけなら, 立体にする)
    parts: Any
        ほかの項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "unknowns": {"k": {}}, "steps": 1,
        "terms": {"差": {"formula": "(k - 1)^2"}},
        "uses": {
            name: item if isinstance(item, dict)
            else {"formula": item, "surface": True}
            for name, item in uses.items()
        }, **parts
    }

    return definition


class Maker(nn.Module):
    # 渡した数だけ厚い板を, 件ごとに作るモデル
    def __init__(self, channels: Optional[int] = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Maker, self).__init__()

        # チャンネルの数 (None なら軸を作らない) と, 足しても 0 の重みを用意
        self.channels = channels
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        件ごとに, 1 つ目の軸で z より手前のマスが 1 の配列を返す関数

        Parameters
        ----------
        z: torch.Tensor
            (件数, 1) の厚さ

        Returns
        ----------
        output: torch.Tensor
            (件数, チャンネル, 8, 10, 12) の配列
        """
        places = torch.arange(8.0).reshape(8, 1, 1) + 0.5
        thick = z.reshape(-1, 1, 1, 1, 1)
        output = torch.sigmoid(20 * (thick - places)) + 0 * self.shift
        output = output.expand(-1, self.channels or 1, 8, 10, 12)
        if self.channels is None:
            output = output[:, 0]

        return output


def test_solved_table_is_saved(tmp_path: Path) -> None:
    """
    求めた 3 つの軸の表が, 1 マスの大きさを掛けた立体になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    target = block((2, 10), (0, 16), (5, 15))
    definition = solved({
        "形": "p >= 0.5",
        "伸ばした形": {"formula": "p >= 0.5", "surface": True,
                    "cell": [1, 2, 2.5]},
        "すき間": {"formula": "p <= 0.5", "surface": True, "cell": 0.5}
    }, unknowns={"p": {"shape": list(SIZE), "low": 0, "high": 1}}, terms={
        "差": {"formula": "mean((p - 目標)^2)"}
    })
    run_dir = learn(tmp_path, definition, given={"目標": target}, epochs=60,
                    rate=0.05)[1]
    assert use_names_in(run_dir) == {
        "use_1", "use_1_stl", "use_2", "use_2_stl", "use_3", "use_3_stl"
    }

    # 角と辺が丸くなる分だけ小さい
    bounds = {
        1: (8 * 16 * 10, [[2, 0, 5], [10, 16, 15]]),
        2: (8 * 32 * 25, [[2, 0, 12.5], [10, 32, 37.5]]),
        3: (0.125 * (12 * 16 * 20 - 8 * 16 * 10), [[0, 0, 0], [6, 8, 10]])
    }
    for index, (size, ends) in bounds.items():
        volume, found = read_stl(sample(run_dir, f"use_{index}_stl")[1])
        assert volume == pytest.approx(size, rel=0.04), index
        assert found == pytest.approx(np.array(ends), abs=0.1), index

    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in (1, 2, 3)]
    assert captions[0].startswith(
        "形 (p >= 0.5)。配列の 3 つの軸 (12 x 16 x 20) を、並びの順に x、y、z に"
        "しました。1 マスの大きさは 1 なので、x が 0 から 12、y が 0 から 16、z "
        "が 0 から 20 です。形が範囲の端まで届いているので"
    )
    assert "大きさは 1 x 2 x 2.5 なので、x が 0 から 12、y が 0 から 32、z が 0 "\
           "から 50 です。" in captions[1]
    assert "大きさは 0.5 なので" in captions[2]
    assert "細く" not in "".join(captions)


def test_models_make_solids(tmp_path: Path) -> None:
    """
    モデルが出す配列は, 始めの何件かを 1 件ずつ残し, 形の無い件を伝えることを確
    認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    thick = torch.tensor([[3.0], [-1.0], [5.0], [6.0], [7.0]])
    tensors = {split: {"z": thick} for split in ("train", "valid", "test")}
    definition = solved({"板": "G(z) >= 0.5", "並び": "G(z)[:, 0] >= 0.5"},
                        models={"G": {}}, unknowns={},
                        terms={"差": {"formula": "mean(G(z)^2)"}})
    run_dir = learn(tmp_path, definition, {"G": Maker()}, tensors=tensors,
                    epochs=1)[1]
    assert use_names_in(run_dir) == {
        f"use_{index}_{item}{end}" for index in (1, 2)
        for item in (1, 3, 4) for end in ("", "_stl")
    }
    assert PICTURED == 4
    for item, size in ((1, 3), (3, 5), (4, 6)):
        found, path = sample(run_dir, f"use_1_{item}_stl")
        assert read_stl(path)[0] == pytest.approx(size * 10 * 12, rel=0.02)
        assert f"テスト用の {item} 件目" in found["caption"]
    caption = sample(run_dir, "use_1_1")[0]["caption"]
    assert "テスト用の 2 件目は、条件を満たすマスがありません" in caption
    assert "2 件目は" not in sample(run_dir, "use_1_3")[0]["caption"]


class Counter:
    # 立体を残すたびに, メモリに残っている件の数を数える部分
    def __init__(self, save: Callable):
        # 立体を残す元の関数と, 数えた結果を保存
        self.save = save
        self.counts: list[int] = []

    def __call__(self, *args: Any) -> None:
        """
        件の数を数えてから, 元の関数で残す関数

        Parameters
        ----------
        args: Any
            元の関数に渡す値

        Returns
        ----------
        None
        """
        gc.collect()
        self.counts.append(sum(type(item) is voxels.Voxels
                               for item in gc.get_objects()))
        self.save(*args)


def test_solids_are_saved_one_by_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    何件かの立体を残すときに, 1 件を残し終えてから次を取り出すことを確認する関数

    大きな配列では, 1 件の途中の計算だけで 1 GB ほどのメモリを使う

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        立体を残す関数を, 数えるものに替えるための部品

    Returns
    ----------
    None
    """
    counter = Counter(voxels.save_body)
    monkeypatch.setattr(voxels, "save_body", counter)
    learn(tmp_path, solved({"棒": "b >= 0.5"}), given={"b": torch.stack([
        block((1, 11), (6, 10), (4, 4 + length)) for length in (4, 8, 12)
    ])}, epochs=1)
    assert counter.counts == [1, 1, 1]


def test_items_keep_their_range(tmp_path: Path) -> None:
    """
    1 件の値が座標の範囲全体の図になる式では, 件ごとに, 範囲のとおりの座標の立体と
    平面の形が残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 半径がデータの玉と円. x は -1 から 1, y は 0 から 2, z は 2 から 6
    x, y, z = (
        f"reshape(linspace({low}, {high}, 41), 1, {size})"
        for low, high, size in (
            (-1, 1, "-1, 1, 1"), (0, 2, "1, -1, 1"), (2, 6, "1, 1, -1")
        )
    )
    ball = f"{x}^2 + ({y} - 1)^2 + ({z} - 4)^2"
    axes = [{"name": name, "low": low, "high": high, "count": 41}
            for name, low, high in (("x", -1, 1), ("y", 0, 2), ("高さ", 2, 6))]
    radii = torch.tensor([[0.4], [0.7], [3.0]])
    definition = solved({
        "玉": {"formula": f"reshape({ball}, 1, 1, 41, 41, 41) <= "
                          "reshape(r, -1, 1, 1, 1, 1)^2",
               "written": "x^2 + (y - 1)^2 + (高さ - 4)^2 <= r^2",
               "axes": axes, "surface": True},
        "円": {"formula": f"({ball})[:, :, :, 20] <= reshape(r, -1, 1, 1)^2",
               "axes": axes[:2], "outline": True}
    }, terms={"差": {"formula": "mean((k - r)^2)"}})
    run_dir = learn(tmp_path, definition, tensors={
        name: {"r": radii} for name in ("train", "valid", "test")
    }, epochs=1)[1]
    for index, radius in ((1, 0.4), (2, 0.7)):
        volume, ends = read_stl(sample(run_dir, f"use_1_{index}_stl")[1])
        assert volume == pytest.approx(4 / 3 * math.pi * radius ** 3, rel=0.05)
        assert ends == pytest.approx(np.array([
            np.array([0, 1, 4]) + side * radius for side in (-1, 1)
        ]), abs=0.02)
        caption = sample(run_dir, f"use_1_{index}")[0]["caption"]
        assert caption.startswith("玉 (x^2 + (y - 1)^2 + (高さ - 4)^2 <= r^2)")
        assert (
            "x が -1 から 1、y が 0 から 2、z (高さ) が 2 から 6 の範囲を、軸 1 つ"
            "につき 40 に分けて調べました。"
        ) in caption
        (line,), closed = read_dxf(sample(run_dir, f"use_2_{index}_dxf")[1])
        assert closed == [True] and line.min(axis=0) == pytest.approx(
            [-radius, 1 - radius], abs=0.02
        )

    # 範囲の全てが中になる件は, 理由を伝えてファイルを作らない
    assert "use_1_3" not in use_names_in(run_dir)
    assert "3 件目は、範囲の全ての点が条件を満たすので、形が決まりません" in (
        sample(run_dir, "use_1_1")[0]["caption"]
    )


def test_drawn_and_solved_inputs(tmp_path: Path) -> None:
    """
    雑音から作る立体と, 求めた潜在変数から作る立体が残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = solved({
        "作った形": "G(3 + uniform(件数, 1)) >= 0.5", "選んだ形": "G(k) >= 0.5"
    }, models={"G": {}}, unknowns={
        "k": {"shape": [2, 1], "start": [[3], [5]]}
    }, terms={"差": {"formula": "mean(G(k)^2)"}})
    run_dir = learn(tmp_path, definition, {"G": Maker(None)}, epochs=1,
                    rate=1e-6)[1]
    assert use_names_in(run_dir) == {
        f"use_{index}_{item}{end}" for index, count in ((1, 4), (2, 2))
        for item in range(1, count + 1) for end in ("", "_stl")
    }
    assert "作った 4 件目" in sample(run_dir, "use_1_4")[0]["caption"]
    assert "先頭の軸の 2 番目" in sample(run_dir, "use_2_2")[0]["caption"]
    assert read_stl(sample(run_dir, "use_2_2_stl")[1])[0] == pytest.approx(
        5 * 10 * 12, rel=0.02
    )


def test_solids_beside_numbered_answer(tmp_path: Path) -> None:
    """
    積む順番のような, 0 から数えた番号を求める課題では, 立体の説明も 0 から数え
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 軽い順に積むと, 番号 1, 0 の順になる 2 つの部品
    parts = torch.stack([block((2, 10), (0, 16), (5, 15)),
                         block((2, 9), (3, 13), (4, 16))])
    definition = solved({"積んだ形": "部品[順] >= 0.5"}, unknowns={
        "順": {"order": 2, "names": ["土台", "ふた"]}
    }, constants={"重さ": [3, 1]}, terms={
        "差": {"formula": "重さ[順[0]]"}
    }, search={"budget": 4})
    del definition["steps"]
    run_dir = learn(tmp_path, definition, given={"部品": parts}, epochs=1)[1]
    for index, size in enumerate((7 * 10 * 12, 8 * 16 * 10)):
        found, path = sample(run_dir, f"use_1_{index + 1}_stl")
        assert read_stl(path)[0] == pytest.approx(size, rel=0.04)
        assert f"(先頭の軸で 0 から数えて {index} 番)" in found["caption"]


def test_numbered_cells(tmp_path: Path) -> None:
    """
    分類した番号と等しいマスと, 条件をちょうど満たすマスが, 中になることを確認す
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0, 1, 2 の順に並ぶ層と, 範囲の上限の 1 にちょうど届いた密度
    layers = block((4, 12), (0, 16), (0, 20))
    layers[8:] = 2
    full = 0.3 + 0.7 * block((2, 9), (3, 13), (4, 16))
    definition = solved({
        "真ん中の層": "層 == 1", "下の 2 層": "層 <= 1", "上の層": "層 >= 2",
        "詰まった所": "密度 >= 1", "境目": "密度 == 0.65"
    })
    run_dir = learn(tmp_path, definition,
                    given={"層": layers, "密度": full}, epochs=1)[1]
    sizes = [4 * 16 * 20, 8 * 16 * 20, 4 * 16 * 20, 7 * 10 * 12, 7 * 10 * 12]
    for index, size in enumerate(sizes, 1):
        volume = read_stl(sample(run_dir, f"use_{index}_stl")[1])[0]
        assert volume == pytest.approx(size, rel=0.04), index
    ends = read_stl(sample(run_dir, "use_1_stl")[1])[1][:, 0]
    assert ends == pytest.approx([4, 8])
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in range(1, 6)]
    assert ["等しいマスの集まりを" in caption for caption in captions] == [
        True, False, False, False, False
    ]


@pytest.mark.parametrize("scale", [1, 2e11])
def test_large_values_make_a_surface(tmp_path: Path, scale: float) -> None:
    """
    Pa で書いた応力のように, 小数の桁が足りずに全て整数になる配列でも, 等しい所の
    面と線が, 小さい値の配列と同じ形になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    scale: float
        値に掛ける数

    Returns
    ----------
    None
    """
    # 真ん中からの距離の 2 乗. 部品の外側を 0 にした配列も用意
    line = torch.linspace(-1, 1, 32)
    square = line ** 2
    ball = scale * (square[:, None, None] + square[:, None] + square)
    disc = scale * (square[:, None] + square)
    level = f"{0.36 * scale:.0f}" if scale > 1 else "0.36"
    definition = solved({
        "面": f"球 == {level}", "中": f"球 <= {level}",
        "線": {"formula": f"円 == {level}", "outline": True},
        "縁": {"formula": f"部品 == {level}", "outline": True}
    })
    run_dir = learn(tmp_path, definition, given={
        "球": ball, "円": disc, "部品": disc * (disc <= 0.7 * scale)
    }, epochs=1)[1]

    # 半径は 0.6 x 15.5 マス. 部品の線は, 0 に変わる外側の縁にも引かれる
    radius = 0.6 * 15.5
    volumes = [read_stl(sample(run_dir, f"use_{index}_stl")[1])[0]
               for index in (1, 2)]
    assert volumes == pytest.approx([4 / 3 * math.pi * radius ** 3] * 2,
                                    rel=0.03)
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in range(1, 5)]
    assert not any("等しいマスの集まりを" in caption for caption in captions)
    lines = [read_dxf(sample(run_dir, f"use_{index}_dxf")[1])
             for index in (3, 4)]
    assert lines[0].area() == pytest.approx(math.pi * radius ** 2, rel=0.02)
    assert [len(drawing.lines) for drawing in lines] == [1, 2]


def test_numbers_of_any_width(tmp_path: Path) -> None:
    """
    番号の幅が広くても, 同じ番号のマスが続けば番号とみなし, 番号が細かく入り混じ
    っていても, 幅が狭ければ番号とみなすことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0 から 500 まで 100 ずつの番号の 6 つの帯と, 0 と 1 の市松模様
    bands = (torch.arange(24) // 4 * 100).float().expand(24, 24)
    board = (torch.arange(24)[:, None] + torch.arange(24)) % 2
    definition = solved({
        name: {"formula": text, "outline": True}
        for name, text in (("真ん中", "帯 == 200"), ("黒", "市松 == 1"))
    })
    run_dir = learn(tmp_path, definition, given={
        "帯": bands, "市松": board.float()
    }, epochs=1)[1]
    captions = [sample(run_dir, f"use_{index}")[0]["caption"]
                for index in (1, 2)]
    assert all("等しいマスの集まりを" in caption for caption in captions)
    drawing = read_dxf(sample(run_dir, "use_1_dxf")[1])
    assert drawing.area() == pytest.approx(4 * 24)


def test_thin_parts_keep_their_size(tmp_path: Path) -> None:
    """
    細い棒は 1 マスを分けて取り出し, それでも細る所だけを伝えることを確認する関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    bars = {f"棒 {width}": block((1, 11), (6, 6 + width), (8, 8 + width))
            for width in (1, 2, 4)}
    bars["値が無い所"] = bars["棒 4"].clone()
    bars["値が無い所"][0, 0, 0] = math.nan
    definition = solved({f"{index} 本目": f"b{index} >= 0.5"
                         for index in range(4)})
    given = {f"b{index}": bar for index, bar in enumerate(bars.values())}
    run_dir = learn(tmp_path, definition, given=given, epochs=1)[1]
    shares = [
        read_stl(sample(run_dir, f"use_{index}_stl")[1])[0] / (10 * width ** 2)
        for index, width in enumerate((1, 2, 4), 1)
    ]
    assert shares == pytest.approx([0.51, 0.85, 0.95], abs=0.02)
    captions = [sample(run_dir, f"use_{index}_stl")[0]["caption"]
                for index in range(1, 5)]
    assert "所は細くなり、体積は条件を満たすマスの合計の 51% です" in captions[0]
    assert ["所は細くなり" in caption for caption in captions] == [
        True, True, False, False
    ]
    assert "値にならないマスが 1 個あり、外とみなしました。" in captions[3]


@pytest.mark.parametrize("text, words", [
    ("b >= 2", "条件を満たすマスがありません (左から右を引いた値は -2 から -1"),
    ("b <= 2", "全てのマスが条件を満たすので、形が決まりません (左から右を引いた"),
    ("b / 3 == 2", "値が等しくなる所がありません")
])
def test_missing_solid(tmp_path: Path, text: str, words: str) -> None:
    """
    形が決まらなければ, 理由をログに書くことを確認する関数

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
    run_dir = learn(tmp_path, solved({"形": text}), given={
        "b": block((2, 9), (3, 13), (4, 16))
    }, epochs=1)[1]
    assert use_names_in(run_dir) == set()
    told = "".join(path.read_text(encoding="utf-8")
                   for path in run_dir.rglob("*.log"))
    assert words in told and "比べる数を変えてください" in told


@pytest.mark.parametrize("use, words", [
    ({"formula": "b >= 0.5", "surface": 64},
     "細かさは、配列の大きさで決まります。surface には true"),
    ({"formula": "b >= 0.5", "cell": 2}, "立体なら surface: true、平面の形の輪郭なら"),
    ({"formula": "b >= 0.5", "surface": True, "cell": 0},
     "0 より大きい数で書いてください"),
    ({"formula": "b >= 0.5", "surface": True, "cell": [1, 2]},
     "[1, 1, 2.5] のように x, y, z の順に並べます"),
    ({"formula": "b >= 0.5", "surface": True, "cell": True},
     "0 より大きい数で書いてください"),
    ({"formula": "板 >= 0.5", "surface": True},
     "3 つの軸を持つ配列の式にしてください (この式の値の形は 4 x 5)"),
    ({"formula": "b[:1] >= 0.5", "surface": True},
     "長さが 1 の軸があるので (1 x 16 x 20)、立体にできません"),
    ({"formula": "G(normal(件数, 1)) >= 0.5", "surface": True},
     "1 件に 3 つの軸の配列が 2 個あるので (2 x 8 x 10 x 12)"),
    ({"formula": "G(normal(件数, 1))[:, 0, 0] >= 0.5", "surface": True},
     "(この式の 1 件の形は 10 x 12)"),
    ({"formula": "exp(1j * b) >= 0.5", "surface": True}, "複素数")
])
def test_voxel_errors(use: dict, words: str) -> None:
    """
    立体にできない配列の式を, 学習の前に理由と一緒に止めることを確認する関数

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
    definition = solved({"形": use}, models={"G": {}}, unknowns={
        "板": {"shape": [4, 5]}
    }, terms={"差": {"formula": "mean(板^2) + mean(G(normal(4, 1))^2)"}})
    errors = definition_errors(definition, {"G": Maker(2)}, given={
        "b": block((2, 9), (3, 13), (4, 16))
    })
    assert len(errors) == 1, errors
    assert "「形」" in errors[0] and words in errors[0]


def test_large_arrays_are_thinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    大きすぎる配列では, そのまま写せる間引き方を伝えることを確認する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        上限を小さくするもの

    Returns
    ----------
    None
    """
    monkeypatch.setattr(uses, "MOST_VALUES", 900)
    definition = solved({"形": "G(normal(件数, 1)) >= 0.5"}, models={"G": {}},
                        terms={"差": {"formula": "(k - 1)^2"}, "量": {
                            "formula": "mean(G(normal(4, 1))^2)"
                        }})
    error, = definition_errors(definition, {"G": Maker()})
    assert "(1 x 8 x 10 x 12)" in error
    assert "[:, :, ::2, ::2, ::2] を付けて" in error
    thinned = "G(normal(件数, 1))[:, :, ::2, ::2, ::2] >= 0.5"
    definition["uses"]["形"]["formula"] = thinned
    assert definition_errors(definition, {"G": Maker()}) == []


def test_cell_of_coordinates() -> None:
    """
    座標の式に 1 マスの大きさを書いたら, 消すように伝えることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    use = {"formula": "x^2 + y^2 + z^2 <= 0.5", "surface": True, "cell": 2}
    definition = solved({"形": use}, places={
        name: [-1, 1] for name in ("x", "y", "z")
    }, terms={"差": {"formula": "mean((k - x)^2)"}})
    error, = definition_errors(definition)
    assert "大きさは、座標の範囲で決まるので、cell を消してください" in error
