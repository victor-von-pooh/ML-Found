"""
座標や乱数から画像などを作って数を答える値を, メモリが足りるように分けて計算しても,
一度に計算した値と同じになることを確かめるテスト
"""

from pathlib import Path
from typing import Callable

from PIL import Image
import numpy as np
import pytest
import torch
from torch import nn

from ml_found.compose import portions, results, uses
from ml_found.compose.portions import (
    COPIES, WORKED, Load, Weight, load_of, points_of
)
from test_compose import Drawn, learn
from test_compose_uses import sample, table

# 画像 1 枚の明るさ
BRIGHT = "mean(reshape({}, -1, 64), dim=1)"

# 座標から画像を作るモデル G と, 乱数から画像を作るモデル D と E, 座標から画像を作っ
# て数を 1 つ答えるモデル u の課題
MAKING = {
    "places": {"a": [-1, 1], "b": [0, 1]}, "points": 8, "check_points": 8,
    "steps": 1, "models": {
        "G": {"inputs": ["a", "b"]}, "D": {}, "E": {},
        "u": {"inputs": ["a", "b"]}
    }, "terms": {"差": {"formula": (
        "mean((G - 0.5)**2) + mean(D(normal(8, 2))**2) + mean(u**2)"
        " + mean(E(normal(8, 2))**2)"
    )}}, "uses": {
        "明るさ": {"formula": BRIGHT.format("G")},
        "ずらした明るさ": {
            "formula": f"{BRIGHT.format('G')} + normal(1, 1)[0]"
        },
        "作った明るさ": {"formula": BRIGHT.format("D(normal(件数, 2))")},
        "16 枚の明るさ": {"formula": BRIGHT.format("D(normal(16, 2))")},
        "選んだ明るさ": {"formula": (
            f"{BRIGHT.format('E(normal(件数, 2))')} + pick(zeros(件数, 9))"
        )}
    }
}


class Counted(Drawn):
    def __init__(self, whole: bool = True):
        # 親クラスのコンストラクタを呼び出す
        super(Counted, self).__init__(2, 64)

        # 画像を答えるか (答えなければ明るさ) と, 1 回に渡された数の一覧
        self.whole = whole
        self.counts: list[int] = []

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        """
        渡された数を残して, 画像か明るさを計算する関数

        Parameters
        ----------
        values: torch.Tensor
            値 (最後の軸が列)

        Returns
        ----------
        made: torch.Tensor
            画像か明るさ
        """
        self.counts.append(len(values[0]))
        made = super().forward(*values)
        made = made if self.whole else made.mean(dim=(1, 2, 3))[:, None]

        return made


def made_with(folder: Path) -> tuple[dict, dict, Path]:
    """
    課題を 1 エポックだけ学習して, 使う値の表を返す関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    tables: dict
        使う値の番号から, 表の値の列
    counts: dict
        モデルの名前から, 学習の後に 1 回に渡した数の一番大きい値
    run_dir: Path
        実験のディレクトリ
    """
    torch.manual_seed(0)
    networks = {"G": Counted(), "D": Counted(), "E": Counted(),
                "u": Counted(False)}
    _, run_dir = learn(folder, MAKING, networks, epochs=1)
    tables = {
        index: table(run_dir, name)[1][:, -1] for index, name in enumerate(
            ("use_1_values", "use_2_values", "use_3", "use_4", "use_5"), 1
        )
    }
    counts = {name: max(network.counts)
              for name, network in networks.items()}

    return tables, counts, run_dir


def test_large_values_are_calculated_in_portions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中の値が大きい式は点や件を分けて計算し, 一度に計算した値と同じになることを確
    かめる関数

    乱数も, 一度に計算したときと同じ値を使う. 作る数を式に書いた値と, 番号を引く値は
    分けない

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    whole, counts, first = made_with(tmp_path / "whole")
    assert counts == {"G": 128 ** 2, "D": uses.LISTED, "E": uses.LISTED,
                      "u": 128 ** 2}
    for part in (uses, results):
        monkeypatch.setattr(part, "HELD", COPIES * 64 * 100)
    split, counts, second = made_with(tmp_path / "split")
    assert counts.pop("E") == uses.LISTED
    assert all(90 < count <= 100 for count in counts.values())

    for index, count in enumerate((
        128 ** 2, 128 ** 2, uses.LISTED, 16, uses.LISTED
    ), 1):
        assert len(split[index]) == count
        assert split[index] == pytest.approx(whole[index], abs=1e-5)
    moved = split[2] - split[1]
    assert moved == pytest.approx(np.full(128 ** 2, moved[0]), abs=1e-5)
    assert abs(moved[0]) > 0.01
    assert len(np.unique(split[3])) > uses.LISTED * 0.9

    # 座標だけを受け取るモデルの図も同じ
    pictures = [np.asarray(Image.open(sample(run_dir, "field_u_0")[1]))
                for run_dir in (first, second)]
    assert np.abs(np.subtract(*map(np.int64, pictures))).max() <= 1


def test_heavy_figures_have_fewer_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    モデルの計算が重い課題では, 図の点の数を減らして伝え, 図の大きさは変えないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(portions, "WORKED", 64 * 40 ** 2)
    tables, _, run_dir = made_with(tmp_path)
    assert len(tables[1]) == 32 ** 2
    item, path = sample(run_dir, "use_1")
    assert "座標ごとに 32 点だけを計算しています。縦が a" in item["caption"]
    picture = np.asarray(Image.open(path))
    assert picture.shape[:2] == (128, 128)
    assert (picture[::4, ::4] == picture[3::4, 3::4]).all()


@pytest.mark.parametrize("size, axes, count", [
    # 64 x 64 の画像を作るモデルまでは減らさない
    (4096, 2, 128), (2 ** 17, 2, 128), (2 ** 18, 2, 64),
    # 24 x 24 x 24 と 32 x 32 x 32 の立体
    (32 * 24 ** 3, 2, 64), (32 * 32 ** 3, 2, 32), (2 ** 24, 2, 16),
    (32 * 32 ** 3, 1, 200), (2 ** 26, 1, 25)
])
def test_points_follow_the_model(size: int, axes: int, count: int) -> None:
    """
    図の軸 1 つの点の数が, モデルの途中の値の大きさから決まることを確かめる関数

    Parameters
    ----------
    size: int
        1 点の途中の一番大きい値の数
    axes: int
        動かす座標の数
    count: int
        軸 1 つの点の数

    Returns
    ----------
    None
    """
    load = Load(size, COPIES * size)
    assert points_of(load, 128 if axes == 2 else 200, axes) == count
    assert size * count ** axes <= WORKED or count // 2 < 16


def load_with(calculate: Callable, sloped: bool = False) -> Load:
    """
    1 点と 2 点で計算して, 1 点ごとに増える大きさを返す関数

    Parameters
    ----------
    calculate: Callable
        点の数を受け取る計算
    sloped: bool = False
        微分する式と同じく, 途中の値を残すか

    Returns
    ----------
    load: Load
        1 点ごとに増える大きさ
    """
    weights = []
    for count in (1, 2):
        with torch.set_grad_enabled(sloped), Weight() as weight:
            calculate(count)
        weights.append(weight)

    return load_of(*weights)


def test_load_counts_what_calculations_hold() -> None:
    """
    1 点ごとに増える大きさは, 立体の畳み込みでは計算に使う場所も数え, 微分する式では途
    中の値を足し合わせ, 点の数に依らない表は数えないことを確かめる関数

    Returns
    ----------
    None
    """
    solid, flat = nn.Conv3d(2, 4, 3, padding=1), nn.Conv2d(2, 4, 3, padding=1)
    size = 4 * 8 ** 3
    assert load_with(lambda count: solid(torch.ones(count, 2, 8, 8, 8))) == (
        size, (COPIES + 27) * size
    )
    size = 4 * 8 ** 2
    assert load_with(lambda count: flat(torch.ones(count, 2, 8, 8))) == (
        size, COPIES * size
    )

    # 微分する式では, 渡した値 (32 x 4 個) と 2 つの層の値を全て残す
    load = load_with(lambda count: flat(flat(
        torch.ones(count, 2, 8, 8)
    )[:, :2]), sloped=True)
    assert load == (size, size // 2 * 2 + 2 * size)

    # 点の数に依らない表は, 点を分けても減らない
    assert load_with(lambda count: torch.ones(1000, 1000) + 1) == (1, 1)
