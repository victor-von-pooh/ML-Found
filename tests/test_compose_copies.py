"""
乱数から作った値が学習のデータの写しになっていないかを測り, 実験に残すテスト
"""

import math
from functools import partial
from pathlib import Path
from typing import Any, Callable

import pytest
import torch
from torch import nn

from ml_found import load_evaluations
from ml_found.compose import composer, copies
from ml_found.compose.copies import nearest
from ml_found.training import trainer
from test_compose import evaluation, learn


class Album(nn.Module):
    # 覚えた画像の 1 つに, ノイズを足して返すモデル
    def __init__(self, pictures: torch.Tensor, noise: float):
        # 親クラスのコンストラクタを呼び出す
        super(Album, self).__init__()

        # 画像と, 足すノイズの大きさ, 学習するパラメータを保存
        self.register_buffer("pictures", pictures)
        self.noise = noise
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        """
        乱数の一番大きい列の番号の画像を返す関数

        Parameters
        ----------
        code: torch.Tensor
            乱数 (件数, 画像の数 + 1). 最後の列はノイズの種

        Returns
        ----------
        picture: torch.Tensor
            画像
        """
        picture = self.pictures[code[:, :-1].argmax(dim=1)]
        shift = torch.sin(picture * 99 + code[:, -1:, None, None] * 99)
        picture = (picture + self.noise * shift) * self.weight

        return picture


def pictures(shape: tuple[int, ...], count: int = 12) -> dict:
    """
    分割ごとの, 値が無作為な配列を作る関数

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の形
    count: int = 12
        学習に使う件の数

    Returns
    ----------
    tensors: dict
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {
        split: {"x": torch.rand(size, *shape, generator=generator)}
        for split, size in (("train", count), ("valid", 6), ("test", 6))
    }

    return tensors


def drawn(formula: str = "G(normal(件数, 13))", **options: object) -> dict:
    """
    画像を作るモデルの課題の定義を返す関数

    Parameters
    ----------
    formula: str = "G(normal(件数, 13))"
        使う値の式
    **options: object
        使う値の設定

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "models": {"G": {}},
        "terms": {"差": {
            "formula": "mean(G(normal(12, 13))) + 0 * mean(x)"
        }},
        "uses": {"新しい絵": {"formula": formula, **options}}
    }

    return definition


def noted(steps: list[str], name: str, whole: Callable, *given: Any) -> None:
    """
    名前を残してから, 元の関数を呼ぶ関数

    Parameters
    ----------
    steps: list[str]
        名前を足す並び
    name: str
        残す名前
    whole: Callable
        元の関数
    *given: Any
        元の関数に渡す値

    Returns
    ----------
    None
    """
    steps.append(name)
    whole(*given)


@pytest.mark.parametrize("used", [True, False])
@pytest.mark.parametrize("settings", [
    {}, {"early_stopping": {"use": True, "patience": 1}},
    {"resume_from": "last.pt"}
])
def test_memory_is_released_after_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict, used: bool
) -> None:
    """
    早く打ち切った学習でも, 再開した学習でも, 使う値の無い課題でも, 学習が終わった所
    と, 使う値を保存した所で, 使っていない GPU のメモリを 1 回ずつ返す
    """
    tensors = pictures((1, 8, 8))
    model, definition = Album(tensors["train"]["x"], 0.05), drawn()
    if not used:
        del definition["uses"]
    if "resume_from" in settings:
        _, run_dir = learn(tmp_path / "first", definition, {"G": model},
                           tensors=tensors, epochs=1, rate=1e-6)
        settings = {"resume_from": str(run_dir / "last.pt")}
    steps: list[str] = []
    for module, name in ((trainer, "release_memory"),
                         (composer, "save_results"),
                         (composer, "release_memory"),
                         (composer, "save_copies")):
        monkeypatch.setattr(module, name, partial(
            noted, steps, name, getattr(module, name)
        ))
    learn(tmp_path / "second", definition, {"G": model}, tensors=tensors,
          epochs=3, rate=1e-6, **settings)
    assert steps == ["release_memory", "save_results", "release_memory",
                     "save_copies"]


@pytest.mark.parametrize("shape, form", [
    ((1, 8, 8), "picture"), ((16, 9, 8), "array")
])
@pytest.mark.parametrize("noise", [0.05, 1.0])
def test_copies_are_measured(
    tmp_path: Path, shape: tuple[int, ...], form: str, noise: float
) -> None:
    """
    学習した絵をほとんどそのまま出すモデルでは, 学習に使っていない絵よりずっと
    近くなる. 作り替えて出すモデルでは, 同じくらい離れる
    """
    tensors = pictures(shape)
    model = Album(tensors["train"]["x"], noise)
    _, run_dir = learn(tmp_path, drawn(), {"G": model}, tensors=tensors,
                       epochs=1, rate=1e-6)
    found = evaluation(run_dir, "copies")
    row, = found["rows"]
    assert (row["name"], row["column"], row["form"], row["count"]) == (
        "新しい絵", "x", form, 12
    )
    # 0 から 1 の無作為な値どうしの差は, sqrt(1 / 6) の近く
    assert 0.3 < row["held"] < math.sqrt(1 / 6) + 0.03
    assert (row["made"] < row["held"] * 0.5) is (noise < 0.5)


@pytest.mark.parametrize("shape, formula, options", [
    # 音として聞く値, 点の集まりと短い波形の形
    ((1, 8, 2000), "G(normal(件数, 13))[:, 0, 0]", {"sound": 8000}),
    ((40, 3), "G(normal(件数, 13)[:, :])[:, 0]", {}),
    # データと違う形と, 乱数を使わない式
    ((1, 8, 8), "G(normal(件数, 13))[:, :, :4]", {}),
    ((1, 8, 8), "x * 2", {}),
])
def test_values_without_a_distance_are_skipped(
    tmp_path: Path, shape: tuple[int, ...], formula: str, options: dict
) -> None:
    """
    近さを測れない値と, 乱数から作っていない値では, 何も残さない
    """
    tensors = pictures(shape)
    model = Album(tensors["train"]["x"].reshape(12, 1, *shape[-2:]), 0.05)
    _, run_dir = learn(tmp_path, drawn(formula, **options), {"G": model},
                       tensors=tensors, epochs=1, rate=1e-6)
    assert "copies" not in {
        item["name"] for item in load_evaluations(run_dir)
    }


def test_large_data_is_thinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    学習のデータが多ければ, 全体から同じ間隔で選んだ件とだけ比べる
    """
    generator = torch.Generator().manual_seed(0)
    data = torch.rand(300, 1, 8, 8, generator=generator)
    train = {"x": data, "番号": torch.arange(300)}
    held = {"x": torch.rand(20, 1, 8, 8, generator=generator),
            "番号": torch.arange(20)}
    whole = nearest(data[1:3].clone(), train, held)
    assert (whole.made, whole.count) == (pytest.approx(0, abs=1e-3), 300)

    # 選ばなかった件の写しは見つからない
    monkeypatch.setattr(copies, "NUMBERS", 64 * 100)
    part = nearest(data[1:3].clone(), train, held)
    assert part.count == 100 and part.made > 0.2

    # 検証に学習と同じ件が入っていれば, 比べる差が無い
    monkeypatch.setattr(copies, "NUMBERS", 64 * 300)
    assert nearest(data[:2].clone(), train, train) is None
