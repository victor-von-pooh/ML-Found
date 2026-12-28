# 式の値を, 学習用のデータの始めの 2 件で計算する関数のテスト
from typing import Callable

import pytest
import torch
from torch import nn

from ml_found.compose import definition_errors, sample_value
from ml_modelcontrol.formula.syntax import FormulaError


class Patches(nn.Module):
    # 画像を 4 x 4 画素ごとの特徴の並びにするモデル (特徴は 7 個)
    def __init__(self):
        super(Patches, self).__init__()
        self.layer = nn.Conv2d(3, 7, 4, stride=4)
        self.norm = nn.BatchNorm2d(7)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        位置ごとの特徴を返す関数
        """
        hidden = self.norm(self.layer(image)).flatten(2).transpose(1, 2)

        return hidden


DEFINITION = {
    "models": {"E": {"frozen": True}, "P": {}},
    "values": {"h": "E(image)", "m": "mean(h, dim=1)", "z": "P(m)"},
    "terms": {"小さく": {"formula": "mean((z - y) ^ 2)"}}
}
TENSORS = {
    "train": {"image": torch.arange(5 * 3 * 8 * 8).reshape(5, 3, 8, 8) / 960,
              "y": torch.arange(5.0)[:, None]},
    "valid": {"image": torch.zeros(4, 3, 8, 8), "y": torch.zeros(4, 1)}
}


@pytest.mark.parametrize(("formula", "shape"), [
    ("h", [2, 4, 7]), ("m", [2, 7]), ("cat(m, y, dim=1)", [2, 8]),
    ("mean(h)", []), ("transpose(h)", [2, 7, 4])
])
def test_size_before_model_is_built(formula: str, shape: list[int]) -> None:
    """
    受け取るモデル P がまだ無くても, P に渡す値を計算できる
    """
    value = sample_value(DEFINITION, formula, {"E": Patches()}, TENSORS)
    assert list(value.shape) == shape
    assert not value.requires_grad


def test_built_model_learns() -> None:
    """
    計算した大きさで組み立てたモデルは, 学習の前の確認で直す所が無い
    """
    networks = {"E": Patches()}
    size = sample_value(DEFINITION, "m", networks, TENSORS).shape[1]
    networks["P"] = nn.Linear(size, 1)
    assert definition_errors(DEFINITION, networks, TENSORS) == []


def test_model_and_random_numbers_stay() -> None:
    """
    計算しても, モデルの状態 (学習の印, BatchNorm の平均) と, この後に引く乱数
    は変わらない
    """
    network = Patches()
    before = {name: value.clone()
              for name, value in network.state_dict().items()}
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    first = sample_value(DEFINITION, "h", {"E": network}, TENSORS)
    assert torch.equal(torch.rand(3), expected)
    assert network.training and network.norm.training
    assert all(torch.equal(value, before[name])
               for name, value in network.state_dict().items())

    # 並べ替えずに, 学習用の先頭の 2 件
    network.eval()
    assert torch.allclose(first, network(TENSORS["train"]["image"][:2]))


@pytest.mark.parametrize(("definition", "formula", "networks", "shape"), [
    ({"unknowns": {"x": {"shape": [1, 3, 8, 8], "low": 0, "high": 1}},
      "models": {"E": {"frozen": True}},
      "terms": {"a": {"formula": "mean(E(x))"}}},
     "E(x)", lambda: {"E": Patches()}, [1, 4, 7]),
    ({"places": {"t": [0, 1]}, "models": {"u": {}}, "points": 16,
      "check_points": 16, "values": {"v": "d(u(t), t)"},
      "terms": {"a": {"formula": "mean(v ^ 2)"}}},
     "cat(t, v, dim=1)", lambda: {
         "u": nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
     }, [16, 2])
])
def test_tasks_without_data(
    definition: dict, formula: str, networks: Callable[[], dict],
    shape: list[int]
) -> None:
    """
    データの無い課題でも, 求める画像と, 微分した値の大きさが分かる
    """
    value = sample_value(definition, formula, networks())
    assert list(value.shape) == shape


@pytest.mark.parametrize(("formula", "shape"), [
    ("m", [2, 7]), ("cat(m, c, dim=1)", [2, 11]), ("c", [2, 4]),
    ("m * reshape(w, -1, 1)", [2, 7])
])
def test_values_for_each_row(formula: str, shape: list[int]) -> None:
    """
    件の数を書かない求める値も, 特徴と同じ始めの 2 件の分だけを使って計算できる
    """
    definition = {**DEFINITION, "unknowns": {
        "c": {"each": True, "shape": [4]}, "w": {"each": True}
    }}
    value = sample_value(definition, formula, {"E": Patches()}, TENSORS)
    assert list(value.shape) == shape


def test_rows_without_data_are_told() -> None:
    """
    データが無くて件の数が決まらなければ, 学習の前と同じ文で止める
    """
    definition = {"unknowns": {"c": {"each": True}},
                  "terms": {"a": {"formula": "mean(c ^ 2)"}}}
    with pytest.raises(FormulaError) as error:
        sample_value(definition, "c")
    assert "「c」の each は、件の数だけ値を求める印です。" in str(error.value)


@pytest.mark.parametrize(("formula", "words"), [
    ("z", "先にモデル P を組み立ててください。"),
    ("cat(P(m), m, dim=1)", "先にモデル P を組み立ててください。"),
    ("m @ m", "「m @ m」を計算できません")
])
def test_reason_is_told(formula: str, words: str) -> None:
    """
    まだ無いモデルを使う式と, 計算できない式は, 理由を伝えて止める
    """
    with pytest.raises(FormulaError) as error:
        sample_value(DEFINITION, formula, {"E": Patches()}, TENSORS)
    assert words in str(error.value)
