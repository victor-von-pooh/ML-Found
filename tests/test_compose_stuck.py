"""
求める値をどう変えても値の変わらない式を, 学習の前に伝えるテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import torch

from ml_found.compose import definition_errors
from ml_found.compose.parts import CHUNK, Batches
from test_compose import evaluation, learn, solution

# 8 か所の住所 (横と縦), 荷物の重さ, 整数の締切と手間, 種類の番号
PLACES = {
    "住所": torch.tensor([
        [0.1, 0.9], [0.4, 0.2], [0.8, 0.7], [0.3, 0.5],
        [0.9, 0.1], [0.6, 0.6], [0.2, 0.3], [0.7, 0.4]
    ]),
    "重さ": torch.tensor([3.0, 1.0, 4.0, 1.5, 9.0, 2.0, 6.0, 5.0]),
    "締切": torch.tensor([900, 950, 980, 970, 990, 940, 960, 930]),
    "手間": torch.tensor([3, 1, 4, 2, 9, 5, 6, 7]),
    "種類": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
}


# 時刻の順に並んだ 640 件の入力. 前半は 0 で, 後半に上がる
RISING = torch.relu(torch.linspace(-0.5, 0.5, 640))


def only(*rows: int) -> torch.Tensor:
    """
    選んだ件だけが 1 で, ほかは 0 の 640 件の入力を作る関数

    Parameters
    ----------
    rows: int
        1 にする件の番号

    Returns
    ----------
    values: torch.Tensor
        件ごとの入力
    """
    values = torch.zeros(640)
    values[list(rows)] = 1.0

    return values


def route(*formulas: str, count: int = 8, **parts: dict) -> dict:
    """
    順番を求める課題の定義を作る関数

    Parameters
    ----------
    formulas: str
        小さくする式と条件
    count: int = 8
        並べる物の数
    parts: dict
        ほかの項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "unknowns": {"順番": {"order": count}},
        "terms": {f"式{index}": {"formula": formula}
                  for index, formula in enumerate(formulas)},
        "search": {"budget": 40}, **parts
    }

    return definition


def errors_of(definition: dict) -> list[str]:
    """
    住所などのデータを渡して, 学習の前の確認をする関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    errors: list[str]
        直す所の文
    """
    errors = definition_errors(
        definition, tensors={"train": PLACES, "test": PLACES}
    )

    return errors


@pytest.mark.parametrize("formulas, values, words", [
    (["sum(norm(住所[順番] - roll(住所[順番], 1), dim=1))"], {},
     "行の並びに働かせるなら、roll(住所[順番], 1, dim=0) と"),
    (["sum(norm(並べた - 隣, dim=1))"],
     {"並べた": "住所[順番]", "隣": "roll(並べた, 1)"},
     "roll(並べた, 1, dim=0) と"),
    (["sum(max(cumsum(住所[順番]), dim=1))"], {},
     "「cumsum(住所[順番])」の cumsum は、dim を書かないと"),
    # 荷物の並べ替えだけの条件は, 破った量が変わらない
    (["sum(重さ[順番])", "重さ[順番] <= 5"], {}, "全てを足すだけの式"),
    # 足すと 0 になる式は, 計算の丸めの分だけが残る
    (["sum(重さ[順番] - 重さ[roll(順番, 1)])"], {}, "全てを足すだけの式"),
    # 番号に使う整数の列があっても, 見つけられる
    (["sum(one_hot(種類[順番], 3) @ arange(3))"], {}, "全てを足すだけの式")
])
def test_order_without_effect(
    formulas: list[str], values: dict, words: str
) -> None:
    """
    順番をどう変えても値の変わらない式を止め, 直し方を書くことを確かめる関数

    Parameters
    ----------
    formulas: list[str]
        小さくする式と条件
    values: dict
        途中の量
    words: str
        直し方の文の一部

    Returns
    ----------
    None
    """
    errors = errors_of(route(*formulas, values=values))
    assert len(errors) == 1 and "「順番」を無作為に" in errors[0], errors
    assert "値がどれも変わりません" in errors[0] and words in errors[0]


@pytest.mark.parametrize("definition", [
    route("sum(norm(住所[順番] - roll(住所[順番], 1, dim=0), dim=1))"),
    route("sum(norm(住所[順番] - 住所[roll(順番, 1)], dim=1))"),
    # 荷物を足す式は変わらないが, 道のりは変わる
    route("sum(重さ[順番])",
          "sum(norm(住所[順番] - 住所[roll(順番, 1)], dim=1))"),
    route("cumsum(重さ[順番])[3] <= 12"),
    # 締切に余裕があり, 今のデータではどの順でも遅れが 0. 締切は整数の列
    route("sum(max(cumsum(手間[順番]) - 締切[順番], 0))"),
    route("sum(max(cumsum(重さ[順番]) - 500, 0))"),
    # 番号に使う列は大きさを変えられないが, 締切は変えられる
    route("sum(max(cumsum((手間 + arange(3)[種類])[順番]) - 締切[順番], 0))"),
    # 3 か所を回る順は, どの順でも同じ道のり
    route("sum(norm(住所[順番] - 住所[roll(順番, 1)], dim=1))", count=3),
    # 番号の求める値は, 当たりの少ない式でも探せば見つかることがある
    {"unknowns": {"箱": {"choice": 500}},
     "terms": {"当たり": {"formula": "-sum(1 - min(abs(箱 - 321), 1))"}},
     "search": True}
])
def test_order_with_effect(definition: dict) -> None:
    """
    値が変わる式と, 今のデータでたまたま値が変わらない式を止めないことを確かめ
    る関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    None
    """
    assert errors_of(definition) == []


@pytest.mark.parametrize("formula, words", [
    ("sum(重さ) * sum(softmax(割合))", "「割合」によって値が変わる式に"),
    ("sum(割合 - mean(割合))", "「割合」によって値が変わる式に"),
    ("sum(relu(割合 - 5))", "範囲が狭過ぎないか"),
    ("sum(重さ * softmax(割合))", None), ("mean((割合 - 0.2)^2)", None),
    ("sum(round(割合))", "search: true")
])
def test_solved_without_effect(formula: str, words: Optional[str]) -> None:
    """
    勾配で解く課題でも, 値の変わらない式を止めることを確かめる関数

    Parameters
    ----------
    formula: str
        小さくする式
    words: Optional[str]
        直し方の文の一部 (None なら止めない)

    Returns
    ----------
    None
    """
    errors = errors_of({
        "unknowns": {"割合": {"shape": [8], "low": 0, "high": 1}},
        "terms": {"値": {"formula": formula}}
    })
    if words is None:
        assert errors == []
    else:
        assert len(errors) == 1 and words in errors[0], errors


@pytest.mark.parametrize("formula, shape, inputs, stops", [
    # 1 回に渡す 32 件の中では, 値が変わらないことがある課題
    ("mean((速さ * 入力 - 記録)^2)", [], RISING, False),
    ("mean((速さ * 入力 - 記録)^2)", [], RISING.flip(0), False),
    ("mean((速さ * 入力 - 記録)^2)", [], only(100, 401, 402), False),
    # 件と 1 つずつ対応する値. いつも全ての件を渡す
    ("mean((速さ * 入力 - 記録)^2)", [640], RISING, False),
    ("mean((速さ * 入力 - 記録)^2)", [640], only(100, 401, 402), False),
    # どの件でも値が変わらない課題
    ("mean((速さ * 入力 - 記録)^2)", [], only(), True),
    ("mean((速さ - 速さ) * 入力)", [], RISING, True),
    ("mean((速さ * 入力 - 記録)^2)", [640], only(), True)
], ids=["half", "reversed", "few", "paired-half", "paired-few", "zero",
        "cancelled", "paired-zero"])
def test_effect_is_looked_for_in_all_rows(
    formula: str, shape: list[int], inputs: torch.Tensor, stops: bool
) -> None:
    """
    データを小分けに渡す課題では, 全ての件で値が変わらないときだけ止めることを
    確かめる関数

    Parameters
    ----------
    formula: str
        小さくする式
    shape: list[int]
        求める値の形
    inputs: torch.Tensor
        件ごとの入力
    stops: bool
        止めるか

    Returns
    ----------
    None
    """
    rows = {"入力": inputs, "記録": 3 * inputs}
    errors = definition_errors(
        {"unknowns": {"速さ": {"shape": shape}},
         "terms": {"差": {"formula": formula}}},
        tensors={"train": rows, "valid": rows},
        cfg={"data": {"batch_size": 32}}
    )
    assert len(errors) == int(stops), errors
    assert all("「速さ」を無作為に" in error for error in errors)


def test_rows_in_time_order_are_learned(tmp_path: Path) -> None:
    """
    前半の入力が 0 の, 時刻の順に並んだデータで学習し, 答えに届くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = {"入力": RISING, "記録": 3 * RISING}
    _, run_dir = learn(
        tmp_path, {"unknowns": {"速さ": {}}, "terms": {
            "差": {"formula": "mean((速さ * 入力 - 記録)^2)"}
        }}, tensors={"train": rows, "valid": rows}, epochs=40, rate=5e-2,
        batch_size=32
    )
    assert solution(run_dir)["速さ"][0] == pytest.approx(3, rel=1e-2)


@pytest.mark.parametrize("count, size", [
    (640, 32), (CHUNK + 1, 32), (2 * CHUNK + 5, CHUNK + 3), (33, 32)
])
def test_rest_has_every_row(count: int, size: int) -> None:
    """
    全体から同じ間隔で選んだ件と, 残りを調べるための分け方が, 全ての件を同じ件
    数ずつ渡すことを確かめる関数

    Parameters
    ----------
    count: int
        データの件数
    size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    batches = Batches({"番号": torch.arange(count)}, size, True)
    chosen = batches.even()["番号"]
    assert len(chosen.unique()) == size
    assert chosen[0] == 0 and chosen[-1] == count - 1
    parts = [batch["番号"] for batch in batches.rest()]
    assert torch.cat(parts).unique().tolist() == list(range(count))
    assert len({len(part) for part in parts}) == 1

    # 1 回で全ての件を渡すなら, 残りは無い
    whole = Batches({"番号": torch.arange(size)}, size, True)
    assert whole.even()["番号"].tolist() == list(range(size))
    assert list(whole.rest()) == []


def test_level_search(tmp_path: Path) -> None:
    """
    どの組でも値が同じだったときだけ, 結果の説明に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    late = "sum(max(cumsum(手間[順番]) - 締切[順番], 0))"
    road = "sum(norm(住所[順番] - 住所[roll(順番, 1)], dim=1))"
    for name, formula, level in (("late", late, True), ("road", road, False)):
        _, run_dir = learn(tmp_path / name, route(formula), tensors={
            "train": PLACES, "test": PLACES
        }, epochs=1)
        for table in ("search", "terms"):
            text = evaluation(run_dir, table)["description"]
            assert ("どの答えでも値が同じかもしれない" in text) == level, text
