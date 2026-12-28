"""
求める値をどう変えても値の変わらない式を, 学習の前に伝えるテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import torch

from ml_found.compose import definition_errors
from test_compose import evaluation, learn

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
