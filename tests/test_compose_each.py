"""
件と 1 つずつ対応すると書いた求める値 (each) の行の数が, データの件数から決まることを
確かめるテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import torch
from torch import nn
import yaml

from ml_found.compose import Composition, definition_errors

from test_compose import evaluation, learn, solution
from test_compose_once import WIDTH, parts
from test_compose_pairing import RETURNS, Drawer, coded, images_of


def each(formula: str = "mean((w - y)^2)", **item: object) -> dict:
    """
    件ごとの値 w を求める課題の定義を作る関数

    Parameters
    ----------
    formula: str = "mean((w - y)^2)"
        小さくする式
    item: object
        w の設定に足す項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {"unknowns": {"w": {"each": True, **item}},
                  "terms": {"差": {"formula": formula}}}

    return definition


@pytest.mark.parametrize(("count", "batch_size"), [
    (12, 64), (20, 64), (20, 4)
])
def test_rows_follow_training_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int,
    batch_size: int
) -> None:
    """
    画像 1 枚ごとの潜在変数の行の数が, 検証用でなく学習用の枚数になり, 数を書いた
    ときと同じ答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        計算の軽い課題でも小分けに渡すために使う
    count: int
        学習用の枚数
    batch_size: int
        1 回に渡す枚数

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    tensors = {"train": images_of(count), "valid": images_of(6, 1)}
    found = {}
    for name, item in {"each": {"each": True, "shape": [4]},
                       "count": {"shape": [count, 4]}}.items():
        torch.manual_seed(0)
        definition = {**coded(count), "unknowns": {"z": item}}
        with pytest.warns(UserWarning, match="検証も学習用の件で測りました"):
            composer, run_dir = learn(
                tmp_path / name, definition, {"G": Drawer()}, tensors=tensors,
                epochs=5, batch_size=batch_size
            )
        assert composer.composition.paired == ["z"]
        assert composer.composition.followed == (
            ("z",) if batch_size == 4 else ()
        )
        found[name] = solution(run_dir)["z"]

        # config には書いたまま残るので, 件数の違うデータでも使える
        saved = yaml.safe_load((run_dir / "config.yaml").read_text())
        assert saved["compose"]["unknowns"]["z"] == item
    assert torch.tensor(found["each"]).shape == (count, 4)
    assert found["each"] == found["count"]


@pytest.mark.parametrize("split", [True, False], ids=["split", "whole"])
def test_rows_follow_images_of_fixed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: bool
) -> None:
    """
    固定したモデルの値を 1 回だけ計算してデータと入れ替えても, 件ごとの値の行の
    数は変わらず, 数を書いたときと同じ結果になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        計算の軽い課題でも小分けに渡すために使う
    split: bool
        件を小分けに渡すなら True, 全ての件を一度に渡すなら False

    Returns
    ----------
    None
    """
    if split:
        monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    found = {}
    for name, item in {"each": {"each": True, "shape": [4]},
                       "count": {"shape": [33, 4]}}.items():
        definition = {
            "models": {"E": {"frozen": True}, "P": {}},
            "unknowns": {"c": item},
            "terms": {"作り直す": {
                "formula": "mean((P(c) - mean(E(a), dim=1))^2)"
            }}
        }
        networks, tensors = parts()
        networks = {"E": networks["E"], "P": nn.Linear(4, WIDTH)}
        composer, run_dir = learn(
            tmp_path / name, definition, networks, tensors=tensors, epochs=4,
            batch_size=8
        )
        # 固定したモデルは, 値を残した後は持たない
        assert "E" not in composer.model.fixed
        assert composer.composition.followed == (("c",) if split else ())
        found[name] = solution(run_dir)["c"]
    assert torch.tensor(found["each"]).shape == (33, 4)
    assert found["each"] == found["count"]


def test_one_number_for_each_row(tmp_path: Path) -> None:
    """
    形を書かなければ 1 件に 1 つの数で, 件の順に並ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = [f"銘柄 {number}" for number in range(5)]
    _, run_dir = learn(
        tmp_path, each("mean((w - 10 * 利回り)^2)", rows=names, low=0, high=1),
        tensors={"train": RETURNS, "test": RETURNS}, epochs=400, rate=0.05
    )
    assert solution(run_dir)["w"] == pytest.approx(
        [0.2, 0.9, 0.3, 0.5, 0.1], abs=0.01
    )


@pytest.mark.parametrize("kind", [{"binary": True}, {"low": 0, "high": 1}])
def test_rows_follow_given_tables(tmp_path: Path, kind: dict) -> None:
    """
    分割に分けずに毎回渡す表では, 表の行の数だけ求めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: dict
        求める値の種類か範囲

    Returns
    ----------
    None
    """
    definition = each("-sum(w * 値段)", **kind)
    definition["terms"]["重さ"] = {"formula": "sum(w * 重さ) <= 3"}
    given = {"値段": torch.tensor([5.0, 1.0, 4.0]),
             "重さ": torch.tensor([2.0, 2.0, 1.0])}
    _, run_dir = learn(tmp_path, definition, given=given, epochs=300,
                       rate=0.02)
    assert solution(run_dir)["w"] == pytest.approx([1, 0, 1], abs=0.05)
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert rows["重さ"]["worst"] < 0.05


def test_rows_with_condition_and_range(tmp_path: Path) -> None:
    """
    件ごとの値と, 範囲のある 1 つの値を, 守る条件でつないだ課題が, 学習の終わりま
    で通って最適な答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = each("上限 - sum(w * 値段)", low=0, high=1)
    definition["unknowns"]["上限"] = {"low": 0, "high": 10}
    definition["terms"]["重さ"] = {"formula": "sum(w * 重さ) <= 上限"}
    given = {"値段": torch.tensor([5.0, 1.0, 4.0]),
             "重さ": torch.tensor([2.0, 2.0, 1.0])}
    _, run_dir = learn(tmp_path, definition, given=given, epochs=1000,
                       rate=0.02)
    # 値段が重さより大きい 1 つ目と 3 つ目だけを選び, 上限はその重さの合計
    found = solution(run_dir)
    assert found["w"] == pytest.approx([1, 0, 1], abs=0.05)
    assert found["上限"] == pytest.approx([3], abs=0.1)


@pytest.mark.parametrize(("item", "given", "words"), [
    ({}, None, "データが無いので、件の数が決まりません"),
    ({}, {"y": torch.rand(5), "距離": torch.rand(4, 4)},
     "y は 5 行、距離 は 4 行"),
    ({"each": 3}, {"y": torch.rand(5)}, "each には、true か false を"),
    ({"shape": "16"}, {"y": torch.rand(5)}, "shape には、1 以上の整数を"),
    ({"rows": ["東", "西"]}, {"y": torch.rand(5)}, "rows は 5 個"),
    ({"each": False}, {"y": torch.rand(5)}, None),
    ({"order": 4}, {"y": torch.rand(5)}, None)
])
def test_unclear_rows_are_told(
    item: dict, given: Optional[dict], words: Optional[str]
) -> None:
    """
    件の数が決まらない課題と, 書き方の間違いを, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    item: dict
        w の設定に足す項目
    given: Optional[dict]
        毎回渡す値
    words: Optional[str]
        伝える文に入る言葉 (None なら止めない)

    Returns
    ----------
    None
    """
    formula = "mean((w[:, 0] - y)^2)" if "order" in item else "mean((w - y)^2)"
    errors = definition_errors(each(formula, **item), given=given)
    assert len(errors) == int(words is not None), errors
    assert words is None or words in errors[0]


def test_unfilled_rows_are_not_used() -> None:
    """
    件の数を足していない定義を, 1 件分の形のまま使わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="件の数が足してありません"):
        Composition(each())
