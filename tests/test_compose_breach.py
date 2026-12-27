# 満たす式を破った量を, 比べる値に対する割合でも残すことのテスト
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from ml_found import load_evaluations
from ml_found.compose import Composition
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from test_compose import LAYOUT, Net, learn


def share_of(formula: str, values: Optional[dict] = None, **known: Any) -> Any:
    """
    決まっている値だけの満たす式の, 破った量の割合を返す関数

    Parameters
    ----------
    formula: str
        満たす式
    values: Optional[dict] = None
        途中の量
    known: Any
        決まっている値

    Returns
    ----------
    share: Any
        割合 (決められなければ None)
    """
    composition = Composition({
        "unknowns": {"p": {}}, "constants": known, "values": values or {},
        "terms": {"条件": {"formula": formula}}
    })
    joint = joint_of(composition, None, 0)
    share = composition.breach_shares(composition.scope(joint, {}))["条件"]

    return share


@pytest.mark.parametrize(("formula", "known", "wanted"), [
    # 同じくらい破っていても, 比べる値の大きさで割合が変わる
    ("x >= 850", {"x": 849.9}, 0.1 / 850),
    ("w >= 0.0001", {"w": 0.00004}, 0.6),
    ("x >= 850", {"x": 900.0}, 0.0),
    # 片側へ寄せた式も, 足し引きする値の大きさで割る
    ("a - b == 0", {"a": 1000.0, "b": 1001.0}, 1 / 1001),
    ("-(b - a) - 0 == 0", {"a": 1000.0, "b": 1001.0}, 1 / 1001),
    ("差 == 0", {"a": 1000.0, "b": 1001.0}, 1 / 1001),
    # 並べた上限は, 要素ごとの割合の最大
    ("v <= top", {"v": [51.0, 1e9], "top": [50.0, 1e9]}, 1 / 51),
    # 0 と比べる値もほぼ 0 なら, 割合を決めない
    ("x >= 0", {"x": -1e-8}, None),
    ("x >= 0", {"x": -3.0}, 1.0),
    ("v >= 0", {"v": [-1e-8, 2.0]}, None)
])
def test_share_is_relative_to_compared_values(
    formula: str, known: dict, wanted: Optional[float]
) -> None:
    """
    破った量を, 式の左と右の値の大きさで割ることを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    known: dict
        決まっている値
    wanted: Optional[float]
        割合

    Returns
    ----------
    None
    """
    values = {"差": "a - b"} if "差" in formula else {}
    share = share_of(formula, values, **known)
    assert share == (wanted if wanted is None else (
        pytest.approx(wanted, rel=1e-3)
    ))


def test_equation_is_divided_by_the_largest_point() -> None:
    """
    座標の点ごとに計算する方程式は, 値が 0 を横切る点でも, 全ての点の大きさで割
    ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "terms": {"条件": {"formula": "x + 0.01 = x"},
                  "学ぶ": {"formula": "mean(u^2)"}}
    })
    joint = joint_of(composition, {"u": Net(1, 1)}, 0)
    scope = composition.scope(joint, {"x": torch.linspace(0, 1, 11)[:, None]})
    assert composition.breach_shares(scope) == {
        "条件": pytest.approx(0.01, rel=1e-3)
    }


def test_random_conditions_do_not_change_other_values() -> None:
    """
    乱数を引く条件の割合を計算しても, 後で測る値が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"p": {}}, "values": {"揺れ": "p + normal(3)"},
        "terms": {"条件": {"formula": "揺れ + normal(3) <= 0"}},
        "measures": {"量": {"formula": "mean(normal(100))"}}
    })
    joint = joint_of(composition, None, 0)
    scope = composition.scope(joint, {}, composition.generator("test"))
    composition.breaches(scope)
    before = scope.generator.get_state()
    share = composition.breach_shares(scope)["条件"]
    assert share is not None and share >= 0
    assert torch.equal(scope.generator.get_state(), before)
    found = [totals_of(composition, joint, loaders_of(composition)["test"],
                       "test", torch.device("cpu")) for _ in range(2)]
    assert found[0] == found[1]


def test_share_is_saved_in_the_result(tmp_path: Path) -> None:
    """
    式ごとの値の表に, 満たす式だけの割合が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, LAYOUT, epochs=2)
    table = next(item for item in load_evaluations(run_dir)
                 if item["name"] == "terms")
    rows = {row["name"]: row for row in table["rows"]}
    assert rows["近さ"]["worst_share"] is None
    row = rows["間隔"]
    assert 0 <= row["worst_share"] <= 1
    assert (row["worst_share"] > 0) == (row["worst"] > 0)
    assert "worst_share" in table["description"]
