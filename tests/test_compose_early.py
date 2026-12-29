# 途中の量と繰り返しで計算した値から, 求める値を始める課題のテスト
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from test_compose import learn, solution

from ml_found.compose import definition_errors
from ml_found.compose.definition import Composition, joint_of

# 1 歩ごとの長さと曲がる角度を記録した, 台車の道 (30 歩)
STEPS = 30
WALK = {"long": torch.full((STEPS, 1), 1.02),
        "turn": torch.full((STEPS, 1), 0.2)}


def walk_plan(start: str, **parts: dict) -> dict:
    """
    記録から計算した道 path の近くで, 出発した所に戻る道 p を求める課題を作る関数

    Parameters
    ----------
    start: str
        p の始めの値の式
    parts: dict
        足すか, 替える項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "constants": {"half": 0.5}, "values": {"path": "stack(x, y, dim=1)"},
        "loops": {"walk": {"steps": STEPS, "state": {
            "way": {"start": 0, "next": "way + turn[step, 0]"},
            "x": {"start": 0, "next": "x + long[step, 0] * cos(way)"},
            "y": {"start": 0, "next": "y + long[step, 0] * sin(way)"}
        }}},
        "unknowns": {"p": {"shape": [STEPS + 1, 2], "start": start}},
        "terms": {"near": {"formula": "mean((p - path)^2)"},
                  "back": {"formula": "p[-1] = p[0]"}},
        "steps": 10
    }
    for part, items in parts.items():
        definition[part] = {**definition.get(part, {}), **items}

    return definition


def first_paths(definition: dict) -> np.ndarray:
    """
    学習の前の道 p を, 始めの値の違う組ごとに返す関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    paths: np.ndarray
        組, 歩, 横と縦の順に並べた値
    """
    unknowns = joint_of(Composition(definition, WALK), {}, 0).unknowns
    paths = []
    for number in range(definition.get("starts", 1)):
        if "starts" in definition:
            unknowns.leader.fill_(number)
        paths.append(unknowns.actual()["p"].detach().numpy())
    paths = np.stack(paths)

    return paths


@pytest.mark.parametrize("start", [
    # 途中の量と, 繰り返しで進めた状態
    "path", "stack(x, y, dim=1)", "path + 0 * half",
    # 途中の量と, 記録の列を一緒に使う式
    "path + 0 * mean(long)"
])
def test_starts_are_calculated_from_rows_and_loops(start: str) -> None:
    """
    途中の量と繰り返しの値を書いた始めの値が, 記録を 1 歩ずつ足した道と同じにな
    ることを確かめる関数

    Parameters
    ----------
    start: str
        始めの値の式

    Returns
    ----------
    None
    """
    way = np.arange(STEPS) * 0.2
    path = np.cumsum(1.02 * np.stack([np.cos(way), np.sin(way)], 1), axis=0)
    plan = walk_plan(start)
    assert definition_errors(plan, given=WALK) == []
    begun, = first_paths(plan)
    assert begun == pytest.approx(np.concatenate([[[0, 0]], path]), abs=1e-4)


def test_many_starts_share_the_calculated_row() -> None:
    """
    始めの値を何通りも試すとき, どの組も, 計算した道に自分の乱数を足した値から始
    まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plan = {**walk_plan("path + 0.1 * normal(31, 2)"), "starts": 4}
    apart = first_paths(plan) - first_paths(walk_plan("path"))
    assert apart.std((1, 2)) == pytest.approx([0.1] * 4, rel=0.4)
    assert np.abs(np.diff(apart, axis=0)).max((1, 2)).min() > 0.1


@pytest.mark.parametrize(("start", "parts", "text"), [
    ("path + move", {"values": {"move": "q + 1"},
                     "unknowns": {"q": {"shape": [2]}}},
     "「p」の始めの値: move の計算には、学習の前に決まらない q が要るので、使えま"
     "せん。"),
    ("path * grow", {"values": {"grow": "1 + progress"}},
     "grow の計算には、学習の前に決まらない progress が要るので、使えません。"),
    # 一緒に進むほかの状態を通して, 求める値を使う
    ("a[-1]", {"loops": {"pair": {"steps": 5, "state": {
        "a": {"start": "zeros(31, 2)", "next": "a + b"},
        "b": {"start": 0, "next": "b + q[0]"}
    }}}, "unknowns": {"q": {"shape": [2]}}}, "a の計算には、学習の前に決まらない q "),
    ("path + part", {"values": {"part": "turn[step, 0]"}},
     "part は、今の回数の step を使うので、繰り返しの中でだけ計算する値です。"),
    ("path + shake", {"values": {"shake": "0.1 * normal(31, 2)"}},
     "shake は、計算のたびに引き直す乱数を使うので使えません。乱数を足すなら、"
     "始めの値の式に直接書いてください。"),
    ("z[-1]", {"loops": {"wander": {"steps": 5, "state": {
        "z": {"start": "zeros(31, 2)", "next": "z + normal(31, 2)"}
    }}}}, "z は、計算のたびに引き直す乱数を使うので使えません。"),
    # 式の間違いは, 起きた行の名前で伝える
    ("wrong", {"values": {"wrong": "x + zeros(3)"}}, "「wrong」の式")
])
def test_rows_that_change_are_refused(
    start: str, parts: dict, text: str
) -> None:
    """
    学習の間に変わる値と, 引き直す乱数から計算する途中の量を始めの値に書くと, 使
    えない理由を学習の前に伝えることを確かめる関数

    Parameters
    ----------
    start: str
        始めの値の式
    parts: dict
        足す項目
    text: str
        文に入る言葉

    Returns
    ----------
    None
    """
    plan = walk_plan(start, **parts)
    if "unknowns" in parts:
        plan["terms"]["small"] = {"formula": "mean(q^2)"}
    error = definition_errors(plan, given=WALK)[0]
    assert text in error


def test_row_of_a_model_is_refused() -> None:
    """
    モデルで計算する途中の量を始めの値に書くと, 使うモデルの名前を理由に入れて伝
    えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plan = walk_plan("path + 2 * rise", models={"f": {"inputs": ["path"]}},
                     values={"rise": "f(path)"},
                     terms={"fit": {"formula": "mean((f(path) - p)^2)"}})
    error = definition_errors(plan, {"f": nn.Linear(2, 2)}, given=WALK)[0]
    assert error.startswith(
        "「p」の始めの値: rise の計算には、学習の前に決まらない モデル f が要るの"
        "で、使えません。"
    )


def test_other_states_of_the_loop_are_left_out() -> None:
    """
    同じ回数の繰り返しに, 求める値 q で進める状態 car があっても, それを使わない道
    path は始めの値に使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plan = walk_plan("path", unknowns={"q": {"shape": [2]}})
    plan["loops"]["walk"]["state"]["car"] = {
        "start": "zeros(2)", "next": "car + q + path_step"
    }
    plan["values"]["path_step"] = "stack(x, y)"
    plan["terms"]["chase"] = {"formula": "mean((car - p)^2)"}
    assert definition_errors(plan, given=WALK) == []
    assert (first_paths(plan) == first_paths(walk_plan("path"))).all()


def test_answer_is_found_from_a_calculated_path(tmp_path: Path) -> None:
    """
    計算した道から始めた学習が終わり, 終わりの点が出発した点に戻ることを確かめる
    関数. 途中の点は, 記録の道のまま動かない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, walk_plan("path"), given=WALK, epochs=60,
                       rate=1e-2, settle=True)
    found = np.array(solution(run_dir)["p"])
    path, = first_paths(walk_plan("path"))
    middle = (path[0] + path[-1]) / 2
    assert found[1:-1] == pytest.approx(path[1:-1], abs=0.02)
    assert found[[0, -1]] == pytest.approx(np.stack([middle] * 2), abs=0.02)
