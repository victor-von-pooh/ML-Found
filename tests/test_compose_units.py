# 始めの値を書いた課題で, 値を動かす大きさを直しの小ささに合わせる scales のテスト
import json
import math
from pathlib import Path

import pytest
import torch
from test_compose import learn, solution

from ml_found.compose import Composition
from ml_found.compose.definition import joint_of
from ml_found.compose.scales import Pull, fit_sizes

# 12 の節がある腕の, 今の角度
ARM = [0.5, -0.4, 0.6, -0.3, 0.5, 0.2, -0.6, 0.4, -0.2, 0.3, -0.5, 0.2]

# 手先を縦と横に 0.002 ずつ動かすときの, 角度の動きの 2 乗の合計の最小. 逐次二次
# 計画法で計算した
LEAST = 4.27018e-6

# 5 つの管が 2 か所で分かれて合わさる網. 行は分かれる所と合わさる所で, 流れ込む
# 量を 1, 流れ出す量を -1 とした
JOINTS = [[1, -1, -1, 0, 0], [0, 1, 1, -1, 0], [0, 0, 0, 1, -1]]
FLOWS = [101.3, 58.1, 41.9, 98.2, 100.9]


def arm_plan(start: object = 0, **parts: object) -> dict:
    """
    腕の角度を今から少しだけ動かして, 手先を近くの目標に合わせる課題を作る関数

    Parameters
    ----------
    start: object = 0
        動きの始めの値
    parts: object
        足す項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    ways = torch.tensor(ARM).cumsum(0)
    definition = {
        "constants": {"now": ARM,
                      "goal": [0.1 * float(ways.cos().sum()) - 0.002,
                               0.1 * float(ways.sin().sum()) + 0.002]},
        "unknowns": {"move": {"shape": [12], "start": start}},
        "values": {"way": "cumsum(now + move, dim=0)"},
        "terms": {"size": {"formula": "sum(move^2)"},
                  "across": {"formula": "0.1 * sum(cos(way)) = goal[0]"},
                  "along": {"formula": "0.1 * sum(sin(way)) = goal[1]"}},
        "steps": 20, **parts
    }

    return definition


def flow_plan(unit: float) -> dict:
    """
    測った流れから少しだけ直して, 出入りの合計を合わせる課題を作る関数

    Parameters
    ----------
    unit: float
        元の単位の 1 が, 新しい単位でいくつか

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "constants": {"joints": JOINTS, "unit": unit,
                      "seen": [flow * unit for flow in FLOWS]},
        "unknowns": {"flow": {"shape": [5], "start": "seen"}},
        "terms": {"near": {"formula": "sum(((flow - seen) / unit)^2)"},
                  "even": {"formula": "joints @ flow = 0"}},
        "steps": 20
    }

    return definition


def path_plan(start: str) -> dict:
    """
    書いた形の道から始めて, 柱をよける一番短い道を求める課題を作る関数

    Parameters
    ----------
    start: str
        始めの道の高さの式 (t は進んだ割合)

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "constants": {"pillar": [0.5, 0], "t": "linspace(0, 1, 20)",
                      "begin": f"stack(t, {start}, dim=1)",
                      "ends": [[0, 0], [1, 0]]},
        "unknowns": {"path": {"shape": [20, 2], "start": "begin"}},
        "terms": {
            "short": {"formula": "sum((path[1:] - path[:-1])^2)",
                      "weight": 19},
            "away": {"formula": "sqrt(sum((path - pillar)^2, dim=1)) >= 0.2"},
            "leave": {"formula": "path[0] = ends[0]"},
            "reach": {"formula": "path[-1] = ends[1]"}
        },
        "steps": 20
    }

    return definition


def sizes_of(definition: dict) -> dict:
    """
    学習の前に決める, 求める値の大きさを返す関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    sizes: dict
        求める値の名前から大きさ
    """
    composition = Composition(definition)
    joint = joint_of(composition, None, 0)
    before = {name: value.clone()
              for name, value in joint.unknowns.actual().items()}
    sizes = fit_sizes(composition, joint, composition.steady_terms(), {}, 0)

    # 大きさを替えても, 書いた始めの値は変わらない
    for name, value in joint.unknowns.actual().items():
        assert torch.allclose(value, before[name]), name

    return sizes


def test_small_move_reaches_the_nearest_answer(tmp_path: Path) -> None:
    """
    今の角度から少しだけ動かす課題で, 動きの最も小さい答えに届くことと, 決めた大
    きさが実験と最後の重みに残ることを確かめる関数. 1 の大きさのままだと, 初めの
    更新で腕全体が大きく曲がり, 動きが何百倍も大きい答えに止まる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, arm_plan(), epochs=100, rate=2e-2,
                       settle=True)
    move = torch.tensor(solution(run_dir)["move"])
    assert float(move.square().sum()) == pytest.approx(LEAST, rel=1e-2)

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["units"] == {"move": 0.01}
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "次の大きさを 1 として動かします: move 0.01" in log

    # 別の所で重みを読んでも, 大きさと一緒に同じ答えに戻る
    other = joint_of(Composition(arm_plan()), None, 1)
    other.load_state_dict(torch.load(run_dir / "final_model.pt",
                                     weights_only=True), strict=False)
    assert torch.allclose(other.unknowns.actual()["move"], move, rtol=1e-4)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("start", [
    # 両端が目標とちょうど合う形
    "0.5 * sin(pi * t)",
    # 端が 0.0008 だけずれる形. 端の条件だけに合わせると, 柱の近くまで動けない
    "0.5 * sin(3.14 * t)"
])
def test_path_stays_on_the_side_of_the_start(
    tmp_path: Path, start: str, side: int
) -> None:
    """
    柱から離れた道から始めて, 始めの道と同じ側で柱をよけることを確かめる関数. 動
    かす大きさが小さ過ぎると, 学習の間に柱の近くまで届かず, 最後の仕上げが柱を飛
    び越える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    start: str
        始めの道の高さの式
    side: int
        始めの道が柱の上 (1) か下 (-1) か

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, path_plan(f"{side} * {start}"), epochs=60,
                       rate=2e-2, settle=True)
    height = solution(run_dir)["path"][10][1]
    assert 0.19 < side * height < 0.23


@pytest.mark.parametrize("start", [0, 1e-9, -1e-9, 1e-4])
def test_size_does_not_follow_the_start(start: float) -> None:
    """
    始めの値が 0 でも, とても小さくても, 大きさを直しの大きさから決めることを確か
    める関数. 始めの値から決めると, 0 の近くでほとんど動けなくなる

    Parameters
    ----------
    start: float
        始めの値

    Returns
    ----------
    None
    """
    assert sizes_of(arm_plan(start)) == {"move": 0.01}


@pytest.mark.parametrize(("unit", "size"), [(1, 1), (1e-6, 1e-5), (1e6, 1)])
def test_conditions_against_zero_find_the_size(
    unit: float, size: float
) -> None:
    """
    右側が 0 の条件だけの課題でも, 値の単位に合わせて小さくすることを確かめる関数

    Parameters
    ----------
    unit: float
        元の単位の 1 が, 新しい単位でいくつか
    size: float
        選ぶ大きさ

    Returns
    ----------
    None
    """
    assert sizes_of(flow_plan(unit)) == {"flow": size}


@pytest.mark.parametrize(("unknowns", "terms"), [
    # 答えが始めの値から遠い
    ({"x": {"shape": [2], "start": 0.02}},
     {"周": {"formula": "2 * sum(x)"}, "面積": {"formula": "x[0] * x[1] = 25"},
      "向き": {"formula": "x >= 0"}}),
    # 始めの値で条件を満たしていて, 残りの式の答えは遠い
    ({"x": {"shape": [3], "start": 0}},
     {"遠さ": {"formula": "sum((x - 5)^2)"}, "留める": {"formula": "x[0] = 0"}}),
    # 条件の破れが丸めの誤差だけで, 残りの式の答えは遠い
    ({"x": {"shape": [3], "start": 0.1}},
     {"遠さ": {"formula": "sum((x - 5)^2)"},
      "合計": {"formula": "sum(x) = 0.3000002"}}),
    # 丸めの誤差だけの破れと, 大きく動かす必要のある条件が混ざる
    ({"x": {"shape": [3], "start": 0.1}},
     {"近さ": {"formula": "sum((x - 0.1)^2)"},
      "合計": {"formula": "x[0] + x[1] = 0.2000001"},
      "遠い所": {"formula": "x[2] = 3"}}),
    # 条件が無く, 大きく動いても式の値が悪くならない
    ({"x": {"shape": [2], "start": 0}},
     {"谷": {"formula": "(1 - x[0])^2 + 100 * (x[1] - x[0]^2)^2"}}),
    # 条件の破れは小さいが, 残りの式の答えが遠く, 乱数で動いても見つからない
    ({"x": {"shape": [40], "start": "0.5 * sin(linspace(0, 3.1416, 40))"}},
     {"なめらか": {"formula": "sum((x[1:] - x[:-1])^2)"},
      "左の端": {"formula": "x[0] = 0.001"}, "右の端": {"formula": "x[-1] = 0"}})
])
def test_size_is_kept_when_the_answer_may_be_far(
    unknowns: dict, terms: dict
) -> None:
    """
    答えが始めの値から遠いかもしれない課題では, 大きさを小さくしないことを確かめ
    る関数. 小さくすると, 学習の間に答えまで動けない

    Parameters
    ----------
    unknowns: dict
        求める値
    terms: dict
        式

    Returns
    ----------
    None
    """
    assert sizes_of({"unknowns": unknowns, "terms": terms}) == {"x": 1}


def test_reach_of_the_other_formulas() -> None:
    """
    条件を外して残りの式だけを小さくしたときに動く距離を, 名前ごとに測ることを確か
    める関数. 複素数の値, 片側だけの範囲を書いた値, 残りの式が使わない値が混ざる
    課題で, 片側の範囲の外には出ない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"wave": {"shape": [3], "complex": True, "start": 0},
                     "depth": {"shape": [2], "low": 0, "start": 1},
                     "still": {"shape": [2], "start": 4},
                     "ranged": {"shape": [2], "low": 0, "high": 1}},
        "terms": {"aim": {"formula": "sum(abs(wave - 20j)^2)"},
                  "deep": {"formula": "sum((depth + 3)^2) + sum(ranged^2)"},
                  "keep": {"formula": "still = 4.001"}}
    })
    joint = joint_of(composition, None, 0)
    reach = Pull(composition, joint, composition.steady_terms(), {}).reach()
    assert reach == pytest.approx({"wave": 20, "depth": 1, "still": 0},
                                  rel=1e-3)


def test_far_answer_is_reached_from_a_small_start(tmp_path: Path) -> None:
    """
    0.02 から始めて, 小さい大きさを選ばずに, 答えの 5 に届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"shape": [2], "start": 0.02}},
        "terms": {"周": {"formula": "2 * sum(x)"},
                  "面積": {"formula": "x[0] * x[1] = 25"},
                  "向き": {"formula": "x >= 0"}},
        "steps": 20
    }
    _, run_dir = learn(tmp_path, definition, epochs=100, rate=2e-2,
                       settle=True)
    assert solution(run_dir)["x"] == pytest.approx([5, 5], rel=1e-3)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert (run["units"] or {"x": 1})["x"] >= 1


def test_values_with_a_range_are_not_changed() -> None:
    """
    範囲を両側に書いた値と, 始めの値を書かない値が混ざる課題では, 直しに合わせて
    小さくしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    ranged = arm_plan()
    ranged["unknowns"]["move"].update(low=-1, high=1)
    assert sizes_of(ranged) == {}

    mixed = arm_plan()
    mixed["unknowns"]["other"] = {"shape": [2]}
    mixed["terms"]["size"]["formula"] = "sum(move^2) + sum(other^2)"
    assert sizes_of(mixed)["move"] == 1


def test_only_the_values_that_need_it_become_small() -> None:
    """
    小さな直しを求める値と, 大きく動かす値を一緒に求めるとき, 小さな直しの値だけ
    を小さくすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plan = arm_plan()
    plan["unknowns"].update({name: {"shape": [2], "start": 0}
                             for name in ("base", "shift")})
    plan["terms"].update({"far": {"formula": "sum(abs(base - 30))"},
                          "near": {"formula": "sum(shift^2)"},
                          "both": {"formula": "sum(shift) - 0.001 = 0"}})
    sizes = sizes_of(plan)
    assert max(sizes["move"], sizes["shift"]) <= 0.1 and sizes["base"] >= 1


def test_many_starts_choose_the_same_size() -> None:
    """
    始めの値を何通りも試す課題でも, 範囲を書いた値が一緒にあっても, 1 組だけの課
    題と同じ大きさを選ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = []
    for starts in (1, 4):
        plan = arm_plan("1e-4 * normal(12)", starts=starts)
        plan["unknowns"]["pull"] = {"shape": [2], "low": -1, "high": 1}
        plan["terms"]["even"] = {"formula": "sum(pull) = 0.5"}
        found.append(sizes_of(plan))
    assert found[0] == found[1] == {"move": 0.01}


@pytest.mark.parametrize("starts", [1, 3])
def test_resume_keeps_the_small_size(tmp_path: Path, starts: int) -> None:
    """
    途中から再開しても, 小さくした大きさと求めた値が通しで学習した場合と同じにな
    り, 実験の記録にも同じ大きさが残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    plan = arm_plan("1e-4 * normal(12)", starts=starts)
    whole, _ = learn(tmp_path / "whole", plan, epochs=6, rate=2e-2)
    _, half = learn(tmp_path / "half", plan, epochs=4, rate=2e-2)
    again, run_dir = learn(tmp_path / "again", plan, epochs=6, rate=2e-2,
                           resume_from=str(half / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert wanted["unknowns.sizes"].tolist() == pytest.approx([0.01])
    for name, value in wanted.items():
        assert torch.equal(state[name], value), name
    runs = [json.loads((path / "run.json").read_text(encoding="utf-8"))
            for path in (half, run_dir)]
    assert [run["units"] for run in runs] == [{"move": 0.01}] * 2


def test_many_conditions_are_thinned() -> None:
    """
    条件の要素がとても多くても, 等しい間隔で選んだ要素から同じ大きさを決めること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    count = 5000
    definition = {
        "constants": {"seen": [math.sin(turn) for turn in range(count)]},
        "unknowns": {"x": {"shape": [count], "start": "seen"}},
        "terms": {"近さ": {"formula": "sum((x - seen)^2)"},
                  "差": {"formula": "x = seen + 0.0003"}}
    }
    assert sizes_of(definition) == {"x": 0.001}
