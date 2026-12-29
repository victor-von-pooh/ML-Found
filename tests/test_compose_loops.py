"""
1 つの数を求める課題と, いくつかの状態を一緒に進める課題のテスト. 状態の式は,
形をそろえる書き方 (k[0] など) を使わずに書く
"""

from pathlib import Path

import pytest
import torch

from ml_found.compose import Composition, definition_errors
from ml_found.compose.definition import joint_of
from ml_found.compose.streams import generator_of
from test_compose import evaluation, learn, solution


# 1 回に進める時間, 進める回数, 記録を作ったばねの強さ
DT, STEPS, STIFFNESS = 0.1, 20, 1.5

# 求めるばねの強さの範囲
RANGE = {"low": 0.1, "high": 5}


def spring(count: int, unknown: dict, column: str = "", **more) -> dict:
    """
    状態がつながって進む動きの記録から, 1 つの係数を求める課題を作る関数

    Parameters
    ----------
    count: int
        状態の数 (2 なら位置と速さ. 3 からは, 力が遅れて伝わる動き)
    unknown: dict
        求める係数の設定
    column: str = ""
        位置から 1 列を選ぶ添字
    more: object
        config の compose に足す項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    names = [f"x{index}" for index in range(count)]
    values, seen = [1.0] + [0.0] * (count - 1), [1.0]
    for _ in range(STEPS):
        pushes = [*values[1:], -STIFFNESS * values[0]]
        values = [value + DT * push for value, push in zip(values, pushes)]
        seen.append(values[0])
    definition = {
        "constants": {"dt": DT, "seen": seen},
        "unknowns": {"k": unknown},
        "loops": {"動き": {"steps": STEPS, "state": {
            name: {"start": "0" if index else "1",
                   "next": f"{name} + dt * {push}"}
            for index, (name, push) in enumerate(
                zip(names, [*names[1:], "(-k * x0)"])
            )
        }}},
        "terms": {"ずれ": {"formula": f"mean((x0{column} - seen)^2)"}},
        "steps": 10, **more
    }

    return definition


def tried(definition: dict) -> tuple[Composition, dict]:
    """
    定義を組み立て, 学習する前の状態の値を計算する関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    result: tuple[Composition, dict]
        組み立てた定義と, 状態の名前から全ての時刻の値
    """
    composition = Composition(definition)
    scope = composition.scope(joint_of(composition, {}, 0), {},
                              generator_of("trial"))
    found = {name: scope[name].detach()
             for loop in definition["loops"].values()
             for name in loop["state"]}

    return composition, found


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("unknown, column", [
    (RANGE, "[:, 0]"), ({**RANGE, "shape": []}, "")
])
def test_one_number_is_found_through_states(
    tmp_path: Path, count: int, unknown: dict, column: str
) -> None:
    """
    一緒に進む状態の記録から, 1 つの係数を求められることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        状態の数
    unknown: dict
        求める係数の設定
    column: str
        位置から 1 列を選ぶ添字 (形を書かない係数は 1 個の並びなので, 位置も
        1 列の表になる)

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, spring(count, unknown, column), epochs=80,
                       rate=0.05)
    found = solution(run_dir)["k"]
    assert found == pytest.approx(
        STIFFNESS if "shape" in unknown else [STIFFNESS], abs=0.01
    )


@pytest.mark.parametrize("unknown, more", [
    ({**RANGE, "log": True}, {}), ({**RANGE, "start": 4}, {}),
    ({"start": [4]}, {}), (RANGE, {"starts": 3}),
    (RANGE, {"search": {"budget": 300}}),
    ({"complex": True}, {"terms": {
        "ずれ": {"formula": "mean(abs(x0 - seen)^2)"}
    }})
])
def test_one_number_is_found_with_every_setting(
    tmp_path: Path, unknown: dict, more: dict
) -> None:
    """
    形を [] と書いた 1 つの数を, 対数の範囲, 始めの値, いくつかの組, 探索,
    複素数で求め, 表に 1 行で残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unknown: dict
        求める係数の設定
    more: dict
        config の compose に足す項目

    Returns
    ----------
    None
    """
    definition = spring(2, {**unknown, "shape": []}, **more)
    _, run_dir = learn(tmp_path, definition, epochs=80, rate=0.05)
    found, rows = solution(run_dir)["k"], evaluation(run_dir, "solution")[
        "rows"
    ]
    if unknown.get("complex"):
        assert found == {"real": pytest.approx(STIFFNESS, abs=0.01),
                         "imag": pytest.approx(0, abs=0.01)}
        assert rows == [{"index": 0, "k_real": found["real"],
                         "k_imag": found["imag"]}]
    else:
        assert found == pytest.approx(STIFFNESS, abs=0.01)
        assert rows == [{"index": 0, "k": found}]


@pytest.mark.parametrize("unknown, wanted", [
    ({"integer": True, "low": 0, "high": 3}, 2), ({"binary": True}, 1),
    ({"choice": 4}, 2)
])
def test_one_whole_number_is_searched(
    tmp_path: Path, unknown: dict, wanted: int
) -> None:
    """
    形を [] と書いた整数と番号を探し, 1 つの数で残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unknown: dict
        求める値の設定
    wanted: int
        最も良い値

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {
        "constants": {"cost": [3, 2, 1, 4]},
        "unknowns": {"n": {**unknown, "shape": []}},
        "terms": {"費用": {"formula": "cost[n]"}},
        "search": {"budget": 40}, "steps": 4
    }, epochs=2)
    assert solution(run_dir)["n"] == wanted


def test_states_start_with_their_last_shape() -> None:
    """
    1 つの数で始めた状態が, 始めから全ての値を並べて書いた状態と同じ値になる
    ことを確かめる関数

    合計のように並びの長さで変わる式も, 1 回目から広げた後の形で計算する

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    state = {
        "total": {"start": "0", "next": "total + sum(x)"},
        "x": {"start": "1", "next": "x + v"},
        "v": {"start": "0", "next": "v + w"},
        "w": {"start": "0", "next": "w + a * k"}
    }
    definition = {
        "constants": {"a": [1, 2, 3]}, "unknowns": {"k": {"start": 0.5}},
        "loops": {"動き": {"steps": 6, "state": state}},
        "terms": {"大きさ": {"formula": "sum(x[-1]^2)"}}
    }
    assert definition_errors(definition) == []
    _, found = tried(definition)
    assert {name: tuple(value.shape) for name, value in found.items()} == {
        "total": (7,), "x": (7, 3), "v": (7, 3), "w": (7, 3)
    }
    assert found["total"][:3].tolist() == [0, 3, 6]

    # 全ての値を並べて書いた状態
    for name in ("x", "v", "w"):
        state[name] = {**state[name],
                       "start": f"{state[name]['start']} + 0 * a"}
    _, wanted = tried(definition)
    for name, value in wanted.items():
        assert torch.equal(found[name], value), name


@pytest.mark.parametrize("change, text", [
    # 進むたびに長くなる状態と, 途中で短くなる状態
    ({"state": {"x": {"start": "k", "next": "cat(x, x)"}}},
     "「x」の次の値: 進める前と後で形が変わります (2 から 4)。"),
    ({"state": {"x": {"start": "a", "next": "x[1:] * k"}}},
     "「x」の次の値: 進める前と後で形が変わります (3 から 2)。"),
    # 並びで始めた状態は, 後から広げない
    ({"state": {"x": {"start": "a", "next": "x + v"},
                "v": {"start": "0", "next": "v + stack(a, a)"}}},
     "「x」の次の値: 進める前と後で形が変わります (3 から 2 × 3)。"),
    # 1 つの数に付けた番号
    ({"unknown": {"shape": []},
      "state": {"x": {"start": "1", "next": "x + k[0]"}}},
     "「x」の次の値: 「k[0]」を計算できません (k の形は 1 つの数)。1 つの数に"
     "は番号が無いので、[ ] を消してください。"),
    # 形と始めの値の間違い
    ({"unknown": {"shape": 3}},
     "「k」の shape には、1 以上の整数を並べて書いてください (3)。例: [3] か "
     "[8, 2]。1 つの数なら [] です。"),
    ({"unknown": {"shape": [], "start": [1, 2]}},
     "「k」の始めの値の形 (2) が、求める値の形 (1 つの数) に合いません。始めの値"
     "か、求める値の形を直して、そろえてください。")
])
def test_mistakes_of_shapes_are_told(change: dict, text: str) -> None:
    """
    形が変わり続ける状態と, 形の書き間違いを, 学習の前に伝えることを確かめる
    関数

    Parameters
    ----------
    change: dict
        状態の式か, 求める値の設定
    text: str
        伝える文

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"a": [1, 2, 3]},
        "unknowns": {"k": change.get("unknown") or {}},
        "loops": {"動き": {"steps": 5, "state": change.get("state") or {
            "x": {"start": "1", "next": "x + k"}
        }}},
        "terms": {"大きさ": {"formula": "sum(x[-1]^2)"}}
    }
    assert definition_errors(definition) == [text]
