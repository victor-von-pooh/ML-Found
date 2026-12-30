# 始めの値の違う組を同時に解く starts のテスト
import math
from pathlib import Path
from statistics import median_low

import pytest
from test_compose import (
    CART, LAYOUT, SADDLE, SHARING, Net, evaluation, learn, needs_mps, solution
)
import torch

from ml_found.compose import (
    Composition, definition_errors, finishing, holding
)
from ml_found.compose.definition import joint_of, lead_usable, loaders_of
from ml_found.compose.holding import MEASURED_GROUPS, Hold, Waves, hold_terms
from ml_found.compose.parts import GENTLE, RAISES, Multiplier, Team
from ml_found.compose.starts import Starts, clip_groups
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.syntax import FormulaError

# ガラスの反射を消す膜の, 屈折率と厚さ. 答えは屈折率 sqrt(1.5), 厚さ
# 0.55 / (4 * sqrt(1.5)) で反射は 0. 始めの値が悪いと, 膜が無いのと同じになる
# 谷 (反射 0.04) に止まる
FILM = {
    "constants": {"glass": 1.5, "length": 0.55},
    "unknowns": {"n": {"low": 1, "high": 3}, "h": {"low": 0.02, "high": 0.2}},
    "values": {
        "turn": "2 * pi * n * h / length",
        "Y": "(glass * cos(turn) + 1j * n * sin(turn))"
             " / (cos(turn) + 1j * glass / n * sin(turn))"
    },
    "terms": {"反射": {"formula": "sum(abs((1 - Y) / (1 + Y))^2)"}},
    "steps": 40
}

# 一辺 1 の正方形に同じ大きさの円を 10 個詰めて, 半径を最大にする配置.
# 知られている最大の半径は 0.148204
CIRCLES = {
    "unknowns": {"p": {"shape": [10, 2], "low": 0, "high": 1},
                 "r": {"low": 0.01, "high": 0.5}},
    "terms": {
        "大きさ": {"formula": "-sum(r)"},
        "重ならない": {"formula": "dist(p) >= 2 * r"},
        "左と下": {"formula": "p >= r"}, "右と上": {"formula": "p <= 1 - r"}
    },
    "measures": {"半径": {"formula": "sum(r)", "better": "higher"}},
    "steps": 50
}


def starts_of_layout(count: int) -> tuple[Composition, Team, Starts]:
    """
    配置の課題の, 組を並べた求める値と, 組を同時に解く部分を作る関数

    Parameters
    ----------
    count: int
        組の数

    Returns
    ----------
    parts: tuple[Composition, Team, Starts]
        並べた行, 求める値, 組を同時に解く部分
    """
    composition = Composition({**LAYOUT, "starts": count})
    joint = joint_of(composition, None, 0)

    return composition, joint, Starts(composition, joint, {})


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_design_is_found_with_any_seed(tmp_path: Path, seed: int) -> None:
    """
    1 組だけでは種によって外れる課題が, 16 組なら種を変えても解けることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {**FILM, "starts": 16}, epochs=30,
                              rate=2e-2, settle=True, seed=seed)
    found = solution(run_dir)
    assert composer.starts.together
    assert found["n"][0] == pytest.approx(math.sqrt(1.5), abs=2e-3)
    assert found["h"][0] == pytest.approx(0.55 / 4 / math.sqrt(1.5), abs=2e-4)

    # どの組が選ばれ, ほかの組がどこに止まったかが分かる
    rows = evaluation(run_dir, "starts")["rows"]
    totals = [row["total"] for row in rows]
    chosen = [row for row in rows if row["chosen"]]
    assert len(rows) == 16 and len(chosen) == 1
    assert chosen[0]["total"] == min(totals) < 1e-6
    assert max(totals) == pytest.approx(0.04, abs=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_circles_are_packed_with_any_seed(tmp_path: Path, seed: int) -> None:
    """
    条件のある課題で, 守った組の中から値の最も良い組を選び, 条件を破った量を
    小さくてもそのまま結果に出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {**CIRCLES, "starts": 16}, epochs=40,
                              rate=2e-2, settle=True, seed=seed)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["半径"] == pytest.approx(0.148204, abs=1e-4)

    rows = evaluation(run_dir, "starts")["rows"]
    chosen = next(row for row in rows if row["chosen"])
    assert chosen["半径"] == row["半径"]
    assert min(row["半径"] for row in rows) < 0.148

    # 破った量は, 守ったとみなす量より小さくても 0 に丸めない
    terms = evaluation(run_dir, "terms")["rows"]
    worst = max(row["worst"] for row in terms if row["worst"] is not None)
    gaps = composer.starts.gaps(composer.model, ["重ならない"])["重ならない"]
    assert chosen["worst"] == worst < 1e-4
    assert gaps[int(composer.model.unknowns.leader)].max() <= worst


def test_first_start_is_same_as_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 組目が, starts を書かないときと同じ始めの値から同じように進むことと,
    1 組なら何も変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        学習の後の仕上げを止める部分 (選んだ組の値だけが変わるため)

    Returns
    ----------
    None
    """
    monkeypatch.setattr(finishing, "SHARE", 0)
    alone, run_dir = learn(tmp_path / "alone", SHARING, epochs=10, rate=2e-2)
    one, _ = learn(tmp_path / "one", {**SHARING, "starts": 1}, epochs=10,
                   rate=2e-2)
    team, _ = learn(tmp_path / "team", {**SHARING, "starts": 3}, epochs=10,
                    rate=2e-2)
    wanted = alone.model.state_dict()
    assert one.starts is None and alone.starts is None
    assert team.max_grad_norm == alone.max_grad_norm is not None
    assert not (run_dir / "evaluations/starts.json").exists()
    for name, value in one.model.state_dict().items():
        assert torch.equal(value, wanted[name]), name
    for name, value in wanted.items():
        found = team.model.state_dict()[name]
        found = found if name.endswith(
            ("waited", "spread", "limit", "sizes")
        ) else found[0]
        assert torch.allclose(found.reshape(value.shape), value,
                              atol=1e-5), name


def test_formulas_that_cannot_be_grouped(tmp_path: Path) -> None:
    """
    式の中に微分があってまとめて計算できない課題を, 1 組ずつ計算して解ける
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "points": 32, "check_points": 32, "steps": 5,
        "unknowns": {"c": {"shape": [3], "low": -10, "high": 10}},
        "values": {"u": "c[0] + c[1] * x + c[2] * x^2"},
        "terms": {
            "方程式": {"formula": "d(u, x, x) = 6"},
            "左端": {"formula": "c[0] = 0"},
            "右端": {"formula": "sum(c) = 0"}
        },
        "starts": 3
    }
    composer, run_dir = learn(tmp_path, definition, epochs=80, rate=5e-2,
                              settle=True)
    assert not composer.starts.together
    assert solution(run_dir)["c"] == pytest.approx([0, -3, 3], abs=2e-2)


def test_broken_start_does_not_stop_others(tmp_path: Path) -> None:
    """
    計算できなくなった組があっても, 残りの組の学習が続き, その組を選ばない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # x が -2.5 より小さい所では log が計算できない. 種が 0 なら, 1 組目は計算
    # でき, 4 組目は計算できない
    definition = {
        "unknowns": {"x": {"low": -4, "high": 4}},
        "terms": {"値": {"formula": "sum((log(2.5 + x) - 1)^2)"}}, "starts": 12
    }
    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=5e-2,
                              seed=0)
    totals = [row["total"] for row in evaluation(run_dir, "starts")["rows"]]
    lost = [index for index, total in enumerate(totals) if total is None]
    values = composer.model.unknowns.scaled["x"]
    assert lost == [3]
    assert values.isfinite().all()
    assert solution(run_dir)["x"][0] == pytest.approx(math.e - 2.5, abs=1e-2)


@pytest.mark.parametrize(("change", "answer"), [
    ({}, math.e - 2.5),
    # 確認に使う値で組を選ぶときも, 計算できない組を選ばない
    ({"measures": {"近さ": {"formula": "-sum((log(2.5 + x) - 1)^2)",
                          "better": "higher"}}, "best": "近さ"},
     math.e - 2.5)
])
def test_lost_first_start_is_skipped(
    tmp_path: Path, change: dict, answer: float
) -> None:
    """
    1 組目の始めの値で式を計算できなくても, 残りの組で学習し, 飛ばした数を伝え
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        課題に足す項目
    answer: float
        求める値

    Returns
    ----------
    None
    """
    # 種が 5 なら, 12 組のうち 1 組目と 3 組目ともう 1 組で, log を計算できない
    definition = {
        "unknowns": {"x": {"low": -4, "high": 4}},
        "terms": {"値": {"formula": "sum((log(2.5 + x) - 1)^2)"}},
        "starts": 12, **change
    }
    joint = joint_of(Composition(definition), None, 5)
    places = 4 * joint.unknowns.scaled["x"].detach()[:, 0]
    assert places[0] < -2.5 and int((places < -2.5).sum()) == 3

    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=5e-2,
                              seed=5)
    totals = [row["total"] for row in evaluation(run_dir, "starts")["rows"]]
    assert totals[0] is None and totals.count(None) == 3
    assert solution(run_dir)["x"][0] == pytest.approx(answer, abs=1e-2)
    told = "12 組のうち 3 組は、始めの値で式を計算できないので飛ばし、残りの 9 組"
    assert told in evaluation(run_dir, "terms")["description"]


def test_usable_first_start_is_kept(tmp_path: Path) -> None:
    """
    1 組目の始めの値で計算できれば 1 組目のまま確かめ, 全ての組を計算できると
    きは, 飛ばした組のことを何も伝えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"low": -4, "high": 4}},
        "terms": {"値": {"formula": "sum((log(2.5 + x) - 1)^2)"}}
    }
    for seed, count, leader in ((0, 12, 0), (5, 12, 1), (9, 12, 1)):
        composition = Composition({**definition, "starts": count})
        joint = joint_of(composition, None, seed)
        assert lead_usable(composition, joint, {})
        assert int(joint.unknowns.leader) == leader
    _, run_dir = learn(tmp_path, {**definition, "starts": 3}, epochs=1,
                       seed=0)
    assert "飛ばし" not in evaluation(run_dir, "terms")["description"]


def test_measure_is_checked_with_usable_start() -> None:
    """
    測る式だけを計算できない組も, 学習の前の確認では飛ばし, どの組でも測る式を
    計算できなければ, その式を伝えて止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"low": -4, "high": 4}},
        "terms": {"値": {"formula": "sum(x^2)"}},
        "measures": {"対数": {"formula": "sum(log(2.5 + x))"}}, "starts": 12
    }
    composition = Composition(definition)
    joint = joint_of(composition, None, 5)
    assert lead_usable(composition, joint, {})
    assert int(joint.unknowns.leader) == 1

    errors = definition_errors({
        **definition, "measures": {"対数": {"formula": "sum(log(x - 9))"}}
    })
    assert len(errors) == 1 and "「対数」" in errors[0], errors


@pytest.mark.parametrize("staged", [False, True])
def test_unusable_starts_are_told_before_training(staged: bool) -> None:
    """
    どの組も始めの値で計算できなければ, 学習を始める前に, 全ての組を試したこと
    と直し方を伝えることを確かめる関数

    Parameters
    ----------
    staged: bool
        小さくする式で学習の進み具合を使うか

    Returns
    ----------
    None
    """
    scale = "(1 + progress) * " if staged else ""
    errors = definition_errors({
        "unknowns": {"x": {"low": 0, "high": 1}},
        "terms": {"値": {"formula": f"{scale}sum(log(x - 2)^2)"}},
        "starts": 3
    })
    assert "始めの状態で有限の数になりません" in errors[0]
    assert "3 組を全て試しましたが" in errors[-1]
    assert "low と high" in errors[-1] and len(errors) == 2, errors


def test_misspelled_formula_does_not_blame_starts() -> None:
    """
    式の書き間違いで止まるときは, 始めの値のせいだと伝えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    errors = definition_errors({
        "unknowns": {"x": {"low": 0, "high": 1}},
        "terms": {"値": {"formula": "sum(log(x) - z)"}}, "starts": 3
    })
    assert len(errors) == 1 and "z という名前がありません" in errors[0]


def test_kept_condition_does_not_hide_lost_value(tmp_path: Path) -> None:
    """
    条件を守っていても値を計算できない組は選ばず, 条件を少しだけ破った組を選ぶ
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # y が 0.1 より小さい組は log が計算できず, 始めの値のまま残る. 種が 9 な
    # ら, その中に x の条件を守っている組がある
    definition = {
        "unknowns": {"x": {"low": 0, "high": 1}, "y": {"low": 0, "high": 2}},
        "terms": {"値": {"formula": "sum((x - 0.3)^2 + log(y - 0.1)^2)"},
                  "下": {"formula": "x >= 0.6"}},
        "starts": 16
    }
    _, run_dir = learn(tmp_path, definition, epochs=20, rate=2e-2,
                       settle=True, seed=9)
    totals = [row["total"] for row in evaluation(run_dir, "starts")["rows"]]
    found = solution(run_dir)
    assert None in totals
    assert found["x"][0] == pytest.approx(0.6, abs=1e-2)
    assert found["y"][0] == pytest.approx(1.1, abs=1e-2)

    # 守った 2 組の値が NaN で, 残りの 2 組が条件を少し破っているとき
    composition = Composition({**definition, "starts": 4})
    joint = joint_of(composition, None, 0)
    starts = Starts(composition, joint, {})
    places = {"x": [0.9, 0.59, 0.7, 0.58], "y": [0.05, 1.1, 0, 1.1]}
    with torch.no_grad():
        for name, middle in (("x", 0.5), ("y", 1.0)):
            joint.unknowns.scaled[name].copy_(
                torch.tensor(places[name])[:, None] / middle - 1
            )
    assert starts.judge(joint, {}, generator_of("test"))["leader"] == 1


def test_all_lost_starts_are_told() -> None:
    """
    全ての組で値を計算できないときに, データではなく式と範囲を確認するように
    伝えて止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"x": {"low": 0, "high": 1}},
        "terms": {"値": {"formula": "sum(log(x - 2))"}}, "starts": 3
    })
    joint = joint_of(composition, None, 0)
    starts = Starts(composition, joint, {})
    for compute in (lambda: starts.losses(joint, {}),
                    lambda: starts.judge(joint, {}, generator_of("test"))):
        with pytest.raises(FormulaError, match="3 組の全てで.*low と high"):
            compute()


def test_competing_terms_need_best(tmp_path: Path) -> None:
    """
    動かすものを式ごとに分けた課題では, best の測る式で組を選ぶことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {**SADDLE, "starts": 4, "best": "ずれ"},
                       epochs=40, rate=2e-2)
    rows = evaluation(run_dir, "starts")["rows"]
    chosen = next(row for row in rows if row["chosen"])
    assert chosen["ずれ"] == min(row["ずれ"] for row in rows)
    assert solution(run_dir)["x"][0] == pytest.approx(1, abs=2e-2)
    assert solution(run_dir)["y"][0] == pytest.approx(-0.5, abs=2e-2)


def test_resume_keeps_every_start(tmp_path: Path) -> None:
    """
    途中から再開しても, 全ての組の値と乗数が, 通しで学習した場合と同じに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**LAYOUT, "steps": 7, "starts": 4}
    whole, _ = learn(tmp_path / "whole", definition, epochs=6, rate=2e-2)
    _, run_dir = learn(tmp_path / "half", definition, epochs=4, rate=2e-2)
    again, _ = learn(tmp_path / "again", definition, epochs=6, rate=2e-2,
                     resume_from=str(run_dir / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert wanted["multipliers.0.value"].shape == (4, 28)
    assert "unknowns.leader" in wanted
    for name, value in wanted.items():
        assert torch.equal(state[name], value), name


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("mps", marks=needs_mps)
])
def test_starts_with_ema_and_clipping(tmp_path: Path, device: str) -> None:
    """
    EMA と勾配のクリップを使っても, 組ごとに分けて学習できることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    device: str
        学習に使う機器

    Returns
    ----------
    None
    """
    composer, run_dir = learn(
        tmp_path, {**CART, "starts": 3, "steps": 5}, epochs=4, rate=2e-2,
        device=device, ema={"decay": 0.9}, grad_clip_norm=1.0,
        log_grad_norm=True
    )
    leaders = [int(model.unknowns.leader)
               for model in (composer.model, composer.eval_model())]
    rows = evaluation(run_dir, "starts")["rows"]
    assert leaders[0] == [row["chosen"] for row in rows].index(True)
    assert "grad_norm" in (run_dir / "history.csv").read_text()


def test_each_start_is_clipped_alone() -> None:
    """
    勾配の大きい組が, 残りの組の歩幅を縮めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    slopes = [torch.tensor([[30.0], [0.3]]), torch.tensor([[40.0], [0.4]])]
    norms = clip_groups(slopes, 1.0)
    assert norms.tolist() == pytest.approx([50.0, 0.5])
    assert slopes[0].flatten().tolist() == pytest.approx([0.6, 0.3])
    assert slopes[1].flatten().tolist() == pytest.approx([0.8, 0.4])


def test_multipliers_are_updated_for_each_start() -> None:
    """
    満たす式の乗数と強さを組ごとに直し, 計算できない組の乗数は変えないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    together = Multiplier(torch.zeros(2), "<=", 1.0, groups=3)
    alone = [Multiplier(torch.zeros(2), "<=", 1.0) for _ in range(2)]
    # 1 組目は破った量が減らず, 2 組目は減る
    for gaps in ([[0.5, -1.0], [0.4, 0.2], [0.1, 0.1]],
                 [[0.5, -1.0], [0.1, 0.0], [math.nan, 0.1]]):
        together.update(torch.tensor(gaps))
        for multiplier, gap in zip(alone, gaps):
            multiplier.update(torch.tensor(gap))
    begin = 2 * GENTLE
    assert together.strength.flatten().tolist() == pytest.approx(
        [begin * RAISES[0], begin, begin]
    )
    for index, multiplier in enumerate(alone):
        assert torch.equal(together.value[index], multiplier.value)
        assert float(together.strength[index]) == float(multiplier.strength)
        assert float(together.most[index]) == float(multiplier.most)
    assert together.value[2].isfinite().all()
    assert together.most[2] == pytest.approx(0.1)

    # 満たした後にわずかに破った組は, 強くしない
    together.update(torch.tensor([[0.5, -1.0], [1e-5, 0.0], [0.1, 0.1]]))
    together.update(torch.tensor([[0.5, -1.0], [2e-5, 0.0], [0.1, 0.1]]))
    assert together.strength.flatten().tolist() == pytest.approx(
        [begin * RAISES[0] ** 3, begin, begin * RAISES[0]]
    )


def test_small_limits_are_kept_beside_large_ones() -> None:
    """
    守ったとみなす量を要素ごとの大きさで決め, 大きい上限と並んだ小さい上限の
    違反を見逃さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "constants": {"上限": [0.5, 1000000]},
        "unknowns": {"a": {"low": 0, "high": 1},
                     "b": {"low": 0, "high": 2000000}},
        "terms": {"値": {"formula": "-sum(a) - sum(b)"},
                  "上限まで": {"formula": "cat(a, b) <= 上限"},
                  "同じ": {"formula": "a^2 - a / 2 = 0"}},
        "starts": 3
    })
    joint = joint_of(composition, None, 0)
    starts = Starts(composition, joint, {})

    # 量を書いていない式の大きさは, 学習の前の値から決める
    scales = starts.scales["同じ"]
    gaps = starts.gaps(joint, ["同じ"])["同じ"].abs()
    assert float(scales) == float(gaps.detach().median())

    # 小さい上限を 1% 破る組, 両方をほぼ守る組, 大きい上限を 1% 破る組
    starts.scales["同じ"] = torch.full_like(scales, 1000)
    small = torch.tensor([[0.505], [0.50004], [0.5]])
    large = torch.tensor([[1000000.0], [1000090.0], [1010000.0]])
    with torch.no_grad():
        joint.unknowns.scaled["a"].copy_(2 * small - 1)
        joint.unknowns.scaled["b"].copy_(large / 1e6 - 1)
    found = starts.judge(joint, {}, generator_of("test"))
    assert found["leader"] == 1
    assert [value == 0 for value in found["broken"]] == [False, True, False]
    assert found["worst"][1] == pytest.approx(90, abs=1)


@pytest.mark.parametrize("formula", [
    "pi * r^2 * h = 500", "pi * r^2 * h - 500 = 0", "500 <= pi * r^2 * h"
])
def test_empty_cans_are_not_kept(formula: str) -> None:
    """
    範囲の広い課題で, 体積を 500 にする条件を体積が 0 の組が守ったことにせず,
    守った組を選ぶことを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"r": {"low": 0, "high": 1000},
                     "h": {"low": 0, "high": 1000}},
        "terms": {"面積": {"formula": "2 * pi * r^2 + 2 * pi * r * h"},
                  "体積": {"formula": formula}},
        "starts": 3
    })
    joint = joint_of(composition, None, 0)
    starts = Starts(composition, joint, {})
    assert starts.scales["体積"].tolist() == [500]

    # 半径が 0 の組, 体積が 500 の組, 体積が 450 の組
    radius = torch.tensor([[0.0], [5.0], [5.0]])
    height = torch.tensor([[70.0], [20 / math.pi], [18 / math.pi]])
    with torch.no_grad():
        joint.unknowns.scaled["r"].copy_(radius / 500 - 1)
        joint.unknowns.scaled["h"].copy_(height / 500 - 1)
    found = starts.judge(joint, {}, generator_of("test"))
    assert [value == 0 for value in found["broken"]] == [False, True, False]
    assert found["leader"] == 1


def test_every_start_draws_same_numbers() -> None:
    """
    式の中の乱数が, まとめて計算しても 1 組ずつ計算しても, 全ての組で同じ値に
    なることを確かめる関数 (引いた値の運で組を選ばないように)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    _, joint, starts = starts_of_layout(3)
    scaled = {"p": joint.unknowns.scaled["p"].detach()}
    drawn = []
    for together in (True, False):
        starts.together = together
        generator = generator_of("test")
        found = starts.each(
            lambda item, source=generator: {
                "値": 0 * item["p"].sum() + torch.rand(2, generator=source)
            }, scaled, generator=generator
        )["値"]
        assert torch.equal(found[0], found[1])
        assert torch.equal(found[0], found[2])
        drawn.append(found)
    assert torch.equal(*drawn)


def test_progress_moves_for_every_start(tmp_path: Path) -> None:
    """
    始めの値の違う組を同時に解くときも, 進み具合に合わせて増やした合計を, 全て
    の組が終わりに守ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"p": {"shape": [2], "low": 0, "high": 1}}, "starts": 3,
        "terms": {"費用": {"formula": "p[0]^2 + 3 * p[1]^2"},
                  "合計": {"formula": "sum(p) = min(2 * progress, 1)"}}
    }, rate=1e-2, settle=True, epochs=60)
    assert composer.model.conditions == ["合計"] and composer.starts.together
    rows = evaluation(run_dir, "starts")["rows"]
    assert len(rows) == 3 and max(row["worst"] for row in rows) < 5e-3
    assert solution(run_dir)["p"] == pytest.approx([0.75, 0.25], abs=0.05)

    # 学習の途中では, その時点の進み具合で差を測る
    joint, gaps = composer.model, []
    for progress in (0, 0.25, 1):
        gap = composer.starts.gaps(joint, ["合計"], progress)["合計"]
        loss, _, _ = composer.starts.losses(joint, {}, progress)
        assert gap.shape == (3,) and loss.isfinite()
        gaps.append(gap)
    assert torch.allclose(gaps[0] - gaps[1], torch.tensor(0.5))
    assert torch.allclose(gaps[0] - gaps[2], torch.tensor(1.0))


@pytest.mark.parametrize(("start", "count"), [
    ([0.5], 1), ("2 * uniform(1)", 6)
])
def test_unsolvable_start_does_not_stop_others(
    tmp_path: Path, start: object, count: int
) -> None:
    """
    p が 1 以上だと解けない方程式でも, 方程式が解けない組と, 比べる相手の候補だ
    けを避けて, 最も小さい値に届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    start: object
        始めの値
    count: int
        同時に解く組の数

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"low": 0, "high": 2, "start": start}},
        "values": {"A": "stack(stack(1, min(p[0], 1)), stack(1, 1))"},
        "terms": {"大きさ": {"formula": "sum(solve(A, stack(1, 2))^2)"}},
        "starts": count
    }
    joint = joint_of(Composition(definition), None, 0)
    lost = (joint.unknowns.scaled["p"] >= 0).sum()
    assert int(lost) == (0 if count == 1 else 3)
    assert definition_errors(definition) == []
    _, run_dir = learn(tmp_path, definition, rate=2e-2, settle=True,
                       epochs=20)
    row = evaluation(run_dir, "terms")["rows"][0]
    assert row["value"] == pytest.approx(2, abs=1e-3)
    assert math.isfinite(row["value_baseline"])


@pytest.mark.parametrize(("change", "part"), [
    ({"starts": 0}, "starts には、1 以上の整数"),
    ({"starts": 2.5}, "starts には、1 以上の整数"),
    ({"starts": 1001}, "1,000 までにしてください (1,001)"),
    ({"unknowns": {"p": {"shape": [8, 2], "start": "zeros(8, 2)"}}},
     "同じ答えになります"),
    ({"unknowns": {"p": {"shape": [8, 2]}, "q": {}}, "terms": {
        "近さ": {"formula": "mean(dist(p))", "moves": ["p"]},
        "逆": {"formula": "-mean(q * dist(p))", "moves": ["q"]}
    }}, "best に書いてください"),
    ({"terms": {
        "近さ": {"formula": "mean(dist(p))", "moves": ["p"]},
        "間隔": {"formula": "dist(p) >= 1"}
    }}, "moves と満たす式の両方がある課題"),
    ({"search": True}, "starts は、試しながら探す課題では使えません")
])
def test_mistakes_of_starts_are_told(change: dict, part: str) -> None:
    """
    組を同時に解けない書き方を, 直し方が分かる文で断ることを確かめる関数

    Parameters
    ----------
    change: dict
        配置の課題から変える項目
    part: str
        文に入るはずの言葉

    Returns
    ----------
    None
    """
    errors = definition_errors({**LAYOUT, "starts": 4, **change})
    assert len(errors) == 1 and part in errors[0], errors


def test_random_start_formula_differs_between_starts() -> None:
    """
    始めの値を書いた求める値は全ての組で守り, 乱数を足した式なら組ごとに
    変えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {**LAYOUT, "starts": 3, "unknowns": {
        "p": {"shape": [8, 2], "start": "0.1 * normal(8, 2)"},
        "q": {"shape": [2], "start": "zeros(2) + 1"}
    }, "terms": {"近さ": {"formula": "mean(dist(p)) + sum((q - 2)^2)"}}}
    assert definition_errors(definition) == []
    unknowns = joint_of(Composition(definition), None, 0).unknowns
    assert not torch.equal(unknowns.scaled["p"][0], unknowns.scaled["p"][1])
    assert unknowns.scaled["q"].tolist() == [[1, 1]] * 3


def test_models_and_data_are_refused() -> None:
    """
    モデルのある課題とデータのある課題では, 代わりの方法を伝えて断ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    modeled = {"places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
               "terms": {"値": {"formula": "u = x"}}, "starts": 4}
    fitted = {"unknowns": {"a": {}}, "terms": {"値": {"formula": "a * x = y"}},
              "starts": 4}
    tensors = {split: {"x": torch.rand(8, 1), "y": torch.rand(8, 1)}
               for split in ("train", "valid")}
    for errors in (definition_errors(modeled, {"u": Net(1, 1)}),
                   definition_errors(fitted, tensors=tensors)):
        assert len(errors) == 1 and "experiment.seed" in errors[0], errors


def test_joined_optimizer_is_refused(tmp_path: Path) -> None:
    """
    組ごとに分けて動かせない optimizer を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(AssertionError, match="optimizer に LBFGS を使えません"):
        learn(tmp_path, {**LAYOUT, "starts": 4}, optimizer="LBFGS")


# 山にかけて両端を留めたひも. 山に触れる所まではまっすぐに張り, 伸びは 4.42 にな
# る. 傾きは, まとめて計算できるように, 微分した式で書く. 山の高さは毎回渡すデー
# タから読む
ROPE = {
    "places": {"t": [0, 1]}, "unknowns": {"c": {"shape": [5]}},
    "values": {
        "f": " + ".join(f"c[{number - 1}] * sin({number} * pi * t)"
                        for number in range(1, 6)),
        "傾き": " + ".join(
            f"c[{number - 1}] * {number} * pi * cos({number} * pi * t)"
            for number in range(1, 6)
        ),
        "山": "sum(頂) - 8 * (t - 0.5)^2"
    },
    "terms": {"伸び": {"formula": "mean(傾き^2)"},
              "越える": {"formula": "f >= 山"}},
    "points": 128, "steps": 20
}
PEAK = {"頂": torch.tensor([1.0])}


@pytest.mark.parametrize("together", [True, False])
def test_point_conditions_are_kept_for_every_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, together: bool
) -> None:
    """
    重みを書いていない, 範囲の点ごとの条件を, どの組でも強さを上げて守らせる.
    強さは組ごとに違う始めの値から決め, 良さがほぼ同じ組の中からは, 破った量の
    小さい組を選ぶ. まとめて計算できない式でも同じになる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        まとめて計算できないことにするもの
    together: bool
        まとめて計算するか

    Returns
    ----------
    None
    """
    if not together:
        monkeypatch.setattr(Starts, "agrees", lambda *parts: False)
    composer, run_dir = learn(tmp_path, {**ROPE, "starts": 3}, given=PEAK,
                              epochs=60, rate=2e-2, settle=True)
    assert composer.starts.together == together
    rows = evaluation(run_dir, "starts")["rows"]
    assert [row["total"] for row in rows] == pytest.approx([4.42] * 3,
                                                           abs=0.03)
    worst = [row["worst"] for row in rows]
    assert max(worst) < 0.01
    assert worst[[row["chosen"] for row in rows].index(True)] == min(worst)
    hold, = composer.model.holds.parts
    assert len(set(hold.strength.tolist())) == 3
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "越える は、学習しながら、始めの値の組ごとに、守れていない分" in log
    assert "満たす式を守った組は 3 組です。" in log


def test_first_held_start_is_same_as_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    強さを学習しながら決める条件でも, 1 組目が, starts を書かないときと同じよう
    に進むことと, 途中から再開しても通しと同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        短い学習でも強さを見直し, 全体の長さで見直し方を変えないようにするもの

    Returns
    ----------
    None
    """
    monkeypatch.setattr(holding, "UNTIL", 2)
    monkeypatch.setattr(holding, "LEAST_TOTAL", 0)
    definition = {**ROPE, "steps": 7, "starts": 3}
    alone, _ = learn(tmp_path / "alone", {**definition, "starts": 1},
                     given=PEAK, epochs=10, rate=2e-2)
    team, _ = learn(tmp_path / "team", definition, given=PEAK, epochs=10,
                    rate=2e-2)
    _, half = learn(tmp_path / "half", definition, given=PEAK, epochs=7,
                    rate=2e-2)
    again, _ = learn(tmp_path / "again", definition, given=PEAK, epochs=10,
                     rate=2e-2, resume_from=str(half / "last.pt"))
    wanted, found = alone.model.state_dict(), team.model.state_dict()
    assert float(wanted["holds.parts.0.most"]) > 0
    assert wanted["holds.count"] == 70 - 60
    for name, value in wanted.items():
        shared = name.endswith(("count", "size", "cross", "low", "wide",
                                "turns", "sizes"))
        first = found[name] if shared else (
            found[name][:, 0] if name in (
                "holds.total", "holds.least", "holds.most"
            ) else found[name][0]
        )
        assert torch.allclose(first.reshape(value.shape), value, rtol=1e-3,
                              atol=1e-4), name
    for name, value in again.model.state_dict().items():
        assert torch.equal(found[name], value), name


@pytest.mark.parametrize("relation", ["<=", "=="])
@pytest.mark.parametrize("kind", ["要素", "座標", "強さだけ"])
def test_strengths_are_updated_for_each_start(
    relation: str, kind: str
) -> None:
    """
    強さと乗数を, 組ごとに 1 組だけのときと同じように直し, 計算できない値の出た
    組は, 乗数を変えず, 次の見直しから元に戻ることを確かめる関数

    Parameters
    ----------
    relation: str
        比べる記号
    kind: str
        乗数の持ち方

    Returns
    ----------
    None
    """
    waves = Waves({"x": {"low": 0, "high": 1, "size": 1}}) if (
        kind == "座標"
    ) else None
    batch = {"x": torch.linspace(0, 1, 40)[:, None]}
    begins, size = [0.5, 4.0, 1.0], 1.0
    parts = [relation, kind == "要素", waves]

    def hold_of(strength: object) -> Hold:
        """
        同じ条件の, 強さだけが違うものを作る関数

        Parameters
        ----------
        strength: object
            始めの強さ (組を並べるときはリスト)

        Returns
        ----------
        hold: Hold
            条件を守らせる部分
        """
        return Hold(batch["x"] * 0, parts[0], strength, *parts[1:], size=size)

    team, alone = hold_of(begins), [hold_of(begin) for begin in begins[:2]]
    shape = torch.stack([batch["x"] - 0.5, torch.sin(7 * batch["x"]),
                         batch["x"] ** 2])
    span = torch.ones(3)
    for turn, scale in enumerate([1.0, 0.9, 0.2, 0.19, 0.18]):
        gaps = scale * shape
        if turn == 1:
            gaps[2, 3] = math.nan
        lost = (2, 3) if kind == "要素" else 2
        before = team.multiplier()[lost].clone()
        team.record(gaps, team.made(batch))
        team.update(span, span, False, span > 0)
        for hold, gap in zip(alone, gaps):
            hold(batch, gap)
            hold.update(span[0], span[0], False, span[0] > 0)
        assert turn != 1 or torch.equal(team.multiplier()[lost], before)
    assert team.strength[0] > begins[0]
    for name, value in team.state_dict().items():
        assert name == "pace" or value.isfinite().all(), name
        if value.shape[:1] == (3,):
            for index, hold in enumerate(alone):
                # まとめて計算すると, 丸めの差が PC によって残る
                assert torch.allclose(value[index], hold.state_dict()[name],
                                      rtol=1e-4, atol=1e-5), name


def test_more_starts_than_measured_share_strength() -> None:
    """
    始めの強さは決めた数の組でだけ測り, 残りの組は中央値から始めることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    count = MEASURED_GROUPS + 4
    composition = Composition({**ROPE, "starts": count}, PEAK)
    joint = joint_of(composition, None, 0)
    hold_terms(composition, joint, loaders_of(composition)["train"], [], 0,
               1000)
    hold, = joint.holds.parts
    assert hold.strength.shape == hold.pace.shape == (count,)
    begun = hold.strength.tolist()
    assert len(set(begun[:MEASURED_GROUPS])) == MEASURED_GROUPS
    assert set(begun[MEASURED_GROUPS:]) == {
        median_low(begun[:MEASURED_GROUPS])
    }


def test_small_breach_does_not_decide_the_start(tmp_path: Path) -> None:
    """
    範囲の点ごとの条件をわずかに破った組は守ったとみなし, 良さで選ぶ. 大きく破
    った組は, どれだけ良くても選ばない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "unknowns": {"a": {}},
        "terms": {"小さく": {"formula": "sum(a)"},
                  "上": {"formula": "a + x >= 1 + x"}},
        "points": 16, "check_points": 16, "starts": 4
    }
    composer, _ = learn(tmp_path, definition, epochs=10)
    values = composer.model.unknowns.scaled["a"]
    assert composer.model.holds is not None
    # a が, ちょうど, 遠い, わずかに破る, 大きく破る
    for given, leader in (([1.0, 3.0, 0.995, 0.5], 0),
                          ([1.5, 3.0, 0.995, 0.5], 2),
                          ([0.9, 0.8, 0.7, 0.5], 0)):
        with torch.no_grad():
            values.copy_(torch.tensor(given).reshape(values.shape))
        assert composer.choose_start(composer.model)["leader"] == leader
