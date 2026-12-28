# 値を直接求める課題を, 無作為に試した中で最も良い解から始めるテスト
import math
from pathlib import Path

import pytest
from test_compose import SADDLE, evaluation, learn, solution
import torch

from ml_found.compose import Composition
from ml_found.compose.composer import begin_from, best_trial
from ml_found.compose.definition import joint_of, loaders_of

# 音の高さと強さを, 220 Hz の音に合わせる課題. 高さが少しずれるだけで波が打ち消
# し合うので, 近くから始めないと 220 に届かない
PITCH = {
    "constants": {"t": "arange(800) / 8000", "y": "0.7 * sin(440 * pi * t)"},
    "unknowns": {"f": {"low": 180, "high": 260}, "a": {"low": 0, "high": 2}},
    "terms": {"音のずれ": {
        "formula": "mean((a * sin(2 * pi * f * t) - y)^2)"
    }},
    "steps": 20
}


def tried_of(
    composition: Composition, count: int = 50, seed: int = 0
) -> tuple[dict, dict]:
    """
    無作為に試した中で最も良い解を求める関数

    Parameters
    ----------
    composition: Composition
        並べた行
    count: int = 50
        試す回数
    seed: int = 0
        乱数の種

    Returns
    ----------
    tried: tuple[dict, dict]
        解の値と, 求める値の名前から, 範囲を -1 から 1 に直した値
    """
    tried = best_trial(composition, loaders_of(composition)["valid"], "valid",
                       count, seed, torch.device("cpu"))

    return tried


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pitch_is_found_with_any_seed(tmp_path: Path, seed: int) -> None:
    """
    近くの谷で止まりやすい課題も, 種に依らずに解け, どこから始めたかが結果の説
    明に残ることを確かめる関数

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
    _, run_dir = learn(tmp_path, PITCH, rate=2e-2, epochs=50, seed=seed)
    found = solution(run_dir)
    assert found["f"][0] == pytest.approx(220, abs=0.1)
    assert found["a"][0] == pytest.approx(0.7, abs=0.01)
    assert "比べる相手の解から始めています" in (
        evaluation(run_dir, "terms")["description"]
    )


def test_written_start_is_kept(tmp_path: Path) -> None:
    """
    始めの値を書いた課題では, 書いた所から学習を始めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    written = {**PITCH, "unknowns": {
        **PITCH["unknowns"], "f": {"low": 180, "high": 260, "start": 197}
    }}
    _, run_dir = learn(tmp_path, written, rate=1e-3, epochs=1)
    assert solution(run_dir)["f"][0] == pytest.approx(197, abs=2)
    assert "解から始めています" not in (
        evaluation(run_dir, "terms")["description"] or ""
    )


def test_only_last_start_is_replaced() -> None:
    """
    始めの値の違う組を同時に解く課題では, 最後の組だけを替えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({**PITCH, "starts": 3})
    joint = joint_of(composition, None, 0)
    unknowns = joint.unknowns
    before = {name: value.detach().clone()
              for name, value in unknowns.scaled.items()}
    _, chosen = tried_of(composition)
    assert begin_from(composition, joint, chosen)
    for name, value in unknowns.scaled.items():
        assert torch.equal(value[:2], before[name][:2])
        assert torch.equal(value[2], chosen[name])
        assert not torch.equal(value[2], before[name][2])


@pytest.mark.parametrize("definition", [
    SADDLE,
    {"unknowns": {"w": {"low": -1, "high": 1}, "v": {"low": -1, "high": 1}},
     "terms": {"追う": {"formula": "(w - stop(v))^2"},
               "決める": {"formula": "(v - 0.5)^2"}}}
])
def test_competing_terms_keep_drawn_start(definition: dict) -> None:
    """
    式の合計が良さを表さない課題では, 試した解に替えないことを確かめる関数

    Parameters
    ----------
    definition: dict
        config の compose

    Returns
    ----------
    None
    """
    composition = Composition(definition)
    joint = joint_of(composition, None, 0)
    unknowns = joint.unknowns
    before = {name: value.detach().clone()
              for name, value in unknowns.scaled.items()}
    _, chosen = tried_of(composition)
    assert chosen and not begin_from(composition, joint, chosen)
    assert all(torch.equal(value, before[name])
               for name, value in unknowns.scaled.items())


def test_solutions_without_value_are_not_used() -> None:
    """
    試した解のどれも値を計算できなければ, 始めの値を替えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"w": {"low": -2, "high": -1}},
        "terms": {"差": {"formula": "log(w)^2"}}
    })
    totals, chosen = tried_of(composition, 5)
    assert math.isnan(totals["values"]["差"]) and chosen == {}
    joint = joint_of(composition, None, 0)
    assert not begin_from(composition, joint, chosen)


def test_conditions_keep_drawn_start(tmp_path: Path) -> None:
    """
    守る条件のある課題では, 試した解に替えないことを確かめる関数. 試した中で最も
    良い解は, 条件を余裕を持って守る所に偏る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"x": {"low": 0, "high": 10}},
        "terms": {"小さく": {"formula": "(x - 9)^2"},
                  "上限": {"formula": "x <= 4"}}
    }, epochs=1, rate=1e-6)
    drawn = joint_of(composer.composition, None, 42).unknowns.scaled["x"]
    assert torch.allclose(composer.begin["x"], drawn)
    assert "から、学習を始めます" not in (
        run_dir / "train.log"
    ).read_text(encoding="utf-8")
