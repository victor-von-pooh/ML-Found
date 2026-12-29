# 値を直接求める課題を, 無作為に試した中で最も良い解から始めるテスト
import itertools
import json
import math
from pathlib import Path

import pytest
from test_compose import SADDLE, evaluation, learn, solution
import torch

from ml_found.compose import (
    Composition, composer as composer_module, finishing
)
from ml_found.compose.composer import begin_from, best_trial, trial_count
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

# 3 つの音の高さと強さを, 重ねた音に合わせる課題. 学習率 0.05 では 1 回の更新
# で高さが 20 Hz ほど動くので, 良い解から始めても谷を飛び出す
CHORD = {
    "constants": {
        "t": "reshape(arange(800), 1, 800) / 8000",
        "y": "0.7 * sin(440 * pi * t) + 0.5 * sin(894 * pi * t) "
             "+ 0.9 * sin(1462 * pi * t)"
    },
    "unknowns": {"f": {"shape": [3, 1], "low": 100, "high": 1000},
                 "a": {"shape": [3, 1], "low": 0, "high": 2}},
    "values": {"gap": "sum(a * sin(2 * pi * f * t), dim=0) - y"},
    "terms": {"音のずれ": {"formula": "mean(gap^2)"}},
    "steps": 20
}

# 学習で始めの解より悪くなったときの文の初め
RETURNED = "学習しても、無作為に試した中で最も良い解より良くならなかったので、"


@pytest.fixture
def unfinished(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    学習の後の仕上げを止める準備をする関数

    仕上げると値が良くなるので, 始めの解や読んだ重みをそのまま答えにしたかを確か
    められない

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        値を差し替える部分

    Returns
    ----------
    None
    """
    monkeypatch.setattr(finishing, "SHARE", 0)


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
    totals: dict
        解の値
    chosen: dict
        求める値の名前から, 範囲を -1 から 1 に直した値
    """
    totals, chosen, _ = best_trial(composition,
                                   loaders_of(composition)["valid"], "valid",
                                   count, seed, torch.device("cpu"))

    return totals, chosen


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
    assert "学習は、無作為に 1,000 回試した中で最も良い解から始めました。" in (
        evaluation(run_dir, "terms")["description"]
    )
    assert "無作為に 1,000 回試した中で最も良い解から始めます。" in (
        run_dir / "train.log"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(("span", "written", "count"), [
    # 1 分で終わる見込みなら, 決まった回数を試す
    (0.05, {}, 1000), (0.5, {}, 120), (45, {}, 2), (0.5, {"trials": 900}, 900)
])
def test_slow_trials_are_fewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, span: float,
    written: dict, count: int
) -> None:
    """
    1 回の計算に時間のかかる課題では, 比べる相手を試す回数を 1 分で終わる数に減
    らし, 減らした数がログと結果に残ることを確かめる関数. 回数を書いた課題では
    減らさない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        時計を差し替えるもの
    span: float
        1 回の計算にかかる秒数
    written: dict
        compose に書き足す項目
    count: int
        試す回数

    Returns
    ----------
    None
    """
    clock = itertools.count(0, span)
    monkeypatch.setattr(composer_module, "perf_counter", lambda: next(clock))
    _, run_dir = learn(tmp_path, {**PITCH, **written}, epochs=50)
    table = evaluation(run_dir, "terms")
    assert table["baseline"] == f"無作為に {count:,} 回試した中で最も良い解"
    assert f"学習は、無作為に {count:,} 回試した中で" in table["description"]
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    for text in (log, table["description"]):
        assert (f"1,000 回から {count:,} 回に減らしました。" in text) == (
            count in (120, 2)
        )


def test_first_slow_trial_is_not_counted() -> None:
    """
    計算の準備で長くかかる始めの 1 回だけを見て, 試す回数を減らさないことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spans = [5.0, *[0.01] * 19]
    for tried in range(1, 21):
        assert trial_count(spans[:tried], 2000, 60) == 2000
    assert trial_count([0.1] * 20, 2000, 60) == 600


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
    assert "解から始めました" not in (
        evaluation(run_dir, "terms")["description"]
    )


def test_only_last_start_is_replaced() -> None:
    """
    始めの値の違う組を同時に解く課題では, 最後の組だけを替えることを確かめる関
    数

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
    守る条件のある課題では, 試した解に替えないことを確かめる関数. 試した中で最
    も良い解は, 条件を余裕を持って守る所に偏る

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
    assert "解から始めます" not in (
        run_dir / "train.log"
    ).read_text(encoding="utf-8")


@pytest.mark.usefixtures("unfinished")
@pytest.mark.parametrize("starts, seed", [(1, 0), (1, 1), (3, 1)])
def test_answer_is_not_worse_than_tried(
    tmp_path: Path, starts: int, seed: int
) -> None:
    """
    学習で始めの解より悪くなった課題では, 始めの解を答えに戻し, 保存した重みと
    結果の説明もそれに合わせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    starts: int
        同時に解く組の数
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {**CHORD, "starts": starts},
                              epochs=20, rate=5e-2, seed=seed)
    table = evaluation(run_dir, "terms")
    row, text = table["rows"][0], table["description"]
    assert row["value"] == pytest.approx(row["value_baseline"])
    assert table["epoch"] == 0
    if starts == 1:
        whose, advice = "学習は", "starts を書いてください。"
    else:
        whose, advice = "3 組のうち 1 組は", "starts を増やしてください。"
        rows = evaluation(run_dir, "starts")["rows"]
        assert [item["chosen"] for item in rows] == [False, False, True]
        assert rows[-1]["total"] == pytest.approx(row["value"])
    count = f"{400 * starts:,}"
    assert f"{whose}、無作為に {count} 回試した中で最も良い解から" in text
    assert RETURNED in text and text.endswith(advice)

    # 保存した重みと, 書き出した答えが同じ
    state = torch.load(run_dir / "final_model.pt", weights_only=True)
    saved = state["unknowns.scaled.f"]
    saved = saved[-1] if starts > 1 else saved
    assert torch.allclose(550 + 450 * saved,
                          torch.tensor(solution(run_dir)["f"]))
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["final_weights"] == composer.final_weights == "begin"
    assert run["status"] == "completed"


@pytest.mark.parametrize("starts, seed", [(1, 0), (3, 1)])
def test_returned_solution_is_finished(
    tmp_path: Path, starts: int, seed: int
) -> None:
    """
    学習で始めの解より悪くなった課題では, 戻した始めの解から仕上げ, 良くなった値
    を答えにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    starts: int
        同時に解く組の数
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {**CHORD, "starts": starts},
                              epochs=20, rate=5e-2, seed=seed)
    table = evaluation(run_dir, "terms")
    row, text = table["rows"][0], table["description"]
    assert row["value"] < 0.99 * row["value_baseline"]
    assert composer.final_weights == "finished" and table["epoch"] == 20
    assert f"{RETURNED}その解に戻しました。学習の後に LBFGS で仕上げ" in text
    assert "を答えにしました" not in text
    if starts > 1:
        # 始めの解を入れた最後の組を選び直してから仕上げる
        rows = evaluation(run_dir, "starts")["rows"]
        assert [item["chosen"] for item in rows] == [False, False, True]
        assert rows[-1]["total"] == pytest.approx(row["value"])


@pytest.mark.usefixtures("unfinished")
def test_answer_is_judged_by_best_measure(tmp_path: Path) -> None:
    """
    best を書いた課題では, 始めの解より悪くなったかをその測る式で決めることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {
        **CHORD, "best": "近さ",
        "measures": {"近さ": {"formula": "-mean(gap^2)", "better": "higher"}}
    }, epochs=20, rate=5e-2, seed=0)
    table = evaluation(run_dir, "measures")
    row = table["rows"][0]
    assert row["近さ"] == pytest.approx(row["近さ_baseline"])
    assert RETURNED in table["description"]


def test_last_epoch_is_kept_when_best_is_not_chosen(tmp_path: Path) -> None:
    """
    最良の時点を選ばないと書いた課題では, 始めの解より悪くても最後の時点を答え
    にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, CHORD, epochs=20, rate=5e-2, seed=0,
                              select_best=False)
    table = evaluation(run_dir, "terms")
    row = table["rows"][0]
    assert row["value"] > row["value_baseline"]
    assert composer.final_weights == "last" and table["epoch"] == 20
    assert RETURNED not in table["description"]


def test_lucky_solution_is_not_kept(tmp_path: Path) -> None:
    """
    式に乱数のある課題では, 同じ乱数で選んだためにたまたま良く見える解を, 答え
    に戻さないことを確かめる関数. 乱数の平均は 0 なので, 答えは w = 0

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"w": {"low": -3, "high": 3}},
        "terms": {"ずれ": {"formula": "mean((w + normal(4))^2)"}}
    }, epochs=30, rate=1e-2)
    table = evaluation(run_dir, "terms")
    row = table["rows"][0]
    assert row["value"] > row["value_baseline"]
    assert composer.final_weights == "best"
    assert RETURNED not in table["description"]


@pytest.mark.usefixtures("unfinished")
@pytest.mark.parametrize("resumed", [True, False])
def test_loaded_weights_are_not_replaced(
    tmp_path: Path, resumed: bool
) -> None:
    """
    途中から再開した課題と, 保存した重みから始めた課題では, その重みを使い,
    試した解から始めたとは書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    resumed: bool
        再開するか (しなければ, 始めの重みとして読む)

    Returns
    ----------
    None
    """
    written = {**PITCH, "unknowns": {
        **PITCH["unknowns"], "f": {"low": 180, "high": 260, "start": 197}
    }}
    _, before = learn(tmp_path / "before", written, epochs=1, rate=1e-4)
    trainer = {"resume_from": str(before / "last.pt")} if resumed else {
        "init_weights": {"path": str(before / "final_model.pt")}
    }
    _, run_dir = learn(tmp_path / "after", PITCH, epochs=2, rate=1e-4,
                       **trainer)
    assert solution(run_dir)["f"][0] == pytest.approx(197, abs=1)
    table = evaluation(run_dir, "terms")
    assert table["rows"][0]["value"] > table["rows"][0]["value_baseline"]
    assert "解から始めました" not in table["description"]
    assert RETURNED not in table["description"]
    assert "解から始めます" not in (
        run_dir / "train.log"
    ).read_text(encoding="utf-8")
