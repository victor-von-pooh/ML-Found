# 値を直接求める課題を, 学習の後に LBFGS で仕上げるテスト
from collections import deque
import json
import math
from pathlib import Path
from typing import Optional

import pytest
import torch
from test_compose import Net, evaluation, learn, solution

from ml_found.compose import finishing
from ml_found.compose.finishing import Finisher, can_finish, descend

TOLD = "学習の後に LBFGS で仕上げました。小さくする式の合計は "

# 進んだ量の記録を少しずつ直して, 40 歩で 30 進んだことに合わせる. 直した量は, ど
# の歩でも同じになる
STEPS = {
    "unknowns": {"直し": {"shape": [40], "low": -1, "high": 1, "start": 0}},
    "values": {"場所": "cumsum(1 + 直し, dim=0)"},
    "terms": {"直した量": {"formula": "sum(直し^2) / 0.05^2"},
              "着いた": {"formula": "場所[-1] = 30"}},
    "steps": 20
}

# 学習が短くて答えに届かない課題と, その答え
SHORT = {
    "条件つき": (STEPS, "直し", [-0.25] * 40),
    "片側の条件": ({
        "unknowns": {"x": {"shape": [2], "low": -5, "high": 5, "start": 0}},
        "terms": {"遠さ": {"formula": "(x[0] - 3)^2 + (x[1] - 1)^2"},
                  "上限": {"formula": "x[0] + x[1] <= 2"}},
        "steps": 20
    }, "x", [2, 0]),
    # 答えが範囲の端にある
    "範囲の端": ({
        "unknowns": {"x": {"shape": [2], "low": -1, "high": 1, "start": 0}},
        "terms": {"ずれ": {"formula": "(x[0] - 3)^2 + (x[0] + x[1] - 1.5)^2"}}
    }, "x", [1, 0.5]),
    "範囲なし": ({
        "unknowns": {"x": {"shape": [2]}},
        "terms": {"ずれ": {"formula": "(x[0] - 3)^2 + 100 * (x[1] - x[0])^2"}}
    }, "x", [3, 3]),
    "対数の範囲": ({
        "unknowns": {"x": {"low": 0.001, "high": 1000, "log": True,
                           "start": 1}},
        "terms": {"ずれ": {"formula": "(log(x) - log(50))^2"}}
    }, "x", [50]),
    # 1 より小さい x では計算できない
    "計算できない所": ({
        "unknowns": {"x": {"low": 0, "high": 20, "start": 15}},
        "terms": {"高さ": {"formula": "x - 2 * sqrt(x - 1)"}}
    }, "x", [2])
}


def weights(run_dir: Path) -> Optional[str]:
    """
    最後に保存した重みの種類を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    weights: Optional[str]
        種類
    """
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    return run["final_weights"]


@pytest.mark.parametrize("name", SHORT)
def test_short_learning_is_finished(tmp_path: Path, name: str) -> None:
    """
    学習だけでは届かない課題も, 仕上げると答えに届き, 仕上げたことが結果の説明に
    残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        課題の名前

    Returns
    ----------
    None
    """
    definition, unknown, answer = SHORT[name]
    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=1e-3)
    found, table = solution(run_dir)[unknown], evaluation(run_dir, "terms")
    assert found == pytest.approx(answer, abs=2e-3)
    assert all(row["worst"] < 1e-4 for row in table["rows"]
               if row["worst"] is not None)
    assert TOLD in table["description"] and table["epoch"] == 20
    assert "動いている途中" not in table["description"]
    assert weights(run_dir) == composer.final_weights == "finished"


def test_finished_values_are_saved(tmp_path: Path) -> None:
    """
    仕上げた値を最後の重みに保存し, 途中の保存は学習したときの値のままにするこ
    とと, 続きから学習しても仕上げることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path / "first", STEPS, epochs=10, rate=1e-3)
    final = torch.load(run_dir / "final_model.pt", weights_only=True)
    last = torch.load(run_dir / "last.pt", weights_only=True)["model"]
    key = "unknowns.scaled.直し"
    assert final[key].tolist() == pytest.approx([-0.25] * 40, abs=1e-3)
    assert float((last[key] + 0.25).abs().max()) > 0.02

    # 条件の乗数も, 仕上げた値に合わせて保存する (残りの式の傾きと釣り合う)
    pressures = [value for name, value in final.items()
                 if name.startswith("multipliers.") and name.endswith("value")]
    assert float(pressures[0]) == pytest.approx(0.5 / 0.05 ** 2, rel=1e-2)

    composer, after = learn(tmp_path / "second", STEPS, epochs=12, rate=1e-3,
                            resume_from=str(run_dir / "last.pt"))
    assert composer.final_weights == "finished"
    assert solution(after)["直し"] == pytest.approx([-0.25] * 40, abs=1e-3)


def test_complex_values_are_finished(tmp_path: Path) -> None:
    """
    複素数の値と, 複素数の条件も仕上げることを確かめる関数 (前に実数の値が 1 つ
    あっても, 複素数に戻せる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {
        "unknowns": {"x": {"low": -5, "high": 5},
                     "z": {"shape": [2], "low": -5, "high": 5,
                           "complex": True}},
        "terms": {"大きさ": {"formula": "sum(abs(z)^2) + (x - 3)^2"},
                  "合計": {"formula": "sum(z) = complex(2, 4)"}},
        "steps": 20
    }, epochs=20, rate=1e-3)
    values = composer.model.unknowns.actual()
    found = values["z"].detach()
    assert composer.final_weights == "finished"
    assert float(values["x"]) == pytest.approx(3, abs=2e-3)
    assert found.real.tolist() == pytest.approx([1, 1], abs=2e-3)
    assert found.imag.tolist() == pytest.approx([2, 2], abs=2e-3)


def test_leading_start_is_finished(tmp_path: Path) -> None:
    """
    始めの値の違う組を同時に解いたときは, 答えに選んだ組だけを仕上げ, 計算でき
    ない組があっても止まらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"x": {"low": -4, "high": 4}},
        "terms": {"値": {"formula": "sum((log(2.5 + x) - 1)^2)"}},
        "starts": 12
    }, epochs=2, rate=1e-3, seed=0)
    assert composer.final_weights == "finished"
    assert solution(run_dir)["x"][0] == pytest.approx(math.e - 2.5, abs=1e-3)
    rows = evaluation(run_dir, "starts")["rows"]
    totals = [row["total"] for row in rows]
    chosen = next(row["total"] for row in rows if row["chosen"])
    assert totals.count(None) > 0
    assert chosen == min(total for total in totals if total is not None)
    assert chosen < 1e-8 < sorted(
        total for total in totals if total is not None
    )[1]


@pytest.mark.parametrize("starts", [1, 3])
def test_conditions_are_kept_with_starts(tmp_path: Path, starts: int) -> None:
    """
    条件のある課題では, 組を並べても, 選んだ組の条件を守ったまま仕上げることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    starts: int
        同時に解く組の数

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "constants": {"抵抗": [2, 4, 6]},
        "unknowns": {"x": {"shape": [3], "low": 0, "high": 20}},
        "terms": {"損失": {"formula": "sum(抵抗 * x^2)"},
                  "合計": {"formula": "sum(x) = 11"}},
        "starts": starts, "steps": 20
    }, epochs=10, rate=2e-3, seed=1)
    assert composer.final_weights == "finished"
    assert solution(run_dir)["x"] == pytest.approx([6, 3, 2], abs=5e-3)
    leader = int(composer.model.unknowns.leader) if starts > 1 else 0
    assert not any(bool(item.broken()[leader])
                   for item in composer.model.pressures.values())


def test_unmet_condition_is_finished(tmp_path: Path) -> None:
    """
    条件だけの課題は, 守れていないときだけ仕上げることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"shape": [2], "low": -5, "high": 5, "start": 0}},
        "terms": {"和": {"formula": "x[0] + x[1] = 3"},
                  "差": {"formula": "x[0] - x[1] = 1"}}
    }
    composer, run_dir = learn(tmp_path / "short", definition, epochs=20,
                              rate=1e-3)
    text = evaluation(run_dir, "terms")["description"]
    assert solution(run_dir)["x"] == pytest.approx([2, 1], abs=1e-4)
    assert "仕上げ、条件を破った量が小さくなりました。" in text
    assert composer.final_weights == "finished"

    for item in composer.model.unknowns.scaled.values():
        item.data.copy_(torch.tensor([0.4, 0.2]))
    assert finishing.finish_values(composer, []) == (False, False, "")


def test_settled_values_are_kept(tmp_path: Path) -> None:
    """
    学習だけで答えに届いた課題では, 値を変えず, 何も伝えないことを確かめる関数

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
        "terms": {"高さ": {"formula": "1 + (x - 4)^2"}}
    }, epochs=300, rate=2e-2, settle=True)
    assert solution(run_dir)["x"] == pytest.approx([4], abs=1e-2)
    assert composer.final_weights == weights(run_dir) == "best"
    assert "LBFGS" not in evaluation(run_dir, "terms")["description"]


@pytest.mark.parametrize("wrong", [
    # 計算できない値
    lambda flat: torch.full_like(flat, math.nan),
    # 条件を破って, 残りの式だけを小さくした値
    lambda flat: 0.9 * flat,
    # どちらも悪くした値
    lambda flat: flat + 0.1 * torch.arange(len(flat)) / len(flat)
])
def test_worse_values_are_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: object
) -> None:
    """
    仕上げた値が計算できないか, 条件を前より破るか, 悪くなったときは, 学習した値
    を答えにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        仕上げの計算を差し替える部分
    wrong: object
        仕上げる前の値から, 仕上げた値を作る関数

    Returns
    ----------
    None
    """
    settings = {"epochs": 60, "rate": 2e-2, "settle": True}
    monkeypatch.setattr(finishing, "SHARE", 0)
    _, plain = learn(tmp_path / "plain", STEPS, **settings)
    monkeypatch.undo()
    monkeypatch.setattr(finishing, "descend", lambda slope, flat, *rest: (
        slope(flat) and wrong(flat), True
    ))
    composer, run_dir = learn(tmp_path / "wrong", STEPS, **settings)
    assert composer.final_weights == "last"
    assert solution(run_dir) == solution(plain)
    assert "LBFGS" not in evaluation(run_dir, "terms")["description"]


@pytest.mark.parametrize("change, kept", [
    ({}, "finished"),
    ({"best": "近さ", "measures": {
        "近さ": {"formula": "abs(x - 6)", "better": "lower"}
    }}, "best"),
    ({"best": "遠さ", "measures": {
        "遠さ": {"formula": "abs(x - 6)", "better": "higher"}
    }}, "finished")
])
def test_best_measure_is_not_lost(
    tmp_path: Path, change: dict, kept: str
) -> None:
    """
    最良の時点を選ぶ値が悪くなるときは, 小さくする式が小さくなっても仕上げた値を
    使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        課題に足す項目
    kept: str
        答えにする重みの種類

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {
        "unknowns": {"x": {"low": 0, "high": 10, "start": 6}},
        "terms": {"高さ": {"formula": "1 + (x - 4)^2"}}, **change
    }, epochs=20, rate=1e-3)
    assert composer.final_weights == kept


@pytest.mark.parametrize("measure, worse", [
    ({"formula": "abs(x - 6)", "better": "lower"}, True),
    ({"formula": "abs(x - 6)", "better": "higher"}, False),
    ({"formula": "-abs(x - 6)", "better": "higher"}, True),
    # 良し悪しの向きを書いていない
    ({"formula": "abs(x - 6)"}, False),
    # 少ししか悪くなっていない
    ({"formula": "100 + abs(x - 6)", "better": "lower"}, False),
    # 計算のたびに変わる
    ({"formula": "abs(x - 6) + 9 * abs(normal(1))[0]", "better": "lower"},
     False)
])
def test_worse_measure_is_told(
    tmp_path: Path, measure: dict, worse: bool
) -> None:
    """
    仕上げで小さくする式が良くなっても, 確認に使う値が大きく悪くなったら, 結果の
    説明で伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    measure: dict
        確認に使う値
    worse: bool
        悪くなったことを伝えるか

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"x": {"low": 0, "high": 10, "start": 5.9}},
        "terms": {"高さ": {"formula": "1 + (x - 4)^2"}},
        "measures": {"ずれ": measure}
    }, epochs=20, rate=1e-3)
    text = evaluation(run_dir, "terms")["description"]
    assert composer.final_weights == "finished"
    assert ("ただし、確認に使う値の ずれ は " in text) is worse
    if worse:
        assert "悪くなりました。" in text and "2 に悪くなりました" in text


def test_finishing_is_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    式を計算する回数が, 学習の更新の回数に決めた割合を掛けた数を超えないことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        計算の回数を残す部分

    Returns
    ----------
    None
    """
    used = []
    slope = Finisher.slope
    monkeypatch.setattr(Finisher, "slope", lambda self, flat: (
        slope(self, flat), used.append(self.used)
    )[0])
    composer, _ = learn(tmp_path, {
        # 細長く曲がった谷. 決めた回数では底に着かない
        "unknowns": {"x": {"shape": [2], "low": -2, "high": 2,
                           "start": [-1.2, 1]}},
        "terms": {"谷": {"formula": "100 * (x[1] - x[0]^2)^2 + (1 - x[0])^2"}},
        "steps": 1
    }, epochs=40, rate=1e-3)
    assert composer.global_step == 40 and used == list(range(1, 13))


def test_finishing_stops_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    仕上げの間に中断を求められたら, すぐに止まり, そこまでの一番良い値で結果を残
    すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        中断を求める部分

    Returns
    ----------
    None
    """
    slope, used = Finisher.slope, []
    monkeypatch.setattr(Finisher, "slope", lambda self, flat: (
        used.append(self.used), self.used == 10 and (
            self.composer.experiment.run_dir / "STOP"
        ).touch(), slope(self, flat)
    )[-1])
    composer, run_dir = learn(tmp_path, STEPS, epochs=20, rate=1e-3)
    assert composer.global_step == 400 and max(used) == 10
    assert composer.final_weights in ("finished", "last")
    assert len(evaluation(run_dir, "terms")["rows"]) == 2


@pytest.mark.parametrize("change", [
    {"terms": {"値": {"formula": "sum((x - progress)^2)"}}},
    {"terms": {"値": {"formula": "sum(stop(x) * x)"}}},
    {"terms": {"値": {"formula": "sum((x - normal(3))^2)"}}},
    {"places": {"t": [0, 1]}, "points": 8,
     "terms": {"値": {"formula": "mean((t * x[0] - 1)^2)"}}},
    {"unknowns": {"x": {"shape": [3], "low": 0, "high": 1},
                  "y": {"shape": [3], "low": 0, "high": 1}},
     "terms": {"値": {"formula": "sum((x - y)^2)", "moves": ["x"]},
               "逆": {"formula": "-sum((x - y)^2)", "moves": ["y"]}}},
    # 最良の時点を選ぶ値に乱数がある
    {"measures": {"見る値": {"formula": "sum((x - normal(3))^2)",
                          "better": "lower"}}, "best": "見る値"}
])
def test_unsteady_problems_are_not_finished(
    tmp_path: Path, change: dict
) -> None:
    """
    同じ値からでも計算のたびに合計が変わる課題や, 式ごとに別の値を動かす課題は,
    仕上げないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        課題に足す項目

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {
        "unknowns": {"x": {"shape": [3], "low": 0, "high": 1}},
        "terms": {"値": {"formula": "sum((x - 0.3)^2)"}}, **change
    }, epochs=4, rate=1e-3)
    assert not can_finish(composer, [])
    assert composer.final_weights != "finished"


def test_other_learnings_are_not_finished(tmp_path: Path) -> None:
    """
    モデルを学習する課題と, 途中で止めた学習と, EMA を使う学習では, 仕上げないこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path / "steps", STEPS, epochs=1)
    assert can_finish(composer, [])
    composer.stopped_by_request = True
    assert not can_finish(composer, [])

    composer, _ = learn(tmp_path / "ema", STEPS, epochs=1,
                        ema={"decay": 0.9})
    assert composer.ema_model is not None and not can_finish(composer, [])

    composer, _ = learn(tmp_path / "model", {
        "models": {"u": {"inputs": ["t"], "outputs": ["y"]}},
        "constants": {"t": "reshape(arange(4) / 4, 4, 1)"},
        "terms": {"値": {"formula": "mean((u(t) - t)^2)"}}
    }, {"u": Net(1, 1)}, epochs=1)
    assert not can_finish(composer, [])


def test_descent_stays_in_range() -> None:
    """
    曲がった谷の底まで, 範囲を出ずに動くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for high, answer in ((2.0, [1.0, 1.0]), (0.5, [0.5, 0.25])):
        seen: list[torch.Tensor] = []
        flat, still = descend(
            lambda flat: valley(flat, seen), torch.tensor([-1.2, 0.4]),
            torch.full([2], -2.0), torch.full([2], high), deque(maxlen=20),
            200
        )
        assert still and flat.tolist() == pytest.approx(answer, abs=2e-3)
        assert all(float(place.max()) <= high for place in seen)


def valley(
    flat: torch.Tensor, seen: list[torch.Tensor]
) -> tuple[float, torch.Tensor]:
    """
    細長く曲がった谷の高さと勾配を返す関数

    Parameters
    ----------
    flat: torch.Tensor
        場所
    seen: list[torch.Tensor]
        調べた場所を書き足す並び

    Returns
    ----------
    slope: tuple[float, torch.Tensor]
        高さと勾配
    """
    seen.append(flat)
    x, y = flat
    height = 100 * (y - x ** 2) ** 2 + (1 - x) ** 2
    slope = torch.stack([-400 * x * (y - x ** 2) - 2 * (1 - x),
                         200 * (y - x ** 2)])

    return float(height), slope


def test_written_weight_is_kept_in_goal() -> None:
    """
    条件を破って残りの式を小さくした値を, 良くなったとみなさないことを確かめる関
    数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    states = {"条件": (torch.tensor([3.0]), torch.tensor([1.0]))}
    kept, broken = (
        finishing.Worth(goal, {"条件": torch.tensor([gap])}, {"条件": 1.0})
        for goal, gap in ((10.0, 0.0), (9.999, 5e-4))
    )
    assert not finishing.is_better(broken, kept, states)
    assert not finishing.allowed(broken, kept)
    lower = finishing.Worth(9.9, kept.broken, kept.sizes)
    assert finishing.is_better(lower, kept, states)
    assert finishing.allowed(lower, kept)
