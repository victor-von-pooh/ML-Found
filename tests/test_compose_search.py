"""
順番, 番号, 整数などの求める値を, config に並べた式だけで探すテスト.
答えの分かる問題 (総当たり, 動的計画法, 式で解ける最小) と比べる
"""

import itertools
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ml_found.compose import Composition, definition_errors
from ml_found.compose.definition import joint_of
from ml_found.compose.plan import Plan, search_settings
from ml_found.compose.searcher import (
    GROUP_SIZE, Searcher, settle_device
)
from test_compose import evaluation, learn, solution


# 8 つを並べる課題で試す回数. 40 個の種の全てで最良に届いた回数にし, 計算の
# 丸めの違う環境でも同じ結果になるようにする
BUDGET = 8000


def delivery_problem() -> tuple[dict, float]:
    """
    営業所から 8 か所を回って戻る配送の課題と, 総当たりの最良を作る関数

    荷物を 2 番で受け取ってから 5 番に届け, 7 番には 4 か所目までに着く

    Parameters
    ----------
    None

    Returns
    ----------
    definition: dict
        config の compose
    best: float
        条件を守る順番の中で最も短い距離
    """
    # 営業所 (最後の点) と届け先の距離の表
    points = torch.rand(9, 2, generator=torch.Generator().manual_seed(1))
    table = (10 * torch.cdist(points, points)).round(decimals=2)
    way, gate = table[:8, :8], table[8, :8]
    definition = {
        "constants": {"way": way.tolist(), "gate": gate.tolist(),
                      "place": list(range(8))},
        "unknowns": {"route": {"order": 8}},
        "values": {
            "distance": "gate[route[0]] + sum(way[route[:-1], route[1:]])"
                        " + gate[route[-1]]",
            "pick": "sum(place * (route == 2))",
            "drop": "sum(place * (route == 5))",
            "hurry": "sum(place * (route == 7))"
        },
        "terms": {
            "距離": {"formula": "distance"},
            "受け取りが先": {"formula": "pick + 1 <= drop"},
            "7 番の締め切り": {"formula": "hurry <= 3"}
        },
        "measures": {"回る距離": {"formula": "distance"}},
        "search": {"budget": BUDGET}
    }

    # 全ての順番の距離と, 条件を守るか
    routes = torch.tensor(list(itertools.permutations(range(8))))
    length = (gate[routes[:, 0]] + gate[routes[:, -1]]
              + way[routes[:, :-1], routes[:, 1:]].sum(1))
    spots = routes.argsort(1)
    kept = (spots[:, 2] < spots[:, 5]) & (spots[:, 7] <= 3)
    best = float(length[kept].min())

    return definition, best


def pack_problem() -> tuple[dict, int]:
    """
    容量のある荷物の選択の課題と, 動的計画法で求めた最良の価値を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    definition: dict
        config の compose
    best: int
        最良の価値
    """
    # 重さは 0.1 刻み. 最良の選び方は容量ちょうどになるので, 小数の丸めで
    # 超えたと数えると最良に届かない
    generator = torch.Generator().manual_seed(3)
    weights = torch.randint(5, 60, (30,), generator=generator).tolist()
    prices = [weight + int(torch.randint(1, 30, (), generator=generator))
              for weight in weights]
    limit = int(sum(weights) * 0.4)
    table = [0] * (limit + 1)
    for weight, price in zip(weights, prices):
        for room in range(limit, weight - 1, -1):
            table[room] = max(table[room], table[room - weight] + price)
    definition = {
        "constants": {"weight": [item / 10 for item in weights],
                      "price": prices, "room": limit / 10},
        "unknowns": {"take": {"shape": [30], "binary": True}},
        "terms": {
            "価値": {"formula": "-sum(price * take)"},
            "容量": {"formula": "sum(weight * take) <= room"}
        },
        "measures": {"合計の価値": {"formula": "sum(price * take)",
                               "better": "higher", "known": table[limit]}}
    }

    return definition, table[limit]


def duty_problem() -> tuple[dict, int]:
    """
    8 人に 8 つの仕事を割り当てる課題と, 総当たりの最小の費用を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    definition: dict
        config の compose
    best: int
        最小の費用
    """
    costs = torch.randint(1, 100, (8, 8),
                          generator=torch.Generator().manual_seed(0))
    definition = {
        "constants": {"cost": costs.tolist(), "person": list(range(8))},
        "unknowns": {"work": {"order": 8}},
        "terms": {"費用": {"formula": "sum(cost[person, work])"}},
        "measures": {"合計の費用": {"formula": "trace(cost[:, work])"}},
        "search": {"budget": BUDGET}
    }
    orders = torch.tensor(list(itertools.permutations(range(8))))
    best = int(costs[torch.arange(8), orders].sum(1).min())

    return definition, best


# 四捨五入が入って勾配の取れない設計. 答えは goal のそば
TUNING = {
    "constants": {"goal": [0.3, -1.2, 0.9]},
    "unknowns": {"x": {"shape": [3], "low": -2, "high": 2}},
    "terms": {"ずれ": {"formula": "sum(round(20 * abs(x - goal)))"}}
}


def test_delivery_order(tmp_path: Path) -> None:
    """
    条件のある配送の順番を, config だけで総当たりの最良まで縮められることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, best = delivery_problem()
    searcher, run_dir = learn(tmp_path, definition, epochs=10)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["回る距離"] == pytest.approx(best, abs=1e-4)
    assert row["回る距離_baseline"] >= row["回る距離"]

    # 求めた順番は, 0 から 7 までの整数の並べ替え
    route = solution(run_dir)["route"]
    assert sorted(route) == list(range(8))
    assert all(type(place) is int for place in route)
    assert route.index(2) < route.index(5) and route.index(7) <= 3

    # 条件を破った量と, 同じ回数だけ無作為に試した相手が残る
    terms = evaluation(run_dir, "terms")
    assert [item["worst"] for item in terms["rows"]] == [None, 0, 0]
    tried = evaluation(run_dir, "search")["rows"][0]
    assert tried["tried"] == BUDGET == searcher.searches["rival"].tried
    assert tried["broken"] == 0
    assert tried["cost"] == pytest.approx(best, abs=1e-4)
    for name in ("terms", "measures", "search"):
        found = evaluation(run_dir, name)
        assert "最良とは限りません" in found["description"]
        assert found["baseline"] == (
            "無作為に 8,000 回試した中で最も良い解"
        )
    assert "最良とは限りません" in (
        evaluation(run_dir, "solution")["description"]
    )


def test_pack_within_limit(tmp_path: Path) -> None:
    """
    容量のある荷物の選択を, config だけで動的計画法の最良まで良くできること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, best = pack_problem()
    searcher, run_dir = learn(tmp_path, definition, epochs=10)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["合計の価値"] == best == row["合計の価値_known"]
    assert row["合計の価値_baseline"] < best
    take = solution(run_dir)["take"]
    assert set(map(type, take)) == {int} and set(take) == {0, 1}

    # 容量を超えた量は, 小数の丸めのずれだけ
    worst = evaluation(run_dir, "terms")["rows"][1]["worst"]
    assert 0 <= worst < 1e-4

    # 条件のある課題では, 途中の時点でなく最後の時点を使う
    assert not searcher.trainer_cfg.select_best
    assert evaluation(run_dir, "terms")["epoch"] == 10


def test_duty_assignment(tmp_path: Path) -> None:
    """
    人の割り当てを, config だけで総当たりの最小の費用まで下げられることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, best = duty_problem()
    _, run_dir = learn(tmp_path, definition, epochs=10)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["合計の費用"] == best <= row["合計の費用_baseline"]
    assert evaluation(run_dir, "terms")["rows"][0]["value"] == best

    # 画面が読む記録は, 勾配で学習する場合と同じ列
    lines = (run_dir / "history.csv").read_text().splitlines()
    assert lines[0].split(",") == [
        "epoch", "train/loss", "train/費用", "valid/loss", "valid/費用",
        "valid/合計の費用"
    ]
    costs = [float(line.split(",")[1]) for line in lines[1:]]
    assert len(costs) == 10 and costs == sorted(costs, reverse=True)
    assert costs[-1] == best


def test_integers_in_repeated_steps(tmp_path: Path) -> None:
    """
    繰り返しの中で使う整数 (在庫を頼む時期と量) を, 総当たりの最小の費用まで
    決められることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 在庫が point 以下になったら, goal まで頼む. 頼む費用, 置く費用, 足り
    # ない費用の合計
    demand = [3, 0, 5, 2, 7, 1, 4, 4, 0, 6, 2, 8, 3, 1, 5, 2]
    rest = "stock + (stock <= point) * relu(goal - stock) - demand[step]"
    definition = {
        "constants": {"demand": demand},
        "unknowns": {
            "point": {"integer": True, "low": 0, "high": 15},
            "goal": {"integer": True, "low": 0, "high": 30}
        },
        "loops": {"在庫": {"steps": len(demand), "state": {
            "stock": {"start": "10", "next": f"relu({rest})"},
            "spent": {"start": "0", "next": (
                f"spent + 9 * (stock <= point) + 0.5 * relu({rest})"
                f" + 6 * relu(-({rest}))"
            )}
        }}},
        "terms": {"費用": {"formula": "sum(spent[-1])"}}
    }
    searcher, run_dir = learn(tmp_path, definition, epochs=5)

    # 全ての組の費用
    best = math.inf
    for point, goal in itertools.product(range(16), range(31)):
        stock, spent = 10, 0
        for need in demand:
            rest = stock + (stock <= point) * max(goal - stock, 0) - need
            spent += 9 * (stock <= point) + 0.5 * max(rest, 0)
            spent += 6 * max(-rest, 0)
            stock = max(rest, 0)
        best = min(best, spent)
    assert evaluation(run_dir, "terms")["rows"][0]["value"] == best
    assert all(type(value) is int for values in solution(run_dir).values()
               for value in values)
    assert evaluation(run_dir, "path_stock")["rows"][0]["stock"] == 10
    assert searcher.size > 1


def test_numbers_choose_from_table(tmp_path: Path) -> None:
    """
    表から選ぶ番号を求め, 範囲から引いた点で比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"t": [0, 1]}, "points": 64,
        "constants": {"gain": [0.5, 1, 2, 3], "shift": [0, 0.1, 0.4]},
        "unknowns": {"a": {"choice": 4}, "b": {"choice": 3}},
        "terms": {"ずれ": {
            "formula": "mean((gain[a] * t + shift[b] - 2 * t - 0.1)^2)"
        }}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    assert solution(run_dir) == {"a": [2], "b": [1]}


def test_search_reaches_without_slope(tmp_path: Path) -> None:
    """
    勾配の取れない式は search を勧め, 書けば連続の値も探せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    errors = definition_errors(TUNING)
    assert len(errors) == 1 and "search: true を書くと" in errors[0]
    # 初めから守れている条件も, 個数で書いたなら同じように伝える
    counted = {"terms": {"数": {"formula": "count(x > -1.9) >= 1"}}}
    errors = definition_errors({**TUNING, **counted})
    assert len(errors) == 1 and "search: true を書くと" in errors[0]
    for part in (True, {}, {"method": "annealing", "budget": 4000}):
        assert definition_errors({**TUNING, "search": part}) == []
    searcher, run_dir = learn(tmp_path, {**TUNING, "search": True}, epochs=8)
    row = evaluation(run_dir, "search")["rows"][0]
    assert row["cost"] == 0 < row["cost_baseline"]
    assert row["method"] == "cma_es"
    for value, goal in zip(solution(run_dir)["x"], (0.3, -1.2, 0.9)):
        assert abs(value - goal) <= 0.025 + 1e-6


def test_data_is_split_for_search(tmp_path: Path) -> None:
    """
    データのある課題では学習用の全ての件で探し, テスト用の全ての件で 1 回だけ
    測ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 3 つの刻みから, 測った長さを最も小さいずれで丸められる幅を選ぶ
    generator = torch.Generator().manual_seed(0)
    tensors = {
        split: {"size": 0.7 * torch.randint(1, 9, (count, 1),
                                            generator=generator)}
        for split, count in (("train", 100), ("valid", 20), ("test", 130))
    }
    definition = {
        "unknowns": {"width": {"low": 0.5, "high": 1, "log": True}},
        "search": {"budget": 3000},
        "terms": {"ずれ": {
            "formula": "mean(abs(size - width * round(size / width)))"
        }},
        "measures": {"件数": {"formula": "count(size > 0)"}}
    }
    searcher, run_dir = learn(tmp_path, definition, tensors=tensors, epochs=4)
    assert solution(run_dir)["width"][0] == pytest.approx(0.7, abs=1e-3)
    assert len(searcher.given["size"]) == 100
    terms = evaluation(run_dir, "terms")
    assert terms["split"] == "test" and terms["rows"][0]["value"] < 1e-2
    assert evaluation(run_dir, "search")["split"] == "train"
    assert evaluation(run_dir, "measures")["rows"][0]["件数"] == 130

    # 式が使うデータの無い分割は, 探し始める前に伝える
    errors = definition_errors(definition, tensors={
        **tensors, "test": {"other": tensors["test"]["size"]}
    })
    assert len(errors) == 1 and "テストのデータに size がありません" in errors[0]


def test_checks_draw_same_numbers_as_results(tmp_path: Path) -> None:
    """
    データのある課題を探す途中の検証でも, 測る式が結果と同じ乱数を引くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    size = torch.linspace(0.1, 0.9, 20)[:, None]
    searcher, run_dir = learn(tmp_path, {
        "unknowns": {"width": {"low": 0, "high": 1}},
        "search": {"budget": 40},
        "terms": {"差": {"formula": "mean((size - width * normal(20, 1))^2)"}},
        "measures": {"引いた値": {"formula": "mean(normal(4))"}}
    }, tensors={"train": {"size": size}, "valid": {"size": size}}, epochs=2)
    drawn = searcher.history.get("valid/引いた値")[-1]
    found = evaluation(run_dir, "measures")["rows"][0]["引いた値"]
    assert drawn == pytest.approx(found)


@pytest.mark.parametrize("part", ["順番", "連続の値", "1 つずつ"])
@pytest.mark.parametrize("word", ["", "now"])
def test_resume_gives_same_result(
    part: str, word: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中で止めて再開しても, 通しで探した場合と同じ結果になることを確かめる
    関数

    Parameters
    ----------
    part: str
        試す課題
    word: str
        STOP に書く言葉 (空ならエポックの終わり, now なら途中で止める)
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数を差し替えるもの

    Returns
    ----------
    None
    """
    definition = {
        "順番": delivery_problem()[0], "連続の値": {**TUNING, "search": True},
        "1 つずつ": {
            "unknowns": {"x": {"shape": [2], "low": -1, "high": 1},
                         "n": {"integer": True, "low": -3, "high": 3}},
            "terms": {"傾き": {
                "formula": "sum(d(sum(x^2), x)^2) + abs(sum(x) - sum(n) / 4)"
            }}, "search": {"budget": 600}, "steps": 4
        }
    }[part]
    whole, whole_dir = learn(tmp_path / "whole", definition, epochs=6)
    assert (whole.size == 1) == (part == "1 つずつ")

    # 3 エポック目の 2 回目で, 外から止める要求を書く
    original = Searcher.step

    def step(self: Searcher, batch: dict, phase: str) -> dict:
        """
        3 エポック目の途中で STOP を書いてから, 続きを進める関数

        Parameters
        ----------
        self: Searcher
            探している途中の Searcher
        batch: dict
            渡す値
        phase: str
            train か valid

        Returns
        ----------
        outputs: dict
            元の関数の値
        """
        self.run_status.progress_interval = 0.0
        outputs = original(self, batch, phase)
        if phase == "train" and (self.epoch, self.position) == (3, 2):
            (self.experiment.run_dir / "STOP").write_text(word)

        return outputs

    with monkeypatch.context() as patch:
        patch.setattr(Searcher, "step", step)
        half, run_dir = learn(tmp_path / "half", definition, epochs=6)
    assert half.stopped_by_request
    assert len(half.history.records) == (2 if word else 3)
    assert 0 < half.searches["found"].tried < whole.searches["found"].tried
    again, again_dir = learn(tmp_path / "again", definition, epochs=6,
                             resume_from=str(run_dir / "last.pt"))

    # 記録, 求めた値, 評価の全てが同じ
    for name in ("history.csv", "solution.json"):
        assert (again_dir / name).read_text() == (
            (whole_dir / name).read_text()
        ), name
    for name in ("terms", "search"):
        assert evaluation(again_dir, name)["rows"] == (
            evaluation(whole_dir, name)["rows"]
        )
    assert again.searches["found"].history == whole.searches["found"].history


def test_stop_before_first_epoch_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 エポックも終わらずに止めても, 結果のファイルが残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数を差し替えるもの

    Returns
    ----------
    None
    """
    original = Searcher.on_epoch_start

    def start(self: Searcher, phase: str) -> None:
        """
        始める前に, すぐ止める要求を書く関数

        Parameters
        ----------
        self: Searcher
            探し始める Searcher
        phase: str
            train か valid

        Returns
        ----------
        None
        """
        original(self, phase)
        self.run_status.progress_interval = 0.0
        (self.experiment.run_dir / "STOP").write_text("now")

    monkeypatch.setattr(Searcher, "on_epoch_start", start)
    with pytest.warns(UserWarning, match="見つかりませんでした"):
        _, run_dir = learn(tmp_path, delivery_problem()[0], epochs=3)
    assert evaluation(run_dir, "search")["rows"][0]["tried"] == 0
    assert sorted(solution(run_dir)["route"]) == list(range(8))


def test_impossible_conditions_are_told(tmp_path: Path) -> None:
    """
    守る条件を満たせない課題では, 破った量の最も小さい解を残し, 満たせなかっ
    たことを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"weight": [3, 5, 7, 9]},
        "unknowns": {"take": {"shape": [4], "binary": True}},
        "terms": {
            "重さ": {"formula": "sum(weight * take)"},
            "数": {"formula": "sum(take) >= 3"},
            "上限": {"formula": "sum(weight * take) <= 11"}
        }
    }
    with pytest.warns(UserWarning, match="守る条件を全て満たす解は見つかり"):
        _, run_dir = learn(tmp_path, definition, epochs=2)
    row = evaluation(run_dir, "search")["rows"][0]
    assert row["broken"] == pytest.approx(1, abs=1e-4)
    assert "条件を全て満たす解は見つかりません" in (
        evaluation(run_dir, "terms")["description"]
    )


def test_uncomputable_choices_are_avoided(tmp_path: Path) -> None:
    """
    計算できない値になる解が混ざっていても探せ, 1 つも計算できなければ始める
    前に伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"n": {"integer": True, "low": -8, "high": 3}},
        "terms": {"式": {"formula": "sum(1 / n + log(n))"}}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    assert solution(run_dir) == {"n": [1]}
    definition["unknowns"]["n"]["high"] = 0
    errors = definition_errors(definition)
    assert len(errors) == 1 and "どれでも有限の数になりません" in errors[0]


def test_unsolvable_choices_are_avoided(tmp_path: Path) -> None:
    """
    3 か所を選んで測り, 3 つの係数を一番正確に求める課題で, 同じ場所を重ねて
    方程式が解けない組だけを避け, 総当たりの最良に届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = torch.randn(9, 3, generator=torch.Generator().manual_seed(3))
    definition = {
        "constants": {"X": table.tolist()},
        "unknowns": {"r": {"integer": True, "low": 0, "high": 8,
                           "shape": [3]}},
        "terms": {"係数の分散": {
            "formula": "trace(solve(transpose(X[r]) @ X[r], eye(3)))"
        }}
    }
    best = min(
        float(torch.linalg.inv(rows.T @ rows).trace()) for rows in (
            table[list(places)].double()
            for places in itertools.combinations(range(9), 3)
        )
    )
    searcher, run_dir = learn(tmp_path, definition, epochs=2)
    assert searcher.size == GROUP_SIZE
    row = evaluation(run_dir, "terms")["rows"][0]
    assert row["value"] == pytest.approx(best, rel=1e-4)

    # どの組でも解けなければ, 始める前に伝える
    definition["unknowns"]["r"]["shape"] = [2]
    errors = definition_errors(definition)
    assert len(errors) == 1 and "答えが 1 つに決まらない所" in errors[0]


def test_unused_settings_are_told(tmp_path: Path) -> None:
    """
    早く終える設定などを書いた config でも最後まで探し, 使わないことを伝え,
    書いた設定は config に残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, best = duty_problem()
    with pytest.warns(UserWarning, match="early_stopping、ema は使いません"):
        searcher, _ = learn(
            tmp_path, definition, epochs=10, ema={"decay": 0.9},
            early_stopping={"use": True, "patience": 1}
        )
    assert searcher.searches["found"].done
    assert searcher.searches["found"].best_cost == best
    used, written = searcher.trainer_cfg, searcher.experiment.cfg.trainer
    assert not used.early_stopping.use and used.ema.decay is None
    assert used.early_stopping.patience == 1 and not used.select_best
    assert written.early_stopping.use and written.ema.decay == 0.9
    assert written.select_best


def test_finished_search_is_told(tmp_path: Path) -> None:
    """
    決めた回数を試し終えた実験から再開すると, 結果が変わらないことを伝え,
    回数を変えて再開すると止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**TUNING, "search": {"budget": 640}}
    _, first = learn(tmp_path / "first", definition, epochs=2,
                     eval_train=True)
    path = str(first / "last.pt")
    with pytest.warns(UserWarning, match="再開しても結果は変わりません"):
        _, again = learn(tmp_path / "again", definition, epochs=4,
                         resume_from=path, eval_train=True)
    assert solution(again) == solution(first)
    with pytest.raises(ValueError, match="試す回数 が違うので"):
        learn(tmp_path / "more", {**TUNING, "search": {"budget": 999}},
              epochs=4, resume_from=path)


def test_all_kinds_become_usable_values() -> None:
    """
    求める値の種類ごとに, 式で使える形と型になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {
        "o": {"order": 5}, "oo": {"order": 3, "shape": [2]},
        "c": {"choice": 4, "shape": [2, 3]}, "b": {"binary": True},
        "i": {"integer": True, "low": -2, "high": 9, "shape": [50]},
        "x": {"low": 2, "high": 4, "shape": [50], "integer": False},
        "g": {"low": 1e-3, "high": 1, "log": True, "shape": [50]},
        "z": {"low": -1, "high": 3, "complex": True, "shape": [50]}
    }
    values = Plan(settings, 1).actual()
    assert list(values) == list(settings)
    shapes = {name: tuple(value.shape) for name, value in values.items()}
    assert shapes == {"o": (5,), "oo": (2, 3), "c": (2, 3), "b": (1,),
                      "i": (50,), "x": (50,), "g": (50,), "z": (50,)}
    for name in ("o", "oo", "c"):
        assert values[name].dtype == torch.int64
    assert values["oo"].sort(1).values.tolist() == [[0, 1, 2]] * 2
    assert values["i"].min() >= -2 and values["i"].max() <= 9
    assert torch.equal(values["i"], values["i"].round())
    assert 2 <= values["x"].min() < 2.5 and 3.5 < values["x"].max() <= 4
    assert 1e-3 <= values["g"].min() < 1e-2 and values["g"].max() < 1.001
    assert values["z"].imag.min() >= -1 and values["z"].real.max() <= 3
    assert search_settings(settings)["z"]["shape"] == [50, 2]


def test_formulas_get_whole_numbers() -> None:
    """
    順番と番号を, 渡した値のまま表の添字に使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition(duty_problem()[0])
    scope = composition.scope(joint_of(composition, None, 0), {},
                              unknowns={"work": torch.arange(8)})
    table = composition.fixed["cost"]
    assert composition.searched
    assert composition.terms["費用"].formula.value(scope) == (
        table.diagonal().sum()
    )


ROUTE = {
    "unknowns": {"r": {"order": 4}, "x": {"low": 0, "high": 1}},
    "constants": {"cost": [1, 2, 3, 4]},
    "terms": {"差": {"formula": "sum(cost[r] * cost * x)"}}
}


@pytest.mark.parametrize(("change", "part"), [
    ({"unknowns": {"r": {"order": 4, "choice": 3}}},
     "「r」に order と choice が書いてあります"),
    ({"unknowns": {"r": {"order": 4, "low": 0, "high": 3}}},
     "「r」は順番を求める値なので、low、high は書けません"),
    ({"unknowns": {"r": {"order": 1}}}, "order には、2 以上の整数"),
    ({"unknowns": {"r": {"order": 0}}}, "order には、2 以上の整数"),
    ({"unknowns": {"r": {"order": True}}}, "order には、2 以上の整数"),
    ({"unknowns": {"r": {"choice": "4"}}}, "choice には、2 以上の整数"),
    ({"unknowns": {"r": {"binary": 4}}}, "binary には true を"),
    ({"unknowns": {"r": {"binary": True, "complex": True}}},
     "するかしないかを求める値なので、complex は書けません"),
    ({"unknowns": {"r": {"integer": True, "low": 0}}}, "high を書いて"),
    ({"unknowns": {"r": {"integer": True, "low": 0, "high": 3.5}}},
     "整数にして"),
    ({"unknowns": {"r": {"integer": True, "low": 3, "high": 3}}},
     "下限を上限より小さく"),
    ({"unknowns": {"r": {"order": 4, "shape": [0]}}}, "1 以上の整数"),
    ({"unknowns": {"r": {"order": 4}, "x": {"low": 0}}},
     "「x」を試しながら探すには、low と high"),
    ({"unknowns": {"r": {"order": 4},
                   "x": {"low": 0, "high": 1, "start": 0.5}}},
     "「x」の start は"),
    ({"models": {"net": {}}}, "一緒には使えません。どちらかに"),
    ({"terms": {"差": {"formula": "sum(cost[r] * x)", "moves": ["x"]}}},
     "「差」の moves は"),
    ({"terms": {"差": {"formula": "sum(cost)"}}},
     "求める値 (r、x) を変えても変わらない"),
    ({"terms": {"差": {"formula": "sum(cost[x] * r)"}}},
     "整数か、番号の並び"),
    ({"terms": {"差": {"formula": "sum(cost[r])"}}},
     "求める値「x」は、どの式を小さくしても変わらず"),
    ({"measures": {"和": {"formula": "sum(x)"}}, "best": "和"},
     "best は、試しながら探す課題では使えません"),
    ({"terms": {"差": {"formula": "sum(cost[r] * x)"},
                "上限": {"formula": "x <= 1", "weight": 0}}},
     "重みを 0 より大きい数に"),
    ({"terms": {"差": {"formula": "cost[r] * x"}}}, "1 つの数になりません"),
    ({"search": 300}, "search には、true か"),
    ({"search": {"times": 300}}, "search に times という項目はありません"),
    ({"search": {"budget": 0}}, "budget には、試す回数を 1 以上"),
    ({"search": {"budget": True}}, "budget には、試す回数を 1 以上"),
    ({"search": {"method": "random"}}, "method は、auto、annealing、cma_es"),
    ({"search": {"method": "cma_es"}}, "連続の値だけです"),
])
def test_mistakes_are_told_before_search(change: dict, part: str) -> None:
    """
    求める値の種類の食い違いなどを, 探し始める前に伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        ROUTE から変える項目
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    assert definition_errors(ROUTE) == []
    errors = definition_errors({**ROUTE, **change})
    assert any(part in message for message in errors), errors


def test_all_uncomputable_search_stops(tmp_path: Path) -> None:
    """
    決めた回数を試しても計算できる解が無ければ, 理由を伝えて止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 定義の確認で試す 20 組には計算できる解があるが, 1 回だけでは当たらない
    definition = {
        "unknowns": {"n": {"integer": True, "low": -9, "high": 1}},
        "search": {"budget": 1}, "terms": {"式": {"formula": "sum(log(n))"}}
    }
    with pytest.raises(ValueError, match="有限の数になる解がありませんでした"):
        learn(tmp_path, definition, epochs=1)


@pytest.mark.parametrize(("constants", "limit", "best", "single"), [
    # 120 の荷物を, 上限が 50 の車と, 上限の無い車 (大きい数で書く) に分ける
    ({"load": [30, 30, 30, 30], "price": [100, 100, 100, 100],
      "room": [50, 1000000000], "sign": [1, -1], "rest": [0, 120]},
     "rest + sign * sum(load * take) <= room", -100, False),
    # 1 千万, 1 億, 100 億ほどの上限を, 2 か 3 だけ超える選び方がある課題
    ({"load": [5000003, 5000000, 4999999, 7], "price": [10, 10, 1, 5],
      "room": 10000000}, "sum(load * take) <= room", -15, False),
    ({"load": [5000003, 5000000, 4999999, 7], "price": [10, 10, 1, 5],
      "room": 10000000}, "sum(load * take) <= room", -15, True),
    ({"load": [50000003, 50000000, 49999999, 7], "price": [10, 10, 1, 5],
      "room": 100000000}, "room >= sum(load * take)", -15, False),
    ({"load": [5000000003, 5000000000, 4999999999, 7],
      "price": [10, 10, 1, 5], "room": 10000000000},
     "sum(load * take) <= room", -15, False)
])
def test_small_excess_of_large_limit_is_broken(
    constants: dict, limit: str, best: int, single: bool, tmp_path: Path
) -> None:
    """
    大きい数の条件でも, 小さい違反を守れたとみなさないことを確かめる関数

    Parameters
    ----------
    constants: dict
        重さ, 価値, 上限
    limit: str
        重さの条件
    best: int
        条件を守る選び方の中で最も良い値
    single: bool
        重さを, 単精度のデータで渡すか (ずれずに表せる整数)
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    load = torch.tensor(constants["load"])
    given = {"load": load.float()} if single else {}
    definition = {
        "constants": {name: item for name, item in constants.items()
                      if name not in given},
        "unknowns": {"take": {"shape": [4], "binary": True}},
        "terms": {"価値": {"formula": "-sum(price * take)"},
                  "上限": {"formula": limit}}
    }
    _, run_dir = learn(tmp_path, definition, given=given, epochs=2)
    row = evaluation(run_dir, "search")["rows"][0]
    assert (row["cost"], row["broken"]) == (best, 0)
    take = torch.tensor(solution(run_dir)["take"])
    room = constants["room"]
    assert int((load * take).sum()) <= (
        room[0] if isinstance(room, list) else room
    )


def test_single_precision_data_reaches_the_limit(tmp_path: Path) -> None:
    """
    単精度のデータの丸めだけで, 上限ちょうどの選び方を違反としないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, best = pack_problem()
    weight = torch.tensor(definition["constants"].pop("weight"))
    assert weight.dtype == torch.float32
    searcher, run_dir = learn(tmp_path, definition, given={"weight": weight},
                              epochs=2)
    assert evaluation(run_dir, "search")["rows"][0]["cost"] == -best
    assert searcher.rounded == {"weight"}


@pytest.mark.parametrize("limits", [
    {}, {"始めは 3 番まで": {"formula": "route[0] <= 3"}}
])
def test_written_solution_is_the_best_found(
    limits: dict, tmp_path: Path
) -> None:
    """
    式の中の乱数で都市を作った課題で, 探した課題のまま測り, 探した中で最も
    良い順番を書き出すことを確かめる関数

    Parameters
    ----------
    limits: dict
        満たす式
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"after": [*range(1, 12), 0]},
        "unknowns": {"route": {"order": 12}},
        "values": {"city": "uniform(12, 2)", "place": "city[route]",
                   "way": "sqrt(sum((place - place[after])^2, dim=-1))"},
        "terms": {"距離": {"formula": "sum(way)"}, **limits},
        "measures": {"測った距離": {"formula": "sum(way)"}},
        "search": {"budget": 2000}
    }
    searcher, run_dir = learn(tmp_path, definition, epochs=20)
    found = searcher.searches["found"]
    assert solution(run_dir)["route"] == found.best["route"].tolist()
    table = evaluation(run_dir, "search")
    for name, column in (("terms", "value"), ("measures", "測った距離")):
        row = evaluation(run_dir, name)["rows"][0]
        assert row[column] == pytest.approx(table["rows"][0]["cost"], abs=1e-9)
        assert row[f"{column}_baseline"] == pytest.approx(
            table["rows"][0]["cost_baseline"], abs=1e-9
        )
    assert "同じ値を使いました" in table["description"]
    assert searcher.history.records[-1]["valid/loss"] == pytest.approx(
        table["rows"][0]["cost"], abs=1e-6
    )


@pytest.mark.parametrize(("limit", "sign", "best"), [
    ("sum(n) < 10", "-", -9), ("10 > sum(n)", "-", -9),
    ("sum(n) <= 10", "-", -10), ("sum(n) > 4", "", 5), ("n > 1", "", 6)
])
def test_equal_sides_break_strict_conditions(
    limit: str, sign: str, best: int, tmp_path: Path
) -> None:
    """
    < と > の条件では, 両辺が等しい解を守れたとみなさないことを確かめる関数

    Parameters
    ----------
    limit: str
        満たす式
    sign: str
        合計に付ける符号
    best: int
        条件を守る中で最も良い値
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"n": {"shape": [3], "integer": True, "low": 0,
                           "high": 10}},
        "terms": {"合計": {"formula": f"{sign}sum(n)"},
                  "条件": {"formula": limit}},
        "search": {"budget": 4000}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    row = evaluation(run_dir, "search")["rows"][0]
    assert (row["cost"], row["broken"]) == (best, 0)


def test_touching_condition_is_named(tmp_path: Path) -> None:
    """
    両辺が等しい解しか無い < の条件を, 守れていない条件として名前で伝える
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
        "unknowns": {"n": {"integer": True, "low": 0, "high": 5}},
        "terms": {"数": {"formula": "sum(n)"},
                  "負の数": {"formula": "n < 0"},
                  "上": {"formula": "n <= 5"}},
        "search": {"budget": 100}
    }
    with pytest.warns(UserWarning, match=r"守れていない条件: 負の数\)"):
        _, run_dir = learn(tmp_path, definition, epochs=1)
    row = evaluation(run_dir, "search")["rows"][0]
    assert row["cost"] == 0 < row["broken"] < 1e-3
    assert solution(run_dir)["n"] == [0]


@pytest.mark.parametrize(("change", "told"), [
    ({"constants": {"weight": [6, 5, 4, 3, 2, 1, 0]}},
     "決まっている値「weight」"),
    ({"terms": {"差": {"formula": "sum(weight * place)", "weight": 2}}},
     "式「差」"),
    ({"values": {"place": "order"}}, "途中の量「place」"),
    ({}, "データ「extra」")
])
def test_changed_problem_is_not_resumed(
    change: dict, told: str, tmp_path: Path
) -> None:
    """
    式や値を変えて再開すると, 違う所を伝えて止まることを確かめる関数

    Parameters
    ----------
    change: dict
        再開するときに変える項目
    told: str
        エラーの文に出る, 違う所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"weight": [0, 1, 2, 3, 4, 5, 6]},
        "unknowns": {"order": {"order": 7}},
        "values": {"place": "order * extra"},
        "terms": {"差": {"formula": "sum(weight * place)"}},
        "measures": {"始め": {"formula": "order[0]"}},
        "search": {"budget": 640}
    }
    extra = {"extra": torch.ones(7)}
    _, first = learn(tmp_path / "first", definition, given=extra, epochs=2)
    path = str(first / "last.pt")
    with pytest.raises(ValueError, match=f"違う所: {told}\\)"):
        learn(tmp_path / "changed", {**definition, **change},
              given=extra if change else {"extra": 2 * extra["extra"]},
              epochs=4, resume_from=path)

    # 測る式だけを変えた場合は, 続きから探せる
    with pytest.warns(UserWarning, match="再開しても結果は変わりません"):
        learn(tmp_path / "same", {**definition, "measures": {}}, given=extra,
              epochs=4, resume_from=path)


def test_integer_chooses_from_table(tmp_path: Path) -> None:
    """
    整数を求める値を, 表の添字にそのまま使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"cost": [4, 2, 7, 1, 5]},
        "unknowns": {"n": {"integer": True, "low": 0, "high": 4}},
        "terms": {"費用": {"formula": "sum(cost[n])"}},
        "search": {"budget": 100}
    }
    _, run_dir = learn(tmp_path, definition, epochs=1)
    assert solution(run_dir)["n"] == [3]


def test_mistake_in_shared_row_is_told_once() -> None:
    """
    途中の量の間違いを, 使う式の数に関わらず, 起きた行の名前で 1 回だけ伝える
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    errors = definition_errors({
        "constants": {"cost": [[4, 2], [7, 1]]},
        "unknowns": {"order": {"order": 3}},
        "values": {"way": "cost[order, order]"},
        "terms": {"費用": {"formula": "sum(way)"},
                  "上限": {"formula": "max(way) <= 5"}},
        "measures": {"最大": {"formula": "max(way)"}}
    })
    assert len(errors) == 1, errors
    assert errors[0].startswith("「way」の式: 「cost[order, order]」を")


@pytest.mark.parametrize("formula", [
    "table[n]", "table[order]", "table[int(4 * x[0])]",
    "table[where(x[0] > 0.5, n, 0)]", "one_hot(order, 5) @ table",
    "put(x, order[0], 2)", "2 ** (order - 2)",
    "logp(stack(x, table), order[:2])", "ce(stack(x, table), label)",
    "eigh(x[0] * eye(3))[0]", "solve(x[0] * eye(5) + eye(5), table)",
    "lstsq(stack(x, table, dim=1), order, x[1])",
    "lstsq(reshape(x, 5, 1), order)",
    "x / sum(x, dim=0, keepdim=True)", "x * uniform_noise(x) * progress"
])
def test_numbers_are_computed_in_groups(tmp_path: Path, formula: str) -> None:
    """
    番号を使う式も, 1 組ずつの遅い計算に落ちず, まとめて計算できることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        求める値から番号を作る式

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"table": [3, 1, 4, 1.5, 9], "label": [0.0, 1.0]},
        "unknowns": {"order": {"order": 5},
                     "n": {"integer": True, "low": 0, "high": 4},
                     "x": {"low": 0, "high": 1, "shape": [5]}},
        "terms": {"費用": {
            "formula": f"sum({formula}) + x[0] * n * order[0]"
        }},
        "search": {"budget": 100}
    }
    assert definition_errors(definition) == []
    searcher, _ = learn(tmp_path, definition, epochs=1)
    assert searcher.size == GROUP_SIZE


@pytest.mark.parametrize(("formula", "flat"), [
    ("w = mean(w, dim=0)", False), ("w - mean(w, dim=0) = 0", False),
    ("w - mean(w) <= 0.1", False), ("real(ifft(fft(w))) - mean(w) = 0", False),
    ("round(w) = 0", True), ("count(w > 0) <= 3", True),
    ("floor(w) = 0", True), ("ceil(w) <= 1", True),
    ("floor(w) <= w - 1", False)
])
def test_only_flat_formulas_are_sent_to_search(
    formula: str, flat: bool
) -> None:
    """
    足すと 0 になる差の条件は勾配で学習でき, とびとびの式だけが search の
    案内になることを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    flat: bool
        とびとびの式か

    Returns
    ----------
    None
    """
    errors = definition_errors({
        "unknowns": {"w": {"shape": [10, 4], "low": -5, "high": 5}},
        "terms": {"大きさ": {"formula": "sum(w^2)"},
                  "条件": {"formula": formula}}
    })
    assert len(errors) == flat, errors
    assert all("search: true を書くと" in error for error in errors)


@pytest.mark.parametrize(("chosen", "device", "used"), [
    ("auto", "mps", "cpu"), ("mps", "mps", "cpu"), ("cuda", "cuda", "cuda")
])
def test_search_avoids_device_without_double(
    chosen: str, device: str, used: str
) -> None:
    """
    倍精度の計算ができない機器を選んだ場合は, CPU で探すことを確かめる関数

    Parameters
    ----------
    chosen: str
        config に書いた機器
    device: str
        実験が選んだ機器
    used: str
        探すのに使う機器

    Returns
    ----------
    None
    """
    experiment = SimpleNamespace(
        cfg=SimpleNamespace(experiment=SimpleNamespace(device=chosen)),
        device=torch.device(device),
        logger=SimpleNamespace(warning=str)
    )
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        settle_device(experiment)
    assert experiment.device.type == used
    assert len(told) == (chosen == "mps")


def test_number_type_is_restored(tmp_path: Path) -> None:
    """
    探した後に, 作る数の型が元の単精度に戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"n": {"integer": True, "low": -9, "high": 1}},
        "search": {"budget": 1}, "terms": {"式": {"formula": "sum(log(n))"}}
    }
    with pytest.raises(ValueError, match="有限の数になる解がありませんでした"):
        learn(tmp_path, definition, epochs=1)
    assert torch.get_default_dtype() == torch.float32
