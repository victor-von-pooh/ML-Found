"""
順番, 整数, 連続の値の良い組を探す Search のテスト.
答えの分かる問題 (総当たり, 動的計画法, 式で解ける最小) と比べる
"""

import itertools
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from ml_found.search import (
    Search, check_variables, default_budget, random_best, run_search
)
from ml_found.search.cma_es import CmaEs
from ml_found.search.moves import ORDER_MOVES, move_order


def tour_score(points: torch.Tensor) -> Callable[[dict], torch.Tensor]:
    """
    全ての点を回って戻る順番の, 長さを返す関数を作る関数

    Parameters
    ----------
    points: torch.Tensor
        点の座標

    Returns
    ----------
    score: Callable[[dict], torch.Tensor]
        route の順番を受け取り, 長さを返す関数
    """
    distance = torch.cdist(points, points)

    def score(values: dict) -> torch.Tensor:
        """
        順番に回った長さを求める関数

        Parameters
        ----------
        values: dict
            route を持つ組

        Returns
        ----------
        length: torch.Tensor
            長さ
        """
        route = values["route"]
        length = distance[route, torch.roll(route, -1)].sum()

        return length

    return score


def rosenbrock(values: dict) -> torch.Tensor:
    """
    曲がった谷のある関数 (最小は全てが 1 のときの 0)

    Parameters
    ----------
    values: dict
        x を持つ組

    Returns
    ----------
    cost: torch.Tensor
        関数の値
    """
    x = values["x"]
    cost = (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()

    return cost


def narrow_cost(values: dict) -> torch.Tensor:
    """
    狭い範囲の中だけで計算できる費用 (最小は全てが 0.73 のときの 0)

    Parameters
    ----------
    values: dict
        x を持つ組

    Returns
    ----------
    cost: torch.Tensor
        関数の値, 範囲の外では nan
    """
    # 計算できる範囲は, 0 から 1 までのうち 0.58 から 0.82 まで
    x = values["x"]
    cost = ((x - 0.73) ** 2).sum()
    cost = torch.where((x - 0.7).abs().max() > 0.12, math.nan, cost)

    return cost


def pack_problem(count: int) -> tuple[dict, Callable[[dict], tuple], int]:
    """
    容量のある荷物の選択の問題と, 動的計画法で求めた最良の価値を作る関数

    Parameters
    ----------
    count: int
        荷物の数

    Returns
    ----------
    settings: dict
        決めるもの
    score: Callable[[dict], tuple]
        価値の符号を変えた費用と, 容量を超えた量を返す関数
    best: int
        最良の価値
    """
    # 重さと価値, 容量
    rng = np.random.default_rng(0)
    weights = rng.integers(5, 60, count)
    prices = weights + rng.integers(1, 30, count)
    limit = int(weights.sum() * 0.4)

    # 容量ごとの最良の価値を, 荷物を 1 つずつ増やして計算
    table = np.zeros(limit + 1, dtype=int)
    for weight, price in zip(weights, prices):
        table[weight:] = np.maximum(
            table[weight:], table[:limit + 1 - weight] + price
        )
    weight = torch.tensor(weights, dtype=torch.float32)
    price = torch.tensor(prices, dtype=torch.float32)

    def score(values: dict) -> tuple:
        """
        荷物の選び方の費用と, 容量を超えた量を求める関数

        Parameters
        ----------
        values: dict
            take を持つ組

        Returns
        ----------
        scored: tuple
            費用と破った量
        """
        take = values["take"]
        scored = (-(price @ take), (weight @ take - limit).clamp(min=0))

        return scored

    settings = {"take": {"kind": "binary", "shape": [count]}}

    return settings, score, int(table.max())


def test_route_on_circle() -> None:
    """
    円の上の点を回る順番で, 円に沿った最短の長さに届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 点を混ぜて並べ, 円に沿って回る長さと比較
    count = 25
    angles = 2 * math.pi * torch.randperm(
        count, generator=torch.Generator().manual_seed(0)
    ) / count
    points = torch.stack([angles.cos(), angles.sin()], dim=1)
    settings = {"route": {"kind": "order", "size": count}}
    result = run_search(settings, tour_score(points), budget=15000)
    shortest = 2 * count * math.sin(math.pi / count)

    assert result.best_cost == pytest.approx(shortest, rel=1e-5)
    assert result.feasible and result.method == "annealing"
    assert sorted(result.best["route"].tolist()) == list(range(count))
    assert result.random.tried == result.tried == 15000
    assert result.random.best_cost > 2 * shortest


def test_route_matches_enumeration() -> None:
    """
    散らばった点を回る順番で, 総当たりの最短に届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 始めの点を固定した, 残りの全ての並びの長さ
    points = torch.rand(9, 2, generator=torch.Generator().manual_seed(1))
    distance = torch.cdist(points, points).numpy()
    rest = np.array(list(itertools.permutations(range(1, 9))))
    routes = np.pad(rest, ((0, 0), (1, 1)))
    shortest = distance[routes[:, :-1], routes[:, 1:]].sum(axis=1).min()
    settings = {"route": {"kind": "order", "size": 9}}
    result = run_search(
        settings, tour_score(points), budget=3000, compare=False
    )

    assert result.best_cost == pytest.approx(shortest, rel=1e-5)
    assert result.random is None


def test_pack_matches_dynamic_programming() -> None:
    """
    容量のある荷物の選択で, 容量を守ったまま最良の価値に近づき, 無作為に
    試すより良いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 20 個では最良に届き, 60 個では差が 1 % 以内
    for count, budget, share in ((20, 8000, 1.0), (60, 12000, 0.99)):
        settings, score, best = pack_problem(count)
        result = run_search(settings, score, budget=budget)

        assert result.feasible and result.best_broken == 0
        assert best * share <= -result.best_cost <= best
        assert result.random.best_cost > result.best_cost


def test_assignment_matches_enumeration() -> None:
    """
    人の割り当てを, 順番と番号の選択の両方の書き方で解き, 総当たりの最良に
    届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 8 人の全ての割り当ての費用の最小
    costs = torch.randint(
        1, 100, (8, 8), generator=torch.Generator().manual_seed(0)
    ).float()
    people = torch.arange(8)
    orders = torch.tensor(list(itertools.permutations(range(8))))
    best = costs[people, orders].sum(dim=1).min().item()

    # 並べ替えで書く場合
    ordered = run_search(
        {"job": {"kind": "order", "size": 8}},
        lambda values: costs[people, values["job"]].sum(),
        budget=6000, compare=False
    )

    # 仕事の番号を選び, 同じ仕事を 2 人に渡さない条件を付ける場合
    chosen = run_search(
        {"job": {"kind": "choice", "shape": [8], "size": 8}},
        lambda values: (
            costs[people, values["job"]].sum(),
            (torch.bincount(values["job"], minlength=8) - 1).clamp(min=0).sum()
        ),
        budget=20000, compare=False
    )

    assert ordered.best_cost == best
    assert chosen.feasible and chosen.best_cost == best


def test_evolution_reaches_minimum() -> None:
    """
    連続の値だけの問題で, 曲がった谷の底と, 範囲の端の最小に届くことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 谷のある関数の最小は 1, 端に向かって下がる関数の最小は下限
    settings = {"x": {"kind": "real", "shape": [6], "low": -2, "high": 2}}
    valley = run_search(settings, rosenbrock, budget=12000)
    slope = run_search(
        settings, lambda values: values["x"].sum(), budget=2000,
        compare=False
    )

    assert valley.method == "cma_es"
    assert valley.best_cost < 1e-6 < valley.random.best_cost
    assert valley.best["x"].tolist() == pytest.approx([1.0] * 6, abs=1e-2)
    assert slope.best["x"].tolist() == pytest.approx([-2.0] * 6, abs=1e-4)


def test_evolution_keeps_conditions() -> None:
    """
    連続の値に守る条件を付け, 境目にある最小に届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 乗の和の最小は, 合計が 1 以上でも 1 に等しくても, 全てが 1 / 5 の点
    settings = {"x": {"kind": "real", "shape": [5], "low": -3, "high": 3}}
    conditions = {
        "above": lambda x: (1 - x.sum()).clamp(min=0),
        "equal": lambda x: (x.sum() - 1).abs()
    }
    for condition in conditions.values():
        result = run_search(
            settings,
            lambda values: ((values["x"] ** 2).sum(), condition(values["x"])),
            budget=6000, compare=False
        )

        assert result.feasible
        assert result.best_cost == pytest.approx(0.2, abs=1e-3)


@pytest.mark.parametrize(
    "dim, rate_one, rate_many, total",
    [
        (2, 0.15481540, 0.08559278, -1.2073),
        (5, 0.04729230, 0.04785905, -0.9882),
        (10, 0.01528382, 0.02355178, -0.6489),
        (100, 0.00019480, 0.00068064, -0.2862)
    ]
)
def test_evolution_rates(
    dim: int, rate_one: float, rate_many: float, total: float
) -> None:
    """
    CMA-ES の共分散行列の学習率と重みが, 論文 (arXiv:1604.00772) の著者の実装
    (pycma 4.6.0) と同じ値になることを確かめる関数

    論文の図 7 にある重みの合計は, 表 1 の式と少し違う値 (次元 5 で -0.95)
    なので, 比べる値に使わない

    Parameters
    ----------
    dim: int
        次元
    rate_one: float
        進化パスから共分散行列を直す学習率
    rate_many: float
        1 世代の点から共分散行列を直す学習率
    total: float
        重みの合計

    Returns
    ----------
    None
    """
    cma = CmaEs(np.zeros(dim), 0.3)
    positive = cma.weights[cma.weights > 0]

    assert cma.rate_one == pytest.approx(rate_one, rel=1e-4)
    assert cma.rate_many == pytest.approx(rate_many, rel=1e-4)
    assert positive.sum() == pytest.approx(1.0)
    assert cma.weights.sum() == pytest.approx(total, abs=1e-4)


def test_mixed_kinds() -> None:
    """
    するかしないか, 整数, 番号の選択, 連続の値を同時に決められることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 使う設備 (on) だけ費用がかかり, 使えば位置 (x) を合わせられる.
    # 台数 (n) は 7, 種類 (kind) は 2 番が最良
    settings = {
        "on": {"kind": "binary", "shape": [3]},
        "x": {"kind": "real", "shape": [3], "low": 0, "high": 1},
        "n": {"kind": "integer", "low": 0, "high": 50},
        "kind": {"kind": "choice", "size": 4}
    }
    goal = torch.tensor([0.2, 0.5, 0.9])
    price = torch.tensor([3.0, 2.0, 1.0, 4.0])

    def score(values: dict) -> torch.Tensor:
        """
        設備, 台数, 種類の費用を求める関数

        Parameters
        ----------
        values: dict
            4 つの名前の値を持つ組

        Returns
        ----------
        cost: torch.Tensor
            費用, 最小は 0.3 + 1
        """
        miss = values["on"] * ((values["x"] - goal) ** 2 + 0.1)
        rest = (1 - values["on"]) * 1.0
        cost = (
            miss.sum() + rest.sum() + (values["n"] - 7) ** 2
            + price[values["kind"]]
        )

        return cost

    result = run_search(settings, score, budget=12000)

    assert result.best_cost == pytest.approx(1.3, abs=1e-4)
    assert result.best["on"].tolist() == [1, 1, 1]
    assert result.best["n"].item() == 7 and result.best["kind"].item() == 2
    assert result.best["x"].tolist() == pytest.approx(goal.tolist(), abs=0.02)


@pytest.mark.parametrize("kind", ["real", "integer"])
def test_impossible_conditions(kind: str) -> None:
    """
    守る条件を満たす組が無い問題で, 満たせなかったことが分かることを
    確かめる関数

    Parameters
    ----------
    kind: str
        決めるものの種類 (連続の値は CMA-ES, 整数は焼きなましで探す)

    Returns
    ----------
    None
    """
    # 3 以下と 5 以上は同時に満たせず, 破った量の合計の最小は 2
    settings = {"x": {"kind": kind, "low": 0, "high": 10}}
    result = run_search(
        settings,
        lambda values: (
            values["x"],
            (values["x"] - 3).clamp(min=0) + (5 - values["x"]).clamp(min=0)
        ),
        budget=1000
    )

    assert not result.feasible and not result.random.feasible
    assert result.best_broken == pytest.approx(2, abs=1e-3)


def problems() -> dict[str, tuple[dict, Callable, dict]]:
    """
    途中から続けるテストで使う, 探し方ごとの問題を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problems: dict[str, tuple[dict, Callable, dict]]
        名前ごとの, 決めるもの, 良さを返す関数, Search の引数
    """
    points = torch.rand(12, 2, generator=torch.Generator().manual_seed(2))
    settings, score, _ = pack_problem(15)
    route = {"route": {"kind": "order", "size": 12}}
    real = {"x": {"kind": "real", "shape": [4], "low": -2, "high": 2}}
    mixed = {**real, "n": {"kind": "integer", "shape": [3], "low": 0,
                           "high": 9}}
    problems = {
        "order": (route, tour_score(points), {}),
        "binary": (settings, score, {}),
        "real": (real, rosenbrock, {}),
        "mixed": (
            mixed, lambda values: rosenbrock(values) + values["n"].sum(), {}
        ),
        "batch": (
            route, torch.vmap(tour_score(points)), {"batch_size": 16}
        ),
        "batch_real": (real, torch.vmap(rosenbrock), {"batch_size": 5}),
        "random": (real, rosenbrock, {"method": "random"})
    }

    return problems


def same_progress(first: Search, second: Search) -> bool:
    """
    2 つの Search の途中の結果が同じかを判定する関数

    Parameters
    ----------
    first: Search
        1 つ目
    second: Search
        2 つ目

    Returns
    ----------
    same: bool
        試した回数, 最良の組, 途中の記録が全て同じなら True
    """
    same = (
        first.tried == second.tried and first.history == second.history
        and all(
            torch.equal(value, second.best[name])
            for name, value in first.best.items()
        )
    )

    return same


@pytest.mark.parametrize("name", list(problems()))
def test_same_seed_and_resume(name: str, tmp_path: Path) -> None:
    """
    同じ種なら同じ結果になり, 区切って進めても, 保存して途中から続けても
    変わらないことを確かめる関数

    Parameters
    ----------
    name: str
        problems の名前
    tmp_path: Path
        チェックポイントを置くディレクトリ

    Returns
    ----------
    None
    """
    # 続けて進めた場合と, 半端な回数で区切った場合
    settings, score, options = problems()[name]
    whole = Search(settings, score, seed=3, budget=2000, **options)
    assert whole.advance() == 2000 and whole.done
    parts = Search(settings, score, seed=3, budget=2000, **options)
    counts = [1, 6, 130, 700]
    assert [parts.advance(count) for count in counts] == counts

    # チェックポイントに保存し, 新しい Search で続きを実行
    torch.save(parts.state_dict(), tmp_path / "state.pt")
    state = torch.load(tmp_path / "state.pt", weights_only=True)
    resumed = Search(settings, score, seed=3, budget=2000, **options)
    resumed.load_state_dict(state)
    assert same_progress(resumed, parts)
    assert parts.advance() == resumed.advance() == 2000 - sum(counts)
    assert parts.advance() == 0

    assert same_progress(parts, whole) and same_progress(resumed, whole)
    other = Search(settings, score, seed=4, budget=2000, **options)
    other.advance()
    assert not same_progress(other, whole)


def test_resume_refuses_other_settings() -> None:
    """
    設定の違う Search の状態は, 戻さずにエラーにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {"x": {"kind": "integer", "low": 0, "high": 9}}
    search = Search(settings, lambda values: values["x"], budget=20)
    search.advance(5)
    other = Search(settings, lambda values: values["x"], seed=1, budget=30)

    with pytest.raises(ValueError, match="試す回数、乱数の種 が違う"):
        other.load_state_dict(search.state_dict())


def test_stop_keeps_best() -> None:
    """
    途中で止めても, それまでの最良の組が残ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 関数で止めた場合は, 止めるまでの回数だけ無作為に試して比較
    settings, score, _ = pack_problem(30)
    seen = []

    def stop(search: Search) -> bool:
        """
        1 回目の呼び出しで止める関数

        Parameters
        ----------
        search: Search
            途中の Search

        Returns
        ----------
        stop: bool
            いつも True
        """
        seen.append((search.tried, search.best_cost, search.best))
        return True

    result = run_search(settings, score, budget=10 ** 7, callback=stop)
    tried, cost, best = seen[0]

    assert len(seen) == 1 and result.stopped
    assert result.tried == result.random.tried == tried < 10 ** 7
    assert result.best_cost == cost and torch.equal(
        result.best["take"], best["take"]
    )

    # 良さの計算の途中でエラーになっても, 最良の組はそのまま残る
    calls = []

    def fragile(values: dict) -> tuple:
        """
        101 回目にエラーを出す関数

        Parameters
        ----------
        values: dict
            take を持つ組

        Returns
        ----------
        scored: tuple
            費用と破った量
        """
        calls.append(1)
        if len(calls) > 100:
            raise KeyboardInterrupt
        scored = score(values)

        return scored

    search = Search(settings, fragile, budget=1000)
    with pytest.raises(KeyboardInterrupt):
        search.advance()
    before = Search(settings, score, budget=1000)
    before.advance(100)

    assert same_progress(search, before)


def test_random_follows_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    探す側と無作為の側を交互に進め, 止めたらすぐに同じ回数の結果を返すことを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        途中の結果を渡す間隔を変えるための fixture

    Returns
    ----------
    None
    """
    # 毎回の途中の結果で, 式を呼んだ回数と, 探す側が試した回数を記録
    monkeypatch.setattr("ml_found.search.runner.CALLBACK_SECONDS", 0)
    settings, score, _ = pack_problem(12)
    calls, seen = [], []

    def count_calls(values: dict) -> tuple:
        """
        呼んだ回数を数え, 乱数を足した費用を返す関数

        Parameters
        ----------
        values: dict
            take を持つ組

        Returns
        ----------
        scored: tuple
            費用と破った量
        """
        calls.append(1)
        cost, broken = score(values)
        scored = cost + torch.rand(()), broken

        return scored

    def stop_at_limit(search: Search) -> bool:
        """
        limit 回試したら止める関数

        Parameters
        ----------
        search: Search
            途中の Search

        Returns
        ----------
        stop: bool
            limit 回試していれば True
        """
        seen.append((search.tried, len(calls)))
        stop = search.tried >= limit

        return stop

    # 途中で止める場合と, 最後まで進める場合
    for limit, stopped in ((40, True), (10 ** 6, False)):
        calls.clear()
        seen.clear()
        result = run_search(
            settings, count_calls, budget=200, callback=stop_at_limit
        )
        tried = 40 if stopped else 200

        assert result.stopped == stopped
        assert result.tried == result.random.tried == tried
        assert seen == [(count, 2 * count) for count in range(1, tried + 1)]
        assert len(calls) == 2 * tried

    # 交代は時間によらないので, 乱数を使う式でも, 種が同じなら同じ結果
    results = []
    for seconds in (0, 1):
        monkeypatch.setattr(
            "ml_found.search.runner.CALLBACK_SECONDS", seconds
        )
        torch.manual_seed(0)
        results.append(run_search(settings, count_calls, budget=200))
    assert results[0].history == results[1].history
    assert results[0].random.history == results[1].random.history


def test_values_stay_in_range() -> None:
    """
    式に渡す値が, 形と型と範囲を守ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 種類ごとの形と型, 取れる値の確認
    settings = {
        "route": {"kind": "order", "shape": [2], "size": 5},
        "count": {"kind": "integer", "shape": [2, 3], "low": -2, "high": 3},
        "on": {"kind": "binary"},
        "job": {"kind": "choice", "shape": [4], "size": 3},
        "x": {"kind": "real", "shape": [2], "low": 0.5, "high": 1.5}
    }

    def score(values: dict) -> Any:
        """
        値を確認し, 端に向かうほど小さい費用を返す関数

        Parameters
        ----------
        values: dict
            5 つの名前の値を持つ組

        Returns
        ----------
        cost: Any
            費用
        """
        shapes = {name: tuple(value.shape) for name, value in values.items()}
        assert shapes == {
            "route": (2, 5), "count": (2, 3), "on": (), "job": (4,),
            "x": (2,)
        }
        assert values["route"].sort().values.tolist() == [[0, 1, 2, 3, 4]] * 2
        assert values["route"].dtype == values["job"].dtype == torch.int64
        assert values["count"].dtype == values["x"].dtype == torch.float32
        assert set(values["count"].flatten().tolist()) <= set(range(-2, 4))
        assert values["on"].item() in (0, 1)
        assert set(values["job"].tolist()) <= {0, 1, 2}
        assert 0.5 <= values["x"].min() and values["x"].max() <= 1.5
        cost = values["count"].sum() - values["x"].sum()

        return cost

    for method in ("annealing", "random"):
        search = Search(settings, score, budget=1500, method=method)
        search.advance()
    result = run_search(settings, score, budget=4000, compare=False)

    assert result.best_cost == pytest.approx(-12 - 3, abs=0.01)


@pytest.mark.parametrize("move", ORDER_MOVES)
@pytest.mark.parametrize("size", [2, 3, 8])
def test_order_moves(move: str, size: int) -> None:
    """
    順番の動かし方が, いつも 0 からの並べ替えのままにすることを確かめる関数

    Parameters
    ----------
    move: str
        動かし方
    size: int
        並べ替えの長さ

    Returns
    ----------
    None
    """
    import random

    row = np.arange(size)
    rng = random.Random(0)
    seen = set()
    for _ in range(300):
        move_order(row, move, rng)
        assert sorted(row.tolist()) == list(range(size))
        seen.add(tuple(row.tolist()))

    assert len(seen) > 1


def test_uncomputable_costs() -> None:
    """
    計算できない組 (数でない値, 無限大) を避けて探し, 1 つも計算できない
    場合は最良の組が無いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 以下では log が計算できない. x log x の最小は 1 / e のときの -1 / e
    settings = {"x": {"kind": "real", "low": -4, "high": 4}}
    for method in ("cma_es", "annealing"):
        result = run_search(
            settings, lambda values: values["x"] * values["x"].log(),
            budget=3000, compare=False, method=method
        )

        assert result.best_cost == pytest.approx(-1 / math.e, abs=1e-4)

        nothing = run_search(
            settings, lambda values: values["x"] * math.nan, budget=300,
            method=method
        )
        assert nothing.best is None and not nothing.feasible
        assert nothing.random.best is None and nothing.history == []


def test_narrow_computable_area() -> None:
    """
    計算できる組が全体の 0.33 % しかない問題で, 計算できた点の周りに範囲を
    狭めて最小に届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {"x": {"kind": "real", "shape": [4], "low": 0, "high": 1}}
    for seed in range(4):
        result = run_search(settings, narrow_cost, seed=seed, budget=8000)

        assert result.method == "cma_es"
        assert result.best_cost < 1e-8 < 1e-5 < result.random.best_cost


def test_resume_while_narrowing() -> None:
    """
    計算できた点の周りに範囲を狭めている途中で保存しても, 続けて進めた場合と
    同じ結果になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {"x": {"kind": "real", "shape": [4], "low": 0, "high": 1}}
    whole = Search(settings, narrow_cost, budget=2000)
    whole.advance()

    # 25 回ごとに保存し, 新しい Search で続きを実行
    parts = Search(settings, narrow_cost, budget=2000)
    while not parts.done:
        parts.advance(25)
        state = parts.state_dict()
        parts = Search(settings, narrow_cost, budget=2000)
        parts.load_state_dict(state)

    assert same_progress(parts, whole)


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e15])
def test_evolution_ignores_unit(scale: float) -> None:
    """
    費用の単位を変えても, CMA-ES が同じように最小に届くことを確かめる関数

    Parameters
    ----------
    scale: float
        費用に掛ける値

    Returns
    ----------
    None
    """
    settings = {"x": {"kind": "real", "shape": [4], "low": -2, "high": 2}}
    result = run_search(
        settings, lambda values: scale * rosenbrock(values).double(),
        budget=6000, compare=False
    )

    assert result.best_cost / scale < 1e-8


def test_evolution_with_steep_cost() -> None:
    """
    初めの費用だけが桁違いに大きくても, 途中で収束とみなさずに最小に届くことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 範囲の端では 1e20 を超え, 最小は全てが 0.2 のときの 4
    settings = {"x": {"kind": "real", "shape": [4], "low": 0, "high": 1}}
    result = run_search(
        settings,
        lambda values: (60 * (values["x"].double() - 0.2).abs()).exp().sum(),
        budget=6000, compare=False
    )

    assert result.best_cost == pytest.approx(4, abs=1e-4)


def test_temperature_follows_unit() -> None:
    """
    初めに計算できる組が続かなくても, 費用の単位によらず同じように探すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 つの位置が決まった順番 (720 通りに 1 つ) だけを計算できる
    points = torch.rand(10, 2, generator=torch.Generator().manual_seed(3))
    length = tour_score(points)
    fixed = torch.tensor([0, 4, 9])

    # 2 の冪を掛けるので, 丸めのずれは起きない
    histories = []
    for scale in (2.0 ** -20, 1.0, 2.0 ** 20):
        search = Search(
            {"route": {"kind": "order", "size": 10}},
            lambda values: torch.where(
                (values["route"][fixed] == fixed).all(),
                scale * length(values), math.inf
            ),
            budget=6000
        )

        # 温度を決める段 (初めの 1 回の後の 300 回) では, まだ決まらない
        search.advance(301)
        assert math.isinf(search.engine.start_temperature)

        search.advance()
        assert math.isfinite(search.engine.start_temperature)
        histories.append([
            (item["tried"], item["cost"] / scale) for item in search.history
        ])

    assert histories[0] == histories[1] == histories[2]


def test_batch_reaches_same_quality() -> None:
    """
    組をまとめて渡しても, 円の上の点の最短に届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    count = 20
    angles = 2 * math.pi * torch.randperm(
        count, generator=torch.Generator().manual_seed(0)
    ) / count
    points = torch.stack([angles.cos(), angles.sin()], dim=1)
    sizes = []

    def score(values: dict) -> torch.Tensor:
        """
        まとめて渡された組の長さを求める関数

        Parameters
        ----------
        values: dict
            先頭に組の次元を持つ route

        Returns
        ----------
        lengths: torch.Tensor
            組ごとの長さ
        """
        sizes.append(len(values["route"]))
        lengths = torch.vmap(tour_score(points))(values)

        return lengths

    result = run_search(
        {"route": {"kind": "order", "size": count}}, score, budget=20000,
        batch_size=32
    )

    assert max(sizes) == 32 and sum(sizes) == 40000
    assert result.best_cost == pytest.approx(
        2 * count * math.sin(math.pi / count), rel=1e-5
    )


@pytest.mark.parametrize("flat", [True, False])
def test_accepted_moves_are_tried_together(flat: bool) -> None:
    """
    良さの変わらない動きが続く課題でも, 続きの組まで作ってまとめて計算し, 試す回
    数は使わずに捨てた組も含めて守ることを確かめる関数

    Parameters
    ----------
    flat: bool
        どの組も同じ良さにするか (しなければ, 始めの 2 個だけで良さが決まる)

    Returns
    ----------
    None
    """
    sizes = []

    def score(values: dict) -> torch.Tensor:
        """
        まとめて渡された組の良さを返す関数

        Parameters
        ----------
        values: dict
            先頭に組の次元を持つ x

        Returns
        ----------
        costs: torch.Tensor
            組ごとの費用
        """
        sizes.append(len(values["x"]))
        costs = values["x"][:, :2].double().sum(1) * (not flat)

        return costs

    search = Search({"x": {"kind": "binary", "shape": [40]}}, score,
                    budget=6000, batch_size=32)
    search.advance()

    # 1 組ずつなら, 冷やす段だけで 5000 回ほどに分かれる
    assert sum(sizes) == search.tried == 6000 and max(sizes) <= 32
    assert len(sizes) < 1000
    assert search.best_cost == 0


def test_batch_accepts_list() -> None:
    """
    まとめて渡した組の費用をリストで返しても, 2 組だけの回を費用と破った量に
    読み違えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # テンソルで返した場合と同じ結果
    settings = {"on": {"kind": "binary", "shape": [20]}}
    sizes = []

    def list_score(values: dict) -> list[float]:
        """
        組ごとの合計をリストで返す関数

        Parameters
        ----------
        values: dict
            先頭に組の次元を持つ on

        Returns
        ----------
        costs: list[float]
            組ごとの費用
        """
        costs = values["on"].sum(dim=1).tolist()
        sizes.append(len(costs))

        return costs

    listed = run_search(settings, list_score, budget=1000, batch_size=8)
    stacked = run_search(
        settings, lambda values: values["on"].sum(dim=1), budget=1000,
        batch_size=8
    )

    assert 2 in sizes
    assert listed.history == stacked.history
    assert listed.random.history == stacked.random.history


def test_history_and_random_best() -> None:
    """
    途中の記録が良くなった回だけを持ち, 無作為に試す関数を別に呼べることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings, score, _ = pack_problem(20)
    result = run_search(settings, score, budget=1000, seed=5)
    pairs = [(item["broken"], item["cost"]) for item in result.history]
    tried = [item["tried"] for item in result.history]

    assert pairs == sorted(set(pairs), reverse=True)
    assert tried == sorted(set(tried)) and tried[0] == 1
    assert pairs[-1] == (result.best_broken, result.best_cost)

    # run_search の比べる相手と同じ結果
    alone = random_best(settings, score, 1000, seed=5)
    assert alone.method == "random" and alone.tried == 1000
    assert alone.best_cost == result.random.best_cost


@pytest.mark.parametrize(
    "settings, message",
    [
        ({}, "1 つ以上"),
        ([], "1 つ以上"),
        ({"x": 3}, "x の説明は辞書"),
        ({0: {"kind": "binary"}}, "名前は文字列にしてください .0."),
        ({"x": {"kind": "float"}}, "x の kind は order、integer"),
        ({"x": {"kind": "order"}}, "x .順番. に size を"),
        ({"x": {"kind": "real", "low": 0}}, "x .連続の値. に high を"),
        ({"x": {"kind": "binary", "size": 3}}, "size は書けません"),
        ({"x": {"kind": "order", "size": 1}}, "size は 2 以上"),
        ({"x": {"kind": "choice", "size": 2.5}}, "size は整数"),
        ({"x": {"kind": "integer", "low": 0.5, "high": 3}}, "low は整数"),
        ({"x": {"kind": "real", "low": "0", "high": 1}}, "low は数"),
        ({"x": {"kind": "real", "low": 0, "high": math.inf}}, "有限の数"),
        ({"x": {"kind": "real", "low": 1, "high": 1}}, "high より小さく"),
        ({"x": {"kind": "integer", "low": 0, "high": 10 ** 8}}, "単位を"),
        ({"x": {"kind": "binary", "shape": 3}}, "整数の並び"),
        ({"x": {"kind": "binary", "shape": [0]}}, "1 以上の整数"),
        ({"x": {"kind": "binary", "shape": [2000, 2000]}}, "合わせて")
    ]
)
def test_wrong_settings(settings: Any, message: str) -> None:
    """
    決めるものの書き間違いを, 探す前にエラーにすることを確かめる関数

    Parameters
    ----------
    settings: Any
        書き間違えた説明
    message: str
        エラーの文に入る語

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message):
        check_variables(settings)


def test_wrong_scores_and_options() -> None:
    """
    良さを返す関数の戻り値と, 引数の間違いをエラーにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 戻り値の形, 複素数, 負の破った量
    settings = {"x": {"kind": "real", "shape": [2], "low": 0, "high": 1}}
    wrong = [
        (lambda values: values["x"], "費用は 1 つの実数"),
        (lambda values: values["x"].sum() * 1j, "費用は 1 つの実数"),
        (lambda values: (0.0, values["x"]), "破った量は 1 つの実数"),
        (lambda values: (0.0, -1.0), "0 以上"),
        (lambda values: None, "費用が None です。.* return "),
        (lambda values: (0.0, None), "破った量が None です"),
        (lambda values: "3", "費用は 1 つの実数.*型は str"),
        (lambda values: {"cost": 3.0}, "費用は 1 つの実数.*型は dict")
    ]
    for score, message in wrong:
        with pytest.raises(ValueError, match=message):
            Search(settings, score, budget=10).advance()
    with pytest.raises(ValueError, match="4 組それぞれの実数"):
        Search(
            settings, lambda values: values["x"].sum(), budget=10,
            batch_size=4
        ).advance()

    # 引数の範囲と, 探し方の名前
    options = [
        ({"budget": 0}, "1 以上"), ({"seed": -1}, "0 以上"),
        ({"batch_size": 0}, "1 以上"), ({"budget": 1.5}, "整数"),
        ({"method": "grid"}, "のどれか")
    ]
    for option, message in options:
        with pytest.raises(ValueError, match=message):
            Search(settings, rosenbrock, **option)
    with pytest.raises(ValueError, match="連続の値だけ"):
        Search({"on": {"kind": "binary"}}, rosenbrock, method="cma_es")


def test_small_budgets() -> None:
    """
    1 回から数回しか試せない場合も, 試した中の最良を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings, score, _ = pack_problem(10)
    real = {"x": {"kind": "real", "low": 0, "high": 1}}
    for budget in (1, 2, 5, 13):
        for problem in (
            (settings, score), (real, lambda values: values["x"])
        ):
            result = run_search(*problem, budget=budget)
            assert result.tried == budget and result.best is not None


def test_default_budget() -> None:
    """
    試す回数の目安が, 決めるものの数に合わせて増え, 下限と上限を守ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    budgets = [
        default_budget({"route": {"kind": "order", "size": size}})
        for size in (3, 30, 60, 1000)
    ]

    assert budgets == [8000, 18000, 72000, 300_000]


def test_check_without_torch() -> None:
    """
    決めるものの書き方の確認では, PyTorch を読み込まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 新しいプロセスで, torch を読めない環境にして確認
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from ml_found.search import KIND_NAMES, check_variables; "
        "print(len(KIND_NAMES), "
        "check_variables({'r': {'kind': 'order', 'size': 4}})['r'].size)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["5", "4"]
