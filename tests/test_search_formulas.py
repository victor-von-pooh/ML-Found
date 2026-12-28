"""
測った値の表から式を形ごと見つける find_formula のテスト.
元の式が分かっている表を作り, 見つけた式の値と比べる
"""

import io
import math
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest
import torch

from ml_found.search import FormulaSearch, find_formula, formulas
from ml_found.search.fitting import Fit
from ml_found.search.notation import neat_forms, written
from ml_found.search.trees import (
    FUNCTIONS, grown, numbers_of, size_of, upright, values_of, with_numbers
)
from ml_modelcontrol.formula.compute import compute
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import parse_formula

# 元の式と, 列ごとの値の範囲. どれも数秒までで見つかる
LAWS = {
    "2.1 * x^2 / z": {"x": (1, 5), "z": (1, 5)},
    "6.2831853 * sqrt(length / g)": {"length": (0.2, 3), "g": (1.6, 12)},
    "0.7 * a * b / r^2": {"a": (1, 5), "b": (1, 5), "r": (1, 4)},
    "v * t - 4.9 * t^2": {"v": (1, 10), "t": (0, 2)},
    "3 * sin(2 * x) + 0.5 * z": {"x": (-3, 3), "z": (-3, 3)}
}


def made_table(
    law: str, noise: float = 0.0, seed: int = 0, beyond: float = 0.0,
    count: int = 200
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    元の式から, 列の値と合わせる値の表を作る関数

    Parameters
    ----------
    law: str
        LAWS の式
    noise: float = 0.0
        合わせる値に足す雑音の, 標準偏差に対する割合
    seed: int = 0
        乱数の種
    beyond: float = 0.0
        範囲の上の端から外に出す幅の割合 (0 なら範囲の中)
    count: int = 200
        行の数

    Returns
    ----------
    table: tuple[dict[str, np.ndarray], np.ndarray]
        列の名前から値と, 合わせる値
    """
    rng = np.random.default_rng(seed)
    columns = {}
    for name, (low, high) in LAWS[law].items():
        edges = (high, high + beyond * (high - low)) if beyond else (low, high)
        columns[name] = rng.uniform(*edges, count)
    target = computed(law, columns)
    target = target + noise * target.std() * rng.standard_normal(count)

    return columns, target


def computed(formula: str, columns: dict[str, np.ndarray]) -> np.ndarray:
    """
    式の文字を, config の式と同じ計算で値にする関数

    Parameters
    ----------
    formula: str
        式
    columns: dict[str, np.ndarray]
        列の名前から値

    Returns
    ----------
    value: np.ndarray
        行ごとの値
    """
    scope = Scope({name: torch.as_tensor(column)
                   for name, column in columns.items()})
    value = np.asarray(compute(parse_formula(formula), scope))

    return value


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("seed", [0, 1])
def test_law_is_found(law: str, seed: int) -> None:
    """
    元の式と同じ値になる式を, どの種でも見つけるかのテスト

    Parameters
    ----------
    law: str
        LAWS の式
    seed: int
        乱数の種

    Returns
    ----------
    None
    """
    result = find_formula(*made_table(law, seed=seed), seed=seed)
    assert result.exact and result.error < 1e-6 and not result.stopped

    # 表の値の範囲の外でも合うか
    columns, target = made_table(law, seed=5, beyond=1.0)
    np.testing.assert_allclose(computed(result.formula, columns), target,
                               rtol=1e-5, atol=1e-5)


def test_same_seed_gives_same_result() -> None:
    """
    同じ種なら, どう区切って進めても同じ結果になるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", noise=0.01)
    whole = find_formula(columns, target, budget=600)
    search = FormulaSearch(columns, target, budget=600)
    while not search.done:
        assert search.advance(70) in (70, 40)

        # 途中で結果を見ても, その後の探し方は同じ
        search.result()
    assert search.result() == whole
    assert whole.tried == 600


def saved_state(search: FormulaSearch) -> dict:
    """
    チェックポイントと同じ読み方で, 途中の状態を保存して読み直す関数

    Parameters
    ----------
    search: FormulaSearch
        探している途中のもの

    Returns
    ----------
    state: dict
        読み直した状態
    """
    file = io.BytesIO()
    torch.save(search.state_dict(), file)
    file.seek(0)
    state = torch.load(file, weights_only=True)

    return state


@pytest.mark.parametrize("stops", [(0,), (1, 299), (700, 2100)])
def test_search_continues_from_saved_state(
    monkeypatch: pytest.MonkeyPatch, stops: tuple[int, ...]
) -> None:
    """
    途中の状態を保存して別の FormulaSearch で続けても, 止めずに探したときと同
    じ結果になるかのテスト

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        始めから探し直す間隔を短くする
    stops: tuple[int, ...]
        保存して読み直すときの, 試した式の数

    Returns
    ----------
    None
    """
    monkeypatch.setattr(formulas, "START_LENGTH", 1000)
    table = made_table("3 * sin(2 * x) + 0.5 * z", noise=0.05, count=60)
    whole = FormulaSearch(*table, budget=2400, seed=3)
    whole.advance()
    search = FormulaSearch(*table, budget=2400, seed=3)
    for stop in stops:
        search.advance(stop - search.tried)
        state = saved_state(search)

        # 状態を渡した後に元の方を進めても, 続ける方は変わらない
        search.advance(50)
        search = FormulaSearch(*table, budget=2400, seed=3)
        search.load_state_dict(state)
        assert search.tried == stop
    search.advance()
    assert search.result() == whole.result()
    assert search.state_dict() == whole.state_dict()


def test_saved_search_continues_with_larger_budget() -> None:
    """
    試す数の上限を増やして, 終えた所から続けられるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table = made_table("2.1 * x^2 / z", noise=0.01, count=60)
    short = FormulaSearch(*table, budget=300)
    short.advance()
    search = FormulaSearch(*table, budget=700)
    search.load_state_dict(saved_state(short))
    assert short.done and search.advance() == 400
    assert search.result() == find_formula(*table, budget=700)


@pytest.mark.parametrize(("change", "part"), [
    ({"size": 9}, "式の長さの上限"), ({"seed": 1}, "乱数の種"),
    ({"functions": ["sin"]}, "使う関数"), ({"times": 1.01}, "表の値"),
    ({"names": ("x", "w")}, "列の名前")
])
def test_changed_problem_is_not_continued(change: dict, part: str) -> None:
    """
    表か設定を変えたら, 違う所を伝えて続きから探さないかのテスト

    Parameters
    ----------
    change: dict
        変える所 (times は合わせる値に掛ける数, names は列の名前. ほかは
        FormulaSearch の引数)
    part: str
        エラーの文に出る呼び方

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", count=60)
    state = FormulaSearch(columns, target).state_dict()
    settings = {"names": tuple(columns), "times": 1.0, **change}
    columns = dict(zip(settings.pop("names"), columns.values()))
    target = settings.pop("times") * target
    search = FormulaSearch(columns, target, **settings)
    with pytest.raises(ValueError, match=f"保存したときと {part} が違う"):
        search.load_state_dict(state)


def test_moved_rows_are_not_continued() -> None:
    """
    合わせる値の行の対応だけを変えた表でも, 続きから探さないかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", count=2000)
    state = FormulaSearch(columns, target).state_dict()

    # 値は同じで, 隣り合う 2 行だけを入れ替えた表
    moved = target.copy()
    moved[[700, 701]] = target[[701, 700]]
    with pytest.raises(ValueError, match="保存したときと 表の値 が違う"):
        FormulaSearch(columns, moved).load_state_dict(state)


def test_rounding_of_table_is_not_a_change() -> None:
    """
    丸めの分だけ違う表なら, 続きから探せるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", noise=0.01, count=60)
    search = FormulaSearch(columns, target)
    search.advance(100)
    other = FormulaSearch(columns, target * (1 + 1e-12))
    other.load_state_dict(search.state_dict())
    assert other.advance(100) == 100 and other.tried == 200


def test_noisy_values_are_reported() -> None:
    """
    雑音のある値では, 元の式の形を見つけ, 合わない分を誤差で返すかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", noise=0.01)
    result = find_formula(columns, target, budget=2000)
    assert not result.exact and 0.005 < result.error < 0.015

    # 雑音を足す前の値との差は, 足した雑音よりずっと小さい
    clean = made_table("2.1 * x^2 / z")[1]
    gap = computed(result.formula, columns) - clean
    assert gap.std() < 0.003 * clean.std()

    # 一覧は短い順で, 長い式ほど誤差が小さい
    sizes = [choice.size for choice in result.choices]
    errors = [choice.error for choice in result.choices]
    assert sizes == sorted(set(sizes)) and len(sizes) > 2
    assert errors == sorted(errors, reverse=True)
    assert (result.formula, result.size, result.error) in result.choices
    assert errors[0] == pytest.approx(1.0, abs=0.01)

    # どの式も, 書いてある誤差のとおりの値になる
    for choice in result.choices:
        gap = computed(choice.formula, columns) - target
        error = math.sqrt((gap ** 2).mean()) / target.std()
        assert error == pytest.approx(choice.error, rel=1e-6)


@pytest.mark.parametrize("size", [1, 3, 5])
def test_too_short_limit_is_reported(size: int) -> None:
    """
    長さの上限が足りないと, 見つからなかったと分かる値を返すかのテスト

    Parameters
    ----------
    size: int
        式の長さの上限 (元の式は 7)

    Returns
    ----------
    None
    """
    result = find_formula(*made_table("2.1 * x^2 / z"), size=size,
                          budget=2000)
    assert not result.exact and result.error > 0.1
    assert all(choice.size <= size for choice in result.choices)


@pytest.mark.parametrize("size", [4, 5, 6, 7])
def test_found_formula_is_returned(size: int) -> None:
    """
    掛ける数まで書くと上限より長くなる式を, 見つけた式とみなして探すのを
    終えないかのテスト

    Parameters
    ----------
    size: int
        式の長さの上限 (元の式は 7. 掛ける数を除けば 5)

    Returns
    ----------
    None
    """
    search = FormulaSearch(*made_table("2.1 * x^2 / z"), size=size,
                           budget=1500)
    search.advance()
    result = search.result()
    assert result.exact == (size == 7)
    assert result.exact or search.empty or search.tried == 1500

    # 上限に収まるとした式は, 残した誤差のとおりに返せる
    kept = min(item.error for item in search.written.values())
    assert result.choices[-1].error < kept * 1.05 + 1e-6


@pytest.mark.parametrize(("small", "found"), [(1e-8, False), (1e-10, True)])
def test_found_formula_is_shortened(small: float, found: bool) -> None:
    """
    見つけたままでは長すぎても, 短く整えれば上限に収まる式を返すかのテスト

    Parameters
    ----------
    small: float
        元の式に無い, 余分に足す小さな数
    found: bool
        探すのを終えてよいほど, ずれが小さいか

    Returns
    ----------
    None
    """
    # 2.1 * x / z を, 2.1 * x / (z + 小さな数) の形で見つけたことにする. 掛け
    # る数まで書くと長さ 7 になる
    columns = made_table("2.1 * x^2 / z")[0]
    search = FormulaSearch(columns, 2.1 * columns["x"] / columns["z"], size=5)
    node = ("/", ("x", 0), ("+", ("x", 1), ("c", small)))
    gap = 2.1 * values_of(node, search.part)[0] - search.part_target
    fit = Fit(float((gap ** 2).mean()), 2.1, 0.0, node)
    assert search.written_error(fit) > 0.1
    search.keep(5, fit)
    assert search.found == search.done == found
    result = search.result()
    assert result.exact and result.formula == "2.1 * x / z"


@pytest.mark.parametrize(("share", "short"), [
    # 差分の誤差ほどの大きさ
    (3e-5, True),
    # 小さいが, 元の式に本当にある項
    (3e-4, False), (1e-2, False)
])
def test_tiny_term_is_not_chosen(share: float, short: bool) -> None:
    """
    とても小さい項は結果に使わず, 小さくても意味のある項は使うかのテスト

    Parameters
    ----------
    share: float
        元の値の標準偏差に対する, 足す項の標準偏差の割合
    short: bool
        足した項の無い式を選ぶか

    Returns
    ----------
    None
    """
    columns = made_table("2.1 * x^2 / z")[0]
    target, term = 2.1 * columns["x"], columns["z"] ** 2
    target = target + share * target.std() / term.std() * term
    result = find_formula(columns, target, budget=5000)
    assert ("z" not in result.formula) == short
    assert (result.size <= 3) == short and result.exact != short

    # 選ばなかった長い式も, 一覧に残る
    longest = result.choices[-1]
    assert "z^2" in longest.formula and longest.error < 1e-6


def test_values_without_law_are_reported() -> None:
    """
    列と関係のない値では, 平均を答えるのと同じ誤差を返すかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns = made_table("2.1 * x^2 / z")[0]
    target = np.random.default_rng(3).standard_normal(200)
    result = find_formula(columns, target, budget=1000)
    assert not result.exact and result.error > 0.9 and result.size == 1


def test_search_is_stopped() -> None:
    """
    時間の上限と callback で, 途中の結果を返して止まるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z", noise=0.01)
    start = time.monotonic()
    result = find_formula(columns, target, seconds=0.3)
    assert time.monotonic() - start < 10
    assert result.stopped and 0 < result.tried < 100_000
    assert result.error < 1

    # 呼ぶたびに, それまでの結果を見られる
    seen = []

    def watch(search: FormulaSearch) -> bool:
        """
        途中の結果を残し, 2 回目で止める関数

        Parameters
        ----------
        search: FormulaSearch
            探している途中のもの

        Returns
        ----------
        stop: bool
            止めるか
        """
        seen.append(search.result().tried)

        return len(seen) == 2

    result = find_formula(columns, target, callback=watch)
    assert result.stopped and result.tried == seen[1] > seen[0] > 0

    # 予定の数を試し終えた後は, 止めたことにはならない
    result = find_formula(columns, target, budget=5, callback=watch)
    assert not result.stopped and result.tried == 5


def test_only_given_functions_are_used() -> None:
    """
    渡した関数だけを式に使うかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("3 * sin(2 * x) + 0.5 * z")
    plain = find_formula(columns, target, functions=(), budget=500)
    assert not plain.exact
    assert not any(name in choice.formula for name in FUNCTIONS
                   for choice in plain.choices)
    assert find_formula(columns, target, functions="sin").exact


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e6])
def test_unit_does_not_matter(scale: float) -> None:
    """
    値の大きさが 1 から大きく離れた列でも見つけるかのテスト

    Parameters
    ----------
    scale: float
        列 x に掛ける数

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z")
    columns["x"] = columns["x"] * scale
    result = find_formula(columns, target)
    assert result.exact and result.size == 7
    np.testing.assert_allclose(computed(result.formula, columns), target,
                               rtol=1e-5)


def test_kinds_of_values() -> None:
    """
    単精度, 整数, 勾配を持つテンソル, 行の多い表を受け付けるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns, target = made_table("2.1 * x^2 / z")
    tensors = {name: torch.tensor(column, dtype=torch.float32)
               for name, column in columns.items()}
    single = (2.1 * tensors["x"] ** 2 / tensors["z"]).requires_grad_()
    result = find_formula(tensors, single)
    assert result.exact and result.formula == "2.1 * x^2 / z"

    # 渡した表は変えない
    before = {name: column.copy() for name, column in columns.items()}
    find_formula(columns, target, budget=50)
    assert all((columns[name] == before[name]).all() for name in columns)

    # 整数のリスト
    counts = list(range(20))
    result = find_formula({"n": counts}, [n * (n + 1) // 2 for n in counts])
    assert result.exact
    np.testing.assert_allclose(
        computed(result.formula, {"n": np.arange(30.0)}),
        [n * (n + 1) / 2 for n in range(30)], atol=1e-3
    )

    # 探すときは一部の行だけを使い, 誤差は全ての行で測定
    columns, target = made_table("2.1 * x^2 / z", noise=0.01, count=5000)
    result = find_formula(columns, target, budget=300)
    gap = computed(result.formula, columns) - target
    assert result.error == pytest.approx(
        math.sqrt((gap ** 2).mean()) / target.std(), rel=1e-6
    )

    # 選んだ行の値が全て同じでも, 計算できるか
    rare = np.zeros(5000)
    rare[7] = 1.0
    result = find_formula(columns, rare, budget=50)
    assert not result.exact and result.error > 0.9


@pytest.mark.parametrize("change, message", [
    ({"columns": {}}, "1 つ以上渡して"),
    ({"columns": {"2x": range(20)}}, r"数字で始めないでください \(2x\)"),
    ({"columns": {"sin": range(20)}}, r"関数と同じ名前の列.* \(sin\)"),
    ({"columns": {"x": range(19)}}, r"合わせる値は 20 行、違う列: x"),
    ({"columns": {"x": [math.nan] * 20}}, "列 x に、数でない値"),
    ({"columns": {"x": ["a"] * 20}}, "列 x は数の並び"),
    ({"columns": {"x": np.ones((20, 2))}}, r"列 x は 1 列.*\(20, 2\)"),
    ({"columns": {"x": range(5)}, "target": range(5)}, "10 行以上"),
    ({"target": [3.0] * 20}, r"全ての行で同じ \(3\)"),
    ({"target": [1j] * 20}, "合わせる値 は数の並び"),
    ({"functions": ["sin", "tan"]}, r"使える関数は sqrt、.* \(tan\)"),
    ({"size": 0}, r"1 から 30 まで.* \(0\)"),
    ({"size": 31}, r"1 から 30 まで.* \(31\)"),
    ({"seed": -1}, "乱数の種は 0 以上"),
    ({"budget": 0}, "試す式の数は 1 以上"),
    ({"seconds": 0}, r"0 より大きい秒数.* \(0\)")
])
def test_wrong_input_is_refused(
    change: dict[str, Any], message: str
) -> None:
    """
    使えない入力を, 理由の分かる文で断るかのテスト

    Parameters
    ----------
    change: dict[str, Any]
        正しい引数から変えるもの
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    given = {"columns": {"x": range(20)}, "target": range(1, 21), **change}
    with pytest.raises(ValueError, match=message):
        find_formula(**given)


def test_slopes_match_differences() -> None:
    """
    式の値の傾き (式の中の数を動かしたときの変わり方) が, 差で求めた値と
    合うかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = random.Random(0)
    columns = [np.linspace(0.5, 2.0, 12), np.linspace(3.0, 1.0, 12)]
    checked = 0
    for _ in range(300):
        node = grown(rng, 2, FUNCTIONS, 3, [1.0, 1.0])
        numbers = numbers_of(node)
        if not numbers:
            continue
        with np.errstate(all="ignore"):
            slopes = values_of(node, columns, len(numbers))[1]
            for index, number in enumerate(numbers):
                step = 1e-6 * max(1.0, abs(number))
                sides = [values_of(with_numbers(node, iter(
                    numbers[:index] + [number + move]
                    + numbers[index + 1:]
                )), columns)[0] for move in (step, -step)]
                slope = np.broadcast_to(slopes[index], 12)
                wanted = np.broadcast_to(
                    (sides[0] - sides[1]) / (2 * step), 12
                )

                # 0 で割る所と, 差では測れないほど急な所は対象外
                kept = np.isfinite(slope) & (np.abs(wanted) < 1e3)
                checked += int(kept.sum())
                np.testing.assert_allclose(slope[kept], wanted[kept],
                                           rtol=1e-3, atol=1e-3)
    assert checked > 1000


def test_neat_form_keeps_value() -> None:
    """
    式を読みやすい形にそろえても, 文字にしても, 値が変わらないかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = random.Random(1)
    names = ["x", "z"]
    columns = [np.linspace(0.5, 2.0, 12), np.linspace(3.0, 1.0, 12)]
    table = dict(zip(names, columns))
    checked = 0
    for _ in range(300):
        # 行によって平方根の中の符号が違う式は, 1 つの式では書けない
        node = upright(grown(rng, 2, FUNCTIONS, 3, [1.0, 1.0]), columns)
        if node is None:
            continue
        with np.errstate(all="ignore"):
            value = np.broadcast_to(values_of(node, columns)[0], 12)
        if not (np.isfinite(value).all() and np.abs(value).max() < 1e6):
            continue
        for form in [node, *neat_forms(node)]:
            other = np.broadcast_to(values_of(form, columns)[0], 12)
            np.testing.assert_allclose(other, value, rtol=1e-6, atol=1e-6)
            text = computed(written(form, names), table)
            np.testing.assert_allclose(np.broadcast_to(text, 12), value,
                                       rtol=1e-6, atol=1e-6)
            checked += 1
    assert checked > 300


def test_too_large_number_is_not_rewritten() -> None:
    """
    まとめると大きすぎて計算できない数のある式を, 元の形のまま返すかの
    テスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    large = ("c", 1e200)
    node = ("/", ("x", 0), ("+", ("*", large, ("*", large, ("x", 1))),
                            ("x", 0)))
    assert set(neat_forms(node)) == {node}


def test_number_in_function_is_readable() -> None:
    """
    全体を展開すると長くなる式でも, 関数の中の数を 1 つにまとめて書くかの
    テスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # exp(-164.4 / (3288 / time)) では, 0.05 という速さを読み取れない
    start, time = ("x", 0), ("x", 1)
    rate = ("/", ("c", -164.4), ("/", ("c", 3288.0), time))
    node = ("+", ("*", ("exp", rate), ("-", start, ("c", 20.0))),
            ("c", 20.0))
    short = min(neat_forms(node), key=size_of)
    assert size_of(short) == 10
    assert numbers_of(short) == pytest.approx([-0.05, 20, 20])

    # 冷める湯の温度の表から見つけた式
    rng = np.random.default_rng(2)
    columns = {"start": rng.uniform(40, 95, 200),
               "time": rng.uniform(0, 60, 200)}
    target = 20 + (columns["start"] - 20) * np.exp(-0.05 * columns["time"])
    result = find_formula(columns, target, functions="exp", seed=2)
    assert result.exact and "0.05 * time)" in result.formula


def test_formulas_are_searched_without_torch() -> None:
    """
    PyTorch を読まずに, 式を探せるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = (
        "import sys; from ml_found.search import find_formula; "
        "xs = [i / 7 for i in range(1, 30)]; "
        "result = find_formula({'x': xs}, [3 * x * x for x in xs]); "
        "print(result.formula, result.exact, 'torch' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], text=True,
                          capture_output=True, check=True)
    assert done.stdout.strip() == "3 * x^2 True False"
