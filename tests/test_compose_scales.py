# 求める値と式の大きさを, 学習の前に測ってそろえる scales のテスト
import copy
import math
from pathlib import Path

import pytest
from test_compose import SHARING, evaluation, learn, solution
import torch

from ml_found.compose import Composition
from ml_found.compose.definition import joint_of
from ml_found.compose.parts import GENTLE, RAISES, Multiplier, Unknowns
from ml_found.compose.scales import fit_sizes, scales_of, spread_of
from ml_found.compose.streams import generator_of

# 3 つの発電所で 850 の電気を作る, 燃料の費用の最も小さい分け方. 答えは, どの
# 発電所でも 1 増やすときの費用が同じになる分け方で, 連立方程式で計算できる
POWER = [388.029, 339.919, 122.051]


def power_plan(unit: float, **ends: float) -> dict:
    """
    発電所の配分の課題を, 電気の単位を変えて作る関数

    Parameters
    ----------
    unit: float
        元の単位の 1 が, 新しい単位でいくつか
    ends: float
        求める値の行に足す範囲

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "constants": {
            "a": [part / unit ** 2 for part in (0.0016, 0.0019, 0.0048)],
            "b": [part / unit for part in (7.9, 7.85, 7.97)],
            "need": 850 * unit, "most": [600 * unit, 400 * unit, 200 * unit],
            "least": [150 * unit, 100 * unit, 50 * unit]
        },
        "unknowns": {"p": {"shape": [3], **ends}},
        "terms": {"費用": {"formula": "sum(a * p^2 + b * p)"},
                  "需給": {"formula": "sum(p) = need"},
                  "上限": {"formula": "p <= most"},
                  "下限": {"formula": "p >= least"}},
        "steps": 50
    }

    return definition


@pytest.mark.parametrize(("unit", "ends", "size"), [
    (1, {}, 1000), (1000, {}, 1e6), (1e-6, {}, 1e-3), (1, {"low": 0}, 1000)
])
def test_answer_does_not_depend_on_unit(
    tmp_path: Path, unit: float, ends: dict, size: float
) -> None:
    """
    範囲を書かなくても, 値の単位に依らず同じ学習率で答えに届くことと, 決めた大
    きさが記録に残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unit: float
        元の単位の 1 が, 新しい単位でいくつか
    ends: dict
        求める値の行に足す範囲
    size: float
        1 として動かす大きさ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, power_plan(unit, **ends), epochs=60,
                              rate=2e-2, settle=True)
    found = [part / unit for part in solution(run_dir)["p"]]
    assert found == pytest.approx(POWER, abs=0.05)
    assert composer.model.unknowns.size_of("p") == pytest.approx(size)

    # 条件の散らばりは表に, 求める値の大きさはログに残る
    table = evaluation(run_dir, "terms")
    scales = {row["name"]: row["scale"] for row in table["rows"]}
    assert scales["費用"] is None and scales["需給"] > 10 * unit
    assert "届いていない" not in table["description"]
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "次の大きさを 1 として動かします: p " in log


@pytest.mark.parametrize(("cost", "limit"), [
    (1, 1), (1e-4, 1), (1e4, 1), (1, 1e-4), (1, 1e4)
])
def test_answer_does_not_depend_on_scale_of_terms(
    tmp_path: Path, cost: float, limit: float
) -> None:
    """
    小さくする式と条件に何倍を掛けても, 同じ答えに届くことを確かめる関数. 1 日
    あたりの利回りを 0.0003 以上にする投資の配分で, 答えは連立方程式で計算した

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cost: float
        小さくする式に掛ける数
    limit: float
        条件の左と右に掛ける数

    Returns
    ----------
    None
    """
    definition = {
        "constants": {
            "gain": [0.0001, 0.0003, 0.0006],
            "spread": [[4e-5, 1e-5, 0], [1e-5, 1e-4, 2e-5], [0, 2e-5, 3e-4]]
        },
        "unknowns": {"p": {"shape": [3], "low": 0, "high": 1}},
        "terms": {
            "ばらつき": {"formula": f"{cost} * p @ spread @ p"},
            "合計": {"formula": f"{limit} * sum(p) = {limit}"},
            "もうけ": {
                "formula": f"{limit} * sum(gain * p) >= {limit} * 0.0003"
            }
        },
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2, settle=True)
    assert solution(run_dir)["p"] == pytest.approx(
        [0.38393, 0.36012, 0.25595], abs=1e-4
    )


def test_far_answer_is_reached_without_conditions(tmp_path: Path) -> None:
    """
    条件が無くても, 遠くにある答えと 0 に近い答えに届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for want in ([500, -300, 20], [0.0005, -0.003, 0.001]):
        definition = {
            "constants": {"want": want}, "unknowns": {"x": {"shape": [3]}},
            "terms": {"ずれ": {"formula": "sum((x - want)^2)"}}, "steps": 50
        }
        _, run_dir = learn(tmp_path / str(want[0]), definition, epochs=60,
                           rate=2e-2, settle=True)
        assert solution(run_dir)["x"] == pytest.approx(want, rel=1e-3)


@pytest.mark.parametrize("order", [1, -1])
def test_sizes_are_measured_over_all_rows(tmp_path: Path, order: int) -> None:
    """
    時刻の順に並んだデータを小分けに渡しても, 始めの回の件だけで大きさを決めな
    いことを確かめる関数. 始めの回の件の高さは, 時刻の順では全て 0

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    order: int
        件の並び (1 なら時刻の順, -1 なら逆の順)

    Returns
    ----------
    None
    """
    rows = {"height": 2000 * torch.relu(
        order * torch.linspace(-0.5, 0.5, 640)
    )}
    definition = {
        "unknowns": {"平均": {}},
        "terms": {"ずれ": {"formula": "mean((平均 - height)^2)"}}
    }
    composer, run_dir = learn(
        tmp_path, definition, epochs=60, rate=2e-2, settle=True, batch_size=32,
        tensors={"train": rows, "valid": rows}
    )
    assert composer.model.unknowns.size_of("平均") == 1000
    assert solution(run_dir)["平均"][0] == pytest.approx(250, rel=2e-2)


def test_unfinished_values_are_told(tmp_path: Path) -> None:
    """
    大きさの大きく違う値を範囲を書かずに求めて, 動いている途中で学習が終わった
    ら, 値の名前と直し方を伝えることを確かめる関数. 答えは 400 と 0.005

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"人数": {}, "単価": {}},
        "terms": {
            "費用": {"formula": "sum(人数 / 400 + 単価 / 0.005)"},
            "売上": {"formula": "人数 * 単価 >= 2"},
            "正の単価": {"formula": "単価 >= 0"}
        },
        "steps": 50
    }
    _, run_dir = learn(tmp_path / "loose", definition, epochs=20, rate=2e-2,
                       settle=True)
    assert abs(solution(run_dir)["人数"][0] - 400) > 40
    for name in ("terms", "solution"):
        told = evaluation(run_dir, name)["description"]
        assert "人数" in told and "low と high に書いて" in told
    row = evaluation(run_dir, "moving")["rows"][0]
    assert (row["name"], row["kind"]) == ("人数", "範囲の無い求める値")
    assert row["before"] is None

    # 範囲を書けば届き, 文も出ない
    definition["unknowns"] = {"人数": {"low": 1, "high": 1000, "log": True},
                              "単価": {"low": 1e-4, "high": 1, "log": True}}
    _, run_dir = learn(tmp_path / "ranged", definition, epochs=20, rate=2e-2,
                       settle=True)
    assert solution(run_dir)["人数"][0] == pytest.approx(400, rel=1e-2)
    assert "届いていない" not in evaluation(run_dir, "terms")["description"]


@pytest.mark.parametrize("starts", [1, 3])
def test_resume_keeps_sizes(tmp_path: Path, starts: int) -> None:
    """
    途中から再開しても, 決めた大きさと求めた値が, 通しで学習した場合と同じに
    なることを確かめる関数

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
    definition = {**power_plan(1), "steps": 7, "starts": starts}
    whole, _ = learn(tmp_path / "whole", definition, epochs=6, rate=2e-2)
    _, run_dir = learn(tmp_path / "half", definition, epochs=4, rate=2e-2)
    again, _ = learn(tmp_path / "again", definition, epochs=6, rate=2e-2,
                     resume_from=str(run_dir / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert wanted["unknowns.sizes"].tolist() == [1000]
    assert again.max_grad_norm == whole.max_grad_norm
    for name, value in wanted.items():
        assert torch.equal(state[name], value), name


@pytest.mark.parametrize("starts", [1, 3])
def test_sizes_are_saved_only_when_changed(starts: int) -> None:
    """
    1 から変わった大きさだけを, 学習した値と一緒に保存し, 読み直せることを確か
    める関数. いつも 1 の大きさまで保存すると, モデルだけの課題でも, 足した重
    みだけの保存に余分な項目が入る

    Parameters
    ----------
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"p": {"shape": [2]}, "q": {"low": 0}},
                  "terms": {"差": {"formula": "sum(p^2) + sum(q)"}},
                  "starts": starts}
    joint, other = (joint_of(Composition(definition), {}, seed)
                    for seed in (0, 1))
    plain = copy.deepcopy(joint.state_dict())
    assert "unknowns.sizes" not in plain
    joint.unknowns.assign({"q": 100})
    changed = copy.deepcopy(joint.state_dict())
    assert changed["unknowns.sizes"].tolist() == [1, 100]

    # 大きさのある保存と無い保存を, 順に読む
    for state, sizes in ((changed, [1, 100]), (plain, [1, 1])):
        before = set(state)
        other.load_state_dict(state)
        assert other.unknowns.sizes.tolist() == sizes and set(state) == before
        for name, value in state.items():
            assert torch.equal(other.state_dict()[name], value), name


def test_written_start_is_kept() -> None:
    """
    大きさを決め直しても, 書いた始めの値は変わらず, 引いた始めの値は同じ割合で
    広がり, 片側だけの範囲から出ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {"a": {"shape": [2]}, "b": {"shape": [50], "low": 5},
                "c": {"shape": [2]}, "d": {"low": 0, "high": 1}}
    unknowns = Unknowns(settings, 0, {"a": torch.tensor([3.0, -40.0])})
    before = unknowns.actual()
    assert unknowns.loose() == ["a", "b", "c"]
    unknowns.resize({"a": 100, "b": 100, "c": 100})
    after = unknowns.actual()
    assert torch.allclose(after["a"], before["a"])
    assert torch.allclose(after["b"] - 5, 100 * (before["b"] - 5), rtol=1e-3)
    assert torch.allclose(after["c"], 100 * before["c"])
    assert torch.equal(after["d"], before["d"])

    # 範囲の外に出た値は, 元の単位の下限に戻す
    with torch.no_grad():
        unknowns.scaled["b"].fill_(-1)
    unknowns.settle()
    assert unknowns.actual()["b"].tolist() == pytest.approx([5] * 50)


def test_size_is_kept_when_it_does_not_matter() -> None:
    """
    条件が 1 の大きさで満たせる課題と, 大きさを変えても値がはっきり良くならない
    課題では, 大きさを変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for terms in (
        {"谷": {"formula": "(1 - x[0])^2 + 100 * (x[1] - x[0]^2)^2"}},
        {"波": {"formula": "sum(sin(x))"}},
        {"値": {"formula": "sum(x^2)"}, "合計": {"formula": "sum(x) = 2"}}
    ):
        composition = Composition({"unknowns": {"x": {"shape": [2]}},
                                   "terms": terms})
        joint = joint_of(composition, None, 0)
        sizes = fit_sizes(composition, joint, composition.steady_terms(), {},
                          0)
        assert sizes == {"x": 1}, terms


def test_mean_of_many_values_finds_its_size() -> None:
    """
    要素の多い値の平均の条件でも, 大きさが分かることを確かめる関数. 要素ごとに
    選ぶだけでは, 平均がどの大きさでも 0 に近くなる

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"x": {"shape": [2000]}},
        "terms": {"差": {"formula": "mean(x^2)"},
                  "平均": {"formula": "mean(x) = 500"}}
    })
    joint = joint_of(composition, None, 0)
    sizes = fit_sizes(composition, joint, ["平均"], {}, 0)
    assert 500 <= sizes["x"] <= 50000


def test_many_values_do_not_run_away(tmp_path: Path) -> None:
    """
    2,000 個の値がそろって動いて平均の条件を行き過ぎても, 強さが上がり続けず,
    答えに届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"shape": [2000]}},
        "terms": {"差": {"formula": "mean(x^2)"},
                  "平均": {"formula": "mean(x) = 500"}},
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True, seed=1)
    assert solution(run_dir)["x"] == pytest.approx([500] * 2000, rel=1e-3)


def test_sizes_are_not_measured_with_models(tmp_path: Path) -> None:
    """
    条件が無くモデルを使う課題と, 値を作り替える関数のある課題では, 大きさを測
    らず 1 のまま動かすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    modeled = {
        "places": {"x": [0, 1]}, "points": 8,
        "models": {"f": {"inputs": ["x"]}}, "unknowns": {"c": {}},
        "terms": {"ずれ": {"formula": "mean((f(x) + c - 900)^2)"}}
    }
    remade = {"unknowns": {"c": {}},
              "terms": {"ずれ": {"formula": "sum((c - goal)^2)"}}}
    cases = {
        "モデル": (modeled, {"networks": {"f": torch.nn.Linear(1, 1)}}),
        "作り替え": (remade, {"remake": lambda batch, models, generator: {
            **batch, "goal": torch.tensor(900.0)
        }})
    }
    for name, (definition, options) in cases.items():
        composer, run_dir = learn(tmp_path / name, {**definition, "steps": 1},
                                  epochs=1, **options)
        assert composer.model.unknowns.size_of("c") == 1, name
        log = (run_dir / "train.log").read_text(encoding="utf-8")
        assert "大きさを 1 として" not in log, name


def test_spread_ignores_broken_and_extreme_values() -> None:
    """
    散らばりが, 極端な値と計算できない値に引っ張られず, いつも同じ値なら, その
    値の大きさになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = list(torch.randn(101, 2, generator=generator_of("test", 0)))
    plain = spread_of(values)
    assert plain == pytest.approx(0.67, abs=0.15)
    values[:3] = [torch.full([2], part)
                  for part in (1e30, math.nan, -math.inf)]
    assert spread_of(values) == pytest.approx(plain, rel=0.1)
    assert spread_of([7 * part for part in values]) == pytest.approx(
        7 * spread_of(values)
    )
    assert spread_of([torch.tensor([3.0])] * 4) == 3
    assert spread_of([torch.zeros(2)] * 4) == 0
    assert spread_of([torch.tensor([math.nan])] * 4) == 0
    assert spread_of([torch.tensor(1j), torch.tensor(-1j)] * 2) > 0


def test_scales_leave_out_multiplied_terms() -> None:
    """
    残りの式の散らばりと勾配に, 乗数を使う条件を含めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    heavy = copy.deepcopy(SHARING)
    names = Composition(SHARING).steady_terms()
    for name in names:
        heavy["terms"][name]["weight"] = 1000
    found = []
    for definition in (SHARING, heavy):
        composition = Composition(definition)
        joint = joint_of(composition, None, 0)
        found.append(scales_of(composition, joint, names, {}, 0))
    assert found[0] == found[1]
    assert set(found[0].gaps) == set(names)


def test_competing_terms_do_not_cancel(tmp_path: Path) -> None:
    """
    同じ式を片方は小さく, 片方は大きくする課題で, 散らばりと勾配が打ち消し合っ
    て 0 にならず, 釣り合う値に届くことを確かめる関数. 答えは連立方程式で計算し
    た

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    cost = ("x[0]^2 + 0.5 * x[1]^2 + 2 * x[0] * y[0] - x[1] * y[1]"
            " - 0.5 * y[0]^2 - y[1]^2")
    ends = {"shape": [2], "low": -3, "high": 3}
    definition = {
        "unknowns": {"x": ends, "y": ends},
        "terms": {"小": {"formula": cost, "moves": ["x"]},
                  "大": {"formula": f"-({cost})", "moves": ["y"]},
                  "x の合計": {"formula": "sum(x) = 1", "moves": ["x"]},
                  "y の合計": {"formula": "sum(y) = 1", "moves": ["y"]}},
        "steps": 50
    }
    composition = Composition(definition)
    names = composition.steady_terms()
    assert set(names) == {"x の合計", "y の合計"}
    scales = scales_of(composition, joint_of(composition, None, 0), names, {},
                       0)
    assert scales.slope > 1
    assert scales.rest == pytest.approx(math.hypot(*scales.rests.values()))
    assert min(scales.rests.values()) > 1

    composer, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                              settle=True)
    assert composer.max_grad_norm > 0.1
    found = solution(run_dir)
    assert found["x"] == pytest.approx([-0.3, 1.3], abs=1e-3)
    assert found["y"] == pytest.approx([0.9, 0.1], abs=1e-3)


@pytest.mark.parametrize(("ends", "told"), [
    ({}, True), ({"low": 0}, True), ({"low": 0, "high": 10}, False)
])
def test_stopped_terms_do_not_choose_size(
    tmp_path: Path, ends: dict, told: bool
) -> None:
    """
    stop を使う式の合計では大きさを選ばず, 範囲を書くとよいことをログと結果の説
    明に書くことを確認する関数

    2 本のばねの硬さの合計を 1 までにして, 力 F のする仕事を小さくする. 答えは硬
    さが力に比例する分け方で, 伸びはどちらも 4. 伸びが大きいほど 2 つの式の合計は
    小さくなるので, 合計で選ぶと 100 万倍になり, 答えから外れたまま止まる. 範囲を
    書かないと, 値は答えの周りを回りながら近づくので, 回り終わるまで長く学習する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    ends: dict
        伸びの行に足す範囲
    told: bool
        範囲を書くとよいことを伝えるか

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"F": [1.0, 3.0]},
        "unknowns": {"k": {"shape": [2], "low": 0.01, "high": 1},
                     "x": {"shape": [2], **ends}},
        "values": {"硬さ": "stop(k)", "伸び": "stop(x)"},
        "terms": {
            "釣り合い": {"formula": "sum(硬さ * x^2) / 2 - sum(F * x)"},
            "分け方": {"formula": "-sum(k * 伸び^2)"},
            "入力データ": {"formula": "sum(k) <= 1"}
        },
        "steps": 50
    }
    composer, run_dir = learn(tmp_path, definition, epochs=240 if told else 60,
                              rate=2e-2, settle=True)
    found = solution(run_dir)
    assert found["x"] == pytest.approx([4, 4], abs=0.02)
    assert found["k"] == pytest.approx([0.25, 0.75], abs=0.005)
    if told:
        assert composer.model.unknowns.size_of("x") == 1
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    text = "low と high の両方を書いていない x は、大きさを自動で選ばず"
    assert (text in log) == told
    assert (text in evaluation(run_dir, "terms")["description"]) == told


@pytest.mark.parametrize("unit", [1, 1e-4])
def test_stopped_terms_do_not_cancel(tmp_path: Path, unit: float) -> None:
    """
    競い合う式を moves でなく stop で分けて書いても, 打ち消し合わずに大きさを測
    り, 小さい式でも釣り合う値に届くことを確認する関数. 課題と答えは
    test_competing_terms_do_not_cancel と同じ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unit: float
        競い合う式に掛ける数

    Returns
    ----------
    None
    """
    cost = ("{x}[0]^2 + 0.5 * {x}[1]^2 + 2 * {x}[0] * {y}[0] - {x}[1] * {y}[1]"
            " - 0.5 * {y}[0]^2 - {y}[1]^2")
    ends = {"shape": [2], "low": -3, "high": 3}
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"x": ends, "y": ends},
        "terms": {
            "小": {"formula": f"{unit} * ({cost.format(x='x', y='stop(y)')})"},
            "大": {"formula": f"-{unit} * ({cost.format(x='stop(x)', y='y')})"},
            "x の合計": {"formula": "sum(x) = 1"},
            "y の合計": {"formula": "sum(y) = 1"}
        },
        "steps": 50
    }, epochs=60, rate=2e-2, settle=True)
    assert composer.unit > unit
    found = solution(run_dir)
    assert found["x"] == pytest.approx([-0.3, 1.3], abs=1e-3)
    assert found["y"] == pytest.approx([0.9, 0.1], abs=1e-3)


@pytest.mark.parametrize("limit", [
    "1", "10^(3 * (1 - min(1.25 * progress, 1)))"
])
def test_small_limit_in_wide_range_is_reached(
    tmp_path: Path, limit: str
) -> None:
    """
    範囲が上限の 1,000 倍広く, 始めに上限を大きく破っていても, 下の端に張り付か
    ずに上限の値に届くことを確かめる関数. 上限が 1,000 から 1 に下がっていく課
    題でも確かめる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    limit: str
        上限の式

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"shape": [3], "low": 0, "high": 1000}},
        "values": {"most": limit},
        "terms": {"もうけ": {"formula": "-sum(x)"},
                  "上限": {"formula": "x <= most", "weight": 10}},
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True)
    assert solution(run_dir)["x"] == pytest.approx([1] * 3, abs=1e-2)


def test_small_spread_does_not_raise_strength_forever(tmp_path: Path) -> None:
    """
    決めた所で止まる, 一番小さい力の並びに届くことを確かめる関数. 無作為に引い
    た力は打ち消し合うので, 行き先の散らばりは, 縮める差よりずっと小さい. その
    散らばりで比べると, 満たした後も強さが上がり続ける. 答えは連立方程式で計算
    した

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count, span = 50, 0.02
    moves = torch.stack([
        span ** 2 * torch.arange(count - 1, -1, -1, dtype=torch.float64),
        torch.full((count,), span, dtype=torch.float64)
    ])
    answer = moves.T @ torch.linalg.solve(
        moves @ moves.T, torch.tensor([1.0, 0.0], dtype=torch.float64)
    )
    definition = {
        "unknowns": {"力": {"shape": [count]}},
        "loops": {"動き": {"steps": count, "state": {
            "x": {"start": "0", "next": f"x + {span} * v"},
            "v": {"start": "0", "next": f"v + {span} * 力[step]"}
        }}},
        "terms": {"合計": {"formula": "sum(力^2)"},
                  "着く": {"formula": "x[-1] = 1"},
                  "止まる": {"formula": "v[-1] = 0"}},
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True, seed=2)
    found = torch.tensor(solution(run_dir)["力"], dtype=torch.float64)
    assert (found - answer).abs().max() < 0.01 * answer.abs().max()


@pytest.mark.parametrize(("weight", "told"), [(1, False), (10, True)])
def test_heavy_conditions_are_told(
    tmp_path: Path, weight: float, told: bool
) -> None:
    """
    守る条件に大きな重みを書いたときだけ, 重みが要らないことをログと結果の説明
    に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    weight: float
        条件の重み
    told: bool
        書くか

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"low": 0, "high": 5}},
        "terms": {"小さく": {"formula": "x^2", "weight": 20},
                  "下限": {"formula": "x >= 2", "weight": weight}},
        "steps": 5
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    text = "守る条件の 下限 に、10 以上の重みを書いています"
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert (text in log) == told
    assert (text in evaluation(run_dir, "terms")["description"]) == told


def test_flat_cost_is_not_slowed_by_strength(tmp_path: Path) -> None:
    """
    条件の中で費用の差が小さい課題でも, 条件を守らせる強さが上がり過ぎず, 費用
    の最も小さい分け方に届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = power_plan(1, low=100, high=600)
    for name in ("上限", "下限"):
        definition["terms"].pop(name)
    _, run_dir = learn(tmp_path, definition, epochs=120, rate=2e-2,
                       settle=True)
    assert solution(run_dir)["p"] == pytest.approx(POWER, abs=0.01)


def test_scales_are_measured_at_every_stage() -> None:
    """
    学習の途中から効き始める式と, 途中で消える式の大きさを, 一番大きい時点で測
    ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = []
    for early, late in (("1", "1"),
                        ("1 - progress", "relu(2 * progress - 1)")):
        composition = Composition({
            "unknowns": {"x": {"shape": [4], "low": -10, "high": 10}},
            "terms": {"費用": {"formula": f"({early}) * sum(x^2)"},
                      "合計": {"formula": f"{late} * (sum(x) - 2) = 0"}}
        })
        found.append(scales_of(composition, joint_of(composition, None, 0),
                               ["合計"], {}, 0))
    assert found[0] == found[1]
    assert min(found[0].gaps["合計"], found[0].rest, found[0].slope) > 1


def test_strength_rises_only_when_stuck() -> None:
    """
    乗数が十分に動いている間は強さを上げず, 弱過ぎるときと, 乗数がほとんど動か
    ないときと, 余裕があるのに乗数が残っているときは上げることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 弱過ぎる: 一番大きく破ったときでも, 押し戻す力が乗数の 10 倍に届かない
    weak = Multiplier(torch.zeros(1), "==", 1.0)
    for _ in range(2):
        weak.update(torch.ones(1))
    assert float(weak.strength) == pytest.approx(2 * GENTLE * RAISES[0])

    # 乗数が十分に動いている: 強くしない
    moving = Multiplier(torch.zeros(1), "==", 100.0)
    moving.most.fill_(1)
    for _ in range(2):
        moving.update(torch.tensor([0.02]))
    assert float(moving.strength) == pytest.approx(200 * GENTLE)

    # 弱過ぎはしないが, 乗数がほとんど動かない: 少しだけ強くする
    stuck = Multiplier(torch.zeros(1), "==", 100.0)
    stuck.value.fill_(0.1)
    stuck.most.fill_(1)
    for _ in range(2):
        stuck.update(torch.tensor([0.002]))
    assert float(stuck.strength) == pytest.approx(200 * GENTLE * RAISES[1])

    # 範囲の中での散らばりが大きくても, 実際に破った量に対して弱い: 強くする
    tiny = Multiplier(torch.zeros(1), "==", 1e6, spread=100.0)
    tiny.value.fill_(0.1)
    for _ in range(2):
        tiny.update(torch.tensor([0.002]))
    assert float(tiny.strength) == pytest.approx(200 * GENTLE * RAISES[0])

    # 条件に余裕があるのに乗数が残っている: 早く減らすために強くする
    spare = Multiplier(torch.zeros(1), "<=", 1.0)
    spare.value.fill_(10)
    for _ in range(2):
        spare.update(torch.tensor([-1.0]))
    assert float(spare.strength) == pytest.approx(2 * GENTLE * RAISES[0])

    # 余裕があり, 乗数も残っていない: 強くしない
    free = Multiplier(torch.zeros(1), "<=", 1.0)
    for _ in range(3):
        free.update(torch.tensor([-1.0]))
    assert float(free.strength) == pytest.approx(2 * GENTLE)
