"""
小さくする式と守る条件を一緒に書いた, モデルを学習する課題で, 条件の強さを学習し
ながら決め, 結果と途中の状態に残すかのテスト
"""

import math
from pathlib import Path
from typing import Optional

import pytest
import torch
from torch import nn

from ml_found.compose import holding
from ml_found.compose.definition import Composition, joint_of, loaders_of
from ml_found.compose.parts import Joint
from test_compose import evaluation, learn, solution
from test_compose_balance import Curve, weighted
from ml_modelcontrol.formula.compute import Formula

# 重さで垂れる弦. エネルギーを小さくすると, 両端が 0 の条件の下で sin(pi x) にな
# る. 端を決めないと, エネルギーは下に限りなく小さくなる
STRING = {
    "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
    "terms": {
        "エネルギー": {"formula":
                  "mean(d(u, x)^2 / 2 - pi^2 * sin(pi * x) * u)"},
        "左": {"formula": "at(u, x=0) = 0"},
        "右": {"formula": "at(u, x=1) = 0"}
    },
    "measures": {"ずれ": {
        "formula": "norm(u - sin(pi * x)) / norm(sin(pi * x))"
    }},
    "points": 128, "steps": 20
}

# 目標の値を追うが, 1 を超えてはいけない操作. 範囲の点ごとに守る
STEERING = {
    "places": {"x": [-2, 2]}, "models": {"u": {"inputs": ["x"]}},
    "terms": {"追う": {"formula": "mean((u - 2 * x)^2)"},
              "上限": {"formula": "abs(u) <= 1"}},
    "measures": {"ずれ": {
        "formula": "sqrt(mean((u - clip(2 * x, -1, 1))^2))"
    }},
    "points": 128, "steps": 20
}

# x^2 をモデルでまねながら, まねたモデルの値が 1 を超えない, 一番大きい s を探す.
# 答えは 1
DESIGN = {
    "places": {"x": [0, 2]}, "models": {"u": {"inputs": ["x"]}},
    "unknowns": {"s": {"low": 0, "high": 2}},
    "terms": {
        "まねる": {"formula": "mean((u - x^2)^2)", "moves": ["u"]},
        "大きく": {"formula": "-s", "moves": ["s"]},
        "上限": {"formula": "at(u, x=s) <= 1", "moves": ["s"]}
    },
    "points": 128, "steps": 20
}


def held_of(
    definition: dict, networks: Optional[dict] = None,
    data: Optional[dict] = None, updates: int = 1000
) -> Joint:
    """
    定義から, 条件の強さを決める部分を用意した, 学習する前のモデルを返す関数

    Parameters
    ----------
    definition: dict
        config の compose
    networks: Optional[dict] = None
        名前ごとのモデル
    data: Optional[dict] = None
        学習用のデータ
    updates: int = 1000
        学習を通した更新の回数

    Returns
    ----------
    joint: Joint
        学習する前のモデルと求める値
    """
    composition = Composition(definition)
    joint = joint_of(composition, networks or {
        name: Curve(high=1.0) for name in definition["models"]
    }, 0)
    tensors = None if data is None else {"train": data, "valid": data}
    loaders = loaders_of(composition, tensors, 32)
    texts = holding.hold_terms(composition, joint, loaders["train"],
                               data or {}, 0, updates)
    assert joint.holds is None or any(
        f"守る条件の {'、'.join(joint.holds.names)} は、学習しながら、" in text
        for text in texts
    )

    return joint


def test_ends_are_kept_beside_goal(tmp_path: Path) -> None:
    """
    端の値を決める条件が, 小さくする式に負けずに守られる. 重み 1 の罰では, 端が
    大きく動いて別の形になる. 決め方は, ログと, 式ごとの結果の説明に残す
    """
    composer, run_dir = learn(tmp_path / "held", STRING,
                              {"u": Curve(high=1.0)}, epochs=60, settle=True)
    _, even_dir = learn(tmp_path / "even", weighted(STRING, 左=1, 右=1),
                        {"u": Curve(high=1.0)}, epochs=60, settle=True)
    found, = evaluation(run_dir, "measures")["rows"]
    worse, = evaluation(even_dir, "measures")["rows"]
    assert found["ずれ"] < 0.03 and worse["ずれ"] > 0.5

    # 最後の時点を残し, 読み方を伝える
    assert not composer.trainer_cfg.select_best
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "守る条件の 左、右 は、学習しながら" in log
    described = evaluation(run_dir, "terms")["description"]
    assert "守る条件の 左、右 は、学習しながら強さを決めました" in described
    assert "学習しながら" not in evaluation(even_dir, "terms")["description"]


def test_limit_is_kept_at_every_point(tmp_path: Path) -> None:
    """
    範囲のどの点でも守る条件が, 小さくする式に負けずに守られる
    """
    _, run_dir = learn(tmp_path / "held", STEERING, {"u": Curve(high=1.0)},
                       epochs=60, settle=True)
    _, even_dir = learn(tmp_path / "even", weighted(STEERING, 上限=1),
                        {"u": Curve(high=1.0)}, epochs=60, settle=True)
    found, = evaluation(run_dir, "measures")["rows"]
    worse, = evaluation(even_dir, "measures")["rows"]
    assert found["ずれ"] < 0.1 and worse["ずれ"] > 0.5
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert rows["上限"]["worst"] < 0.05


def test_limit_is_kept_without_model(tmp_path: Path) -> None:
    """
    モデルの無い課題でも, 範囲のどこでも守る条件が守られる. x^2 をどこでも下回ら
    ない直線のうち, 平均が一番小さいものは y = x
    """
    definition = {
        "places": {"x": [0, 1]}, "unknowns": {"a": {}, "b": {}},
        "terms": {"小さく": {"formula": "mean(a * x + b)"},
                  "上": {"formula": "a * x + b >= x^2"}},
        "points": 128, "steps": 20
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True)
    found = solution(run_dir)
    assert found["a"] == pytest.approx([1], abs=0.1)
    assert found["b"] == pytest.approx([0], abs=0.05)


def test_rate_gap_is_kept_with_data(tmp_path: Path) -> None:
    """
    範囲の点を使わず, データを小分けに渡す課題でも守られる. 2 つの組の平均の差
    を 0.1 までにして, 組で 1 だけ違う値に合わせる
    """
    group = (torch.arange(400) % 2).float()[:, None]
    data = {"組": group, "値": group + 0.1 * torch.sin(7 * group)}
    definition = {
        "models": {"f": {"inputs": ["組"]}},
        "terms": {"合う": {"formula": "mean((f(組) - 値)^2)"},
                  "公平": {"formula": "abs(mean(f(ones(1, 1))) "
                                    "- mean(f(zeros(1, 1)))) <= 0.1"}},
        "measures": {"差": {"formula": "abs(f(ones(1, 1)) - f(zeros(1, 1)))"}}
    }
    _, run_dir = learn(tmp_path, definition, {"f": Curve(high=1.0)},
                       tensors={"train": data, "valid": data}, batch_size=50,
                       epochs=100, settle=True)
    row, = evaluation(run_dir, "measures")["rows"]
    assert row["差"] == pytest.approx(0.1, abs=0.02)


def test_law_does_not_stop_fitting(tmp_path: Path) -> None:
    """
    測った温度に合わせながら, 冷め方の式も守る課題では, 条件と小さくする式が競い
    合わない. 条件は, 両方が同じ速さで縮む強さまでしか上げず, 冷める速さが求まる
    """
    times = torch.linspace(0, 5, 40)[:, None]
    noise = 0.02 * torch.sin(37 * times)
    data = {"時刻": times, "温度": torch.exp(-0.6 * times) + noise}
    definition = {
        "places": {"t": [0, 5]}, "models": {"u": {"inputs": ["t"]}},
        "unknowns": {"k": {"low": 0, "high": 5}},
        "terms": {"合う": {"formula": "mean((at(u, t=時刻) - 温度)^2)"},
                  "冷める": {"formula": "d(u, t) = -k * u"},
                  "始め": {"formula": "at(u, t=0) = 1"}},
        "points": 64, "steps": 20
    }
    composer, run_dir = learn(tmp_path, definition, {"u": Curve(high=5.0)},
                              given=data, epochs=80, settle=True)
    assert solution(run_dir)["k"] == pytest.approx([0.6], abs=0.03)
    holds = composer.model.holds
    for hold in holds.parts:
        even = hold.pace / (holds.most - holds.least)
        assert hold.strength < max(holding.RAISES) * even


def test_limit_seen_through_model_is_kept(tmp_path: Path) -> None:
    """
    モデルにまねさせ, そのモデルを使って設計を探す課題でも, 設計の側の条件が守ら
    れる. 重み 1 の罰では, 上限を大きく超えたまま終わる. まねる側は条件に引かれ
    ない
    """
    found = []
    for name, definition in (("held", DESIGN),
                             ("even", weighted(DESIGN, 上限=1))):
        composer, run_dir = learn(tmp_path / name, definition,
                                  {"u": Curve(high=2.0)}, epochs=60,
                                  settle=True)
        found += solution(run_dir)["s"]
        with torch.no_grad():
            x = torch.linspace(0, 2, 50)[:, None]
            learned = composer.model.networks["u"](x)
        assert torch.allclose(learned, x ** 2, atol=0.1)
        assert not composer.trainer_cfg.select_best
    assert found[0] == pytest.approx(1, abs=0.03) and found[1] > 1.1


def pair_of(**sizes: float) -> dict:
    """
    動かすものが別の組を並べた定義を作る関数

    Parameters
    ----------
    **sizes: float
        モデルの名前から, 小さくする式の係数

    Returns
    ----------
    definition: dict
        モデルごとに, x に近づけながら, 左端の値を 1 にする課題
    """
    terms = {}
    for name, size in sizes.items():
        terms[f"{name} 近く"] = {
            "formula": f"{size} * mean(({name} - x)^2)", "moves": [name]
        }
        terms[f"{name} 端"] = {
            "formula": f"at({name}, x=0) = 1", "moves": [name]
        }
    definition = {**STRING, "terms": terms, "measures": {}, "models": {
        name: {"inputs": ["x"]} for name in sizes
    }}

    return definition


def test_strength_follows_own_side() -> None:
    """
    動かすものが別の 2 つの組を一緒に書いても, 組の強さは, その組だけを書いたと
    きと同じように決まる
    """
    sizes = {"u": 1, "v": 1000}
    both = held_of(pair_of(**sizes)).holds
    assert both.names == ["u 端", "v 端"]

    # 小さくする式の値に, 条件とほかの組の式を入れない
    assert both.apart == [{"u 端", "v 近く", "v 端"}, {"v 端", "u 近く", "u 端"}]
    for hold, (name, size) in zip(both.parts, sizes.items()):
        alone, = held_of(pair_of(**{name: size})).holds.parts
        assert hold.strength == alone.strength and hold.pace == alone.pace

    # 設計の側の強さは, まねるモデルを学習しない課題と同じ (モデルを動かす力は入
    # れない)
    fixed = {**DESIGN, "models": {"u": {"inputs": ["x"], "frozen": True}},
             "terms": {name: {"formula": DESIGN["terms"][name]["formula"]}
                       for name in ("大きく", "上限")}}
    model = Curve(high=2.0)
    split, = held_of(DESIGN, {"u": model}).holds.parts
    alone, = held_of(fixed, {"u": model.requires_grad_(False)}).holds.parts
    assert split.strength == alone.strength and split.pace == alone.pace

    # 小さくする式が弱い正則化の組だけは, 強さを変えない
    assert held_of(pair_of(u=1e-6, v=1)).holds.names == ["v 端"]


def test_goal_is_watched_by_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    小さくする式の値の動きは, 学習しながら組ごとに記録し, その組の条件だけに渡す
    """
    spans = []
    monkeypatch.setattr(holding.Hold, "update", lambda hold, goal, span, *_:
                        spans.append(float(span)))
    composer, _ = learn(tmp_path, pair_of(u=1, v=1000),
                        {name: Curve(high=1.0) for name in "uv"}, epochs=10)
    holds = composer.model.holds
    assert spans[-2:] == (holds.most - holds.least).tolist()
    assert spans[-1] > 100 * spans[-2] > 0


@pytest.mark.parametrize("terms, sides", [
    # 設計 s がまねたモデル u を見る. 動かすものを書かない式は, 使うものを動かす
    ({"まねる": ("mean((u - x)^2)", "u"), "重さ": ("s^2", "s"),
      "上限": ("at(u, x=s) <= 1", "s")},
     {"u": ["まねる"], "s": ["重さ", "上限"]}),
    ({"まねる": ("mean((u - x)^2)", "u"), "重さ": ("s^2", None),
      "上限": ("at(u, x=s) <= 1", "s")},
     {"u": ["まねる"], "s": ["重さ", "上限"]}),
    # 順に見る 3 つの組
    ({"まねる": ("mean((u - x)^2)", "u"), "縮める": ("mean((v - u)^2)", "v"),
      "重さ": ("s^2", "s"), "上限": ("at(v, x=s) <= 1", "s")},
     {"u": ["まねる"], "v": ["縮める"], "s": ["重さ", "上限"]}),
    # 上限を守るためにまねるモデルも動かす課題は, 1 つの合計と同じ
    ({"まねる": ("mean((u - x)^2)", "u"), "重さ": ("s^2", "s"),
      "上限": ("at(u, x=s) <= 1", None)},
     {"s, u": ["まねる", "重さ", "上限"]}),
    # 互いに相手を見る組. 見る相手をたどって自分に戻る場合も含む
    ({"見分ける": ("mean(v * u)", "v"), "だます": ("-mean(v * u)", "u")}, {}),
    ({"まねる": ("mean((at(u, x=s * x) - x)^2)", "u"), "重さ": ("s^2", "s"),
      "上限": ("at(u, x=s) <= 1", "s")}, {}),
    ({"一": ("mean((u - s)^2)", "u"), "二": ("mean((v - u)^2)", "v"),
      "三": ("(s - at(v, x=0))^2", "s")}, {}),
    # 追いかけるモデル w は, 相手の u と一緒に動く
    ({"良さ": ("mean((u - v)^2)", "u"), "方策": ("-mean(w * v)", "v")}, {}),
    # 使うものの一部だけを動かす式は, 合計の勾配の向きに動かない
    ({"一": ("mean((u - s)^2)", "u"), "二": ("mean(u^2) + s^2", None)}, {})
])
def test_only_one_way_sides_are_held(terms: dict, sides: dict) -> None:
    """
    同じものを動かす式をまとめ, ほかの組と互いに使い合う組を除く
    """
    composition = Composition({
        "places": {"x": [0, 1]}, "unknowns": {"s": {"low": 0, "high": 2}},
        "models": {"u": {"inputs": ["x"]}, "v": {"inputs": ["x"]},
                   "w": {"inputs": ["x"], "follows": "u"}},
        "terms": {name: {"formula": formula} | (
            {} if moves is None else {"moves": [moves]}
        ) for name, (formula, moves) in terms.items()}
    })
    assert {", ".join(moves): names for moves, names
            in holding.lone_sides(composition)} == sides


def test_units_do_not_change_result(tmp_path: Path) -> None:
    """
    式や条件に何倍を掛けても, 同じ答えに届く
    """
    found = []
    for goal, side in ((1, 1), (1000, 0.001)):
        definition = {**STRING, "terms": {
            "エネルギー": {"formula": f"{goal} * mean(d(u, x)^2 / 2 "
                                 "- pi^2 * sin(pi * x) * u)"},
            "左": {"formula": f"{side} * at(u, x=0) = 0"},
            "右": {"formula": f"{side} * at(u, x=1) = 0"}
        }}
        _, run_dir = learn(tmp_path / f"{goal}", definition,
                           {"u": Curve(high=1.0)}, epochs=30, settle=True)
        row, = evaluation(run_dir, "measures")["rows"]
        found.append(row["ずれ"])
    assert found[1] == pytest.approx(found[0], rel=0.2)


@pytest.mark.parametrize("definition", [STRING, STEERING, DESIGN],
                         ids=["ends", "points", "sides"])
def test_resume_goes_on(
    definition: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中から再開しても, 強さ, 乗数, 見直すまでの合計が戻り, 通しで学習した場合
    と同じになる
    """
    # 全体の長さで変わる, 強くするのをやめる時点は使わない. 見直してから, 次に
    # 見直すまでの途中で止める
    monkeypatch.setattr(holding, "UNTIL", 2)
    monkeypatch.setattr(holding, "LEAST_TOTAL", 0)
    definition = {**definition, "steps": 7}
    whole, _ = learn(tmp_path / "whole", definition, {"u": Curve(high=1.0)},
                     epochs=10)
    _, run_dir = learn(tmp_path / "half", definition, {"u": Curve(high=1.0)},
                       epochs=7)
    again, _ = learn(tmp_path / "again", definition, {"u": Curve(high=1.0)},
                     epochs=10, resume_from=str(run_dir / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert wanted["holds.count"] == 70 - 60
    assert wanted["holds.parts.0.strength"] > 0
    for name, value in wanted.items():
        assert torch.equal(state[name], value), name


@pytest.mark.parametrize("first, words", [
    (weighted(STRING, 左=1, 右=1), "条件に、前の学習で使った weight (書いてい"),
    (STRING, "守る条件に書いた weight を消してください。始めから学習するときは")
], ids=["to held", "to written"])
def test_other_ways_are_not_resumed(
    first: dict, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    強さの決め方が違う学習の続きは始めず, 直し方を伝える
    """
    monkeypatch.setattr(holding, "LEAST_TOTAL", 0)
    second = STRING if first is not STRING else weighted(STRING, 左=1, 右=1)
    _, run_dir = learn(tmp_path / "half", first, {"u": Curve(high=1.0)},
                       epochs=1)
    with pytest.raises(ValueError, match="強さの決め方が違う") as caught:
        learn(tmp_path / "again", second, {"u": Curve(high=1.0)}, epochs=2,
              resume_from=str(run_dir / "last.pt"))
    assert words in str(caught.value)


@pytest.mark.parametrize("change", [
    # 小さくする式の無い課題 (条件どうしの重みは balance.py が決める)
    {"terms": {name: STRING["terms"][name] for name in ("左", "右")}},
    # 1 と書いた重みも, 書いたとおりに使う
    {"terms": weighted(STRING, 左=1, 右=1)["terms"]},
    # 互いに相手の動かすものを使い, 競い合う課題
    {"models": {"u": {"inputs": ["x"]}, "v": {"inputs": ["x"]}}, "terms": {
        "見分ける": {"formula": "mean(v * (u - sin(pi * x)) + v^2)",
                 "moves": ["v"]},
        "端": {"formula": "at(v, x=0) = 0", "moves": ["v"]},
        "だます": {"formula": "-mean(v * u)", "moves": ["u"]}
    }},
    # stop で, 式ごとに別のものを良くする課題
    {"terms": {**STRING["terms"], "競う": {"formula": "mean(stop(u) * u)"}}},
    # 始めの値の違う組を同時に解く課題
    {"starts": 2, "models": {}, "unknowns": {"a": {}},
     "terms": {"小さく": {"formula": "mean(a * x)"},
               "上": {"formula": "a * x >= x^2"}}},
    # 値を試しながら探す課題
    {"search": True, "models": {}, "unknowns": {"a": {}},
     "terms": {"小さく": {"formula": "mean(a * x)"},
               "上": {"formula": "a * x >= x^2"}}}
], ids=["no goal", "written", "rivals", "stop", "starts", "search"])
def test_other_problems_are_unchanged(change: dict) -> None:
    """
    対象でない課題では, 強さを決める部分を用意しない
    """
    assert held_of(STRING).holds.names == ["左", "右"]
    assert held_of({**STRING, **change}).holds is None


def test_light_goal_does_not_need_stronger_conditions(tmp_path: Path) -> None:
    """
    とても弱い正則化を足した課題では, 重み 1 のままでも条件が勝つので, 強さを決
    める部分を用意せず, そのことをログに残す. 測った値から係数を求める課題に,
    弱い正則化を足しても, 係数が求まる
    """
    times = torch.linspace(0, 5, 40)[:, None]
    definition = {
        "places": {"t": [0, 5]}, "models": {"u": {"inputs": ["t"]}},
        "unknowns": {"k": {"low": 0, "high": 5}},
        "terms": {"弱く": {"formula": "1e-6 * mean(u^2)"},
                  "合う": {"formula": "at(u, t=時刻) = 温度"},
                  "冷める": {"formula": "d(u, t) = -k * u"}},
        "points": 64, "steps": 20
    }
    composer, run_dir = learn(
        tmp_path, definition, {"u": Curve(high=5.0)}, epochs=60, settle=True,
        given={"時刻": times, "温度": torch.exp(-0.6 * times)}
    )
    assert composer.model.holds is None
    assert solution(run_dir)["k"] == pytest.approx([0.6], abs=0.03)
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "合う、冷める は、小さくする式よりずっと強く効くので" in log


def test_only_light_goal_leaves_strength() -> None:
    """
    強さを変えないのは, 小さな係数を自分で書き, 重み 1 の条件がずっと強く効く課
    題だけ. 条件の値の単位が大きいだけの課題や, 係数が小さくても条件と競う課題,
    測った値に合わせる式のある課題では, 強さを決める
    """
    goal = STRING["terms"]["エネルギー"]["formula"]
    ends = {"左": {"formula": "at(u, x=0) = 0"},
            "右": {"formula": "at(u, x=1) = 0"}}
    wide = {name: {"formula": f"1000 * {row['formula'][:-4]} = 0"}
            for name, row in ends.items()}
    for terms, held in (
        ({"小さく": {"formula": f"1e-6 * {goal}"}, **ends}, False),
        ({"小さく": {"formula": goal, "weight": 1e-6}, **ends}, False),
        ({"小さく": {"formula": f"弱さ * {goal}"}, **ends}, False),
        ({"小さく": {"formula": goal}, **wide}, True),
        ({"小さく": {"formula": f"0.01 * {goal}"}, **ends}, True),
        ({"小さく": {"formula": f"1e-6 * {goal}"}, "別": {
            "formula": "1e-3 * mean(u) + mean(u^2)"
        }, **ends}, True)
    ):
        joint = held_of({**STRING, "terms": terms,
                         "constants": {"弱さ": 1e-6}})
        assert (joint.holds is not None) == held, terms
    x = torch.linspace(0, 1, 40)[:, None]
    joint = held_of({
        "models": {"m": {"inputs": ["x"]}},
        "terms": {"弱く": {"formula": "1e-6 * mean(m(x)^2)"},
                  "合う": {"formula": "m(x) = y"},
                  "平均": {"formula": "1000 * mean(m(x)) <= 1000"}}
    }, {"m": Curve(high=1.0)}, {"x": x, "y": 1 + x})
    assert joint.holds.names == ["平均"]


@pytest.mark.parametrize("formula, size", [
    ("mean(u^2)", 1), ("1e-6 * mean(u^2)", 1e-6),
    ("-0.5 * mean(u^2) / 2", 0.25), ("mean(u^2) * 0.001 * 2", 0.002),
    ("10^-4 * mean(u^2)", 1e-4), ("mean(u^2) / 1000", 1e-3),
    ("0.1 * mean(u) + 1e-6 * mean(u^2)", 0.1), ("1e-6 * mean(u^2) + 5", 1e-6),
    # 名前を付けた係数と, 途中の量に分けた式
    ("弱さ * mean(u^2)", 1e-4), ("弱さ^2 * mean(u^2)", 1e-8),
    ("mean(u^2) / 強さ", 1e-3), ("曲がり", 1e-4), ("弱さ * 半分", 5e-5),
    ("重み[0] * mean(u^2)", 0.01), ("mean(重み * u)", 0.02),
    # 平均や合計や微分の中の係数
    ("mean(1e-6 * u)", 1e-6), ("mean((0.01 * u)^2)", 1e-4),
    ("sum(1e-6 * abs(u))", 1e-6), ("var(0.1 * u)", 0.01),
    ("mean(d(弱さ * u, x)^2)", 1e-8), ("max(1e-6 * mean(u), mean(u^2))", 1),
    # 式の全体には掛からない数と, 学習で変わる値を掛けた式
    ("mean(sin(1e-6 * u))", 1), ("mean(u^2) * mean(u)", 1),
    ("progress * mean(u^2)", 1), ("mean(1e-6 * x * u)", 1e-6)
])
def test_coefficient_is_read(formula: str, size: float) -> None:
    """
    式の全体に掛かる数を読む. 同じ計算の式なら, 数に名前を付けても, 途中の量に分
    けても, 平均や微分の中に書いても, 同じ大きさになる
    """
    composition = Composition({
        **STRING, "constants": {"弱さ": 1e-4, "強さ": 1000, "重み": [0.01, 0.02]},
        "values": {"曲がり": "弱さ * mean(d(u, x)^2)", "半分": "mean(u^2) / 2"},
        "terms": {"小さく": {"formula": "弱さ * mean(u^2) * 強さ * 重み[0]"}}
    })
    joint = joint_of(composition, {"u": Curve(high=1.0)}, 0)
    loaders = loaders_of(composition, None, 32)
    scope = composition.scope(joint, composition.prepared(
        joint, next(iter(loaders["train"]))
    ))
    tree = Formula(formula, ("u",)).tree
    found = holding.coefficient_of(tree, composition, scope)
    assert found == pytest.approx(size)


def test_written_condition_keeps_its_weight() -> None:
    """
    重みを書いた条件だけを除き, 残りの条件の強さを決める
    """
    assert held_of(weighted(STRING, 左=3)).holds.names == ["右"]


def test_short_learning_keeps_weight(tmp_path: Path) -> None:
    """
    強さを見直す回数が足りない短い学習では, 重み 1 のまま学習し, そのことをログに
    残す
    """
    assert held_of(STRING, updates=holding.LEAST_TOTAL).holds is not None
    assert held_of(STRING, updates=holding.LEAST_TOTAL - 1).holds is None
    composer, run_dir = learn(tmp_path, STRING, {"u": Curve(high=1.0)},
                              epochs=9)
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "更新が全部で 180 回しか無く" in log
    assert "左、右 は重み 1 のまま学習します" in log
    assert composer.model.holds is None and composer.trainer_cfg.select_best


@pytest.mark.parametrize("added", [0, 100])
def test_limit_of_each_row_is_kept(tmp_path: Path, added: float) -> None:
    """
    データの件ごとの不等式が守られる. 小さくする式に決まった数を足しても変わらな
    い. 作る量は, 必要な量をどの件でも下回らない中で一番小さくなる
    """
    x = torch.linspace(0, 1, 200)[:, None]
    data = {"x": x, "必要": 0.5 + x}
    definition = {
        "models": {"m": {"inputs": ["x"]}},
        "terms": {"費用": {"formula": f"mean(m(x)) + {added}"},
                  "足りる": {"formula": "m(x) >= 必要"}},
        "measures": {"足りない": {"formula": "mean(relu(必要 - m(x)))"},
                     "余り": {"formula": "mean(relu(m(x) - 必要))"}}
    }
    _, run_dir = learn(tmp_path, definition, {"m": Curve(high=1.0)},
                       tensors={"train": data, "valid": data}, batch_size=50,
                       epochs=150, settle=True)
    row, = evaluation(run_dir, "measures")["rows"]
    assert row["足りない"] < 0.05 and row["余り"] < 0.05


def test_limit_is_kept_beside_measured_values(tmp_path: Path) -> None:
    """
    測った値に合わせる = の式も, 条件と競い合う式として数える. 数えないと, 平均の
    上限を大きく超えたまま止まる. 強くしないことは, 名前を挙げてログに残す
    """
    x = torch.linspace(0, 1, 200)[:, None]
    data = {"x": x, "y": 1 + x}
    definition = {
        "models": {"m": {"inputs": ["x"]}},
        "terms": {"小さく": {"formula": "0.0001 * mean(m(x)^2)"},
                  "合わせる": {"formula": "m(x) = y"},
                  "平均": {"formula": "mean(m(x)) <= 1"}},
        "measures": {"平均の値": {"formula": "mean(m(x))"}}
    }
    composer, run_dir = learn(tmp_path, definition, {"m": Curve(high=1.0)},
                              tensors={"train": data, "valid": data},
                              batch_size=50, epochs=150, settle=True)
    assert composer.model.holds.names == ["平均"]
    row, = evaluation(run_dir, "measures")["rows"]
    assert row["平均の値"] == pytest.approx(1, abs=0.05)
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "合わせる は、1 件ごとにデータと等しくする式なので" in log


def test_kinds_of_conditions() -> None:
    """
    値の数がいつも同じ条件は要素ごと, 範囲の点ごとの条件は座標の関数の乗数を持
    つ. データの件ごとの不等式は強さだけで守り, 件ごとにデータと等しくする式は,
    測った値に合わせる式なので変えない
    """
    joint = held_of({
        "places": {"x": [0, 1], "y": {"low": -1, "high": 2, "size": 2}},
        "models": {"u": {"inputs": ["x"]}},
        "terms": {
            "小さく": {"formula": "mean(u^2)"},
            "端": {"formula": "u(0) = 1"},
            "平均": {"formula": "mean(u(入), dim=0) >= 0.5"},
            "点": {"formula": "u = 2 * x"},
            "二つ": {"formula": "u(x) * y <= 3"},
            "件": {"formula": "u(入) <= 出"},
            "測定": {"formula": "u(入) = 出"},
            "乱数": {"formula": "u(uniform(8, 1)) >= 0"},
            "乱数の平均": {"formula": "mean(u(uniform(8, 1))) >= 0"}
        }, "points": 16
    }, data={"入": torch.rand(40, 1), "出": torch.rand(40, 1)})
    kinds = {name: "要素" if hold.single else (
        "強さ" if hold.waves is None else hold.waves.names
    ) for name, hold in zip(joint.holds.names, joint.holds.parts)}
    assert kinds == {
        "端": "要素", "平均": "要素", "点": ["x"], "二つ": ["x", "y"],
        "件": "強さ", "乱数": "強さ", "乱数の平均": "要素"
    }
    shapes = [tuple(hold.value.shape) for hold in joint.holds.parts
              if hasattr(hold, "value")]
    assert shapes == [(1, 1), (1,), (32, 1), (32, 2), ()]


def test_measuring_changes_nothing() -> None:
    """
    始めの強さを測っても, 学習で引く乱数とモデルの状態は変わらない
    """
    network = nn.Sequential(nn.Linear(1, 4), nn.BatchNorm1d(4),
                            nn.Linear(4, 1))
    before = {name: value.clone()
              for name, value in network.state_dict().items()}
    torch.manual_seed(3)
    wanted = torch.rand(4)
    torch.manual_seed(3)
    joint = held_of(STEERING, {"u": network})
    assert joint.holds is not None and torch.equal(torch.rand(4), wanted)
    for name, value in network.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_start_is_ratio_of_pulls() -> None:
    """
    始めの強さは, 比べる値の大きさだけ破ったときの力が, 小さくする式の力の決め
    た割合になる強さ. 直線 u = w x + b では手で計算できる
    """
    line = nn.Linear(1, 1)
    with torch.no_grad():
        line.weight.fill_(2)
        line.bias.fill_(1)
    joint = held_of({
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "terms": {"小さく": {"formula": "3 * u(0)[0, 0]"},
                  "端": {"formula": "u(2) = -3"},
                  "無し": {"formula": "0 * u(0) = 0"}}, "points": 8
    }, {"u": line})
    # 小さくする式の勾配は 3. 条件は, 左の 5 と右の 3 の大きさの合計が 8, 勾配
    # のノルムが (2, 1) の長さ
    held, plain = joint.holds.parts
    assert float(held.strength) == pytest.approx(
        holding.START * 3 / (8 * 5 ** 0.5)
    )
    assert float(plain.strength) == holding.PLAIN

    # 小さくする式の動いた幅で割ると, 勾配 3 で縮む速さと同じになる強さ
    assert float(held.pace) == pytest.approx(3 ** 2 / (2 * 5))
    assert math.isinf(plain.pace)

    # 条件に書いた決まった値の大きさ. 0 なら, 大きさとは比べない
    assert float(held.size) == pytest.approx(3) and math.isinf(plain.size)


@pytest.mark.parametrize("formula, size", [
    ("u(2) >= 下限", 60), ("下限 <= u(2)", 60),
    # 片方に寄せて書いても, 決まった値を見つける
    ("下限 - u(2) <= 0", 60), ("0 <= u(2) - 下限", 60), ("足りない <= 0", 60),
    ("-(u(2) - 下限) <= 0", 60), ("下限 - u(2) + 0.5 <= 0", 60),
    # 左か右の全体が決まった値なら, 足し引きした値とは比べない
    ("u(2) - 下限 <= 5", 5),
    # 決まった値が無いか, 掛けた値しか無い
    ("u(2) = u(1)", math.inf), ("下限 * u(2) = 0", math.inf)
])
def test_written_size_is_found(formula: str, size: float) -> None:
    """
    条件に書いた決まった値の大きさを, どちらの側にどう書いても同じに読む
    """
    composition = Composition({
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "constants": {"下限": 60}, "values": {"足りない": "下限 - u(2)"},
        "terms": {"小さく": {"formula": "mean(u^2)"},
                  "守る": {"formula": formula}}, "points": 8
    })
    joint = joint_of(composition, {"u": nn.Linear(1, 1)}, 0)
    loaders = loaders_of(composition, None, 8)
    scope = composition.scope(joint, composition.prepared(
        joint, next(iter(loaders["train"]))
    ))
    found = holding.fixed_size(
        composition.terms["守る"].formula, composition, scope
    )
    assert found == pytest.approx(size)


def test_even_pace_needs_slopes() -> None:
    """
    どちらかの勾配が 0 なら, 縮む速さを比べられないので, 上限を付けない
    """
    assert holding.even_pace(2.0, 1.0) == 2.0
    for force, pull in ((0.0, 1.0), (2.0, 0.0), (0.0, 0.0)):
        assert math.isinf(holding.even_pace(force, pull))


def rounds_of(
    gaps: list[float], late: bool = False, goal: float = 1e-6,
    pace: float = math.inf, rival: bool = True, size: float = math.inf
) -> list[float]:
    """
    1 つの数の条件を, 見直しごとに決めた量だけ破ったときの, 強さの動きを返す関数

    Parameters
    ----------
    gaps: list[float]
        見直しごとの, 左と右の差
    late: bool = False
        強くするのをやめる時点を過ぎたか
    goal: float = 1e-6
        小さくする式の値の大きさと, 動いた幅
    pace: float = math.inf
        小さくする式の動いた幅で割ると, 同じ速さで縮む強さになる値
    rival: bool = True
        条件と小さくする式が競い合っているか
    size: float = math.inf
        左と右の値の大きさ

    Returns
    ----------
    strengths: list[float]
        見直しごとの, 直した後の強さ
    """
    hold = holding.Hold(torch.zeros(()), "==", 1.0, True, pace=pace,
                        size=size)
    strengths = []
    for gap in gaps:
        hold({}, torch.tensor(gap))
        hold.update(torch.tensor(goal), torch.tensor(goal), late,
                    torch.tensor(rival))
        strengths.append(float(hold.strength))

    return strengths


def test_strength_follows_broken_amount() -> None:
    """
    大きく破ったまま減らない間は速く上げ, 減っている間と, 守れた後は上げない. 初
    めの見直しでは, 減り方が分からないので上げない
    """
    fast, slow = holding.RAISES
    assert rounds_of([1.0, 1.0, 1.0]) == [1.0, fast, fast ** 2]
    # 半分より減っていれば待ち, 減り方が遅くなれば上げる
    assert rounds_of([1.0, 1.0, 0.4, 0.3]) == [1.0, fast, fast, fast * slow]
    assert rounds_of([1.0, 1.0, 0.01, 0.01], goal=1.0) == [1.0, *[fast] * 3]
    # 一番大きく破ったときより十分に減っていても, 足される値が大きければ上げる
    assert rounds_of([1.0, 1.0, 0.01, 0.01])[-1] == fast * slow
    # 競い合わない間は, 同じ速さで縮む強さ (5) を超えたら上げない. 破った量が全く
    # 減っていなければ, 超えていても上げる
    free = [1.0, 0.8, 0.8, 0.8, 0.8]
    assert rounds_of(free, pace=5e-6, rival=False) == [
        1.0, fast, *[fast ** 2] * 3
    ]
    assert rounds_of(free, pace=5e-6) == [fast ** turn for turn in range(5)]
    assert rounds_of([1.0] * 4, pace=5e-6, rival=False)[-1] == fast ** 3
    # 終わりの方と, 小さくする式に比べて足される値が小さいときは上げない
    assert rounds_of([1.0, 1.0], late=True) == [1.0, 1.0]
    assert rounds_of([1.0, 1.0], goal=1e6) == [1.0, 1.0]
    # 足される値が小さくても, 左と右の値の大きさに比べて大きく破っていれば上げる
    assert rounds_of([1.0, 1.0], goal=1e6, size=50) == [1.0, fast]
    assert rounds_of([1.0, 1.0], goal=1e6, size=200) == [1.0, 1.0]
    # 一番大きく破ったときより十分に減っていても, 同じように上げる
    left = [1.0, 0.01, 0.01, 0.01]
    assert rounds_of(left, goal=1e6, size=0.5)[-1] > 1
    assert rounds_of(left, goal=1e6)[-1] == 1


@pytest.mark.parametrize("added", [0, 1000, -1000])
def test_fixed_part_of_goal_does_not_matter(added: float) -> None:
    """
    小さくする式に決まった数を足しても, 値が負になっても, 強さの動きは同じ
    """
    hold = holding.Hold(torch.zeros(()), "==", 1.0, True, pace=50.0)
    holds, strengths = holding.Holds([({"端": hold}, ())]), []
    for turn in range(1, 6):
        for _ in range(holding.LEAST_STEPS):
            holds.record(torch.tensor([10.0 / turn + added]))
            holds.pressures({})["端"](torch.tensor(0.8))
        holds.update(turn * holding.LEAST_STEPS, 1000)
        strengths.append(float(hold.strength))
    assert strengths == [1.0, 3.0, 9.0, 27.0, 81.0]


def test_start_is_not_replaced(tmp_path: Path) -> None:
    """
    引き直す乱数を使う条件の強さを学習しながら決める課題では, 無作為に試した中
    で最も良い解から始めない. その解は, 条件を余裕を持って守る所に偏る
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"x": {"low": 0, "high": 10}},
        "terms": {"小さく": {"formula": "(x - 9)^2"}, "上限": {
            "formula": "mean(x + 0.1 * normal(50)) <= 4"
        }}, "steps": holding.LEAST_TOTAL
    }, epochs=1, rate=1e-6)
    assert composer.model.holds.names == ["上限"]
    assert "解から始めます" not in (
        run_dir / "train.log"
    ).read_text(encoding="utf-8")


def test_waves_follow_smooth_pull() -> None:
    """
    範囲の点ごとの条件の乗数は, 1 回ごとに違う点で計算しても, 座標の滑らかな関
    数に落ち着く. <= の条件では負にならない
    """
    waves = holding.Waves({"x": {"low": 1, "high": 3, "size": 1}})
    hold = holding.Hold(torch.zeros(256, 1), "==", 1.0, False, waves)
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        x = 1 + 2 * torch.rand(256, 1, generator=generator)
        hold({"x": x}, torch.sin(3 * x))
    hold.update(torch.tensor(0.0), torch.tensor(0.0), True,
                torch.tensor(True))
    x = torch.linspace(1.1, 2.9, 50)[:, None]
    pull = waves({"x": x}) @ hold.value
    assert (pull - torch.sin(3 * x)).abs().max() < 0.05

    # 満たしている所を引く値は足さない
    limit = holding.Hold(torch.zeros(256, 1), "<=", 1.0, False, waves)
    limit.value[0] = -1
    assert float(limit({"x": x}, torch.full((50, 1), -5.0))) == 0


def test_waves_start_from_gentle_ones() -> None:
    """
    足し合わせる余弦は, 緩やかな波から順に, 決めた数だけ並べる
    """
    assert holding.gentle_waves(2)[:6] == [
        [0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]
    ]
    assert len(holding.gentle_waves(1)) == holding.WAVES
    waves = holding.Waves({"x": {"low": 0, "high": 1, "size": 2},
                           "t": {"low": 0, "high": 2, "size": 1}})
    assert waves.turns.shape == (holding.WAVES, 3)
    totals = waves.turns.sum(1)
    assert totals[0] == 0 and bool((totals[1:] >= totals[:-1]).all())


def test_complex_conditions_are_kept(tmp_path: Path) -> None:
    """
    値が複素数の条件も, 端の値と範囲の点ごとのどちらでも守れる
    """
    definition = {
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "values": {"波": "complex(u[:, :1], u[:, 1:])"},
        "terms": {"小さく": {"formula": "mean(abs(波)^2)"},
                  "形": {"formula": "波 = exp(2j * x)"},
                  "端": {"formula": "at(波, x=0) = 1"}},
        "points": 64, "steps": 20
    }
    _, run_dir = learn(tmp_path, definition,
                       {"u": Curve(high=1.0, outputs=2)}, epochs=40,
                       settle=True)
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert rows["形"]["worst"] < 0.05 and rows["端"]["worst"] < 0.05
