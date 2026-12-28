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


def held_of(
    definition: dict, networks: Optional[dict] = None,
    data: Optional[dict] = None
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

    Returns
    ----------
    joint: Joint
        学習する前のモデルと求める値
    """
    composition = Composition(definition)
    joint = joint_of(composition, networks or {"u": Curve(high=1.0)}, 0)
    tensors = None if data is None else {"train": data, "valid": data}
    loaders = loaders_of(composition, tensors, 32)
    names = holding.hold_terms(composition, joint, loaders["train"],
                               data or {}, 0)
    assert names == ([] if joint.holds is None else joint.holds.names)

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
    assert "守る条件の 左、右 は、学習しながら強さを上げて" in described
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
    for hold in composer.model.holds.parts:
        assert hold.strength < max(holding.RAISES) * hold.even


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


@pytest.mark.parametrize("definition", [STRING, STEERING],
                         ids=["ends", "points"])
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
    (weighted(STRING, 左=1, 右=1), "続きから学習できません。trainer.resume_"),
    (STRING, "守る条件に書いた weight を消すか、trainer.resume_from を外して")
], ids=["to held", "to written"])
def test_other_ways_are_not_resumed(
    first: dict, words: str, tmp_path: Path
) -> None:
    """
    強さの決め方が違う学習の続きは始めず, 直し方を伝える
    """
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
    # 式ごとに動かすものを分けた課題
    {"terms": {**STRING["terms"],
               "競う": {"formula": "-mean(u^2)", "moves": ["u"]}}},
    # stop で, 式ごとに別のものを良くする課題
    {"terms": {**STRING["terms"], "競う": {"formula": "mean(stop(u) * u)"}}}
], ids=["no goal", "written", "moves", "stop"])
def test_other_problems_are_unchanged(change: dict) -> None:
    """
    対象でない課題では, 強さを決める部分を用意しない
    """
    assert held_of(STRING).holds.names == ["左", "右"]
    assert held_of({**STRING, **change}).holds is None


def test_written_condition_keeps_its_weight() -> None:
    """
    重みを書いた条件だけを除き, 残りの条件の強さを決める
    """
    assert held_of(weighted(STRING, 左=3)).holds.names == ["右"]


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

    # 競い合わないときの上限は, 小さくする式の値 3 が, 勾配 3 で縮む速さと同じ
    # になる強さ
    assert float(held.even) == pytest.approx(3 ** 2 / (2 * 3 * 5))
    assert math.isinf(plain.even)


def test_even_strength_needs_positive_goal() -> None:
    """
    値が 0 以下の式は, ずれの大きさを表さないので, 上限を付けない
    """
    assert holding.even_strength(2.0, 1.0, 4.0) == 0.5
    for goal in (0.0, -3.0, math.nan):
        assert math.isinf(holding.even_strength(2.0, 1.0, goal))
    assert math.isinf(holding.even_strength(0.0, 1.0, 4.0))


def rounds_of(
    gaps: list[float], late: bool = False, goal: float = 1e-6,
    even: float = math.inf, rival: bool = True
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
        小さくする式の値の大きさ
    even: float = math.inf
        小さくする式と同じ速さで縮む強さ
    rival: bool = True
        条件と小さくする式が競い合っているか

    Returns
    ----------
    strengths: list[float]
        見直しごとの, 直した後の強さ
    """
    hold = holding.Hold(torch.zeros(()), "==", 1.0, True, even=even)
    strengths = []
    for gap in gaps:
        hold({}, torch.tensor(gap))
        hold.update(torch.tensor(goal), late, rival)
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
    # 競い合わない間は, 同じ速さで縮む強さを超えたら上げない
    free = [1.0, 1.0, 1.0, 1.0]
    assert rounds_of(free, even=5.0, rival=False) == [1.0, fast, *[9.0] * 2]
    assert rounds_of(free, even=5.0) == [1.0, fast, 9.0, 27.0]
    # 終わりの方と, 小さくする式に比べて足される値が小さいときは上げない
    assert rounds_of([1.0, 1.0], late=True) == [1.0, 1.0]
    assert rounds_of([1.0, 1.0], goal=1e6) == [1.0, 1.0]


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
    hold.update(torch.tensor(0.0), True)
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
