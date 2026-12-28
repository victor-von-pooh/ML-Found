"""
範囲から点を引いてモデルを学習する課題で, 満たす式ごとの重みを学習の前に決め,
結果と途中の状態に残すかのテスト
"""

import copy
import csv
import math
from pathlib import Path
from typing import Optional

from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from ml_found.compose import balance
from ml_found.compose.composer import weights_text
from ml_found.compose.definition import Composition, joint_of, loaders_of
from ml_found.compose.parts import Joint
from ml_found.training.callbacks import load_checkpoint
from test_compose import evaluation, learn

# 0 秒から 100 秒まで冷める物の温度. 時刻の範囲が広く, 微分の値が小さいので, 重
# みが同じだと, 始めの温度だけが合って冷め方が合わない
COOLING = {
    "places": {"t": [0, 100]}, "models": {"u": {"inputs": ["t"]}},
    "terms": {"冷める": {"formula": "d(u, t) = -0.02 * u"},
              "始め": {"formula": "at(u, t=0) = 1"}},
    "measures": {"ずれ": {
        "formula": "norm(u - exp(-0.02 * t)) / norm(exp(-0.02 * t))"
    }},
    "points": 64, "steps": 20
}


class Curve(nn.Module):
    def __init__(self, high: float = 100.0, outputs: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Curve, self).__init__()

        # 入力の範囲と, 重みがいつも同じ小さなモデルを用意
        self.high = high
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.layers = nn.Sequential(
                nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(),
                nn.Linear(16, outputs)
            )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        入力を -1 から 1 に直して計算する関数

        Parameters
        ----------
        values: torch.Tensor
            入力

        Returns
        ----------
        outputs: torch.Tensor
            出力
        """
        outputs = self.layers(2 * values / self.high - 1)

        return outputs


def weighted(definition: dict, **weights: float) -> dict:
    """
    式に重みを書いた定義を返す関数

    Parameters
    ----------
    definition: dict
        config の compose
    weights: float
        式の名前から重み

    Returns
    ----------
    changed: dict
        重みを書いた定義
    """
    changed = copy.deepcopy(definition)
    for name, weight in weights.items():
        changed["terms"][name]["weight"] = weight

    return changed


def names_of(
    definition: dict, networks: Optional[dict] = None
) -> list[str]:
    """
    定義から, 重みを自動で決める式の名前を返す関数

    Parameters
    ----------
    definition: dict
        config の compose
    networks: Optional[dict] = None
        名前ごとのモデル

    Returns
    ----------
    names: list[str]
        名前
    """
    composition = Composition(definition)
    names = balance.balanced_terms(
        composition, joint_of(composition, networks, 0)
    )

    return names


def saved_extra(run_dir: Path) -> dict:
    """
    途中の状態のうち, 式の課題で足した部分を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    extra: dict
        足した部分
    """
    state = load_checkpoint(str(run_dir / "last.pt"), torch.device("cpu"))
    extra = state["extra"]

    return extra


def test_slow_condition_is_learned(tmp_path: Path) -> None:
    """
    縮む速さが条件ごとに大きく違う課題が, 重みを書かなくても解ける. 決めた重み
    と loss の読み方は, ログと, 式ごとの結果の説明に残す
    """
    composer, run_dir = learn(tmp_path / "auto", COOLING, {"u": Curve()},
                              epochs=30, settle=True)
    even, even_dir = learn(tmp_path / "even",
                           weighted(COOLING, 冷める=1, 始め=1),
                           {"u": Curve()}, epochs=30, settle=True)
    found, = evaluation(run_dir, "measures")["rows"]
    worse, = evaluation(even_dir, "measures")["rows"]
    assert found["ずれ"] < 0.02 and worse["ずれ"] > 0.2

    # 決めた重みを, 学習のログと結果の説明に残す
    weights = {name: term.weight
               for name, term in composer.composition.terms.items()}
    assert weights["始め"] == 1 and weights["冷める"] > 100
    told = f"冷める {weights['冷める']:.10g}、始め 1"
    assert told in (run_dir / "train.log").read_text(encoding="utf-8")
    described = evaluation(run_dir, "terms")["description"]
    assert f"条件ごとの重みは自動で決めました ({told})" in described
    for name in ("terms", "measures"):
        assert "自動で決めました" not in evaluation(even_dir, name)[
            "description"
        ]
    assert even.balanced == []

    # 記録する loss は, 決めた重みを掛けた合計
    with open(run_dir / "history.csv", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    total = sum(weights[name] * float(row[f"train/{name}"])
                for name in weights)
    assert float(row["train/loss"]) == pytest.approx(total, rel=1e-3)


def test_seconds_and_volts_are_learned(tmp_path: Path) -> None:
    """
    100 万分の 5 秒で放電する電圧を, 秒のまま書いても解ける. 縮む速さの比は
    1,000 億倍を超えるので, 重みの比が崩れると, 重み 1 と同じように解けない
    """
    composer, run_dir = learn(tmp_path, {
        **COOLING, "places": {"t": [0, 5e-6]}, "terms": {
            "放電": {"formula": "d(u, t) = -u / 1e-6"},
            "始め": {"formula": "at(u, t=0) = 1"}
        }, "measures": {"ずれ": {
            "formula": "norm(u - exp(-t / 1e-6)) / norm(exp(-t / 1e-6))"
        }}
    }, {"u": Curve(high=5e-6)}, epochs=30, settle=True)
    weights = [composer.composition.terms[name].weight
               for name in ("放電", "始め")]
    assert weights[1] == balance.WEIGHT_LIMIT
    assert weights[1] / weights[0] > 1e11
    found, = evaluation(run_dir, "measures")["rows"]
    assert found["ずれ"] < 0.02


def test_written_weights_give_same_result(tmp_path: Path) -> None:
    """
    ログに残した重みを config に書くと, 1 ビットも同じ学習になる (測るときに引
    いた点で, 学習で引く点が変わらない)
    """
    auto, _ = learn(tmp_path / "auto", COOLING, {"u": Curve()}, epochs=3)
    weights = {name: auto.composition.terms[name].weight
               for name in auto.balanced}
    assert list(weights) == ["冷める", "始め"]
    written, _ = learn(tmp_path / "written", weighted(COOLING, **weights),
                       {"u": Curve()}, epochs=3)
    assert written.balanced == []
    state = written.model.state_dict()
    for name, value in auto.model.state_dict().items():
        assert torch.equal(state[name], value), name


def test_resume_uses_saved_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中から再開したときは, 測り直さずに再開元の重みを使い, 通しで学習した場合
    と同じになる
    """
    whole, _ = learn(tmp_path / "whole", COOLING, {"u": Curve()}, epochs=4)
    half, run_dir = learn(tmp_path / "half", COOLING, {"u": Curve()},
                          epochs=2)
    monkeypatch.setattr(balance, "shrink_speeds", None)
    again, again_dir = learn(tmp_path / "again", COOLING, {"u": Curve()},
                             epochs=4, resume_from=str(run_dir / "last.pt"))
    state = again.model.state_dict()
    for name, value in whole.model.state_dict().items():
        assert torch.equal(state[name], value), name
    log = (again_dir / "train.log").read_text(encoding="utf-8")
    assert "測り直さずに再開元の値を使います: 冷める" in log
    told = evaluation(again_dir, "terms")["description"]
    assert f"冷める {half.composition.terms['冷める'].weight:.10g}" in told


def test_older_runs_go_on_with_one(tmp_path: Path) -> None:
    """
    重みを自動で決めていなかった保存からは, 重み 1 のまま続ける
    """
    plain = weighted(COOLING, 冷める=1, 始め=1)
    whole, _ = learn(tmp_path / "whole", plain, {"u": Curve()}, epochs=4)
    _, run_dir = learn(tmp_path / "half", plain, {"u": Curve()}, epochs=2)
    assert "weights" not in saved_extra(run_dir)
    again, again_dir = learn(tmp_path / "again", COOLING, {"u": Curve()},
                             epochs=4, resume_from=str(run_dir / "last.pt"))
    state = again.model.state_dict()
    for name, value in whole.model.state_dict().items():
        assert torch.equal(state[name], value), name
    log = (again_dir / "train.log").read_text(encoding="utf-8")
    assert "重み 1 のまま続けます" in log
    assert saved_extra(again_dir)["weights"] == {"冷める": 1.0, "始め": 1.0}


@pytest.mark.parametrize("change", [
    # 等しくする式が 1 つだけ (大小を比べる式は数えない)
    {"terms": {"始め": {"formula": "at(u, t=0) = 1"},
               "正": {"formula": "u >= 0"}}},
    # 重みを書いた式がある (1 と書いたものも, 式の前に書いたものも)
    {"terms": {**COOLING["terms"],
               "始め": {"formula": "at(u, t=0) = 1", "weight": 1}}},
    {"terms": {**COOLING["terms"],
               "始め": {"formula": "10 * (at(u, t=0) = 1)"}}},
    # 式ごとに動かすものを分けた課題
    {"terms": {**COOLING["terms"],
               "競う": {"formula": "-mean(u^2)", "moves": ["u"]}}},
    # モデルを固定した課題
    {"models": {"u": {"inputs": ["t"], "frozen": True}},
     "unknowns": {"k": {}}},
], ids=["one", "written", "prefixed", "moves", "frozen"])
def test_other_problems_are_unchanged(change: dict) -> None:
    """
    対象でない課題では, 重みを決めない
    """
    assert names_of(COOLING, {"u": Curve()}) == ["冷める", "始め"]
    assert names_of({**COOLING, **change}, {"u": Curve()}) == []


def test_conditions_with_multipliers_are_unchanged(tmp_path: Path) -> None:
    """
    求める値だけの条件が混ざり, 条件ごとの乗数を使う課題では, 重みを決めない
    """
    composer, _ = learn(tmp_path, {
        **COOLING, "unknowns": {"k": {"low": 0, "high": 0.1}},
        "terms": {"冷める": {"formula": "d(u, t) = -k * u"},
                  "始め": {"formula": "at(u, t=0) = 1"},
                  "速さ": {"formula": "k = 0.02"}}
    }, {"u": Curve()}, epochs=1)
    assert composer.model.conditions == ["速さ"] and composer.balanced == []


def test_problems_without_points_are_unchanged() -> None:
    """
    範囲から点を引かない課題 (求める値だけの課題) では, 重みを決めない
    """
    assert names_of({"unknowns": {"p": {"shape": [3]}}, "terms": {
        "合計": {"formula": "sum(p) = 1"}, "始め": {"formula": "p[0] = 0"}
    }}) == []


def speeds_of(definition: dict, network: nn.Module) -> dict[str, float]:
    """
    定義とモデルから, 縮む速さを測る関数

    Parameters
    ----------
    definition: dict
        config の compose
    network: nn.Module
        モデル u

    Returns
    ----------
    speeds: dict[str, float]
        式の名前から速さ
    """
    composition = Composition(definition)
    joint: Joint = joint_of(composition, {"u": network}, 0)
    batch = loaders_of(composition)["train"].even()
    speeds = balance.shrink_speeds(
        composition, joint, list(composition.terms), batch, 0
    )

    return speeds


def test_speeds_are_mean_squared_slopes() -> None:
    """
    縮む速さは, 差のパラメータに対する勾配のノルムの 2 乗の平均. 直線 u = w x +
    b では手で計算でき, x = 3 の値は 3^2 + 1, 傾き w は 1 になる
    """
    speeds = speeds_of({
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "terms": {"値": {"formula": "at(u, x=3) = 5"},
                  "傾き": {"formula": "d(u, x) = 100"},
                  "波": {"formula":
                        "complex(at(u, x=3), 2 * at(u, x=3)) = 1"},
                  "無し": {"formula": "0 * u = 1"}}, "points": 32
    }, nn.Linear(1, 1))
    assert speeds["値"] == pytest.approx(10)
    assert speeds["傾き"] == pytest.approx(1)

    # 複素数の差は, 実部の 10 と虚部の 40 の合計
    assert speeds["波"] == pytest.approx(50)
    assert speeds["無し"] == 0
    assert balance.balance_weights(speeds) == {
        "値": 5.0, "傾き": 50.0, "波": 1.0, "無し": 1.0
    }


def test_weights_keep_their_ratio() -> None:
    """
    重みは上から 3 桁に丸める. 一番大きい重みが上限を超えるときは, 比を保って全
    てを小さくする. 速さが数にならない式は, 一番速く縮む式と同じ重みにする
    """
    speeds = {"a": 1.0, "b": 1 / 1234.5, "c": 0.0, "d": float("nan")}
    assert balance.balance_weights(speeds) == {
        "a": 1.0, "b": 1230.0, "c": 1.0, "d": 1.0
    }
    assert balance.balance_weights({**speeds, "e": 1e-22}) == {
        "a": 1e-16, "b": 1.23e-13, "c": 1e-16, "d": 1e-16, "e": 1e6
    }
    assert balance.balance_weights({"a": 0.0, "b": math.inf}) == {
        "a": 1.0, "b": 1.0
    }


def test_logged_weights_can_be_copied() -> None:
    """
    ログに書いた重みは, とても小さい数でも, config に写すと同じ数になる
    """
    weights = {"a": 1.3e-22, "b": 2e-7, "c": 12300.0, "d": 1e6, "e": 0.00012}
    text = weights_text(weights)
    assert text == "a 1.3e-22、b 2e-07、c 12300、d 1000000、e 0.00012"
    config = OmegaConf.create(text.replace(" ", ": ").replace("、", "\n"))
    assert config == weights


def test_many_points_are_reduced() -> None:
    """
    点が多い課題は, 点を減らして測る. 点と同じ長さの決まった値があれば, 組にし
    て計算できるように減らさない
    """
    many = {**COOLING, "points": 5000}
    for constants, count in (({}, balance.MAX_POINTS),
                             ({"表": "zeros(5000, 1)"}, 5000)):
        composition = Composition({**many, "constants": constants})
        batch = loaders_of(composition)["train"].even()
        assert len(balance.fewer_points(composition, batch)["t"]) == count


@pytest.mark.parametrize("batched", [False, True])
def test_measured_data_and_unknown_are_learned(
    tmp_path: Path, batched: bool
) -> None:
    """
    測ったデータの式があり, 係数も一緒に求める課題でも, 重みを決めて解ける. デ
    ータは, 毎回全て渡しても, 小分けに渡してもよい
    """
    times = torch.linspace(0, 100, 40)[:, None]
    data = {"時刻": times, "温度": torch.exp(-0.02 * times)}
    definition = {
        **COOLING, "unknowns": {"k": {"low": 0.001, "high": 0.1}},
        "terms": {"冷める": {"formula": "d(u, t) = -k * u"},
                  "始め": {"formula": "at(u, t=0) = 1"},
                  "記録": {"formula": "at(u, t=時刻) = 温度"}},
        "measures": {"k のずれ": {"formula": "abs(k - 0.02) / 0.02"}}
    }
    parts = {"tensors": {"train": data, "valid": data}, "batch_size": 20,
             "epochs": 400} if batched else {"given": data, "epochs": 40}
    composer, run_dir = learn(tmp_path, definition, {"u": Curve()},
                              settle=True, **parts)
    assert composer.balanced == ["冷める", "始め", "記録"]
    found, = evaluation(run_dir, "measures")["rows"]
    assert found["k のずれ"] < 0.05
