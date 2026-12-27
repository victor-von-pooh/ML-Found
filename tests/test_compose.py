import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Optional

import pytest
import torch
from torch import nn
import yaml

from ml_found import load_evaluations, load_project_config, start_experiment
from ml_found.compose import (
    Composer, Composition, definition_errors, train_composition
)
from ml_found.compose.composer import best_trial, grouped_loss
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.parts import Joint, Unknowns
from ml_found.training.callbacks import load_checkpoint

# 熱の方程式 (厳密解が分かる始めと端の条件)
HEAT = {
    "places": {"x": [0, 1], "t": [0, 1]}, "constants": {"D": 0.1},
    "models": {"u": {"inputs": ["x", "t"]}}, "points": 128,
    "terms": {
        "方程式": {"formula": "d(u, t) = D * d(u, x, x)"},
        "始め": {"formula": "at(u, t=0) = sin(pi * x)", "weight": 10},
        "左端": {"formula": "u(0, t) = 0", "weight": 10},
        "右端": {"formula": "u(1, t) = 0", "weight": 10}
    },
    "measures": {"相対誤差": {
        "formula": "norm(u - exp(-D * pi^2 * t) * sin(pi * x))"
                   " / norm(exp(-D * pi^2 * t) * sin(pi * x))", "known": 0
    }}
}

# 8 つの点を, 間隔を 1 以上あけて近くに置く配置
LAYOUT = {
    "unknowns": {"p": {"shape": [8, 2], "low": -3, "high": 3}},
    "terms": {
        "近さ": {"formula": "mean(dist(p))"},
        "間隔": {"formula": "dist(p) >= 1", "weight": 10}
    },
    "measures": {"一番近い組": {"formula": "min(dist(p))",
                              "better": "higher", "known": 1}}
}

# 台車を 1 秒で 1 m 動かして止める. 力の 2 乗の合計の最小は 12
CART = {
    "constants": {"dt": 0.02},
    "unknowns": {"f": {"shape": [50], "low": -20, "high": 20}},
    "loops": {"動き": {"steps": 50, "state": {
        "pos": {"start": "0", "next": "pos + dt * vel + dt^2 / 2 * f[step]"},
        "vel": {"start": "0", "next": "vel + dt * f[step]"}
    }}},
    "terms": {
        "力": {"formula": "dt * sum(f^2)"},
        "着く": {"formula": "pos[-1] = 1", "weight": 10},
        "止まる": {"formula": "vel[-1] = 0", "weight": 10}
    },
    "measures": {"力の 2 乗": {"formula": "dt * sum(f^2)",
                             "known": "12 + 0 * dt"}}
}

# 小さくする値と大きくする値が競い合う課題. 答えは x = 1, y = -0.5
SADDLE = {
    "unknowns": {"x": {"low": -3, "high": 3}, "y": {"low": -3, "high": 3}},
    "values": {"gap": "(x - 1)^2 + 2 * (x - 1) * (y + 0.5) - (y + 0.5)^2"},
    "terms": {
        "小さく": {"formula": "sum(gap)", "moves": ["x"]},
        "大きく": {"formula": "-sum(gap)", "moves": ["y"]}
    },
    "measures": {"ずれ": {"formula": "norm(x - 1) + norm(y + 0.5)"}}
}


class Net(nn.Module):
    def __init__(self, inputs: int, outputs: int, width: int = 32):
        # 親クラスのコンストラクタを呼び出す
        super(Net, self).__init__()

        # 層の定義
        self.layers = nn.Sequential(
            nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width),
            nn.Tanh(), nn.Linear(width, outputs)
        )

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        """
        渡した値を並べて, 出力を計算する関数

        Parameters
        ----------
        values: torch.Tensor
            値 (最後の軸が列)

        Returns
        ----------
        outputs: torch.Tensor
            出力
        """
        outputs = self.layers(torch.cat(values, -1))

        return outputs


def learn(
    folder: Path, definition: dict, networks: Optional[dict] = None,
    given: Optional[dict] = None, tensors: Optional[dict] = None,
    epochs: int = 40, rate: float = 5e-3, settle: bool = False,
    **trainer: object
) -> tuple[Composer, Path]:
    """
    定義を config に書いて学習する関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    definition: dict
        config の compose
    networks: Optional[dict] = None
        名前ごとのモデル
    given: Optional[dict] = None
        毎回渡すデータ
    tensors: Optional[dict] = None
        分割ごとのデータ
    epochs: int = 40
        エポック数
    rate: float = 5e-3
        学習率
    settle: bool = False
        学習率を最後に 0 まで下げるか
    trainer: object
        config の trainer に足す項目

    Returns
    ----------
    result: tuple[Composer, Path]
        学習を終えた Composer と, 実験のディレクトリ
    """
    for part in ("default", "experiment"):
        (folder / "configs" / part).mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": {"name": "compose", "device": "cpu"},
        "optimizer": {"name": "Adam", "params": {"lr": rate}},
        "trainer": {"epochs": epochs, "progress_bar": False, **trainer},
        "compose": definition
    }
    if settle:
        config["scheduler"] = {"name": "CosineAnnealingLR",
                               "params": {"T_max": "auto"}}
    (folder / "configs/default/train.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    (folder / "configs/experiment/train.yaml").write_text("{}")
    assert definition_errors(definition, networks, tensors, given) == []
    cfg, diff = load_project_config(str(folder), [])
    experiment = start_experiment(cfg, diff, str(folder))
    composer = train_composition(cfg, experiment, networks, tensors, given)

    return composer, Path(experiment.run_dir)


def evaluation(run_dir: Path, name: str) -> dict:
    """
    実験に書いた評価を名前で読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        評価の名前

    Returns
    ----------
    found: dict
        評価
    """
    found = next(item for item in load_evaluations(run_dir)
                 if item["name"] == name)

    return found


def solution(run_dir: Path) -> dict:
    """
    実験に書いた, 求めた値を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    values: dict
        名前から値
    """
    values = json.loads((run_dir / "solution.json").read_text())

    return values


def test_equation_is_solved_from_config(tmp_path: Path) -> None:
    """
    熱の方程式を, config に並べた式だけで学習し, 結果が実験に残ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    composer, run_dir = learn(tmp_path, HEAT, {"u": Net(2, 1)})
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["相対誤差"] < 0.05 < 0.5 < row["相対誤差_baseline"]
    assert row["相対誤差_known"] == 0
    terms = evaluation(run_dir, "terms")
    assert [item["name"] for item in terms["rows"]] == list(HEAT["terms"])
    assert terms["baseline"] == "学習する前の状態"

    # 学んだ値の画像が残る. 範囲の点を使うので, 合計で最良の時点を選ぶ
    assert (run_dir / "samples/field_u_0/final.png").is_file()
    assert composer.trainer_cfg.select_best
    assert not (run_dir / "solution.json").exists()


def test_unknown_constant_is_found_with_model(tmp_path: Path) -> None:
    """
    雑音のある観測から, 方程式の値の分からない定数を求められることを確かめる
    関数

    観測は, 決まっている値の式で 1 回だけ作る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    definition = {
        **HEAT, "measures": {}, "constants": {
            "us": "exp(-0.23 * pi^2 * ts) * sin(pi * xs)"
                  " + 0.01 * normal(60, 1)",
            "xs": "uniform(60, 1)", "ts": "uniform(60, 1)"
        },
        "unknowns": {"D": {"low": 0.01, "high": 1, "start": 0.5}},
        "terms": {
            "方程式": HEAT["terms"]["方程式"],
            "観測": {"formula": "at(u, x=xs, t=ts) = us", "weight": 10}
        }
    }
    composer, run_dir = learn(tmp_path, definition, {"u": Net(2, 1)},
                              epochs=60)
    assert composer.composition.fixed["us"].shape == (60, 1)
    assert solution(run_dir)["D"][0] == pytest.approx(0.23, abs=0.04)


def test_layout_is_solved_without_model(tmp_path: Path) -> None:
    """
    モデルを使わずに値だけを動かし, 条件を守ったまま, 無作為に試した解より
    良い配置が求まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, LAYOUT, rate=5e-2, settle=True,
                              epochs=60)
    rows = {item["name"]: item
            for item in evaluation(run_dir, "terms")["rows"]}
    assert rows["近さ"]["value"] < rows["近さ"]["value_baseline"] - 0.3
    assert rows["間隔"]["worst"] < 0.002
    assert "無作為に 1,200 回" in evaluation(run_dir, "terms")["baseline"]
    assert evaluation(run_dir, "measures")["better"]["一番近い組"] == "higher"

    # 途中の合計では選ばず, 最後の時点を使う. 範囲の中に収まり, 全て残る
    assert not composer.trainer_cfg.select_best
    place = torch.tensor(solution(run_dir)["p"])
    assert place.shape == (8, 2) and place.abs().max() <= 3
    assert len(evaluation(run_dir, "solution")["rows"]) == 8


def test_control_reaches_known_best(tmp_path: Path) -> None:
    """
    繰り返しで書いた動きの制御が, 既に分かっている最良に届くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, CART, epochs=100, rate=1e-2, settle=True)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["力の 2 乗_known"] == 12
    assert row["力の 2 乗"] == pytest.approx(12, abs=0.1)
    path = evaluation(run_dir, "path_pos")
    assert len(path["rows"]) == 51


def test_saddle_and_moves(tmp_path: Path) -> None:
    """
    式ごとに動かすものを分けた課題が解け, 勾配が動かすものだけに流れることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path / "last", SADDLE, rate=1e-2)
    assert evaluation(run_dir, "measures")["rows"][0]["ずれ"] < 0.02
    assert not composer.trainer_cfg.select_best

    # 最良の時点を選ぶ測る式を書くと, その値で選ぶ
    composer, _ = learn(tmp_path / "best", {**SADDLE, "best": "ずれ"},
                        epochs=2)
    assert composer.trainer_cfg.monitor == "valid/ずれ"
    assert composer.trainer_cfg.select_best

    # 1 つの式の勾配は, 決めたものだけに届く
    composition = Composition(SADDLE)
    joint = joint_of(composition, None, 0)
    losses = composition.losses(composition.scope(joint, {}))
    total = losses.pop("loss")
    grouped_loss(composition, joint, losses, total).backward()
    found = {name: value.grad.clone()
             for name, value in joint.unknowns.scaled.items()}
    gap = losses["小さく"]
    want = torch.autograd.grad(gap, list(joint.unknowns.scaled.values()))
    assert torch.allclose(found["x"], want[0])
    assert torch.allclose(found["y"], -want[1])


def test_generator_and_critic(tmp_path: Path) -> None:
    """
    競い合う 2 つのモデルが, 円の上の点を作れるようになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    definition = {
        "models": {"G": {}, "C": {}},
        "values": {
            "a": "2 * pi * uniform(256, 1)", "fake": "G(normal(256, 2))"
        },
        "terms": {
            "識別": {"formula": "mean(softplus(-C(cos(a), sin(a)))) + "
                              "mean(softplus(C(stop(fake))))",
                   "moves": ["C"]},
            "生成": {"formula": "mean(softplus(-C(fake)))", "moves": ["G"]}
        },
        "measures": {"半径のずれ": {
            "formula": "mean(abs(norm(fake, dim=1) - 1))"
        }}, "best": "半径のずれ"
    }
    _, run_dir = learn(tmp_path, definition, {"G": Net(2, 2), "C": Net(2, 1)},
                       epochs=40, rate=2e-3)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["半径のずれ"] < 0.35 < 0.6 < row["半径のずれ_baseline"]


def test_named_data_and_complex_unknown(tmp_path: Path) -> None:
    """
    名前を付けたデータと, 複素数の求める値で学習できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    answer = torch.randn(3, 3, dtype=torch.cfloat) / 4
    sent = {split: torch.randn(count, 3, dtype=torch.cfloat)
            for split, count in (("train", 128), ("valid", 32))}
    definition = {
        "unknowns": {"w": {"shape": [3, 3], "low": -1, "high": 1,
                           "complex": True}},
        "terms": {"差": {"formula": "mse(sent @ w, got)"}}
    }
    tensors = {split: {"sent": value, "got": value @ answer}
               for split, value in sent.items()}
    _, run_dir = learn(tmp_path, definition, tensors=tensors, rate=2e-2)
    found = solution(run_dir)["w"]
    guess = torch.complex(torch.tensor(found["real"]),
                          torch.tensor(found["imag"]))
    assert (guess - answer).abs().max() < 0.05
    assert evaluation(run_dir, "terms")["baseline"] == "学習する前の状態"


def test_frozen_and_following_models(tmp_path: Path) -> None:
    """
    固定したモデルは変わらず, 追いかけるモデルは少しずつ近づき, 固定したもの
    が保存されないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    networks = {name: Net(1, 1) for name in ("student", "slow", "teacher")}
    before = {name: copy.deepcopy(network.state_dict())
              for name, network in networks.items()}
    definition = {
        "places": {"x": [-1, 1]}, "points": 64, "steps": 5,
        "models": {"student": {}, "teacher": {"frozen": True},
                   "slow": {"follows": "student", "rate": 0.1}},
        "terms": {"まねる": {"formula": "mse(student(x), teacher(x))"},
                  "そろえる": {"formula": "mse(student(x), slow(x))"}}
    }
    composer, run_dir = learn(tmp_path, definition, networks, epochs=2,
                              restore_best=False)
    key = "layers.0.weight"
    after = {name: network.state_dict()[key]
             for name, network in networks.items()}
    assert torch.equal(after["teacher"], before["teacher"][key])
    gap = (after["slow"] - after["student"]).abs().mean()
    assert 0 < gap < (after["student"] - before["student"][key]).abs().mean()
    saved = load_checkpoint(str(run_dir / "last.pt"), torch.device("cpu"))
    assert not any("teacher" in name for name in saved["model"])
    assert composer.model.follows == {"slow": ("student", 0.1)}


def test_resume_gives_same_result(tmp_path: Path) -> None:
    """
    途中から再開しても, 通しで学習した場合と同じ値になることを確かめる関数
    (条件ごとの乗数と強さも戻る)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    whole, _ = learn(tmp_path / "whole", LAYOUT, epochs=6, rate=2e-2)
    half, run_dir = learn(tmp_path / "half", LAYOUT, epochs=3, rate=2e-2)
    again, _ = learn(tmp_path / "again", LAYOUT, epochs=6, rate=2e-2,
                     resume_from=str(run_dir / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert any("multipliers" in name for name in wanted)
    for name, value in wanted.items():
        assert torch.equal(state[name], value), name


def test_solution_is_read_from_file(tmp_path: Path) -> None:
    """
    保存したファイルから, 求めた値を読み直せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**LAYOUT, "terms": {"近さ": LAYOUT["terms"]["近さ"]}}
    composer, run_dir = learn(tmp_path, definition, epochs=3)
    again = Joint({}, Unknowns(LAYOUT["unknowns"], 5))
    state = load_checkpoint(str(run_dir / "best.pt"), torch.device("cpu"))
    again.load_state_dict(state["model"])
    assert torch.equal(again.unknowns.actual()["p"],
                       composer.model.unknowns.actual()["p"].cpu())


def test_unknowns_stay_in_range() -> None:
    """
    求める値が範囲の外に出ても端に戻り, 始めの値と対数の範囲を元の値に戻せる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {
        "a": {"shape": [100], "low": 2, "high": 5},
        "b": {"shape": [100], "low": 1e-4, "high": 1, "log": True},
        "c": {"shape": [100], "low": 1}, "d": {"shape": [2]},
        "z": {"shape": [100], "low": -1, "high": 3, "complex": True}
    }
    starts = {"a": torch.full((100,), 4.5), "b": torch.full((100,), 0.01),
              "z": torch.full((100,), 1 - 0.5j)}
    unknowns = Unknowns(settings, 0, starts)
    values = unknowns.actual()
    for name, value in starts.items():
        assert torch.allclose(values[name], value)
    assert unknowns.scaled["b"][0].item() == pytest.approx(0, abs=1e-6)
    with torch.no_grad():
        for value in unknowns.scaled.values():
            value.mul_(0).add_(9)
    unknowns.settle()
    values = unknowns.actual()
    assert values["a"].max().item() == pytest.approx(5)
    assert values["b"].max().item() == pytest.approx(1)
    assert values["c"].min().item() == 9 == values["d"].min().item()
    assert values["z"][0].real.item() == pytest.approx(3)
    with torch.no_grad():
        unknowns.scaled["c"].fill_(-9)
    unknowns.settle()
    assert unknowns.actual()["c"].min().item() == 1


def test_constants_of_tables_and_formulas() -> None:
    """
    決まっている値に表と式を書け, 実験の種に依らず同じ値になることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        **LAYOUT, "constants": {
            "goes": [[0, 1], [1, 0]], "way": [[0.5, 1], [2, 3]],
            "small": "1e-3", "far": "2 * near", "near": "normal(3, 2)",
            "inside": "count(near > 0) * (small < 1)"
        }
    }
    first, second = (Composition(definition).fixed for _ in range(2))
    assert first["goes"].dtype == torch.int64
    assert first["way"].dtype == torch.float32
    assert first["small"] == 1e-3
    assert torch.equal(first["far"], 2 * first["near"])
    assert torch.equal(first["near"], second["near"])
    assert float(first["inside"]) == float((first["near"] > 0).sum())


def test_final_measure_is_taken_once(tmp_path: Path) -> None:
    """
    学習の後だけに測る式が, 途中の記録には無く, 結果にはあることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**LAYOUT, "measures": {
        **LAYOUT["measures"], "重い確認": {"formula": "max(dist(p))",
                                      "final": True}
    }}
    _, run_dir = learn(tmp_path, definition, epochs=2)
    header = (run_dir / "history.csv").read_text().splitlines()[0]
    assert "valid/一番近い組" in header and "重い確認" not in header
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["重い確認"] > 0 and row["重い確認_baseline"] > 0


@pytest.mark.parametrize(("change", "part"), [
    ({"way": "guess"}, "compose に way という項目はありません"),
    ({"points": 0}, "points には、1 以上の整数"),
    ({"terms": {}}, "1 つ以上書いてください"),
    ({"unknowns": {}}, "求める値を 1 つ以上"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 3, "high": 3}}},
     "下限を上限より小さく"),
    ({"unknowns": {"p": {"sahpe": [8, 2]}}}, "「p」に sahpe という項目"),
    ({"unknowns": {"p": [0, 1]}}, "項目の名前と一緒に"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 0, "high": 1,
                         "start": 2}}}, "書いた範囲 (0 から 1) の外"),
    ({"unknowns": {"p": {"shape": [8, 2], "start": "zero"}}},
     "zero という名前がありません"),
    ({"unknowns": {"p": {"shape": [8, 2], "start": [1, 2, 3]}}},
     "形 (3) が、求める値の形 (8 × 2) に合いません"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 0, "high": 1,
                         "log": True}}}, "下限を 0 より大きく"),
    ({"terms": {"差": {"weight": 1}}}, "「差」に formula を書いて"),
    ({"terms": {"loss": {"formula": "mean(p)"}}}, "式の名前「loss」"),
    ({"terms": {"a/b": {"formula": "mean(p)"}}}, "式の名前「a/b」"),
    ({"terms": {"差": {"formula": "p.data"}}}, "「差」の式: 「p.data」"),
    ({"terms": {"差": {"formula": "mean(q)"}}}, "q という名前がありません"),
    ({"terms": {"差": {"formula": "p"}}}, "1 つの数になりません"),
    ({"terms": {"差": {"formula": "3 * 2"}}}, "動かしても変わらない"),
    ({"terms": {"差": {"formula": "mean(log(0 * p))"}}}, "有限の数になりません"),
    ({"terms": {"差": {"formula": "mean(p)", "moves": ["q"]}}},
     "動かすもの q は、モデルにも求める値にもありません"),
    ({"terms": {"差": {"formula": "mean(p) + (min(p) > 0)"}}},
     "他の計算を混ぜています"),
    ({"values": {"a": "b + 1", "b": "a + 1"},
      "terms": {"差": {"formula": "mean(p) + a"}}}, "自身に戻ります"),
    ({"constants": {"a": [[1, 2], [3]]}}, "行の長さをそろえて"),
    ({"constants": {"a": "b + 1"}}, "「a」の式: b という名前がありません"),
    ({"constants": {"a": "a + 1"}}, "自身に戻ります"),
    ({"constants": {"p": 1}}, "「p」という名前が 2 つあります"),
    ({"constants": {"step": 1}}, "いつでも使える名前"),
    ({"models": {"u": {}}}, "モデル u が渡されていません"),
    ({"models": {"mean": {}}}, "式の関数などで使っている名前"),
    ({"loops": {"動き": {"steps": 0, "state": {
        "s": {"start": "0", "next": "s"}
    }}}}, "steps には、1 以上の整数"),
    ({"loops": {"動き": {"steps": 3, "state": {"s": {"start": "0"}}}}},
     "「s」に next を書いて"),
    ({"measures": {"量": {"formula": "mean(p)", "better": "max"}}},
     "lower (小さいほど良い)"),
    ({"measures": {"量": {"formula": "mean(p)", "known": "p"}}},
     "「量」の既知の値: p という名前がありません"),
    ({"best": "量"}, "best には"),
])
def test_mistakes_are_told_before_training(change: dict, part: str) -> None:
    """
    定義の間違いを, 実験の出力先を作る前に伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        LAYOUT から変える項目
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    errors = definition_errors({**LAYOUT, "measures": {}, **change}, None)
    assert any(part in message for message in errors), errors


def test_conditions_may_be_mixed_in_values() -> None:
    """
    途中の量と繰り返しでは, 条件を 0 か 1 の値として計算に使えることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"push": {"low": -1, "high": 1, "start": 0.5}},
        "loops": {"動き": {"steps": 4, "state": {
            "x": {"start": "0", "next": "x + sum(push)"},
            "alive": {"start": "1", "next": "alive * (abs(x) < 1.2)"}
        }}},
        "values": {"kept": "x[-1] * (x[-1] > 0)"},
        "terms": {"遠く": {"formula": "-sum(kept)"}}
    }
    assert definition_errors(definition) == []
    composition = Composition(definition)
    scope = composition.scope(joint_of(composition, None, 0), {})
    assert scope["alive"].tolist() == [1, 1, 1, 1, 0]
    assert scope["kept"].item() == pytest.approx(2)


def test_definition_reads_without_torch() -> None:
    """
    式のたどり方を調べる部品が, PyTorch を読まずに使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = (
        "import sys\nfrom ml_found.compose.book import Book\n"
        "book = Book({'u': {'inputs': ['x']}}, {'f': 'd(u, x)'})\n"
        "assert book.reach('f') == {'f', 'u', 'x'}\n"
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("seed", range(6))
def test_hidden_answer_is_not_drawn_again(seed: int) -> None:
    """
    実験の種をどの数にしても, 求める値の始めの値と比べる相手が, 乱数で決めた
    隠した正解と同じ値にならないことを確かめる関数

    同じ値になると, 学習が何もしなくても解けたように見える

    Parameters
    ----------
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    composition = Composition({
        "constants": {"truth": "normal(6)"},
        "unknowns": {
            "w": {"shape": [6]}, "v": {"shape": [6], "start": "normal(6)"}
        },
        "terms": {"差": {"formula": "mse(w, truth)"}},
        "measures": {
            "w のずれ": {"formula": "norm(w - truth)"},
            "v のずれ": {"formula": "norm(v - truth)"},
            "始めの差": {"formula": "norm(w - v)"}
        }
    })
    joint = joint_of(composition, None, seed)
    scope = composition.scope(joint, {})
    assert all(formula.value(scope) > 0.5
               for formula in composition.measures.values())
    rival = best_trial(composition, loaders_of(composition)["test"], "test",
                       20, seed, torch.device("cpu"))
    assert rival["values"]["w のずれ"] > 0.5


def test_random_course_is_same_with_seed(tmp_path: Path) -> None:
    """
    式の中で乱数を引く課題も, 同じ種なら同じ結果になり, 検証では毎回同じ乱数
    を引くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"w": {"shape": [2]}},
        "values": {"x": "normal(64, 2)"},
        "terms": {"差": {"formula": "mean((x @ w - x[:, 0])^2)"}},
        "measures": {"平均": {"formula": "mean(x)"}}
    }
    found = []
    for name in ("first", "second"):
        composer, run_dir = learn(tmp_path / name, definition, epochs=3)
        rows = (run_dir / "history.csv").read_text().splitlines()
        column = rows[0].split(",").index("valid/平均")
        means = {row.split(",")[column] for row in rows[1:]}
        assert len(means) == 1
        found.append(solution(run_dir)["w"])
    assert found[0] == found[1]
    assert not composer.composition.fixed_problem
    assert all(math.isfinite(value) for value in found[0])
