import copy
import json
import math
from pathlib import Path
from typing import Callable, Optional

from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
import yaml

from ml_found import (
    load_evaluations, load_project_config, load_samples, start_experiment
)
from ml_found.compose import (
    Composer, Composition, definition_errors, train_composition
)
from ml_found.compose.checks import nonfinite_text
from ml_found.compose.composer import (
    add_multipliers, best_trial, grouped_loss
)
from ml_found.compose.definition import joint_of, loaders_of, zero_slopes
from ml_found.compose.parts import Batches, Joint, Unknowns
from ml_found.compose.results import save_fields, save_paths
from ml_found.compose.scales import Scales
from ml_found.training.callbacks import load_checkpoint
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.compute import compute
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import parse_formula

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
                   " / norm(exp(-D * pi^2 * t) * sin(pi * x))", "known": 0,
        "better": "lower"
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
    "measures": {"ずれ": {"formula": "norm(x - 1) + norm(y + 0.5)",
                         "better": "lower"},
                "着いた所": {"formula": "sum(x)"}}
}

# 合計が 1 になるように分ける割り当て. 答えは [0, 0.7, 0.3, 0] で, 値は 1.358
SHARING = {
    "constants": {"cost": [3.0, 1.0, 2.0, 5.0]},
    "unknowns": {"p": {"shape": [4], "low": 0, "high": 1}},
    "terms": {
        "費用": {"formula": "sum(cost * p) + 0.1 * sum(p^2)"},
        "合計": {"formula": "sum(p) = 1"},
        "上限 0.7": {"formula": "p[1] <= 0.7"}
    }
}

# Mac の GPU が無い環境では飛ばすテスト
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(),
                               reason="Mac の GPU (mps) が無い")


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


class Drawn(Net):
    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        """
        渡した値から, 縦と横が 8 の画像を計算する関数

        Parameters
        ----------
        values: torch.Tensor
            値 (最後の軸が列)

        Returns
        ----------
        images: torch.Tensor
            画像
        """
        images = super().forward(*values).reshape(-1, 1, 8, 8)

        return images


class Flow(nn.Module):
    def __init__(self, inputs: int, names: tuple, named: bool):
        # 親クラスのコンストラクタを呼び出す
        super(Flow, self).__init__()

        # 出力の名前と, 名前を付けて返すかを保存
        self.names = names
        self.named = named

        # 層の定義
        self.net = Net(inputs, len(names))

    def forward(self, *values: torch.Tensor) -> object:
        """
        1 列ずつに分けた出力を計算する関数

        Parameters
        ----------
        values: torch.Tensor
            座標

        Returns
        ----------
        outputs: object
            名前から出力の辞書か, 出力の組
        """
        parts = self.net(*values).split(1, -1)
        outputs = dict(zip(self.names, parts)) if self.named else parts

        return outputs


class Pair(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Pair, self).__init__()

        # 層の定義
        self.net = Net(2, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        2 つの座標から出力を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            座標
        t: torch.Tensor
            もう 1 つの座標

        Returns
        ----------
        outputs: torch.Tensor
            出力
        """
        outputs = self.net(x, t)

        return outputs


class Normed(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Normed, self).__init__()

        # 層の定義
        self.layers = nn.Sequential(
            nn.Linear(1, 8), nn.BatchNorm1d(8), nn.Tanh(), nn.Dropout(0.1),
            nn.Linear(8, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        出力を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            入力

        Returns
        ----------
        outputs: torch.Tensor
            出力
        """
        outputs = self.layers(x)

        return outputs


def learn(
    folder: Path, definition: dict, networks: Optional[dict] = None,
    given: Optional[dict] = None, tensors: Optional[dict] = None,
    epochs: int = 40, rate: float = 5e-3, settle: bool = False,
    device: str = "cpu", optimizer: str = "Adam", seed: int = 42,
    batch_size: Optional[int] = None, remake: Optional[Callable] = None,
    row_names: Optional[dict] = None, scheduler: Optional[dict] = None,
    sample_rates: Optional[dict] = None, written: Optional[dict] = None,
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
    device: str = "cpu"
        学習に使う機器
    optimizer: str = "Adam"
        optimizer の名前
    seed: int = 42
        実験の種
    batch_size: Optional[int] = None
        1 回に渡す件数 (None なら書かない)
    remake: Optional[Callable] = None
        1 歩分の値を作り替える関数
    row_names: Optional[dict] = None
        使う値の表に並べる, 行の名前
    scheduler: Optional[dict] = None
        config の scheduler (settle を書いたときは使わない)
    sample_rates: Optional[dict] = None
        音のデータのサンプリング周波数
    written: Optional[dict] = None
        config の data に足す項目 (名前ごとの, データセットの中の名前など)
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
        "experiment": {"name": "compose", "device": device, "seed": seed},
        "optimizer": {"name": optimizer, "params": {"lr": rate}},
        "trainer": {"epochs": epochs, "progress_bar": False, **trainer},
        "compose": definition
    }
    if batch_size is not None:
        config["data"] = {"batch_size": batch_size}
    if written is not None:
        config["data"] = {**config.get("data", {}), **written}
    if settle:
        scheduler = {"name": "CosineAnnealingLR", "params": {"T_max": "auto"}}
    if scheduler is not None:
        config["scheduler"] = scheduler
    (folder / "configs/default/train.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    (folder / "configs/experiment/train.yaml").write_text("{}")
    cfg, diff = load_project_config(str(folder), [])
    assert definition_errors(
        definition, networks, tensors, given, cfg, remake
    ) == []
    experiment = start_experiment(cfg, diff, str(folder))
    composer = train_composition(
        cfg, experiment, networks, tensors, given, remake, row_names,
        sample_rates
    )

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

    # 向きを書かない測る式は, 値だけを残す
    found = evaluation(run_dir, "measures")
    assert found["rows"][0]["着いた所"] == pytest.approx(1, abs=0.02)
    assert found["better"] == {"ずれ": "lower", "ずれ_baseline": "lower"}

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
            "formula": "mean(abs(norm(fake, dim=1) - 1))", "better": "lower"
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


def test_every_name_reaches_the_results(tmp_path: Path) -> None:
    """
    日本語の名前と, 大文字と小文字だけが違う名前のモデルと状態でも結果を全て
    残し, 元の名前を説明で読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1], "時刻": [0, 1]}, "steps": 2, "points": 16,
        "unknowns": {"力": {"shape": [5]}},
        "models": {"温度": {"inputs": ["x"]}, "u": {"inputs": ["x"]},
                   "圧力": {"inputs": ["x", "時刻"]},
                   "G": {"inputs": ["x"]}, "g": {"inputs": ["x"]}},
        "loops": {"動き": {"steps": 5, "state": {
            "pos": {"start": "0", "next": "pos + v"},
            "位置": {"start": "0", "next": "位置 + v"},
            "V": {"start": "3", "next": "V"},
            "v": {"start": "0", "next": "v + 力[step]"}
        }}},
        "terms": {
            "差": {"formula": "mean((温度 - x)^2 + u^2 + 圧力^2 + G^2 + g^2)"},
            "着く": {"formula": "位置[-1] = 1"}
        }
    }
    networks = {"温度": Net(1, 1), "u": Net(1, 1), "圧力": Net(2, 1),
                "G": Net(1, 1), "g": Net(1, 1)}
    _, run_dir = learn(tmp_path, definition, networks, epochs=1)

    # 英数字の名前はそのまま, 日本語の名前と, 小文字にそろえると重なる名前は
    # config に書いた順番
    titles = {
        **{item["name"]: item["description"]
           for item in load_evaluations(run_dir)},
        **{item["name"]: item["caption"] for item in load_samples(run_dir)}
    }
    for name, part in {
        "field_1_0": "学んだ 温度 の値", "field_u_0": "学んだ u の値",
        "field_3_0": "学んだ 圧力 の値", "field_4_0": "学んだ G の値",
        "field_5_0": "学んだ g の値", "path_pos": "繰り返しの pos の値",
        "path_2": "繰り返しの 位置 の値", "path_3": "繰り返しの V の値",
        "path_4": "繰り返しの v の値"
    }.items():
        assert part in titles[name], titles
    for name, state, start in (("path_2", "位置", 0), ("path_3", "V", 3),
                               ("path_4", "v", 0)):
        rows = evaluation(run_dir, name)["rows"]
        assert len(rows) == 6 and rows[0][state] == start


@pytest.mark.parametrize(("known", "formula"), [
    ({}, "u(0) = 1"),
    ({"観測点": [0, 1], "観測値": "exp(-観測点)"},
     "u(観測点) = 観測値")
])
def test_known_values_are_learned_as_written(
    tmp_path: Path, known: dict, formula: str
) -> None:
    """
    「u(0) = 1」や, 並べた観測点での値を書いた条件のまま, 微分方程式を学べる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    known: dict
        決まっている値
    formula: str
        解を 1 つに決める条件

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "points": 64, "constants": known,
        "terms": {"方程式": {"formula": "d(u, x) = -u"},
                  "条件": {"formula": formula, "weight": 10}},
        "measures": {"誤差": {"formula": "max(abs(u - exp(-x)))"}}
    }
    _, run_dir = learn(tmp_path, definition, {"u": Net(1, 1)}, epochs=20)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["誤差"] < 0.05, row


def test_points_in_a_row_are_given_to_models() -> None:
    """
    1 列の座標を受け取るモデルに並べた点を渡すと, 点ごとの値が同じ並びで返り,
    1 件分の数を受け取るモデルでは意味が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    networks = {"u": Net(1, 1), "wide": Net(2, 1), "many": Net(1, 3),
                "flow": Flow(1, ("a", "b"), True)}
    book = Book({name: {"inputs": ["s" if name == "wide" else "x"]}
                 for name in networks},
                trees=[parse_formula("d(u(p), p)", networks)])
    scope = Scope({
        "x": torch.rand(8, 1), "s": torch.rand(8, 2),
        "p": torch.tensor([0.1, 0.9]), "one": torch.tensor([0.1]),
        "n": torch.tensor([0, 1])
    }, book, networks)
    for text, same in (
        ("u(p)", "at(u, x=0.1)[:1, 0]"), ("d(u(p), p)", None),
        ("flow(p)[1]", "flow(0.1)[1][:, 0]"), ("many(p)", "many(0.1)"),
        ("wide(p)", None), ("u(one)", "u(0.1)[:, 0]"),
        ("u(n)", "u(0)[:, 0]"), ("u(n[0])[0]", "u(0)[:, 0]")
    ):
        value = compute(parse_formula(text, networks), scope)
        assert value.shape == {
            "many(p)": (2, 3), "wide(p)": (1,), "u(one)": (1,),
            "u(n[0])[0]": (1,)
        }.get(text, (2,)), text
        if same is not None:
            wanted = compute(parse_formula(same, networks), scope)
            assert torch.allclose(value[:1], wanted, atol=1e-6), text


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("mps", marks=needs_mps)
])
def test_numbers_are_given_to_models(device: str) -> None:
    """
    モデルに渡した数が, 1 件の 1 列の値になることを確かめる関数

    Parameters
    ----------
    device: str
        モデルを置く機器

    Returns
    ----------
    None
    """
    networks = {"u": Net(1, 1).to(device), "w": Pair().to(device),
                "code": nn.Embedding(4, 3).to(device)}
    values = {name: torch.tensor(value, device=device) for name, value in {
        "a": 0.5, "x": [[0.0], [1.0]], "n": [2, 1]
    }.items()}
    scope = Scope(values, Book(dict.fromkeys(networks, ())), networks,
                  device=torch.device(device))
    for text, same in (
        ("u(0.5)", "u(x * 0 + 0.5)[:1]"), ("u(a)", "u(x * 0 + 0.5)[:1]"),
        ("w(0, 1)", "w(x * 0, x * 0 + 1)[:1]"), ("w(x, 1)", "w(x, x * 0 + 1)")
    ):
        value, wanted = (compute(parse_formula(part, networks), scope)
                         for part in (text, same))
        assert value.shape == (len(wanted), 1), text
        assert torch.allclose(value, wanted, atol=1e-6), text

    # 整数の番号は, 埋め込みにそのまま渡す
    value = compute(parse_formula("code(n[0])", networks), scope)
    assert torch.equal(value, networks["code"].weight[2])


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
    # 満たす式の乗数を直してから, 次に直すまでの途中で止める
    definition = {**LAYOUT, "steps": 7}
    whole, _ = learn(tmp_path / "whole", definition, epochs=6, rate=2e-2)
    _, run_dir = learn(tmp_path / "half", definition, epochs=4, rate=2e-2)
    again, _ = learn(tmp_path / "again", definition, epochs=6, rate=2e-2,
                     resume_from=str(run_dir / "last.pt"))
    state, wanted = again.model.state_dict(), whole.model.state_dict()
    assert wanted["multipliers.0.waited"] == 42 - 40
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
    again.load_state_dict(load_checkpoint(str(run_dir / "final_model.pt"),
                                          torch.device("cpu")))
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
    ({"terms": {"extra": {"formula": "mean(p)"}}}, "式の名前「extra」"),
    ({"terms": {"batch_size": {"formula": "mean(p)"}}}, "batch_size、extra も"),
    ({"terms": {1: {"formula": "mean(p)"}}}, "式の名前「1」が文字に"),
    ({"terms": [{"formula": "mean(p)"}]}, "terms には、名前と中身を組にして"),
    ({"unknowns": ["p"]}, "unknowns には、名前と中身を組にして"),
    ({"unknowns": {"p": {"shape": 3}}}, "整数を並べて書いてください (3)"),
    ({"unknowns": {"p": {"shape": [0]}}}, "整数を並べて書いてください ([0])"),
    ({"unknowns": {"p": {"shape": [2.5]}}}, "書いてください ([2.5])"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 0, "high": "2*pi"}}},
     "「p」の high には、数を書いてください (2*pi)"),
    ({"unknowns": {"p": {"shape": [8, 2], "log": "no"}}},
     "true か false を書いてください (no)"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 0.1, "log": True}}},
     "上限 (high) も"),
    ({"unknowns": {"p": {"shape": [8, 2], "low": 1, "high": 2, "log": True,
                         "complex": True}}}, "複素数なので、対数の範囲では"),
    ({"places": {"x": [0, "one"]}}, "「x」の high には、数を"),
    ({"places": {"x": {"low": 0, "high": 1, "size": 1.5}}},
     "「x」の size には、1 以上の整数"),
    ({"terms": {"差": {"formula": "mean(p)", "weight": "大"}}},
     "「差」の weight には、数を書いてください (大)"),
    ({"terms": {"差": {"formula": "mean(p)", "weight": None}}},
     "「差」の weight には、数を書いてください (空)"),
    ({"terms": {"間隔": {"formula": "dist(p) >= 1", "weight": 0}}},
     "「間隔」は満たす式なので、重みを 0 より大きい数に"),
    ({"terms": {"間隔": {"formula": "dist(p) >= 1", "weight": -1}}},
     "0 より大きい数にしてください (-1)"),
    ({"terms": {"差": {"formula": "mean(p)", "moves": "p"}}},
     "名前を並べて書いてください (p)"),
    ({"unknowns": {**LAYOUT["unknowns"], "q": {}}},
     "求める値「q」は、どの式を小さくしても変わらず"),
    ({"unknowns": {**LAYOUT["unknowns"], "q": {}},
      "measures": {"量": {"formula": "mean(q)"}}},
     "求める値「q」は、どの式を小さくしても変わらず"),
    ({"unknowns": {**LAYOUT["unknowns"], "q": {}},
      "terms": {"差": {"formula": "mean(p) + mean(q)", "moves": ["p"]}}},
     "moves にも名前を足して"),
    ({"measures": {"量": {"formula": "mean(p)"}}, "best": "量"},
     "best を消してください"),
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
    ({"constants": {"progress": 1}}, "いつでも使える名前"),
    ({"constants": {"a": "2 * progress"}},
     "「a」の式: progress (学習の進み具合) は、決まっている値や"),
    ({"unknowns": {"p": {"shape": [8, 2], "start": "progress"}}},
     "「p」の始めの値: progress (学習の進み具合) は、決まっている値や"),
    ({"terms": {"差": {"formula": "mean(p) / progress"}}},
     "有限の数になりません (progress が 0 のとき)"),
    ({"terms": {"差": {"formula": "mean(p[int(8 * progress)])"}}},
     "「差」の式 (progress が 1 のとき): 「p[int(8 * progress)]」を"),
    ({"terms": {"差": {
        "formula": "mean(reshape(p[:int(4 * progress) + 2, 0], 2, -1))"
    }}}, "「差」の式 (progress が 0.25 のとき): reshape の大きさ"),
    ({"models": {"u": {}}}, "モデル u が渡されていません"),
    ({"models": {"mean": {}}}, "式の関数などで使っている名前"),
    ({"loops": {"動き": {"steps": 0, "state": {
        "s": {"start": "0", "next": "s"}
    }}}}, "steps には、1 以上の整数"),
    ({"loops": {"動き": {"steps": 3, "state": {"s": {"start": "0"}}}}},
     "「s」に next を書いて"),
    # 回を重ねるたびに大きくなる値と, 途中で 0 で割る値. 直し方が違う
    ({"loops": {"動き": {"steps": 60, "state": {
        "s": {"start": "1 + 0 * p", "next": "10 * s"}
    }}}, "terms": {"差": {"formula": "mean(s[-1])"}}},
     "s が回を重ねるたびに大きくなり、60 回のうち 39 回目で、計算できる大きさ"),
    ({"loops": {"動き": {"steps": 60, "state": {
        "s": {"start": "1", "next": "s + 9 * s * exp(0 * mean(p))"}
    }}}, "terms": {"差": {"formula": "mean(p) + s[-1]"}}},
     "60 回のうち 39 回目で、計算できる大きさ"),
    ({"loops": {"動き": {"steps": 6, "state": {
        "s": {"start": "3 + 0 * p", "next": "s / (3 - s)"}
    }}}, "terms": {"差": {"formula": "mean(s[-1])"}}},
     "有限の数になりません。0 で割る所"),
    ({"loops": {"動き": {"steps": 6, "state": {
        "s": {"start": "3 + 0 * p", "next": "log(s - 2)"}
    }}}, "terms": {"差": {"formula": "mean(s[-1])"}}},
     "有限の数になりません。0 で割る所"),
    ({"measures": {"量": {"formula": "mean(p)", "better": "max"}}},
     "lower (小さいほど良い)"),
    ({"measures": {"量": {"formula": "mean(p)", "known": "p"}}},
     "「量」の既知の値: p という名前がありません"),
    ({"best": "量"}, "best には"),
    ({**SADDLE, "best": "着いた所"},
     "「着いた所」の better に、lower (小さいほど良い) か higher"),
    ({**SADDLE, "best": "着いた所"},
     "best を消すか、別の測る値を書いてください。"),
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
    errors = definition_errors({**LAYOUT, "measures": {}, **change})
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


# 式の中で重み w を学習する定義. fit は学習の誤差で, 繰り返しの中と, 学習した
# 後の両方で使う
INSIDE = {
    "constants": {"x": "normal(6, 1)", "y": "sin(2 * x)", "xv": "normal(9, 1)",
                  "s": "normal(1, 4)"},
    "unknowns": {"v": {"shape": [4]}},
    "values": {"z": "x @ w", "both": "stack(sin(z), tanh(z), dim=2)",
               "out": "both[:, :, 1] @ v", "fit": "mean((out - y[:, 0])^2)",
               "last": "x @ w[-1]", "late": "z[-1]", "louder": "out * rate",
               "pace": "1 / (1 + step)", "paced": "z * pace",
               "whole": "sum(w)", "mixed": "whole + w[-1, 0, 0]"},
    "loops": {
        "学習": {"steps": 5, "state": {
            "w": {"start": "s", "next": "w - 0.1 * d(fit, w)"},
            "rate": {"start": "0.5", "next": "0.9 * rate"}
        }},
        "続き": {"steps": 2, "state": {
            "q": {"start": "w[-1]", "next": "q + mean(w[0])"}
        }},
        "数える": {"steps": 2, "state": {
            "total": {"start": "sum(w)", "next": "total + 1"}
        }}
    }
}


@pytest.mark.parametrize(("text", "plain"), [
    # 1 歩分の値は, 繰り返しの中と同じ形のまま使う
    ("at(out, x=xv, w=w[-1])", "tanh(xv @ w[-1]) @ v"),
    ("at(fit, w=w[2])", "mean((tanh(x @ w[2]) @ v - y[:, 0])^2)"),
    ("at(out, w=0.5)", "tanh(x @ (0.5 + 0 * s)) @ v"),
    ("at(w - 0.1 * d(fit, w), w=w[3])", "w[4]"),
    ("at(louder, w=w[-1], rate=rate[1])", "0.45 * tanh(x @ w[-1]) @ v"),
    ("at(sum(w), w=w[-1])", "sum(w[-1])"),
    ("at(at(louder, rate=rate[1]), w=w[-1])", "0.45 * tanh(x @ w[-1]) @ v"),
    # 歩の番号を使う途中の量には, 番号も渡す
    ("at(pace * x, step=3)", "0.25 * x"),
    ("at(paced, w=w[-1], step=4)", "0.2 * x @ w[-1]"),
    ("at(paced, w=w[argmin(rate)], step=argmin(rate))", "x @ w[5] / 6"),
    ("at(at(paced, step=1.0), w=s)", "0.5 * x @ s"),
    # 歩の番号を選ぶ所と選ばない所を, 別の at に分けた式
    ("at(fit, w=s) + at(w[-1, 0, 0], w=s)",
     "mean((tanh(x @ s) @ v - y[:, 0])^2) + s[0, 0]"),
    # 別の繰り返しの歩を選んでも, w は 1 歩分の値になる
    ("at(total[-1], w=w[-1])", "sum(w[-1]) + 2"),
    # 全ての歩の値を渡すか, w の歩の番号を選ぶ式では, 全ての歩の値になる. 番号
    # は, w から計算した値に付けていてもよい
    ("at(z, w=2 * w)", "x @ (2 * w)"), ("at(last, w=2 * w)", "2 * last"),
    ("at(last, w=s)", "x @ s"), ("at(q[-1], w=s)", "s + 2 * mean(s)"),
    ("at(z[-1], w=s)", "x @ s"), ("at(late, w=s)", "x @ s"),
    ("at((2 * w)[-1], w=s)", "2 * s"),
    ("at(both[0, :, 1], w=s)", "tanh(x @ s)"),
    ("at(last + z[0], w=s)", "2 * x @ s"),
    ("at(z * reshape(rate, 6, 1, 1), w=2 * w)",
     "2 * z * reshape(rate, 6, 1, 1)")
])
def test_states_are_replaced_by_one_step(text: str, plain: str) -> None:
    """
    繰り返しの状態を 1 歩分の値に替えた式が, その値で直に書いた式と同じ形, 値,
    勾配になることを確かめる関数

    Parameters
    ----------
    text: str
        at を使う式
    plain: str
        直に書いた式

    Returns
    ----------
    None
    """
    composition = Composition({**INSIDE, "terms": {
        name: {"formula": f"sum(({formula})^2) + sum(v)"}
        for name, formula in (("差", text), ("直に", plain))
    }})
    joint = joint_of(composition, None, 0)
    torch.nn.init.normal_(joint.unknowns.scaled["v"],
                          generator=torch.Generator().manual_seed(0))
    scope, found = composition.scope(joint, {}), []
    for name in ("差", "直に"):
        value = composition.terms[name].formula.value(scope)
        found += [value, torch.autograd.grad(
            value, list(joint.parameters()), retain_graph=True,
            materialize_grads=True
        )[0]]
    assert torch.allclose(found[0], found[2])
    assert torch.allclose(found[1], found[3], atol=1e-6)
    replaced, wanted = (compute(parse_formula(formula, mixed=True), scope)
                        for formula in (text, plain))
    assert replaced.shape == wanted.shape
    assert torch.allclose(replaced, wanted, atol=1e-6)


@pytest.mark.parametrize(("text", "part"), [
    ("at(out, w=x)", "1 つの数か、1 × 4 の形の値を渡してください。"),
    # 1 歩だけの並びは, 全ての歩の数だけ並べると合計が倍になる
    ("at(out, w=w[-1:])",
     "at の w= に渡した値は、1 歩だけの並び (1 × 1 × 4) です。1 歩分の値は、"
     "w[-1:] でなく w[-1] のように、番号を 1 つ書いて選んでください。"),
    # 歩の番号を選ぶ所と選ばない所が, 1 つの at にある. 途中の量の中も調べて,
    # at の中に書いた名前で伝える (mixed のように 1 つの量の中に両方があると
    # きは, その量の式に書いた名前)
    *((f"at({formula}, w={value})",
       f"at で w を 1 歩分の値に替える式に、歩の番号を選ぶ {pick} と、番号を選"
       f"ばない {plain} の両方があります。別の at に分けて書いてください。例: "
       f"at({plain}, w=…) と at({pick}, w=…)。")
      for formula, value, pick, plain in (
          ("fit + sum(w[-1])", "w[-1]", "w[-1]", "fit"),
          ("sum(last) + sum(z)", "s", "last", "z"),
          ("sum(w[-1]) + sum(w)", "0.5", "w[-1]", "w"),
          ("whole + sum(w[-1])", "w[-1]", "w[-1]", "whole"),
          ("mixed", "w[-1]", "w[-1, 0, 0]", "w"))),
    # 一緒に進む状態が, 全ての歩の値のまま残っている
    *((f"at({formula}, w=w[-1])",
       "at で w を 1 歩分の値に替えた式の中で、rate は全ての歩の値のままです。"
       "rate=rate[-1] のように 1 歩分の値も渡すか、rate を使う所を at の外に"
       "書いてください。") for formula in ("louder", "sum(out) * rate")),
    ("at(paced, step=2)",
     "at で step の番号を決めた式の中で、w は全ての歩の値のままです。w=w[-1] "
     "のように 1 歩分の値も渡すか、w を使う所を at の外に書いてください。"),
    # 歩の番号の渡し忘れと, 番号でない値
    ("at(paced, w=w[-1])",
     "「pace」の式: step は、繰り返しの中だけで使う歩の番号 (0 から) です。"
     "繰り返しの外では、at(…, step=0) のように番号を渡してください。"),
    *((f"at(pace, step={value})",
       "at の step= には、歩の番号を 0 以上の整数 1 つで書いてください。")
      for value in ("-1", "0.5", "arange(3)"))
])
def test_wrong_steps_are_told(text: str, part: str) -> None:
    """
    繰り返しの状態を, 1 歩分の値と全ての歩の値のどちらに替えるのかが決まらない
    式を, 学習の前に直し方を伝えて止めることを確かめる関数

    Parameters
    ----------
    text: str
        at を使う式
    part: str
        エラーの文に含まれる文

    Returns
    ----------
    None
    """
    errors = definition_errors({**INSIDE, "terms": {
        "差": {"formula": f"sum(({text})^2)"}
    }})
    assert len(errors) == 1 and part in errors[0]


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
    rival, *_ = best_trial(composition, loaders_of(composition)["test"],
                           "test", 20, seed, torch.device("cpu"))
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
    assert all(math.isfinite(value) for value in found[0])


@pytest.mark.parametrize(("own", "named"), [
    (("u", "v"), True), (("u", "v"), False), (("速さ", "傾き"), True)
])
def test_outputs_of_model_are_drawn_by_name(
    tmp_path: Path, own: tuple, named: bool
) -> None:
    """
    2 つ以上の値を返すモデルでも学習の後の図まで残り, 題が, 式の側で付けた出力
    の名前になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own: tuple
        式の側で付けた出力の名前
    named: bool
        モデルが u と v の名前を付けて返すか

    Returns
    ----------
    None
    """
    first, second = own
    definition = {
        "places": {"x": [0, 1]}, "points": 32, "check_points": 32, "steps": 2,
        "models": {"flow": {"inputs": ["x"], "outputs": [first, second]}},
        "terms": {"連続": {"formula": f"d({first}, x) = {second}"},
                  "始め": {"formula": f"at({first}, x=0) = 1"}}
    }
    composer, run_dir = learn(tmp_path, definition,
                              {"flow": Flow(1, ("u", "v"), named)}, epochs=1)
    titles = [evaluation(run_dir, f"field_flow_{index}")["description"]
              for index in range(2)]
    assert titles == [f"学んだ {first} の値", f"学んだ {second} の値"]

    # 図の値は, 式の中の値と同じ
    rows = evaluation(run_dir, "field_flow_1")["rows"]
    composer.model.eval()
    scope = composer.composition.scope(
        composer.model, {"x": torch.tensor([[row["x"]] for row in rows])}
    )
    assert torch.allclose(torch.tensor([[row["value"]] for row in rows]),
                          scope[second], atol=1e-5)


@needs_mps
def test_loop_from_number_on_gpu(tmp_path: Path) -> None:
    """
    数だけの式で始めた繰り返しが, GPU でも学習できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {**CART, "trials": 2}, epochs=1,
                        device="mps")
    scope = composer.composition.scope(composer.model, {})
    assert scope["pos"].device.type == "mps" and len(scope["pos"]) == 51


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("mps", marks=needs_mps)
])
def test_fixed_model_is_shared_with_ema(tmp_path: Path, device: str) -> None:
    """
    EMA を使っても固定したモデルは複製されず, 学習の機器で検証できることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    device: str
        学習に使う機器

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [-1, 1]}, "points": 32, "check_points": 32, "steps": 2,
        "models": {"student": {}, "teacher": {"frozen": True}},
        "terms": {"まねる": {"formula": "mse(student(x), teacher(x))"}}
    }
    teacher = Net(1, 1)
    composer, _ = learn(tmp_path, definition,
                        {"student": Net(1, 1), "teacher": teacher}, epochs=1,
                        device=device, ema={"decay": 0.9})
    assert composer.model.fixed["teacher"] is teacher
    assert composer.ema_model.module.fixed["teacher"] is teacher
    assert next(teacher.parameters()).device.type == device


@pytest.mark.parametrize(("steps", "epochs"), [(1, 1600), (5, 320), (40, 40)])
def test_conditions_hold_with_any_steps(
    tmp_path: Path, steps: int, epochs: int
) -> None:
    """
    1 エポックの更新の回数に依らず, 条件を満たした答えになることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: int
        1 エポックの更新の回数
    epochs: int
        エポック数

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {**SHARING, "steps": steps, "trials": 2},
                       epochs=epochs, rate=5e-2, settle=True)
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert rows["費用"]["value"] == pytest.approx(1.358, abs=2e-3)
    assert max(rows[name]["worst"] for name in ("合計", "上限 0.7")) < 1e-3


@pytest.mark.parametrize(("epochs", "rate"), [(60, 2e-2), (8, 5e-2)])
def test_far_start_reaches_known_answer(
    tmp_path: Path, epochs: int, rate: float
) -> None:
    """
    条件を大きく破った所 (破った量 999) から始めても, 既知の答えに届くことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    epochs: int
        エポック数 (1 エポックの更新は 50 回)
    rate: float
        学習率

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"h": {"low": 0.05, "high": 5, "start": 0.1}},
        "terms": {"重さ": {"formula": "h"},
                  "たわみの上限": {"formula": "1 / h^3 <= 1"}},
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=epochs, rate=rate,
                       settle=True)
    assert solution(run_dir)["h"] == pytest.approx([1], abs=5e-3)


@pytest.mark.parametrize("scale", [1, 0.05])
def test_strength_stays_low_after_conditions_are_met(
    tmp_path: Path, scale: float
) -> None:
    """
    条件を満たした後は強さを上げず, 残りの式が小さくなり続けることを確かめる関
    数. 誰も道を替えたくない車の割り振りで, 答えは全員が 3 本目の道を通る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    scale: float
        小さくする式の大きさ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"shape": [3], "low": 0, "high": 1}},
        "terms": {
            "時間": {"formula": "0.8 * ((p[0] + p[2])^2 + (p[1] + p[2])^2) "
                              "+ 1.8 * (p[0] + p[1])", "weight": scale},
            "合計": {"formula": "sum(p) = 1", "weight": 10}
        },
        "steps": 50
    }
    composer, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                              settle=True)
    assert solution(run_dir)["p"] == pytest.approx([0, 0, 1], abs=5e-3)
    # 満たした後も上げ続けると, 小さくする式の大きさの 11,000 倍になる
    assert composer.model.pressures["合計"].strength < 3000 * scale


def test_gradient_limit_follows_other_terms(tmp_path: Path) -> None:
    """
    勾配を割る大きさと, 割った後のノルムの上限は, 条件ごとの乗数を使う課題だけ
    で決め, 小さくする式に何倍を掛けても上限が同じになることを確かめる関数. 書
    いた上限と LBFGS は変えず, 決めた上限は config に残さない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    small, free = copy.deepcopy(SHARING), copy.deepcopy(SHARING)
    small["terms"]["費用"]["weight"] = 0.01
    fading = copy.deepcopy(SHARING)
    fading["terms"]["費用"]["formula"] = (
        f"(1 - progress) * ({SHARING['terms']['費用']['formula']})"
    )
    free["terms"] = {"費用": SHARING["terms"]["費用"]}
    # 費用の勾配のノルムは, 範囲を -1 から 1 に直した値で 3.12 から 3.30
    unit = learn(tmp_path / "基準", SHARING, epochs=1)[0].unit
    limit = pytest.approx(3.2 / unit, rel=0.03)
    cases = {
        "条件がある": (SHARING, {}, limit, unit),
        "費用が小さい": (small, {}, limit, pytest.approx(0.01 * unit)),
        "費用が途中で消える": (fading, {}, limit, unit),
        "条件が無い": (free, {}, None, 1),
        "上限を書いた": (SHARING, {"grad_clip_norm": 7.0}, 7, 1),
        "LBFGS": (SHARING, {"optimizer": "LBFGS"}, None, 1)
    }
    for name, (definition, options, wanted, size) in cases.items():
        composer, _ = learn(tmp_path / name, definition, epochs=1, **options)
        assert composer.max_grad_norm == wanted, name
        assert composer.unit == size, name
        assert composer.trainer_cfg.grad_clip_norm == (
            options.get("grad_clip_norm")
        ), name


@pytest.mark.parametrize("part", ["モデル", "データ", "乱数", "動かすもの"])
def test_steady_conditions_hold_beside_other_terms(
    tmp_path: Path, part: str
) -> None:
    """
    モデル, データ, 乱数を使う式や, 動かすものを分けた式と一緒でも, いつも
    同じ条件は満たされることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    part: str
        一緒に使うもの

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    definition, networks, tensors = copy.deepcopy(SHARING), None, None
    if part == "モデル":
        definition.update(places={"x": [0, 1]}, points=32, check_points=32,
                          models={"u": {}})
        definition["terms"]["モデル"] = {"formula": "u(x) = x"}
        networks = {"u": Net(1, 1)}
    elif part == "データ":
        tensors = {split: {"scale": 1 + 0.1 * torch.randn(128, 1)}
                   for split in ("train", "valid")}
        definition["terms"]["費用"]["formula"] = (
            "mean(scale) * sum(cost * p) + 0.1 * sum(p^2)"
        )
    elif part == "乱数":
        definition["terms"]["費用"]["formula"] += " + 0.01 * mean(normal(8))"
        definition["measures"] = {"乱数": {"formula": "mean(uniform(8))"}}
    else:
        definition["unknowns"]["y"] = {"low": -1, "high": 1}
        for name in ("費用", "合計", "上限 0.7"):
            definition["terms"][name]["moves"] = ["p"]
        definition["terms"]["相手"] = {
            "formula": "sum((y - p[1])^2)", "moves": ["y"]
        }
    composer, run_dir = learn(
        tmp_path, definition, networks, tensors=tensors, rate=2e-2,
        settle=True, epochs=600 if tensors else 60
    )
    assert composer.model.conditions == ["合計", "上限 0.7"]
    assert not composer.trainer_cfg.select_best
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert max(rows[name]["worst"] for name in ("合計", "上限 0.7")) < 5e-3
    assert solution(run_dir)["p"] == pytest.approx([0, 0.7, 0.3, 0], abs=0.02)


def test_moving_conditions_have_no_multiplier() -> None:
    """
    点, データ, 乱数, モデルのどれかを使う満たす式と, 学習の進み具合で条件の
    数が変わる式には, 途中の量と繰り返しを通して使う場合も, 条件ごとの乗数を
    持たせないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    formulas = {
        "同じ": "a = 1", "途中の同じ": "twice <= 1",
        "繰り返しの同じ": "s[-1] = 1", "点": "a * x = 1", "データ": "a * y = 1",
        "乱数": "a * noise(a) = 1", "モデル": "u(a) = 1", "途中の点": "far = 1",
        "一様な乱数": "a * uniform_noise(a) = 1", "進み具合": "a = progress",
        "途中の進み具合": "eased = 1", "繰り返しの進み具合": "q[-1] = 1",
        "増える条件": "b[:1 + int(2 * progress)] <= 1",
        "途中の乱数": "rough = 1", "途中のモデル": "made = 1",
        "繰り返しの乱数": "w[-1] = 1"
    }
    composition = Composition({
        "places": {"x": [0, 1]}, "unknowns": {"a": {}, "b": {"shape": [3]}},
        "models": {"u": {}},
        "values": {"twice": "2 * a", "far": "a * x", "made": "u(a)",
                   "rough": "a + normal(1)", "eased": "a * progress"},
        "loops": {
            "同じ": {"steps": 2, "state": {
                "s": {"start": "0", "next": "s + sum(twice)"}
            }},
            "揺れる": {"steps": 2, "state": {
                "w": {"start": "0", "next": "w + sum(rough)"}
            }},
            "進む": {"steps": 2, "state": {
                "q": {"start": "0", "next": "q + sum(eased)"}
            }}
        },
        "terms": {name: {"formula": formula}
                  for name, formula in formulas.items()}
    })
    steady = composition.steady_terms(["y"])
    kept = ["同じ", "途中の同じ", "繰り返しの同じ", "進み具合",
            "途中の進み具合", "繰り返しの進み具合"]
    assert steady == kept + ["増える条件"]
    joint = Joint({}, Unknowns(composition.settings["unknowns"], 0))
    ones = dict.fromkeys(steady, 1.0)
    add_multipliers(composition, joint, Scales(ones, ones, 1.0, 1.0))
    assert joint.conditions == kept


def test_measures_are_tried_at_the_end_of_training() -> None:
    """
    測る式は進み具合が 1 のときだけ計算するので, 学習の始めに計算できない式で
    も, 学習の前に断らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"shape": [4]}},
        "terms": {"差": {"formula": "mean((p - progress)^2)"}},
        "measures": {"割合": {"formula": "mean(p) / progress"},
                     "前半": {"formula": "mean(p[:int(4 * progress)])"}}
    }
    assert definition_errors(definition) == []
    definition["measures"]["割合"]["formula"] = "mean(p) / (1 - progress)"
    errors = definition_errors(definition)
    assert len(errors) == 1 and "(progress が 1 のとき)" in errors[0]


def test_condition_that_grows_is_kept(tmp_path: Path) -> None:
    """
    学習の前半で少しずつ増やした合計を, 破った量の 2 乗だけでは守れない重みで
    も, 終わりに守れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "unknowns": {"p": {"shape": [2], "low": 0, "high": 1}},
        "terms": {"費用": {"formula": "p[0]^2 + 3 * p[1]^2"},
                  "合計": {"formula": "sum(p) = min(2 * progress, 1)"}}
    }, rate=1e-2, settle=True, epochs=60)
    assert composer.model.conditions == ["合計"]
    rows = {row["name"]: row for row in evaluation(run_dir, "terms")["rows"]}
    assert rows["合計"]["worst"] < 5e-3
    assert solution(run_dir)["p"] == pytest.approx([0.75, 0.25], abs=0.05)


def test_one_sided_range_is_kept_from_start() -> None:
    """
    下限か上限の片方だけを書いた求める値と, 比べる相手が, 始めから範囲の中に
    あることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = {
        "low": {"shape": [200], "low": 2}, "high": {"shape": [200], "high": 2},
        "both": {"shape": [200], "low": 1, "complex": True}
    }
    values = Unknowns(settings, 0).actual()
    assert values["low"].min() >= 2 >= values["high"].max()
    assert min(values["both"].real.min(), values["both"].imag.min()) >= 1

    # 範囲の中の最小は 18. 範囲の外の解は比べる相手に選ばない
    composition = Composition({
        "unknowns": {"s": {"shape": [2], "low": 0}},
        "terms": {"差": {"formula": "sum((s + 3)^2)"}}
    })
    rival, *_ = best_trial(composition, loaders_of(composition)["test"],
                           "test", 200, 0, torch.device("cpu"))
    assert rival["values"]["差"] >= 18


def test_rival_skips_values_that_cannot_be_calculated() -> None:
    """
    始めに試した解の値が計算できなくても, 計算できた解が比べる相手になること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"a": {"low": -1, "high": 1}},
        "terms": {"差": {"formula": "sum(a - log(a))"}}
    })
    for seed in range(6):
        rival, *_ = best_trial(composition, loaders_of(composition)["test"],
                               "test", 100, seed, torch.device("cpu"))
        assert rival["values"]["差"] == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize(("change", "part"), [
    ({"valid": None}, "train と、valid か test に分けて"),
    ({"train": None}, "(今は valid)"),
    ({"valid": {"x": (9, 1)}}, "検証のデータに y がありません"),
    ({"valid": {"x": (0, 1), "y": (0, 1)}}, "検証のデータが 0 件です"),
    ({"train": {"x": (70, 1), "y": (80, 1)}},
     "学習のデータの件数がそろっていません (x は 70 件、y は 80 件)"),
])
def test_mistakes_of_data_are_told(change: dict, part: str) -> None:
    """
    渡したデータの食い違いを, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        分割の名前から, 名前ごとの形 (None なら分割ごと渡さない)
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    shapes = {"train": {"x": (70, 1), "y": (70, 1)},
              "valid": {"x": (30, 1), "y": (30, 1)}, **change}
    tensors = {split: {name: torch.rand(shape)
                       for name, shape in values.items()}
               for split, values in shapes.items() if values}
    definition = {"models": {"u": {}},
                  "terms": {"差": {"formula": "u(x) = y"}}}
    errors = definition_errors(definition, {"u": Net(1, 1)}, tensors)
    assert any(part in message for message in errors), errors


def test_lost_values_name_the_formula(tmp_path: Path) -> None:
    """
    学習の途中で式の値を計算できなくなったら, その式の名前と, 式の中でよくある原
    因を伝え, データの欠損はデータを使う式だけで疑うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 回の更新で範囲の端の 1 に着き, 次の計算で 0 での割り算になる
    solved = {"unknowns": {"a": {"shape": [], "low": 0, "high": 1,
                                 "start": 0.9}},
              "terms": {"近い": {"formula": "-a"},
                        "引き換え": {"formula": "1 / (1 - a)^0.5 * 0"}}}
    with pytest.raises(ValueError) as caught:
        learn(tmp_path / "solved", solved, rate=1.0)
    message = str(caught.value)
    assert "の loss が nan になりました。「引き換え」の式の値を" in message
    assert "0 で割る所" in message and "求める値の範囲を狭めるか" in message
    assert "データ" not in message and "欠損" not in message

    # 式がデータを使うときは, 値を計算できなくなった式のデータだけを挙げる
    composition = Composition({
        "models": {"u": {}},
        "terms": {"差": {"formula": "mse(u(x), y)"},
                  "重み": {"formula": "mean(z^2)"}}
    })
    for lost, wanted in (
        (("差",), ("「差」の式の値", "データの x、y に欠損 (nan) か")),
        (("差", "重み"), ("「差」「重み」の式の値", "データの x、y、z に")),
        ((), ("式の合計の値", "データの x、y、z に"))
    ):
        outputs = {name: torch.tensor(math.nan if name in lost else 1.0)
                   for name in ("差", "重み")}
        text = nonfinite_text(composition, {**outputs, "batch_size": 16})
        assert all(words in text for words in wanted), text
        assert "求める値の範囲" not in text


@pytest.mark.parametrize(("change", "part"), [
    ({"terms": {"差": {"formula": "mean((u(x + normal(512, 1)) - x)^2)"}}},
     "「差」の式 (検証の 2,000 件)"),
    ({"terms": {"差": {"formula": "mean((u(x + normal(512, 1)) - x)^2)"}},
      "check_points": 512}, ""),
    ({"terms": {"差": {"formula": "mean(u(x)^2) + u(x)[100, 0]^2"}}}, ""),
    ({"terms": {"差": {"formula": "mean((u(x + normal(16, 1)) - x)^2)"}}},
     "「差」の式: 「x + normal(16, 1)」を計算できません"),
])
def test_formulas_are_tried_with_real_counts(change: dict, part: str) -> None:
    """
    件数に依る式を, 学習と検証で本当に使う件数で確かめる関数

    Parameters
    ----------
    change: dict
        定義に足す項目
    part: str
        伝える文の一部 (正しい定義では空)

    Returns
    ----------
    None
    """
    definition = {"places": {"x": [0, 1]}, "models": {"u": {}}, **change}
    errors = definition_errors(definition, {"u": Net(1, 1)})
    assert (errors == []) if not part else any(
        part in message for message in errors
    ), errors


@pytest.mark.parametrize(("change", "wanted"), [
    # 形の違い (途中の量で起きたら, 使う行の数に関わらず 1 回だけ)
    ({"values": {"強さ": "sum(w * sin(n * x), dim=1)"}},
     ["「強さ」の式: 「n * x」を計算できません (n の形は 4、x の形は 512 × "
      "1)。計算する 2 つの値の形が合いません (4 と 512 × 1)。軸の数をそろえて"
      "ください。例: 形が 4 の値を reshape(値, 1, 4) と書くと、形が 1 × 4 に"
      "なります。"]),
    ({"values": {"強さ": "x[:, 0]"}, "terms": {"差": {"formula": "強さ = x"}},
      "measures": {}},
     ["「差」の式: 「強さ = x」を計算できません (強さ の形は 512、x の形は "
      "512 × 1)。計算する 2 つの値の形が合いません (512 と 512 × 1)。軸の数を"
      "そろえてください。例: 形が 512 × 1 の値の後ろに [:, 0] を付けると、"
      "形が 512 になります。"]),
    ({"values": {"強さ": "mse(x, x[:, 0]) + sum(w)"}},
     ["「強さ」の式: 「mse(x, x[:, 0])」を計算できません (x の形は 512 × 1)。"
      "比べる 2 つの値の形が違います (512 × 1 と 512)。軸の数をそろえて"
      "ください。例: 形が 512 × 1 の値の後ろに [:, 0] を付けると、形が 512 "
      "になります。"]),
    # 件数を替えて使っても, 同じ行は 1 回だけ
    ({"values": {"強さ": "sum(w * sin(n * x), dim=1)", "点": "0 * w[:2]"},
      "terms": {"漏れ": {"formula": "sum(強さ^2)"},
                "端": {"formula": "at(強さ, x=0.5) = 点[0]"},
                "始": {"formula": "at(強さ, x=normal(2, 1)) = 0"}}},
     ["「強さ」の式: 「n * x」を計算できません (n の形は 4、x の形は 512 × "
      "1)。計算する 2 つの値の形が合いません (4 と 512 × 1)。軸の数をそろえて"
      "ください。例: 形が 4 の値を reshape(値, 1, 4) と書くと、形が 1 × 4 に"
      "なります。"]),
    # 途中の量が使う, ほかの途中の量と繰り返し
    ({"values": {"強さ": "倍率 * w", "倍率": "min(1, step / 1000)"}},
     ["「倍率」の式: step という名前がありません。使える名前: n、x、w、強さ、"
      "倍率、progress (学習の進み具合)。"]),
    ({"values": {"強さ": "v[-1] * w"}, "loops": {"動き": {
        "steps": 5, "state": {"v": {"start": "0", "next": "v + w[step]"}}
    }}},
     ["「v」の次の値: 「w[step]」を計算できません (w の形は 4)。[ ] の中の"
      "番号に当たる値がありません (番号 4、選ぶ並びの長さ 4)。番号は 0 から 3 "
      "までにしてください。"]),
    ({"values": {"強さ": "v[-1] * w"}, "loops": {"動き": {
        "steps": 5, "state": {"v": {"start": "q", "next": "v"}}
    }}},
     ["「v」の始めの値: q という名前がありません。使える名前: n、x、w、強さ、"
      "v、progress (学習の進み具合)。"]),
    ({"values": {"強さ": "sum(v) * w"}, "loops": {"動き": {
        "steps": 5, "state": {"v": {"start": "w", "next": "v[:3]"}}
    }}},
     ["「v」の次の値: 進める前と後で形が変わります (4 から 3)。"]),
    # モデルに渡す数
    ({"models": {"u": {}}, "values": {"強さ": "u(0) * w"}},
     ["「強さ」の式: モデル u に渡す値の数が合いません (1 つ)。2 つ (x、t) に"
      "してください。"]),
    ({"models": {"wide": {}}, "values": {"強さ": "wide(0) * w"}},
     ["「強さ」の式: 「wide(0)」を計算できません。数は 1 つずつ 1 × 1 の形で"
      "渡すので、モデル wide が受け取る形と合いません。p: [[0.5, 1.0]] の"
      "ように 1 件分の数を並べた値を作り、wide(p) と書いてください。"]),
    *(({"models": {name: {}}, "values": {"強さ": f"{text} * w"}},
       [f"「強さ」の式: 「{text}」を計算できません (n の形は 4)。整数だけの値"
        f"は番号として渡すので、モデル {name} が受け取る種類と合いません。量と"
        "して渡すときは、1.0 * 値 のように小数にしてください。"])
      for name, text in (("norm1", "norm1(n)"), ("norm1", "norm1(n[0])"),
                         ("wide", "wide(n[0])"))),
    ({"models": {"norm1": {}}, "values": {"強さ": "norm1(0) * w"}},
     ["「強さ」の式: 「norm1(0)」を計算できません。BatchNorm のあるモデルは、"
      "1 件だけでは計算できません。1 か所での値は、at(u, x=0) のように書いて"
      "ください。"]),
    *(({"models": {name: {}}, "values": {"強さ": f"{text} * w"}},
       [f"「強さ」の式: 「{text}」を計算できません (w の形は 4)。並び (形は "
        f"4) は 1 件分の数として渡すので、モデル {name} が受け取る形と"
        "合いません。点を並べるときは、1 点を 1 行にしてください。1 点が 1 つ"
        "の数なら、[[0.5], [1.0]] か reshape(並び, -1, 1) と書きます。"])
      for name, text in (("wide", "wide(w)"), ("u", "u(w, w)"),
                         ("u", "u(w, 0)"))),
    ({"models": {"u": {}}, "values": {"強さ": "u(w, x) * w"}},
     ["「強さ」の式: 「u(w, x)」を計算できません (w の形は 4、x の形は 512 × "
      "1)。並び (形は 4) は 1 件分の数として渡すので、モデル u が受け取る形と"
      "合いません。点を並べるときは、1 点を 1 行にしてください。1 点が 1 つ"
      "の数なら、[[0.5], [1.0]] か reshape(並び, -1, 1) と書きます。"])
])
def test_mistake_is_told_at_its_row(change: dict, wanted: list) -> None:
    """
    計算できない所を, 起きた行の名前, 式の部分, 直し方で伝えることを確かめる
    関数

    Parameters
    ----------
    change: dict
        定義に足す項目
    wanted: list
        伝える文の全て

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "constants": {"n": [0, 1, 2, 3]},
        "unknowns": {"w": {"shape": [4]}},
        "terms": {"漏れ": {"formula": "sum(強さ^2)"},
                  "明るさ": {"formula": "強さ[0] = 1"}},
        "measures": {"最大": {"formula": "max(abs(強さ))"}}, **change
    }
    networks = {name: network for name, network in {
        "u": Pair(), "wide": Net(2, 1), "norm1": Normed()
    }.items() if name in definition.get("models", {})}
    assert definition_errors(definition, networks) == wanted


@pytest.mark.parametrize(("text", "advice"), [
    # 座標から計算した値の微分
    *((text, "") for text in (
        "d(u, x)", "d(d(u, x), x)", "d(w, x, t)", "d(w(0, t), t)",
        "d(at(w, x=0), t)", "at(d(u, x), x=0)", "d(twice, x)", "d(u(p), p)",
        "d(at(u, x=t), t)", "d(s[-1], p)"
    )),
    # x を決めてから x で微分した値 (途中の量を通した場合も)
    ("d(u(0), x)", "x = 0 での傾きは at(d(u, x), x=0) と書いて"),
    ("d(u(0), x) - 2 * (u(0) - 2)", "at(d(u, x), x=0) と書いて"),
    ("d(u(0), x, x)", "at(d(u, x, x), x=0) と書いて"),
    ("d(w(0, t), x)", "at(d(w, x), x=0) と書いて"),
    ("d(free(0), x)", "at(d(free(x), x), x=0) と書いて"),
    ("d(at(u, x=0), x)", "at(d(u, x), x=0) と書いて"),
    ("d(left, x)", "x から計算した値を微分して"),
    ("d(edge, x)", "x から計算した値を微分して")
])
def test_slopes_that_are_always_zero_are_told(text: str, advice: str) -> None:
    """
    座標に依らない値の微分を, 条件, 小さくする式, 測る式, 途中の量のどこに
    書いても学習の前に伝え, ほかの微分は通すことを確かめる関数

    Parameters
    ----------
    text: str
        微分を使う式
    advice: str
        伝える直し方の一部 (正しい式では空)

    Returns
    ----------
    None
    """
    slope = text.split(" - ")[0]
    definition = {
        "places": {"x": [0, 1], "t": [0, 1]}, "points": 8, "check_points": 8,
        "unknowns": {"p": {"shape": [3]}},
        "models": {"u": {"inputs": ["x"]}, "w": {"inputs": ["x", "t"]},
                   "free": {}},
        "values": {"twice": "2 * u", "left": "u(0)", "edge": "at(u, x=0)"},
        "loops": {"動き": {"steps": 2, "state": {
            "s": {"start": "0", "next": "s + p[step]^2"}
        }}},
        "terms": {"基": {"formula": "mean(u^2 + w^2 + free(x)^2) + sum(p^2)"}}
    }
    networks = {"u": Net(1, 1), "w": Net(2, 1), "free": Net(1, 1)}
    for change in (
        {"terms": {**definition["terms"], "式": {"formula": f"{text} = 0"}}},
        {"terms": {**definition["terms"],
                   "式": {"formula": f"mean(({text})^2)"}}},
        {"measures": {"式": {"formula": f"mean({text})"}}},
        {"values": {**definition["values"], "式": text}}
    ):
        errors = definition_errors({**definition, **change}, networks)
        assert len(errors) == int(bool(advice)), errors
        assert not errors or (
            f" に依らないので、{slope} はいつも 0 です。" in errors[0]
            and advice in errors[0]
        ), errors


# 場所と時刻で決まる温度を, 決まった数や式の伝わり方で解く定義
FLOW = {
    "places": {"x": [0, 1], "t": [0, 1]}, "points": 8, "check_points": 8,
    "constants": {"k": 2.0, "table": [0.1, 0.2], "line": "linspace(0, 1, 8)"},
    "unknowns": {"a": {}, "p": {"shape": [8]}},
    "models": {"u": {"inputs": ["x", "t"]}, "w": {"inputs": ["x"]},
               "free": {}},
    "loops": {"動き": {"steps": 2, "state": {
        "s": {"start": "0", "next": "s + a^2"}
    }}},
    "terms": {"基": {
        "formula": "mean(u^2 + w^2 + free(x)^2) + sum(p^2) + a^2"
    }}
}


@pytest.mark.parametrize(("text", "values", "plain"), [
    # 決まった数, 求める 1 つの数, 表から選んだ 1 つの数
    ("d(k, x) * d(u, x) + k * d(u, x, x) = 1", {}, "k * d(u, x, x) = 1"),
    ("d(2 * k, x) * u + u = 1", {}, "u = 1"),
    ("d(a, x) * d(u, x) + a * d(u, x, x) = 1", {}, "a * d(u, x, x) = 1"),
    ("d(table[0], t) + u = 1", {}, "u = 1"),
    ("d(sum(line), x, x) - u = 1", {}, "-u = 1"),
    # 途中の量にした数と, ほかの座標だけで変わる値
    ("d(c, x) * d(u, x) + c * d(u, x, x) = 1", {"c": "3 * k"},
     "c * d(u, x, x) = 1"),
    ("d(c, x) * d(u, x) + d(c, t) * d(u, t) + c * u = 1",
     {"c": "1 + k * exp(-t)"}, "d(c, t) * d(u, t) + c * u = 1"),
    ("slope * d(u, x) + k * u = 1", {"slope": "d(k, x)"}, "k * u = 1"),
    # 学習の進み具合で大きさが変わる数
    ("d(c, x) * d(u, x) + c * u = 1", {"c": "(1 + progress) * k"},
     "c * u = 1"),
    ("mean((d(k, x) * d(u, x) + u)^2)", {}, "mean(u^2)")
])
def test_correct_zero_slopes_are_computed(
    text: str, values: dict, plain: str
) -> None:
    """
    数学として正しく 0 になる微分は止めずに伝え, その項を消した式と同じ値にな
    ることを確かめる関数

    Parameters
    ----------
    text: str
        0 になる微分を含む式
    values: dict
        途中の量
    plain: str
        0 になる項を消した式

    Returns
    ----------
    None
    """
    networks = {"u": Net(2, 1), "w": Net(1, 1), "free": Net(1, 1)}
    found = []
    for formula in (text, plain):
        definition = {**FLOW, "values": values, "terms": {
            **FLOW["terms"], "式": {"formula": formula}
        }}
        assert definition_errors(definition, networks) == []
        composition = Composition(definition)
        joint = joint_of(composition, networks, 0)
        places = {name: torch.linspace(0, 1, 8)[:, None] for name in "xt"}
        scope = composition.scope(joint, places)
        value = composition.terms["式"].formula.value(scope)
        found.append(float(value.detach()))
        if formula == text:
            errors, notes = zero_slopes(composition, [])
            assert errors == [] and len(notes) == 1
            assert "は、0 として計算します (" in notes[0]
    assert found[0] == pytest.approx(found[1])


@pytest.mark.parametrize(("text", "values", "part"), [
    # 0 が, 求めたかった傾きではない見込みの高い値
    ("d(w(0), x) * k + u = 1", {}, "at(d(w, x), x=0) と書いて"),
    ("d(w, t) + u = 1", {},
     "「式」の式: w は t を受け取らないので、d(w, t) はいつも 0 です。t でも"
     "変わる値にするなら、w の入力に t を足してください。変わらないのが正し"
     "ければ、この項を消してください。"),
    ("d(2 * c, t) + u = 1", {"c": "w(x)^2"}, "w は t を受け取らないので"),
    ("d(free(x), t) + u = 1", {}, "free の入力に t を足して"),
    ("d(free(0) + w, t) + u = 1", {}, "free(0) + w は t に依らないので"),
    ("d(at(t^2, t=0), t) + u = 1", {}, "at(t^2, t=0) は t に依らないので"),
    ("d(p, x) + u = 1", {}, "p は x に依らないので、d(p, x) はいつも 0"),
    ("d(line, x) + u = 1", {}, "line は x に依らないので、d(line, x) は"),
    ("d(line * t, x) + u = 1", {}, "line * t は x に依らないので"),
    ("d(s[-1], t) + u = 1", {}, "s[-1] は t に依らないので"),
    # 座標から計算した値での微分
    ("d(x, r) + u = 1", {"r": "sqrt(x^2 + t^2)"},
     "「式」の式: r は t と x から計算した値なので、d(x, r) は求められません。"
     "t と x での微分を使って書いてください。"),
    ("d(u, r) + u = 1", {"r": "2 * x"}, "r は x から計算した値なので"),
    # データの列は, 傾きが 0 とは限らない
    ("d(y, x) * d(u, x) + u = 1", {},
     "「式」の式: d(y, x) は求められません。y はデータの列なので、x によってど"
     "う変わるかが分かりません。x も y と同じデータの列にして、u(x) = y のよう"
     "にモデルを y に合わせる式を足し、d(u, x) と書いてください。"),
    ("d(c, x) + u = 1", {"c": "2 * y"}, "u(x) = y のようにモデルを"),
    # 0 にすると, 学習する値が残らない式
    ("d(k, x) = 0", {},
     "「式」の式: d(k, x) は 0 です (k は x に依らない値です)。0 にすると式に"
     "学習する値が残らないので、学習できません。式を確認してください。k を x "
     "によって変わる値にしたいときは、k を x の式かモデルで書いてください。"),
    ("d(k, x) * d(u, x) = 1", {}, "学習する値が残らないので"),
    ("d(k * t^2, x) * u = 1", {}, "k * t^2 の中に x の式かモデルを入れて"),
    ("mean((d(a, x) * u)^2)", {}, "学習する値が残らないので"),
    ("slope * u = 1", {"slope": "d(k, x) / 2"}, "学習する値が残らないので")
])
def test_doubtful_zero_slopes_still_stop(
    text: str, values: dict, part: str
) -> None:
    """
    0 になっても書いた人の意図と違う見込みの高い微分は, 学習の前に止めることを
    確かめる関数

    Parameters
    ----------
    text: str
        微分を使う式
    values: dict
        途中の量
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    definition = {**FLOW, "values": values, "terms": {
        **FLOW["terms"], "式": {"formula": text}
    }}
    tensors = {split: {"y": torch.rand(8, 1)} for split in ("train", "valid")}
    networks = {"u": Net(2, 1), "w": Net(1, 1), "free": Net(1, 1)}
    errors = definition_errors(definition, networks, tensors)
    assert len(errors) == 1 and part in errors[0], errors


def test_zero_slope_is_told_in_the_result(tmp_path: Path) -> None:
    """
    決まった数の微分を含む式のまま解け, 0 とした所が学習の警告と結果の説明に残
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 両端が 0 度で, 一様に温める棒. 答えは x (1 - x) / 4
    definition = {
        "places": {"x": [0, 1]}, "constants": {"k": 2.0},
        "unknowns": {"a": {}}, "values": {"u": "a * x * (1 - x)"},
        "terms": {"つり合い": {
            "formula": "d(k, x) * d(u, x) + k * d(u, x, x) = -1"
        }}, "points": 16, "check_points": 16
    }
    with pytest.warns(UserWarning, match="「つり合い」の式の d.k, x. は、0"):
        composer, run_dir = learn(tmp_path, definition, rate=5e-2, epochs=20)
    peak = float(composer.model.unknowns.actual()["a"].detach())
    assert peak == pytest.approx(0.25, abs=1e-3)
    found = next(item for item in load_evaluations(run_dir)
                 if item["name"] == "terms")
    assert "d(k, x) は、0 として計算します (k は x に依らない値です)" in (
        found["description"]
    )


def test_last_small_batch_is_checked() -> None:
    """
    データの最後の少ない回で計算できない式を見つけ, 1 回の件数を config から
    読むことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = {split: {"x": torch.rand(96, 1)} for split in ("train", "valid")}
    definition = {"models": {"u": {}}, "terms": {
        "差": {"formula": "mean((u(x) + normal(48, 1))^2)"}
    }}
    config = {"data": {}, "optimizer": {"name": "Adam"},
              "trainer": {"early_stopping": {"use": False}}}
    networks = {"u": Net(1, 1)}
    for size, part in ((48, ""), (72, "「差」の式: "), ("大", "batch_size に")):
        config["data"]["batch_size"] = size
        errors = definition_errors(definition, networks, tensors, None,
                                   OmegaConf.create(config))
        assert len(errors) == int(size != 48), errors
        assert not errors or part in errors[0]

    # 始めの回だけ件数が合う場合
    config["data"]["batch_size"] = 48
    for split in tensors:
        tensors[split]["x"] = torch.rand(60, 1)
    errors = definition_errors(definition, networks, tensors, None,
                               OmegaConf.create(config))
    assert "「差」の式 (学習の 12 件)" in errors[0], errors


def test_lone_row_is_left_out_only_in_training(tmp_path: Path) -> None:
    """
    最後に 1 件だけ余る件数でも BatchNorm のあるモデルを学習でき, 検証では全て
    の件を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = {"x": torch.arange(129.0).reshape(-1, 1)}
    for shuffle, counts in ((True, [64, 64]), (False, [64, 64, 1])):
        batches = Batches(values, 64, shuffle)
        assert [len(batch["x"]) for batch in batches] == counts
        assert len(batches) == len(counts)
    assert len(Batches(values, 1, True)) == 129
    assert len(Batches({"x": values["x"][:1]}, 64, True)) == 1
    tensors = {split: {"x": torch.rand(65, 1), "y": torch.rand(65, 1)}
               for split in ("train", "valid")}
    definition = {"models": {"u": {}},
                  "terms": {"差": {"formula": "u(x) = y"}}}
    learn(tmp_path, definition, {"u": Normed()}, tensors=tensors, epochs=2)


def test_check_leaves_model_and_random_numbers() -> None:
    """
    学習の前の確認が, BatchNorm の平均と分散, 学習か評価かの状態, 乱数の続きを
    変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    network = Normed().eval()
    before = copy.deepcopy(network.state_dict())
    definition = {"places": {"x": [0, 1]}, "models": {"u": {}},
                  "terms": {"差": {"formula": "u(x) = noise(x)"}}}
    torch.manual_seed(0)
    wanted = torch.rand(3)
    torch.manual_seed(0)
    assert definition_errors(definition, {"u": network}) == []
    assert torch.equal(torch.rand(3), wanted)
    assert not network.training
    for name, value in network.state_dict().items():
        assert torch.equal(value, before[name]), name


@pytest.mark.parametrize(("models", "moves", "part"), [
    ({"u": {}, "w": {}}, None, "モデル「w」は、どの式を小さくしても変わらず"),
    ({"u": {}, "w": {"frozen": True}}, None,
     "モデル「w」は、どの式にも出てきません"),
    ({"u": {}, "w": {"follows": "u"}}, None,
     "モデル「w」は、どの式にも出てきません"),
    ({"u": {}, "w": {"follows": "u", "rate": 2}}, None, "rate は、0 より"),
    ({"u": {"frozen": True}, "w": {"follows": "u"}}, None,
     "u は固定したモデルなので"),
    ({"u": {}, "w": {"frozen": True}}, ["u", "w"], "moves から消して"),
    ({"u": {}, "wide": {"follows": "u"}}, None, "作りが違います"),
    ({"u": {"inputs": "x"}}, None, "名前を並べて書いてください (x)"),
])
def test_mistakes_of_models_are_told(
    models: dict, moves: Optional[list], part: str
) -> None:
    """
    使わないモデルと, 固定や追いかけ方の書き間違いを伝えることを確かめる関数

    Parameters
    ----------
    models: dict
        モデルの行
    moves: Optional[list]
        式で動かすもの
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    definition = {"places": {"x": [0, 1]}, "models": models, "terms": {
        "差": {"formula": "u(x) = x", "moves": moves}
    }}
    networks = {"u": Net(1, 1), "w": Net(1, 1), "wide": Net(1, 1, 64)}
    errors = definition_errors(definition, networks)
    assert any(part in message for message in errors), errors


def test_settings_that_do_not_fit_formulas_are_refused(tmp_path: Path) -> None:
    """
    式と一緒には使えない学習の設定を, 確認でも学習の始めでも断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(AssertionError, match="LBFGS を使えません"):
        learn(tmp_path / "moves", SADDLE, optimizer="LBFGS")
    with pytest.raises(AssertionError, match="早期終了を使えません"):
        learn(tmp_path / "stop", SHARING, early_stopping={"use": True})

    # 学習の途中で変わる式. 測る式だけが変わるときは断らない
    moving = {
        "unknowns": {"p": {"shape": [2]}}, "values": {"goal": "3 * progress"},
        "terms": {"差": {"formula": "sum((p - goal)^2)"}}
    }
    with pytest.raises(AssertionError, match="progress で変わる式 .差.*LBFGS"):
        learn(tmp_path / "curve", moving, optimizer="LBFGS")
    with pytest.raises(AssertionError, match="変わる式 .差.*早期終了を使えま"):
        learn(tmp_path / "early", moving, early_stopping={"use": True})
    fixed = {**moving, "terms": {"差": {"formula": "sum((p - 3)^2)"}},
             "measures": {"途中の差": {"formula": "sum(abs(p - goal))"}}}
    learn(tmp_path / "fixed", fixed, epochs=1, optimizer="LBFGS",
          early_stopping={"use": True})

    # 確認を通さずに学習を始めた場合
    folder = tmp_path / "moves"
    cfg, diff = load_project_config(str(folder), [])
    experiment = start_experiment(cfg, diff, str(folder))
    with pytest.raises(ValueError, match="LBFGS を使えません"):
        train_composition(cfg, experiment)

    # 監視する値を書いた config でも, 条件がある課題では最後の時点を使う
    composer, _ = learn(tmp_path / "last", SHARING, epochs=2,
                        monitor="valid/費用")
    assert not composer.trainer_cfg.select_best


def test_best_is_allowed_with_equations(tmp_path: Path) -> None:
    """
    方程式を満たす式を持つモデルの課題では, 正解とのずれで最良の時点を選べる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {**HEAT, "best": "相対誤差"},
                        {"u": Net(2, 1)}, epochs=1)
    assert composer.trainer_cfg.monitor == "valid/相対誤差"
    assert composer.trainer_cfg.select_best


def test_results_are_saved_without_gradient(tmp_path: Path) -> None:
    """
    学習の後の図と繰り返しの記録が, 勾配を求めるための値をメモリに残さない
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
        "places": {"x": [0, 1]}, "points": 16, "check_points": 16, "steps": 1,
        "models": {"u": {"inputs": ["x"]}},
        "loops": {"動き": {"steps": 3, "state": {
            "s": {"start": "x", "next": "s + 0.1 * u(s)"}
        }}},
        "terms": {"着く": {"formula": "s[-1] = 1"}}
    }
    composer, _ = learn(tmp_path, definition, {"u": Net(1, 1)}, epochs=1)
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: kept.append(value) or value, lambda value: value
    ):
        save_fields(composer.composition, composer, "test")
        save_paths(composer.composition, composer,
                   {"x": torch.rand(16, 1)}, "test")
    assert not kept


def test_fields_try_one_point_first(tmp_path: Path) -> None:
    """
    座標から画像を作るモデルには, 図にしない値のために何万もの点を渡さない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, {
        "places": {"a": [0, 1], "b": [0, 1]}, "points": 4, "check_points": 4,
        "steps": 1,
        "models": {"g": {"inputs": ["a", "b"]}, "u": {"inputs": ["a", "b"]}},
        "terms": {"差": {"formula": "mean(g**2) + mean(u**2)"}}
    }, {"g": Drawn(2, 64), "u": Net(2, 1)}, epochs=1)
    asked = {"g": [], "u": []}
    for name, sizes in asked.items():
        composer.model.networks[name].register_forward_pre_hook(
            lambda _, given, sizes=sizes: sizes.append(len(given[0]))
        )
    save_fields(composer.composition, composer, "test")
    assert asked == {"g": [1], "u": [1, 128 * 128]}


def test_definition_may_be_config() -> None:
    """
    読んだ config の compose を, 辞書に直さずに渡しても確かめられることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = OmegaConf.create(HEAT)
    assert definition_errors(definition, {"u": Net(2, 1)}) == []
    assert "compose には" in definition_errors(["terms"])[0]


def test_choices_are_learned_from_rewards(tmp_path: Path) -> None:
    """
    確率で選んだ番号の報酬だけから, 状況ごとの良い選び方を学べ, 検証では毎回
    同じ番号を引くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"状況の数": 3},
        "models": {"policy": {"inputs": ["状況"]}},
        "values": {
            "s": "randint(状況の数, 256)",
            "状況": "one_hot(s, 状況の数)",
            "手": "pick(policy)",
            "報酬": "where(手 == s + 1, 1, 0)",
            "選びやすさ": "log_softmax(policy)[arange(256), 手]"
        },
        "terms": {"方策": {
            "formula": "-mean((報酬 - mean(報酬)) * 選びやすさ)"
        }},
        "measures": {
            "当たり": {"formula": "mean(報酬)", "better": "higher",
                     "known": 1},
            "乱数": {"formula": "mean(pick(zeros(256, 5)))"}
        }
    }
    _, run_dir = learn(
        tmp_path, definition, {"policy": Net(3, 4)}, epochs=8, rate=1e-2
    )
    rows = [row.split(",") for row in
            (run_dir / "history.csv").read_text().splitlines()]
    columns = {name: [float(row[index]) for row in rows[1:]]
               for index, name in enumerate(rows[0]) if "valid/" in name}
    assert columns["valid/当たり"][-1] > 0.95
    assert len(set(columns["valid/乱数"])) == 1


def test_progress_moves_from_zero_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    progress が更新ごとに 0 から進み, 検証と結果では 1 になり, 途中から再開し
    ても続きの値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        使った値を記録するのに使う

    Returns
    ----------
    None
    """
    seen, make = [], Composition.scope

    def recorded(*args: object, **options: object) -> Scope:
        scope = make(*args, **options)
        seen.append(scope["progress"])
        return scope

    definition = {
        "unknowns": {"p": {"shape": [1], "start": 0}},
        "terms": {"差": {"formula": "sum((p - progress)^2)"}},
        "measures": {"終わりとの差": {"formula": "sum(abs(p - progress))"},
                     "始めとの差": {
                         "formula": "at(sum(abs(p - progress)), progress=0)"
                     }}, "steps": 5
    }
    monkeypatch.setattr(Composition, "scope", recorded)
    composer, run_dir = learn(tmp_path / "whole", definition, epochs=4,
                              accumulate_grad_batches=2)
    # 5 回の値を 2 回ずつ貯めるので, 1 エポックの更新は 3 回. 前の値は, 学習の
    # 前の確認で使ったもの
    training = [value for value in seen if value < 1]
    assert composer.global_step == 12
    assert training[-20:] == [
        (3 * epoch + step) / 12 for epoch in range(4)
        for step in (0, 0, 1, 1, 2)
    ]
    assert set(training[:-20]) == {0.0, 0.25, 0.5, 0.75}
    assert seen[-1] == 1
    row = evaluation(run_dir, "measures")["rows"][0]
    end = solution(run_dir)["p"][0]
    assert row["終わりとの差"] == pytest.approx(1 - end, abs=1e-5)
    assert row["始めとの差"] == pytest.approx(end, abs=1e-5)

    # 2 エポックで止めた続きは, 半分の所から始まる
    _, half = learn(tmp_path / "half", definition, epochs=2)
    seen.clear()
    learn(tmp_path / "again", definition, epochs=4,
          resume_from=str(half / "last.pt"))
    training = [value for value in seen if value < 1]
    assert training[-10:] == [step / 20 for step in range(10, 20)]
    assert set(training[:-10]) == {0.0, 0.25, 0.5, 0.75}


def test_valley_is_found_by_adding_difficulty(tmp_path: Path) -> None:
    """
    谷の多い関数でも, 凹凸を学習の進み具合に合わせて足すと, 一番深い谷に届く
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    found = {}
    for name, share in (("徐々に", "relu(2 * progress - 1)"),
                        ("始めから", "1")):
        _, run_dir = learn(tmp_path / name, {
            "unknowns": {"p": {"shape": [2], "start": [2.3, -3.2]}},
            "values": {"hard": share},
            "terms": {"高さ": {
                "formula": "sum(p^2 + 10 * hard * (1 - cos(2 * pi * p)))"
            }},
            "measures": {"深さ": {
                "formula": "sum(p^2 + 10 * (1 - cos(2 * pi * p)))", "known": 0
            }}
        }, rate=2e-2, settle=True, epochs=40)
        found[name] = evaluation(run_dir, "measures")["rows"][0]["深さ"]
    assert found["徐々に"] < 1e-3 < 5 < found["始めから"]


def test_rates_are_found_with_fit_inside(tmp_path: Path) -> None:
    """
    係数を最小 2 乗法で解きながら, 減る速さだけを学習すると, 観測した値を作っ
    た式の速さと係数に届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {
        "constants": {
            "t": "reshape(linspace(0, 3, 60), 60, 1)",
            "seen": "3 * exp(-1 * t) + 2 * exp(-4 * t)"
        },
        "unknowns": {"r": {"shape": [1, 2], "low": 0.1, "high": 10,
                           "log": True, "start": [[0.5, 8]]}},
        "values": {"parts": "exp(-t * r)", "w": "lstsq(parts, seen)"},
        "terms": {"差": {"formula": "log(mse(parts @ w, seen) + 1e-9)"}},
        "measures": {
            "速さの差": {"formula": "max(abs(r - stack(1, 4)))", "known": 0},
            "係数の差": {"formula": "max(abs(w[:, 0] - stack(3, 2)))"}
        }
    }, rate=2e-2, settle=True, epochs=60)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert max(row["速さの差"], row["係数の差"]) < 0.05
    assert row["速さの差_baseline"] > 0.5


@needs_mps
def test_equations_are_solved_on_gpu() -> None:
    """
    倍精度を使えない Mac の GPU の値でも, 連立方程式の解と勾配を計算できること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(6, 3, generator=generator)
    for text in ("solve(transpose(X) @ X, transpose(X) @ y)",
                 "lstsq(X, y, exp(s))", "lstsq(X, y, 0.1)"):
        found = []
        for device in ("cpu", "mps"):
            values = {
                "X": table.clone().to(device).requires_grad_(),
                "y": table[:, 0].sin().to(device), "s": torch.zeros(1)
            }
            answer = compute(parse_formula(text), Scope(values))
            assert answer.device.type == device
            answer.sum().backward()
            found.append((answer.cpu(), values["X"].grad.cpu()))
        for given, wanted in zip(*found):
            assert torch.allclose(given, wanted, atol=1e-5), text
