# 学ぶものの無い課題で, 書いた計算をそのまま行うことのテスト
import csv
import json
import math
from pathlib import Path
from typing import Optional

import pytest
import torch
import yaml

from ml_found import (
    load_evaluations, load_project_config, load_samples, start_experiment
)
from ml_found.compose import definition_errors, train_composition

# 5 つの町の間の道のりから, 0 番の町からの一番短い道のりを順に広げる
ROADS = [[0, 4, 1, 99, 99], [4, 0, 2, 1, 99], [1, 2, 0, 5, 99],
         [99, 1, 5, 0, 2], [99, 99, 99, 2, 0]]
SHORTEST = {
    "loops": {"広げる": {"steps": 5, "state": {"遠さ": {
        "start": "99 * (1 - one_hot(0, 5))",
        "next": "min(遠さ, min(reshape(遠さ, 5, 1) + 道, dim=0))"
    }}}},
    "measures": {"一番遠い町": {"formula": "遠さ[-1, 4]", "known": 6}},
    "uses": {"道のり": {"formula": "遠さ[-1]"}}
}


def calculate(
    folder: Path, definition: dict, given: Optional[dict] = None,
    tensors: Optional[dict] = None, faults: int = 0,
    row_names: Optional[dict] = None
) -> Path:
    """
    定義を config に書いて計算し, 実験のディレクトリを返す関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    definition: dict
        config の compose
    given: Optional[dict] = None
        毎回渡すデータ
    tensors: Optional[dict] = None
        分割ごとのデータ
    faults: int = 0
        計算の前の確認で見つかる, 直す所の数
    row_names: Optional[dict] = None
        使う値の表に並べる, 行の名前

    Returns
    ----------
    run_dir: Path
        実験のディレクトリ
    """
    for part in ("default", "experiment"):
        (folder / "configs" / part).mkdir(parents=True, exist_ok=True)
    (folder / "configs/default/train.yaml").write_text(yaml.safe_dump({
        "experiment": {"name": "compose", "device": "cpu", "seed": 3},
        "trainer": {"epochs": 20, "progress_bar": False,
                    "ema": {"decay": 0.9}, "early_stopping": {"use": True}},
        "compose": definition
    }, allow_unicode=True), encoding="utf-8")
    (folder / "configs/experiment/train.yaml").write_text("{}")
    cfg, diff = load_project_config(str(folder), [])
    errors = definition_errors(definition, None, tensors, given, cfg)
    assert len(errors) == faults, errors
    experiment = start_experiment(cfg, diff, str(folder))
    train_composition(cfg, experiment, None, tensors, given, None, row_names)

    return Path(experiment.run_dir)


@pytest.mark.parametrize("handed", [False, True])
def test_written_calculation_is_done_once(
    tmp_path: Path, handed: bool
) -> None:
    """
    求める値もモデルも無い課題を 1 回だけ計算し, 学習した課題と同じ形で残すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    handed: bool
        道の表を, 入れたデータとして渡すか

    Returns
    ----------
    None
    """
    definition = SHORTEST if handed else {
        **SHORTEST, "constants": {"道": ROADS}
    }
    given = {"道": torch.tensor(ROADS, dtype=torch.float32)}
    run_dir = calculate(tmp_path, definition, given if handed else None)

    status = json.loads((run_dir / "run.json").read_text())
    assert (status["status"], status["planned_epochs"],
            status["completed_epochs"]) == ("completed", 1, 1)
    assert (status["monitor"], status["best_epoch"]) == (
        "valid/一番遠い町", None
    )

    # 損失と比べる相手は無いので, 列も作らない
    lines = (run_dir / "history.csv").read_text().splitlines()
    assert lines == ["epoch,valid/一番遠い町", "1,6.0"]
    tables = {item["name"]: item for item in load_evaluations(run_dir)}
    assert "terms" not in tables
    assert tables["measures"]["rows"] == [
        {"一番遠い町": 6.0, "一番遠い町_known": 6.0}
    ]
    assert tables["measures"]["baseline"] is None
    assert "計算を 1 回だけ行いました。" in tables["measures"]["description"]
    assert tables["calculated"]["rows"] == [
        {"name": "一番遠い町", "formula": "遠さ[-1, 4]",
         "kind": "確認に使う値", "value": 6.0},
        {"name": "道のり", "formula": "遠さ[-1]",
         "kind": "学習の後に使う値", "value": None}
    ]
    assert not (run_dir / "solution.json").exists()

    use = next(item for item in load_samples(run_dir)
               if "道のり" in item["caption"])
    rows = (run_dir / "samples" / use["file"]).read_text().splitlines()[1:]
    assert [float(row.split(",")[-1]) for row in rows] == [0, 3, 1, 4, 6]


@pytest.mark.parametrize("divided", [False, True])
def test_calculated_rows_have_names(tmp_path: Path, divided: bool) -> None:
    """
    計算した表の行に, 計算に使ったデータの名前が並ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    divided: bool
        データを学習用と検証用に分けて渡すか (分けなければ, 毎回渡すデータ)

    Returns
    ----------
    None
    """
    spots = ["駅", "市場", "港", "学校", "公園"]
    names = {"町": {"町の名前": spots}}
    data = {"歩幅": torch.tensor([0.0, 3, 1, 4, 6])}
    uses = {"道のり": {"formula": "2 * 歩幅", "rows": "町"}}
    run_dir = calculate(tmp_path, {"uses": uses}, **({
        "tensors": {"train": data, "valid": data},
        "row_names": {"train": {}, "valid": names}
    } if divided else {"given": data, "row_names": names}))
    use = next(item for item in load_samples(run_dir)
               if item["file"].endswith(".csv"))
    path = run_dir / "samples" / use["file"]
    with open(path, encoding="utf-8-sig", newline="") as file:
        head, *rows = csv.reader(file)
    place = head.index("町の名前")
    assert [row[place] for row in rows] == spots
    assert [float(row[-1]) for row in rows] == [0, 6, 2, 8, 12]


@pytest.mark.parametrize("definition", [
    # 決まっている値, 途中の量, 範囲から引いた点のどれに乱数があっても同じ
    {"constants": {"z": "normal(20000)"},
     "measures": {"値": {"formula": "mean(relu(z))"}}},
    {"values": {"z": "normal(20000)"},
     "measures": {"値": {"formula": "mean(relu(z))"}}},
    {"places": {"x": [0, 1]}, "check_points": 20000,
     "measures": {"値": {"formula": "1.5958 * mean(x^2) * 0.75"}}}
])
def test_random_calculation_shows_its_spread(
    tmp_path: Path, definition: dict
) -> None:
    """
    乱数を使う計算は, 乱数を変えて計算した値の幅も残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    definition: dict
        config の compose (値はどれも 1 / sqrt(2 pi) になる)

    Returns
    ----------
    None
    """
    exact = 1 / math.sqrt(2 * math.pi)
    tables = {item["name"]: item for item in load_evaluations(
        calculate(tmp_path, definition)
    )}
    value = tables["measures"]["rows"][0]["値"]
    row, = tables["calculated"]["rows"]
    assert (row["name"], row["value"], row["count"]) == ("値", value, 5)
    assert row["lowest"] < row["mean"] < row["highest"]
    assert row["lowest"] <= value <= row["highest"]
    assert row["lowest"] - 0.01 < exact < row["highest"] + 0.01
    assert "乱数を変えて 5 回計算し" in tables["measures"]["description"]


@pytest.mark.parametrize(("definition", "part"), [
    ({"terms": {"高さ": {"formula": "mean(x^2)"}}, "places": {"x": [0, 1]}},
     "計算した値を見るだけなら、terms の式を measures に移して"),
    ({"places": {"x": [0, 1]}},
     "計算した値を見るだけなら、measures か uses に式を書いて"),
    ({"unknowns": {"a": {}}, "measures": {"値": {"formula": "a"}}},
     "小さくする式か、満たす式を 1 つ以上書いてください。")
])
def test_missing_goal_is_told(definition: dict, part: str) -> None:
    """
    計算だけの課題とみなせない書き方では, 直し方を伝えて止めることを確かめる関数

    Parameters
    ----------
    definition: dict
        config の compose
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    errors = definition_errors(definition)
    assert any(part in error for error in errors), errors


def test_lost_value_is_told_in_the_result(tmp_path: Path) -> None:
    """
    数にならない値は計算の前に伝え, 計算したときは空にして残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"a": [1.0, 0.0]},
        "measures": {"割合": {"formula": "sum(a / a)"},
                     "合計": {"formula": "sum(a)"}}
    }
    error, = definition_errors(definition)
    assert "「割合」の式の値が、有限の数になりません。" in error
    error, = definition_errors({
        "loops": {"山": {"steps": 99, "state": {
            "x": {"start": "2", "next": "x^2"}
        }}},
        "measures": {"高さ": {"formula": "x[-1]"}}
    })
    assert "「高さ」の式の値が、有限の数になりません。" in error
    assert "のように 1 回に足す量を小さくしてください。" in error
    assert error.endswith("その分だけ回数を増やしてください。")

    run_dir = calculate(tmp_path, definition, faults=1)
    table = next(item for item in load_evaluations(run_dir)
                 if item["name"] == "measures")
    assert table["rows"] == [{"割合": None, "合計": 1.0}]
    assert "「割合」は、NaN か無限大になりました。" in table["description"]


@pytest.mark.parametrize(("formula", "steps", "part"), [
    # 刻みが大きすぎて, 隣との差から決まる変化が回ごとに大きくなる計算
    ("熱", 2.0, "99 回のうち "),
    ("熱[-1]", 2.0, "その分だけ回数を増やしてください。"),
    ("mean(熱[-1]) * x", 2.0, "99 回のうち "),
    # 壊れる前の回だけを使う値と, 刻みの小さい計算は止めない
    ("熱[:3]", 2.0, None),
    ("熱", 0.2, None),
    # 全てが値にならないときは止め, 一部だけのときは図や表で伝える
    ("sqrt(-1 - arange(8))", 0.2, "0 で割る所や、log と sqrt"),
    ("1 / arange(8)", 0.2, None)
])
def test_lost_use_is_told_before_the_calculation(
    formula: str, steps: float, part: Optional[str]
) -> None:
    """
    計算だけの課題では, 学習の後に使う値しか書いていなくても, 値が大きくなりすぎ
    る計算を始める前に伝えることを確かめる関数

    Parameters
    ----------
    formula: str
        使う値の式
    steps: float
        1 回に進む時間の刻み
    part: Optional[str]
        伝える文の一部 (止めないなら None)

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"刻み": steps},
        "loops": {"進める": {"steps": 99, "state": {"熱": {
            "start": "one_hot(3, 8) * 1.0",
            "next": "熱 + 刻み * (roll(熱, 1) + roll(熱, -1) - 2 * 熱)"
        }}}},
        "uses": {"様子": {"formula": formula}}
    }
    if "x" in formula.split():
        definition["places"] = {"x": [0, 1]}
    errors = definition_errors(definition)
    if part is None:
        assert errors == []
    else:
        assert len(errors) == 1 and part in errors[0], errors
        assert "「様子」の式の値が、有限の数になりません。" in errors[0]


@pytest.mark.parametrize("handed", [False, True])
def test_lost_use_of_data_is_told(handed: bool) -> None:
    """
    入れたデータから始める計算でも, 値が大きくなりすぎることを始める前に伝えるこ
    とを確かめる関数

    Parameters
    ----------
    handed: bool
        始めの値を, 毎回渡すデータにするか (しなければ, 件ごとのデータ)

    Returns
    ----------
    None
    """
    start = torch.eye(8)[:6]
    definition = {
        "loops": {"進める": {"steps": 99, "state": {"熱": {
            "start": "初め",
            "next": "熱 + 刻み * (roll(熱, 1) + roll(熱, -1) - 2 * 熱)"
        }}}},
        "uses": {"様子": {"formula": "熱[-1]"}}
    }
    tensors, given = ({}, {"初め": start}) if handed else (
        {split: {"初め": start} for split in ("train", "valid")}, None
    )
    for steps, count in ((0.2, 0), (2.0, 1)):
        errors = definition_errors(
            {**definition, "constants": {"刻み": steps}}, None, tensors, given
        )
        assert len(errors) == count, errors
        assert all("99 回のうち " in error for error in errors)
