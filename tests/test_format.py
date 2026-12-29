import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Callable, Optional

import pytest
from omegaconf import OmegaConf
import torch
from torch import nn
import yaml

from ml_found.compose.again import AGAIN_FORMAT_VERSION
from ml_found.compose.portable import INDEX_FORMAT_VERSION
from ml_found.config.loader import load_project_config
from ml_found.config.source import JOB_ENV, SOURCE_FORMAT_VERSION
from ml_found.experiment.results import (
    SAMPLES_FORMAT_VERSION, load_evaluations, load_samples, save_evaluation,
    save_sample
)
from ml_found.experiment.setup import start_experiment
from ml_found.experiment.name import (
    NAME_FILE, NAME_FORMAT_VERSION, read_experiment_name,
    write_experiment_name
)
from ml_found.experiment.task import TASK_FORMAT_VERSION, load_task
from ml_found.rl import TRAJECTORY_FORMAT_VERSION, Trajectory, save_trajectory
from ml_found.training.finetune import TRAINED_WEIGHTS_VERSION
from ml_found.training.status import FORMAT_VERSION
from ml_found.training.trainer import Trainer
from test_compose import learn
from test_no_params import DistanceTrainer, make_model
from test_trainer import make_loader, regression_step

# 形の約束を書いた文書
FORMAT_DOC = Path(__file__).resolve().parents[1] / "docs" / "FORMAT.md"


def documented_keys(section: str) -> set[str]:
    """
    docs/FORMAT.md の節の表に書いた項目の名前を集める関数

    Parameters
    ----------
    section: str
        節の見出し (`### run.json` など)

    Returns
    ----------
    keys: set[str]
        表の 1 列目に `` で囲んで書いた名前
    """
    # 見出しから次の見出しまでの, 表の行の 1 列目の読み込み
    text = FORMAT_DOC.read_text(encoding="utf-8")
    body = text.split(section + "\n", 1)[1].split("\n#", 1)[0]
    keys = set()
    for line in body.splitlines():
        if not line.startswith("| `"):
            continue
        first = line.split("|")[1]
        keys.update(re.findall(r"`([^`]+)`", first))

    return keys


def run_project(
    project: Path, monkeypatch: pytest.MonkeyPatch,
    step: Optional[Callable] = regression_step,
    extra: str = "", model: Optional[nn.Module] = None,
    trainer_class: type = Trainer
) -> Path:
    """
    文書のとおりのプロジェクトを作り, 2 エポックの学習を流す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う
    step: Optional[Callable] = regression_step
        1 バッチの計算, step を上書きした Trainer の場合は None
    extra: str = ""
        default に加える YAML の内容
    model: Optional[nn.Module] = None
        学習するモデル, None の場合は nn.Linear(1, 1)
    trainer_class: type = Trainer
        使う Trainer のクラス

    Returns
    ----------
    run_dir: Path
        学習した実験のディレクトリ
    """
    # 必須の default と既定の experiment, 学習のスクリプトを用意
    (project / "configs" / "default").mkdir(parents=True)
    (project / "configs" / "experiment").mkdir(parents=True)
    (project / "configs" / "default" / "train.yaml").write_text(
        "experiment:\n  name: contract\n  device: cpu\n  seed: 0\n"
        "trainer:\n  epochs: 3\n" + extra,
        encoding="utf-8"
    )
    (project / "configs" / "experiment" / "train.yaml").write_text(
        "", encoding="utf-8"
    )
    script = project / "train.py"
    script.write_text("", encoding="utf-8")

    # 文書の起動のしかた (スクリプトと「項目=値」) で学習
    monkeypatch.setattr(
        "sys.argv",
        [str(script), "trainer.epochs=2", "trainer.progress_bar=false"]
    )
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)
    cfg, diff = load_project_config(str(project))
    experiment = start_experiment(cfg, diff, str(project))
    model = nn.Linear(1, 1) if model is None else model
    trainer = trainer_class(model, experiment, step)
    try:
        trainer.fit(make_loader(), make_loader())
    except RuntimeError:
        pass

    return experiment.run_dir


def test_run_directory_matches_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    実験のディレクトリが docs/FORMAT.md の形と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    run_dir = run_project(project, monkeypatch)

    # <output_dir>/<name>/<日付>/<時刻>/ の場所
    relative = run_dir.relative_to(project).as_posix()
    assert re.fullmatch(
        r"outputs/contract/\d{4}-\d{2}-\d{2}/\d{2}-\d{2}-\d{2}(_\d+)?",
        relative
    )

    # 学習を終えた実験に必ずあるファイルと, 学習中だけのファイル
    for name in (
        "config.yaml", "diff.yaml", "source.yaml", "train.log",
        "run.json", "history.csv", "model_summary.csv", "final_model.pt"
    ):
        assert (run_dir / name).is_file(), name
    assert not (run_dir / "progress.json").exists()

    # source.yaml の項目とバージョン
    source = OmegaConf.to_container(OmegaConf.load(run_dir / "source.yaml"))
    assert set(source) == documented_keys("### source.yaml")
    assert source["format_version"] == SOURCE_FORMAT_VERSION == 1
    assert source["script"] == "train.py"
    assert source["default"] == "configs/default/train.yaml"
    assert source["model_spec"] is None
    assert source["dataset"] is None
    assert source["job"] is None

    # run.json の項目とバージョン
    status = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert set(status) == documented_keys("### run.json")
    assert status["format_version"] == FORMAT_VERSION == 1
    assert status["status"] == "completed"

    # 学習の終了処理の心拍の項目 (fit を終えたときから書き, 同じプロセスの
    # 中なので running)
    heartbeat = json.loads(
        (run_dir / "heartbeat.json").read_text(encoding="utf-8")
    )
    assert set(heartbeat) == documented_keys("### heartbeat.json")
    assert heartbeat["state"] == "running"
    assert heartbeat["pid"] == status["pid"]

    # optimizers の 1 つの項目 (Scheduler を使わない場合の引数は null)
    assert set(status["optimizers"][0]) == {
        "name", "optimizer", "modules", "scheduler", "scheduler_params"
    }
    assert status["optimizers"][0]["scheduler_params"] is None

    # history.csv は epoch, lr と, 接頭辞の付いた指標の列
    with open(run_dir / "history.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for column in rows[0]:
        assert column in ("epoch", "lr") or re.match(
            r"(train|valid|train_eval)/", column
        ), column

    # model_summary.csv の列
    with open(run_dir / "model_summary.csv", encoding="utf-8") as file:
        header = next(csv.reader(file))
    assert header == [
        "name", "kind", "module", "shape", "dtype", "numel",
        "requires_grad", "same_as"
    ]

    # diff.yaml は . でつないだ名前ごとの, default と変えた後の値
    diff = OmegaConf.to_container(OmegaConf.load(run_dir / "diff.yaml"))
    assert diff["trainer.epochs"] == {"default": 3, "experiment": 2}

    # 書かなかった任意のファイルは無く, 読む側では分からないものの扱い
    for name in ("task.yaml", "name.yaml", "evaluations", "samples"):
        assert not (run_dir / name).exists(), name
    assert load_task(run_dir) is None
    assert read_experiment_name(run_dir) is None
    assert load_evaluations(run_dir) == []
    assert load_samples(run_dir) == []


def test_history_with_valid_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    検証の間隔を空けた history.csv が, 検証しないエポックの valid/ を空に
    する docs/FORMAT.md の形と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # 2 エポックで間隔 2 (エポック 2 だけ検証)
    run_dir = run_project(
        tmp_path / "project", monkeypatch,
        extra="  valid_every_n_epochs: 2\n"
    )

    # エポック 1 の valid/ は空, エポック 2 は値あり. 列の名前は同じ決まり
    with open(run_dir / "history.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert rows[0]["valid/loss"] == ""
    assert float(rows[1]["valid/loss"]) >= 0.0
    for column in rows[0]:
        assert column in ("epoch", "lr") or re.match(
            r"(train|valid|train_eval)/", column
        ), column


def test_run_without_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    パラメータを持たないモデルの実験のディレクトリが, docs/FORMAT.md の
    形 (optimizers は空のリスト, history.csv に train/ と lr が無い) と
    合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # 距離のモデルで 2 エポック (エポック数の警告は除外)
    with pytest.warns(UserWarning, match="trainer.epochs"):
        run_dir = run_project(
            tmp_path / "project", monkeypatch, step=None,
            model=make_model(), trainer_class=DistanceTrainer
        )

    # 学習を終えた実験に必ずあるファイル
    for name in (
        "config.yaml", "diff.yaml", "source.yaml", "train.log",
        "run.json", "history.csv", "model_summary.csv", "final_model.pt"
    ):
        assert (run_dir / name).is_file(), name

    # run.json の項目は同じで, optimizers は空のリスト
    status = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert set(status) == documented_keys("### run.json")
    assert status["status"] == "completed"
    assert status["optimizers"] == []

    # history.csv は epoch と valid/ の列だけ
    with open(run_dir / "history.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for column in rows[0]:
        assert column == "epoch" or column.startswith("valid/"), column


def test_trained_weights_match_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    trained_weights.pt の項目とバージョンが, docs/FORMAT.md と合うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # 1 つ目の層を凍結したモデルを学習し, 変わった重みだけを保存
    model = nn.Sequential(nn.Linear(1, 2), nn.Linear(2, 1))
    model[0].requires_grad_(False)
    run_dir = run_project(
        tmp_path / "project", monkeypatch, model=model,
        extra="  checkpoint:\n    final_trainable_only: true\n"
    )
    assert not (run_dir / "final_model.pt").exists()
    content = torch.load(run_dir / "trained_weights.pt", weights_only=True)
    section = "### trained_weights.pt"
    assert set(content) == documented_keys(section)
    assert content["format_version"] == TRAINED_WEIGHTS_VERSION == 1
    text = FORMAT_DOC.read_text(encoding="utf-8").split(section + "\n", 1)[1]
    assert f"形のバージョン ({TRAINED_WEIGHTS_VERSION})" in text.split("\n#")[0]

    # 残した重みと省いた重みを合わせるとモデルの全ての重みで, 省いた重みの
    # 記録の項目も文書のとおり
    assert set(content["model"]) == {"1.weight", "1.bias"}
    assert set(content["omitted"]) == {"0.weight", "0.bias"}
    row = next(
        line for line in text.splitlines() if line.startswith("| `omitted`")
    )
    for record in content["omitted"].values():
        assert set(record) == {"shape", "dtype", "sha256"}
        assert all(f"`{key}`" in row for key in record)


def test_failed_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習の途中のエラーで止まった実験のファイルが, docs/FORMAT.md の
    「いつあるか」と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # 2 エポック目の学習でエラーを出す 1 バッチの計算
    calls = {"train": 0}

    def failing_step(model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        5 回目の学習のバッチでエラーを出す 1 バッチの計算

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            x と y
        phase: str
            train または valid

        Returns
        ----------
        outputs: dict
            平均二乗誤差と MAE
        """
        # 1 エポックは 4 バッチなので, 2 エポック目の最初のバッチでエラー
        if phase == "train":
            calls["train"] += 1
            if calls["train"] > 4:
                raise RuntimeError("テストのエラー")
        outputs = regression_step(model, batch, phase)

        return outputs

    project = tmp_path / "project"
    run_dir = run_project(
        project, monkeypatch, failing_step,
        "  select_best: false\n"
    )

    # 状態は failed, ベストモデルを選ばない設定のベストは null
    status = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["select_best"] is False
    assert status["best_epoch"] is None
    assert status["completed_epochs"] == 1

    # 始めた後のファイルはあり, fit を終えたときに書くファイルは無し
    for name in (
        "config.yaml", "diff.yaml", "source.yaml", "train.log",
        "model_summary.csv"
    ):
        assert (run_dir / name).is_file(), name
    for name in ("history.csv", "final_model.pt", "progress.json"):
        assert not (run_dir / name).exists(), name


def test_optional_files_match_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    任意のファイル (task.yaml, evaluations, samples) が docs/FORMAT.md の
    形と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # ML-EDA のバージョン 2 の説明を置き, config の task からの読み込み
    dataset = tmp_path / "project" / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "format_version: 2\nname: pairs\nrole: predict\n"
        "target:\n  kind: mask\n  entries: [mask]\n"
        "  origin:\n    type: process\n    name: thresholding\n"
        "    settings: {level: 0.5}\n",
        encoding="utf-8"
    )
    run_dir = run_project(
        tmp_path / "project", monkeypatch,
        extra="task:\n  dataset: outputs/dataset\n  method: scratch\n"
    )

    # task.yaml の項目とバージョン. 全ての項目を書き, 欄も文書と同じ
    task = load_task(run_dir)
    keys = documented_keys("### task.yaml")
    assert set(task) <= keys
    assert set(task) == keys - {"type", "name", "settings"}
    assert set(task["target"]["origin"]) == {"type", "name", "settings"}
    assert set(task["base"]) == {"experiment", "weights"}
    assert set(task["dataset"]) == {"path", "name", "format_version"}
    assert task["format_version"] == TASK_FORMAT_VERSION == 1
    assert task["dataset"]["path"] == "outputs/dataset"

    # name.yaml の項目とバージョン (外のシステムが学習の後に書く)
    write_experiment_name(run_dir, "rain の列を足した")
    named = yaml.safe_load((run_dir / NAME_FILE).read_text(encoding="utf-8"))
    assert set(named) == documented_keys("### name.yaml")
    assert named["format_version"] == NAME_FORMAT_VERSION == 1

    # evaluations/<名前>.json の項目
    for name, extra in (("per_group", {"title": "組ごとの IoU", "x": "group",
                                       "kind": "curve", "draw": "points"}),
                        ("plain", {})):
        save_evaluation(run_dir, name, {"group": ["a"], "iou": [0.5]},
                        "test", **extra)
    evaluation, plain = (
        json.loads((run_dir / "evaluations" / f"{name}.json").read_text(
            encoding="utf-8"
        )) for name in ("per_group", "plain")
    )
    assert set(evaluation) == documented_keys("### evaluations")
    # title と draw は任意. 渡さなければ項目ごと書かない
    assert set(plain) == set(evaluation) - {"title", "draw"}

    # samples/index.json の項目と置き場所
    save_sample(run_dir, "note", "見本の文", epoch=5, title="作った文",
                partial=True)
    save_sample(run_dir, "plain", "見本の文", epoch=5)
    index = json.loads(
        (run_dir / "samples" / "index.json").read_text(encoding="utf-8")
    )
    assert list(index) == ["format_version", "samples"]
    assert index["format_version"] == SAMPLES_FORMAT_VERSION == 2
    titled, plain = index["samples"]
    assert set(titled) == documented_keys("### samples")
    # title と partial は任意
    assert set(plain) == set(titled) - {"title", "partial"}
    assert titled["partial"] is True
    assert (run_dir / "samples" / "note" / "epoch_0005.txt").is_file()


def test_task_dataset_version_matches_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    task.yaml の dataset.format_version に, 文書のとおりバージョン 1 (列の正解の
    データセット) を書けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う

    Returns
    ----------
    None
    """
    # 文書の dataset の行はバージョン 1, 2, 3 を書けると言う
    text = FORMAT_DOC.read_text(encoding="utf-8")
    body = text.split("### task.yaml\n", 1)[1].split("\n#", 1)[0]
    row = next(
        line for line in body.splitlines() if line.startswith("| `dataset`")
    )
    assert "1 以上の整数" in row
    assert "バージョン 1" in row and "2, 3" in row

    # config の task に辞書で書いたバージョン 1 をそのまま書く
    run_dir = run_project(
        tmp_path / "project", monkeypatch,
        extra=(
            "task:\n  role: generate\n  output: image\n"
            "  target: {kind: image, origin: {type: self}}\n"
            "  dataset: {path: outputs/faces, name: faces, "
            "format_version: 1}\n"
        )
    )
    task = load_task(run_dir)
    assert task["format_version"] == TASK_FORMAT_VERSION == 1
    assert task["dataset"] == {
        "path": "outputs/faces", "name": "faces", "format_version": 1
    }


def test_trajectory_files_match_format(tmp_path: Path) -> None:
    """
    軌跡の表と説明 (trajectories/) が docs/FORMAT.md の形と合うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 守りの結果のある 1 エピソードの軌跡
    trajectory = Trajectory()
    trajectory.start_episode(0, 3)
    trajectory.add([0.0, 1.0], 1, 1.0, False, False, "ok", [])
    trajectory.add([0.5, 1.5], None, None, False, False, "stop", ["範囲"])
    trajectory.end_episode()
    path = save_trajectory(tmp_path, "guarded", trajectory, epoch=2)
    assert path == tmp_path / "trajectories" / "guarded.csv"

    # 説明の項目とバージョン, 表の列は FORMAT.md の表の列の決まり
    info = json.loads(
        (tmp_path / "trajectories" / "guarded.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(info) == documented_keys("#### trajectories/<名前>.json")
    assert info["format_version"] == TRAJECTORY_FORMAT_VERSION == 1
    with open(path, encoding="utf-8", newline="") as file:
        header = next(csv.reader(file))
    assert header == info["columns"]
    documented = documented_keys("### trajectories")
    for column in header:
        name = re.sub(r"_\d+$", "_<番号>", column)
        assert name in documented


def test_formulas_match_format(tmp_path: Path) -> None:
    """
    式の値の定義の一覧 (formulas/index.json) と重みの置き方が
    docs/FORMAT.md の形と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # データから計算する値 (定義と重みが残る) と, 求めた数だけの値 (理由だけ)
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"x": torch.rand(8, 3, generator=generator)}
               for split in ("train", "valid")}
    _, run_dir = learn(tmp_path, {
        "unknowns": {"w": {"shape": [3]}},
        "terms": {"差": {"formula": "mean((x @ w - 1)^2)"}},
        "uses": {"重み": {"formula": "w"}, "予測": {"formula": "x @ w"}}
    }, tensors=tensors, epochs=1)
    index = json.loads(
        (run_dir / "formulas" / "index.json").read_text(encoding="utf-8")
    )
    assert index["format_version"] == INDEX_FORMAT_VERSION == 1
    assert index["weights"] == "weights.pt"
    documented = documented_keys("### formulas")
    assert all(set(item) == documented for item in index["formulas"])
    assert [item["name"] for item in index["formulas"]] == ["重み", "予測"]
    missing, left = index["formulas"]
    assert missing["spec"] is None and missing["reason"].endswith("。")
    assert left["spec"] == "2.yaml" and left["reason"] is None
    assert sorted(path.name for path in (run_dir / "formulas").iterdir()) == [
        "2.yaml", "index.json", "weights.pt"
    ]
    weights = torch.load(run_dir / "formulas" / "weights.pt",
                         weights_only=True)
    assert list(weights) == ["fixed.w"]


def test_again_matches_format(tmp_path: Path) -> None:
    """
    値を求め直すのに要るものの一覧 (again/index.json) と, 一緒に置くファイルが
    docs/FORMAT.md の形と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"x": torch.rand(8, 3, generator=generator)}
               for split in ("train", "valid")}
    parts = (("solved", ["w"]), ("terms", ["差", "範囲"]))
    for folder, formula, solvable in (
        ("measured", "mean((x @ w - 1)^2)", True),
        # 渡し直せる測定も数も無い課題
        ("plain", "mean((w - 1)^2)", False)
    ):
        (tmp_path / folder).mkdir()
        _, run_dir = learn(tmp_path / folder, {
            "unknowns": {"w": {"shape": [3]}},
            "terms": {"差": {"formula": formula}, "範囲": {"formula": "w <= 2"}}
        }, tensors=tensors if solvable else None, epochs=1)
        place = run_dir / "again"
        index = json.loads((place / "index.json").read_text("utf-8"))
        assert index["format_version"] == AGAIN_FORMAT_VERSION == 1
        documented = documented_keys("### again")
        if not solvable:
            assert set(index) == {"format_version", "reason"} < documented
            assert index["reason"].endswith("。")
            assert [path.name for path in place.iterdir()] == ["index.json"]
            continue
        assert set(index) == documented and index["reason"] is None
        for key, names in parts:
            assert [item["name"] for item in index[key]] == names
            assert all(set(item) == documented_keys(f"#### {key} の要素")
                       for item in index[key])
        assert sorted(path.name for path in place.iterdir()) == [
            "index.json", "settings.yaml", "weights.pt"
        ]
        weights = torch.load(place / index["weights"], weights_only=True)
        assert list(weights) == ["solved.w"]


def test_source_job_first_experiment_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    環境変数のジョブの識別子を, プロセスで最初の実験の source.yaml だけに
    書き, 書いた後は環境変数から消すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv と環境変数の差し替えに使う

    Returns
    ----------
    None
    """
    # 最初の実験だけが識別子を持ち, 環境変数は消える
    monkeypatch.setenv(JOB_ENV, "abc123def456")
    first = run_project(tmp_path / "first", monkeypatch)
    source = OmegaConf.to_container(OmegaConf.load(first / "source.yaml"))
    assert source["job"] == "abc123def456"
    assert JOB_ENV not in os.environ

    # 同じプロセスの 2 つ目の実験は null
    second = run_project(tmp_path / "second", monkeypatch)
    source = OmegaConf.to_container(OmegaConf.load(second / "source.yaml"))
    assert source["job"] is None


@pytest.mark.parametrize(
    "value",
    [
        "", "ABC123DEF456", "abc123def4567", "abc123def45", "abc123",
        "../x", "ghp_" + "a1" * 18
    ]
)
def test_source_job_rejects_other_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """
    識別子の形に合わない環境変数の値は書かずに null にし, 環境変数から
    消すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv と環境変数の差し替えに使う
    value: str
        環境変数の値

    Returns
    ----------
    None
    """
    monkeypatch.setenv(JOB_ENV, value)
    run_dir = run_project(tmp_path / "project", monkeypatch)
    source = OmegaConf.to_container(OmegaConf.load(run_dir / "source.yaml"))
    assert source["job"] is None
    assert JOB_ENV not in os.environ
    # 秘密の値に見える文字列も, source.yaml に残らない
    if value:
        text = (run_dir / "source.yaml").read_text(encoding="utf-8")
        assert value not in text


def test_source_job_digits_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数字だけの 12 桁の識別子も, 文字のまま source.yaml に書くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv と環境変数の差し替えに使う

    Returns
    ----------
    None
    """
    monkeypatch.setenv(JOB_ENV, "123456789012")
    run_dir = run_project(tmp_path / "project", monkeypatch)
    source = OmegaConf.to_container(OmegaConf.load(run_dir / "source.yaml"))
    assert source["job"] == "123456789012"


def test_source_job_kept_when_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    source.yaml を書く前の確認で start_experiment が止まったときは, 環境
    変数の値を残し, 次の実験に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv と環境変数の差し替えに使う

    Returns
    ----------
    None
    """
    monkeypatch.setenv(JOB_ENV, "abc123def456")
    with pytest.raises(ValueError, match="no_such"):
        run_project(
            tmp_path / "failed", monkeypatch, extra="requires: [no_such]\n"
        )
    assert os.environ[JOB_ENV] == "abc123def456"

    run_dir = run_project(tmp_path / "project", monkeypatch)
    source = OmegaConf.to_container(OmegaConf.load(run_dir / "source.yaml"))
    assert source["job"] == "abc123def456"
    assert JOB_ENV not in os.environ
