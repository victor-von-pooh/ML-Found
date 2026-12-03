import hashlib
import os
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

from ml_found.config.loader import load_project_config
from ml_found.config.source import save_source
from ml_found.experiment import dataset_mark
from ml_found.experiment.dataset_mark import read_dataset_mark
from ml_found.experiment.model_spec import read_model_spec
from ml_found.experiment.setup import start_experiment

# データセットの説明と表の見本 (中身は読まないので形は問わない)
DATASET_TEXT = "format_version: 1\nname: sample\n"
TABLE_TEXT = "id,value\n1,2\n"


def digest(text: str) -> str:
    """
    文字の SHA-256 を返す関数

    Parameters
    ----------
    text: str
        文字

    Returns
    ----------
    sha256: str
        UTF-8 にした中身の SHA-256 (16 進の小文字)
    """
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return sha256


def make_project(project: Path, data: str = "") -> Path:
    """
    config の data.dataset に場所を書いたプロジェクトを作る関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    data: str = ""
        default の config に書く data の YAML (空なら data を書かない)

    Returns
    ----------
    script: Path
        学習スクリプトのパス
    """
    # default, experiment, 学習スクリプトを用意
    default_dir = project / "configs" / "default"
    default_dir.mkdir(parents=True)
    (default_dir / "train.yaml").write_text(
        "experiment:\n  name: test\n  device: cpu\n  seed: 0\n" + data,
        encoding="utf-8"
    )
    experiment_dir = project / "configs" / "experiment"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "train.yaml").write_text("", encoding="utf-8")
    script = project / "train.py"
    script.write_text("", encoding="utf-8")

    return script


def run_start(
    project: Path, monkeypatch: pytest.MonkeyPatch, data: str = ""
) -> dict:
    """
    プロジェクトを作って start_experiment を呼び, source.yaml を返す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う
    data: str = ""
        default の config に書く data の YAML

    Returns
    ----------
    source: dict
        実験のディレクトリの source.yaml
    """
    script = make_project(project, data)
    monkeypatch.setattr("sys.argv", [str(script)])
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)
    cfg, diff = load_project_config(str(project))
    experiment = start_experiment(cfg, diff, str(project))
    source = OmegaConf.to_container(
        OmegaConf.load(experiment.run_dir / "source.yaml")
    )

    return source


def mark(value: object, project: Path) -> object:
    """
    data.dataset に場所を書いた config で目印を求める関数

    Parameters
    ----------
    value: object
        data.dataset の値
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    record: object
        source.yaml の dataset の記録 (dict か None)
    """
    cfg = OmegaConf.create({"data": {"dataset": value}})
    record = read_dataset_mark(cfg, project)

    return record


def test_directory_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ディレクトリのデータセットは中の dataset.yaml の sha256 が残ることを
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
    project = tmp_path / "project"
    (project / "datasets" / "a").mkdir(parents=True)
    (project / "datasets" / "a" / "dataset.yaml").write_text(
        DATASET_TEXT, encoding="utf-8"
    )
    source = run_start(
        project, monkeypatch, "data:\n  dataset: datasets/a\n"
    )
    assert source["format_version"] == 1
    assert source["dataset"] == {
        "path": "datasets/a", "status": "hashed",
        "sha256": digest(DATASET_TEXT)
    }


def test_file_dataset(tmp_path: Path) -> None:
    """
    dataset.yaml を持たないファイル 1 つのデータセットは, そのファイルの
    sha256 が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "table.csv").write_text(TABLE_TEXT, encoding="utf-8")
    assert mark("table.csv", tmp_path) == {
        "path": "table.csv", "status": "hashed",
        "sha256": digest(TABLE_TEXT)
    }

    # プロジェクトの外の絶対パスはそのまま記録
    other = tmp_path / "other"
    other.mkdir()
    (other / "dataset.yaml").write_text(DATASET_TEXT, encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    record = mark(str(other), project)
    assert record == {
        "path": other.resolve().as_posix(), "status": "hashed",
        "sha256": digest(DATASET_TEXT)
    }


@pytest.mark.parametrize("value", [None, "", "  ", 3, ["a"]])
def test_no_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    """
    data.dataset が無い, 空, 文字でない場合は null になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        sys.argv の差し替えに使う
    value: object
        data.dataset の値

    Returns
    ----------
    None
    """
    assert mark(value, tmp_path) is None
    assert read_dataset_mark(OmegaConf.create({}), tmp_path) is None
    assert read_dataset_mark(
        OmegaConf.create({"data": {"dataset": "${nope}"}}), tmp_path
    ) is None
    source = run_start(tmp_path / "project", monkeypatch)
    assert source["dataset"] is None


def test_unreadable_statuses(tmp_path: Path) -> None:
    """
    読めない場合に status で理由が分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 無い場所, dataset.yaml の無いディレクトリ
    (tmp_path / "empty").mkdir()
    assert mark("nosuch", tmp_path) == {
        "path": "nosuch", "status": "missing", "sha256": None
    }
    assert mark("empty", tmp_path)["status"] == "missing"

    # dataset.yaml がディレクトリ
    (tmp_path / "odd" / "dataset.yaml").mkdir(parents=True)
    assert mark("odd", tmp_path)["status"] == "not_file"

    # 読む権限が無い (root は権限を無視するので対象外)
    locked = tmp_path / "locked.csv"
    locked.write_text(TABLE_TEXT, encoding="utf-8")
    locked.chmod(0)
    if not os.access(locked, os.R_OK):
        assert mark("locked.csv", tmp_path)["status"] == "unreadable"
    locked.chmod(0o600)

    # 場所として読めない書き方
    assert mark("bad\0name", tmp_path) == {
        "path": "bad\0name", "status": "invalid", "sha256": None
    }


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo が無い")
def test_fifo_not_opened(tmp_path: Path) -> None:
    """
    FIFO は開かずに not_file になる (読み込みで止まらない) ことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    os.mkfifo(tmp_path / "pipe")
    assert mark("pipe", tmp_path)["status"] == "not_file"


def test_link_followed(tmp_path: Path) -> None:
    """
    リンクのデータセットは辿って sha256 を求めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real"
    real.mkdir()
    (real / "dataset.yaml").write_text(DATASET_TEXT, encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    try:
        (project / "link").symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("シンボリックリンクを作れない")
    record = mark("link", project)
    assert record["status"] == "hashed"
    assert record["sha256"] == digest(DATASET_TEXT)


def test_read_old_source(tmp_path: Path) -> None:
    """
    dataset の欄が無い前の source.yaml があっても, 書き足せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "source.yaml").write_text(
        "format_version: 1\nscript: train.py\ndefault: null\n"
        "experiment: null\noverrides: null\nmodel_spec: null\n",
        encoding="utf-8"
    )
    cfg = OmegaConf.create({})
    save_source(cfg, str(tmp_path), tmp_path)
    source = OmegaConf.to_container(OmegaConf.load(tmp_path / "source.yaml"))
    assert source["script"] == "train.py"
    assert source["dataset"] is None


def test_dotdot_after_link(tmp_path: Path) -> None:
    """
    リンクの後の .. は求めずに書いた文字のまま記録し, 直前が無い .. は
    missing になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real" / "sub"
    real.mkdir(parents=True)
    (tmp_path / "real" / "d").mkdir()
    (tmp_path / "real" / "d" / "dataset.yaml").write_text(
        DATASET_TEXT, encoding="utf-8"
    )
    project = tmp_path / "project"
    (project / "d").mkdir(parents=True)
    (project / "d" / "dataset.yaml").write_text(
        "other: 1\n", encoding="utf-8"
    )
    try:
        (project / "link").symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("シンボリックリンクを作れない")

    # 正規化すると project/d (別の中身) になる
    assert mark("link/../d", project) == {
        "path": "link/../d", "status": "invalid", "sha256": None
    }

    # リンクと関係の無い .. は正規化して求める
    assert mark("d/../d", project) == {
        "path": "d", "status": "hashed", "sha256": digest("other: 1\n")
    }
    assert mark("nosuch/../d", project)["status"] == "missing"


def test_trailing_separator(tmp_path: Path) -> None:
    """
    末尾が区切りのファイルの場所は not_file になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "table.csv").write_text(TABLE_TEXT, encoding="utf-8")
    assert mark("table.csv/", tmp_path)["status"] == "not_file"
    assert mark("table.csv/.", tmp_path)["status"] == "not_file"
    assert mark("nosuch.csv/", tmp_path)["status"] == "missing"


def test_circular_project_link(tmp_path: Path) -> None:
    """
    プロジェクトの場所が循環したリンクでも例外を出さずに, 求めない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    loop = tmp_path / "loop"
    try:
        loop.symlink_to(loop)
    except OSError:
        pytest.skip("シンボリックリンクを作れない")
    # resolve が例外を出す Python では invalid, 出さない Python では
    # 開けないので unreadable か missing
    assert mark("a.csv", loop)["status"] in {
        "invalid", "unreadable", "missing"
    }
    cfg = OmegaConf.create({"model": {"spec": "m.yaml"}})
    assert read_model_spec(cfg, loop).record["status"] != "copied"


def test_chunked_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    大きいファイルを分割して読んでも sha256 が同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読み込みの大きさの差し替えに使う

    Returns
    ----------
    None
    """
    text = "0123456789" * 50
    (tmp_path / "big.csv").write_text(text, encoding="utf-8")
    monkeypatch.setattr(dataset_mark, "CHUNK_BYTES", 7)
    assert mark("big.csv", tmp_path)["sha256"] == digest(text)


def test_dataset_yaml_link_outside(tmp_path: Path) -> None:
    """
    dataset.yaml がプロジェクトの外へのリンクでも辿って求めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    outside = tmp_path / "outside.yaml"
    outside.write_text(DATASET_TEXT, encoding="utf-8")
    project = tmp_path / "project"
    (project / "d").mkdir(parents=True)
    try:
        (project / "d" / "dataset.yaml").symlink_to(outside)
    except OSError:
        pytest.skip("シンボリックリンクを作れない")
    record = mark("d", project)
    assert record["status"] == "hashed"
    assert record["sha256"] == digest(DATASET_TEXT)


def test_resumed_keeps_first(tmp_path: Path) -> None:
    """
    同じ実験のディレクトリに保存し直しても, 最初の dataset が残ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    table = tmp_path / "table.csv"
    table.write_text(TABLE_TEXT, encoding="utf-8")
    cfg = OmegaConf.create({"data": {"dataset": "table.csv"}})
    first = read_dataset_mark(cfg, tmp_path)
    save_source(cfg, str(tmp_path), tmp_path, None, first)
    table.write_text("changed\n", encoding="utf-8")
    second = read_dataset_mark(cfg, tmp_path)
    assert second["sha256"] != first["sha256"]
    save_source(cfg, str(tmp_path), tmp_path, None, second)
    source = OmegaConf.to_container(OmegaConf.load(tmp_path / "source.yaml"))
    assert source["dataset"] == first
