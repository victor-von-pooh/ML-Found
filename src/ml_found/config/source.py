import os
from pathlib import Path
import re
import sys
from typing import Any, Optional, Sequence
import weakref

from omegaconf import DictConfig, OmegaConf

# 実験の起動のしかたを書くファイルの名前
SOURCE_FILE = "source.yaml"

# source.yaml の形式のバージョン (項目の意味を変えるか消す場合に上げる)
SOURCE_FORMAT_VERSION = 1

# ML-Dashboard がジョブの識別子を渡す環境変数と, 識別子の形 (12 桁の 16 進数)
JOB_ENV = "ML_FOUND_JOB_ID"
JOB_PATTERN = re.compile(r"[0-9a-f]{12}")

# 読み込んだ config ごとの, default と experiment の絶対パスと上書き.
# DictConfig のハッシュは中身から求めるので, キーには id を使う
SOURCES: dict[int, dict] = {}


def remember_source(
    cfg: DictConfig, default_path: str, experiment_path: str,
    overrides: Optional[Sequence[str]]
) -> None:
    """
    config を作るのに使ったファイルと上書きを, config に結び付けて記録する関数

    Parameters
    ----------
    cfg: DictConfig
        作った config
    default_path: str
        default の config のパス
    experiment_path: str
        experiment の config のパス
    overrides: Optional[Sequence[str]]
        「項目=値」の上書き

    Returns
    ----------
    None
    """
    # 読み込んだ時点の作業ディレクトリから辿った絶対パスで保持
    key = id(cfg)
    SOURCES[key] = {
        "default": Path(default_path).expanduser().resolve(),
        "experiment": Path(experiment_path).expanduser().resolve(),
        "overrides": [str(item) for item in overrides or []]
    }

    # config が消えた後に同じ id の別の config と取り違えないように削除
    weakref.finalize(cfg, SOURCES.pop, key, None)


def read_job_id() -> Optional[str]:
    """
    環境変数 ML_FOUND_JOB_ID からジョブの識別子を読んで返す関数

    Returns
    ----------
    job: Optional[str]
        識別子の形に合う値. 値が無いか形に合わなければ None
    """
    value = os.environ.get(JOB_ENV)
    if value is None or JOB_PATTERN.fullmatch(value) is None:
        return None

    return value


def forget_job_id() -> None:
    """
    環境変数 ML_FOUND_JOB_ID を消す関数 (source.yaml を書けた後に呼ぶ)

    Returns
    ----------
    None
    """
    # 1 つのジョブが作る 2 つ目以降の実験に同じ識別子を書かないよう,
    # 形に関わらず消す
    os.environ.pop(JOB_ENV, None)


def relative_to_project(path: Path, project_dir: Path) -> str:
    """
    パスを, プロジェクトのディレクトリの中ならそこからの相対パスにする関数

    Parameters
    ----------
    path: Path
        絶対パス
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    relative: str
        プロジェクトの中なら相対パス, 外なら絶対パス (区切りは / )
    """
    # プロジェクトの外のパスは絶対パスのまま使用
    try:
        relative = path.relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        relative = path.as_posix()

    return relative


def script_path(project_dir: Path) -> Optional[str]:
    """
    実行したスクリプトのパスを取得する関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    script: Optional[str]
        スクリプトのパス (プロジェクトの中なら相対パス), 無ければ None
    """
    # ノートブックの sys.argv[0] はカーネルのもの, 引数の残りは秘密の値を
    # 含み得るので, どちらも不使用. 同じ名前の __main__ があればその絶対パス
    if "ipykernel" in sys.modules or not sys.argv:
        return None
    path = Path(sys.argv[0])
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if isinstance(main_file, str) and Path(main_file).name == path.name:
        path = Path(main_file)
    if not path.is_file():
        return None
    script = relative_to_project(path.resolve(), project_dir)

    return script


def build_source(
    cfg: DictConfig, project_dir: Path, model_spec: Optional[dict] = None,
    dataset: Optional[dict] = None, job: Optional[str] = None
) -> dict:
    """
    実験の起動のしかたをまとめる関数

    Parameters
    ----------
    cfg: DictConfig
        学習に使う config
    project_dir: Path
        プロジェクトのディレクトリ
    model_spec: Optional[dict] = None
        モデルの定義のコピーの記録 (path, status, sha256)
    dataset: Optional[dict] = None
        データセットの目印の記録 (path, status, sha256)
    job: Optional[str] = None
        実験を作ったジョブの識別子 (read_job_id)

    Returns
    ----------
    source: dict
        format_version, script, default, experiment, overrides, model_spec,
        dataset, job
    """
    # 読み込み関数が記録した情報を, プロジェクトからの相対パスに変換
    remembered = SOURCES.get(id(cfg))
    source: dict[str, Any] = {
        "format_version": SOURCE_FORMAT_VERSION,
        "script": script_path(project_dir),
        "default": None,
        "experiment": None,
        "overrides": None,
        "model_spec": None if model_spec is None else dict(model_spec),
        "dataset": None if dataset is None else dict(dataset),
        "job": job
    }
    if remembered is not None:
        source["default"] = relative_to_project(
            remembered["default"], project_dir
        )
        source["experiment"] = relative_to_project(
            remembered["experiment"], project_dir
        )
        source["overrides"] = list(remembered["overrides"])

    return source


def save_source(
    cfg: DictConfig, run_dir: str, project_dir: Path,
    model_spec: Optional[dict] = None, dataset: Optional[dict] = None,
    job: Optional[str] = None
) -> None:
    """
    実験の起動のしかたを source.yaml に保存する関数

    Parameters
    ----------
    cfg: DictConfig
        学習に使う config
    run_dir: str
        保存先のディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    model_spec: Optional[dict] = None
        モデルの定義のコピーの記録 (path, status, sha256)
    dataset: Optional[dict] = None
        データセットの目印の記録 (path, status, sha256)
    job: Optional[str] = None
        実験を作ったジョブの識別子 (read_job_id)

    Returns
    ----------
    None
    """
    # 既にある場合は, 分からない項目 (None) だけを今回の値で埋めて情報を保持
    path = Path(run_dir) / SOURCE_FILE
    source = build_source(cfg, project_dir, model_spec, dataset, job)
    if path.exists():
        existing = OmegaConf.to_container(OmegaConf.load(path))
        if isinstance(existing, dict):
            for key, value in existing.items():
                if value is not None or key not in source:
                    source[key] = value
            # バージョンは, 今回書く中身の形のバージョン
            source["format_version"] = SOURCE_FORMAT_VERSION

    # 上書きの値の ${...} を補間として扱わないように, 辞書のまま保存
    OmegaConf.save(OmegaConf.create(source), path)
