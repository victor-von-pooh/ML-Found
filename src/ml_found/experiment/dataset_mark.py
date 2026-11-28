import hashlib
import os
from pathlib import Path
import stat
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ml_found.config.source import relative_to_project
from ml_found.experiment.model_spec import CHUNK_BYTES, locate_spec

# データセットの場所を書く config の項目
DATASET_KEY = "data.dataset"

# データセットのディレクトリが持つ説明のファイルの名前
DATASET_FILE = "dataset.yaml"


def hash_file(path: Path) -> tuple[Optional[str], Optional[str]]:
    """
    普通のファイルの中身の sha256 を, 全体を持たずに求める関数

    Parameters
    ----------
    path: Path
        ファイルの場所 (リンクは辿る)

    Returns
    ----------
    sha256: Optional[str]
        中身の SHA-256 (16 進の小文字), 求められなかった場合は None
    reason: Optional[str]
        求められなかった理由 (missing, invalid, not_file, unreadable),
        求めた場合は None
    """
    # FIFO などで止まらないように, 開く前に普通のファイルかを確認
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except ValueError:
        return None, "invalid"
    except OSError:
        return None, "unreadable"
    if not stat.S_ISREG(info.st_mode):
        return None, "not_file"

    # 一定の大きさずつ読み, 読み込みの途中の誤りは読めないものとして扱う
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as file:
            while chunk := file.read(CHUNK_BYTES):
                digest.update(chunk)
    except (OSError, ValueError):
        return None, "unreadable"

    return digest.hexdigest(), None


def read_dataset_mark(cfg: DictConfig, project_dir: Path) -> Optional[dict]:
    """
    config の data.dataset のデータセットの印を求める関数

    出力先を作る前に呼ぶ. 求められない場合も例外を出さずに理由を記録に
    入れる. ML-Found は中身の形を確かめず, sha256 だけを残す

    Parameters
    ----------
    cfg: DictConfig
        学習に使う config
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    record: Optional[dict]
        source.yaml の dataset (path, status, sha256). data.dataset が無い,
        空, 文字でない, 参照を解決できない場合は None
    """
    # data はプロジェクトの項目なので, 場所として読めない値は null
    try:
        value = OmegaConf.select(
            cfg, DATASET_KEY, throw_on_resolution_failure=True
        )
    except OmegaConfBaseException:
        return None
    if not isinstance(value, str) or not value.strip():
        return None

    # 場所の書き方の確認 (読めない書き方は invalid)
    root = project_dir.resolve()
    record: dict[str, Any] = {"path": value, "status": None, "sha256": None}
    try:
        _, path, record["path"] = locate_spec(value, root)
        is_dir = os.path.isdir(path)
    except (OSError, ValueError, RuntimeError):
        record["status"] = "invalid"
        return record

    # ディレクトリは中の dataset.yaml, ファイル 1 つのデータセットは
    # そのファイルの中身
    target = path / DATASET_FILE if is_dir else path
    sha256, reason = hash_file(target)
    record["sha256"] = sha256
    record["status"] = "hashed" if reason is None else reason

    return record
