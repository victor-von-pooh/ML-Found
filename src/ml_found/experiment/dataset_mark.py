import hashlib
import os
from pathlib import Path
import stat
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ml_found.experiment.model_spec import (
    CHUNK_BYTES, TRAILING_SEPARATORS, check_climbs, locate_spec
)

# データセットの場所を書く config の項目
DATASET_KEY = "data.dataset"

# データセットのディレクトリが持つ説明のファイルの名前
DATASET_FILE = "dataset.yaml"


# 学習・評価の段階 (ML-Dashboard) の core/dataset_digest.py も同じ規則を持つ
# (進捗を返すときに PyTorch を読み込まないため. 変えるときは両方を直す)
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
    # FIFO で止まらない O_NONBLOCK で開き, 開いたものが普通の
    # ファイルかを確認 (確かめた後の入れ替えに備え, 確認は開いた後)
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except ValueError:
        return None, "invalid"
    except OSError:
        return None, "unreadable"

    # 一定の大きさずつ読み, 読み込みの途中のエラーは読めないものと判定
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "not_file"
        while chunk := os.read(fd, CHUNK_BYTES):
            digest.update(chunk)
    except (OSError, ValueError):
        return None, "unreadable"
    finally:
        os.close(fd)

    return digest.hexdigest(), None


# 学習・評価の段階 (ML-Dashboard) の core/dataset_digest.py も同じ規則を持つ
# (進捗を返すときに PyTorch を読み込まないため. 変えるときは両方を直す)
def read_dataset_mark(cfg: DictConfig, project_dir: Path) -> Optional[dict]:
    """
    config の data.dataset のデータセットの目印を求める関数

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

    # 場所の書き方の確認 (読めない書き方は invalid). プロジェクトの場所を
    # 解決できない (循環したリンクなど) 場合も invalid
    record: dict[str, Any] = {"path": value, "status": None, "sha256": None}
    try:
        root = project_dir.resolve()
        raw, path, record["path"] = locate_spec(value, root)
        is_dir = os.path.isdir(path)
        climb = check_climbs(raw)
    except (OSError, ValueError, RuntimeError):
        record["status"] = "invalid"
        return record

    # リンクの後の .. は正規化すると別の場所になるので, 求めずに書いた
    # 文字のまま記録. .. の直前が無いかディレクトリでない場合は missing
    if climb == "link":
        record.update(path=value, status="invalid")
        return record
    if climb == "missing":
        record["status"] = "missing"
        return record

    # 末尾が区切りの書き方 (table.csv/) はディレクトリの書き方なので,
    # ファイルがあっても普通のファイルとは見なさず not_file
    if not is_dir and value.endswith(TRAILING_SEPARATORS):
        record["status"] = (
            "not_file" if os.path.exists(path) else "missing"
        )
        return record

    # ディレクトリは中の dataset.yaml, ファイル 1 つのデータセットは
    # そのファイルの中身
    target = path / DATASET_FILE if is_dir else path
    sha256, reason = hash_file(target)
    record["sha256"] = sha256
    record["status"] = "hashed" if reason is None else reason

    return record
