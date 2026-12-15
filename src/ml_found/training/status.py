import json
import logging
import math
import os
import socket
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ml_found.utils.files import read_plain_file

# 実験の状態を書くファイルの形式のバージョン (項目の意味を変えるか消す場合と,
# 実験のディレクトリの他のファイルの形を変える場合に上げる. docs/FORMAT.md)
FORMAT_VERSION = 1

# 学習を止めてほしい場合に置くファイルの名前
STOP_FILE = "STOP"

# STOP のファイルにこの文字を書くと, エポックの途中でも止める
STOP_NOW = "now"

# 中身を確かめる STOP の大きさの上限 (超える場合は now でないものとする)
MAX_STOP_BYTES = 1024

# 読む run.json の大きさの上限 (実験の状態には十分な大きさ)
MAX_RUN_BYTES = 1024 * 1024

# 実験の状態 (run.json の status) の画面の名前. 値を書くこのモジュールが
# 1 か所だけで持ち, 学習・評価の画面のジョブの状態とモデルの作成・選定の
# 画面の実験の一覧はここから受け取る
RUN_STATUS_NAMES: dict[str, str] = {
    "running": "実行中",
    "completed": "完了",
    "stopped": "中断",
    "failed": "失敗",
}

# run.json が無いか, status が表に無い値の実験の名前
UNKNOWN_RUN_STATUS_NAME = "未完了"


def now_iso() -> str:
    """
    今の日時をタイムゾーン付きの ISO 8601 の文字列で取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    now: str
        秒までの日時
    """
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    return now


def write_json(path: Path, data: dict, sync: bool = False) -> None:
    """
    読み手が書きかけのファイルを読まないように JSON を書き込む関数

    Parameters
    ----------
    path: Path
        書き込むファイル
    data: dict
        書き込む内容
    sync: bool = False
        置き換えの前にディスクに書き出すか (開始と終了の状態のように,
        電源が落ちても残したい場合だけ. 書き出しは 1 回 0.4 ms ほどかかる)

    Returns
    ----------
    None
    """
    # 一時ファイルに書いてから置き換え, 読み手が読むのは古いか新しいかのどちらか
    # 失敗した場合は一時ファイルの削除
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            delete=False, encoding="utf-8"
        ) as file:
            temp = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2)
            if sync:
                file.flush()
                os.fsync(file.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class RunStatus:
    def __init__(
        self, run_dir: Path, logger: Optional[logging.Logger] = None,
        progress_interval: float = 1.0
    ):
        # 実験のディレクトリ, ロガー, 進み具合を書き込む最短の間隔 (秒) を保存
        self.run_dir = Path(run_dir)
        self.logger = logger
        self.progress_interval = progress_interval

        # run.json の内容, 最後に進み具合を書いた時刻, 開始時刻の入れ物を用意
        self.data: dict[str, Any] = {}
        self.last_progress = -math.inf
        self.started = time.monotonic()

        # 前の fit までの所要時間 (fit を呼び直した続きの学習で足す分)
        self.duration_base = 0.0

        # 最後に run.json を書いた時刻 (エポックごとの更新の間隔の確保に使用) と,
        # 間隔の中で書かずに残した更新があるかの目印
        self.last_update = -math.inf
        self.pending = False

        # 最後にエポックの途中の中断の要求を確かめた時刻を用意
        self.last_stop_check = -math.inf

        # 書き込みの失敗を 1 回だけ警告するための目印を用意
        self.warned = False

    def write(self, name: str, data: dict, sync: bool = False) -> None:
        """
        状態のファイルを書き込み, 失敗しても学習を止めない関数

        Parameters
        ----------
        name: str
            ファイル名
        data: dict
            書き込む内容
        sync: bool = False
            置き換えの前にディスクに書き出すか

        Returns
        ----------
        None
        """
        # 状態の書き出しは補助の機能なので, ディスクの不足などでは学習を続行
        try:
            write_json(self.run_dir / name, data, sync)
        except OSError as error:
            if not self.warned and self.logger is not None:
                self.logger.warning(f"実験の状態を書き込めませんでした: {error}")
            self.warned = True

    def start(
        self, planned_epochs: int, start_epoch: int, monitor: str,
        mode: str, seed: Optional[int], device: str, select_best: bool = True,
        continue_run: bool = False, optimizers: Optional[list] = None
    ) -> None:
        """
        学習を始めたことを run.json に書く関数

        Parameters
        ----------
        planned_epochs: int
            予定のエポック数 (trainer.epochs. fit を呼び直した場合は前の
            fit までを含めた数)
        start_epoch: int
            最初のエポック, 再開した場合と fit を呼び直した場合は 2 以上
        monitor: str
            監視する指標
        mode: str
            監視する指標の向き
        seed: Optional[int]
            乱数シード
        device: str
            学習に使うデバイス
        select_best: bool = True
            監視する指標でベストモデルを選ぶかどうか
        continue_run: bool = False
            同じ Trainer で fit を呼び直した続きの学習かどうか. True の場合は,
            前の fit の開始時刻, 終えたエポック数, ベストモデルを引き継ぎ,
            所要時間は前の fit までの分に足す
        optimizers: Optional[list] = None
            Optimizer ごとの name (名前付きの場合の名前, 1 つの場合は None),
            optimizer (クラスの名前), modules (担当する部分, 1 つの場合は
            None), scheduler (クラスの名前, 使わない場合は None),
            scheduler_params (Scheduler の主な引数, 使わない場合は None) の
            辞書のリスト. Trainer を作れなかった場合は None

        Returns
        ----------
        None
        """
        # 続きの学習で引き継ぐ, 前の fit までの値
        previous = self.data if continue_run else {}
        self.duration_base = float(previous.get("duration_sec") or 0.0)

        # 開始時刻と, 終わるまで更新していく項目の初期値の設定
        self.started = time.monotonic()
        self.last_progress = -math.inf
        self.data = {
            "format_version": FORMAT_VERSION,
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": previous.get("started_at") or now_iso(),
            "updated_at": now_iso(),
            "finished_at": None,
            "duration_sec": None,
            "planned_epochs": planned_epochs,
            "start_epoch": start_epoch,
            "completed_epochs": previous.get("completed_epochs", 0),
            "monitor": monitor,
            "mode": mode,
            "select_best": select_best,
            "best_epoch": previous.get("best_epoch"),
            "best_value": previous.get("best_value"),
            "early_stopped_epoch": None,
            "final_weights": None,
            "seed": seed,
            "device": device,
            "optimizers": optimizers,
            "error": None
        }
        self.last_update = time.monotonic()
        self.write("run.json", self.data, sync=True)

    def update(self, force: bool = False, **fields: Any) -> None:
        """
        run.json の項目を更新する関数

        1 エポックが短い学習の邪魔にならないように, 進み具合と同じ間隔より
        短い間は内容だけを更新し, ファイルには次の書き込みでまとめて書く

        Parameters
        ----------
        force: bool = False
            間隔に関係なく書く場合は True
        **fields: Any
            更新する項目と値

        Returns
        ----------
        None
        """
        # 学習を始める前に呼ばれた場合は対象外
        if not self.data:
            return

        self.data.update(fields)
        self.data["updated_at"] = now_iso()
        now = time.monotonic()
        if not force and now - self.last_update < self.progress_interval:
            self.pending = True
            return
        self.last_update = now
        self.pending = False
        self.write("run.json", self.data)

    def finish(self, status: str, **fields: Any) -> None:
        """
        学習を終えたことを run.json に書き, 進み具合のファイルを消す関数

        Parameters
        ----------
        status: str
            completed, stopped, failed のどれか
        **fields: Any
            一緒に更新する項目と値

        Returns
        ----------
        None
        """
        # 終わった状態は間隔に関係なく, ディスクまで書き出し
        # (学習を始める前に呼ばれた場合は run.json を書かない)
        if self.data:
            self.data.update(
                status=status, finished_at=now_iso(),
                duration_sec=round(
                    self.duration_base + time.monotonic() - self.started, 3
                ),
                **fields
            )
            self.data["updated_at"] = now_iso()
            self.last_update = time.monotonic()
            self.pending = False
            self.write("run.json", self.data, sync=True)

        # 終わった学習の進み具合の削除
        try:
            (self.run_dir / "progress.json").unlink(missing_ok=True)
        except OSError:
            pass

    def progress(
        self, phase: str, epoch: int, total_epochs: int, batch: int,
        total_batches: Optional[int], force: bool = False,
        stage: str = "batches"
    ) -> None:
        """
        学習の進み具合を一定の間隔で progress.json に書く関数

        Parameters
        ----------
        phase: str
            train か valid
        epoch: int
            今のエポック
        total_epochs: int
            予定のエポック数
        batch: int
            今のエポックで終えたバッチの数
        total_batches: Optional[int]
            1 エポックのバッチの数, 分からない場合は None
        force: bool = False
            間隔に関係なく書く場合は True
        stage: str = "batches"
            フェーズの中の段階. batches (バッチを回している) か epoch_end
            (エポックの終わりの処理. FID など高価な評価が入りうる)

        Returns
        ----------
        None
        """
        # 書き込みが学習の邪魔にならないように間隔の確保
        now = time.monotonic()
        if not force and now - self.last_progress < self.progress_interval:
            return
        self.last_progress = now

        data = {
            "phase": phase,
            "epoch": epoch,
            "total_epochs": total_epochs,
            "batch": batch,
            "total_batches": total_batches,
            "stage": stage,
            "elapsed_sec": round(now - self.started, 3),
            "updated_at": now_iso()
        }
        self.write("progress.json", data)

        # 間隔の中で書かずに残した run.json の更新も, 一緒に書き出し
        if self.pending:
            self.last_update = now
            self.pending = False
            self.write("run.json", self.data)

    def stop_requested(self) -> bool:
        """
        学習を止めてほしいという要求があるかを確かめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        requested: bool
            実験のディレクトリに STOP があるかどうか (リンク, ディレクトリ,
            FIFO なども要求があるもの)
        """
        # 毎エポック確かめるので, 開かずにリンクを辿らずに調べるだけ
        # (FIFO でも止まらず, リンクの先も読まない)
        requested = os.path.lexists(self.run_dir / STOP_FILE)

        return requested

    def stop_now_requested(self) -> bool:
        """
        エポックの途中でも止めてほしいという要求があるかを確かめる関数

        バッチごとに呼ばれるので, 進み具合と同じ間隔より短い間は確かめない

        Parameters
        ----------
        None

        Returns
        ----------
        requested: bool
            STOP の普通のファイルに now と書かれているかどうか
            (リンク, 普通でないファイル, MAX_STOP_BYTES を超えるファイルは
            読まずに now でないものとし, エポックの区切りで止める)
        """
        now = time.monotonic()
        if now - self.last_stop_check < self.progress_interval:
            return False
        self.last_stop_check = now

        # 書きかけ, 読まないファイル, 読めない場合は, 要求が無いものとして
        # 扱い
        content = read_plain_file(self.run_dir, STOP_FILE, MAX_STOP_BYTES)
        if content is None:
            return False
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return False
        requested = text.strip().lower() == STOP_NOW

        return requested


def error_text(error: BaseException) -> str:
    """
    run.json の error に書くエラーの内容を作る関数

    Parameters
    ----------
    error: BaseException
        起きたエラー

    Returns
    ----------
    text: str
        「型の名前: メッセージ」, キーボードの割り込みは fit と同じく型の名前だけ
    """
    if isinstance(error, KeyboardInterrupt):
        text = "KeyboardInterrupt"
        return text
    text = f"{type(error).__name__}: {error}"

    return text


def read_run_status(run_dir: Path) -> Optional[dict]:
    """
    実験のディレクトリの run.json を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    data: Optional[dict]
        run.json の内容, 無いか読めない場合は None (リンク, 普通でない
        ファイル, MAX_RUN_BYTES を超えるファイルも読めないもの)
    """
    # run.json は置き換えで書くので, 読めない場合は書かれていないものとして
    # 扱い (実験の外を読まず, FIFO で止まらないため)
    content = read_plain_file(Path(run_dir), "run.json", MAX_RUN_BYTES)
    if content is None:
        return None
    try:
        data = json.loads(content.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    return data


def record_not_started(
    run_dir: Path, logger: Optional[logging.Logger], cfg: Any, device: str,
    error: BaseException
) -> None:
    """
    学習を始める前に止まった実験の状態を run.json に書く関数

    Trainer の作成のエラーと, fit の外で処理されなかったエラーで使う

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    logger: Optional[logging.Logger]
        書き込みの失敗を警告するロガー
    cfg: Any
        学習に使う config
    device: str
        学習に使うデバイス
    error: BaseException
        起きたエラー, キーボードの割り込みは止めたものとして記録

    Returns
    ----------
    None
    """
    # 学習を始めた場合と同じ項目を書き, すぐに終わった状態に変更
    status = RunStatus(run_dir, logger)
    status.start(
        planned_epochs=cfg.trainer.epochs, start_epoch=1,
        monitor=cfg.trainer.monitor, mode=cfg.trainer.mode,
        seed=cfg.experiment.seed, device=device,
        select_best=cfg.trainer.select_best
    )
    status.finish(
        "stopped" if isinstance(error, KeyboardInterrupt) else "failed",
        error=error_text(error)
    )


def record_unfinished(
    run_dir: Path, data: dict, error: BaseException
) -> None:
    """
    running のまま残った run.json を, エラーで止まった状態に書き換える関数

    fit を使わずに train_epochs などを直接呼んで止まった場合に使う

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    data: dict
        今の run.json の内容
    error: BaseException
        起きたエラー, キーボードの割り込みは止めたものとして記録

    Returns
    ----------
    None
    """
    # 所要時間は開始時刻から求め, 読めない場合は分からないものとして扱い
    finished = datetime.now().astimezone()
    try:
        started = datetime.fromisoformat(data["started_at"])
        duration = round((finished - started).total_seconds(), 3)
    except (KeyError, TypeError, ValueError):
        duration = data.get("duration_sec")

    # 終わった状態をディスクまで書き出し, 進み具合のファイルを削除
    finished_at = finished.isoformat(timespec="seconds")
    data.update(
        status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
        updated_at=finished_at, finished_at=finished_at,
        duration_sec=duration, error=error_text(error)
    )
    write_json(Path(run_dir) / "run.json", data, sync=True)
    try:
        (Path(run_dir) / "progress.json").unlink(missing_ok=True)
    except OSError:
        pass
