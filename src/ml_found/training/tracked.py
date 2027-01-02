import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable

from ml_found.training.status import RunStatus, error_text

if TYPE_CHECKING:
    from ml_found.experiment.setup import Experiment


# 止める要求 (STOP のファイル) があったときに, 処理を抜けるための例外. 読めない件を飛
# ばす except Exception で消えないように, BaseException を継ぐ
class StopRequested(BaseException):
    pass


@contextmanager
def track_run(
    experiment: "Experiment"
) -> Iterator[Callable[[int, int], None]]:
    """
    学習のループを使わない処理の, 進み具合と終わった状態を記録する関数

    公開モデルの特徴をそのまま使う実験のように, Trainer を使わない処理を with で囲
    む. 外からは 1 エポックの学習と同じように読める. 見分けるための目印として,
    run.json の progress_unit に items を書く

    - 普通に終われば completed
    - エラーと 0 でない終了コードは train.log に残し, failed にして再送出する
    - 止める要求があれば, 次に tell を呼んだ所で stopped にし, スクリプトも終える
      (途中の結果では後の処理を続けられないため)

    件数を数え終えた後の処理でも止められるように, 処理の区切りでも tell を呼ぶ

    Parameters
    ----------
    experiment: Experiment
        start_experiment で始めた実験

    Returns
    ----------
    tell: Iterator[Callable[[int, int], None]]
        終えた件数と全体の件数を渡す関数 (with の as で受け取る)
    """
    cfg = experiment.cfg
    status = RunStatus(experiment.run_dir, experiment.logger)
    status.start(
        planned_epochs=1, start_epoch=1, monitor=cfg.trainer.monitor,
        mode=cfg.trainer.mode, seed=cfg.experiment.seed,
        device=str(experiment.device), select_best=False,
        progress_unit="items"
    )
    try:
        yield ProgressTeller(status, experiment.logger)
    except StopRequested:
        experiment.logger.warning("止める要求があったので, 処理を止めました")
        status.finish("stopped")
        raise SystemExit(0) from None
    except KeyboardInterrupt as error:
        experiment.logger.warning("キーボードの割り込みで処理が止まりました")
        status.finish("stopped", error=error_text(error))
        raise
    except SystemExit as error:
        failed = error.code not in (None, 0)
        experiment.logger.warning(
            f"処理の途中でスクリプトが終わりました (終了コード {error.code})"
        )
        status.finish(
            "failed" if failed else "stopped",
            error=error_text(error) if failed else None
        )
        raise
    except Exception as error:
        experiment.logger.exception("エラーで処理が止まりました")
        status.finish("failed", error=error_text(error))
        raise
    experiment.logger.info("処理を終えました")
    status.finish("completed", completed_epochs=1)


class ProgressTeller:
    def __init__(self, status: RunStatus, logger: logging.Logger):
        # 実験の状態とロガーを保存
        self.status = status
        self.logger = logger

        # 最後に train.log に書いた割合 (10% ごとに 1 行)
        self.logged = 0

    def __call__(self, done: int, total: int) -> None:
        """
        進み具合を書き, 止める要求があれば処理を止める関数

        Parameters
        ----------
        done: int
            終えた件数
        total: int
            全体の件数

        Returns
        ----------
        None
        """
        self.status.progress("train", 1, 1, done, total, force=done == total)
        tenth = done * 10 // total if total else 0
        if tenth != self.logged:
            self.logged = tenth
            self.logger.info(f"{done} / {total} 件を終えました")
        if self.status.stop_requested():
            raise StopRequested
