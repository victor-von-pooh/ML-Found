from pathlib import Path

import pytest

from ml_found import track_run
from test_status import read_json
from test_trainer import make_experiment


def test_finished_work_is_completed(tmp_path: Path) -> None:
    """
    処理の間は進み具合を書き, 終えると完了にして進み具合を消すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    experiment = make_experiment(tmp_path)
    place = experiment.run_dir
    with track_run(experiment) as tell:
        assert read_json(place / "run.json")["status"] == "running"
        tell(1, 20)
        progress = read_json(place / "progress.json")
        assert (progress["batch"], progress["total_batches"]) == (1, 20)
        assert (progress["epoch"], progress["total_epochs"]) == (1, 1)
        for done in range(2, 21):
            tell(done, 20)
        # 間隔の中でも, 最後の件数は書く
        assert read_json(place / "progress.json")["batch"] == 20

    status = read_json(place / "run.json")
    assert status["status"] == "completed"
    assert status["progress_unit"] == "items"
    assert status["planned_epochs"] == status["completed_epochs"] == 1
    assert status["select_best"] is False and status["best_epoch"] is None
    assert not (place / "progress.json").exists()

    # 進み具合は 10% ごとに 1 行だけ
    log = (place / "train.log").read_text(encoding="utf-8")
    assert log.count("件を終えました") == 10


@pytest.mark.parametrize("error, status", [
    (ValueError("読めません。"), "failed"), (KeyboardInterrupt(), "stopped"),
    (SystemExit(1), "failed"), (SystemExit("データがありません。"), "failed")
])
def test_error_is_recorded(tmp_path: Path, error, status) -> None:
    """
    エラーと割り込みを, 原因と一緒に記録して再送出することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    error: BaseException
        起きるエラー
    status: str
        記録する状態

    Returns
    ----------
    None
    """
    experiment = make_experiment(tmp_path)
    with pytest.raises(type(error)):
        with track_run(experiment):
            raise error
    found = read_json(experiment.run_dir / "run.json")
    assert found["status"] == status
    assert type(error).__name__ in found["error"]


@pytest.mark.parametrize("text", ["", "now"])
def test_stop_file_ends_script(tmp_path: Path, text) -> None:
    """
    止める要求があれば, 途中で止めてスクリプトを普通に終えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    text: str
        STOP のファイルの中身

    Returns
    ----------
    None
    """
    experiment = make_experiment(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        with track_run(experiment) as tell:
            tell(1, 10)
            (experiment.run_dir / "STOP").write_text(text, encoding="utf-8")
            tell(2, 10)
            raise AssertionError("止まらなかった")
    assert stopped.value.code == 0
    found = read_json(experiment.run_dir / "run.json")
    assert found["status"] == "stopped" and found["error"] is None


def test_early_exit_is_stopped(tmp_path: Path) -> None:
    """
    途中で普通に終えたスクリプトを, 中断として記録することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    experiment = make_experiment(tmp_path)
    with pytest.raises(SystemExit):
        with track_run(experiment):
            raise SystemExit(0)
    found = read_json(experiment.run_dir / "run.json")
    assert found["status"] == "stopped" and found["error"] is None


def test_stop_is_not_skipped(tmp_path: Path) -> None:
    """
    読めない件を飛ばす処理の中でも, 止める要求が効くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    experiment = make_experiment(tmp_path)
    (experiment.run_dir / "STOP").touch()
    ended = []
    with pytest.raises(SystemExit):
        with track_run(experiment) as tell:
            for done in range(1, 4):
                try:
                    tell(done, 3)
                except Exception:
                    continue
                ended.append(done)
    assert ended == []
    found = read_json(experiment.run_dir / "run.json")
    assert found["status"] == "stopped"
