import pytest

from ml_found.config.source import JOB_ENV


@pytest.fixture(autouse=True)
def no_job_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    外の環境のジョブの識別子 (ML_FOUND_JOB_ID) を, 全てのテストで消す関数
    (テストの結果を, テストを動かす環境に左右されないようにするため)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替えに使う

    Returns
    ----------
    None
    """
    monkeypatch.delenv(JOB_ENV, raising=False)
