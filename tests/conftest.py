from typing import Any

import pytest
import torch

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


@pytest.fixture(autouse=True)
def old_mmap_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    torch.load の mmap に文字でないパスを渡すと止まるようにする関数

    対応する一番古い PyTorch (2.2) は Path を受け付けない. CI は新しい PyTorch
    で動くので, 全てのテストで同じ決まりにして気付けるようにする

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        torch.load の差し替えに使う

    Returns
    ----------
    None
    """
    original = torch.load

    def load(f: Any, *args: Any, **kwargs: Any) -> Any:
        """
        mmap のパスが文字かを確かめてから読む関数

        Parameters
        ----------
        f: Any
            読むファイル
        *args: Any
            torch.load に渡す値
        **kwargs: Any
            torch.load に渡す値

        Returns
        ----------
        content: Any
            読んだ中身
        """
        if kwargs.get("mmap") and not isinstance(f, str):
            raise ValueError(
                "PyTorch 2.2 の mmap は、文字のパスしか受け付けません。"
            )
        content = original(f, *args, **kwargs)

        return content

    monkeypatch.setattr(torch, "load", load)
