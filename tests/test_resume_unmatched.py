"""
再開元の重みが今のモデルに合わないときに, 理由と直し方を伝えるかのテスト
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from ml_found import Trainer
from ml_found.training.finetune import unmatched_weights
from test_compose import learn
from test_trainer import make_experiment, make_loader, regression_step

# 上限のある, 値を直接求める課題
LIMITED = {
    "unknowns": {"x": {"shape": [2], "low": 0, "high": 5}},
    "terms": {"差": {"formula": "sum((x - 3)^2)"},
              "上限": {"formula": "x <= 2"}},
    "steps": 5
}


def test_changed_model_is_told(tmp_path: Path) -> None:
    """
    層を足して幅も変えたモデルでは, 合わない重みと, 設定を戻すか始めから学習す
    ることを伝える

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    first = make_experiment(tmp_path / "first", "trainer:\n  epochs: 1\n")
    Trainer(nn.Sequential(nn.Linear(1, 1)), first, regression_step).fit(
        make_loader(n=64, batch_size=16)
    )
    second = make_experiment(
        tmp_path / "second", "trainer:\n  epochs: 2\n  resume_from: "
        f"{first.run_dir / 'last.pt'}\n"
    )
    wide = nn.Sequential(nn.Linear(1, 4), nn.Linear(4, 1))
    with pytest.raises(ValueError, match="続きから学習できません") as told:
        Trainer(wide, second, regression_step).fit(
            make_loader(n=64, batch_size=16)
        )
    text = str(told.value)
    assert "再開元に無い重み: 1.weight, 1.bias" in text
    assert "0.weight (再開元 (1, 1)、今のモデル (4, 1))" in text
    assert "trainer.resume_from を外して始めから" in text


def test_unmatched_weights_lists_each_kind() -> None:
    """
    今のモデルに無い重みも並べ, 名前も形もそろっていれば空の文を返す

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    small, large = nn.Linear(2, 1, bias=False), nn.Linear(2, 1)
    assert unmatched_weights(small, large.state_dict()) == (
        "今のモデルに無い重み: bias"
    )
    assert unmatched_weights(large, large.state_dict()) == ""


def test_other_errors_are_kept(tmp_path: Path) -> None:
    """
    重みの名前と形がそろっているのに読めないときは, 元のエラーのまま止まる

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    class Broken(nn.Linear):
        def load_state_dict(self, *_: object, **__: object) -> None:
            raise RuntimeError("メモリが足りません")

    experiment = make_experiment(tmp_path, "trainer:\n  epochs: 1\n")
    trainer = Trainer(Broken(1, 1), experiment)
    with pytest.raises(RuntimeError, match="^メモリが足りません$"):
        trainer.resume_model(trainer.model.state_dict())


def test_changed_starts_is_told(tmp_path: Path) -> None:
    """
    組の数を変えて続きから始めると, 求める値の形が違うことを伝える

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path / "half", LIMITED, epochs=1)
    with pytest.raises(ValueError, match="続きから学習できません") as told:
        learn(tmp_path / "again", {**LIMITED, "starts": 3}, epochs=2,
              resume_from=str(run_dir / "last.pt"))
    assert "(再開元 (2,)、今のモデル (3, 2))" in str(told.value)


def test_older_strength_records_are_told(tmp_path: Path) -> None:
    """
    始めの強さを記録していなかった前の ML-Found の保存からは, 始めから学習する
    ことを伝える

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path / "half", LIMITED, epochs=1)
    state = torch.load(run_dir / "last.pt", weights_only=False)
    for name in ("base", "spread", "limit"):
        del state["model"][f"multipliers.0.{name}"]
    torch.save(state, run_dir / "last.pt")
    with pytest.raises(ValueError, match="前の ML-Found で保存したもの"):
        learn(tmp_path / "again", LIMITED, epochs=2,
              resume_from=str(run_dir / "last.pt"))
