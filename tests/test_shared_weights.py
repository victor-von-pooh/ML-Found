from pathlib import Path
from typing import Callable, Optional

import pytest
import torch
from torch import nn

from ml_found.training.finetune import weight_record
from ml_found.training.shared import SharedWeights
from ml_found.training.trainer import Trainer

from test_finetune import make_backbone_model
from test_trainer import (
    make_experiment, make_loader, regression_step, same_weights
)

# 学習の設定 (最良のモデルはエポック 2 で, その後も重みは変わり続ける)
TEXT = (
    "optimizer:\n  name: SGD\n  params:\n    lr: 0.05\n    momentum: 0.9\n"
    "trainer:\n  epochs: 4\n"
)
VALID_LOSSES = [0.5, 0.1, 0.9, 0.8, 0.7, 0.6, 0.6, 0.6]
EMA = "  ema:\n    decay: 0.8\n"


def make_step(
    change: Optional[Callable] = None
) -> Callable[[nn.Module, tuple, str], dict]:
    """
    検証の loss だけを決めた値にし, 学習の途中でモデルに手を加える step を
    作る関数

    Parameters
    ----------
    change: Optional[Callable] = None
        学習のバッチごとに, loss を求めた後で呼ぶ関数 (モデルと, 学習を
        始めてからのバッチの番号を渡す)

    Returns
    ----------
    step: Callable[[nn.Module, tuple, str], dict]
        Trainer に渡す step
    """
    losses = iter(VALID_LOSSES)
    count = {"train": 0}

    def step(model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        平均二乗誤差を返し, 検証では決めた値を返す関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            x と y
        phase: str
            train または valid

        Returns
        ----------
        outputs: dict
            loss と MAE
        """
        outputs = regression_step(model, batch, phase)
        if phase == "valid":
            outputs["loss"] = torch.tensor(next(losses))
        elif change is not None:
            count["train"] += 1
            change(model, count["train"])

        return outputs

    return step


def unfreeze(model: nn.Module, batch: int) -> None:
    """
    エポック 3 の途中から, 凍結していた骨格も学習する関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    batch: int
        バッチの番号 (1 エポックは 4 バッチ)

    Returns
    ----------
    None
    """
    if batch == 10:
        model.backbone.requires_grad_(True)


def follow(model: nn.Module, batch: int) -> None:
    """
    凍結したままの重みを, バッチごとに学習する重みに近づける関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    batch: int
        バッチの番号

    Returns
    ----------
    None
    """
    # 書き換えた回数を数えない書き方 (.data) でも気付けることの確認を含む
    weight = model.backbone[0].weight
    weight.data.mul_(0.9).add_(model.head.weight.data.t(), alpha=0.1)


def jump(model: nn.Module, batch: int) -> None:
    """
    凍結したままの重みを, エポック 3 で初めて書き換える関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    batch: int
        バッチの番号 (1 エポックは 4 バッチ)

    Returns
    ----------
    None
    """
    if batch == 10:
        model.backbone[0].weight.data.fill_(3.0)


def reset(model: nn.Module, batch: int) -> None:
    """
    エポック 3 の途中で, 骨格を学習する設定に変えるのと同時に, 重みを入れ直す
    関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    batch: int
        バッチの番号 (1 エポックは 4 バッチ)

    Returns
    ----------
    None
    """
    unfreeze(model, batch)
    jump(model, batch)


def reset_before(model: nn.Module, batch: int) -> None:
    """
    エポック 3 の途中で, 凍結したままの重みを入れ直し, 次のバッチから骨格も
    学習する関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    batch: int
        バッチの番号 (1 エポックは 4 バッチ)

    Returns
    ----------
    None
    """
    jump(model, batch)
    unfreeze(model, batch - 1)


def run(
    root: Path, text: str, change: Optional[Callable] = None,
    fits: int = 1
) -> Trainer:
    """
    決めた初期値のモデルを学習する関数

    Parameters
    ----------
    root: Path
        実験を置くディレクトリ
    text: str
        学習の設定
    change: Optional[Callable] = None
        学習の途中でモデルに手を加える関数
    fits: int = 1
        fit を呼ぶ回数

    Returns
    ----------
    trainer: Trainer
        学習を終えた Trainer
    """
    experiment = make_experiment(root, text)
    torch.manual_seed(3)
    trainer = Trainer(make_backbone_model(), experiment, make_step(change))
    for _ in range(fits):
        trainer.fit(make_loader(), make_loader(batch_size=64))

    return trainer


def copied_keys(held: dict, model: nn.Module) -> set[str]:
    """
    モデルの重みを指さずに, 複製して持っている重みの名前を集める関数

    Parameters
    ----------
    held: dict
        持っている重み
    model: nn.Module
        学習するモデル

    Returns
    ----------
    keys: set[str]
        複製した重みの名前
    """
    pointers = {
        value.data_ptr() for value in model.state_dict().values()
    }
    keys = {
        key for key, value in held.items() if value.data_ptr() not in pointers
    }

    return keys


@pytest.fixture
def copy_all(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    """
    学習しない重みも全て複製する形に切り替える関数を渡す fixture

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えを元に戻す仕組み

    Returns
    ----------
    switch: Callable[[bool], None]
        True で全て複製する形, False で普段の形に切り替える関数
    """
    original = SharedWeights.start

    def switch(use: bool) -> None:
        """
        全て複製する形と普段の形を切り替える関数

        Parameters
        ----------
        use: bool
            全て複製する形にするか

        Returns
        ----------
        None
        """
        def start(self, model: nn.Module, enabled: bool = True) -> None:
            """
            学習しない重みを複製せずに済ませる対象を無しにする関数

            Parameters
            ----------
            model: nn.Module
                学習するモデル
            enabled: bool = True
                使わない値

            Returns
            ----------
            None
            """
            original(self, model, enabled=False)

        monkeypatch.setattr(
            SharedWeights, "start", start if use else original
        )

    return switch


@pytest.mark.parametrize("fits", [1, 2])
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("change", [
    None, unfreeze, follow, jump, reset, reset_before
])
def test_same_as_copying_all(
    tmp_path: Path, copy_all: Callable, change: Optional[Callable],
    ema: bool, fits: int
) -> None:
    """
    学習しない重みを複製しなくても, 最良のモデルに戻した重みとチェック
    ポイントが, 全て複製した場合と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    copy_all: Callable
        全て複製する形に切り替える関数
    change: Optional[Callable]
        学習の途中でモデルに手を加える関数
    ema: bool
        EMA を使うか
    fits: int
        fit を呼ぶ回数

    Returns
    ----------
    None
    """
    text = TEXT + (EMA if ema else "")
    copy_all(True)
    before = run(tmp_path / "before", text, change, fits)
    copy_all(False)
    after = run(tmp_path / "after", text, change, fits)
    assert after.checkpoint.best_epoch == 2
    assert same_weights(before.model.state_dict(), after.model.state_dict())

    # 途中で手を加えた重みは, 最後のエポックでは最良のときと違う値
    states = [
        torch.load(
            trainer.experiment.run_dir / "last.pt", weights_only=True
        ) for trainer in (before, after)
    ]
    key = "backbone.0.weight"
    best = [state["checkpoint"]["best_model"] for state in states]
    assert same_weights(states[0]["model"], states[1]["model"])
    assert same_weights(best[0], best[1])
    if change is not None:
        assert not torch.equal(states[1]["model"][key], best[1][key])

    # 保存した最良のモデルと最終の重みも同じ
    for name in ("final_model.pt", "best.pt"):
        files = [
            torch.load(
                trainer.experiment.run_dir / name, weights_only=True
            ) for trainer in (before, after)
        ]
        weights = files if name == "final_model.pt" else [
            file["model"] for file in files
        ]
        assert same_weights(weights[0], weights[1])


@pytest.mark.parametrize("ema", [False, True])
def test_copies_only_trained_weights(tmp_path: Path, ema: bool) -> None:
    """
    学習の途中で持つ重みのうち, 複製するのが学習する重みとバッファだけに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    ema: bool
        EMA を使うか

    Returns
    ----------
    None
    """
    model = make_backbone_model()
    changing = {
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    } | {name for name, _ in model.named_buffers()}
    seen = {}

    def look(model: nn.Module, batch: int) -> None:
        """
        最初のエポックで, 始めた時点の状態が複製した重みを調べる関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: int
            バッチの番号

        Returns
        ----------
        None
        """
        if batch == 1:
            state = trainer.start_state
            seen["start"] = copied_keys(state["model"], model)
            if ema:
                seen["ema"] = copied_keys(state["ema"]["state"], model)
        if batch == 5:
            seen["later"] = trainer.start_state

    experiment = make_experiment(
        tmp_path, TEXT + (EMA if ema else "")
    )
    trainer = Trainer(model, experiment, make_step(look))
    trainer.fit(make_loader(), make_loader(batch_size=64))

    # 最良のモデル, 始めた時点の状態, 呼び直しのための退避のどれも同じ
    best = trainer.checkpoint.best_model_state
    assert set(best) == set(model.state_dict())
    assert copied_keys(best, model) == changing
    assert seen["start"] == changing
    assert set(trainer.continue_weights) == changing
    if ema:
        assert seen["ema"] == {f"module.{name}" for name in changing} | {
            "n_averaged"
        }

    # 始めた時点の状態は, 最初のエポックを終えたら持たない
    assert seen["later"] is None


@pytest.mark.parametrize("light", [False, True])
def test_resume_copies_only_trained_weights(
    tmp_path: Path, light: bool
) -> None:
    """
    再開したときも学習する重みだけを複製し, 続けた結果が同じになることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    light: bool
        チェックポイントを, 学習するパラメータだけにするか

    Returns
    ----------
    None
    """
    text = TEXT + (
        "  checkpoint:\n    trainable_only: true\n" if light else ""
    )
    first = run(tmp_path / "first", text)
    last = first.experiment.run_dir / "last.pt"
    again = run(
        tmp_path / "again", text.replace(
            "epochs: 4", f"epochs: 4\n  resume_from: {last}"
        )
    )
    best = again.checkpoint.best_model_state
    assert copied_keys(best, again.model) == {
        "head.weight", "head.bias", "backbone.1.running_mean",
        "backbone.1.running_var", "backbone.1.num_batches_tracked"
    }
    assert same_weights(first.model.state_dict(), again.model.state_dict())


def test_unfreeze_without_best_file(
    tmp_path: Path, copy_all: Callable, recwarn: pytest.WarningsRecorder
) -> None:
    """
    最良のモデルをファイルに残さない設定でも, 途中で学習する設定に変えた重みが
    最良のときの値に戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    copy_all: Callable
        全て複製する形に切り替える関数
    recwarn: pytest.WarningsRecorder
        出た警告の記録

    Returns
    ----------
    None
    """
    text = TEXT + "  checkpoint:\n    save_best: false\n"
    copy_all(True)
    before = run(tmp_path / "before", text, unfreeze)
    copy_all(False)
    after = run(tmp_path / "after", text, unfreeze)
    assert same_weights(before.model.state_dict(), after.model.state_dict())
    last = torch.load(
        after.experiment.run_dir / "last.pt", weights_only=True
    )["model"]
    key = "backbone.0.weight"
    assert not torch.equal(last[key], after.model.state_dict()[key])
    assert not [
        item for item in recwarn if "書き換わりました" in str(item.message)
    ]


def test_rewritten_weight_without_best_file(tmp_path: Path) -> None:
    """
    学習しない設定のまま書き換えた重みの, 最良のときの値がどこにも無い
    場合は警告することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    text = TEXT + "  checkpoint:\n    save_best: false\n"
    with pytest.warns(UserWarning, match="値が残っていません.*backbone.0"):
        trainer = run(tmp_path, text, jump)
    assert (trainer.model.backbone[0].weight == 3.0).all()


@pytest.mark.parametrize("change", [None, unfreeze, follow, reset])
def test_interrupt_in_first_epoch(
    tmp_path: Path, change: Optional[Callable]
) -> None:
    """
    最初のエポックの途中で止めると, 始めた時点の重みに戻り, 戻せない
    重みがあれば警告することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    change: Optional[Callable]
        学習の途中でモデルに手を加える関数

    Returns
    ----------
    None
    """
    def stop(model: nn.Module, batch: int) -> None:
        """
        2 バッチ目で骨格に手を加え, 4 バッチ目で割り込む関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: int
            バッチの番号

        Returns
        ----------
        None
        """
        if batch == 2 and change is not None:
            change(model, 10)
        if batch == 4:
            raise KeyboardInterrupt

    model = make_backbone_model()
    start = {
        key: value.clone() for key, value in model.state_dict().items()
    }
    experiment = make_experiment(tmp_path, TEXT)
    trainer = Trainer(model, experiment, make_step(stop))
    with pytest.raises(KeyboardInterrupt):
        trainer.fit(make_loader(), make_loader(batch_size=64))
    assert not torch.equal(start["head.weight"], model.head.weight)

    # 学習する設定に変えた重みは戻り, 自分で書き換えた重みだけは戻せない
    if change in (follow, reset):
        with pytest.warns(UserWarning, match="backbone.0.weight は戻せない"):
            trainer.discard_epoch(1)
        assert trainer.partial_weights
        del start["backbone.0.weight"]
    else:
        trainer.discard_epoch(1)
        assert not trainer.partial_weights
    assert all(
        torch.equal(value, model.state_dict()[key])
        for key, value in start.items()
    )


def test_manual_optimization_copies_all(tmp_path: Path) -> None:
    """
    自分で更新する設定では, 学習しない重みも書き換えることがあるので, 今まで
    通り全て複製することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    trainer = run(tmp_path, TEXT + "  manual_optimization: true\n")
    best = trainer.checkpoint.best_model_state
    assert copied_keys(best, trainer.model) == set(best)


def test_hold_unusual_weights() -> None:
    """
    値の並びをそのまま読めない重みは複製し, 普通の重みは指すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 疎な重みと NaN を含む重みは, 比べられないので複製
    model = nn.Module()
    model.plain = nn.Parameter(torch.ones(2), requires_grad=False)
    model.wave = nn.Parameter(
        torch.ones(2, dtype=torch.complex64), requires_grad=False
    )
    model.short = nn.Parameter(
        torch.ones(2, dtype=torch.bfloat16), requires_grad=False
    )
    model.sparse = nn.Parameter(torch.eye(2).to_sparse(), requires_grad=False)
    model.broken = nn.Parameter(
        torch.tensor([1.0, float("nan")]), requires_grad=False
    )
    shared = SharedWeights()
    shared.start(model)
    held = shared.hold("best", model.state_dict())
    assert set(shared.shared["best"]) == {"plain", "wave", "short"}
    assert held["plain"].data_ptr() == model.plain.data_ptr()
    assert held["sparse"].to_dense().equal(torch.eye(2))
    assert shared.changed("best") == []

    # 書き換えると気付き, 次からは複製
    record = weight_record(model.plain)
    model.plain.data.fill_(5.0)
    assert shared.changed("best") == ["plain"]
    assert record != weight_record(model.plain)
    held = shared.hold("best", model.state_dict())
    assert set(shared.shared["best"]) == {"wave", "short"}
    assert held["plain"].data_ptr() != model.plain.data_ptr()
