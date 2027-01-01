from collections import OrderedDict
from pathlib import Path
from typing import Iterator
import warnings

import pytest
import torch
from torch import nn

from ml_found.experiment.setup import check_precision
from ml_found.training import load_trained_weights
from ml_found.training.finetune import trained_weights, weight_record
from ml_found.training.trainer import Trainer

from test_trainer import (
    make_experiment, make_loader, regression_step, same_weights
)

# 学習の設定 (SGD)
SGD = "optimizer:\n  name: SGD\n  params:\n    lr: 0.1\n"


def read_weights(path: Path) -> dict:
    """
    cpu にチェックポイントか重みを読み込む関数

    Parameters
    ----------
    path: Path
        読むファイル

    Returns
    ----------
    state: dict
        読み込んだ内容
    """
    # テンソルと基本的な型だけを cpu に読み込み
    state = torch.load(path, map_location="cpu", weights_only=True)

    return state


def close_weights(left: dict, right: dict) -> bool:
    """
    2 つの重みが丸めの誤差の範囲で等しいかを確かめる関数

    Parameters
    ----------
    left: dict
        比べる重み
    right: dict
        比べる重み

    Returns
    ----------
    close: bool
        名前が同じで, 値が全て近いかどうか
    """
    # 名前と値を全て比較
    close = left.keys() == right.keys() and all(
        torch.allclose(left[key], right[key], atol=1e-6) for key in left
    )

    return close


class NoLenLoader:
    def __init__(self, batch_size: int):
        # バッチ数を持たない loader の中身として DataLoader を保存
        self.loader = make_loader(n=48, batch_size=batch_size)

    def __iter__(self) -> Iterator:
        """
        バッチを順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator
            DataLoader のバッチ
        """
        # 中の DataLoader のバッチをそのまま返却
        batches = iter(self.loader)

        return batches


def make_backbone_model() -> nn.Module:
    """
    凍結した骨格と学習する頭を持つモデルを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    model: nn.Module
        backbone (凍結, BatchNorm を含む) と head (学習) を持つモデル
    """
    # 骨格の全てのパラメータを凍結
    model = nn.Sequential()
    model.add_module(
        "backbone", nn.Sequential(nn.Linear(1, 4), nn.BatchNorm1d(4))
    )
    model.add_module("head", nn.Linear(4, 1))
    model.backbone.requires_grad_(False)

    return model


def save_pretrained(tmp_path: Path) -> Path:
    """
    学習済みの骨格の重みを, 別の名前の前置きで保存する関数

    Parameters
    ----------
    tmp_path: Path
        保存先のディレクトリ

    Returns
    ----------
    path: Path
        encoder. で始まるキーと, 使わない classifier. のキーを持つファイル
    """
    # 決まった値の骨格の重みを作り, 前置きを付けて保存
    torch.manual_seed(123)
    backbone = nn.Sequential(nn.Linear(1, 4), nn.BatchNorm1d(4))
    weights = {
        f"encoder.{key}": value for key, value in backbone.state_dict().items()
    }
    weights["classifier.weight"] = torch.zeros(3, 4)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "pretrained.pt"
    torch.save(weights, path)

    return path


def init_text(path: Path) -> str:
    """
    骨格に学習済みの重みを読む trainer.init_weights の YAML を作る関数

    Parameters
    ----------
    path: Path
        学習済みの重みのファイル

    Returns
    ----------
    text: str
        trainer の下に置く YAML
    """
    # encoder. を backbone. に付け替えて読む設定
    text = (
        "  init_weights:\n"
        f"    path: {path}\n"
        "    source_prefix: encoder.\n"
        "    target_prefix: backbone.\n"
    )

    return text


def test_accumulation_matches_large_batch(tmp_path: Path) -> None:
    """
    勾配の蓄積が, 貯めた数を合わせた大きなバッチの学習と一致することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 16 のバッチで毎回更新
    large = make_experiment(
        tmp_path / "large", SGD + "trainer:\n  epochs: 2\n"
    )
    torch.manual_seed(0)
    plain = Trainer(nn.Linear(1, 1), large, regression_step)
    plain.fit(make_loader(batch_size=16))

    # 8 のバッチで 2 回ずつ貯めて更新
    small = make_experiment(
        tmp_path / "small",
        SGD + "trainer:\n  epochs: 2\n  accumulate_grad_batches: 2\n"
    )
    torch.manual_seed(0)
    accumulated = Trainer(nn.Linear(1, 1), small, regression_step)
    accumulated.fit(make_loader(batch_size=8))

    # 重みと更新回数が同じ
    assert close_weights(
        accumulated.model.state_dict(), plain.model.state_dict()
    )
    assert accumulated.global_step == plain.global_step == 8


@pytest.mark.parametrize("with_len", [True, False])
def test_accumulation_remainder(tmp_path: Path, with_len: bool) -> None:
    """
    エポックの最後の端数のバッチも, 貯めた数の平均の勾配で更新することを
    確かめる関数 (バッチ数を持たない loader ではエポックの終わりに更新)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    with_len: bool
        loader がバッチ数を持つかどうか

    Returns
    ----------
    None
    """
    # 48 のサンプルを 1 つのバッチで更新
    whole = make_experiment(
        tmp_path / "whole", SGD + "trainer:\n  epochs: 2\n"
    )
    torch.manual_seed(0)
    plain = Trainer(nn.Linear(1, 1), whole, regression_step)
    plain.fit(make_loader(n=48, batch_size=48))

    # 16 のバッチ 3 つを, 4 つ貯める設定で更新 (毎エポック端数の 1 回)
    text = SGD + (
        "trainer:\n  epochs: 2\n  accumulate_grad_batches: 4\n"
        "  log_grad_norm: true\n"
    )
    experiment = make_experiment(tmp_path / "accumulated", text)
    torch.manual_seed(0)
    trainer = Trainer(nn.Linear(1, 1), experiment, regression_step)
    loader = make_loader(n=48, batch_size=16) if with_len else NoLenLoader(16)
    trainer.fit(loader)

    # 重みと更新回数が同じで, 勾配のノルムも記録
    assert close_weights(trainer.model.state_dict(), plain.model.state_dict())
    assert trainer.global_step == 2
    assert all(
        "train/grad_norm" in record for record in trainer.history.records
    )


def test_accumulation_scheduler_steps(tmp_path: Path) -> None:
    """
    step ごとの Scheduler の総ステップ数を, 更新の回数で補うことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 4 つのバッチを 2 つずつ貯めると 1 エポックに 2 回の更新
    text = SGD + (
        "scheduler:\n  name: CosineAnnealingLR\n  interval: step\n"
        "  params:\n    T_max: auto\n"
        "trainer:\n  epochs: 3\n  accumulate_grad_batches: 2\n"
    )
    experiment = make_experiment(tmp_path, text)
    trainer = Trainer(nn.Linear(1, 1), experiment, regression_step)
    trainer.fit(make_loader(batch_size=16))

    # 補った T_max は全体の更新の回数
    assert experiment.cfg.scheduler.params.T_max == 6
    assert trainer.global_step == 6


@pytest.mark.parametrize(
    "text",
    [
        "trainer:\n  accumulate_grad_batches: 0\n",
        "trainer:\n  accumulate_grad_batches: true\n",
        "trainer:\n  accumulate_grad_batches: 2\n"
        "  manual_optimization: true\n",
        "optimizer:\n  name: LBFGS\n  params:\n    lr: 0.1\n"
        "trainer:\n  accumulate_grad_batches: 2\n",
        "trainer:\n  precision: fp16\n",
        "trainer:\n  init_weights:\n    path: \"\"\n"
    ]
)
def test_finetune_config_check(tmp_path: Path, text: str) -> None:
    """
    勾配の蓄積, 計算の精度, 始める前に読む重みのエラーが, 出力先を作る前に
    見つかることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    text: str
        エラーを含む config

    Returns
    ----------
    None
    """
    # エラーで止まり, 出力先は作られない
    with pytest.raises(ValueError):
        make_experiment(tmp_path, text)
    assert not (tmp_path / "outputs").exists()


def test_bf16_autocast(tmp_path: Path) -> None:
    """
    bf16 では学習と検証の順伝播が bfloat16 で計算され, 重みは float32 の
    ままであることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # フェーズごとの予測の型を記録する step
    dtypes: dict[str, set] = {}

    def step(model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        予測の型を記録して平均二乗誤差を求める関数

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
            平均二乗誤差
        """
        x, y = batch
        pred = model(x)
        dtypes.setdefault(phase, set()).add(pred.dtype)
        outputs = {"loss": nn.MSELoss()(pred.float(), y)}

        return outputs

    experiment = make_experiment(
        tmp_path, SGD + "trainer:\n  epochs: 1\n  precision: bf16\n"
    )
    trainer = Trainer(nn.Linear(1, 1), experiment, step)
    trainer.fit(make_loader(), make_loader())

    # 学習と検証は bfloat16, 重みと final_model.pt は float32
    assert dtypes == {"train": {torch.bfloat16}, "valid": {torch.bfloat16}}
    final = read_weights(experiment.run_dir / "final_model.pt")
    assert all(value.dtype == torch.float32 for value in final.values())


def test_bf16_unsupported_device() -> None:
    """
    bfloat16 で計算しないデバイスでは, 精度の確認が止めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # cpu は使え, 自動の混合精度を持たないデバイスの種類は止まる
    cfg = type("Cfg", (), {})()
    cfg.trainer = type("TrainerCfg", (), {"precision": "bf16"})()
    check_precision(cfg, torch.device("cpu"))
    with pytest.raises(ValueError, match="bf16"):
        check_precision(cfg, torch.device("meta"))


def test_resume_matches_with_accumulation_and_bf16(tmp_path: Path) -> None:
    """
    勾配の蓄積と bf16 で再開した学習が, 通しの学習と一致することを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 通しで 4 エポック (端数の出る 5 つのバッチを 2 つずつ貯める)
    options = "  accumulate_grad_batches: 2\n  precision: bf16\n"
    whole = make_experiment(
        tmp_path / "whole", SGD + "trainer:\n  epochs: 4\n" + options
    )
    trainer = Trainer(nn.Linear(1, 1), whole, regression_step)
    trainer.fit(make_loader(n=80, shuffle=True), make_loader())

    # 2 エポックで止めてから, last.pt から 4 エポックまで再開
    first = make_experiment(
        tmp_path / "first", SGD + "trainer:\n  epochs: 2\n" + options
    )
    Trainer(nn.Linear(1, 1), first, regression_step).fit(
        make_loader(n=80, shuffle=True), make_loader()
    )
    resumed = make_experiment(
        tmp_path / "resumed",
        SGD + "trainer:\n  epochs: 4\n"
        f"  resume_from: {first.run_dir / 'last.pt'}\n" + options
    )
    again = Trainer(nn.Linear(1, 1), resumed, regression_step)
    again.fit(make_loader(n=80, shuffle=True), make_loader())

    # 記録, 更新回数, final_model.pt が一致
    assert again.history.records == trainer.history.records
    assert again.global_step == trainer.global_step == 12
    assert same_weights(
        read_weights(resumed.run_dir / "final_model.pt"),
        read_weights(whole.run_dir / "final_model.pt")
    )


def test_init_weights_partial(tmp_path: Path) -> None:
    """
    trainer.init_weights で, ファイルの重みの一部を前置きを付け替えて読む
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 骨格だけを学習済みの重みから読む
    path = save_pretrained(tmp_path / "weights")
    experiment = make_experiment(
        tmp_path / "run", SGD + "trainer:\n  epochs: 1\n" + init_text(path)
    )
    trainer = Trainer(make_backbone_model(), experiment, regression_step)

    # 骨格は学習済みの値, 頭と使わないキーは報告に残る
    weights = read_weights(path)
    state = trainer.model.state_dict()
    for key, value in weights.items():
        if key.startswith("encoder."):
            target = "backbone." + key[len("encoder."):]
            assert torch.equal(state[target], value)
    report = trainer.init_weights_report
    assert sorted(report["missing"]) == ["head.bias", "head.weight"]
    assert report["unused"] == []
    log = (experiment.run_dir / "train.log").read_text(encoding="utf-8")
    assert "trainer.init_weights.path" in log


@pytest.mark.parametrize(
    "options, message",
    [
        ("    strict: true\n", "そろいません"),
        ("    source_prefix: nothing.\n", "始まる重みがありません"),
        ("    target_prefix: head.\n", "形がモデルと違います")
    ]
)
def test_init_weights_errors(
    tmp_path: Path, options: str, message: str
) -> None:
    """
    trainer.init_weights のキーがそろわない場合, 前置きに当たらない場合,
    形が違う場合に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    options: str
        trainer.init_weights に足す YAML
    message: str
        エラーメッセージに含まれる文

    Returns
    ----------
    None
    """
    # 骨格の前置きを外さずに頭に読むと形が違い, strict では頭が足りない
    path = save_pretrained(tmp_path / "weights")
    text = f"  init_weights:\n    path: {path}\n" + options
    if "prefix" not in options:
        text += "    source_prefix: encoder.\n    target_prefix: backbone.\n"
    elif "target_prefix" in options:
        text += "    source_prefix: encoder.0.\n"
    experiment = make_experiment(
        tmp_path / "run", SGD + "trainer:\n  epochs: 1\n" + text
    )
    with pytest.raises(ValueError, match=message):
        Trainer(make_backbone_model(), experiment, regression_step)


def test_init_weights_missing_file(tmp_path: Path) -> None:
    """
    trainer.init_weights.path のファイルが無い場合は, 出力先を作る前に止まる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 無いファイルで止まり, 出力先は作られない
    with pytest.raises(FileNotFoundError):
        make_experiment(
            tmp_path, "trainer:\n  init_weights:\n    path: nosuch.pt\n"
        )
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("ema", [False, True])
def test_trainable_only_resume(tmp_path: Path, ema: bool) -> None:
    """
    学習するパラメータだけのチェックポイントが軽くなり, そこから再開した
    学習が通しの学習と一致することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    ema: bool
        EMA も使うかどうか

    Returns
    ----------
    None
    """
    # 骨格を学習済みの重みにし, 学習するパラメータだけを保存する設定
    path = save_pretrained(tmp_path / "weights")
    options = init_text(path) + "  checkpoint:\n    trainable_only: true\n"
    if ema:
        options += "  ema:\n    decay: 0.5\n"

    # 通しで 4 エポック
    whole = make_experiment(
        tmp_path / "whole", SGD + "trainer:\n  epochs: 4\n" + options
    )
    trainer = Trainer(make_backbone_model(), whole, regression_step)
    trainer.fit(make_loader(shuffle=True), make_loader())

    # 2 エポックの last.pt は凍結した重みを持たず, 除いた名前を持つ
    first = make_experiment(
        tmp_path / "first", SGD + "trainer:\n  epochs: 2\n" + options
    )
    Trainer(make_backbone_model(), first, regression_step).fit(
        make_loader(shuffle=True), make_loader()
    )
    last = read_weights(first.run_dir / "last.pt")
    frozen = {
        "backbone.0.weight", "backbone.0.bias", "backbone.1.weight",
        "backbone.1.bias"
    }
    assert set(last["trainable_only"]["frozen"]) == frozen
    assert not frozen & set(last["model"])
    assert "backbone.1.running_mean" in last["model"]
    assert "head.weight" in last["model"]
    if ema:
        assert not {f"module.{key}" for key in frozen} & set(
            last["ema"]["state"]
        )

    # last.pt から 4 エポックまで再開すると, 記録と final_model.pt が一致
    resumed = make_experiment(
        tmp_path / "resumed",
        SGD + "trainer:\n  epochs: 4\n"
        f"  resume_from: {first.run_dir / 'last.pt'}\n" + options
    )
    again = Trainer(make_backbone_model(), resumed, regression_step)
    again.fit(make_loader(shuffle=True), make_loader())
    assert again.history.records == trainer.history.records
    final = read_weights(resumed.run_dir / "final_model.pt")
    assert same_weights(
        final, read_weights(whole.run_dir / "final_model.pt")
    )
    assert frozen <= set(final)


def test_trainable_only_resume_needs_frozen(tmp_path: Path) -> None:
    """
    学習するパラメータだけのチェックポイントは, 除いたパラメータを持たない
    モデルでは再開できないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 骨格を凍結して 1 エポック学習
    options = "  checkpoint:\n    trainable_only: true\n"
    first = make_experiment(
        tmp_path / "first", SGD + "trainer:\n  epochs: 1\n" + options
    )
    Trainer(make_backbone_model(), first, regression_step).fit(
        make_loader(), make_loader()
    )

    # 骨格の形が違うモデルでは補えずに止まる
    resumed = make_experiment(
        tmp_path / "resumed",
        SGD + "trainer:\n  epochs: 2\n"
        f"  resume_from: {first.run_dir / 'last.pt'}\n"
    )
    model = make_backbone_model()
    model.backbone[0] = nn.Linear(1, 4, bias=False)
    with pytest.raises(ValueError, match="補えません"):
        Trainer(model, resumed, regression_step).fit(
            make_loader(), make_loader()
        )


def test_trainable_only_best_from_best_pt(tmp_path: Path) -> None:
    """
    last.pt にベストモデルの重みを入れない設定でも, 学習するパラメータだけの
    best.pt からベストモデルの重みを戻せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習率を大きくして, 後のエポックで悪くなる学習
    text = (
        "optimizer:\n  name: SGD\n  params:\n    lr: 1.5\n"
        "trainer:\n  epochs: 3\n  checkpoint:\n    trainable_only: true\n"
        "    last_with_best: false\n"
    )
    first = make_experiment(tmp_path / "first", text)
    Trainer(make_backbone_model(), first, regression_step).fit(
        make_loader(), make_loader()
    )
    best = read_weights(first.run_dir / "best.pt")
    assert "trainable_only" in best
    assert "backbone.0.weight" not in best["model"]

    # 再開して, ベストモデルの重みが全ての重みで戻る
    resumed = make_experiment(
        tmp_path / "resumed",
        text.replace("epochs: 3", "epochs: 3\n  resume_from: "
                     f"{first.run_dir / 'last.pt'}")
    )
    again = Trainer(make_backbone_model(), resumed, regression_step)
    again.fit(make_loader(), make_loader())
    log = (resumed.run_dir / "train.log").read_text(encoding="utf-8")
    assert "best.pt から戻しました" in log
    restored = again.checkpoint.best_model_state
    assert restored is not None
    assert set(restored) == set(again.model.state_dict())


def test_init_from_trainable_only_checkpoint(tmp_path: Path) -> None:
    """
    学習するパラメータだけのチェックポイントを, 新しい学習の始める前に読む
    重みにできることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習するパラメータだけの last.pt を作る
    first = make_experiment(
        tmp_path / "first",
        SGD + "trainer:\n  epochs: 1\n"
        "  checkpoint:\n    trainable_only: true\n"
    )
    trainer = Trainer(make_backbone_model(), first, regression_step)
    trainer.fit(make_loader())

    # その頭の重みを新しい学習に読む
    second = make_experiment(
        tmp_path / "second",
        SGD + "trainer:\n  epochs: 1\n  init_weights:\n"
        f"    path: {first.run_dir / 'last.pt'}\n"
    )
    loaded = Trainer(make_backbone_model(), second, regression_step)
    assert torch.equal(
        loaded.model.head.weight.detach().cpu(),
        read_weights(first.run_dir / "last.pt")["model"]["head.weight"]
    )
    assert "backbone.0.weight" in loaded.init_weights_report["missing"]


def test_trainable_only_weights_only_best(tmp_path: Path) -> None:
    """
    重みだけの best.pt も, EMA のベストモデルの重みから学習しないパラメータを
    省くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # EMA と重みだけの best.pt で, 学習するパラメータだけを保存
    text = SGD + (
        "trainer:\n  epochs: 2\n  ema:\n    decay: 0.5\n"
        "  checkpoint:\n    trainable_only: true\n"
        "    best_weights_only: true\n"
    )
    experiment = make_experiment(tmp_path, text)
    Trainer(make_backbone_model(), experiment, regression_step).fit(
        make_loader(), make_loader()
    )

    # best.pt は頭とバッファだけ, final_model.pt は全ての重み
    best = read_weights(experiment.run_dir / "best.pt")
    assert best["weights_only"]
    assert "backbone.0.weight" in best["trainable_only"]["frozen"]
    assert "backbone.0.weight" not in best["model"]
    assert "head.weight" in best["model"]
    final = read_weights(experiment.run_dir / "final_model.pt")
    assert "backbone.0.weight" in final


def test_init_weights_rejects_pickled_objects(tmp_path: Path) -> None:
    """
    weights_only で読めない値を含むファイルは, 重みのファイルでないとして
    出力先を作る前に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # テンソルでない Python のオブジェクト (モデルそのもの) を保存
    path = tmp_path / "module.pt"
    torch.save(nn.Linear(1, 1), path)
    with pytest.raises(ValueError, match="state_dict か ML-Found"):
        make_experiment(
            tmp_path, f"trainer:\n  init_weights:\n    path: {path}\n"
        )
    assert not (tmp_path / "outputs").exists()


def test_trainable_only_resume_warns_unfrozen(tmp_path: Path) -> None:
    """
    再開元で凍結していて今は学習する重みを補う場合に, train.log に警告を
    書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 骨格を凍結して, 学習するパラメータだけを保存
    options = "  checkpoint:\n    trainable_only: true\n"
    first = make_experiment(
        tmp_path / "first", SGD + "trainer:\n  epochs: 1\n" + options
    )
    Trainer(make_backbone_model(), first, regression_step).fit(
        make_loader(), make_loader()
    )

    # 骨格の凍結を外して再開すると, 外した重みの名前を警告
    resumed = make_experiment(
        tmp_path / "resumed",
        SGD + "trainer:\n  epochs: 2\n"
        f"  resume_from: {first.run_dir / 'last.pt'}\n"
    )
    model = make_backbone_model()
    model.backbone.requires_grad_(True)
    Trainer(model, resumed, regression_step).fit(make_loader(), make_loader())
    log = (resumed.run_dir / "train.log").read_text(encoding="utf-8")
    assert "凍結していて今は学習する重み" in log
    assert "backbone.0.weight" in log


# 凍結した骨格の重みの名前 (make_backbone_model)
FROZEN = {
    "backbone.0.weight", "backbone.0.bias", "backbone.1.weight",
    "backbone.1.bias"
}

# 学習の後に, 変わった重みだけを保存する設定
FINAL_ONLY = "  checkpoint:\n    final_trainable_only: true\n"


def make_base_model(seed: int = 7) -> nn.Module:
    """
    決まった値の「学習済みの」骨格と, 学習する頭を持つモデルを作る関数

    Parameters
    ----------
    seed: int = 7
        骨格の値を決める種. 別の値にすると, 名前と形が同じ別のモデルになる

    Returns
    ----------
    model: nn.Module
        骨格を凍結したモデル (make_backbone_model と同じ形)
    """
    # 周りの乱数の流れを変えずに, 種だけで決まる値を設定
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = make_backbone_model()

    return model


def fit_model(
    root: Path, text: str, model: nn.Module, epochs: int = 2
) -> Trainer:
    """
    モデルを y = 2x + 1 で学習する関数

    Parameters
    ----------
    root: Path
        実験を置くディレクトリ
    text: str
        config の trainer に足す YAML
    model: nn.Module
        学習するモデル
    epochs: int = 2
        エポック数

    Returns
    ----------
    trainer: Trainer
        学習を終えた Trainer
    """
    experiment = make_experiment(
        root, SGD + f"trainer:\n  epochs: {epochs}\n" + text
    )
    trainer = Trainer(model, experiment, regression_step)
    trainer.fit(make_loader(shuffle=True), make_loader())

    return trainer


@pytest.mark.parametrize("ema", [False, True])
def test_final_trainable_only(tmp_path: Path, ema: bool) -> None:
    """
    変わった重みだけを保存する設定で, 凍結した重みがファイルに入らず, 元の
    モデルに重ねると全ての重みを保存した場合と同じ出力になることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    ema: bool
        EMA も使うかどうか

    Returns
    ----------
    None
    """
    # 同じ学習を, 既定の設定と, 変わった重みだけを保存する設定で実行
    options = "  ema:\n    decay: 0.5\n" if ema else ""
    whole = fit_model(tmp_path / "whole", options, make_base_model())
    light = fit_model(
        tmp_path / "light", FINAL_ONLY + "    trainable_only: true\n"
        + options, make_base_model()
    )
    assert light.history.records == whole.history.records

    # 既定では今まで通り final_model.pt だけ. 設定した場合は代わりのファイル
    # だけで, 骨格の重みは名前の記録だけが残る
    run_dir = light.experiment.run_dir
    assert not (whole.experiment.run_dir / "trained_weights.pt").exists()
    assert not (run_dir / "final_model.pt").exists()
    content = read_weights(run_dir / "trained_weights.pt")
    final = read_weights(whole.experiment.run_dir / "final_model.pt")
    assert content["format_version"] == 1
    assert set(content["omitted"]) == FROZEN
    assert set(content["model"]) == set(final) - FROZEN
    assert {"head.weight", "backbone.1.running_mean"} <= set(content["model"])

    # ベストモデルの重みは, 軽くした best.pt (EMA では checkpoint の中) とも同じ
    best = read_weights(run_dir / "best.pt")
    stored = best["checkpoint"]["best_model"] if ema else best["model"]
    assert light.final_weights == "best"
    assert same_weights(content["model"], stored)

    # 元のモデルに重ねると, 重みも出力も一致
    model = make_base_model()
    report = load_trained_weights(model, run_dir / "trained_weights.pt")
    assert set(report["omitted"]) == FROZEN
    assert set(report["loaded"]) == set(content["model"])
    assert same_weights(model.state_dict(), final)
    x = torch.linspace(-2, 2, 9).unsqueeze(1)
    whole.model.eval()
    model.eval()
    assert torch.equal(model(x), whole.model(x))
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "trained_weights.pt の重み: ベストモデル" in log


@pytest.mark.parametrize("ema", [False, True])
def test_final_trainable_only_resume(tmp_path: Path, ema: bool) -> None:
    """
    変わった重みだけを保存する設定でも, 途中から再開した学習が通しの学習と
    同じ trained_weights.pt になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    ema: bool
        EMA も使うかどうか

    Returns
    ----------
    None
    """
    options = FINAL_ONLY + "    trainable_only: true\n"
    if ema:
        options += "  ema:\n    decay: 0.5\n"
    whole = fit_model(tmp_path / "whole", options, make_base_model(), 4)
    first = fit_model(tmp_path / "first", options, make_base_model(), 2)
    last = first.experiment.run_dir / "last.pt"
    resumed = fit_model(
        tmp_path / "resumed", f"  resume_from: {last}\n" + options,
        make_base_model(), 4
    )

    # 記録と, 残した重み, 省いた重みの記録が一致
    assert resumed.history.records == whole.history.records
    left, right = [
        read_weights(trainer.experiment.run_dir / "trained_weights.pt")
        for trainer in (resumed, whole)
    ]
    assert same_weights(left["model"], right["model"])
    assert left["omitted"] == right["omitted"]
    assert set(left["omitted"]) == FROZEN

    # 学習の状態が無いので, trained_weights.pt からは再開できない
    path = resumed.experiment.run_dir / "trained_weights.pt"
    with pytest.raises(ValueError, match="last.pt を指定"):
        make_experiment(
            tmp_path / "again", f"trainer:\n  resume_from: {path}\n"
        )


def test_final_trainable_only_keeps_changed(tmp_path: Path) -> None:
    """
    凍結していても元のモデルに無い値の重み (trainer.init_weights で読んだ
    重み, 途中で学習してから凍結し直した重み) は, 省かずに残すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # init_weights で読んだ骨格は, 元のモデルに重ねても戻せないので残す
    path = save_pretrained(tmp_path / "weights")
    trainer = fit_model(
        tmp_path / "init", init_text(path) + FINAL_ONLY, make_base_model()
    )
    content = read_weights(trainer.experiment.run_dir / "trained_weights.pt")
    assert "backbone.0.weight" in content["model"]
    assert "backbone.0.weight" not in content["omitted"]
    assert same_weights(content["model"], {
        key: value for key, value in trainer.model.state_dict().items()
        if key not in content["omitted"]
    })

    # 1 エポック目だけ骨格の全結合層も学習し, 最後は凍結
    experiment = make_experiment(
        tmp_path / "again", SGD + "trainer:\n  epochs: 2\n" + FINAL_ONLY
    )
    model = make_base_model()
    trainer = Trainer(
        model, experiment, regression_step,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1)
    )
    model.backbone[0].requires_grad_(True)
    trainer.add_callback(
        lambda info: model.backbone[0].requires_grad_(False) and None
    )
    trainer.fit(make_loader(), make_loader())
    assert not any(p.requires_grad for p in model.backbone.parameters())
    file = experiment.run_dir / "trained_weights.pt"
    content = read_weights(file)
    assert set(content["omitted"]) == {
        "backbone.1.weight", "backbone.1.bias"
    }
    fresh = make_base_model()
    load_trained_weights(fresh, file)
    assert same_weights(fresh.state_dict(), model.state_dict())


def test_load_trained_weights_errors(tmp_path: Path) -> None:
    """
    trained_weights.pt を, 値の違う元のモデル, 形の違うモデルに重ねる場合と,
    別の形のファイルを読む場合に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    trainer = fit_model(tmp_path, FINAL_ONLY, make_base_model(), 1)
    path = trainer.experiment.run_dir / "trained_weights.pt"

    # 名前と形が同じでも値が違う元のモデルには重ねず, モデルも変えない
    other = make_base_model(seed=8)
    before = {key: value.clone() for key, value in other.state_dict().items()}
    with pytest.raises(ValueError, match="学習したときと違います"):
        load_trained_weights(other, path)
    assert same_weights(other.state_dict(), before)
    with pytest.raises(ValueError, match="重みの型"):
        load_trained_weights(make_base_model().double(), path)

    # 型だけが違うと分かっている場合は, 確認を外して重ねられる
    double = make_base_model().double()
    load_trained_weights(double, path, check_base=False)
    head = read_weights(path)["model"]["head.weight"]
    assert torch.equal(double.head.weight, head.double())

    # 足りない重み, 余る重み, 形の違いは全て名前を挙げて止まる
    model = make_base_model()
    model.head = nn.Linear(4, 2)
    model.add_module("tail", nn.Linear(1, 1))
    del model.backbone[1]
    with pytest.raises(ValueError) as info:
        load_trained_weights(model, path)
    message = str(info.value)
    assert "backbone.1.weight (モデルに無い)" in message
    assert "tail.weight (ファイルに無い)" in message
    assert "head.weight (ファイル (1, 4)、モデル (2, 4))" in message

    # state_dict だけのファイル, 重みでないファイル, 新しい形は読まない
    plain = tmp_path / "plain.pt"
    torch.save(model.state_dict(), plain)
    with pytest.raises(ValueError, match="だけのファイル"):
        load_trained_weights(model, plain)
    plain.write_text("重みではない", encoding="utf-8")
    with pytest.raises(ValueError, match="だけのファイル"):
        load_trained_weights(model, plain)
    for size in (0, 100, path.stat().st_size // 2):
        plain.write_bytes(path.read_bytes()[:size])
        with pytest.raises(ValueError, match="途中で切れて壊れている"):
            load_trained_weights(model, plain)
    torch.save({**read_weights(path), "format_version": 2}, plain)
    with pytest.raises(ValueError, match="バージョン 2 は読めません"):
        load_trained_weights(make_base_model(), plain)
    with pytest.raises(FileNotFoundError):
        load_trained_weights(model, tmp_path / "nosuch.pt")


def test_init_from_trained_weights(tmp_path: Path) -> None:
    """
    trained_weights.pt を trainer.init_weights.path に書くと, 残した重みから
    次の学習を始められることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    trainer = fit_model(tmp_path / "first", FINAL_ONLY, make_base_model())
    path = trainer.experiment.run_dir / "trained_weights.pt"
    experiment = make_experiment(
        tmp_path / "next", f"trainer:\n  init_weights:\n    path: {path}\n"
    )
    again = Trainer(make_base_model(), experiment, regression_step)
    assert same_weights(again.model.state_dict(), trainer.model.state_dict())
    assert set(again.init_weights_report["missing"]) == FROZEN


@pytest.mark.parametrize("prefix", ["", "encoder."])
def test_init_from_trained_weights_warns_other_base(
    tmp_path: Path, prefix: str
) -> None:
    """
    trained_weights.pt を読む元のモデルが学習したときと違えば警告し, 重みは
    読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    prefix: str
        読む側のモデルで重みの名前に付く前置き

    Returns
    ----------
    None
    """
    def build(seed: int) -> nn.Module:
        """
        名前に前置きが付いたモデルを作る関数

        Parameters
        ----------
        seed: int
            初期値の乱数のシード

        Returns
        ----------
        model: nn.Module
            読む側のモデル
        """
        model = make_base_model(seed)
        if prefix:
            model = nn.Sequential(OrderedDict(encoder=model))

        return model

    # 同じ元のモデルなら警告せず, 違うモデルなら省いた重みの名前を挙げて警告
    trainer = fit_model(tmp_path / "first", FINAL_ONLY, make_base_model(), 1)
    path = trainer.experiment.run_dir / "trained_weights.pt"
    text = (
        f"trainer:\n  init_weights:\n    path: {path}\n"
        f"    target_prefix: '{prefix}'\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Trainer(
            build(7), make_experiment(tmp_path / "same", text),
            regression_step
        )
    experiment = make_experiment(tmp_path / "other", text)
    with pytest.warns(UserWarning, match="学習したときと違います") as record:
        other = Trainer(build(8), experiment, regression_step)
    message = str(record[0].message)
    assert f"{prefix}backbone.0.weight" in message
    assert "head" not in message
    assert message in (experiment.run_dir / "train.log").read_text(
        encoding="utf-8"
    )
    assert torch.equal(
        other.model.state_dict()[f"{prefix}head.weight"],
        trainer.model.head.weight
    )


def test_trained_weights_of_partial_tensor(tmp_path: Path) -> None:
    """
    大きなテンソルの一部だけを学習しても, 省いた分までファイルに入らないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 先頭は凍結し, 残りだけを学習する 1 つのテンソル
    table = torch.zeros(100000)
    content = trained_weights(
        {"base": table[:99990], "extra": table[99990:]},
        {"base": weight_record(table[:99990])}
    )
    assert set(content["omitted"]) == {"base"}
    torch.save(content, tmp_path / "trained_weights.pt")
    assert (tmp_path / "trained_weights.pt").stat().st_size < 10000

    # 元から重みの分だけなら, 複製せずに保存
    whole = torch.ones(3)
    content = trained_weights({"whole": whole}, {})
    assert content["model"]["whole"].data_ptr() == whole.data_ptr()


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.int8, torch.bool, torch.complex64]
)
def test_weight_record(dtype: torch.dtype) -> None:
    """
    重みの記録が, NumPy に無い型, 並べ替えて連続していない重み, 空の重みでも
    中身で決まることを確かめる関数

    Parameters
    ----------
    dtype: torch.dtype
        重みの型

    Returns
    ----------
    None
    """
    value = torch.tensor([[0, 1, 0], [1, 1, 0]], dtype=dtype)
    record = weight_record(value)
    assert record["shape"] == [2, 3] and record["dtype"] == str(dtype)
    assert weight_record(value.t().t().clone()) == record
    assert weight_record(value.t().contiguous().t()) == record
    changed = value.clone()
    changed[0, 0] = 1
    assert weight_record(changed)["sha256"] != record["sha256"]
    assert weight_record(value.reshape(3, 2)) != record
    assert weight_record(value[:0])["shape"] == [0, 3]
    assert weight_record(value[0, 0])["shape"] == []
