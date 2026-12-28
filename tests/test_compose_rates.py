# モデルと一緒に求める値だけを, 別の学習率 (unknown_lr) で動かすことのテスト
from pathlib import Path
from typing import Any, Optional

from omegaconf import OmegaConf
import pytest
from test_compose import Net, learn, solution
from test_compose_pairing import Drawer, coded, images_of
import torch

from ml_found.compose import Composer, definition_errors
from ml_found.compose.checks import rate_errors

# モデルが sin(x) に合う間に, 範囲の端に近い答え (9 と -8) も求める
LINE = {
    "places": {"x": [-3, 3]},
    "unknowns": {"高さ": {"low": 0, "high": 10, "start": 5},
                 "深さ": {"low": -10, "high": 0, "start": -5}},
    "models": {"f": {"inputs": ["x"]}},
    "terms": {"波": {"formula": "mean((f(x) - sin(x)) ** 2)"},
              "高さ": {"formula": "(高さ - 9) ** 2"},
              "深さ": {"formula": "(深さ + 8) ** 2"}},
    "steps": 10, "points": 64, "check_points": 64
}


def fitted(
    folder: Path, unknown_lr: Any = None, epochs: int = 6, **options: Any
) -> tuple[Composer, Path]:
    """
    モデルと求める値を一緒に学習する関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    unknown_lr: Any = None
        求める値の学習率 (None なら書かない)
    epochs: int = 6
        エポック数
    options: Any
        learn に渡す設定

    Returns
    ----------
    result: tuple[Composer, Path]
        学習を終えた Composer と, 実験のディレクトリ
    """
    definition = LINE if unknown_lr is None else {
        **LINE, "unknown_lr": unknown_lr
    }
    torch.manual_seed(0)
    result = learn(folder, definition, {"f": Net(1, 1)}, epochs=epochs,
                   rate=1e-3, **options)

    return result


def rates_of(composer: Composer) -> tuple[set, set]:
    """
    モデルの重みと, 求める値の学習率を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    rates: tuple[set, set]
        モデルの学習率と, 求める値の学習率 (同じ値は 1 つにまとめる)
    """
    free = {id(value) for value in composer.model.unknowns.parameters()}
    rates: tuple[set, set] = (set(), set())
    for group in composer.optimizer.param_groups:
        for param in group["params"]:
            rates[id(param) in free].add(group["lr"])

    return rates


def test_values_reach_the_edge_with_their_own_rate(tmp_path: Path) -> None:
    """
    モデルに合う学習率では届かない答えに, 求める値だけの学習率なら届くことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    same, run_dir = fitted(tmp_path / "same", epochs=12, settle=True)
    near = solution(run_dir)
    assert abs(near["高さ"][0] - 9) > 3 and abs(near["深さ"][0] + 8) > 2
    assert len(same.optimizer.param_groups) == 1

    _, run_dir = fitted(tmp_path / "own", 0.1, epochs=12, settle=True)
    found = solution(run_dir)
    assert found["高さ"] == pytest.approx([9], abs=0.1)
    assert found["深さ"] == pytest.approx([-8], abs=0.1)


@pytest.mark.parametrize("optimizer", ["Adam", "SGD"])
def test_only_unknowns_use_the_written_rate(
    tmp_path: Path, optimizer: str
) -> None:
    """
    モデルは config の学習率のまま, 求める値だけが書いた学習率で動くことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    optimizer: str
        optimizer の名前

    Returns
    ----------
    None
    """
    composer, _ = fitted(tmp_path / "own", "1e-2", epochs=1,
                         optimizer=optimizer)
    assert rates_of(composer) == ({1e-3}, {1e-2})
    composer, _ = fitted(tmp_path / "same", epochs=1, optimizer=optimizer)
    assert rates_of(composer) == ({1e-3}, {1e-3})


def test_unknown_rate_falls_with_the_model(tmp_path: Path) -> None:
    """
    学習率を下げる設定では, 求める値の学習率も同じ割合で下がることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = fitted(tmp_path, 0.02, epochs=4, settle=True)
    groups = composer.optimizer.param_groups
    assert [group["lr"] for group in groups] == pytest.approx([0, 0],
                                                              abs=1e-9)
    assert [group["initial_lr"] for group in groups] == [1e-3, 0.02]


@pytest.mark.parametrize(("optimizer", "passed", "words"), [
    # 1 エポックに 5 回更新するので 4 × 5 倍
    ("Adam", 1e-3 * 20, "config の 0.001 の 20 倍の 0.02 に上げます"),
    # SGD では, 小分けに渡す値の学習率を上げない
    ("SGD", 0.05, "z の学習率は、compose の unknown_lr に書いた 0.05 です。")
])
def test_passed_rows_keep_their_raised_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer: str,
    passed: float, words: str
) -> None:
    """
    件と一緒に小分けに渡す値の学習率は, 上げる課題では更新の回数から決めたままで,
    ほかの求める値が書いた学習率で動くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        計算の軽い課題でも小分けに渡すために使う
    optimizer: str
        optimizer の名前
    passed: float
        小分けに渡す値の学習率
    words: str
        学習の始めに伝える文に入る言葉

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    count, images = 40, images_of(40)
    definition = coded(count)
    definition["unknowns"] = {**definition["unknowns"],
                              "明るさ": {"low": 0, "high": 1}}
    definition["terms"] = {**definition["terms"],
                           "明るさ": {"formula": "(明るさ - 0.9) ** 2"}}
    definition["unknown_lr"] = 0.05
    composer, run_dir = learn(
        tmp_path, definition, {"G": Drawer()}, epochs=1, rate=1e-3,
        tensors={"train": images, "test": images}, batch_size=8,
        optimizer=optimizer
    )
    scaled = composer.model.unknowns.scaled
    rates = {id(param): group["lr"] for group
             in composer.optimizer.param_groups for param in group["params"]}
    assert composer.composition.followed == ("z",)
    assert rates[id(scaled["z"])] == pytest.approx(passed)
    assert rates[id(scaled["明るさ"])] == 0.05
    assert {rates[id(param)] for param
            in composer.model.networks.parameters()} == {1e-3}
    assert words in (run_dir / "train.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("rate", [0, -0.1, "速い", True, float("inf")])
def test_wrong_rates_are_told(rate: Any) -> None:
    """
    学習率に使えない値を, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    rate: Any
        書いた値

    Returns
    ----------
    None
    """
    errors = definition_errors({**LINE, "unknown_lr": rate}, {"f": Net(1, 1)})
    assert errors == [
        f"unknown_lr には、0 より大きい数を書いてください ({rate})。例: 0.02。"
    ]


@pytest.mark.parametrize(("optimizer", "scheduler", "words"), [
    ("LBFGS", None, "optimizer が LBFGS の学習では"),
    ("Adam", "OneCycleLR", "scheduler が OneCycleLR の学習では"),
    ("Adam", "CyclicLR", "scheduler が CyclicLR の学習では"),
    ("Adam", "CosineAnnealingLR", None), ("SGD", None, None)
])
def test_settings_with_one_rate_are_told(
    optimizer: str, scheduler: Optional[str], words: Optional[str]
) -> None:
    """
    値ごとに学習率を分けられない設定を, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    optimizer: str
        optimizer の名前
    scheduler: Optional[str]
        scheduler の名前
    words: Optional[str]
        伝える文に入る言葉 (None なら伝えない)

    Returns
    ----------
    None
    """
    cfg = OmegaConf.create({
        "optimizer": {"name": optimizer, "params": {"lr": 1e-3}},
        "scheduler": {"name": scheduler}, "optimizers": {}
    })
    errors = rate_errors(cfg)
    assert len(errors) == (words is not None)
    assert all(words in error and "unknown_lr を消してください" in error
               for error in errors)


def test_named_optimizers_have_their_own_rate() -> None:
    """
    名前付きの Optimizer では, 求める値を動かす行を足すように伝えることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cfg = OmegaConf.create({
        "optimizers": {"モデル": {"name": "Adam", "modules": ["networks"]}}
    })
    errors = rate_errors(cfg)
    assert len(errors) == 1
    assert "optimizers に unknowns を動かす行を足して" in errors[0]


def test_resume_gives_the_same_values(tmp_path: Path) -> None:
    """
    途中から再開しても, 通しで学習したときと同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    whole, _ = fitted(tmp_path / "whole", 0.02, epochs=4)
    _, half = fitted(tmp_path / "half", 0.02, epochs=2)
    path = str(half / "last.pt")
    again, _ = fitted(tmp_path / "again", 0.02, epochs=4, resume_from=path)
    state = again.model.state_dict()
    for name, value in whole.model.state_dict().items():
        assert torch.equal(state[name], value), name

    # 値を変えても, 再開元の学習率で続ける. そのことを伝える
    with pytest.warns(UserWarning, match="求める値は、再開元の 0.02 から続けま"):
        changed, _ = fitted(tmp_path / "changed", 0.05, epochs=3,
                            resume_from=path)
    assert rates_of(changed) == ({1e-3}, {0.02})


@pytest.mark.parametrize(("first", "second", "words"), [
    (0.02, None, "unknown_lr: 0.02 を書いてください"),
    (None, 0.02, "compose の unknown_lr を消してください")
])
def test_resume_stops_when_only_one_is_divided(
    tmp_path: Path, first: Optional[float], second: Optional[float],
    words: str
) -> None:
    """
    片方だけが学習率を分けた学習では, 続きを学習せずに直し方を伝えることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    first: Optional[float]
        再開元の unknown_lr
    second: Optional[float]
        今回の unknown_lr
    words: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    _, half = fitted(tmp_path / "half", first, epochs=1)
    with pytest.raises(ValueError, match="再開元は、求める値") as told:
        fitted(tmp_path / "again", second, epochs=2,
               resume_from=str(half / "last.pt"))
    assert words in str(told.value)
