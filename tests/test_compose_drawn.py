# 更新のたびに乱数を引き直す課題で, 最後の時点を答えにするかのテスト
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from ml_found.compose.composer import Composer
from ml_modelcontrol import build_model, default_spec
from test_compose import evaluation, learn, solution
from test_compose_portable import left

# 直線の傾きと切片の分布を求める課題の, 件数と測った値のばらつき
COUNT, SPREAD = 40, 0.3

# 落ちてくる玉を, 1 歩ずつ動かす皿で受ける課題. 皿は端で外に出ない
SEEN = "cat(one_hot(列, 3), one_hot({place}, 3), dim=1)"
CHANCE = ("log_softmax(P(" + SEEN + ") - 100 * stack({place} == 0, "
          "0 * {place}, {place} == 2, dim=1))")

# ノイズを 1 に移すだけの, 早く終わる課題
SHIFT = {"models": {"G": {}}, "values": {"z": "normal(32, 2)"},
         "terms": {"ずれ": {"formula": "mean((G(z) - 1)^2)"}},
         "measures": {"大きさ": {"formula": "mean(G(z)^2)"}}, "steps": 2}


def network(inputs: int, outputs: int) -> nn.Module:
    """
    列の並びを受け取り, 列の並びを返すモデルを組み立てる関数

    Parameters
    ----------
    inputs: int
        入力の列の数
    outputs: int
        出力の列の数

    Returns
    ----------
    network: nn.Module
        モデル
    """
    network = build_model(default_spec(
        {"x": {"shape": [inputs]}}, {"out": {"shape": [outputs]}}, width=16,
        depth=2
    ), seed=0)

    return network


def line() -> tuple[dict, dict, list, list]:
    """
    直線の傾きと切片の分布を求める課題と, 手計算の答えを返す関数

    事前の分布は標準正規分布, 測った値のばらつきは決まった大きさの正規分布なので,
    答えも正規分布になり, 真ん中と広がりを行列の計算だけで求められる

    Parameters
    ----------
    None

    Returns
    ----------
    result: tuple[dict, dict, list, list]
        定義, 渡すデータ, 真ん中の正しい値, 広がりの正しい値
    """
    x = torch.linspace(-1, 1, COUNT, dtype=torch.float64)
    noise = torch.randn(COUNT, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(0))
    y = 1.3 * x - 0.4 + SPREAD * noise
    table = torch.stack([x, torch.ones_like(x)], dim=1)
    wide = torch.linalg.inv(table.T @ table / SPREAD**2 + torch.eye(2))
    middle = wide @ table.T @ y / SPREAD**2
    definition = {
        "unknowns": {"真ん中": {"shape": [2]}, "広がりのlog": {"shape": [2]}},
        "values": {
            "引いた": "真ん中 + exp(広がりのlog) * normal(64, 2)",
            "予測": "x @ transpose(引いた[:, 0:1]) + transpose(引いた[:, 1:2])"
        },
        "terms": {
            "当てはまり": {
                "formula": f"sum((予測 - y)^2) / 64 / (2 * {SPREAD}^2)"
            },
            "事前との近さ": {"formula": "sum(exp(2 * 広がりのlog) + 真ん中^2 - 1 "
                                    "- 2 * 広がりのlog) / 2"}
        },
        "measures": {"狭い方の広がり": {"formula": "exp(広がりのlog)[1]"}},
        "steps": 20
    }
    given = {"x": x.float()[:, None], "y": y.float()[:, None]}

    return definition, given, middle.tolist(), wide.diag().sqrt().tolist()


def catching() -> dict:
    """
    落ちてくる玉を皿で受ける課題を返す関数

    小さくする式は「報酬 x 選んだ手の確率の log」なので, 値は良さを表さない

    Parameters
    ----------
    None

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "models": {"P": {}},
        "values": {
            "列": "randint(3, 128)", "始め": "randint(3, 128)",
            "手": "stop(皿[1:3]) - stop(皿[0:2]) + 1",
            "手のlog": f"sum({CHANCE.format(place='始め')} * one_hot(手[0], 3)"
                     f" + {CHANCE.format(place='stop(皿[1])')} "
                     "* one_hot(手[1], 3), dim=1)",
            "受けた": "where(皿[-1] == 列, 1, 0)"
        },
        "loops": {"2 歩": {"steps": 2, "state": {"皿": {
            "start": "始め",
            "next": f"皿 + pick({CHANCE.format(place='皿')}) - 1"
        }}}},
        "terms": {"受ける": {
            "formula": "-mean((受けた - mean(受けた)) * 手のlog)"
        }},
        "measures": {"受けた割合": {"formula": "mean(受けた)", "known": 1}},
        "uses": {"手の点": {"formula": "P(one_hot(randint(6, 件数), 6))"}},
        "steps": 20
    }

    return definition


def state_of(run_dir: Path) -> dict:
    """
    実験の run.json を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    state: dict
        実験の状態
    """
    state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    return state


def check_last(composer: Composer, run_dir: Path, name: str) -> int:
    """
    最後の時点を答えにし, 結果のどこにも途中の時点を残していないことを確認する
    関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    run_dir: Path
        実験のディレクトリ
    name: str
        測る式の名前

    Returns
    ----------
    epoch: int
        検証の loss が一番小さかったエポック
    """
    records = composer.history.records
    state = state_of(run_dir)
    assert state["final_weights"] == "last" and not state["select_best"]
    assert state["best_epoch"] is None and state["best_value"] is None
    found = evaluation(run_dir, "measures")
    assert found["epoch"] == len(records)
    assert found["rows"][0][name] == pytest.approx(
        records[-1][f"valid/{name}"], rel=1e-5
    )
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "最後の時点を答えにします。" in log
    assert "final_model.pt の重み: 最後のエポック" in log
    assert "ベストモデルのエポック" not in log

    # 推論で読む重みも, 最後の時点のもの
    final = torch.load(run_dir / "final_model.pt", weights_only=True)
    last = torch.load(run_dir / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(final[key], last[key]) for key in last)
    epoch = min(records, key=lambda record: record["valid/loss"])["epoch"]

    return epoch


@pytest.mark.parametrize("seed", [0, 1])
def test_spread_matches_the_hand_answer(tmp_path: Path, seed: int) -> None:
    """
    引き直した乱数で分布を求める課題の答えが, 手計算の真ん中と広がりに合うことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    seed: int
        実験の種

    Returns
    ----------
    None
    """
    definition, given, middle, width = line()
    composer, run_dir = learn(tmp_path, definition, given=given, epochs=150,
                              rate=2e-2, settle=True, seed=seed)
    assert check_last(composer, run_dir, "狭い方の広がり") < 150
    found = solution(run_dir)
    assert found["真ん中"] == pytest.approx(middle, abs=0.01)
    assert [math.exp(value) for value in found["広がりのlog"]] == (
        pytest.approx(width, rel=0.05)
    )


def test_learned_policy_is_kept(tmp_path: Path) -> None:
    """
    小さくする値が良さを表さない課題で, 学び終えた方策が答えになり, 推論で使う式
    の重みも同じ時点になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, catching(), {"P": network(6, 3)},
                              epochs=30, rate=5e-3, settle=True)
    early = check_last(composer, run_dir, "受けた割合")
    records = composer.history.records
    assert records[early - 1]["valid/受けた割合"] < 0.9
    assert evaluation(run_dir, "measures")["rows"][0]["受けた割合"] > 0.98

    # 残した式だけで計算した値と, 最後の時点のモデルの値を比べる
    model = left(run_dir)[0]["手の点"]
    last = torch.load(run_dir / "last.pt", weights_only=False)["model"]
    policy = network(6, 3)
    policy.load_state_dict({
        key.removeprefix("networks.P."): value for key, value in last.items()
    })
    places = torch.randint(6, (9,), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        torch.testing.assert_close(
            model(count=9, generator=torch.Generator().manual_seed(3)),
            policy.eval()(torch.eye(6)[places])
        )


@pytest.mark.parametrize("change", [
    # 学習率を終わりまで下げない
    {"settle": False},
    {"settle": False, "scheduler": {"name": "StepLR",
                                    "params": {"step_size": 2}}},
    # 選び方を書いた
    {"monitor": "valid/loss"}, {"best": "大きさ"},
    {"early_stopping": {"use": True, "patience": 3}},
    # 乱数を 1 度だけ引く
    {"once": True},
    # 検証用のデータを分けた
    {"split": True}
])
def test_best_moment_is_still_chosen(tmp_path: Path, change: dict) -> None:
    """
    最後の時点の値が揺れている課題, 選び方を書いた課題, 乱数を引き直さない課題,
    検証用のデータがある課題では, 今までどおり最良の時点を選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        課題と設定で変える所

    Returns
    ----------
    None
    """
    change = {"settle": True, **change}
    definition, tensors = {**SHIFT, "steps": 2}, None
    if "best" in change:
        definition["best"] = change.pop("best")
        definition["measures"] = {"大きさ": {**SHIFT["measures"]["大きさ"],
                                          "better": "lower"}}
    if change.pop("once", False):
        definition["constants"] = {"z": "normal(32, 2)"}
        del definition["values"]
    if change.pop("split", False):
        tensors = {split: {"x": torch.rand(8, 2)} for split
                   in ("train", "valid")}
        definition["terms"] = {"ずれ": {"formula": "mse(G(x + 0.1 * noise(x)), "
                                                 "x)"}}
        del definition["steps"]
    composer, run_dir = learn(tmp_path, definition, {"G": network(2, 2)},
                              tensors=tensors, epochs=3, **change)
    assert composer.final_weights == "best"
    state = state_of(run_dir)
    assert state["select_best"]
    assert state["best_epoch"] == composer.checkpoint.best_epoch > 0


def test_start_is_chosen_at_the_last_moment(tmp_path: Path) -> None:
    """
    始めの値を何通りも試す課題では, 答えにする組も最後の時点で選び, 組ごとの表に
    も最後のエポックを書くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"low": -3, "high": 3}},
        "values": {"形": "p + 0.3 * normal(64)"},
        "terms": {"悪さ": {"formula": "mean(cos(3 * 形) + 0.1 * 形^2)"}},
        "measures": {"答えの大きさ": {"formula": "abs(p)"}},
        "starts": 8, "steps": 10
    }
    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=2e-2,
                              settle=True)
    check_last(composer, run_dir, "答えの大きさ")
    table = evaluation(run_dir, "starts")
    assert table["epoch"] == 20
    chosen, = [row for row in table["rows"] if row["chosen"]]
    assert chosen["total"] == min(row["total"] for row in table["rows"])


def test_rows_solved_together_have_no_spare_data(tmp_path: Path) -> None:
    """
    学習の件ごとの値を求める課題は, 検証にも同じ件を使うので, 検証用のデータが無
    いとみなして最後の時点を答えにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = {split: {"x": torch.rand(8, 2)} for split in ("train", "valid")}
    definition = {
        "unknowns": {"印": {"shape": [2], "each": True}},
        "terms": {"ずれ": {"formula": "mean((印 + 0.1 * noise(印) - x)^2)"}},
        "measures": {"大きさ": {"formula": "mean(印^2)"}}
    }
    composer, run_dir = learn(tmp_path, definition, tensors=tensors, epochs=3,
                              settle=True)
    assert composer.composition.paired
    check_last(composer, run_dir, "大きさ")


def test_broken_or_stopped_last_moment_is_refused(tmp_path: Path) -> None:
    """
    最後の時点の値か重みが有限でないときと, 途中で止めたときは, 最後の時点を答え
    にしないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path, SHIFT, {"G": network(2, 2)}, epochs=3,
                        settle=True)
    assert composer.has_settled()
    record = composer.history.records[-1]
    kept, record["valid/loss"] = record["valid/loss"], float("inf")
    assert not composer.has_settled()
    record["valid/loss"] = kept
    for name in ("stopped_by_request", "partial_weights"):
        setattr(composer, name, True)
        assert not composer.has_settled()
        setattr(composer, name, False)
    assert composer.has_settled()
    with torch.no_grad():
        next(composer.model.parameters()).view(-1)[0] = float("nan")
    assert not composer.has_settled()


def test_resumed_answer_is_the_same(tmp_path: Path) -> None:
    """
    途中で止めて続きを学習しても, 通しで学習した答えと同じになることを確認する関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition, given, *_ = line()
    whole = learn(tmp_path / "whole", definition, given=given, epochs=6,
                  settle=True)[1]
    half, half_dir = learn(tmp_path / "half", definition, given=given,
                           epochs=3, scheduler={
                               "name": "CosineAnnealingLR",
                               "params": {"T_max": 6}
                           })
    assert half.final_weights == "best"
    again, run_dir = learn(
        tmp_path / "again", definition, given=given, epochs=6, settle=True,
        resume_from=str(half_dir / "last.pt")
    )
    assert again.final_weights == "last"
    assert solution(run_dir) == solution(whole)
