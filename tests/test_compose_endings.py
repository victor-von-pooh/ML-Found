# 値を直接求める課題で, 答えに届く前に学習が終わったことを伝えるかのテスト
from pathlib import Path

import pytest
import torch
from test_compose import Net, evaluation, learn, solution

from ml_found import load_evaluations
from ml_found.compose import composer as composing

MOVING, RIVAL = "動いている途中で学習が終わった", "良し悪しの目安にはなりません"

# 左の辺の真ん中から熱を逃がす板. 材料を 3 割だけ置いて, 平均の温度を下げる
PLATE = {
    "constants": {"口": [[0.0 if 3 <= row <= 4 else 1.0] + [1.0] * 7
                        for row in range(8)]},
    "unknowns": {"密度": {"shape": [8, 8], "low": 0, "high": 1, "start": 0.3},
                 "温": {"shape": [8, 8], "low": 0, "high": 20}},
    "values": {"T": "温 * 口", "k": "0.01 + 密度^3",
               "kx": "(k[1:] + k[:-1]) / 2",
               "ky": "(k[:, 1:] + k[:, :-1]) / 2"},
    "terms": {
        "温度": {"formula": "sum(stop(kx) * diff(T, dim=0)^2) / 2 + sum(stop(ky)"
                          " * diff(T, dim=1)^2) / 2 - 0.01 * sum(T)"},
        "形": {"formula": "-sum(kx * stop(diff(T, dim=0))^2) - sum(ky * "
                         "stop(diff(T, dim=1))^2)"},
        "材料": {"formula": "mean(密度) <= 0.3"}
    },
    "measures": {"平均の温度": {"formula": "mean(T)"}},
    "steps": 20
}

# 答えに届く課題
SETTLED = {
    # 2 社の競争. 答えはどちらも 30
    "競争": ({
        "unknowns": {"甲": {"low": 0, "high": 100},
                     "乙": {"low": 0, "high": 100}},
        "terms": {"甲の損": {"formula": "-(90 - 甲 - stop(乙)) * 甲"},
                  "乙の損": {"formula": "-(90 - stop(甲) - 乙) * 乙"}}
    }, "甲", [30]),
    # 両端を固定したはりのたわみを, 曲げの力の釣り合いで解く
    "はり": ({
        "constants": {"端の番号": [0, 1, 7, 8]},
        "unknowns": {"w": {"shape": [9], "low": 0, "high": 5}},
        "terms": {
            "曲げ": {"formula": "sum((w[2:] - 2 * w[1:-1] + w[:-2])^2) * 256 / "
                              "1000 - sum(w) / 8"},
            "端": {"formula": "w[端の番号] = 0"}
        }
    }, None, None),
    # 決まった量の電流を, 3 本の並列の抵抗に分ける
    "抵抗": ({
        "constants": {"抵抗": [2, 4, 6]},
        "unknowns": {"i": {"shape": [3], "low": 0, "high": 20}},
        "terms": {"損失": {"formula": "sum(抵抗 * i^2) / 2"},
                  "合計": {"formula": "sum(i) = 11"}}
    }, "i", [6, 3, 2]),
    # 複素数の値を求める
    "複素数": ({
        "unknowns": {"z": {"low": -10, "high": 10, "complex": True}},
        "terms": {"差": {"formula": "(real(z) - 3)^2 + (imag(z) - 4)^2"}}
    }, None, None),
    # 確認に使う値が 0 に近づく. 変わった割合は大きいが, 答えには届いている
    "ずれ": ({
        "unknowns": {"a": {"low": 0, "high": 10}},
        "terms": {"差": {"formula": "(a - 4)^2"}},
        "measures": {"残ったずれ": {"formula": "abs(a - 4)"}}
    }, "a", [4]),
    # 終わりの 4 割に入ってから答えに届いて止まる
    "遅い始まり": ({
        "unknowns": {"a": {"low": 0, "high": 10}},
        "terms": {"差": {"formula": "where(progress < 0.65, 1, 0) * (a - 9)^2"
                                  " + where(progress < 0.65, 0, 1) * "
                                  "(a - 8)^2"}},
        "measures": {"a の値": {"formula": "a"}}
    }, "a", [8]),
    # 求める値は動き続けるが, 割合に直した値と費用は変わらない
    "割合": ({
        "constants": {"費用": [3, 1, 2]},
        "unknowns": {"z": {"shape": [3], "low": -30, "high": 30}},
        "values": {"割合": "softmax(z)"},
        "terms": {"費用の合計": {"formula": "sum(費用 * 割合)"}},
        "measures": {"一番安いものの割合": {"formula": "割合[1]"}}
    }, None, None)
}


def told(run_dir: Path) -> str:
    """
    式の値の表の説明を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    description: str
        説明
    """
    description = evaluation(run_dir, "terms")["description"]

    return description


def tables(run_dir: Path) -> list[str]:
    """
    実験に書いた評価の表の名前を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    names: list[str]
        名前
    """
    names = [item["name"] for item in load_evaluations(run_dir)]

    return names


@pytest.mark.parametrize("starts", [1, 3])
def test_unfinished_learning_is_told(tmp_path: Path, starts: int) -> None:
    """
    範囲を書いた課題でも, 答えに届く前に学習が終わったら, 変わった値と次にする
    ことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {**PLATE, "starts": starts}, epochs=20,
                       rate=2e-2, settle=True)
    for text in (told(run_dir), evaluation(run_dir, "solution")["description"],
                 evaluation(run_dir, "measures")["description"],
                 (run_dir / "train.log").read_text(encoding="utf-8")):
        assert MOVING in text and "平均の温度 が" in text
        assert "エポックを増やして" in text

    # 文と同じ値を, 評価の表からも読める
    table = evaluation(run_dir, "moving")
    row, = table["rows"]
    assert (row["since"], row["until"], table["epoch"]) == (12, 20, 20)
    assert (row["name"], row["kind"]) == ("平均の温度", "確認に使う値")
    assert f"{row['before']:.4g} から {row['after']:.4g} に" in told(run_dir)


def test_note_survives_resuming(tmp_path: Path) -> None:
    """
    検証を何エポックかごとにしても, 途中の保存から続きを学習しても, 同じ文で伝
    えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    sparse = {"rate": 2e-2, "valid_every_n_epochs": 3}
    _, whole = learn(tmp_path / "whole", PLATE, epochs=10, **sparse)
    _, half = learn(tmp_path / "half", PLATE, epochs=4, **sparse)
    _, again = learn(tmp_path / "again", PLATE, epochs=10, **sparse,
                     resume_from=str(half / "last.pt"))
    assert MOVING in told(whole) and told(again) == told(whole)
    assert evaluation(again, "moving")["rows"] == \
        evaluation(whole, "moving")["rows"]


@pytest.mark.parametrize("name", SETTLED)
def test_settled_learning_is_not_told(tmp_path: Path, name: str) -> None:
    """
    答えに届いた課題では, 何も伝えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        課題の名前

    Returns
    ----------
    None
    """
    definition, unknown, wanted = SETTLED[name]
    _, run_dir = learn(tmp_path, {**definition, "steps": 20}, epochs=100,
                       rate=2e-2, settle=True)
    if wanted is not None:
        assert solution(run_dir)[unknown] == pytest.approx(wanted, rel=1e-2)
    assert MOVING not in told(run_dir) and "moving" not in tables(run_dir)


def test_plate_settles_with_more_epochs(tmp_path: Path) -> None:
    """
    エポックを増やすと, 学習の温度が, 決めた置き方で釣り合う温度に近づくことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    gaps = []
    for epochs in (20, 160):
        composer, _ = learn(tmp_path / str(epochs), PLATE, epochs=epochs,
                            rate=2e-2, settle=True)
        scope = composer.composition.scope(composer.model, {})
        warm, k = scope["T"].detach(), scope["k"].detach()
        gaps.append(float((warm - balanced(k)).abs().mean()))
    assert gaps[1] < gaps[0] / 10


def balanced(k: torch.Tensor) -> torch.Tensor:
    """
    熱の伝わりやすさが決まった板の, 釣り合う温度を解く関数

    Parameters
    ----------
    k: torch.Tensor
        熱の伝わりやすさ

    Returns
    ----------
    warm: torch.Tensor
        温度
    """
    count, size = k.numel(), k.shape[1]
    matrix = torch.zeros(count, count, dtype=torch.float64)
    for here in range(count):
        row, column = divmod(here, size)
        for there, inside in ((here + 1, column + 1 < size),
                              (here + size, row + 1 < k.shape[0])):
            if inside:
                flow = (k.flatten()[here] + k.flatten()[there]) / 2
                matrix[here, here] += flow
                matrix[there, there] += flow
                matrix[here, there] -= flow
                matrix[there, here] -= flow
    free = torch.tensor(PLATE["constants"]["口"]).flatten() > 0
    warm = torch.zeros(count, dtype=torch.float64)
    warm[free] = torch.linalg.solve(
        matrix[free][:, free], torch.full((int(free.sum()),), 0.01).double()
    )
    warm = warm.reshape(k.shape).float()

    return warm


def test_learning_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中の値を写しても写さなくても, 学習の結果が同じことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        写す部分を外すもの

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path / "with", PLATE, epochs=6, rate=2e-2)
    assert composer.midway.epoch == 4
    monkeypatch.setattr(composing, "midway_of", lambda composer: None)
    plain, plain_dir = learn(tmp_path / "without", PLATE, epochs=6, rate=2e-2)
    assert plain.midway is None
    assert solution(plain_dir) == solution(run_dir)
    keys = [key for key in plain.history.records[-1] if key.startswith("va")]
    for row, other in zip(composer.history.records, plain.history.records):
        assert [row[key] for key in keys] == [other[key] for key in keys]


def test_models_are_not_told(tmp_path: Path) -> None:
    """
    モデルを学習する課題では, 途中の値を写さず, 何も伝えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "points": 16, "check_points": 16, "steps": 1,
        "models": {"u": {}}, "unknowns": {"a": {"low": 0, "high": 1}},
        "terms": {"差": {"formula": "mean((u(x) - a * x)^2)"}}
    }
    composer, run_dir = learn(tmp_path, definition, {"u": Net(1, 1)},
                              epochs=4, rate=2e-2)
    assert composer.midway is None and MOVING not in told(run_dir)


def test_rival_of_stopped_terms_is_told(tmp_path: Path) -> None:
    """
    stop を使う課題でだけ, 比べる相手が良し悪しの目安にならないことを伝えること
    を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name, wanted in (("競争", True), ("抵抗", False)):
        _, run_dir = learn(tmp_path / name, SETTLED[name][0], epochs=1)
        assert (RIVAL in told(run_dir)) == wanted
