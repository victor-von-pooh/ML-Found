# 値を直接求める課題で, 答えに届く前に学習が終わったことと, モデルを学習する課
# 題で, 値が良くなり続けている途中か, モデルやデータと一緒に求める数が動いている
# 途中で学習が終わったことを伝えるかのテスト
import math
import random
from pathlib import Path
from typing import Callable, Optional

import pytest
import torch
from test_compose import Net, evaluation, learn, solution

from ml_found import load_evaluations
from ml_found.compose import Composition
from ml_found.compose import composer as composing
from ml_found.compose.endings import (
    Mark, drifting_ending, goodness_of, growing_ending, growth_of,
    is_drifting, telling_names
)
from ml_found.compose.parts import Unknowns

MOVING, RIVAL = "動いている途中で学習が終わった", "良し悪しの目安にはなりません"
GROWING = "良くなり続けています"
DRIFTING = "学習の終わりまで同じ向きに動き続けた"

# 左の辺の真ん中から熱を逃がす板. 入力データを 3 割だけ置いて, 平均の温度を下げる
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
        "入力データ": {"formula": "mean(密度) <= 0.3"}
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
    モデルを学習する課題では, 途中の値を写さず, 確認に使う値が無ければ何も伝え
    ないことを確認する関数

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
    assert GROWING not in told(run_dir) and "moving" not in tables(run_dir)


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


def wave(epoch: int, size: float) -> float:
    """
    エポックごとに向きを変える, 決まった揺れを返す関数

    Parameters
    ----------
    epoch: int
        エポック
    size: float
        揺れの大きさ

    Returns
    ----------
    value: float
        揺れ
    """
    value = size * math.sin(2.4 * epoch)

    return value


@pytest.mark.parametrize(("value", "side", "known"), [
    # ゆっくり減る誤差と, 1 に近い割合. 割合は, 値の大きさとの比では 3% も良く
    # ならないが, 始めから良くなった量の 2 割ほどが, 残りの 6 割にある
    (lambda e: 0.3 + 0.3 * math.exp(-e / 60), "lower", None),
    (lambda e: 0.99 - 0.1 * math.exp(-e / 40), "higher", None),
    # 負の値と, 大きな定数を足した値
    (lambda e: -5 + 2 * math.exp(-e / 60), "lower", None),
    (lambda e: -120 - 80 * math.exp(-e / 60), "higher", None),
    (lambda e: 1000 + math.exp(-e / 60), "lower", None),
    # 0 をまたいで良くなる値
    (lambda e: -1 + 2 * math.exp(-e / 80), "lower", None),
    # 向きを書かず, 正しい値を書いた値. 近づいていれば, どちらの側からでもよい
    (lambda e: 0.4 + math.exp(-e / 60), None, 0.4),
    (lambda e: 0.4 - math.exp(-e / 60), None, 0.4),
    # 揺れながら良くなる値
    (lambda e: 0.3 + 0.3 * math.exp(-e / 60) + wave(e, 0.02), "lower", None)
])
def test_growing_value_is_found(
    value: Callable[[int], float], side: Optional[str],
    known: Optional[float]
) -> None:
    """
    学習の終わりまで良くなり続けた値を, 前と後の値と一緒に返すことを確認する関
    数

    Parameters
    ----------
    value: Callable[[int], float]
        エポックから値を返す関数
    side: Optional[str]
        良い向き
    known: Optional[float]
        既に分かっている最良の値

    Returns
    ----------
    None
    """
    points = [(epoch, value(epoch)) for epoch in range(1, 151)]
    growth = growth_of(points, goodness_of(side, known))
    assert (growth["since"], growth["until"]) == (60, 150)
    assert growth["before"] == pytest.approx(value(57), rel=0.1)
    assert growth["after"] == pytest.approx(value(147), rel=0.1)

    # 逆の向きなら, 悪くなり続けた値
    turned = {"lower": "higher", "higher": "lower"}.get(side)
    if turned:
        assert growth_of(points, goodness_of(turned, None)) is None


@pytest.mark.parametrize("value", [
    # 0 の近くまで下がった後の小さな揺れと, 始めから 0 の近くで揺れるだけの値
    lambda e: math.exp(-e / 4) + abs(wave(e, 1e-4)), lambda e: wave(e, 1e-3),
    # 0 の近くで, 残りがさらに半分になっても, 始めから見ればとても小さい
    lambda e: math.exp(-e / 4) + 1e-3 * math.exp(-e / 100),
    # 負の値のまわりで揺れるだけの値と, 負の側で悪くなる値
    lambda e: -3 + wave(e, 0.3), lambda e: -3 - 2 * math.exp(-e / 60),
    # 見始める前に止まった値と, 残りの前半で良くなって, そこで止まった値
    lambda e: 0.3 + 0.3 * math.exp(-e / 8),
    lambda e: 0.3 + 0.3 * max(1 - e / 90, 0),
    # 悪くなってから戻っただけの値
    lambda e: 0.3 + 0.2 * math.sin(math.pi * e / 150),
    # 変わらない値と, 数にならなかった値
    lambda e: 0.0, lambda e: math.nan if e == 100 else 1 / e
])
def test_settled_value_is_not_growing(value: Callable[[int], float]) -> None:
    """
    揺れているだけの値, もう止まった値, 悪くなった値を, 良くなり続けているとは
    みなさないことを確認する関数

    Parameters
    ----------
    value: Callable[[int], float]
        エポックから, 小さいほど良い値を返す関数

    Returns
    ----------
    None
    """
    points = [(epoch, value(epoch)) for epoch in range(1, 151)]
    assert growth_of(points, goodness_of("lower", None)) is None


def test_unclear_growth_is_not_found() -> None:
    """
    たまたま良くなったように見える値, 記録の少ない値, 良い向きの分からない値で
    は, 良くなり続けているとはみなさないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # -3 のまわりで揺れているだけなのに, 前より後が 0.26 小さくなった並び
    draws = random.Random(0)
    shaken = [(epoch, draws.gauss(-3, 0.3)) for epoch in range(1, 61)]
    assert growth_of(shaken, goodness_of("lower", None)) is None

    short = [(epoch, 1 / epoch) for epoch in range(1, 10)]
    assert growth_of(short, goodness_of("lower", None)) is None
    assert goodness_of(None, None) is None


# 曲線をモデルで学ぶ課題. 確認に使う値だけを, 元の曲線とのずれで測る
CURVE = {
    "places": {"x": [-3, 3]}, "points": 64, "check_points": 64, "steps": 2,
    "models": {"u": {}},
    "terms": {"合わせる": {"formula": "mse(u(x), sin(2 * x))"}},
    "measures": {"ずれ": {"formula": "sqrt(mse(u(x), sin(2 * x)))",
                          "better": "lower"},
                 "大きさ": {"formula": "mean(u(x)^2)"}}
}


def test_growing_model_is_told(tmp_path: Path) -> None:
    """
    モデルを学習する課題で, 値が良くなり続けている途中で学習が終わったら, 警告
    にせずに伝え, 評価の表にも残すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, CURVE, {"u": Net(1, 1)}, epochs=40,
                              rate=2e-3, settle=True)
    row, = evaluation(run_dir, "moving")["rows"]
    assert (row["name"], row["kind"]) == ("ずれ", "確認に使う値")
    assert (row["since"], row["until"]) == (16, 40)
    assert row["before"] > row["after"] > 0
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    seen = f"6 割でも、ずれ の検証の値が {row['before']:.4g} から "
    for text in (told(run_dir), log):
        assert seen in text and GROWING in text
        assert "エポックを増やして" in text
        assert MOVING not in text
    assert "WARNING" not in next(
        line for line in log.splitlines() if GROWING in line
    )

    # 見始める前の時点を答えに選んだら, 後の値は答えと関係が無い
    composer.checkpoint.best_epoch = 16
    assert not growing_ending(composer).rows
    composer.checkpoint.best_epoch = 17
    assert growing_ending(composer).rows


def test_early_stopped_model_is_told_to_wait(tmp_path: Path) -> None:
    """
    Early Stopping で早く終えた学習では, エポックでなく, 待つ回数を増やすことを
    勧めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # どんなに良くなっても改善とみなさない幅にして, 決まったエポックで止める
    stopping = {"use": True, "patience": 30, "min_delta": 100.0}
    composer, run_dir = learn(tmp_path, CURVE, {"u": Net(1, 1)}, epochs=400,
                              rate=2e-3, early_stopping=stopping)
    row, = evaluation(run_dir, "moving")["rows"]
    assert composer.early_stopping.stopped and row["until"] == 31
    assert "待つ回数 (trainer.early_stopping.patience) を増やして" in (
        told(run_dir)
    )
    assert "エポックを増やして" not in told(run_dir)


def test_fixed_model_is_not_told(tmp_path: Path) -> None:
    """
    学習しないモデルだけを使って値を求める課題では, 良くなり続けていたことを伝
    えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "models": {"u": {"frozen": True}}, "steps": 1,
        "unknowns": {"z": {"shape": [1], "low": -3, "high": 3}},
        "terms": {"差": {"formula": "sum((u(z) - 5)^2)"}},
        "measures": {"残り": {"formula": "sum((u(z) - 5)^2)",
                              "better": "lower"}}
    }
    _, run_dir = learn(tmp_path, definition, {"u": Net(1, 1)}, epochs=40)
    assert GROWING not in told(run_dir)


# モデルやデータと一緒に求めるが, 動き続けても案内しない値
SHAKEN = {
    # 湿度の高い件と低い件の代表の点を, モデルと一緒に学ぶ
    "代表": {
        "models": {"f": {"inputs": ["湿度"]}},
        "unknowns": {"代表": {"shape": [1, 2, 4]}},
        "values": {
            "近さ": "-sum((reshape(f(湿度), -1, 1, 4) - 代表)^2, dim=2)"
        },
        "terms": {"選ぶ": {"formula": "ce(近さ, (湿度[:, 0] > 0.5) * 1)"}}
    },
    # 縮めた数の並びの平均. 1 つずつの数の意味は, 学習の中で決まる
    "真ん中": {
        "models": {"f": {"inputs": ["湿度"]}},
        "unknowns": {"真ん中": {"shape": [1, 4]}},
        "terms": {
            "広げる": {"formula": "mean((f(湿度) - 9)^2)"},
            "求める": {"formula": "mean((stop(f(湿度)) - 真ん中)^2)"}
        }
    },
    # 誤差の重みを, モデルと一緒に決める. 誤差が小さくなる間は動き続ける
    "重み": {
        "models": {"f": {"inputs": ["湿度"]}},
        "unknowns": {"重み": {"shape": []}},
        "terms": {"当てる": {
            "formula": "exp(-重み) * mse(f(湿度)[:, :1], 湿度) + 重み"
        }}
    },
    # データだけから求める係数. 件を小分けに渡すので, 届いた後も揺れる
    "係数": {
        "unknowns": {"傾き": {"shape": []}, "切片": {"shape": []}},
        "terms": {"当てる": {
            "formula": "mse(傾き * 湿度 + 切片, (流量 - 250) / 20)"
        }}
    },
    # 毎回引き直す乱数の中心
    "乱数": {
        "models": {"f": {"inputs": ["湿度"]}},
        "unknowns": {"中心": {"shape": []}},
        "terms": {"寄せる": {"formula": "mean((1 + normal(64, 3) - 中心)^2)"},
                  "当てる": {"formula": "mean(f(湿度)^2)"}}
    }
}

# 求める値 a を使う式と, 使う人が a の大きさを見当付けられるか
FORMULAS = {
    "mean((温度 - a)^2)": True, "mean((stop(f(湿度)) - a)^2)": True,
    "mean((stop(答え) - a)^2)": True, "mean((g(湿度) - a)^2)": True,
    "d(f(湿度), 湿度) == a * f(湿度)": True, "a * f(湿度) + a == 流量": True,
    "mean((f(湿度) - a)^2)": False, "mean((答え - a)^2)": False,
    "mean((状態[-1] - a)^2)": False,
    "exp(-a) * mse(f(湿度), 流量) + a": False,
    "mse(f(湿度 + a), 流量)": False
}


def table_of(seed: int = 0) -> dict:
    """
    温度 (300 くらい) と湿度 (0 から 1) と, その 2 つで決まる流量の表を作る関数

    Parameters
    ----------
    seed: int = 0
        乱数の種

    Returns
    ----------
    tensors: dict
        分割ごとの列
    """
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for split in ("train", "valid"):
        wet = torch.rand(256, 1, generator=generator)
        warm = 300 + 5 * torch.randn(256, 1, generator=generator)
        tensors[split] = {"温度": warm, "湿度": wet,
                          "流量": 250 + 20 * torch.sin(4 * wet)}

    return tensors


def averaged(value: str, **setting: object) -> dict:
    """
    湿度から流量を当てるモデルと一緒に, 値の平均を求める課題を作る関数

    Parameters
    ----------
    value: str
        平均を取る値の式
    setting: object
        求める値の設定

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "models": {"f": {"inputs": ["湿度"]}},
        "unknowns": {"平均": {"shape": [], **setting}},
        "terms": {
            "当てる": {"formula": "mse(200 + 100 * f(湿度), 流量)"},
            "平均を求める": {"formula": f"mean(({value} - 平均)^2)"}
        },
        "measures": {"外れ": {
            "formula": "mse(200 + 100 * f(湿度), 流量)", "better": "lower"
        }},
        "best": "外れ", "unknown_lr": 0.02
    }

    return definition


@pytest.mark.parametrize("value", [
    "温度", "stop(200 + 100 * f(湿度))"
])
def test_drifting_value_is_told(tmp_path: Path, value: str) -> None:
    """
    データかモデルの値の平均に届く前に学習が終わったら, 伝えて, 求める値の名前を
    評価の表に残す. 大体の平均から始めるか, 範囲を書けば届くので, 伝えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: str
        平均を取る値の式

    Returns
    ----------
    None
    """
    options = {"networks": {"f": Net(1, 1)}, "tensors": table_of(),
               "epochs": 60, "batch_size": 64, "settle": True}
    composer, run_dir = learn(tmp_path / "far", averaged(value), **options)
    assert solution(run_dir)["平均"] < 10
    row, = evaluation(run_dir, "moving")["rows"]
    assert row["name"] == "平均" and row["before"] is None
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert DRIFTING in told(run_dir) and DRIFTING in log

    # 見始める前の時点を答えに選んだら, 後の値は答えと関係が無い
    composer.checkpoint.best_epoch = 42
    assert not drifting_ending(composer).rows
    composer.checkpoint.best_epoch = 43
    assert drifting_ending(composer).rows

    for name, setting in (("near", {"start": 290 if value == "温度" else 260}),
                          ("range", {"low": 0, "high": 500})):
        definition = averaged(value, **setting)
        if name == "near":
            definition["unknown_lr"] = 0.2
        _, run_dir = learn(tmp_path / name, definition, **options)
        assert solution(run_dir)["平均"] == pytest.approx(
            300 if value == "温度" else 256, abs=6
        )
        assert DRIFTING not in told(run_dir)


@pytest.mark.parametrize("name", SHAKEN)
def test_shaken_value_is_not_told(tmp_path: Path, name: str) -> None:
    """
    答えに届いて揺れているだけの数と, 学習の中で意味の決まる値では, 何も伝えな
    いことを確認する関数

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
    definition = SHAKEN[name]
    networks = {key: Net(1, 4) for key in definition.get("models", {})}
    composer, run_dir = learn(
        tmp_path, {**definition, "unknown_lr": 0.02}, networks,
        tensors=table_of(), epochs=100, batch_size=64
    )
    if name in ("係数", "乱数"):
        assert len(composer.trail.marks) == 100
    else:
        assert composer.trail is None
    assert DRIFTING not in told(run_dir)


@pytest.mark.parametrize("formula", FORMULAS)
def test_telling_names_have_meaning(formula: str) -> None:
    """
    学習するモデルと一緒に動く式の中の値を除くことを確認する関数

    stop した答え, 固定したモデルの答え, データだけを使う式と, 方程式の中の数は
    残す

    Parameters
    ----------
    formula: str
        求める値 a を使う式

    Returns
    ----------
    None
    """
    definition = {
        "models": {"f": {"inputs": ["湿度"]},
                   "g": {"inputs": ["湿度"], "frozen": True}},
        "unknowns": {"a": {"shape": []}, "b": {"shape": [2]}},
        "values": {"答え": "2 * f(湿度)"},
        "loops": {"進む": {"steps": 2, "state": {
            "状態": {"start": "湿度", "next": "f(状態)"}
        }}},
        "terms": {"求める": {"formula": formula},
                  "並び": {"formula": "mean((温度 - b)^2)"}}
    }
    composition = Composition(definition)
    unknowns = Unknowns(composition.settings["unknowns"])
    found = telling_names(composition, unknowns)
    assert found == (["a"] if FORMULAS[formula] else [])

    # その式でモデルを動かさないと書けば, 求める値だけが動く
    definition["terms"]["求める"]["moves"] = ["a"]
    assert telling_names(Composition(definition), unknowns) == ["a"]

    # 別の式でモデルと一緒に動く値も除く
    definition["terms"]["足す"] = {"formula": "mean(a * f(湿度))"}
    assert telling_names(Composition(definition), unknowns) == []


def walked(steps: int, push: float, seed: int, count: int = 32) -> list[Mark]:
    """
    乱数で揺れながら, 決めた割合で一方向に動く値の, 5 回の写しを作る関数

    Parameters
    ----------
    steps: int
        写しの間の更新の回数
    push: float
        学習率に対する, 一方向に動く割合
    seed: int
        乱数の種
    count: int = 32
        要素の数

    Returns
    ----------
    marks: list[Mark]
        写した値 (学習率は 1. 始めの写しでの値は 0)
    """
    generator = torch.Generator().manual_seed(seed)
    signs = 2.0 * torch.randint(0, 2, (4, steps, count), generator=generator)
    moves = (push + (1 - push) * (signs - 1)).sum(1)
    places = [torch.zeros(count), *moves.cumsum(0)]
    marks = [Mark(number, number * steps, {"a": float(number * steps)},
                  {"a": place}) for number, place in enumerate(places)]

    return marks


@pytest.mark.parametrize("steps", [4, 10, 40, 400])
def test_wandering_value_is_not_drifting(steps: int) -> None:
    """
    更新の回数が少なくても, 揺れているだけの値は動き続けているとみなさず, 回数が
    足りれば, 揺れながら動き続ける値を見つけることを確認する関数

    Parameters
    ----------
    steps: int
        区間の更新の回数

    Returns
    ----------
    None
    """
    still = [is_drifting(walked(steps, 0.0, seed), "a")
             for seed in range(50)]
    pushed = [is_drifting(walked(steps, 0.8, seed), "a")
              for seed in range(50)]
    assert sum(still) <= 1 and all(pushed) == (steps >= 40)
    if steps < 9:
        assert not any(pushed)


def test_complex_value_is_watched(tmp_path: Path) -> None:
    """
    複素数の値は, 実部と虚部に分けて見る. 実部だけが届いていなくても伝えることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = averaged("湿度")
    definition["unknowns"]["中心"] = {"shape": [], "complex": True}
    definition["terms"]["寄せる"] = {
        "formula": "mean((real(中心) - 温度)^2 + (imag(中心) - 湿度)^2)"
    }
    composer, run_dir = learn(
        tmp_path, definition, {"f": Net(1, 1)}, tensors=table_of(), epochs=60,
        batch_size=64
    )
    assert composer.trail.marks[0].values["中心"].shape == (2,)
    row, = evaluation(run_dir, "moving")["rows"]
    assert row["name"] == "中心" and DRIFTING in told(run_dir)


def test_watching_keeps_learning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    モデルと一緒に求める値の動きを写しても写さなくても, 学習の結果が同じことを確
    認する関数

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
    found = []
    for name in ("with", "without"):
        torch.manual_seed(0)
        composer, run_dir = learn(
            tmp_path / name, averaged("温度"), {"f": Net(1, 1)},
            tensors=table_of(), epochs=5, batch_size=64
        )
        found.append((composer.trail is None, solution(run_dir)))
        monkeypatch.setattr(composing, "is_shaken", lambda *given: False)
    assert [plain for plain, _ in found] == [False, True]
    assert found[0][1] == found[1][1]
