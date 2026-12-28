# 守る条件を破ったまま止まったときに, 始めの値からやり直す retry のテスト
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_compose import evaluation, learn, solution
import torch

from ml_found.compose.parts import Multiplier
from ml_found.compose.retry import RAISE, return_to_begin

# やり直したことを知らせるログの文
AGAIN = "どの値を動かしても直らない所で止まりました"

# 体積が 1000 で, 面積の最も小さい箱. 答えは 1 辺が 10 の立方体
BOX = {
    "unknowns": {name: {"low": 0, "high": 100} for name in "xyz"},
    "terms": {"面積": {"formula": "2 * (x * y + y * z + z * x)"},
              "体積": {"formula": "x * y * z = 1000"}},
    "steps": 50
}

# 曲げの強さを守る, 断面の最も小さいはり. 答えは高さが幅の 3 倍で, 1.5 * 幅^3
# が 1000 になる
BEAM = {
    "unknowns": {"b": {"low": 0, "high": 50}, "h": {"low": 0, "high": 50}},
    "terms": {"断面": {"formula": "b * h"},
              "強さ": {"formula": "b * h^2 / 6 >= 1000"},
              "細さ": {"formula": "h <= 3 * b"}},
    "steps": 50
}

# 面積が 600 で, 周りの最も短い長方形. 答えは正方形
FENCE = {
    "unknowns": {"x": {"low": 0, "high": 1000}, "y": {"low": 0, "high": 1000}},
    "terms": {"周り": {"formula": "2 * x + 2 * y"},
              "広さ": {"formula": "x * y = 600"}},
    "steps": 50
}


def told(run_dir: Path) -> int:
    """
    やり直したことが, 学習のログに何回書かれたかを数える関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    count: int
        書かれた回数
    """
    text = (run_dir / "train.log").read_text(encoding="utf-8")

    return text.count(AGAIN)


@pytest.mark.parametrize("starts", [1, 3])
@pytest.mark.parametrize(("definition", "answer"), [
    (BOX, {"x": 10, "y": 10, "z": 10}),
    (BEAM, {"b": (1000 / 1.5) ** (1 / 3), "h": 3 * (1000 / 1.5) ** (1 / 3)}),
    (FENCE, {"x": 600 ** 0.5, "y": 600 ** 0.5})
], ids=["box", "beam", "fence"])
def test_products_do_not_stop_at_zero(
    tmp_path: Path, definition: dict, answer: dict, starts: int
) -> None:
    """
    掛け算の条件で, 全ての値が 0 になって止まらず, 答えに届くことを確かめる関数

    条件が弱い間に, 小さくする式だけで全ての値が 0 に着く. 0 では掛け算の傾きも
    0 なので, 条件を強くするだけでは戻れない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    definition: dict
        config の compose
    answer: dict
        求める値の名前から, 答え
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {**definition, "starts": starts}, epochs=60,
                       rate=2e-2, settle=True, seed=1)
    found = {name: value[0] for name, value in solution(run_dir).items()}
    assert found == pytest.approx(answer, rel=1e-2)
    assert told(run_dir) > 0
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert ("3 組のうち" in text) == (starts == 3)


def test_wide_range_is_reached_with_more_starts(tmp_path: Path) -> None:
    """
    範囲の広い缶の課題で, 始めの値の組を増やせば答えに届くことを確かめる関数.
    体積は半径の 2 乗で変わり, 強さを何回も上げないと, どの組も半径が 0 で止ま
    る. 答えは高さが半径の 2 倍になる形

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"r": {"low": 0, "high": 100},
                     "h": {"low": 0, "high": 100}},
        "terms": {"面積": {"formula": "2 * pi * r^2 + 2 * pi * r * h"},
                  "体積": {"formula": "pi * r^2 * h = 330"}},
        "steps": 50, "starts": 8
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True, seed=2)
    found, radius = solution(run_dir), (330 / 2 / math.pi) ** (1 / 3)
    assert found["r"][0] == pytest.approx(radius, rel=1e-2)
    assert found["h"][0] == pytest.approx(2 * radius, rel=1e-2)


@pytest.mark.parametrize("starts", [1, 3])
def test_resume_after_retry_is_the_same(tmp_path: Path, starts: int) -> None:
    """
    やり直しの前と後のどちらから再開しても, 通しで学習した場合と同じ値になるこ
    とを確かめる関数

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
    definition = {**BOX, "steps": 25, "starts": starts}
    whole, run_dir = learn(tmp_path / "whole", definition, epochs=24,
                           rate=2e-2)
    wanted, counts = whole.model.state_dict(), []
    for epochs in (2, 20):
        _, half = learn(tmp_path / f"half{epochs}", definition, epochs=epochs,
                        rate=2e-2)
        again, rest = learn(tmp_path / f"again{epochs}", definition,
                            epochs=24, rate=2e-2,
                            resume_from=str(half / "last.pt"))
        counts.append((told(half), told(rest)))
        state = again.model.state_dict()
        for name, value in wanted.items():
            assert torch.equal(state[name], value), name

    # 1 つ目は再開の後, 2 つ目は再開の前にやり直している
    assert counts[0][0] == 0 and counts[0][1] == told(run_dir) > 0
    assert counts[1][0] > 0


@pytest.mark.parametrize("starts", [1, 3])
@pytest.mark.parametrize("terms", [
    # どの値でも守れない条件. 始めの値でも傾きが 0
    {"差": {"formula": "(x - 3)^2"}, "無理": {"formula": "0 * x = 1"}},
    # 両方は守れない条件. 傾きは残る
    {"小": {"formula": "x = 2"}, "大": {"formula": "x = 4"}},
    # すぐに守れる条件
    {"差": {"formula": "(x - 3)^2"}, "上": {"formula": "x <= 2"}}
], ids=["never", "against", "easy"])
def test_retry_only_when_it_helps(
    tmp_path: Path, terms: dict, starts: int
) -> None:
    """
    やり直しても変わらない条件と, 止まっていない条件では, やり直さないことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    terms: dict
        config の compose.terms
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"x": {"low": 0, "high": 5}}, "terms": terms,
                  "steps": 50, "starts": starts}
    _, run_dir = learn(tmp_path, definition, epochs=10, rate=2e-2)
    assert told(run_dir) == 0


def test_retry_gives_up_at_the_limit(tmp_path: Path) -> None:
    """
    何回やり直しても直らない条件では, 強さの上限でやり直しを止めることを確かめ
    る関数. 1 つ目の条件は x が 1 より大きい所でだけ傾きがあり, 重みの大きい 2
    つ目の条件が, いつも x を 0.5 まで戻す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {"low": 0, "high": 2, "start": 1.9}},
        "terms": {"広げる": {"formula": "relu(x - 1) >= 3"},
                  "戻す": {"formula": "x <= 0.5", "weight": 1e9}},
        "steps": 100
    }
    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=5e-2)
    strength = composer.model.pressures["広げる"]
    assert told(run_dir) == 10
    assert float(strength.base) == pytest.approx(1e4 * float(strength.limit))


def test_only_stuck_rows_start_over() -> None:
    """
    始めの値の違う組を同時に解くとき, 止まった組の値, 記憶, 乗数だけを始めに戻
    すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = torch.nn.Parameter(torch.tensor([[-1.0, -1.0], [0.5, 0.2]]))
    optimizer = torch.optim.Adam([value], lr=0.1)
    value.grad = torch.ones(2, 2)
    optimizer.step()
    now = value.detach().clone()
    begin = torch.tensor([[0.3, 0.4], [0.6, 0.7]])
    rows = torch.tensor([True, False])
    return_to_begin(SimpleNamespace(
        optimizer=optimizer, use_closure=False, starts=object(),
        model=SimpleNamespace(unknowns=SimpleNamespace(scaled={"x": value})),
        begin={"x": begin}
    ), rows)
    assert value.tolist() == [begin[0].tolist(), now[1].tolist()]
    for held in (optimizer.state[value][name]
                 for name in ("exp_avg", "exp_avg_sq")):
        assert (held[0] == 0).all() and (held[1] > 0).all()

    # 乗数は止まった組だけ 0 に戻し, 直らなかった条件だけを強くする
    pressure = Multiplier(torch.zeros(3), "==", 1.0, groups=2)
    first = pressure.base.clone()
    for _ in range(3):
        pressure.update(torch.ones(2, 3))
    raised = pressure.strength.clone()
    assert pressure.broken().tolist() == [True, True]
    pressure.restart(rows, torch.tensor([RAISE, 1.0]))
    assert pressure.base[0] == RAISE * first[0]
    assert pressure.base[1] == first[1] and raised[1] > first[1]
    assert pressure.strength[0] == pressure.base[0]
    assert pressure.strength[1] == raised[1]
    assert (pressure.value[0] == 0).all() and (pressure.value[1] > 0).all()


def test_met_conditions_are_not_called_unfinished(tmp_path: Path) -> None:
    """
    条件だけの課題では, 条件を守れた値がそのまま答えなので, 学習の途中だと書か
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"x": {}, "y": {}},
        "terms": {"和": {"formula": "x + y = 7"},
                  "差": {"formula": "x - y = 1"}},
        "steps": 50
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True, seed=1)
    found = {name: value[0] for name, value in solution(run_dir).items()}
    assert found == pytest.approx({"x": 4, "y": 3})
    assert "届いていない" not in evaluation(run_dir, "terms")["description"]
