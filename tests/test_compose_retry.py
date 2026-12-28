# 守る条件を破ったまま止まったときに, 始めの値からやり直す retry のテスト
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_compose import evaluation, learn, solution
import torch

from ml_found.compose.parts import Multiplier, Unknowns
from ml_found.compose.retry import RAISE, put_values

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


# 体積が 500 で, 表面積の最も小さい缶. 答えは高さが半径の 2 倍になる形
CAN = {
    "unknowns": {"r": {"low": 0, "high": 100}, "h": {"low": 0, "high": 100}},
    "terms": {"面積": {"formula": "2 * pi * r^2 + 2 * pi * r * h"},
              "体積": {"formula": "pi * r^2 * h = 500"}},
    "steps": 50
}

# 2 x 3 のマスを, 危ないマス (1) を通る 2 歩の近道か, 4 歩の遠回りでゴール (2)
# まで進む. 近道を選ぶ割合は 0.3 までなので, 歩数の平均の最小は 3.4. 向きを選
# ぶ確率は softmax で書くので, w が範囲の端の近くにあると動かせない
ROUTE = {
    "constants": {"goes": [[0, 3, 0, 1], [1, 4, 0, 2], [2, 2, 2, 2],
                           [0, 3, 3, 4], [1, 4, 3, 5], [2, 5, 4, 5]]},
    "unknowns": {"w": {"shape": [6, 4], "low": -8, "high": 8}},
    "values": {
        "flow": "sum(reshape(softmax(w, dim=1), 6, 4, 1) * one_hot(goes, 6), "
                "dim=1)",
        "steps": "sum(1 - share[:, 2])", "danger": "sum(share[:, 1])"
    },
    "loops": {"割合": {"steps": 12, "state": {
        "share": {"start": "one_hot(0, 6)", "next": "share @ flow"}
    }}},
    "terms": {"歩数": {"formula": "steps"},
              "危ない": {"formula": "danger <= 0.3"}},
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


@pytest.mark.parametrize(("high", "formula", "starts"), [
    (100, "pi * r^2 * h = 500", 1), (1000, "pi * r^2 * h = 500", 1),
    (200, "(pi * r^2 * h - 500) / 1000 = 0", 1),
    (1000, "pi * r^2 * h - 500 >= 0", 4)
])
def test_can_is_found_in_wide_range(
    tmp_path: Path, high: float, formula: str, starts: int
) -> None:
    """
    範囲の広い缶の課題で, 半径が 0 の端に着いても, 答えに届くことを確かめる関
    数. 始めの値では体積が大き過ぎ, 何回やり直しても半径が 0 に着く. 範囲が広い
    ほど値の散らばりも大きく, 体積が 0 でも守ったとみなしていた

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    high: float
        半径と高さの上限
    formula: str
        体積の条件
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {name: {"low": 0, "high": high} for name in "rh"},
        "terms": {"面積": CAN["terms"]["面積"], "体積": {"formula": formula}},
        "steps": 50, "starts": starts
    }
    _, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                       settle=True, seed=1)
    # 答えの近くでは形を変えても面積がほとんど変わらないので, 面積で確かめる
    area, volume = evaluation(run_dir, "terms")["rows"]
    radius = (500 / 2 / math.pi) ** (1 / 3)
    assert area["value"] == pytest.approx(6 * math.pi * radius ** 2, rel=2e-2)
    assert volume["worst_share"] < 1e-3
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "始めの値からやり直します。" in text
    assert "範囲の端に着いた値を少し内側に戻して続けます。" in text

    # 強さの上限に着いた後は, やり直すたびには書かない
    assert ("強さの上限に着いた" in text) == (high == 1000)
    assert told(run_dir) <= 10 * starts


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
@pytest.mark.parametrize("problem", [BOX, CAN], ids=["box", "can"])
def test_resume_after_retry_is_the_same(
    tmp_path: Path, problem: dict, starts: int
) -> None:
    """
    やり直しの前と後のどちらから再開しても, 通しで学習した場合と同じ値になるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    problem: dict
        config の compose
    starts: int
        始めの値の違う組の数

    Returns
    ----------
    None
    """
    definition = {**problem, "steps": 25, "starts": starts}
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
    assert [sum(count) for count in counts] == [told(run_dir)] * 2
    assert counts[0][1] > 0 and counts[1][0] > 0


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


def test_written_amount_does_not_change_strength() -> None:
    """
    条件に書いた量は, 破っているかを決めるときだけに使い, 強さの上げ方は変えな
    いことを確かめる関数. 上げ方も変えると, 大きい値が打ち消し合う条件で, 丸め
    に合わせて強さが上がり続ける

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain, written = (
        Multiplier(torch.zeros(2), "==", 1.0, spread=1e6, written=amount)
        for amount in (math.inf, torch.tensor([500.0, math.inf]))
    )
    assert plain.broken().tolist() == written.broken().tolist() == [True]
    for gap, broken in (([1e6, 0.0], [True, True]),
                        ([-500.0, 0.0], [False, True]),
                        ([-0.4, 500.0], [False, False]),
                        ([-0.6, 500.0], [False, True])):
        for item in (plain, written):
            item.update(torch.tensor(gap))
        assert [*plain.broken().tolist(), *written.broken().tolist()] == (
            broken
        )
        assert torch.equal(plain.strength, written.strength)
        assert torch.equal(plain.value, written.value)
    assert plain.state_dict().keys() == written.state_dict().keys()
    assert "written" not in written.state_dict()


def test_values_at_ends_move_inside() -> None:
    """
    範囲の端とその近くの値だけを, 端から決めた幅まで内側に動かすことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unknowns = Unknowns({
        "both": {"shape": [4], "low": 0, "high": [10, 10, 20, 20]},
        "low": {"shape": [2], "low": 5}, "free": {"shape": [2]},
        "wave": {"shape": [2], "low": -1, "high": 1, "complex": True}
    })
    start = {
        "both": [-1, 0.5, 1, 0.95], "low": [5, 9], "free": [0, -7],
        "wave": [complex(-1, 0.2), complex(0.1, 1)]
    }
    with torch.no_grad():
        for name, value in start.items():
            unknowns.scaled[name].copy_(torch.tensor(value))
    before = {name: value.detach().clone()
              for name, value in unknowns.scaled.items()}
    found = unknowns.inner(dict.fromkeys(start, 0.1))
    wanted = {
        "both": [-0.9, 0.5, 0.9, 0.9], "low": [5.1, 9], "free": [0, -7],
        "wave": [complex(-0.9, 0.2), complex(0.1, 0.9)]
    }
    for name, value in wanted.items():
        assert found[name].tolist() == pytest.approx(value)
        assert torch.equal(unknowns.scaled[name], before[name])


@pytest.mark.parametrize("starts", [1, 3])
def test_other_conditions_are_kept_beside_impossible_one(
    tmp_path: Path, starts: int
) -> None:
    """
    守れない条件の組が何回もやり直しても, 関係の無い条件は守れることを確かめる
    関数. x と y は, 積を 600 以上, 和を 1 以下にはできない. z の答えは 4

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
    definition = {
        "unknowns": {"x": {"low": 0, "high": 1000},
                     "y": {"low": 0, "high": 1000},
                     "z": {"low": 0, "high": 10}},
        "terms": {"近さ": {"formula": "(z - 3)^2"},
                  "積": {"formula": "x * y >= 600"},
                  "和": {"formula": "x + y <= 1"},
                  "下": {"formula": "z >= 4"}},
        "steps": 50, "starts": starts
    }
    composer, run_dir = learn(tmp_path, definition, epochs=60, rate=2e-2,
                              settle=True, seed=1)
    assert solution(run_dir)["z"][0] == pytest.approx(4, rel=1e-3)
    assert "強さの上限に着いた" in (run_dir / "train.log").read_text(
        encoding="utf-8"
    )
    pressures = composer.model.pressures
    assert pressures["積"].raised().all() and pressures["積"].broken().all()
    assert not pressures["下"].raised().any()


@pytest.mark.parametrize("seed", [0, 1])
def test_flat_ends_start_over_from_the_beginning(
    tmp_path: Path, seed: int
) -> None:
    """
    端から少し戻しても値を動かせない課題では, 2 回目からも始めの値からやり直し
    て, 答えに届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    seed: int
        乱数の種

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, ROUTE, epochs=40, rate=2e-2, settle=True,
                       seed=seed)
    steps, danger = evaluation(run_dir, "terms")["rows"]
    assert steps["value"] == pytest.approx(3.4, abs=0.01)
    assert danger["worst"] < 1e-3
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert text.count("始めの値からやり直します") > 1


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
    put_values(SimpleNamespace(
        optimizer=optimizer, use_closure=False, starts=object(),
        model=SimpleNamespace(unknowns=SimpleNamespace(scaled={"x": value}))
    ), rows, {"x": begin})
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
