# 測ったデータから求めた値が 1 つに決まらないときに, 同じくらい合う別の答えを伝
# えるかのテスト
from pathlib import Path

import pytest
import torch
from test_compose import evaluation, learn, solution

from ml_found import load_evaluations
from ml_found.compose import another as part
from ml_found.compose import composer as composing
from ml_found.compose.finishing import Finisher

TOLD = "渡したデータだけでは 1 つに決まりません"
KEPT = "データから決まっているのは、"

# 測った長さと, 誤差の付いた 2.5 倍の値
LENGTH = torch.linspace(0.2, 2, 12)
NOISE = 0.02 * torch.sin(37 * torch.arange(12.0))
MEASURED = {"長さ": LENGTH, "値": 2.5 * LENGTH + NOISE,
            "印": torch.arange(12) % 2}


def problem(model: str, *names: str, **more: object) -> dict:
    """
    測った値に合わせる課題の定義を作る関数

    Parameters
    ----------
    model: str
        答えの側の式
    names: str
        求める値の名前
    more: object
        求める値の全てに足す設定

    Returns
    ----------
    definition: dict
        定義
    """
    definition = {
        "unknowns": {name: {"low": 0.5, "high": 6, **more} for name in names},
        "terms": {"差": {"formula": f"mse({model}, 値)"}}, "steps": 20
    }

    return definition


def told(run_dir: Path) -> str:
    """
    結果の説明の文を返す関数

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


# データが決めるのが, 2 つの値の比, 積, 和, 差だけの課題と, 決まっている量
PAIRS = {
    "比": ("a / b * 長さ", "a / b", 2.5), "積": ("a * b * 長さ", "a * b", 2.5),
    "和": ("(a + b) * 長さ", "a + b", 2.5),
    "差": ("(a - b) * 長さ", "a - b", 2.5)
}


@pytest.mark.parametrize("name", PAIRS)
@pytest.mark.parametrize("noisy", [True, False])
def test_undecided_pair_is_told(
    tmp_path: Path, name: str, noisy: bool
) -> None:
    """
    2 つの値の片方ずつは決まらない課題で, 別の答えと, 決まっている量を伝えるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        決まっている量
    noisy: bool
        測った値に誤差があるか

    Returns
    ----------
    None
    """
    model, kept, value = PAIRS[name]
    given = MEASURED if noisy else {**MEASURED, "値": 2.5 * LENGTH}
    _, run_dir = learn(tmp_path, problem(model, "a", "b"), given=given,
                       epochs=30, rate=0.02)
    text, table = told(run_dir), evaluation(run_dir, "another")
    assert TOLD in text and KEPT in text

    # 決まっている量は, 名前の順がどちらでもよい
    found = float(text.split(KEPT)[1].split(" = ")[1].split(" ")[0])
    assert found == pytest.approx(value, abs=0.02) or (
        found == pytest.approx({"比": 1 / value, "差": -value}.get(name, value),
                               abs=0.02)
    )

    # 表の 2 つの答えが, どちらもデータに合う. 決まっている量の行が最後に付く
    *loose, decided = table["rows"]
    rows = {row["name"]: row for row in loose}
    assert set(rows) == {"a", "b"}
    assert {row["kind"] for row in loose} == {part.LOOSE}
    assert decided["kind"] == part.DECIDED
    assert decided["name"] == text.split(KEPT)[1].split(" = ")[0]
    assert decided["value"] == pytest.approx(found, rel=1e-3)
    assert decided["another"] == pytest.approx(found, abs=0.02)
    assert not any(row["usable"] for row in table["rows"])
    for side in ("value", "another"):
        a, b = (rows[key][side] for key in ("a", "b"))
        assert eval(kept) == pytest.approx(value, abs=0.02)
    assert rows["a"]["value"] == pytest.approx(
        solution(run_dir)["a"][0], rel=1e-5
    )
    moved = [abs(row["another"] - row["value"]) for row in rows.values()]
    assert max(moved) >= 0.1 * 5.5


# 片方の値が範囲 (0.5 から 6) の端の近くにあり, 初めにずらす値を余りの広い方へ動
# かすと, もう片方が端に当たる課題. 式と, 学習を始める値
ENDS = {
    "和": ("a + b", 3.0, 1.0), "差": ("a - b", 3.4, 0.9),
    "積": ("a * b", 3.0, 0.55), "比": ("a / b", 3.5, 0.55),
    # もう片方が, 範囲の上の端に近い
    "和の上": ("a + b", 3.5, 5.6), "比の上": ("b / a", 2.0, 5.8)
}


@pytest.mark.parametrize("name", ENDS)
@pytest.mark.parametrize("turned", [False, True])
def test_undecided_pair_near_ends_is_told(
    tmp_path: Path, name: str, turned: bool
) -> None:
    """
    片方の値が範囲の端の近くにあっても, 動ける側の別の答えを伝えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        決まっている量
    turned: bool
        2 つの値を並べる順を逆にするか

    Returns
    ----------
    None
    """
    model, *begun = ENDS[name]
    starts = dict(zip("ab", begun))
    definition = problem(f"({model}) * 長さ", *("ba" if turned else "ab"))
    for key, start in starts.items():
        definition["unknowns"][key]["start"] = start
    value = eval(model, dict(starts))
    given = {**MEASURED, "値": value * LENGTH + NOISE}
    _, run_dir = learn(tmp_path, definition, given=given, epochs=30,
                       rate=0.02)
    rows = {row["name"]: row for row in evaluation(run_dir, "another")["rows"]
            if row["kind"] == part.LOOSE}
    assert set(rows) == {"a", "b"} and TOLD in told(run_dir)
    for side in ("value", "another"):
        found = {key: row[side] for key, row in rows.items()}
        assert eval(model, dict(found)) == pytest.approx(value, rel=0.01)
        assert all(0.5 <= item <= 6 for item in found.values())
    moved = [abs(row["another"] - row["value"]) for row in rows.values()]
    assert max(moved) >= 0.1 * 5.5 * 0.999


# 1 つに決まる課題と, 値が決まらなくてもおかしくない課題
DECIDED = {
    "係数 1 つ": problem("a * 長さ", "a"),
    "傾きと切片": problem("a * 長さ + b - 1", "a", "b"),
    # 答えの 2.5 が範囲の外にある
    "範囲の端": problem("a * 長さ", "a", high=2),
    "範囲の端の 1 つ": {
        **problem("a * 長さ + b", "a", "b"),
        "unknowns": {"a": {"low": 0, "high": 2}, "b": {"low": 0, "high": 6}}
    },
    # 和が 2 つの下限の和に近いので, 範囲によって値が決まる
    "範囲で決まる和": {
        **problem("(a + b) * 長さ * 2.5 / 1.2", "a", "b"),
        "unknowns": {name: {"low": 0.5, "high": 6, "start": 0.6}
                     for name in "ab"}
    },
    # 小さい値を選ぶ式がある
    "選び方を書いた": {
        **problem("(a + b) * 長さ", "a", "b"),
        "terms": {"差": {"formula": "mse((a + b) * 長さ, 値)"},
                  "小さく": {"formula": "0.001 * (a^2 + b^2)"}}
    },
    "守る条件がある": {
        **problem("(a + b) * 長さ", "a", "b"),
        "terms": {"差": {"formula": "mse((a + b) * 長さ, 値)"},
                  "条件": {"formula": "a >= 1"}}
    },
    # 費用が同じ答えはいくつもある
    "費用": {**problem("a", "a", "b"),
           "terms": {"費用": {"formula": "(sum(長さ) * (a + b) - 40)^2"}}},
    # 目標の数はデータではない
    "目標": {**problem("a", "a", "b"),
           "terms": {"ずれ": {"formula": "mean((長さ * 0 + a + b - 4)^2)"}}},
    # 今ある量に 2 つの量を足して, 名前を付けた目標の数に近づける
    "足した量の目標": {
        **problem("a", "a", "b"), "constants": {"目標": 6},
        "terms": {"ずれ": {"formula": "mean((長さ + a + b - 目標)^2)"}}
    },
    # 測った長さから計算した費用も, 決めた数に近づけるだけなら測定ではない
    "測った長さの費用": {**problem("a", "a", "b"), "terms": {
        "費用": {"formula": "(sum(長さ) * a + sum(長さ) * b - 40)^2"}}},
    # 順番を選ぶ課題は, 試しながら探す
    "番号": {
        "unknowns": {"番": {"shape": [2], "choice": 3}},
        "constants": {"倍": [1.0, 2.5, 4.0]},
        "terms": {"差": {"formula": "mse(倍[番][0] * 長さ, 値)"}}
    }
}


@pytest.mark.parametrize("name", DECIDED)
def test_decided_values_are_not_told(tmp_path: Path, name: str) -> None:
    """
    1 つに決まる課題と, 同じ良さの答えがいくつもあってよい課題では, 何も伝えな
    いことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        課題

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, DECIDED[name], given=MEASURED, epochs=30,
                       rate=0.02)
    assert TOLD not in told(run_dir)
    assert "another" not in tables(run_dir)


def many_rows(count: int, noise: float) -> dict:
    """
    2 つの列に重みを掛けて足した値を, 誤差を付けて測ったデータを作る関数

    Parameters
    ----------
    count: int
        件数
    noise: float
        誤差の大きさ

    Returns
    ----------
    given: dict
        列 x, z と, 値 y = 1.5 * x + 0.5 * z + 誤差
    """
    generator = torch.Generator().manual_seed(1)
    x, z, error = torch.randn(3, count, generator=generator)
    given = {"x": x, "z": z, "y": 1.5 * x + 0.5 * z + noise * error}

    return given


# 件数が多ければ, 誤差が大きくても値は決まる. 重み b の標準誤差は, 誤差を件数の
# 平方根で割った大きさ. 200 件だけは標準誤差が 0.14 になり, 範囲の 1 割 (0.1)
# ずらした答えもデータに合う
@pytest.mark.parametrize("form", ["mse(a * x + b * z, y)",
                                  "mae(a * x + b * z, y)",
                                  "sqrt(mean((y - a * x - b * z)^2))"])
@pytest.mark.parametrize("count, noise, undecided", [
    (200, 2.0, True), (2000, 1.5, False), (20000, 2.0, False),
    (20000, 5.0, False)
])
def test_more_rows_decide_values(
    tmp_path: Path, form: str, count: int, noise: float, undecided: bool
) -> None:
    """
    測った件数が多く, 値が細かく決まる課題では, 決まらないと言わないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        小さくする式
    count: int
        件数
    noise: float
        測った値の誤差
    undecided: bool
        0.1 ずらした重みも, データに合うか

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"a": {"low": 0, "high": 3}, "b": {"low": 0, "high": 1}},
        "terms": {"差": {"formula": form}}, "steps": 200
    }
    _, run_dir = learn(tmp_path, definition, given=many_rows(count, noise),
                       epochs=4, rate=0.02)
    assert (TOLD in told(run_dir)) == undecided


@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_undecided_pair_is_told_with_many_rows(
    tmp_path: Path, noise: float
) -> None:
    """
    件数が多くても, 比だけが決まる課題では別の答えを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    noise: float
        測った値の誤差

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"a": {"low": 0.5, "high": 6}, "b": {"low": 0.5,
                                                         "high": 6}},
        "terms": {"差": {"formula": "mse(a / b * x + 0.5 * z, y)"}},
        "steps": 200
    }
    _, run_dir = learn(tmp_path, definition, given=many_rows(20000, noise),
                       epochs=4, rate=0.02)
    text = told(run_dir)
    assert TOLD in text
    found = float(text.split(KEPT)[1].split(" = ")[1].split(" ")[0])
    assert min(abs(found - 1.5), abs(found - 1 / 1.5)) < 0.05


# 名前の付き方, 範囲, 値の種類が違う, 1 つに決まらない課題と, 文に出る名前
FORMS = {
    "並べた値": ({
        **problem("a[印] * b * 長さ", "b"),
        "unknowns": {"a": {"shape": [2], "low": 0.5, "high": 6},
                     "b": {"low": 0.5, "high": 6}}
    }, {"a[0]", "a[1]", "b"}),
    "範囲なし": ({
        **problem("(a + b) * 長さ", "a"), "unknowns": {"a": {}, "b": {}}
    }, {"a", "b"}),
    "対数の範囲": (problem("a * b * 長さ", "a", "b", low=0.01, high=100,
                       log=True), {"a", "b"}),
    "始めの値を何通りも": ({
        **problem("a / b * 長さ", "a", "b"), "starts": 4
    }, {"a", "b"}),
    "複素数": ({
        **problem("real(z * w) * 長さ", "z"),
        "unknowns": {name: {"low": -3, "high": 3, "complex": True}
                     for name in ("z", "w")}
    }, {"z", "w"}),
    # 測った範囲より大きい上限は, どの値でも同じ
    "効かない値": ({
        **problem("min(a * 長さ, b)", "a"),
        "unknowns": {"a": {"low": 0.5, "high": 6, "start": 2},
                     "b": {"low": 1, "high": 20, "start": 12}}
    }, {"b"}),
    # 片方が範囲の端に着いていても, 2 つを一緒に動かせる
    "範囲の端の比": ({
        **problem("a / b * 長さ", "a"),
        "unknowns": {"a": {"low": 0.5, "high": 5, "start": 5},
                     "b": {"low": 0.1, "high": 3, "start": 2}}
    }, {"a", "b"}),
    "2 つの式": ({
        **problem("a", "a", "b"),
        "terms": {"差": {"formula": "mse(a / b * 長さ, 値)"},
                  "差の大きさ": {"formula": "mean(abs(a / b * 長さ - 値)^2) + "
                                         "mae(b / a * 値, 長さ)"}}
    }, {"a", "b"})
}


@pytest.mark.parametrize("name", FORMS)
def test_undecided_forms_are_told(tmp_path: Path, name: str) -> None:
    """
    いろいろな形の求める値で, 決まらない値の名前を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        課題

    Returns
    ----------
    None
    """
    definition, names = FORMS[name]
    _, run_dir = learn(tmp_path, definition, given=MEASURED, epochs=40,
                       rate=0.02, settle=True)
    assert TOLD in told(run_dir)
    rows = [row for row in evaluation(run_dir, "another")["rows"]
            if row["kind"] == part.LOOSE]
    assert {row["name"] for row in rows} <= names
    assert len(rows) >= min(2, len(names))


# 人の特徴と物の特徴の掛け算で, 付けた点を当てる課題. 特徴は 1 つに決まらない
PEOPLE, THINGS = torch.arange(24) // 4, torch.arange(24) % 4
POINTS = {
    "人": PEOPLE[:, None], "物": THINGS[:, None],
    "点": ((1 + PEOPLE) * (2 - 0.4 * THINGS)
          + 0.05 * torch.sin(37 * torch.arange(24.0)))[:, None]
}
GUESS = "人の特徴[人[:, 0]] * 物の特徴[物[:, 0]]"
USABLE = "渡したデータではどちらの答えでもほとんど同じなので、そのまま使えます"


@pytest.mark.parametrize("use, usable", [
    (GUESS, True), ("人の特徴", False),
    # 1 つでも変わる値があれば, そのまま使えるとは言わない
    (f"{GUESS} + 0 * 点 + 人の特徴[0]", False)
])
def test_same_uses_are_told_as_usable(
    tmp_path: Path, use: str, usable: bool
) -> None:
    """
    求めた値が 1 つに決まらなくても, 使う値が同じなら, そのまま使えると伝えるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    use: str
        学習の後に使う値の式
    usable: bool
        2 つの答えで同じ値になるか

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"人の特徴": {"shape": [6, 1]},
                     "物の特徴": {"shape": [4, 1]}},
        "terms": {"差": {"formula": f"mean(({GUESS} - 点)^2)"}},
        "uses": {"答え": {"formula": use}}, "steps": 20
    }
    _, run_dir = learn(tmp_path, definition, given=POINTS, epochs=60,
                       rate=0.05)
    text = told(run_dir)
    assert TOLD in text and (USABLE in text) == usable

    # 変わった値が多ければ, 文では数だけを伝え, 1 つずつの値は表に並べる
    rows = evaluation(run_dir, "another")["rows"]
    count = len(rows)
    assert count > part.SHOWN + 1
    assert f"など {count} 個 は、" in text
    assert f"残りの {count - 1} 個も合わせて変えれば" in text
    assert {(row["kind"], row["usable"]) for row in rows} == {
        (part.LOOSE, usable)
    }


def test_unfinished_values_are_not_called_undecided(tmp_path: Path) -> None:
    """
    答えに届いていない値を, 1 つに決まらないとは言わないことを確かめる関数

    残りの値を合わせ直すと差が小さくなるのは, まだ途中だからで, 別の答えがある
    からではない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, problem("a * 長さ + b - 1", "a", "b"),
                       given=MEASURED, epochs=2, rate=1e-4)
    assert TOLD not in told(run_dir)


def test_looking_keeps_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    別の答えを探しても, 求めた値と乱数が変わらず, 計算の回数が上限までなことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        探す関数を置き換えるもの

    Returns
    ----------
    None
    """
    used, real = [], part.farthest

    def counted(finisher: Finisher) -> object:
        """
        探した後の計算の回数を記録する関数

        Parameters
        ----------
        finisher: Finisher
            仕上げに使ったもの

        Returns
        ----------
        found: object
            元の関数の結果
        """
        state = torch.random.get_rng_state()
        found = real(finisher)
        assert torch.equal(state, torch.random.get_rng_state())
        used.append((finisher.used, finisher.most,
                     finisher.composer.global_step))

        return found

    monkeypatch.setattr(part, "farthest", counted)
    definition = problem("a / b * 長さ", "a", "b")
    _, looked = learn(tmp_path / "探す", definition, given=MEASURED,
                      epochs=30, rate=0.02)
    monkeypatch.setattr(composing, "another_answer", lambda *_: None)
    _, plain = learn(tmp_path / "探さない", definition, given=MEASURED,
                     epochs=30, rate=0.02)
    assert solution(looked) == solution(plain)
    assert TOLD in told(looked) and TOLD not in told(plain)
    (count, most, updates), = used
    assert 0 < count <= most == part.SHARE * updates


@pytest.mark.parametrize("size", [part.MOST_VALUES, part.MOST_VALUES + 1])
def test_many_values_are_not_looked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """
    求める値が多過ぎる課題では, 別の答えを探さずに終えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        探す関数を置き換えるもの
    size: int
        値の数

    Returns
    ----------
    None
    """
    looked = []
    monkeypatch.setattr(part, "farthest", looked.append)
    definition = {
        **problem("sum(a) * 長さ", "a"),
        "unknowns": {"a": {"shape": [size], "low": 0, "high": 1}}
    }
    learn(tmp_path, definition, given=MEASURED, epochs=2)
    assert len(looked) == (size <= part.MOST_VALUES)
