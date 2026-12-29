# 要素ごとに違う範囲を読む ranges と, その範囲で解く課題のテスト
from pathlib import Path

import pytest
import torch
from test_compose import learn, solution

from ml_found.compose import definition_errors
from ml_found.compose.definition import Composition, joint_of
from ml_found.compose.parts import Team, Unknowns
from ml_found.compose.streams import generator_of
from ml_found.search import check_variables, run_search

# 3 つの発電所の, 作れる量の下限と上限
LEAST, MOST = [150, 100, 50], [600, 400, 200]


def power_plan(**row: object) -> dict:
    """
    3 つの発電所で 850 の電気を作る, 燃料の費用の最も小さい分け方の課題を作る関
    数

    Parameters
    ----------
    row: object
        求める値の行に書く項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "constants": {"a": [0.0016, 0.0019, 0.0048], "b": [7.9, 7.85, 7.97]},
        "unknowns": {"p": {"shape": [3], **row}},
        "terms": {"費用": {"formula": "sum(a * p^2 + b * p)"},
                  "需給": {"formula": "sum(p) = 850"}},
        "steps": 50
    }

    return definition


@pytest.mark.parametrize("starts", [1, 3])
def test_answer_is_found_in_ranges_of_each_value(
    tmp_path: Path, starts: int
) -> None:
    """
    要素ごとに違う範囲の中で答えに届くことを確かめる関数. 3 つ目の上限を下げる
    と, その上限で止まり, 残りの 2 つで補う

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
    for last, answer in ((200, [388.029, 339.919, 122.051]),
                         (100, [400, 350, 100])):
        definition = {**power_plan(low=LEAST, high=[600, 400, last]),
                      "starts": starts}
        _, run_dir = learn(tmp_path / str(last), definition, epochs=120,
                           rate=2e-2, settle=True)
        assert solution(run_dir)["p"] == pytest.approx(answer, abs=0.05)


@pytest.mark.parametrize("row", [
    {"shape": [3], "low": LEAST, "high": MOST},
    {"shape": [50, 3], "low": LEAST, "high": MOST},
    {"shape": [3], "low": 0, "high": MOST},
    {"shape": [3], "low": LEAST},
    {"shape": [50, 3], "high": [-1, 0, 5]},
    {"shape": [50, 3], "low": LEAST, "high": MOST, "complex": True},
    {"shape": [50, 3], "low": LEAST, "complex": True},
    {"shape": [2, 2], "low": [["1e-3", 1], [10, 100]],
     "high": [[1, 10], [100, 1000]], "log": True}
])
def test_values_stay_in_range_of_each_value(row: dict) -> None:
    """
    引いた値と, 更新で外に出て戻した値が, 要素ごとの範囲の中にあり, 元の単位の
    値に戻せることを確かめる関数

    Parameters
    ----------
    row: dict
        求める値の行

    Returns
    ----------
    None
    """
    limits = [
        torch.tensor(float(row.get(key, far)) if not isinstance(
            row.get(key), list
        ) else [[float(part) for part in line] if isinstance(line, list)
                else float(line) for line in row[key]])
        for key, far in (("low", "-inf"), ("high", "inf"))
    ]
    members = [Unknowns({"p": row}, seed) for seed in range(3)]
    if row.get("low") is not None and row.get("high") is None:
        members[0].resize({"p": 1000})
        for member in members[1:]:
            member.resize({"p": 1000})
    team = Team(members)
    for unknowns in (members[0], team):
        for shift in (0, 5, -5):
            with torch.no_grad():
                unknowns.scaled["p"].add_(shift)
            unknowns.settle()
            value = unknowns.actual()["p"]
            parts = torch.view_as_real(value).unbind(-1) if (
                value.is_complex()
            ) else [value]
            for part in parts:
                assert value.shape == tuple(row["shape"])
                assert (part >= limits[0] - 1e-3 * limits[0].abs()).all()
                assert (part <= limits[1] + 1e-3 * limits[1].abs()).all()
        scaled = members[0].scaled["p"].detach()
        back = members[0].inward("p", members[0].actual()["p"].detach())
        assert torch.allclose(back, scaled, atol=1e-3)


def test_draws_fill_range_of_each_value() -> None:
    """
    無作為に引いた値が, 要素ごとの範囲の全体に広がることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unknowns = Unknowns({"p": {"shape": [2000, 3], "low": LEAST,
                               "high": MOST}}, 0)
    value = unknowns.actual(unknowns.draw(generator_of("test", 0)))["p"]
    assert value.amin(0).tolist() == pytest.approx(LEAST, rel=0.05)
    assert value.amax(0).tolist() == pytest.approx(MOST, rel=0.05)


@pytest.mark.parametrize(("row", "text"), [
    ({"low": [150, 100], "high": 600},
     "「p」の low の並びの形が、求める値の形 (3)"),
    ({"shape": [], "low": [150, 100], "high": 600},
     "(1 つの数) に合いません。1 つの数で書いてください"),
    ({"low": [150, 100, 50], "high": [600, 50, 200]},
     "2 番目 (p[1]) は 100 と 50"),
    ({"low": [150, 700, 700], "high": 600}, "3 番目 (p[2]) は 700 と 600"),
    ({"shape": [2, 3], "low": [[0, 0, 0], [0, 9, 0]], "high": 5},
     "p[1, 1] は 9 と 5"),
    ({"shape": [5], "low": [9, 9, 9, 9, 9], "high": 5}, "ほか 2 か所"),
    ({"low": [150, "多め", 50], "high": 600},
     "「p」の low には、数を書いてください (多め)"),
    ({"low": [150, None, 50]}, "数を書いてください (空)"),
    ({"low": [], "high": 600}, "数を書いてください ([])"),
    ({"low": [[1, 2, 3], [4, 5]], "high": 600}, "並びの形が"),
    ({"low": [1, 0, 1], "high": 600, "log": True}, "下限を 0 より大きく"),
    ({"low": LEAST, "high": MOST, "start": [200, 90, 60]},
     "書いた範囲の外にあります (2 番目 (p[1]))"),
    ({"low": 0, "high": MOST, "start": 300}, "3 番目 (p[2])")
])
def test_wrong_ranges_are_told(row: dict, text: str) -> None:
    """
    形の合わない範囲と, 下限が上限以上の要素を, 学習の前に場所と一緒に伝えるこ
    とを確かめる関数

    Parameters
    ----------
    row: dict
        求める値の行
    text: str
        文に入る言葉

    Returns
    ----------
    None
    """
    errors = definition_errors(power_plan(**row))
    assert len(errors) == 1 and text in errors[0], errors


@pytest.mark.parametrize(("row", "text"), [
    # 範囲の外. 外に出た所と, 式を囲む関数を伝える
    ({"low": 0, "high": 5, "start": "x[:, 0]"},
     "「p」の始めの値が、書いた範囲 (0 から 5) の外にあります (3 番目 (p[2]))。範"
     "囲を広げるか、始めの値の式を clip(式, 0, 5) のように囲んで、範囲の中にして"
     "ください。"),
    ({"low": 2, "start": "x[:, 0]"},
     "(2 以上) の外にあります (1 番目 (p[0]))。範囲を広げるか、始めの値の式を ma"
     "x(式, 2) のように囲んで"),
    ({"high": 0.5, "start": "x[:, 0]"},
     "書いた範囲 (0.5 以下) の外にあります。範囲を広げるか、始めの値の式を min(式"
     ", 0.5) のように囲んで"),
    ({"low": 0, "high": 5, "start": 9},
     "(0 から 5) の外にあります。範囲を広げるか、始めの値を範囲の中の値にしてくだ"
     "さい。"),
    ({"low": [0, 0, 0], "high": [5, 5, 5], "start": "x[:, 0]"},
     "書いた範囲の外にあります (3 番目 (p[2]))。範囲を広げるか、始めの値を範囲の"
     "中の値にしてください。"),
    # 欠けた値と, 計算できない値
    ({"start": "gap[:, 0]"},
     "「p」の始めの値が、有限の数になりません (2 番目 (p[1]))。入れたデータに値の"
     "欠けた行があれば、埋めるか除いてください。"),
    ({"start": "mean(gap)"}, "「p」の始めの値が、有限の数になりません。入れた"),
    ({"start": "log(x[:, 0] - 2)"}, "(1 番目 (p[0])、2 番目 (p[1]))"),
    ({"shape": [5, 3], "start": "log(x[:, 0] - 2)"},
     "(p[0, 0]、p[0, 1]、p[1, 0]、ほか 7 か所)"),
    # 形. 表の列 1 つは, 1 行に 1 つの値でも (件数 × 1) で渡る
    ({"start": "x"},
     "「p」の始めの値の形 (3 × 1) が、求める値の形 (3) に合いません。始めの値の最"
     "後に [:, 0] を付けて、そろえてください。"),
    ({"start": "x[:2, 0]"},
     "(2) が、求める値の形 (3) に合いません。始めの値か、求める値の形を直して、そ"
     "ろえてください。")
])
def test_unusable_starts_tell_what_to_fix(row: dict, text: str) -> None:
    """
    データから計算した始めの値が使えないときに, 直す所と直し方を, 学習の前に伝え
    ることを確かめる関数

    Parameters
    ----------
    row: dict
        求める値の行に書く項目
    text: str
        文に入る言葉

    Returns
    ----------
    None
    """
    given = {"x": torch.tensor([[1.0], [2.0], [9.0]]),
             "gap": torch.tensor([[1.0], [float("nan")], [3.0]])}
    error, = definition_errors(power_plan(**row), given=given)
    assert text in error


@pytest.mark.parametrize("start", ["x[:, 0]", "clip(x[:, 0], 0, 5)"])
def test_starts_are_calculated_from_data(start: str) -> None:
    """
    件に依らず毎回渡すデータの列と, 列の式から, 始めの値を計算することを確かめる
    関数

    Parameters
    ----------
    start: str
        始めの値の式

    Returns
    ----------
    None
    """
    given = {"x": torch.tensor([[1.0], [2.0], [9.0]])}
    limits = {"low": 0, "high": 5} if start.startswith("clip") else {}
    plan = power_plan(start=start, **limits)
    assert definition_errors(plan, given=given) == []
    unknowns = joint_of(Composition(plan, given), {}, 0).unknowns
    assert unknowns.actual()["p"].tolist() == pytest.approx(
        [1, 2, 5 if limits else 9], abs=1e-3
    )


def test_whole_numbers_are_searched_in_ranges_of_each_value(
    tmp_path: Path
) -> None:
    """
    整数を試しながら探す課題でも, 要素ごとに違う範囲の中で答えを見つけることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重さの合計が 40 までの船に積む, 3 種類の荷物の数. 種類ごとに, 必ず積む数
    # と積める数が違う. 値打ちの合計の最大は, 総当たりで求める
    definition = {
        "constants": {"値打ち": [3, 5, 4], "重さ": [2, 4, 3]},
        "unknowns": {"n": {"shape": [3], "integer": True, "low": [1, 0, 2],
                           "high": [7, 9, 6]}},
        "terms": {"値打ちの合計": {"formula": "-sum(値打ち * n)"},
                  "重さの上限": {"formula": "sum(重さ * n) <= 40"}},
        "search": {"budget": 3000}
    }
    best = max(
        3 * first + 5 * second + 4 * third
        for first in range(1, 8) for second in range(10)
        for third in range(2, 7) if 2 * first + 4 * second + 3 * third <= 40
    )
    _, run_dir = learn(tmp_path, definition, epochs=1)
    found = solution(run_dir)["n"]
    assert sum(part * value for part, value in zip(found, (3, 5, 4))) == best


@pytest.mark.parametrize("kind", ["integer", "real"])
def test_sampler_keeps_range_of_each_value(kind: str) -> None:
    """
    試しながら探す部品が, 要素ごとに違う範囲の中だけを試すことを確かめる関数

    Parameters
    ----------
    kind: str
        決めるものの種類

    Returns
    ----------
    None
    """
    low, high = [1, 0, 20], [3, 90, 21]
    spec = {"kind": kind, "shape": [2, 3], "low": low, "high": high}
    seen = []

    def score(values: dict) -> torch.Tensor:
        """
        試した組を控えて, 合計を返す関数

        Parameters
        ----------
        values: dict
            試す組

        Returns
        ----------
        cost: torch.Tensor
            値の合計
        """
        seen.append(values["x"].clone())

        return values["x"].sum().float()

    result = run_search({"x": spec}, score, budget=1500, seed=0)
    tried = torch.stack(seen).float()
    assert (tried >= torch.tensor(low)).all()
    assert (tried <= torch.tensor(high)).all()
    assert tried.amax((0, 1))[1] > 80
    found = result.best["x"].float()
    assert torch.allclose(found, torch.tensor(low).float(), atol=0.05)


@pytest.mark.parametrize(("low", "text"), [
    ([1, 2], "x の low の並びの形"),
    ([1, 5, 1], "小さくしてください (5 と 5)"),
    ([1, 1.5, 1], "x の low は整数に")
])
def test_sampler_tells_wrong_ranges(low: list, text: str) -> None:
    """
    試しながら探す部品を直接使うときも, 範囲の間違いを伝えることを確かめる関数

    Parameters
    ----------
    low: list
        下限
    text: str
        文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="x の") as error:
        check_variables({"x": {"kind": "integer", "shape": [3], "low": low,
                               "high": 5}})
    assert text in str(error.value)
