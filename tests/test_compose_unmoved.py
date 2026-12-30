"""
学習の間に 1 度も動かなかった求める値が, 始めの値のままであることと, その理由を伝え
るかのテスト
"""

from pathlib import Path
from typing import Any, NoReturn, Optional

import pytest
import torch
from test_compose import evaluation, learn, solution

from ml_found import load_evaluations
from ml_found.compose import unmoved
from ml_found.compose.another import LOOSE
from ml_found.compose.definition import Composition
from ml_found.compose.penalties import is_penalty

UNMOVED = "始めの値のままです"

# 動かなかった理由と直し方を伝える文の一部
UNUSED = "学習に使う件に出てこない種類の値や、式で使わない番号の値で起きます。"
POINT = "ちょうど始めの値の所だけ、勾配が 0 でした。"
CUT = "始めの値のまわりでは、勾配が 0 でした。"
IDLE = "範囲の中のほかの値をいくつか試しても、式の値は変わりませんでした。"
FLAT = "ほかの値に変えると式の値は変わりますが、勾配は 0 のままでした。"
PULLED = "学習率が小さ過ぎないかを確認"
MET = "もう守れている条件か、relu などで書いた罰がもう 0 の式にしか使って"
BEST = "始めの値が、近くでは一番良い値です。"
FREE = "この値は、この式からは 1 つに決まりません。"
LEAST = "今の値のままで構いません。"
MATERIALS, SLOPES = ["ゴム", "木", "鉄", "氷"], [0.9, 0.5, 0.2, 0.1]

# 材質ごとの係数を, 物理の式を測った値に合わせて求める課題
FRICTION = {
    "unknowns": {"係数": {"shape": [4], "low": 0, "high": 2,
                        "rows": MATERIALS}},
    "terms": {"差": {"formula": "mean((係数[材質] * 重さ - 力)^2)"}},
    "steps": 5
}


def measured(kinds: list[int], count: int = 24) -> dict[str, torch.Tensor]:
    """
    材質と重さと力の表を作る関数

    Parameters
    ----------
    kinds: list[int]
        出てくる材質の番号
    count: int = 24
        件の数

    Returns
    ----------
    columns: dict[str, torch.Tensor]
        名前から, 1 件に 1 つの値
    """
    kind = torch.tensor(kinds).repeat(count)[:count, None]
    weight = torch.linspace(1, 3, count)[:, None]
    columns = {"材質": kind, "重さ": weight,
               "力": torch.tensor(SLOPES)[kind] * weight}

    return columns


def told(run_dir: Path) -> str:
    """
    求めた値の表の説明を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    text: str
        説明
    """
    text = evaluation(run_dir, "solution")["description"]

    return text


@pytest.mark.parametrize("optimizer", ["Adam", "SGD"])
@pytest.mark.parametrize(("kinds", "words"), [
    ([0, 1], "求める値の 係数 の 鉄、氷 は、"), ([0, 1, 2, 3], None)
])
def test_missing_kinds_are_told(
    tmp_path: Path, optimizer: str, kinds: list[int], words: Optional[str]
) -> None:
    """
    検証用の件にしか出てこない材質の係数だけを, 名前で伝える. 学習に使う件に全ての
    材質があれば, 何も伝えない
    """
    _, run = learn(
        tmp_path, FRICTION, optimizer=optimizer, rate=0.05, epochs=80,
        tensors={"train": measured(kinds), "valid": measured([0, 1, 2, 3])}
    )
    assert (UNMOVED in told(run)) is (words is not None)
    assert words is None or words in told(run)
    found = [solution(run)["係数"][kind] for kind in kinds]
    assert found == pytest.approx([SLOPES[kind] for kind in kinds], abs=0.05)


@pytest.mark.parametrize(("item", "formula", "words"), [
    # 行の名前が無ければ番号, 列だけが動かなければ列の名前で書く
    ({"shape": [6]}, "sum((k[:2] - 1)^2) + (k[3] - 1)^2",
     "k の 番号 3、番号 5、番号 6 は"),
    ({"shape": [2, 3], "columns": ["赤", "緑", "青"]},
     "sum((k[:, :2] - 1)^2)", "k の 青 は"),
    ({"shape": [9]}, "(k[0] - 1)^2",
     "番号 2、番号 3、番号 4、番号 5、番号 6 など 8 個 は"),
    # とびとびの要素は個数で書く
    ({"shape": [2, 3]}, "(k[0, 0] - 1)^2 + (k[1, 2] - 1)^2",
     "k の 6 個の値のうち 4 個は"),
    ({"shape": [3], "complex": True}, "sum(abs(k[:2] - 1)^2)",
     "k の 番号 3 は"),

    # 範囲の端で始めた値は, 外へ動こうとしていても動かない
    ({"shape": [2], "low": 0, "high": 5, "start": 0},
     "k[0] + (k[1] - 1)^2", None),
    ({"shape": [2], "low": 0, "start": 0}, "k[0] + (k[1] - 1)^2", None),
    ({"shape": [2]}, "sum((k - 1)^2)", None)
])
def test_unused_values_are_told(
    tmp_path: Path, item: dict, formula: str, words: Optional[str]
) -> None:
    """
    式で使わない番号の値を, 行の名前か番号, 列の名前, 個数のどれかで伝える
    """
    _, run = learn(tmp_path, {
        "unknowns": {"k": item}, "terms": {"差": {"formula": formula}},
        "steps": 5
    })
    assert (UNMOVED in told(run)) is (words is not None)
    assert words is None or words in told(run)


def test_every_start_is_checked(tmp_path: Path) -> None:
    """
    始めの値を何通りも試す課題では, 答えに選んだ組の値を調べる
    """
    _, run = learn(tmp_path, {
        "unknowns": {"k": {"shape": [3], "low": -2, "high": 2}},
        "terms": {"差": {"formula": "sum((k[:2]^2 - 1)^2)"}},
        "steps": 5, "starts": 4
    })
    assert "k の 番号 3 は" in told(run)


def test_resumed_run_tells_too(tmp_path: Path) -> None:
    """
    途中から再開した学習でも, 前の学習から 1 度も動いていない値を伝える
    """
    tables = {"train": measured([0, 1]), "valid": measured([0, 1])}
    _, before = learn(tmp_path / "first", FRICTION, tensors=tables, epochs=4)
    again, run = learn(
        tmp_path / "again", FRICTION, tensors=tables, epochs=8,
        resume_from=str(before / "last.pt")
    )
    assert again.history.records[-1]["epoch"] == 8
    assert "係数 の 鉄、氷 は、" in told(run)


@pytest.mark.parametrize(("unknowns", "terms", "words", "reason"), [
    # 0 から始めた値どうしを掛ける式では, どちらの勾配も 0 のまま
    ({"a": {"shape": [3], "start": 0}, "b": {"shape": [3], "start": 0}},
     {"差": "sum((a * b - 1)^2)"}, "求める値の a、b は、", POINT),
    ({"k": {"start": 0, "complex": True}}, {"差": "abs(k^2 - 1)^2"},
     "求める値の k は、", POINT),
    # relu で 0 に切れた所から始めた値
    ({"k": {"shape": [4], "start": "linspace(-1.5, 1.5, 4)"}},
     {"差": "sum((relu(k) - 1)^2)"}, "k の 番号 1、番号 2 は、", CUT),
    # 小さくする式に出てこない, もう満たしている条件だけに使う値. 条件の境目にいる値
    # も, 範囲のどこでも条件を守れる値も同じ
    ({"k": {}, "m": {"start": 0.5}}, {"差": "(k - 1)^2", "条件": "m <= 1"},
     "求める値の m は、", MET),
    ({"k": {}, "m": {"start": 1}}, {"差": "(k - 1)^2", "条件": "m <= 1"},
     "求める値の m は、", MET),
    ({"k": {}, "m": {}}, {"差": "(k - 1)^2", "条件": "m <= 9"},
     "求める値の m は、", MET),
    # 同じ値を小さくする式にも使うなら, 0 に切れた所から動けば良くなることがある
    ({"m": {"start": -1.5}}, {"差": "(relu(m) - 1)^2", "条件": "m <= 1"},
     "求める値の m は、", CUT),
    # 始めの値がもう答えの値. 範囲の端が答えのときも同じ
    ({"k": {"start": 1}}, {"差": "(k - 1)^2 + 5"}, "求める値の k は、", BEST),
    ({"k": {"low": 0, "start": 0}}, {"差": "k^2"}, "求める値の k は、", BEST),
    # 範囲の端で始めた値も, 外へ動こうとしていなければ伝える
    ({"a": {"low": 0, "start": 0}, "b": {"low": 0, "start": 0}},
     {"差": "(a * b - 1)^2"}, "求める値の a、b は、", POINT),
    # softmax が 0 と 1 に張り付いた所
    ({"k": {}, "z": {"shape": [2], "start": "stack(-1, 1)"}},
     {"差": "(k - 1)^2 + softmax(100 * z)[1]"}, "求める値の z は、", CUT),
    # もう一番良い所で張り付いた softmax と, 効かない上限. 同じ良さの値がほかにもある
    ({"k": {}, "z": {"shape": [2], "start": "stack(-1, 1)"}},
     {"差": "(k - 1)^2 + softmax(100 * z)[0]"}, "求める値の z は、", FREE),
    ({"k": {}, "上限": {"start": 1.5}}, {"差": "(min(k, 上限) - 0.5)^2"},
     "求める値の 上限 は、", FREE),
    # 始めの値のすぐ近くのほかでは, 悪くなる値
    ({"k": {}, "m": {"start": 0}}, {"差": "(k - 1)^2 + max(abs(m), 0.02)"},
     "求める値の m は、", LEAST),
    # relu などで書いた罰が 0 に切れた所. 罰の境目でも, 1 つの式に足し合わせても, いく
    # つかの値で決まる罰でも, 条件と一緒に使う値でも同じ
    ({"k": {}, "厚さ": {"start": 1.5}},
     {"差": "(k - 1)^2", "強さ": "relu(1 - 厚さ)"}, "求める値の 厚さ は、", MET),
    ({"k": {}, "厚さ": {"start": 1}}, {"差": "(k - 1)^2 + relu(1 - 厚さ)"},
     "求める値の 厚さ は、", MET),
    ({"幅": {"start": 1.5}, "高さ": {"start": 1.5}},
     {"広さ": "relu(1 - 幅 * 高さ)"}, "求める値の 幅、高さ は、", MET),
    ({"k": {}, "厚さ": {"shape": [3], "start": 1.5}},
     {"差": "(k - 1)^2 + 0.5 * mean(max(1 - 厚さ, 0)^2) - min(厚さ[0] - 1, 0)"},
     "求める値の 厚さ は、", MET),
    ({"厚さ": {"start": 1.5}},
     {"強さ": "relu(1 - 厚さ)", "上限": "厚さ <= 1.9"},
     "求める値の 厚さ は、", MET),
    # 罰と同じ形でも, 切れていない所で良くなる値
    ({"k": {"start": -1}}, {"得": "-relu(k)"}, "求める値の k は、", CUT),
    ({"k": {"start": -1}}, {"得": "relu(k)^2 - 0.02 * relu(k)"},
     "求める値の k は、", CUT),
    ({"k": {"start": -1}}, {"差": "(relu(k) - 0.01)^2"},
     "求める値の k は、", CUT),
    ({"k": {"shape": [64], "start": -1}}, {"差": "mean((relu(k) - 0.05)^2)"},
     "求める値の k は、", CUT),
    # 0 を掛けて消している値と, どこでも 0 に切れている値
    ({"k": {"shape": [3]}}, {"差": "sum((k * stack(0, 1, 1) - 1)^2)"},
     "k の 番号 1 は、", IDLE),
    ({"k": {"shape": [3]}}, {"差": "sum((k[:2] - 1)^2) + relu(k[2] - 9)"},
     "k の 番号 3 は、", IDLE),
    # 式の値は変わるのに, どこでも勾配が 0 の値. 大小の比べに使う値は, 数でない値に
    # 替えても式の値が変わらない
    ({"k": {}, "h": {}}, {"差": "(k - sign(h))^2"}, "求める値の h は、",
     FLAT),
    ({"k": {}, "h": {}}, {"差": "(k - where(h > 0, 1, 0.5) + relu(h - 9))^2"},
     "求める値の h は、", FLAT)
])
def test_reasons_are_told(
    tmp_path: Path, unknowns: dict, terms: dict[str, str], words: str,
    reason: str
) -> None:
    """
    全ての要素か一部の要素が動かなかったときに, 動かなかった理由を 1 つだけ伝える
    """
    _, run = learn(tmp_path, {
        "unknowns": {name: {"low": -2, "high": 2, **item}
                     for name, item in unknowns.items()},
        "terms": {name: {"formula": text} for name, text in terms.items()},
        "steps": 5
    })
    text = told(run)
    assert text.count(UNMOVED) == 1 and words in text
    assert [item for item in (UNUSED, IDLE, MET, BEST, POINT, CUT, FREE,
                              LEAST, FLAT, PULLED) if item in text] == [reason]
    assert ("始めの値を" in text) is (reason in (POINT, CUT))


@pytest.mark.parametrize(("unknowns", "terms", "rows"), [
    # 0 どうしの掛け算と, 0 に切れた所から始めた値と, 範囲から引いた値
    ({"a": {"start": 0}, "b": {"start": 0}}, {"差": "(a * b - 1)^2"},
     [("a", "", "point", True, 0), ("b", "", "point", True, 0)]),
    ({"k": {"start": -1}}, {"差": "(relu(k - 0.5) - 1)^2"},
     [("k", "", "cut", True, -1)]),
    ({"k": {"high": 0.9}, "m": {"start": "1 / 2"}},
     {"差": "(relu(k - 0.5) - 0.2)^2 + (relu(m - 1) - 1)^2"},
     [("k", "", "cut", False, None), ("m", "", "cut", True, None)])
])
def test_working_starts_are_kept(
    tmp_path: Path, unknowns: dict, terms: dict[str, str], rows: list[tuple]
) -> None:
    """
    動かなかった値と理由と書いた始めの値を表に書き, 例に出す始めの値から学習し直すと
    動く
    """
    definition = {
        "unknowns": {name: {"low": -3, "high": 3, **item}
                     for name, item in unknowns.items()},
        "terms": {name: {"formula": text} for name, text in terms.items()},
        "steps": 5
    }
    _, run = learn(tmp_path / "first", definition)
    table = evaluation(run, "unmoved")["rows"]
    assert [(row["name"], row["part"], row["reason"], row["begun"],
             row["start"]) for row in table] == rows
    assert not any(row["led"] for row in table)
    for row in table:
        definition["unknowns"][row["name"]]["start"] = row["works"]
    _, run = learn(tmp_path / "again", definition)
    assert "unmoved" not in [item["name"] for item in load_evaluations(run)]


@pytest.mark.parametrize(("starts", "terms", "works"), [
    # 0 から大きい側へずらすと条件を破る値
    ({"a": 0, "b": 0}, {"差": "(a * b - 2)^2", "上": "a <= 0"}, [-0.6, -0.6]),
    # 片方ずつの条件. 違う向きにずらす
    ({"a": 0, "b": 0}, {"差": "(a * b + 2)^2", "上": "a <= 0", "下": "b >= 0"},
     [-0.6, 0.6]),
    # 条件が止めている値は動かさない
    ({"a": 0, "b": 0, "s": 0},
     {"差": "(a * b - 2)^2 + (s - 1)^2", "決まり": "s = 0"}, [0.6, 0.6]),
    # 同じ向きにずらすと条件を破るか, 学習でまた 0 に戻る値
    ({"a": 0, "b": 0}, {"差": "(a * b + 1)^2", "合計": "a + b = 0"}, [0.6, -0.6]),
    ({"a": 0, "b": 0}, {"差": "(a * b + 1)^2"}, [0.6, -0.6]),
    # 守れる所が見つからなければ, 値を書かない
    ({"a": 0, "b": 0}, {"差": "(a * b - 1)^2", "決まり": "a^2 + b^2 = 0"},
     [None, None])
])
def test_working_starts_keep_the_rules(
    tmp_path: Path, starts: dict[str, float], terms: dict[str, str],
    works: list[Optional[float]]
) -> None:
    """
    例に出す始めの値は, 今より条件を破らず, 学習すると良くなる値から選ぶ
    """
    definition = {
        "unknowns": {name: {"low": -3, "high": 3, "start": start}
                     for name, start in starts.items()},
        "terms": {name: {"formula": text} for name, text in terms.items()},
        "steps": 5
    }
    _, run = learn(tmp_path / "first", definition)
    rows = evaluation(run, "unmoved")["rows"]
    assert not any(row["led"] for row in rows)
    assert [row["works"] for row in rows] == [
        work if work is None else pytest.approx(work) for work in works
    ]
    if None not in works:
        for row in rows:
            definition["unknowns"][row["name"]]["start"] = row["works"]
        _, run = learn(tmp_path / "again", definition)
        assert "unmoved" not in [row["name"] for row in load_evaluations(run)]


def test_parts_and_led_values_are_kept(tmp_path: Path) -> None:
    """
    表の一部の行だけが動かなかったことと, 先に直す値がほかにあることも表に書く. 1 つ
    の数でない値には, 始めの値の例を出さない
    """
    _, run = learn(tmp_path, {
        "unknowns": {
            "向き": {"shape": [4], "low": -2, "high": 2, "rows": MATERIALS,
                   "start": "stack(-1, 1, 1, 1)"},
            "色": {"shape": [4], "low": 0, "high": 2, "start": 1}
        },
        "terms": {"差": {"formula": "mean((色[材質] * relu(向き[材質]) - 力)^2)"
                         }},
        "steps": 5
    }, rate=0.05, tensors={"train": measured([0, 1]),
                           "valid": measured([0, 1])})
    rows = evaluation(run, "unmoved")["rows"]
    assert [(row["name"], row["part"], row["reason"], row["led"],
             row["works"]) for row in rows] == [
        ("向き", "ゴム", "cut", False, None),
        ("向き", "鉄、氷", "unused", False, None),
        ("色", "番号 1", "cut", True, None),
        ("色", "番号 3、番号 4", "unused", False, None)
    ]


@pytest.mark.parametrize(("formula", "penalty"), [
    ("relu(1 - k)", True), ("mean(relu(1 - k)^2) + (m - 1)^2", True),
    ("5 * sum(max(0, 1 - k), dim=0)", True), ("-min(k - 1, 0)", True),
    ("abs(min(k - 1, 0)) / 3", True), ("sqrt(clip(1 - k, 0, 9))", True),
    ("where(k < 1, 1 - k, 0)", True), ("mean((k < 1) * (1 - k))", True),
    ("(m - 1)^2", True), ("罰 + m^2", True), ("m * relu(m - k)", True),
    # 測った値に合わせる式の中や, 切れない所にも使う式
    ("(relu(k) - m)^2", False), ("abs(m - relu(k))", False),
    ("mse(min(m, k), 1)", False), ("relu(1 - k) + 0.1 * k", False),
    ("m / relu(1 - k)", False), ("max(1 - k, 2)", False),
    ("mean(k)", False), ("exp(relu(k))", False), ("2^relu(k)", False),
    ("(罰 + m)^2", False)
])
def test_penalties_are_found_by_their_form(
    formula: str, penalty: bool
) -> None:
    """
    守れていれば 0 に切れる罰にだけ使う値を, 式の形から見分ける
    """
    composition = Composition({
        "unknowns": {"k": {}, "m": {}}, "values": {"罰": "relu(2 - k)"},
        "terms": {"差": {"formula": formula}}
    })
    tree = composition.terms["差"].formula.tree
    assert is_penalty(composition, tree, "k") is penalty


def test_met_penalty_is_told_apart(tmp_path: Path) -> None:
    """
    0 どうしの掛け算と, もう 0 の罰を 1 つの式に足した課題では, 罰にだけ使う値を直す
    所に入れない
    """
    _, run = learn(tmp_path, {
        "unknowns": {
            "a": {"low": -2, "high": 2, "start": 0},
            "b": {"low": -2, "high": 2, "start": 0},
            "厚さ": {"low": 0, "high": 5, "start": 4}
        },
        "terms": {"差": {"formula": "(a * b - 1)^2 + relu(1 - 厚さ)"}},
        "steps": 5
    })
    rows = evaluation(run, "unmoved")["rows"]
    assert [(row["name"], row["reason"], row["led"], row["works"] is None)
            for row in rows] == [
        ("a", "point", False, False), ("b", "point", False, False),
        ("厚さ", "met", False, True)
    ]


@pytest.mark.parametrize(("unknowns", "terms", "rows"), [
    # 始めと終わりを条件で決めた道. 始めの道の端は, 条件をちょうど守っている
    ({"道": {"shape": [9], "start": "linspace(0, 1, 9)^2"}},
     {"短さ": "sum(diff(道)^2)", "始め": "道[0] = 0", "終わり": "道[-1] = 1"}, []),
    ({"s": {"start": 0}, "k": {}},
     {"差": "(k - s - 1)^2 + (s - 1)^2", "決まり": "s = 0"}, []),
    ({"s": {"start": 0}}, {"差": "(s - 1)^2", "上限": "s <= 0"}, []),
    ({"s": {"start": 0}}, {"差": "(s + 1)^2", "下限": "s >= 0"}, []),
    # 端を罰で書いた道では, 端も動く
    ({"道": {"shape": [9], "start": "linspace(0, 1, 9)^2"}},
     {"短さ": "sum(diff(道)^2)", "始め": "9 * 道[0]^2", "終わり": "道[-1] = 1"},
     []),
    # 途中の点だけが 0 に切れている道
    ({"道": {"shape": [5], "start": "stack(0, 0.2, -1, 0.7, 1)"}},
     {"高さ": "sum((relu(道) - 0.5)^2)", "始め": "道[0] = 0", "終わり": "道[-1] = 1"},
     [("道", "番号 3", "cut")]),
    # たまたま条件の境目から始めた, 0 どうしの掛け算
    ({"a": {"start": 0}, "b": {"start": 0}},
     {"差": "(a * b - 1)^2", "上限": "a <= 0"},
     [("a", "", "point"), ("b", "", "point")]),
    # 合計だけを決める条件は, 1 つずつの値を止めていない
    ({"w": {"shape": [3], "start": 0}},
     {"差": "(w[0] * w[1] * w[2] - 1)^2", "合計": "sum(w) = 0"},
     [("w", "", "point")]),
    ({"a": {"start": 0}, "b": {"start": 0}},
     {"差": "(a * b + 1)^2", "合計": "a + b = 0"},
     [("a", "", "point"), ("b", "", "point")]),
    # 条件を破る所でだけ勾配の出る値は, ほかの値からも動けない
    ({"a": {"start": 0}, "k": {}},
     {"差": "(round(a) + 1)^2 + (k - 1)^2", "上限": "a <= 0"},
     [("a", "", "flat")]),
    # 範囲の端がもう一番良い, softmax に渡す値と, 端から動かせば良くなる値
    ({"z": {"shape": [2], "low": -99, "high": 99, "start": "stack(99, -99)"},
      "k": {}}, {"費用": "sum(softmax(z) * stack(1, 3)) + (k - 1)^2"}, []),
    ({"z": {"shape": [2], "low": -99, "high": 99, "start": "stack(-99, 99)"},
      "k": {}}, {"費用": "sum(softmax(z) * stack(1, 3)) + (k - 1)^2"},
     [("z", "", "cut")]),
    # 端にない要素も, 一緒に動かしても良くならない
    ({"z": {"shape": [3], "low": -9, "high": 9, "start": "stack(9, 0, -9)"},
      "k": {}}, {"費用": "sum(softmax(20 * z) * stack(1, 3, 4)) + (k - 1)^2"},
     [])
])
def test_values_held_in_place_are_not_told(
    tmp_path: Path, unknowns: dict, terms: dict[str, str], rows: list[tuple]
) -> None:
    """
    条件か範囲の端が正しい所で止めている要素は, 動かなかった値として伝えない. 同じ値
    の中でも, 勾配が 0 で動かなかった要素は伝える
    """
    _, run = learn(tmp_path, {
        "unknowns": unknowns,
        "terms": {name: {"formula": text} for name, text in terms.items()},
        "steps": 5
    }, rate=0.05, epochs=40)
    found = [(row["name"], row["part"], row["reason"])
             for item in load_evaluations(run) if item["name"] == "unmoved"
             for row in item["rows"]]
    assert found == rows


@pytest.mark.parametrize(("top", "reason"), [(9.0, "free"), (3.0, "cut")])
def test_ties_are_looked_for_in_every_batch(
    tmp_path: Path, top: float, reason: str
) -> None:
    """
    上限の効かない件だけの回で差が変わらなくても, 上限の効く件がほかの回にあれば, 1 つ
    に決まらないとは言わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    top: float
        測った値の上限
    reason: str
        動かなかった理由

    Returns
    ----------
    None
    """
    length = torch.linspace(0.1, 2, 40)[:, None]
    columns = {"長さ": length, "値": (2.5 * length).clamp(max=top)}
    _, run = learn(tmp_path, {
        "unknowns": {"a": {"low": 1, "high": 4},
                     "上限": {"low": 1, "high": 20, "start": 12}},
        "terms": {"差": {"formula": "mse(min(a * 長さ, 上限), 値)"}}
    }, tensors={"train": columns, "valid": columns}, batch_size=4, epochs=20,
       rate=0.05)
    table = evaluation(run, "unmoved")["rows"]
    assert [(row["name"], row["reason"]) for row in table] == [
        ("上限", reason)
    ]


def test_value_waiting_for_another_is_told(tmp_path: Path) -> None:
    """
    ほかの求める値が 0 に切れたので動かなかった値では, その値の始めの値を変えるよう
    には言わず, 先に直す値の名前を出す
    """
    _, run = learn(tmp_path, {
        "unknowns": {
            "向き": {"shape": [2], "low": -2, "high": 2,
                   "start": "stack(-1, 1)"},
            "色": {"shape": [2], "low": 0, "high": 2, "start": 1}
        },
        "terms": {"差": {"formula": "sum((色 * relu(向き) - 0.5)^2)"}},
        "steps": 5
    })
    first, second = told(run).split("求める値の ")[-2:]
    assert first.startswith("向き の 番号 1 は、") and CUT in first
    assert second.startswith("色 の 番号 1 は、")
    assert "始めの値を" not in second
    assert "向き も変えると動くので、向き を先に直してください。" in second


@pytest.mark.parametrize(("tables", "formula", "found", "reason"), [
    ({"係数": {"rows": MATERIALS, "start": "stack(-1, 1, 1, -1)"}},
     "relu(係数[材質])", ["係数 の ゴム は、", "係数 の 鉄、氷 は、"], CUT),
    ({"a": {"rows": MATERIALS, "start": 0}, "b": {"start": 0}},
     "a[材質] * b[材質]", ["a の ゴム、木 と b の 番号 1、番号 2 は、",
                         "a の 鉄、氷 と b の 番号 3、番号 4 は、"], POINT)
])
def test_reasons_are_split_by_kind(
    tmp_path: Path, tables: dict[str, dict], formula: str, found: list[str],
    reason: str
) -> None:
    """
    1 つの表の中でも, 勾配が 0 だった種類と, 学習に使う件に出てこない種類を分けて伝え
    る
    """
    _, run = learn(tmp_path, {
        "unknowns": {name: {"shape": [4], "low": -2, "high": 2, **item}
                     for name, item in tables.items()},
        "terms": {"差": {"formula": f"mean(({formula} * 重さ - 力)^2)"}},
        "steps": 5
    }, rate=0.05, tensors={"train": measured([0, 1]),
                           "valid": measured([0, 1, 2, 3])})
    first, second = told(run).split("求める値の ")[-2:]
    assert first.startswith(found[0]) and reason in first
    assert second.startswith(found[1]) and UNUSED in second


@pytest.mark.parametrize(("rate", "reason"), [
    # 学習率が 0 の学習は, 動かさないつもりで回したもの
    (0.0, None), (1e-12, PULLED)
])
def test_small_rates(
    tmp_path: Path, rate: float, reason: Optional[str]
) -> None:
    """
    学習率が小さ過ぎて動かなかった値では, 理由が分からないことを伝える. 学習率が 0 の
    学習では, 何も伝えない
    """
    _, run = learn(tmp_path, FRICTION, rate=rate, tensors={
        "train": measured([0, 1, 2, 3]), "valid": measured([0, 1, 2, 3])
    })
    text = told(run)
    assert (UNMOVED in text) is (reason is not None)
    assert reason is None or (
        "動かなかった理由は分かりません。" in text and reason in text
    )


def test_only_moved_terms_are_looked_at(tmp_path: Path) -> None:
    """
    動かすものを式ごとに決めた課題では, その値を動かす式の勾配だけを見る
    """
    box = {"low": -2, "high": 2}
    _, run = learn(tmp_path, {
        "unknowns": {"k": {**box, "start": 0}, "m": box},
        "terms": {
            "差": {"formula": "(k^2 - 1)^2 + m^2", "moves": ["k"]},
            "逆": {"formula": "(m - 1)^2 + k", "moves": ["m"]}
        }, "steps": 5
    })
    assert "求める値の k は、" in told(run) and POINT in told(run)


def broken(*given: Any) -> NoReturn:
    """
    式を計算できない関数

    Parameters
    ----------
    given: Any
        受け取る値 (使わない)

    Raises
    ----------
    RuntimeError
        いつも
    """
    raise RuntimeError("計算できない")


@pytest.mark.parametrize(("name", "changed", "reason"), [
    ("SECONDS", -1.0, CUT),
    ("slopes_of", broken, "どれに当たるかは分かりませんでした。")
])
def test_results_are_kept_without_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
    changed: Any, reason: str
) -> None:
    """
    理由を調べる時間が足りないときと, 調べる途中の計算に失敗したときも, 学習の結果を残
    す. 使っていない値かを決められないので, 動かなかった要素を分けずに伝える
    """
    monkeypatch.setattr(unmoved, name, changed)
    tables = {"train": measured([0, 1], 128), "valid": measured([0, 1])}
    _, run = learn(tmp_path, {
        **FRICTION, "unknowns": {"係数": {
            **FRICTION["unknowns"]["係数"], "low": -2,
            "start": "stack(-1, 1, 1, -1)"
        }}, "terms": {"差": {
            "formula": "mean((relu(係数[材質]) * 重さ - 力)^2)"
        }}
    }, rate=0.05, tensors=tables)
    assert "係数 の ゴム、鉄、氷 は、" in told(run) and reason in told(run)
    assert solution(run)["係数"][1] == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize(("model", "names"), [("a * 長さ", set()),
                                              ("a / b * 長さ", {"a", "b"})])
def test_unmoved_values_are_told_once(
    tmp_path: Path, model: str, names: set
) -> None:
    """
    1 度も動かなかった値は, データだけでは 1 つに決まらない値としては伝えないこと
    と, ほかの値が 1 つに決まらないことは伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    model: str
        答えの側の式. 測った範囲より大きい上限で切る
    names: set
        データだけでは 1 つに決まらない値の名前

    Returns
    ----------
    None
    """
    length = torch.linspace(0.2, 2, 12)
    given = {"長さ": length, "値": 2.5 * length
             + 0.02 * torch.sin(37 * torch.arange(12.0))}
    _, run_dir = learn(tmp_path, {
        "unknowns": {**{name: {"low": 0.5, "high": 6}
                        for name in names or {"a"}},
                     "上限": {"low": 1, "high": 20, "start": 12}},
        "terms": {"差": {"formula": f"mse(min({model}, 上限), 値)"}},
        "steps": 20
    }, given=given, rate=0.02, settle=True)
    text = told(run_dir)
    assert "求める値の 上限 は" in text and text.count("1 度も動かず") == 1
    rows = [row["name"] for item in load_evaluations(run_dir)
            if item["name"] == "another" for row in item["rows"]
            if row["kind"] == LOOSE]
    assert set(rows) == names
    assert ("1 つに決まりません" in text) == bool(names)
