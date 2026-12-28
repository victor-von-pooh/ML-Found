"""
求める値の行と列に付けた, 使う人の言葉の名前のテスト
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from ml_found.compose import definition_errors
from ml_found.experiment.results import load_samples
from test_compose import evaluation, learn, solution


def tables(run_dir: Path) -> dict:
    """
    実験に残した, 求めた値の CSV を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: dict
        見本の名前から, 見出し, 行, 説明
    """
    found = {}
    for item in load_samples(run_dir):
        path = run_dir / "samples" / item["file"]
        with open(path, encoding="utf-8-sig", newline="") as file:
            head, *rows = csv.reader(file)
        found[item["name"]] = head, rows, item["caption"]

    return found


def test_named_table(tmp_path: Path) -> None:
    """
    付けた名前の表が CSV と評価の表に残り, 値と行の順が合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {
            "p": {"shape": [3, 2], "low": 0, "high": 1,
                  "rows": ["ポンプ", "炉", "棚"], "columns": ["横 (m)", "縦 (m)"]},
            "出力": {"shape": [2], "low": 0, "high": 9, "rows": ["東", "西"]},
            "厚さ": {"low": 1, "high": 2}
        },
        "terms": {"大きさ": {
            "formula": "mean((p - 0.3)**2) + mean((出力 - 4)**2) + mean(厚さ**2)"
        }}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    found, answer = tables(run_dir), solution(run_dir)
    assert set(found) == {"solution_p", "solution_2"}
    # 画面の見出しは, 求める値の名前
    assert [item["title"] for item in load_samples(run_dir)] == ["p", "出力"]
    head, rows, caption = found["solution_p"]
    assert head == ["名前", "横 (m)", "縦 (m)"] and "求めた値 p。" in caption
    assert [row[0] for row in rows] == ["ポンプ", "炉", "棚"]
    np.testing.assert_allclose([list(map(float, row[1:])) for row in rows],
                               answer["p"], rtol=1e-5)
    head, rows, _ = found["solution_2"]
    assert (head, [row[0] for row in rows]) == (["名前", "出力"], ["東", "西"])
    assert [float(row[1]) for row in rows] == pytest.approx(answer["出力"],
                                                            rel=1e-5)

    # 評価の表. 同じ見出しには求める値の名前を足し, 名前の無い値は今までと同じ
    item = evaluation(run_dir, "solution")
    assert item["columns"] == ["index", "p 名前", "横 (m)", "縦 (m)",
                               "出力 名前", "出力", "厚さ"]
    row = item["rows"][1]
    assert (row["p 名前"], row["出力 名前"]) == ("炉", "西")
    assert row["縦 (m)"] == pytest.approx(answer["p"][1][1])
    assert item["rows"][2]["出力 名前"] is None


def test_plain_table(tmp_path: Path) -> None:
    """
    名前を付けなければ, 今までと同じ表だけを残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"p": {"shape": [2, 2]}, "z": {"complex": True}},
        "terms": {"大きさ": {"formula": "mean(p**2) + mean(abs(z)**2)"}}
    }
    _, run_dir = learn(tmp_path, definition, epochs=1)
    assert tables(run_dir) == {}
    assert evaluation(run_dir, "solution")["columns"] == [
        "index", "p_0", "p_1", "z_real", "z_imag"
    ]


def test_table_shapes(tmp_path: Path) -> None:
    """
    計算のために長さ 1 の軸を足した値と, 複素数を, 名前の数に合う表にすること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {
            "one": {"shape": [1, 1, 2], "columns": ["横", "縦"]},
            "many": {"shape": [1, 3, 2], "columns": ["横", "縦"]},
            "line": {"shape": [3], "columns": ["東", "西", "南"]},
            "wave": {"shape": [2], "complex": True, "columns": ["重み"]},
            "deep": {"shape": [2, 2, 2], "rows": ["朝", "夜"]}
        },
        "terms": {"大きさ": {
            "formula": "mean(one**2) + mean(many**2) + mean(line**2) + "
                       "mean(abs(wave)**2) + mean(deep**2)"
        }}
    }
    _, run_dir = learn(tmp_path, definition, epochs=1)
    found, answer = tables(run_dir), solution(run_dir)
    assert found["solution_one"][0] == ["番号", "横", "縦"]
    assert [row[0] for row in found["solution_one"][1]] == ["1"]
    rows = found["solution_many"][1]
    assert len(rows) == 3
    assert float(rows[2][1]) == pytest.approx(answer["many"][0][2][0],
                                              rel=1e-5)
    head, rows, _ = found["solution_line"]
    assert head == ["番号", "東", "西", "南"] and len(rows) == 1
    assert float(rows[0][3]) == pytest.approx(answer["line"][2], rel=1e-5)
    head, rows, _ = found["solution_wave"]
    assert head == ["番号", "重み (実部)", "重み (虚部)"] and len(rows) == 2
    assert float(rows[1][2]) == pytest.approx(answer["wave"]["imag"][1],
                                              rel=1e-5)
    head, rows, _ = found["solution_deep"]
    assert head == ["名前", "deep 1", "deep 2", "deep 3", "deep 4"]
    assert float(rows[1][2]) == pytest.approx(answer["deep"][1][0][1],
                                              rel=1e-5)


def test_searched_table(tmp_path: Path) -> None:
    """
    試しながら探す課題でも名前の表を残し, 0 から数えた番号と, 最良とは限らない
    ことを説明に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"費用": [[3.0, 1.0], [1.0, 3.0], [2.0, 5.0]],
                      "仕事": [0, 1, 2]},
        "unknowns": {
            "担当": {"choice": 2, "shape": [3], "rows": ["洗う", "切る", "焼く"]},
            "数": {"integer": True, "low": 0, "high": 3, "columns": ["人数"]},
            "順": {"order": 3, "columns": ["回る店"]}
        },
        "terms": {"費用の合計": {
            "formula": "sum(費用[仕事, 担当]) + sum((数 - 2)**2) + 順[0]"
        }},
        "search": {"budget": 400}
    }
    _, run_dir = learn(tmp_path, definition, epochs=1)
    found = tables(run_dir)
    head, rows, caption = found["solution_1"]
    assert rows == [["洗う", "1"], ["切る", "0"], ["焼く", "0"]]
    assert head == ["名前", "担当"] and "0 から数えた番号" in caption
    assert "最良とは限りません" in caption
    head, rows, caption = found["solution_2"]
    assert (head, rows) == (["番号 (0 から)", "人数"], [["0", "2"]])
    assert "0 から数えた番号" not in caption
    head, rows, caption = found["solution_3"]
    assert head == ["番号 (0 から)", "回る店"] and rows[0] == ["0", "0"]
    assert "0 から数えた番号" in caption


def test_named_numbers(tmp_path: Path) -> None:
    """
    順番と番号の答えの横に, 番号が指すものの名前を並べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "constants": {"費用": [[3.0, 1.0], [1.0, 3.0], [2.0, 5.0]],
                      "日": [0, 1, 2], "望み": [2, 0, 1]},
        "unknowns": {
            "道順": {"order": 3, "names": ["倉庫", "店 1", "店 2"]},
            "担当": {"choice": 2, "shape": [3], "names": ["佐藤", "鈴木"],
                   "rows": ["月", "火", "水"]},
            "当番": {"choice": 2, "shape": [2, 2], "names": [2024, 2025]}
        },
        "terms": {"費用の合計": {"formula": (
            "sum(費用[日, 担当]) + sum((道順 - 望み)**2) + sum(当番[:, 0]) - "
            "sum(当番[:, 1])"
        )}},
        "search": {"budget": 800}
    }
    _, run_dir = learn(tmp_path, definition, epochs=1)
    found = tables(run_dir)
    head, rows, caption = found["solution_1"]
    assert head == ["番号 (0 から)", "道順", "道順 (名前)"]
    assert rows == [["0", "2", "店 2"], ["1", "0", "倉庫"], ["2", "1", "店 1"]]
    assert caption.startswith(
        "求めた値 道順。値は、0 から数えた番号です。その番号が指すものの名前を、"
        "すぐ右の列に書いています。"
    )
    head, rows, _ = found["solution_2"]
    assert head == ["名前", "担当", "担当 (名前)"]
    assert rows == [["月", "1", "鈴木"], ["火", "0", "佐藤"], ["水", "0", "佐藤"]]
    head, rows, _ = found["solution_3"]
    assert head == ["番号 (0 から)", "当番 0", "当番 0 (名前)", "当番 1",
                    "当番 1 (名前)"]
    assert rows == [["0", "0", "2024", "1", "2025"],
                    ["1", "0", "2024", "1", "2025"]]

    # 式と solution.json の値は, 番号のまま
    assert solution(run_dir)["道順"] == [2, 0, 1]
    item = evaluation(run_dir, "solution")
    assert item["columns"][:3] == ["index", "道順", "道順 (名前)"]
    assert item["rows"][1]["道順 (名前)"] == "倉庫"


@pytest.mark.parametrize("item, words", [
    ({"rows": ["東", "西"]}, "rows は 3 個、columns は 2 個にしてください "
                             "(今は rows が 2 個)"),
    ({"rows": ["東", "西", "南"], "columns": ["横"]},
     "今は rows が 3 個、columns が 1 個"),
    ({"columns": ["横", "横"]}, "同じ名前が 2 つ以上あります (横)"),
    ({"columns": "横"}, "[東, 西] のように並べて"),
    ({"rows": []}, "[東, 西] のように並べて"),
    ({"rows": [["東"], ["西"], ["南"]]}, "[東, 西] のように並べて")
])
def test_label_errors(item: dict, words: str) -> None:
    """
    名前の数と書き方の間違いを, 学習の前に断ることを確かめる関数

    Parameters
    ----------
    item: dict
        名前の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"p": {"shape": [3, 2], **item}},
                  "terms": {"大きさ": {"formula": "mean(p**2)"}}}
    errors = definition_errors(definition)
    assert len(errors) == 1 and words in errors[0] and "「p」" in errors[0]


@pytest.mark.parametrize("item, words", [
    ({"order": 3, "names": ["東", "西"]},
     "names は 2 個ですが、order は 3 です。番号 0 から順に、3 個の名前を"),
    ({"choice": 2, "names": ["東", "西", "南"]},
     "names は 3 個ですが、choice は 2 です。番号 0 から順に、2 個の名前を"),
    ({"order": 3, "names": ["店", "店", "駅"]},
     "同じ名前が 2 つ以上あります (店)。どちらのことか分からないので、"),
    ({"order": 3, "names": "店"}, "[東, 西] のように並べて"),
    ({"order": 3, "names": []}, "[東, 西] のように並べて"),
    ({"binary": True, "names": ["しない", "する"]},
     "names は、順番 (order) か番号 (choice) の求める値だけに書けます。"),
    ({"names": ["東", "西"]},
     "行の名前は rows に、列の名前は columns に書いてください。")
])
def test_names_errors(item: dict, words: str) -> None:
    """
    番号が指すものの名前の間違いを, 直し方と一緒に断ることを確かめる関数

    Parameters
    ----------
    item: dict
        求める値の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"p": item},
                  "terms": {"大きさ": {"formula": "sum(p * 2.0)"}}}
    errors = definition_errors(definition)
    assert len(errors) == 1 and words in errors[0] and "「p」" in errors[0]


@pytest.mark.parametrize("item", [{"order": "3"}, {"choice": 2.5}])
def test_names_of_broken_counts(item: dict) -> None:
    """
    順番と番号の数が整数でない間違いを, 名前を付けても伝えることを確かめる関数

    Parameters
    ----------
    item: dict
        求める値の書き方

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"p": {**item, "names": ["東", "西", "南"]}},
                  "terms": {"大きさ": {"formula": "sum(p * 2.0)"}}}
    errors = definition_errors(definition)
    assert errors and all("names は 3 個" not in error for error in errors)
