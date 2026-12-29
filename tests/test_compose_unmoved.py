"""
学習の間, 式の値に 1 度も影響しなかった求める値が, 始めの値のままであることを伝える
かのテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import torch
from test_compose import evaluation, learn, solution

UNMOVED = "始めの値のままです"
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

    # 範囲の端で始めた値は, 外へ動こうとしていても動かない. 全ての要素が動かない
    # ときは, 別の理由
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
