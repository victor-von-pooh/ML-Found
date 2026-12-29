"""
大きさの違うグラフの 1 枚を 1 件として学習した式を, 何の表の 1 行ごとの値かを書い
た定義にして残すテスト
"""
from pathlib import Path
from typing import Optional

import pytest
import torch

from ml_found.compose import definition_errors
from ml_modelcontrol import load_spec
from test_compose import learn
from test_compose_portable import left, network
from test_compose_uses import road_splits

# 道の網の値ごとの, データセットの中の名前と, 何の表の 1 行ごとの値か
NAMES = {"出発点": "start", "答え": "far", "道": "length", "src": "src",
         "dst": "dst", "所属": "graph", "大きさ": "nodes"}
TABLES = {
    **{name: {"table": "nodes"} for name in ("出発点", "答え")},
    "道": {"table": "edges"}, "大きさ": {"table": "graphs"},
    **{name: {"table": "edges", "points_to": "nodes"}
       for name in ("src", "dst")},
    "所属": {"table": "nodes", "points_to": "graphs"}
}

# 出発点から道をたどって, 頂点ごとの値を当てる課題
ROADS = {
    "models": {"L": {}},
    "values": {"届く": "sum_at(出発点[src] * 道, dst, 出発点)",
               "見込み": "L(stack(出発点, 届く, dim=1))[:, 0]"},
    "terms": {"差": {"formula": "mse(見込み, 答え)"}}
}


def learned(
    folder: Path, uses: dict, written: Optional[dict] = None, **parts: dict
) -> tuple[Path, dict]:
    """
    道の網を 1 枚ずつ学習し, 実験の場所と学習に使ったデータを返す関数

    Parameters
    ----------
    folder: Path
        作業のディレクトリ
    uses: dict
        使う値
    written: Optional[dict] = None
        config の data (省くと NAMES と TABLES)
    parts: dict
        式の定義に足す項目 (繰り返しなど)

    Returns
    ----------
    found: tuple[Path, dict]
        実験のディレクトリと, 学習用の網
    """
    tensors = road_splits()
    written = {"names": NAMES, "tables": TABLES} if written is None else (
        written
    )
    _, run_dir = learn(
        folder, {**ROADS, **parts, "uses": uses}, {"L": network({"x": 2}, 1)},
        tensors=tensors, epochs=2, batch_size=3, written=written
    )

    return run_dir, tensors["train"]


def test_tables_are_left(tmp_path: Path) -> None:
    """
    頂点ごと, 辺ごと, グラフごとの値の定義に, 何の表の行かが残り, 残した定義で計
    算した値が, 網を 1 枚ずつ渡しても何枚かをつなげても同じになることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir, roads = learned(tmp_path, {
        "道のり": {"formula": "見込み", "table": "nodes", "rows": "node"},
        "縮む": {"formula": "見込み[src] - 見込み[dst] < 道",
                "table": "edges"},
        "平均": {"formula": "sum_at(見込み, 所属, 大きさ) / 大きさ",
                "table": "graphs"}
    })
    models, reasons = left(run_dir)
    assert not reasons
    count = len(roads["道"])
    for number, (name, table, inputs) in enumerate((
        ("道のり", "nodes", ["出発点", "src", "dst", "道"]),
        ("縮む", "edges", ["出発点", "src", "dst", "道"]),
        ("平均", "graphs", ["出発点", "src", "dst", "道", "大きさ", "所属"])
    ), 1):
        spec = load_spec(run_dir / "formulas" / f"{number}.yaml")
        assert spec["outputs"]["value"]["table"] == table
        assert {*spec["inputs"]} == {*inputs}
        for key, item in spec["inputs"].items():
            assert item["source"] == NAMES[key]
            assert {part: item[part] for part in ("table", "points_to")
                    if part in item} == TABLES[key]
        with torch.no_grad():
            once, *alone = (models[name](**{
                key: roads[key][index] for key in spec["inputs"]
            }) for index in (
                torch.arange(count), *torch.arange(count).split(1)
            ))
        assert len(once) == len({
            "nodes": roads["答え"], "edges": roads["道"],
            "graphs": roads["大きさ"]
        }[table][torch.arange(count)])
        assert torch.allclose(once.float(), torch.cat(alone).float(),
                              atol=1e-5)


def test_every_step_of_rows_is_left(tmp_path: Path) -> None:
    """
    頂点の値を何回か伝えた, 全ての回の値も, 頂点を先頭に移して残すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir, roads = learned(tmp_path, {
        "伝わり方": {"formula": "h", "table": "nodes"}
    }, loops={"伝える": {"steps": 3, "state": {"h": {
        "start": "見込み", "next": "0.5 * (h + sum_at(h[src] * 道, dst, h))"
    }}}})
    models, reasons = left(run_dir)
    assert not reasons
    model = models["伝わり方"]
    assert model.spec["formula"] == "einsum('ab->ba', h)"
    assert model.spec["outputs"]["value"] == {
        "shape": [2, 4], "dtype": "float32", "table": "nodes"
    }
    count = len(roads["道"])
    with torch.no_grad():
        once, *alone = (model(**{
            key: roads[key][index] for key in model.spec["inputs"]
        }) for index in (
            torch.arange(count), *torch.arange(count).split(1)
        ))
    assert once.shape == (len(roads["答え"][torch.arange(count)]), 4)
    assert torch.allclose(once, torch.cat(alone), atol=1e-5)


@pytest.mark.parametrize("use, written", [
    ({"formula": "見込み"}, None),
    ({"formula": "見込み", "table": "nodes"}, {"names": NAMES}),
    ({"formula": "見込み", "table": "nodes"}, {
        "names": NAMES, "tables": {
            name: item for name, item in TABLES.items() if name != "道"
        }
    })
])
def test_unwritten_tables_leave_a_reason(
    tmp_path: Path, use: dict, written: Optional[dict]
) -> None:
    """
    答えか使うデータが何の表の行かを書いていなければ, 今までどおり理由を残すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    use: dict
        使う値
    written: Optional[dict]
        config の data (None なら, 全ての名前の表を書いたもの)

    Returns
    ----------
    None
    """
    run_dir, _ = learned(tmp_path, {"道のり": use}, written)
    models, reasons = left(run_dir)
    assert not models
    assert "1 件ごとに行の数が違うデータ" in reasons["道のり"]


def test_wrong_table_name_is_told() -> None:
    """
    使う値の table に表の名前でないものを書くと, 学習の前に伝えることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    errors = definition_errors(
        {**ROADS, "uses": {"道のり": {
            "formula": "見込み", "table": ["nodes", "edges"]
        }}}, {"L": network({"x": 2}, 1)}, road_splits()
    )
    assert len(errors) == 1 and "使う値「道のり」の table には" in errors[0]
