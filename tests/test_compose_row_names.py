"""
学習の後に使う値の表に, 測った分割の全ての行と, 行の名前 (頂点や辺の名前など) が
並ぶことを確かめるテスト
"""

import csv
from pathlib import Path

import pytest
import torch
from torch import nn

from ml_found.compose import definition_errors

from test_compose import evaluation, learn
from test_compose_uses import GUESS, road_splits, sample, use_names_in


def lines_of(run_dir: Path, name: str) -> tuple[list[str], list[list[str]]]:
    """
    実験に残した CSV の表を, 文字のまま読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        見本の名前

    Returns
    ----------
    found: tuple[list[str], list[list[str]]]
        列の見出しと, 行
    """
    path = sample(run_dir, name)[1]
    with open(path, encoding="utf-8-sig", newline="") as file:
        head, *rows = csv.reader(file)
    found = head, rows

    return found


def logs_of(run_dir: Path) -> str:
    """
    実験のログを読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    text: str
        ログの全て
    """
    text = "".join(path.read_text(encoding="utf-8")
                   for path in run_dir.rglob("*.log"))

    return text


def road_names(tensors: dict) -> dict:
    """
    道の網のデータの, 頂点と辺と網の名前を作る関数

    Parameters
    ----------
    tensors: dict
        分割の名前から, 網を 1 件とするデータ

    Returns
    ----------
    names: dict
        分割の名前から, 名前の種類ごとの, 列の見出しと名前の並び
    """
    names: dict = {}
    for split, data in tensors.items():
        nodes: dict = {"網の名前": [], "交差点の名前": []}
        edges: dict = {"始点の名前": [], "終点の名前": []}
        sizes = [len(item) for item in data["答え"].values]
        for town, size in enumerate(sizes):
            nodes["網の名前"] += [f"{split} {town}"] * size
            nodes["交差点の名前"] += [f"{town}-{spot}" for spot in range(size)]
            for title, end in zip(edges, ("src", "dst")):
                edges[title] += [f"{town}-{spot}" for spot
                                 in data[end].values[town].tolist()]
        names[split] = {
            "頂点": nodes, "辺": edges,
            "網": {"網の名前": [f"{split} {town}"
                             for town in range(len(sizes))]}
        }

    return names


@pytest.mark.parametrize("limit, count", [(1_000_000, 450), (1800, 300)])
def test_every_row_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, count: int
) -> None:
    """
    分割したデータの表に, 200 件を超えても全ての行を残すことと, 数の上限を超える
    ときは切って, 切ったことを説明に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする
    limit: int
        1 つの表に残すマスの数の上限 (値の 3 列と, 番号と名前の 3 列分)
    count: int
        残る行の数

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.uses.NUMBERS", limit)
    draw = torch.Generator().manual_seed(0)
    tensors = {split: {"x": torch.rand(size, 2, generator=draw)}
               for split, size in (("train", 20), ("valid", 20),
                                   ("test", 450))}
    names = {split: {"店": {"店の名前": [
        f"{split} の {number} 番の店" for number in range(len(data["x"]))
    ]}} for split, data in tensors.items()}
    composer, run_dir = learn(tmp_path, {
        "models": {"L": {}}, "terms": {"差": {"formula": "mean(L(x)^2)"}},
        "uses": {"予想": {"formula": "L(x)[:, 0]", "beside": ["x"],
                        "rows": "店"}}
    }, {"L": nn.Linear(2, 1)}, tensors=tensors, epochs=1, row_names=names)
    head, rows = lines_of(run_dir, "use_1")
    assert head == ["件", "店の名前", "x 1", "x 2", "予想"]
    assert [row[1] for row in rows] == names["test"]["店"]["店の名前"][:count]
    with torch.no_grad():
        wanted = composer.model.cpu().networks["L"](tensors["test"]["x"])
    assert [float(row[-1]) for row in rows] == pytest.approx(
        wanted[:count, 0].tolist(), rel=1e-4, abs=1e-5
    )
    item = sample(run_dir, "use_1")[0]
    caption = item["caption"]
    assert f"1〜{count} 件目" in caption
    assert item.get("partial", False) == (count < 450)
    assert ("全部で 450 件あるうちの、始めの件だけです。" in caption) == (
        count < 450
    )


@pytest.mark.parametrize("limit", [10_000, 3])
def test_graph_rows_have_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    """
    何枚ものグラフの頂点ごと, 辺ごと, グラフごとの表に, 測った分割の名前が行と
    ずれずに並ぶことを確かめる関数. 始めの何枚かで切っても, 残した行に合う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする
    limit: int
        1 件が何行かになる値を残す件の数の上限

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.figures.GROUPS", limit)
    tensors = road_splits()
    names = road_names(tensors)
    definition = {**GUESS, "uses": {
        "交差点": {"formula": "L(stack(出発点, dim=1))[:, 0]", "rows": "頂点",
                 "beside": ["答え"]},
        "通る道": {"formula": "答え[src] + 道", "rows": "辺",
                "beside": ["src", "dst"]},
        "平均": {"formula": "sum_at(答え, 所属, 大きさ) / 大きさ", "rows": "網",
               "beside": []}
    }}
    _, run_dir = learn(tmp_path, definition, {"L": nn.Linear(1, 1)},
                       tensors=tensors, epochs=1, row_names=names)
    data, named = tensors["test"], names["test"]
    towns = min(limit, 7)
    wanted = [
        [str(town + 1), str(spot), f"test {town}", f"{town}-{spot}"]
        for town, item in enumerate(data["答え"].values[:towns])
        for spot in range(len(item))
    ]
    head, rows = lines_of(run_dir, "use_1")
    assert head[2:4] == ["網の名前", "交差点の名前"]
    assert [row[:4] for row in rows] == wanted

    # 辺の両端の番号と, その頂点の名前が合う
    head, rows = lines_of(run_dir, "use_2")
    assert head[2:6] == ["始点の名前", "終点の名前", "src", "dst"]
    assert len(rows) == sum(map(len, data["道"].values[:towns]))
    for row in rows:
        town = int(row[0]) - 1
        assert row[2:4] == [f"{town}-{int(float(end))}" for end in row[4:6]]
    head, rows = lines_of(run_dir, "use_3")
    assert head == ["件", "網の名前", "平均"]
    assert [row[1] for row in rows] == named["網"]["網の名前"]
    assert "並べられません" not in logs_of(run_dir)
    caption = sample(run_dir, "use_1")[0]["caption"]
    assert ("全部で 7 件あるうちの、始めの件だけ" in caption) == (limit < 7)


def test_graph_figures_are_named_points(tmp_path: Path) -> None:
    """
    頂点や辺ごとの値の図は, 番号の隣どうしがつながっているとは限らないので, 線で
    結ばずに点で描くと記録し, 説明に表と同じ網の名前を書くことを確かめる関数. 1
    行の意味を書いていない値の図は, 今までどおり線で結ぶ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = road_splits()
    names = road_names(tensors)
    towns = [f"test {town}" for town in range(7)]
    for split, data in tensors.items():
        # 学習のコードが渡す辺の名前は, 始めの列が網の名前
        names[split]["辺"] = {"網の名前": [
            f"{split} {town}" for town, item in enumerate(data["道"].values)
            for _ in range(len(item))
        ], **names[split]["辺"]}
    definition = {**GUESS, "uses": {
        "交差点": {"formula": "L(stack(出発点, dim=1))[:, 0]", "rows": "頂点",
                 "beside": ["答え"]},
        "通る道": {"formula": "答え[src] + 道", "rows": "辺", "beside": []},
        "揺れ": {"formula": "答え + noise(答え)", "beside": []}
    }}
    _, run_dir = learn(tmp_path, definition, {"L": nn.Linear(1, 1)},
                       tensors=tensors, epochs=1, row_names=names)
    assert "use_1_4" in use_names_in(run_dir)
    for index in range(4):
        spots, roads, plain = (evaluation(run_dir, f"use_{use}_{index + 1}")
                               for use in (1, 2, 3))
        place = f"テスト用の {index + 1} 件目「{towns[index]}」)"
        assert spots["description"].endswith(place)
        assert roads["description"].endswith(place)
        assert (spots["draw"], roads["draw"]) == ("points", "points")
        assert "「" not in plain["description"] and "draw" not in plain

        # 図の値は, 表の同じ名前の行の値
        head, rows = lines_of(run_dir, "use_1")
        wanted = [float(row[-1]) for row in rows if row[2] == towns[index]]
        assert [row["交差点"] for row in spots["rows"]] == pytest.approx(
            wanted, rel=1e-4, abs=1e-5
        )


def test_figures_without_item_names(tmp_path: Path) -> None:
    """
    名前の始めの列が 1 件の中でそろわなければ (辺の始点の名前など), 件の名前とし
    て書かないことと, 名前が合わなくても点で描くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = road_splits()
    names = road_names(tensors)
    names["test"]["頂点"] = {"網の名前": ["1 つだけ"]}
    definition = {**GUESS, "uses": {
        "通る道": {"formula": "答え[src] + 道", "rows": "辺", "beside": []},
        "交差点": {"formula": "答え", "rows": "頂点", "beside": []}
    }}
    _, run_dir = learn(tmp_path, definition, {"L": nn.Linear(1, 1)},
                       tensors=tensors, epochs=1, row_names=names)
    for name in ("use_1_1", "use_2_1"):
        found = evaluation(run_dir, name)
        assert found["description"].endswith("(テスト用の 1 件目)")
        assert found["draw"] == "points"


def test_figure_of_one_graph_is_points(tmp_path: Path) -> None:
    """
    1 枚のグラフで求めた頂点ごとの値も点で描き, 工場の名前のように求める値に付け
    た名前だけの図と, 名前の無い値の図は, 今までどおり線で結ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spots = [f"交差点 {number}" for number in range(20)]
    first, second = torch.arange(19), torch.arange(1, 20)
    named = {"shape": [20], "low": 0, "high": 30}
    _, run_dir = learn(tmp_path, {
        "unknowns": {"時間": named, "量": {**named, "rows": spots}},
        "terms": {"差": {"formula": "mean((時間[終] - 時間[始] - 道)^2) + "
                                   "mean((量 - 3)^2)"}},
        "uses": {"着く時間": {"formula": "時間", "rows": "頂点"},
                 "倍の時間": {"formula": "2 * 時間"}, "作る量": {"formula": "量"}}
    }, given={"始": first, "終": second, "道": torch.ones(19)}, epochs=1,
        row_names={"頂点": {"頂点の名前": spots}})
    assert evaluation(run_dir, "use_1")["draw"] == "points"
    assert "draw" not in evaluation(run_dir, "use_2")
    assert "draw" not in evaluation(run_dir, "use_3")


def test_solved_rows_have_names(tmp_path: Path) -> None:
    """
    毎回渡す 1 枚のグラフで求めた, 頂点ごとと辺ごとの値の横に名前が並び, 名前の
    数が行と合わないときは, 値だけの表とログの文を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spots = ["駅", "市場", "港", "学校", "公園"]
    first, second = torch.tensor([0, 0, 1, 3]), torch.tensor([1, 2, 3, 4])
    names = {
        "頂点": {"番号": spots},
        "辺": {"始点の名前": [spots[index] for index in first.tolist()],
              "終点の名前": [spots[index] for index in second.tolist()]}
    }
    _, run_dir = learn(tmp_path, {
        "unknowns": {"時間": {"shape": [5], "low": 0, "high": 10}},
        "terms": {"差": {"formula": "mean((時間[終] - 時間[始] - 道)^2)"}},
        "uses": {
            "着く時間": {"formula": "時間", "rows": "頂点"},
            "道の時間": {"formula": "abs(時間[終] - 時間[始])", "rows": "辺",
                     "beside": ["道"]},
            "違う種類": {"formula": "時間", "rows": "辺"},
            "無い種類": {"formula": "時間", "rows": "町"}
        }
    }, given={"始": first, "終": second, "道": torch.ones(4)}, epochs=1,
        row_names=names)
    head, rows = lines_of(run_dir, "use_1")
    # 上からの番号の列と同じ見出しの名前は, 言葉を足して見分ける
    assert [row[1] for row in rows] == spots and len(set(head)) == 3
    head, rows = lines_of(run_dir, "use_2")
    assert head == ["件", "始点の名前", "終点の名前", "道", "道の時間"]
    assert [row[1:3] for row in rows] == [
        ["駅", "市場"], ["駅", "港"], ["市場", "学校"], ["学校", "公園"]
    ]
    for name in ("use_3", "use_4"):
        head, rows = lines_of(run_dir, name)
        assert len(head) == 2 and len(rows) == 5
    text = logs_of(run_dir)
    assert "「辺」の名前を並べられませんでした。名前は 4 個ですが、値は 5 行" in text
    assert "「町」の名前を並べられませんでした。この種類の名前が、学習に渡され" in text


def test_names_written_in_config_are_told() -> None:
    """
    使う値の rows に名前の並びを書くと, 学習の前に書き方を伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    errors = definition_errors({
        "unknowns": {"時間": {"shape": [2]}},
        "terms": {"差": {"formula": "mean(時間^2)"}},
        "uses": {"着く時間": {"formula": "時間", "rows": ["駅", "市場"]}}
    })
    assert len(errors) == 1 and "行の名前の種類を 1 つだけ書いて" in errors[0]
