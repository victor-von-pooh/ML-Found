"""
1 件の値が範囲全体の図になる使う値で, 範囲を分けた点を並べる長い式の代わりに, 書き
換える前の式と, 図の軸の座標の名前と範囲を, 見本と書き出す定義に残すことのテスト
"""
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from ml_found.compose.spread import axes_of, check_axes, moves_text
from ml_found.compose.uses import FormulaError, read_used
from ml_found.experiment.results import load_evaluations, load_samples
from ml_modelcontrol import load_spec
from test_compose import learn
from test_compose_portable import left, network
from test_compose_uses import use_names_in


def spots(count: int, before: int, after: int, first: str = "x") -> str:
    """
    1 件ごとに範囲の点を並べた, 座標 1 つの列の式を作る関数

    Parameters
    ----------
    count: int
        点の数
    before: int
        前の軸の点の数の積
    after: int
        後ろの軸の点の数の積
    first: str = "x"
        件の数だけ並ぶデータの名前

    Returns
    ----------
    text: str
        式
    """
    text = (f"reshape(reshape({first}[:, 0] * 0, -1, 1, 1, 1) + reshape("
            f"linspace(0, 2, {count}), 1, 1, {count}, 1) * ones(1, {before}, "
            f"1, {after}), -1, 1)")

    return text


def spread(model: str, counts: list[int]) -> str:
    """
    データ x と, 範囲を分けた点の座標をモデルに渡して並べる式を作る関数

    Parameters
    ----------
    model: str
        モデルの名前
    counts: list[int]
        軸ごとの点の数

    Returns
    ----------
    text: str
        式
    """
    total = int(torch.tensor(counts).prod())
    places = [spots(count, int(torch.tensor(counts[:index]).prod()),
                    int(torch.tensor(counts[index + 1:]).prod()))
              for index, count in enumerate(counts)]
    row = (f"reshape(reshape(x, -1, 1, 3) * ones(1, {total}, 1), -1, 3)")
    text = (f"reshape({model}(cat({', '.join([row, *places])}, dim=1)), -1, "
            f"{', '.join(map(str, counts))})")

    return text


def axes(names: str, counts: list[int]) -> list[dict]:
    """
    図の軸の設定を作る関数

    Parameters
    ----------
    names: str
        座標の名前 (1 文字ずつ)
    counts: list[int]
        軸ごとの点の数

    Returns
    ----------
    rows: list[dict]
        軸ごとの設定
    """
    rows = [{"name": name, "low": 0, "high": 2, "count": count}
            for name, count in zip(names, counts)]

    return rows


def test_written_formula_and_axes_are_told(tmp_path: Path) -> None:
    """
    線の図, 絵, 断面の絵, 配列の説明と, 書き出す定義に, 書き換える前の式と図の軸を
    出し, 計算する値は変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"x": torch.rand(8, 3, generator=generator),
                       "y": torch.rand(8, 1, generator=generator)}
               for split in ("train", "valid", "test")}
    picture, solid = spread("u", [12, 10]), spread("w", [9, 10, 8])
    uses: dict[str, Any] = {
        "線": {"formula": spread("v", [20]), "written": "v(cat(x, t, dim=1))",
              "axes": axes("t", [20])},
        "図": {"formula": picture, "written": "u(cat(x, s, t, dim=1))",
              "axes": axes("st", [12, 10]), "beside": [
                  {"formula": f"2 * {picture}",
                   "written": "2 * u(cat(x, s, t, dim=1))"}]},
        "立体": {"formula": solid, "written": "w(cat(x, a, s, t, dim=1))",
               "axes": axes("ast", [9, 10, 8])}
    }
    composer, run_dir = learn(tmp_path, {
        "models": {"u": {}, "v": {}, "w": {}}, "terms": {"差": {"formula": (
            "mse(u(cat(x, y, y, dim=1)), y) + mse(v(cat(x, y, dim=1)), y) + "
            "mse(w(cat(x, y, y, y, dim=1)), y)"
        )}}, "uses": uses
    }, {"u": network({"x": 5}, 1), "v": network({"x": 4}, 1),
        "w": network({"x": 6}, 1)}, tensors=tensors, epochs=1)

    # 線の図は, 横軸が座標になる
    lines = [item for item in load_evaluations(run_dir)
             if item["name"].startswith("use_1_")]
    assert len(lines) == 4
    for item in lines:
        assert item["x"] == "t" and "線 = v(cat(x, t, dim=1))" in (
            item["description"]
        )
        found = [row["t"] for row in item["rows"]]
        assert found == pytest.approx(torch.linspace(0, 2, 20).tolist())

    # 絵と断面の絵と配列は, 説明に軸の座標と範囲を書く
    captions = {item["name"]: item["caption"]
                for item in load_samples(run_dir)}
    assert not any("linspace" in text for text in captions.values())
    for words in ("図 = u(cat(x, s, t, dim=1))",
                  "上から 2 * u(cat(x, s, t, dim=1))、図。",
                  "1 枚の中では、上から下へ s が 0 から 2 まで、左から右へ t が 0 "
                  "から 2 まで動きます。"):
        assert words in captions["use_2"]
    assert ("断面ごとに a が 0 から 2 まで、断面の上から下へ s が 0 から 2 まで、左"
            "から右へ t が 0 から 2 まで動きます。") in captions["use_3_picture"]
    assert ("2 番目の軸で a が 0 から 2 まで、3 番目の軸で s が 0 から 2 まで、4 番"
            "目の軸で t が 0 から 2 まで動きます。") in captions["use_3"]
    assert {"use_2", "use_3", "use_3_picture"} <= use_names_in(run_dir)

    # 書き出した定義は, 長い式で計算し, 書き換える前の式と軸も持つ
    models, reasons = left(run_dir)
    path = run_dir / "formulas" / "index.json"
    rows = json.loads(path.read_text("utf-8"))["formulas"]
    assert not reasons and [item["formula"] for item in rows] == [
        item["written"] for item in uses.values()
    ]
    spec = load_spec(run_dir / "formulas" / "2.yaml")
    assert "linspace" in spec["formula"] and spec["ui"] == {
        "formula": "u(cat(x, s, t, dim=1))", "axes": uses["図"]["axes"]
    }
    x, nets = torch.rand(3, 3), composer.model.networks.eval()
    with torch.no_grad():
        value = models["図"](x=x)
        one = nets["u"](torch.tensor([
            [*x[1].tolist(), 2 * 7 / 11, 2 * 4 / 9]
        ]))
    assert value.shape == (3, 12, 10)
    assert float(value[1, 7, 4]) == pytest.approx(float(one), abs=1e-5)


def test_plain_uses_stay_the_same(tmp_path: Path) -> None:
    """
    書き換えていない使う値の定義に, 使わない項目を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = {split: {"x": torch.rand(6, 3)} for split in ("train", "valid")}
    _, run_dir = learn(tmp_path, {
        "models": {"F": {}}, "terms": {"差": {"formula": "mean(F(x)^2)"}},
        "uses": {"答え": {"formula": "F(x)"}}
    }, {"F": network({"x": 3}, 1)}, tensors=tensors, epochs=1)
    assert "ui" not in load_spec(run_dir / "formulas" / "1.yaml")


@pytest.mark.parametrize("rows", [
    [], "x", [{"name": "x"}], [{"name": "x", "low": 0, "high": 0, "count": 3}],
    [{"name": "x", "low": 0, "high": 1, "count": 1}],
    [{"name": "x", "low": 0, "high": 1, "count": 3, "unit": "m"}]
])
def test_wrong_axes_are_told(rows: Any) -> None:
    """
    図の軸の書き方が違えば, 書き方を伝えることを確かめる関数

    Parameters
    ----------
    rows: Any
        axes に書いた値

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="座標の名前、範囲、点の数"):
        axes_of({"axes": rows})


def test_axes_must_fit_the_value() -> None:
    """
    図の軸の点の数が値の形と違えば止めることと, 向きの言葉を後ろの軸からそろえること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = axes_of({"axes": axes("st", [12, 10])})
    check_axes(found, [2, 12, 10])
    check_axes([], [])
    for shape in ([10, 12], [10], []):
        with pytest.raises(FormulaError, match="12 x 10"):
            check_axes(found, shape)
    assert moves_text(found[1:], ("上から下へ", "左から右へ")) == (
        "左から右へ t が 0 から 2 まで動きます。"
    )
    assert moves_text(found, ("左から右へ",)) == moves_text([], ("a",)) == ""


@pytest.mark.parametrize("item", [
    {"written": "x"}, {"formula": "x", "written": ""},
    {"formula": "x", "written": ["x"]}
])
def test_wrong_writing_is_told(item: dict) -> None:
    """
    式が無いか, 説明に出す式が文字でなければ止めることを確かめる関数

    Parameters
    ----------
    item: dict
        使う値の設定

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="書いてください"):
        read_used(item, ())
