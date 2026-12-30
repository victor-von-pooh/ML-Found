"""
学習の後に使う値のうち, 学習で正解とそのまま比べた値だけに, 比べた正解の名前を残す
ことのテスト
"""
from pathlib import Path
from typing import Iterable, Optional

import pytest
import torch
import yaml

from ml_found import load_evaluations
from ml_found.compose import Composer, Composition
from ml_found.compose.truths import compared_data
from ml_modelcontrol.formula.syntax import parse_formula
from test_compose import learn
from test_compose_flat import rows
from test_compose_photos import DATASET, write_notes
from test_compose_portable import network

# 式で使うモデル. H は固定したモデル
MODELS = {"F": {}, "G": {}, "H": {"frozen": True}}

# 渡すデータの名前
DATA = ("x", "y", "seen", "wave")

# 長さをそろえた正解の長さと, seen が正解 y の元の長さのときの組と, 印
LONGEST, OF_Y = 4, [("seen", "y")]
MASK = {"印": f"reshape(arange({LONGEST}), 1, -1) < reshape(seen, -1, 1)"}


def compared(
    use: str, terms: list[str], values: Optional[dict] = None,
    lengths: Iterable[tuple[str, str]] = (), **rest: dict
) -> dict:
    """
    使う値を, どの式がどのデータと比べているかを調べる関数

    Parameters
    ----------
    use: str
        使う値の式
    terms: list[str]
        小さくする式 (順に 1, 2 と名前を付ける)
    values: Optional[dict] = None
        途中の量
    lengths: Iterable[tuple[str, str]] = ()
        正解の元の長さのデータと, その正解の名前の組
    **rest: dict
        定義のほかの項目

    Returns
    ----------
    found: dict
        データの名前から, 比べている式の名前
    """
    composition = Composition({
        "models": MODELS, "values": values or {},
        "terms": {str(index): {"formula": text}
                  for index, text in enumerate(terms, 1)}, **rest
    })
    found = compared_data(composition, parse_formula(use, MODELS), DATA,
                          lengths)

    return found


@pytest.mark.parametrize("term", [
    "mse(F(x), y)", "mae(y, F(x))", "mean((F(x) - y)**2)",
    "norm(y - F(x)) / norm(y)", "sqrt(mean((F(x) - y)**2)) / 3",
    "mse(答え, y)", "mean(ずれ**2)"
])
def test_compared_values_are_found(term: str) -> None:
    """
    差の書き方, 途中の量に付けた名前, 差の向きに依らず, 比べた正解を見つける
    """
    values = {"答え": "F(x)", "ずれ": "答え - y"}
    assert compared("F(x)", [term], values) == {"y": "1"}
    assert compared("答え", [term], values) == {"y": "1"}


@pytest.mark.parametrize("term", [
    # 答えの側か正解の側に計算を足した差と, 印を掛けた差
    "mse(2 * F(x), y)", "mse(F(x), y / 10)", "mse(F(x), log(y))",
    "mean(seen * (F(x) - y)**2)", "mse(seen * F(x), seen * y)",
    # 正解の無い式と, 別のモデルの値, 学習しないモデルが作った正解との差
    "mean(F(x)**2)", "mse(G(x), y)", "mse(F(x), H(x))", "mse(F(x), G(x))"
])
def test_other_values_are_left_out(term: str) -> None:
    """
    正解と同じ単位の同じものと言えない値は, 比べた値とみなさない
    """
    assert compared("F(x)", [term]) == {}


def test_mask_made_from_lengths_is_still_compared() -> None:
    """
    正解の元の長さから作った印を掛けて, 埋めた所を除いた差は, 正解と比べた値とみな
    す. 元の長さと分かっていなければ, ほかの印と同じように除く
    """
    for term in ("mean(印 * (F(x) - y)**2)", "norm(印 * (F(x) - y)) / norm(y)"):
        assert compared("F(x)", [term], MASK, OF_Y) == {"y": "1"}
        assert compared("F(x)", [term], MASK, [("seen", "x")]) == {}
        assert compared("F(x)", [term], MASK) == {}


@pytest.mark.parametrize("weight", [
    # 別の列, 学ぶ重みと, それを元の長さから作った印に重ねたもの
    "wave", "(wave > 0)", "G(x)", "印 * wave", "印 * G(x)"
])
def test_other_weights_are_left_out(weight: str) -> None:
    """
    元の長さが分かっていても, ほかの印や重みも掛けた差で学習した値は, 比べた値とみ
    なさない
    """
    term = f"mean({weight} * (F(x) - y)**2)"
    assert compared("F(x)", [term], MASK, OF_Y) == {}


def test_first_comparison_is_told() -> None:
    """
    式がいくつもあれば, 正解と比べた式を選ぶ. 小さくする式に無ければ, 確認の値から
    探す
    """
    residual, gap = "mean((F(x) - 0.5 * x)**2)", "mse(F(x), y)"
    assert compared("F(x)", [residual, gap, gap]) == {"y": "2"}
    assert compared("F(x)", [residual], measures={
        "誤差": {"formula": "norm(F(x) - y) / norm(y)"}
    }) == {"y": "誤差"}
    assert compared("2 * F(x)", [gap]) == {}


def test_real_and_imaginary_parts_are_joined() -> None:
    """
    複素数の正解を, 実部と虚部に分けて比べてからつないだ値は, 両方をそのままの順に
    比べたときだけ, 比べた値とみなす
    """
    values = {"re": "F(x)[:, 0]", "im": "F(x)[:, 1]", "実部": "real(wave)"}
    real, imag = "mse(re, 実部)", "mse(im, imag(wave))"
    assert compared("complex(re, im)", [real, imag], values) == {"wave": "1"}
    for terms in ([real], [imag], [real, "mse(im, real(wave))"]):
        assert compared("complex(re, im)", terms, values) == {}
    assert compared("complex(im, re)", [real, imag], values) == {}
    assert compared("re", [real, imag], values) == {}


def test_truth_is_left_in_definition(tmp_path: Path) -> None:
    """
    定義の ui に比べた正解を残す. データセットの正解でないデータと比べた値には残さ
    ない
    """
    data = {key: value for key, value in rows().items() if key in ("x", "y")}
    data["z"] = data["y"] + 1
    definition = {
        "models": {"F": {}, "G": {}},
        "terms": {"差": {"formula": "mse(F(x), y)"},
                  "別の差": {"formula": "mse(G(x), z)"}},
        "uses": {"答え": {"formula": "F(x)"}, "別": {"formula": "G(x)"},
                 "倍": {"formula": "2 * F(x)"}}
    }
    _, run_dir = learn(
        tmp_path, definition, {name: network({"x": 3}, 2) for name in "FG"},
        tensors={"train": data, "valid": data}, epochs=1,
        written={"names": {"x": "x", "y": "target", "z": "z"}}
    )
    told = [yaml.safe_load(path.read_text("utf-8")).get("ui")
            for path in sorted((run_dir / "formulas").glob("*.yaml"))]
    assert told == [{"truth": {"data": "y", "compared": "差"}}, None, None]


def test_number_keeps_its_place(tmp_path: Path) -> None:
    """
    1 件に 1 つの数と比べた値には, 正解の列でなくても, 推論の側が列を探せるデータの
    中の名前も残す. 比べた数が前後の何行かの列なら残さない
    """
    data = {key: value for key, value in rows().items() if key in ("x", "y")}
    data = {"x": data["x"], "y": data["y"][:, :1], "z": data["y"][:, 1:]}
    definition = {
        "models": {"F": {}, "G": {}},
        "terms": {"差": {"formula": "mse(F(x), y)"},
                  "別の差": {"formula": "mse(G(x), z)"}},
        "uses": {"答え": {"formula": "F(x)"}, "別": {"formula": "G(x)"}}
    }
    _, run_dir = learn(
        tmp_path, definition, {name: network({"x": 3}, 1) for name in "FG"},
        tensors={"train": data, "valid": data}, epochs=1,
        written={"names": {"x": "x", "y": "columns.高さ", "z": ["次の高さ"]}}
    )
    told = [yaml.safe_load(path.read_text("utf-8")).get("ui")
            for path in sorted((run_dir / "formulas").glob("*.yaml"))]
    assert told == [{"truth": {
        "data": "y", "compared": "差", "source": "columns.高さ"
    }}, None]


@pytest.mark.parametrize(("kind", "told"), [
    ("array", {"paired_truth": {"data": "z", "compared": "別の差",
                                "source": "pressure"}}),
    ("image", None), (None, None)
])
def test_paired_arrays_are_left_apart(
    tmp_path: Path, kind: Optional[str], told: Optional[dict]
) -> None:
    """
    件と組にした数値の配列と比べた値には, データセットの正解と別の項目を残す. 写真
    と比べた値と, データセットの説明の無い学習には残さない. 正解と組の配列の両方と
    比べた値では, 正解だけを残す
    """
    data = {key: value for key, value in rows().items() if key in ("x", "y")}
    data["z"] = data["y"] + 1
    written = {"names": {"x": "x", "y": "target", "z": "pressure"}}
    if kind is not None:
        written["dataset"] = DATASET
        write_notes(tmp_path, {"materials": [
            {"name": "x", "kind": "pointcloud"},
            {"name": "pressure", "kind": kind},
        ]}, None)
    _, run_dir = learn(tmp_path, {
        "models": {name: {} for name in "FGH"},
        "terms": {"差": {"formula": "mse(F(x), y)"},
                  "別の差": {"formula": "mse(G(x), z)"},
                  "組との差": {"formula": "mse(H(x), z)"},
                  "正解との差": {"formula": "mse(H(x), y)"}},
        "uses": {"答え": {"formula": "F(x)"}, "別": {"formula": "G(x)"},
                 "両方の答え": {"formula": "H(x)"}}
    }, {name: network({"x": 3}, 2) for name in "FGH"},
        tensors={"train": data, "valid": data}, epochs=1, written=written)
    found = [yaml.safe_load(path.read_text("utf-8")).get("ui")
             for path in sorted((run_dir / "formulas").glob("*.yaml"))]
    assert found[:2] == [{"truth": {"data": "y", "compared": "差"}}, told]
    assert found[2] == {"truth": {"data": "y", "compared": "正解との差"}}


def fitted_notes(column: Optional[str]) -> dict:
    """
    正解の長さをそろえたデータセットの説明を作る関数

    Parameters
    ----------
    column: Optional[str]
        元の長さの列の名前 (None なら, 長さをそろえた記録の無い説明)

    Returns
    ----------
    notes: dict
        dataset.yaml の中身
    """
    side = {"shape": [LONGEST]}
    if column is not None:
        side["fitted"] = {"axis": 0, "length": LONGEST, "column": column}
    notes = {"kind": "array", "arrays": {"input": {}, "target": side},
             "materials": [{"name": "x", "kind": "array"},
                           {"name": "columns", "kind": "table"}]}

    return notes


def padded_rows(seed: int) -> dict:
    """
    長さの違う正解の後ろを 0 で埋めたデータを作る関数

    Parameters
    ----------
    seed: int
        乱数の種

    Returns
    ----------
    data: dict
        x は受け取る値, y は埋めた正解, length は元の長さ, other は 0 と 1 の列
    """
    generator = torch.Generator().manual_seed(seed)
    draw = torch.randn(12, 3 + LONGEST, generator=generator)
    length = 1 + torch.arange(12).reshape(-1, 1) % LONGEST
    data = {"x": draw[:, :3], "length": length.float(),
            "y": (5 + draw[:, 3:]) * (torch.arange(LONGEST) < length),
            "other": (draw[:, :1] > 0).float()}

    return data


def learn_padded(
    folder: Path, notes: Optional[dict], weight: str
) -> tuple[Composer, Path]:
    """
    印や重みを掛けた差で, 埋めた正解を学習する関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    notes: Optional[dict]
        データセットの説明 (None なら, データセットの場所を config に書かない)
    weight: str
        差に掛ける値

    Returns
    ----------
    result: tuple[Composer, Path]
        学習を終えた Composer と, 実験のディレクトリ
    """
    written = {"names": {"x": "x", "y": "target", "length": "columns.length",
                         "other": "columns.other"}}
    if notes is not None:
        written["dataset"] = DATASET
        write_notes(folder, notes, None)
    result = learn(folder, {
        "models": {"F": {}},
        "values": {"印": f"reshape(arange({LONGEST}), 1, -1) < length"},
        "terms": {"差": {"formula": f"mean({weight} * (F(x) - y)**2)"}},
        "measures": {"ずれ": {
            "formula": f"norm({weight} * (F(x) - y)) / norm({weight} * y)"
        }},
        "uses": {"答え": {"formula": "F(x)"}}
    }, {"F": network({"x": 3}, LONGEST)}, tensors={
        split: padded_rows(seed)
        for seed, split in enumerate(("train", "valid", "test"))
    }, epochs=2, written=written)

    return result


@pytest.mark.parametrize(("column", "weight", "told"), [
    ("length", "印", True), ("length", "1", True), (None, "1", True),
    # 長さをそろえた記録が無いか, 別の列を指すデータセットと, ほかの列を掛けた差
    (None, "印", False), ("other", "印", False), ("length", "other", False)
])
def test_lengths_are_read_from_dataset(
    tmp_path: Path, column: Optional[str], weight: str, told: bool
) -> None:
    """
    正解の元の長さの列は, データセットの説明から見分ける
    """
    _, run_dir = learn_padded(tmp_path, fitted_notes(column), weight)
    [path] = (run_dir / "formulas").glob("*.yaml")
    assert yaml.safe_load(path.read_text("utf-8")).get("ui") == (
        {"truth": {"data": "y", "compared": "差"}} if told else None
    )


def test_results_stay_without_fitted_lengths(tmp_path: Path) -> None:
    """
    長さをそろえた記録があっても無くても, 学習の結果と残す定義は変わらない. 違うの
    は, 比べた正解の名前を残すことだけ
    """
    kept = []
    for index, notes in enumerate((None, fitted_notes(None),
                                   fitted_notes("length"))):
        _, run_dir = learn_padded(tmp_path / str(index), notes, "印")
        [path] = (run_dir / "formulas").glob("*.yaml")
        spec = yaml.safe_load(path.read_text("utf-8"))
        kept.append((spec.pop("ui", None), spec, *(
            measured(run_dir, name) for name in ("terms", "measures")
        )))
    assert [item[0] for item in kept] == [
        None, None, {"truth": {"data": "y", "compared": "差"}}
    ]
    assert kept[0][1:] == kept[1][1:] == kept[2][1:]


def measured(run_dir: Path, name: str) -> list[dict]:
    """
    学習の後に測った値の表を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        表の名前 (terms は小さくする式, measures は確認の値)

    Returns
    ----------
    rows: list[dict]
        表の行
    """
    [rows] = [item["rows"] for item in load_evaluations(run_dir)
              if item["name"] == name]

    return rows


def test_measured_part_is_the_original_length(tmp_path: Path) -> None:
    """
    印を掛けて測った値は, 件ごとに元の長さだけを取り出して計算した値と同じ
    """
    composer, run_dir = learn_padded(tmp_path, fitted_notes("length"), "印")
    data, gaps, sizes = padded_rows(2), 0.0, 0.0
    with torch.no_grad():
        answers = composer.model.networks["F"](data["x"])
    for answer, right, length in zip(answers, data["y"], data["length"]):
        count = int(length)
        gaps += float(((answer[:count] - right[:count]) ** 2).sum())
        sizes += float((right[:count] ** 2).sum())
    assert measured(run_dir, "measures")[0]["ずれ"] == pytest.approx(
        (gaps / sizes) ** 0.5, rel=1e-4
    )
