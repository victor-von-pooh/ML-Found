"""
学習の後に使う値のうち, 学習で正解とそのまま比べた値だけに, 比べた正解の名前を残す
ことのテスト
"""
from pathlib import Path
from typing import Optional

import pytest
import yaml

from ml_found.compose import Composition
from ml_found.compose.truths import compared_data
from ml_modelcontrol.formula.syntax import parse_formula
from test_compose import learn
from test_compose_flat import rows
from test_compose_portable import network

# 式で使うモデル. H は固定したモデル
MODELS = {"F": {}, "G": {}, "H": {"frozen": True}}

# 渡すデータの名前
DATA = ("x", "y", "seen", "wave")


def compared(
    use: str, terms: list[str], values: Optional[dict] = None, **rest: dict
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
    found = compared_data(composition, parse_formula(use, MODELS), DATA)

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
