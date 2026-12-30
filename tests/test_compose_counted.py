"""
cross entropy で数える所 (番号が -100 でない所) の無い件が混ざっても学習が止まらない
こと, 学習か検証の全体に数える所が無ければ学習の前に止まること, テストだけなら検証の
値で学習を終えることを確認するテスト
"""
from pathlib import Path

import pytest
import torch
from torch import nn

from ml_found.compose import Composition, definition_errors
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from test_compose import evaluation, learn

# 1 件に付ける番号の数と, 種類の数
PLACES, KINDS = 6, 3

DEFINITION = {
    "models": {"f": {}},
    "values": {
        "scores": "f(x)", "kept": "y >= 0", "guess": "argmax(scores, dim=2)"
    },
    "terms": {"差": {"formula": "ce(scores, y)"}},
    "measures": {
        "当たった割合": {"formula": "sum(kept * (guess == y)) / sum(kept)"},
        "数えた所の差": {"formula": "ce(scores, y)", "better": "lower"}
    }
}


def tensors_of(rows: int, blank: int, seed: int = 0) -> dict:
    """
    始めの何件かに番号の付いていないデータを作る関数

    Parameters
    ----------
    rows: int
        件の数
    blank: int
        始めから数えて, 番号の付いていない件の数
    seed: int = 0
        乱数の種

    Returns
    ----------
    tensors: dict
        場所ごとの 2 つの値 x と, 種類の番号 y (付いていない所は -100)
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, PLACES, 2, generator=generator)
    y = (x[..., 0] > 0).long() + (x[..., 1] > 0)

    # 番号の付いている件にも, 1 か所だけ数えない所を入れる
    y[:, 0] = -100
    y[:blank] = -100

    return {"x": x, "y": y}


def model_of() -> nn.Module:
    """
    場所ごとに種類の点数を出すモデルを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    model: nn.Module
        モデル
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, KINDS))

    return model


@pytest.mark.parametrize("size", [1, 2, 7])
def test_blank_rows_do_not_stop_training(tmp_path: Path, size: int) -> None:
    """
    1 回に渡す件が全て数えない所でも学習が進み, 測る式は, 数える所だけを全件で計算
    した値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    tensors = {split: tensors_of(rows, rows // 3, seed) for seed, (
        split, rows
    ) in enumerate({"train": 60, "valid": 15, "test": 15}.items())}
    composer, run_dir = learn(tmp_path, DEFINITION, {"f": model_of()},
                              tensors=tensors, epochs=8, rate=0.02,
                              batch_size=size)
    with torch.no_grad():
        x, y = tensors["test"]["x"], tensors["test"]["y"]
        scores = composer.model.eval().networks["f"](x)
    kept = y >= 0
    row = evaluation(run_dir, "measures")["rows"][0]
    right = (scores.argmax(2) == y)[kept].double().mean()
    assert row["当たった割合"] == pytest.approx(float(right), rel=1e-5)
    assert row["当たった割合"] > 0.8
    assert row["数えた所の差"] == pytest.approx(
        float(nn.CrossEntropyLoss()(scores[kept], y[kept])), rel=1e-4
    )


def test_values_do_not_depend_on_batch_size() -> None:
    """
    数える所の無い回は, 全件で測る式の平均に入らず, 値は 1 度に計算したときと同じこ
    とを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = {"test": tensors_of(20, 9)}
    composition = Composition(DEFINITION)
    joint = joint_of(composition, {"f": model_of()}, 0)
    found = [
        totals_of(composition, joint, loaders_of(
            composition, {**tensors, "train": tensors["test"]}, size
        )["test"], "test", torch.device("cpu"))["values"]
        for size in (1, 3, 20)
    ]
    for values in found:
        for name in DEFINITION["measures"]:
            assert values[name] == pytest.approx(found[-1][name], rel=1e-5)


def test_blank_rows_lower_every_loss_by_the_same_share() -> None:
    """
    回ごとに平均する式の値は, 数える所の無い回の分だけ小さくなる. その割合がモデルに
    よらず同じで, 良い時点を選ぶ順が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    whole = tensors_of(20, 9)
    counted = {name: value[9:] for name, value in whole.items()}
    composition, model = Composition(DEFINITION), model_of()
    joint = joint_of(composition, {"f": model}, 0)
    for seed in range(4):
        torch.manual_seed(seed)
        nn.init.normal_(model[0].weight)
        lowered, wanted = (
            totals_of(composition, joint, loaders_of(
                composition, {"train": values, "valid": values}, 1
            )["valid"], "valid", torch.device("cpu"))["values"]["差"]
            for values in (whole, counted)
        )
        assert lowered == pytest.approx(wanted * 11 / 20, rel=1e-6)


@pytest.mark.parametrize("split, place", [
    ("train", "学習"), ("valid", "検証")
])
@pytest.mark.parametrize("formula", ["ce(scores, y)", "2 * loss + 1"])
def test_split_without_counted_places_is_told(
    split: str, place: str, formula: str
) -> None:
    """
    分割の全体に数える所が無ければ, 学習の前に理由と次にすることを伝えることを確か
    める関数

    Parameters
    ----------
    split: str
        番号の付いていない分割
    place: str
        文の中での呼び方
    formula: str
        小さくする式 (途中の量の中の ce も調べる)

    Returns
    ----------
    None
    """
    definition = {
        **DEFINITION, "terms": {"差": {"formula": formula}},
        "values": {**DEFINITION["values"], "loss": "ce(scores, y)"}
    }
    tensors = {name: tensors_of(12, 12 if name == split else 4)
               for name in ("train", "valid", "test")}
    [error] = definition_errors(definition, {"f": model_of()}, tensors,
                                cfg={"data": {"batch_size": 4}})
    assert error == (
        f"「差」の式の ce で数える所が、{place}のデータに 1 つもありません (番"
        "号が -100 の所は数えません)。番号の「y」が全て -100 なので、正解を付け"
        f"た件を{place}のデータに入れてください。"
    ) + (split == "valid") * (
        "データの分け方 (割合か乱数の種) を変えると入ることもあります。"
    )


@pytest.mark.parametrize("rows, size", [(12, 4), (2, 1)])
def test_blank_test_split_is_left_out(
    tmp_path: Path, rows: int, size: int
) -> None:
    """
    テストの正解だけが全て数えない所なら, 止めずに学習し, 検証の値を結果に出して理由
    を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rows: int
        検証とテストの件の数
    size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    tensors = {"train": tensors_of(40, 8), "valid": tensors_of(rows, 1, 1),
               "test": tensors_of(rows, rows, 2)}
    note = (
        "テストのデータには「差」の式の ce で数える所が 1 つも無いので、テストの"
        "値は出しません (番号が -100 の所は数えません)。番号の「y」が、テストの"
        "データでは全て -100 です。結果には、検証のデータの値を出します。"
    )
    with pytest.warns(UserWarning, match="テストの値は出しません") as told:
        composer, run_dir = learn(
            tmp_path, DEFINITION, {"f": model_of()}, tensors=tensors,
            epochs=3, rate=0.02, batch_size=size
        )
    assert note in [str(item.message) for item in told]
    found = evaluation(run_dir, "measures")
    assert found["split"] == "valid" and note in found["description"]
    with torch.no_grad():
        guess = composer.model.eval().networks["f"](
            tensors["valid"]["x"]
        ).argmax(2)
    kept = tensors["valid"]["y"] >= 0
    assert found["rows"][0]["当たった割合"] == pytest.approx(
        float((guess == tensors["valid"]["y"])[kept].double().mean()),
        rel=1e-5
    )


def test_blank_test_split_without_valid_is_told() -> None:
    """
    検証のデータが無く, テストの正解が全て数えない所なら, 検証のデータを足すように伝
    えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = {"train": tensors_of(12, 4), "test": tensors_of(12, 12)}
    [error] = definition_errors(DEFINITION, {"f": model_of()}, tensors,
                                cfg={"data": {"batch_size": 4}})
    assert error == (
        "「差」の式の ce で数える所が、テストのデータに 1 つもありません (番号が"
        " -100 の所は数えません)。番号の「y」が全て -100 なので、正解を付けた件を"
        "分けて、検証のデータとして渡してください。テストの値を出さずに学習できま"
        "す。"
    )


def test_line_of_the_mark_is_told() -> None:
    """
    数えない所の印を途中の量に書いた式では, その行を伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        **DEFINITION, "values": {
            **DEFINITION["values"], "数える所": "1 - (y == 255)",
            "番号": "where(数える所, y, 0)"
        }, "terms": {"差": {
            "formula": "ce(scores, where(数える所, 番号, -100))"
        }}
    }
    tensors = {name: tensors_of(12, 4) for name in ("train", "valid", "test")}
    for values in tensors.values():
        values["y"] = values["y"].abs() % 100
    networks, cfg = {"f": model_of()}, {"data": {"batch_size": 4}}
    assert definition_errors(definition, networks, tensors, cfg=cfg) == []
    tensors["train"]["y"] = torch.full_like(tensors["train"]["y"], 255)
    [error] = definition_errors(definition, networks, tensors, cfg=cfg)
    assert error == (
        "「差」の式の ce で数える所が、学習のデータに 1 つもありません (番号が "
        "-100 の所は数えません)。数えない所は「数える所 = 1 - (y == 255)」で決め"
        "ています。種類の番号まで除いていれば、この行を直してください。合っていれ"
        "ば、学習のデータの正解が全て数えない所なので、正解を付けた件を学習のデー"
        "タに入れてください。"
    )


@pytest.mark.parametrize("line", [
    "uniform_noise(x[:, :, 0]) < 0.01", "mean(t) < 0", "progress < 0.5"
])
def test_labels_that_change_every_time_do_not_stop(line: str) -> None:
    """
    数える所を乱数か範囲の点か学習の進み具合で決める式は, 引いたときに数える所が無く
    ても止めないことを確かめる関数

    Parameters
    ----------
    line: str
        数える所を決める式

    Returns
    ----------
    None
    """
    definition = {
        **DEFINITION, "places": {"t": [0, 1]}, "values": {
            **DEFINITION["values"], "taken": f"where({line}, y, -100)"
        }, "terms": {
            "差": {"formula": "ce(scores, taken)"}
        }, "measures": {
            "当たった割合": DEFINITION["measures"]["当たった割合"]
        }
    }
    tensors = {name: tensors_of(rows, 0, rows) for name, rows in {
        "train": 12, "valid": 1, "test": 1
    }.items()}
    assert definition_errors(definition, {"f": model_of()}, tensors) == []


def test_labels_made_by_a_function_do_not_stop() -> None:
    """
    値を作り替える関数が番号を決める課題は, 始めは数える所が無くても止めないことを確
    かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = {name: tensors_of(12, 4) for name in ("train", "valid", "test")}
    definition = {**DEFINITION, "measures": {
        "点数の大きさ": {"formula": "mean(scores ** 2)", "better": "lower"}
    }}
    assert definition_errors(
        definition, {"f": model_of()}, tensors,
        remake=lambda values, networks, generator: {
            **values, "y": torch.full_like(values["y"], -100)
        }
    ) == []


def test_formulas_are_tried_on_counted_rows() -> None:
    """
    始めの回に数える所が無くても, 数える所のある件で式を試すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = {"train": tensors_of(12, 9), "valid": tensors_of(4, 2),
               "test": tensors_of(4, 2)}
    networks, cfg = {"f": model_of()}, {"data": {"batch_size": 4}}
    assert definition_errors(DEFINITION, networks, tensors, cfg=cfg) == []

    # 種類の数を超える番号は, 数える所のある件でだけ見つかる
    tensors["train"]["y"][-1, -1] = KINDS
    errors = definition_errors(DEFINITION, networks, tensors, cfg=cfg)
    assert any("クラスの数の範囲" in error for error in errors)


def test_labels_of_the_model_may_start_empty() -> None:
    """
    モデルの自信のある答えだけを正解とみなす式は, 始めは数える所が無くても止めない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        **DEFINITION, "values": {
            **DEFINITION["values"],
            "sure": "max(softmax(scores, dim=2), dim=2) > 0.9999",
            "taken": "where(sure, guess, -100)"
        }, "terms": {
            "差": {"formula": "ce(scores, y)"},
            "自分の答え": {"formula": "ce(f(x + 0.1), taken)"}
        }
    }
    tensors = {name: tensors_of(12, 4) for name in ("train", "valid", "test")}
    assert definition_errors(definition, {"f": model_of()}, tensors,
                             cfg={"data": {"batch_size": 4}}) == []
