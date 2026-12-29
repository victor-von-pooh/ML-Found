"""
正解と比べる答えの大きさを, 学習の前に測ってそろえるテスト
"""
from pathlib import Path
from typing import Optional

import pytest
import torch
from torch import nn

from ml_found.compose import Composition
from ml_found.compose.answers import answers_in, wanted
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.standards import (
    EVEN, SMALL, WIDE, exit_of, settle, standards_in
)
from ml_modelcontrol import build_model, default_spec
from test_compose import evaluation, learn
from test_compose_portable import left
from test_compose_standards import measured, network, recorded, untouched

# 学習の件数
ROWS = 60

# 正解を直接当てる課題
FIT = {"models": {"f": {}}, "terms": {"差": {"formula": "mse(f(x), heat)"}},
       "uses": {"答え": {"formula": "f(x)"}}}


def rows(count: int = ROWS, seed: int = 0) -> dict:
    """
    件ごとに違うデータを作る関数

    Parameters
    ----------
    count: int = ROWS
        件数
    seed: int = 0
        乱数の種

    Returns
    ----------
    data: dict
        名前から値. x と y は大きさが 1 ほどの値, heat は 300 前後の温度, image は
        0.005 ほどの値の画像, wave は 0.003 ほどの複素数の波形, seen は 0 と 1 の
        印
    """
    generator = torch.Generator().manual_seed(seed)
    draw = torch.randn(count, 6, generator=generator)
    data = {
        "x": draw[:, :2], "y": draw[:, 2:4],
        "heat": torch.tensor([300.0, -50.0]) + torch.tensor(
            [4.0, 8.0]) * draw[:, 2:4],
        "seen": (draw[:, 4:6] > 0).float(),
        "image": 0.005 * torch.randn(count, 1, 8, 8, generator=generator),
        "wave": 0.003 * torch.randn(count, 1, 16, dtype=torch.complex64,
                                    generator=generator)
    }

    return data


def exits(
    formula: str, data: Optional[dict] = None, **definition: dict
) -> tuple:
    """
    モデル f の答えを測って, 出口の部品に入れる関数

    Parameters
    ----------
    formula: str
        小さくする式
    data: Optional[dict] = None
        学習用のデータ. None なら rows
    **definition: dict
        config の compose の, ほかの欄

    Returns
    ----------
    found: tuple
        出口の部品と, 決めたこと
    """
    joint, decided = measured({
        "models": {"f": {}}, "terms": {"差": {"formula": formula}},
        **definition
    }, {"f": network({"x": {"shape": [2]}}, {"shape": [2]})},
        rows() if data is None else data)
    model = joint.networks["f"]

    return model.nodes[exit_of(model)], decided


def test_answers_far_from_one_are_evened(tmp_path: Path) -> None:
    """
    300 前後の正解を, 学習用のデータだけの平均と幅で元の単位に戻して答え, 少ない
    更新で当てられる. 残した重みと推論パッケージでも同じ値になる
    """
    data = {"train": rows(), "valid": rows(20, 1)}
    trained, run_dir = learn(
        tmp_path, FIT,
        {"f": network({"x": {"shape": [2]}}, {"shape": [2]})}, epochs=1,
        tensors=data
    )
    row, = recorded(run_dir)
    known = data["train"]["heat"]
    mean = sorted(known.mean(dim=0).tolist())
    scale = sorted((known.std(dim=0, correction=0) / EVEN).tolist())
    assert row["place"] == "output" and row["value"] == "f(x)"
    assert row["used"] and row["reason"] is None
    assert row["mean"] == pytest.approx(mean, rel=1e-3)
    assert row["scale"] == pytest.approx(scale, rel=1e-3)

    # 1 エポックでも, 正解に近い大きさの値を答える. そろえなければ, 正解の 2 乗の
    # 平均 (46,000 ほど) から始まる
    row = evaluation(run_dir, "flat")["rows"][0]
    assert row["split"] == "valid" and row["value"] < 3 * row["flat"]

    models, reasons = left(run_dir)
    assert not reasons
    seen = data["valid"]["x"]
    with torch.no_grad():
        answer = trained.model.networks["f"].cpu().eval()(seen)
        assert torch.allclose(models["答え"](x=seen), answer, rtol=1e-5)


@pytest.mark.parametrize("formula", [
    "mse(f(x), heat)", "mean(sum((heat - f(x))**2, dim=1))",
    "huber(f(x), heat)", "mean(norm(f(x) - heat, dim=1))",
    "mse(reshape(f(x), -1), reshape(heat, -1))"
])
def test_answer_is_found_in_any_form(formula: str) -> None:
    """
    正解との差を小さくする式なら, 書き方が違っても, 同じ平均と幅になる
    """
    unit, _ = exits(formula)
    known = rows()["heat"]
    assert torch.allclose(unit.mean, known.mean(dim=0), rtol=1e-4)
    assert torch.allclose(unit.scale, known.std(dim=0, correction=0) / EVEN,
                          rtol=1e-3)


def test_only_compared_places_are_counted() -> None:
    """
    印の付いた所だけを比べる式と, 1 列だけを比べる式では, 比べる所だけで測る.
    比べない列には何もしない
    """
    data = rows()
    seen, known = data["seen"] > 0, data["heat"]
    unit, _ = exits("sum(seen * (f(x) - heat)**2) / sum(seen)")
    for column in range(2):
        used = known[seen[:, column], column]
        assert torch.allclose(unit.mean[column], used.mean(), rtol=1e-4)

    unit, _ = exits("mse(f(x)[:, :1], heat[:, :1])")
    assert torch.allclose(unit.mean[0], known[:, 0].mean(), rtol=1e-4)
    assert unit.mean[1] == 0 and unit.scale[1] == 1


@pytest.mark.parametrize("formula", [
    # 大きさが 1 ほどの正解
    "mse(f(x), y)", "mse(f(x), 2 * y + 1)",
    # 計算してから比べる形では, モデルの値の大きさを正解から決められない
    "mse(x + f(x), heat)", "mse(2 * f(x), heat)", "mse(exp(f(x)), heat)",
    "mse(cumsum(f(x), dim=1), heat)",
    # 正解が学習の間に動く
    "mse(f(x), heat * 量)", "mse(f(x), 100 * f(y))",
    # 正解と比べない
    "mean(f(x) * heat)", "mean(f(x)**4)"
])
def test_other_answers_are_not_touched(formula: str) -> None:
    """
    大きさが 1 ほどの正解と, 正解から大きさを決められない答えには何もしない
    """
    unit, decided = exits(formula, unknowns={"量": {}})
    assert not unit.settled and decided == []


@pytest.mark.parametrize("formula, moved, divided", [
    # 小さくなければ, そのままで学べるので触らない
    ("0.4 * y", False, False), ("1.5 * y", False, False),
    # 小さい値と大きい値は幅でも割る
    ("0.1 * y", True, True), ("3 * y", True, True),
    # 0 から離れているだけなら, 平均だけをそろえる
    ("0.4 * y + 300", True, False), ("y + 300", True, False)
])
def test_small_answers_are_left(
    formula: str, moved: bool, divided: bool
) -> None:
    """
    答えの列は, 幅が SMALL から WIDE の間なら幅で割らない. 平均が 0 から離れてい
    れば, 平均だけをそろえる
    """
    unit, decided = exits(f"mse(f(x), {formula})")
    known = eval(formula, {"y": rows()["y"]})
    if not divided:
        assert ((SMALL < known.std(dim=0)) & (known.std(dim=0) < WIDE)).all()
    assert bool(decided) == moved
    assert torch.allclose(
        unit.mean, known.mean(dim=0) if moved else torch.zeros(2), rtol=1e-4
    )
    assert torch.allclose(
        unit.scale, known.std(dim=0, correction=0) / EVEN if divided
        else torch.ones(2), rtol=1e-3
    )


def test_columns_are_decided_alone() -> None:
    """
    幅の違う答えを一緒に出すモデルでは, 列ごとに決める. 300 前後の温度の隣にある
    0.3 ほどの割合には何もしない
    """
    data = rows()
    rate = 0.3 + 0.6 * data["y"][:, 1:].tanh()
    data["both"] = torch.cat([data["heat"][:, :1], rate], dim=1)
    unit, (row,) = exits("mse(f(x), both)", data)
    known = data["heat"][:, 0]
    assert row.reason == ""
    assert unit.mean.tolist() == [pytest.approx(known.mean().item()), 0]
    assert unit.scale.tolist() == [
        pytest.approx(known.std(correction=0).item() / EVEN, rel=1e-3), 1
    ]


def test_images_and_complex_waves_are_evened() -> None:
    """
    画像はチャンネルごと, 複素数は 1 つの幅で, 元の単位に戻す
    """
    image = {"shape": [1, 8, 8], "kind": "image"}
    wave = {"shape": [1, 16], "kind": "wave", "complex": True}
    data = rows()
    joint, decided = measured({
        "models": {"f": {}, "g": {}},
        "terms": {"絵": {"formula": "mse(f(image), image)"},
                  "波": {"formula": "mean(abs(g(wave) - conj(wave))**2)"}}
    }, {"f": network({"x": image}, image), "g": network({"x": wave}, wave)},
        data)
    assert [(item.model, item.reason) for item in decided] == [
        ("f", ""), ("g", ""), ("f", ""), ("g", "")
    ]
    for name, known in (("f", data["image"]), ("g", data["wave"])):
        model = joint.networks[name]
        unit = model.nodes[exit_of(model)]
        # 複素数は, 向きが変わらないように, 平均を足さない
        mean = known.mean() if name == "f" else torch.zeros(())
        assert torch.allclose(unit.mean.squeeze(), mean, atol=1e-6)
        spread = (known - mean).abs().square().mean().sqrt()
        assert torch.allclose(unit.scale.squeeze(), spread / EVEN, rtol=1e-3)


def test_answer_with_drawn_noise_is_measured() -> None:
    """
    乱数で作る正解でも測れる. 1 回分ごとに違う乱数を引く
    """
    generator = torch.Generator().manual_seed(0)
    data = {"image": 50 * torch.randn(400, 2, generator=generator)}
    joint, decided = measured({
        "models": {"f": {}}, "values": {"e": "100 * noise(image)"},
        "terms": {"差": {"formula": "mse(f(image + e), e)"}}
    }, {"f": network({"x": {"shape": [2]}}, {"shape": [2]})}, data)
    model = joint.networks["f"]
    unit = model.nodes[exit_of(model)]
    assert unit.settled and torch.allclose(unit.scale, torch.full([2], 200.0),
                                           rtol=0.15)
    assert unit.mean.abs().max() < 20
    assert [item.value for item in decided] == ["f(image + e)", "image + e"]


def test_models_without_one_exit_are_left() -> None:
    """
    出口の部品が無いモデルと, 値を 2 つ以上出すモデルの答えには何もしない
    """
    terms = {"差": {"formula": "mse(f(x), heat)"}}
    assert measured({"models": {"f": {}}, "terms": terms},
                    {"f": nn.Linear(2, 2)}, rows())[1] == []

    pair = build_model(default_spec(
        {"x": {"shape": [2]}}, {"a": {"shape": [2]}, "b": {"shape": [1]}},
        width=8, depth=2
    ), seed=0)
    assert exit_of(pair) is None
    joint, decided = measured({
        "models": {"f": {}},
        "terms": {"差": {"formula": "mse(f(x)[0], heat)"}}
    }, {"f": pair}, rows())
    assert decided == [] and untouched(joint.networks["f"])


def test_wanted_answer_has_the_shape_of_the_model() -> None:
    """
    正解を, モデルの値と同じ形で返す. 比べない所は NaN にする
    """
    data = rows(8)
    composition = Composition({
        "models": {"f": {}},
        "terms": {"差": {"formula": "mean(seen * (f(x) - heat)**2)"}}
    })
    joint = joint_of(composition, {
        "f": network({"x": {"shape": [2]}}, {"shape": [2]})
    }, 0)
    batch = loaders_of(composition, {"train": data, "valid": data}, 8)[
        "train"].even()
    generator = torch.Generator().manual_seed(0)
    scope = composition.scope(joint, batch, generator, progress=0.0)
    (name, (site,)), = answers_in(composition, [*data]).items()
    found = wanted(composition.terms["差"].formula, site,
                   composition.scope_of("差", scope))
    assert name == "f" and found.shape == (8, 2)
    kept = batch["seen"] > 0
    assert found[~kept].isnan().all()
    assert torch.allclose(found[kept].float(), batch["heat"][kept])


@pytest.mark.parametrize("low, high, reasons", [
    # 片方だけでは増えるが, 両方なら増えない
    ((9.0, 9.0), 1.0, ("", "")),
    # 両方でも増えるときは, 増えない方だけを残す
    ((1.0, 9.0), 9.0, ("", "増")), ((9.0, 1.0), 9.0, ("増", "")),
    ((9.0, 9.0), 9.0, ("増", "増"))
])
def test_exit_and_entry_are_tried_together(
    low: tuple[float, float], high: float, reasons: tuple[str, str]
) -> None:
    """
    入口と出口を一緒に入れて始めの誤差を比べ, 増えるときだけ 1 つずつ試す
    """
    joint, _ = measured({"models": {"f": {}},
                         "terms": {"差": {"formula": "mse(f(x), y)"}}},
                        {"f": network({"x": {"shape": [2]}},
                                      {"shape": [2]})}, rows())
    units = standards_in(joint.networks["f"])
    entry, leaving = units.values()

    def gap() -> dict[str, float]:
        """
        入れた部品ごとに決めた誤差を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: dict[str, float]
            式の名前から値
        """
        used = [bool((unit.scale != 1).any()) for unit in (leaving, entry)]
        if all(used):
            return {"差": high}
        return {"差": low[used.index(True)] if any(used) else 1.0}

    wide = torch.zeros(2), torch.full([2], 5.0)
    names = [("f", name) for name in units][::-1]
    told = settle(joint, {name: wide for name in names}, gap)
    assert [*told] == names
    for text, kept, unit in zip(told.values(), reasons, (leaving, entry)):
        assert bool(text) == bool(kept)
        assert unit.scale.tolist() == ([1, 1] if kept else [5, 5])


def test_models_in_a_circle_are_evened_together() -> None:
    """
    温度を答えるモデルと, その温度を受け取るモデルをつなげて比べる課題では, 両方を
    一緒にそろえる. 受け取る側を測れないときは, 答える側もそろえない
    """
    def decided(*formulas: str) -> list[tuple[str, bool]]:
        """
        正解との差を小さくする式ごとの, 決めたことを返す関数

        Parameters
        ----------
        *formulas: str
            小さくする式

        Returns
        ----------
        told: list[tuple[str, bool]]
            モデルの名前と, そろえたか
        """
        found = measured({
            "models": {"f": {}, "g": {}},
            "terms": {f"式{number}": {"formula": formula}
                      for number, formula in enumerate(formulas)}
        }, {name: network({"x": {"shape": [2]}}, {"shape": [2]}, seed=seed)
            for seed, name in enumerate("fg")}, rows())[1]

        return [(item.model, not item.reason) for item in found]

    assert decided("mse(f(x), heat)", "mse(g(heat), x)", "mse(g(f(x)), x)") \
        == [("f", True), ("g", True)]
    assert decided("mse(f(x), heat)", "mse(g(f(x)), x)") == [("f", False)]
