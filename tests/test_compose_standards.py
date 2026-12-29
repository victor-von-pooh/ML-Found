"""
自動で組むモデルが受け取る値の大きさを, 学習の前に測ってそろえるテスト
"""
import json
from pathlib import Path
import re
from typing import Any, Optional

import pytest
import torch
from torch import nn

from ml_found.compose import Composition, composer, standards
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.standards import Sizes, standardize, standards_in
from ml_modelcontrol import build_model, default_spec
from ml_modelcontrol.ops import Standardize
from test_compose import evaluation, learn
from test_compose_portable import left

# 学習の件数
ROWS = 60

# 大きさが 1 から離れた値を, そのままモデルに渡す課題
HEAT = {"models": {"f": {}}, "terms": {"差": {"formula": "mse(f(heat), y)"}},
        "uses": {"答え": {"formula": "f(heat)"}}}


def network(
    inputs: dict, out: Optional[dict] = None, seed: int = 0,
    bare: bool = False
) -> nn.Module:
    """
    自動で書いた定義から, 小さなモデルを組み立てる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの (default_spec に渡す形)
    out: Optional[dict] = None
        出すもの. None なら 1 列
    seed: int = 0
        重みの種
    bare: bool = False
        値をそろえる部品を外すか (受け取るものが x だけのモデル)

    Returns
    ----------
    network: nn.Module
        モデル
    """
    spec = default_spec(inputs, {"out": out or {"shape": [1]}}, width=8,
                        depth=2)
    if bare:
        del spec["nodes"]["x_standard"]
        first = next(iter(spec["nodes"].values()))
        assert first["inputs"] == "x_standard"
        first["inputs"] = "x"

    return build_model(spec, seed=seed)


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
        名前から値. heat は 300 前後の温度, small は 0.01 ほどの値, even は大きさ
        が 1 ほどの値, series は刻みごとに大きさの違う並び, y は正解
    """
    generator = torch.Generator().manual_seed(seed)
    draw = torch.randn(count, 12, generator=generator)
    data = {
        "heat": 300 + 10 * draw[:, :2], "small": 0.01 * draw[:, 2:4],
        "even": draw[:, 4:6], "y": draw[:, :1],
        "series": draw[:, 6:11] * torch.arange(1, 6) * 100
    }

    return data


def recorded(run_dir: Path) -> list[dict]:
    """
    run.json に残した, 入口でそろえる値の一覧を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    rows: list[dict]
        受け取る値ごとの, 決めたこと
    """
    return json.loads((run_dir / "run.json").read_text("utf-8"))[
        "standardized"
    ]


def measured(
    definition: dict, networks: dict, data: Optional[dict] = None,
    batch: int = 7, seed: int = 0, given: Optional[dict] = None,
    remake: Any = None
) -> tuple[Any, list]:
    """
    学習の前に測って, 平均と幅を入れる関数

    Parameters
    ----------
    definition: dict
        config の compose
    networks: dict
        名前ごとのモデル
    data: Optional[dict] = None
        学習用のデータ. None なら rows. 空なら渡さない
    batch: int = 7
        1 回に渡す件数
    seed: int = 0
        実験の種
    given: Optional[dict] = None
        毎回渡すデータ
    remake: Any = None
        1 歩分の値を作り替える関数

    Returns
    ----------
    found: tuple[Any, list]
        平均と幅を入れたモデルと, 受け取る値ごとに決めたこと
    """
    data = rows() if data is None else data
    composition = Composition(definition, given, remake)
    joint = joint_of(composition, networks, 0)
    tensors = {"train": data, "valid": rows(9, 1)} if data else {}
    loader = loaders_of(composition, tensors, batch)["train"]
    decided = standardize(composition, joint, loader, [*data], seed)

    return joint, decided


def untouched(model: nn.Module) -> bool:
    """
    モデルの全ての平均と幅が, 何も変えない値のままかを返す関数

    Parameters
    ----------
    model: nn.Module
        モデル

    Returns
    ----------
    same: bool
        全て平均 0, 幅 1 なら True
    """
    units = [*standards_in(model).values()]
    assert units
    same = all(bool((unit.mean == 0).all() and (unit.scale == 1).all())
               for unit in units)

    return same


def test_values_far_from_one_are_evened(tmp_path: Path) -> None:
    """
    大きさが 1 から離れた値を, 学習用のデータだけの平均と幅でそろえて学び, 決めた
    ことを run.json に残す. 残した重みと推論パッケージでも同じ値になる
    """
    tensors = {"train": rows(), "valid": rows(20, 1), "test": rows(20, 2)}
    trained, run_dir = learn(
        tmp_path, HEAT, {"f": network({"x": {"shape": [2]}})}, tensors=tensors,
        epochs=30, rate=1e-2, ema={"decay": 0.9}, batch_size=16
    )
    unit = trained.model.networks["f"].nodes["x_standard"]
    heat = tensors["train"]["heat"]
    assert torch.allclose(unit.mean, heat.mean(dim=0))
    assert torch.allclose(unit.scale, heat.std(dim=0, correction=0),
                          rtol=1e-4)

    # いつも平均を答えるより, ずっと小さくなる
    row = evaluation(run_dir, "flat")["rows"][0]
    assert row["split"] == "valid" and row["value"] < 0.1 * row["flat"]
    row, = recorded(run_dir)
    assert (row["model"], row["value"], row["used"]) == ("f", "heat", True)
    assert row["mean"][0] == pytest.approx(float(unit.mean.min()), rel=1e-3)
    assert row["scale"][1] == pytest.approx(float(unit.scale.max()), rel=1e-3)
    assert row["reason"] is None
    assert "そろえ" not in (run_dir / "train.log").read_text("utf-8")

    # 移動平均の重みと, 残した全ての重みにも, 同じ平均と幅が入っている
    name = "networks.f.nodes.x_standard.mean"
    assert torch.equal(trained.ema_model.module.state_dict()[name], unit.mean)
    for file in ("final_model.pt", "best.pt", "last.pt"):
        saved = torch.load(run_dir / file, weights_only=False)
        assert torch.equal(saved.get("model", saved)[name].cpu(), unit.mean)
    models, reasons = left(run_dir)
    assert not reasons
    heat = tensors["test"]["heat"]
    with torch.no_grad():
        answer = trained.ema_model.module.networks["f"].cpu().eval()(heat)
        assert torch.allclose(models["答え"](heat=heat), answer, atol=1e-5)


def test_ordinary_values_change_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    大きさが 1 ほどの値だけを渡す課題は, 測らないときと, 学習した重みが 1 つも変
    わらない. 測るときに引く乱数も, 学習で引く乱数を変えない
    """
    definition = {"models": {"f": {}}, "values": {
        "noisy": "even + noise(even) * uniform_noise(y)"
    }, "terms": {"差": {"formula": "mse(f(noisy), y)"}}}
    found = []
    for name in ("measured", "skipped"):
        if name == "skipped":
            monkeypatch.setattr(composer, "standardize", lambda *args: [])
        trained, run_dir = learn(
            tmp_path / name, definition,
            {"f": network({"x": {"shape": [2]}})}, epochs=3, batch_size=16,
            tensors={"train": rows(), "valid": rows(20, 1)}
        )
        assert untouched(trained.model.networks["f"])
        assert recorded(run_dir) == []
        found.append(trained.model.state_dict())
    assert all(torch.equal(found[1][name], value)
               for name, value in found[0].items())


def test_only_given_numbers_are_measured() -> None:
    """
    件数が多いときは, 全体から同じ間隔で選んだ, 決めた数の件だけで測る
    """
    data = rows(5000)
    data["heat"] += torch.linspace(0, 50, 5000)[:, None]
    for batch in (100, 5000):
        joint, decided = measured(HEAT, {"f": network({"x": {"shape": [2]}})},
                                  data, batch)
        assert len(decided) == 1
        chosen = torch.linspace(0, 4999, standards.ITEMS, dtype=torch.float64)
        heat = data["heat"][chosen.round().long()] if batch == 100 else (
            data["heat"])
        assert torch.allclose(joint.networks["f"].nodes["x_standard"].mean,
                              heat.mean(dim=0))


def test_made_values_do_not_move_the_measure() -> None:
    """
    本物と, 学習するモデルが作った物の両方を渡すモデルは, 本物だけで測る. 作った
    物だけを受け取るモデルと, 正解を渡すだけの所では測らない
    """
    nets = {
        "G": network({"z": {"shape": [2]}}, {"shape": [2]}),
        "D": network({"x": {"shape": [2]}}, seed=1),
        "E": network({"x": {"shape": [2]}}, seed=2)
    }
    joint, decided = measured({
        "models": {name: {} for name in nets},
        "values": {"made": "G(noise(even))"},
        "terms": {
            "見分ける": {"formula": "mean(D(made)) - mean(D(heat))",
                     "moves": ["D"]},
            "作る": {"formula": "mse(E(made), y) - mean(D(made))",
                   "moves": ["G", "E"]}
        }
    }, nets)
    assert [(item.model, item.value) for item in decided] == [("D", "heat")]
    assert torch.allclose(joint.networks["D"].nodes["x_standard"].mean,
                          rows()["heat"].mean(dim=0))
    assert untouched(joint.networks["G"]) and untouched(joint.networks["E"])


def test_state_of_a_repeat_is_not_touched() -> None:
    """
    繰り返しで, 自分の答えをまた受け取るモデルには何もしない. 同じ繰り返しで受け
    取るデータは, 始めと中ほどと終わりの刻みで測る
    """
    nets = {"f": network({"h": {"shape": [2]}, "x": {"shape": [1]}},
                         {"shape": [2]})}
    joint, decided = measured({
        "models": {"f": {}},
        "loops": {"進める": {"steps": 5, "state": {"h": {
            "start": "0 * even", "next": "h + f(h, series[:, step:step + 1])"
        }}}},
        "terms": {"差": {"formula": "mse(h[-1][:, :1], y)"}}
    }, nets)
    units = standards_in(joint.networks["f"])
    assert not units["h_standard"].settled
    seen = rows()["series"][:, [0, 2, 4]]
    unit = units["x_standard"]
    assert torch.allclose(unit.mean, seen.mean())
    assert torch.allclose(unit.scale, seen.std(correction=0))
    assert [item.value for item in decided] == ["series[:, step:step + 1]"]


def test_follower_gets_the_same_values() -> None:
    """
    後から追いかけるモデルにも同じ平均と幅を入れ, 追いかけても値が動かない
    """
    joint, _ = measured({
        "models": {"f": {}, "g": {"follows": "f", "rate": 0.3}},
        "terms": {"差": {"formula": "mse(f(heat), y + 0.5 * g(heat))"}}
    }, {name: network({"x": {"shape": [2]}}, seed=seed)
        for seed, name in enumerate("fg")})
    units = [joint.networks[name].nodes["x_standard"] for name in "fg"]
    before = units[0].mean.clone()
    assert before.min() > 250
    joint.follow()
    assert torch.equal(units[0].mean, before)
    assert torch.allclose(units[1].mean, before)
    assert torch.allclose(units[1].scale, units[0].scale)


def test_models_that_cannot_be_evened_are_left() -> None:
    """
    入口の部品が無いモデル, 範囲の点だけを渡すモデル, 前に学習した重みを読んだモ
    デル, 値を今のモデルで作り替える課題には何もしない
    """
    given = {"heat": {"formula": "mse(f(heat), y)"}}
    assert measured({"models": {"f": {}}, "terms": given},
                    {"f": nn.Linear(2, 1)})[1] == []
    inside = {"places": {"x": [0, 1000]}, "models": {"f": {}},
              "terms": {"差": {"formula": "mean(d(f(x), x)^2 - f(x))"}}}
    joint, decided = measured(inside, {"f": network({"x": {"shape": [1]}})},
                              {})
    assert decided == [] and untouched(joint.networks["f"])

    old = network({"x": {"shape": [2]}}, seed=3)
    old.nodes["x_standard"].fill(torch.tensor([5.0, 6.0]), torch.ones(2))
    again = network({"x": {"shape": [2]}})
    again.load_state_dict(old.state_dict())
    joint, decided = measured(HEAT, {"f": again})
    assert decided == []
    assert joint.networks["f"].nodes["x_standard"].mean.tolist() == [5, 6]

    joint, decided = measured(
        HEAT, {"f": network({"x": {"shape": [2]}})},
        remake=lambda values, networks, generator: dict(values)
    )
    assert decided == [] and untouched(joint.networks["f"])


def test_value_that_cannot_be_calculated_is_told(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習の前に計算できない値は, 理由を残して, そろえずに学ぶ
    """
    def broken(*args: Any) -> None:
        """
        計算できないことにする関数

        Parameters
        ----------
        *args: Any
            計算する式と Scope (使わない)

        Returns
        ----------
        None
        """
        raise standards.FormulaError("計算できません。")

    monkeypatch.setattr(standards, "compute", broken)
    joint, decided = measured(HEAT, {"f": network({"x": {"shape": [2]}})})
    assert untouched(joint.networks["f"]) and len(decided) == 1
    row, = standards.standard_rows(joint, decided)
    assert row == {
        "model": "f", "place": "input", "value": "heat", "used": False,
        "mean": None, "scale": None,
        "reason": "大きさを測れないため: 計算できません。"
    }


@pytest.mark.parametrize("value, mean, scale", [
    # 外れている列だけをそろえる. いつも同じ列は割らない
    ([[0.0, 5.0], [2.0, 5.0], [400.0, 5.0]], [134.0, 5.0], [188.1, 1.0]),
    ([[-0.01, 1.0], [0.01, 1.0]], [0.0, 0.0], [0.01, 1.0]),
    # いつも同じ列は, 値が 0 から離れているときだけ平均を引く. 1 や 0 が続く列に
    # は, 平均を引くこともしない
    ([[1.0, 300.0], [1.0, 300.0]], [0.0, 300.0], [1.0, 1.0]),
    ([[1.0, 0.0], [1.0, 0.0]], None, None),
    # 大きさが 1 ほどの値と, 整数の番号には何もしない
    ([[-1.0, 0.0], [1.0, 1.2]], None, None),
    ([[100, 7], [200, 9]], None, None),
    # 値の無い所は数えない. 1 つも値が無ければ何もしない
    ([[float("nan"), 0.0], [100.0, 1.0], [300.0, float("inf")]],
     [200.0, 0.5], [100.0, 0.5]),
    ([[float("nan"), float("nan")]], None, None),
    # 複素数は, 平均を引かずに大きさだけをそろえる
    ([[30j, 1.0], [40.0, 1j]], [0.0, 0.0], [1250**0.5, 1.0]),
    # 0 から 1 の一様な値はそろえる. 標準正規の雑音には何もしない
    ([[k / 100, k / 100] for k in range(101)], [0.5, 0.5], [0.2915, 0.2915]),
    ([[-1.5, 1.2], [-0.5, -1.2], [0.5, 0.4], [1.5, -0.4]], None, None),
    # 印の 0 と 1. めったに 1 にならない列は, 1 を渡しても 4 より大きくならない.
    # 測る件で 1 度も 1 にならない列には何もしない
    ([[1.0, 0.0], [0.0, 1.0]] * 9, [0.5, 0.5], [0.5, 0.5]),
    ([[0.0, 0.0]] * 9999 + [[1.0, 0.0]], [0.0001, 0.0], [0.25, 1.0]),
    # めったに 0 から離れない量. 1 件だけ大きく外れた値があっても, 件ごとに違う
    # 列は幅で割る
    ([[0.0, k / 100] for k in range(99)] + [[300.0, 99.0]],
     [3.0, 1.4751], [75.0, 9.8087]),
    # 計算の誤差だけの列は割らない
    ([[100.0, 1e-9], [300.0, -1e-9]], [200.0, 0.0], [100.0, 1.0]),
], ids=["wide", "narrow", "still far", "still", "ordinary", "numbers", "gaps",
        "empty", "complex", "even", "noise", "marks", "rare", "amounts",
        "rounding"])
def test_measured_sizes(
    value: list, mean: Optional[list], scale: Optional[list]
) -> None:
    """
    そろえる値の, 列ごとの平均と幅
    """
    unit = Standardize(2)
    sizes = Sizes(unit)
    assert sizes.found() is None
    for part in torch.tensor(value).split(2):
        sizes.add(part)
    found = sizes.found()
    if mean is None:
        assert found is None
        return
    assert torch.allclose(found[0], torch.tensor(mean, dtype=torch.float64))
    assert torch.allclose(found[1], torch.tensor(scale, dtype=torch.float64),
                          rtol=1e-3)
    unit.fill(*found)
    assert unit(torch.tensor(value)).shape == torch.tensor(value).shape


def test_channels_are_measured_apart() -> None:
    """
    画像はチャンネルごとに測る. 列の数が合わない値は足さない
    """
    picture = torch.rand(6, 3, 4, 5) * torch.tensor([1, 10, 100.0]).reshape(
        3, 1, 1)
    sizes = Sizes(Standardize(3, 2))
    sizes.add(picture)
    sizes.add(torch.full((6, 1, 4, 5), 1e6))
    mean, scale = sizes.found()
    assert torch.allclose(mean.float(), picture.mean(dim=(0, 2, 3)))
    assert torch.allclose(scale.float(),
                          picture.std(dim=(0, 2, 3), correction=0))


def test_added_zeros_are_not_counted() -> None:
    """
    長さをそろえるために足した 0 は, 平均と幅に数えない. 足した所が分からない値で
    は測らない
    """
    generator = torch.Generator().manual_seed(0)
    steps = [100 + 5 * torch.randn(length, 2, generator=generator)
             for length in (3, 9, 5, 2, 7, 4)]
    data = {"記録": steps, "y": torch.randn(6, 1, generator=generator)}
    definition = {
        "sequences": {"歩み": {"column": "記録"}}, "models": {"f": {}, "g": {}},
        "terms": {"差": {"formula": "mse(f(歩み)[:, 0] + g(mean(歩み, dim=1)), y)"}}
    }
    composition = Composition(definition)
    joint = joint_of(composition, {
        "f": network({"x": {"shape": [9, 2], "kind": "series"}}),
        "g": network({"x": {"shape": [2]}})
    }, 0)
    loader = loaders_of(composition, {"train": data, "valid": data}, 6)[
        "train"]
    assert loader.even()["歩み"].shape == (6, 9, 2)
    decided = standardize(composition, joint, loader, [*data], 0)
    assert [item.model for item in decided] == ["f"]
    known = torch.cat(steps)
    assert torch.allclose(decided[0].mean.float(), known.mean(dim=0))
    assert torch.allclose(decided[0].scale.float(),
                          known.std(dim=0, correction=0), rtol=1e-4)
    assert untouched(joint.networks["g"])


def test_worse_start_is_put_back(tmp_path: Path) -> None:
    """
    そろえると, 学習を始める前の誤差が大きく増える課題 (正解も小さいのに, 答えを
    そろえられない課題) では, そろえずに学び, 理由を残す. 同じ 1 回分と同じ乱数で
    比べ, 学習の結果も, 部品を埋めないときと変わらない
    """
    item = {"shape": [1, 16], "kind": "wave", "complex": True}
    data = {}
    for seed, split in enumerate(("train", "valid")):
        generator = torch.Generator().manual_seed(seed)
        data[split] = {"wave": 0.003 * torch.randn(
            30, 1, 16, dtype=torch.complex64, generator=generator
        )}
    definition = {
        "models": {"f": {}, "g": {"follows": "f"}},
        "terms": {"差": {"formula":
                         "mean(abs(2 * f(wave) - conj(wave))**2)"},
                  "追う": {"formula": "mean(abs(f(wave) - g(wave))**2)"}}
    }
    trained, run_dir = learn(tmp_path, definition, {
        name: network({"x": item}, item) for name in "fg"
    }, epochs=1, tensors=data)
    for name in "fg":
        assert untouched(trained.model.networks[name])
    row, = recorded(run_dir)
    assert not row["used"] and 0 < row["scale"][0] < 0.02
    assert row["reason"].startswith("そろえると、学習を始める前の「差」の値が ")
    before, after = map(float, re.findall(r"[0-9.]+(?:e-?[0-9]+)?",
                                          row["reason"]))
    assert after > standards.LOOSE * before


@pytest.mark.parametrize("before, after, kept", [
    ({"差": 1.0}, {"差": 3.9}, True), ({"差": 1.0}, {"差": 4.1}, False),
    # 1 つでも大きく増えれば戻す
    ({"差": 1.0, "形": 1.0}, {"差": 0.1, "形": 9.0}, False),
    # 計算できなくなるなら戻す. 始めから計算できない式と, 0 以下の式では比べない
    ({"差": 1.0}, {"差": float("nan")}, False),
    ({"差": 1.0}, {"差": float("inf")}, False), ({"差": 1.0}, {}, False),
    ({"差": float("nan")}, {"差": 5.0}, True),
    ({"差": float("inf")}, {"差": 5.0}, True),
    ({"差": -0.1}, {"差": 5.0}, True), ({"差": 0.0}, {"差": 5.0}, True),
    ({}, {}, True)
])
def test_which_start_is_worse(before: dict, after: dict, kept: bool) -> None:
    """
    そろえる前と後の, 始めの誤差の比べ方
    """
    assert (standards.worse_text(before, after) == "") is kept


def test_only_errors_from_answers_are_compared() -> None:
    """
    正解との差でない式 (競い合う式, 確率の式, マイナスになる式) の値が増えても, そ
    ろえるのをやめない. 誤差の大小を表さないため
    """
    joint, decided = measured({
        "models": {"f": {}, "D": {}},
        "terms": {"見分ける": {"formula": "mean(D(small)^2) - mean(D(heat))",
                           "moves": ["D"]},
                  "差": {"formula": "mean(f(small)^2)", "moves": ["f"]}}
    }, {name: network({"x": {"shape": [2]}}) for name in "fD"})
    assert [item.reason for item in decided] == ["", ""]


@pytest.mark.parametrize("old", [False, True], ids=["new", "old"])
def test_continued_learning_is_the_same(tmp_path: Path, old: bool) -> None:
    """
    途中から再開しても, 続けて学習したときと同じ重みになる. 平均と幅の無い前の重み
    からの再開なら, そろえないまま続ける
    """
    def learned(name: str, epochs: int, **trainer: Any) -> tuple:
        """
        温度を渡す課題を学習する関数

        Parameters
        ----------
        name: str
            プロジェクトのディレクトリ
        epochs: int
            エポック数
        **trainer: Any
            config の trainer に足す項目

        Returns
        ----------
        result: tuple
            学習を終えた Composer と, 実験のディレクトリ
        """
        net = network({"x": {"shape": [2]}}, bare=old and name == "half")

        return learn(
            tmp_path / name, HEAT, {"f": net},
            tensors={"train": rows(), "valid": rows(20, 1)}, epochs=epochs,
            batch_size=16, **trainer
        )

    _, run_dir = learned("half", 2)
    kept = run_dir / "last.pt"
    if old:
        with pytest.warns(UserWarning, match="平均と幅がありません"):
            again, run_dir = learned("again", 4, resume_from=str(kept))
        assert untouched(again.model.networks["f"])
        row, = recorded(run_dir)
        assert not row["used"]
        assert row["reason"] == "読んだ重みが、そろえずに学習したものであるため"
        return
    again, run_dir = learned("again", 4, resume_from=str(kept))
    assert recorded(run_dir)[0]["used"]
    whole, _ = learned("whole", 4)
    state = again.model.state_dict()
    for name, value in whole.model.state_dict().items():
        assert torch.equal(state[name], value), name


def test_sizes_of_the_wanted_values_are_kept_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    モデルと求める値の両方がある課題では, 受け取る値をそろえた後のモデルで, 条件を
    守らせる強さを測る. そろえたことと, 求める値を動かす大きさは, どちらも run.json
    に残り, 途中からの再開でも, 続きの学習でも消えない
    """
    measure = composer.even_scales

    def measured_after(composition: Composition, joint: Any, *args) -> Any:
        """
        そろえた後に呼ばれたことを確かめてから, 大きさを測る関数

        Parameters
        ----------
        composition: Composition
            並べた行
        joint: Any
            学習するモデルと求める値
        *args
            even_scales のほかの引数

        Returns
        ----------
        scales: Any
            測った大きさ
        """
        assert not untouched(joint.networks["f"])

        return measure(composition, joint, *args)

    monkeypatch.setattr(composer, "even_scales", measured_after)
    definition = {
        "unknowns": {"a": {"shape": [1]}, "b": {"shape": [1]}},
        "models": {"f": {}}, "terms": {
            "差": {"formula": "mse(f(heat), y + 0.001 * a)"},
            "合計": {"formula": "a + b == 3000"}
        }
    }
    units = {"a": 1e4, "b": 1e4}
    begin: dict = {}
    for name, epochs in (("half", 2), ("again", 4)):
        trained, run_dir = learn(
            tmp_path / name, definition,
            {"f": network({"x": {"shape": [2]}})}, epochs=epochs,
            tensors={"train": rows(), "valid": rows(20, 1)}, batch_size=16,
            **begin
        )
        run = json.loads((run_dir / "run.json").read_text("utf-8"))
        assert run["units"] == units and run["standardized"][0]["used"]
        begin = {"resume_from": str(run_dir / "last.pt")}

    # 続きの学習を始めると run.json を書き直すが, 前の値を引き継ぐ
    trained.run_status.start(6, 5, "valid/loss", "min", 0, "cpu",
                             continue_run=True)
    again = json.loads((run_dir / "run.json").read_text("utf-8"))
    assert again["units"] == units
    assert again["standardized"] == run["standardized"]


@pytest.mark.parametrize("old", [False, True], ids=["new", "old"])
def test_begun_from_kept_weights(tmp_path: Path, old: bool) -> None:
    """
    保存した重みから始めると, その重みと一緒に残した平均と幅を使う. 平均と幅の無
    い前の重みなら, そろえずに使い, そのことを伝える
    """
    first = network({"x": {"shape": [2]}}, seed=5)
    unit = first.nodes["x_standard"]
    unit.fill(torch.tensor([5.0, 6.0]), torch.tensor([7.0, 8.0]))
    state = {f"networks.f.{name}": value
             for name, value in first.state_dict().items()
             if not (old and "standard" in name)}
    tmp_path.joinpath("kept").mkdir()
    torch.save(state, tmp_path / "kept/model.pt")
    begin = {"init_weights": {"path": str(tmp_path / "kept/model.pt")},
             "ema": {"decay": 0.9}}
    nets = {"f": network({"x": {"shape": [2]}})}
    data = {"train": rows(), "valid": rows(20, 1)}
    if old:
        with pytest.warns(UserWarning, match="平均と幅がありません"):
            trained, run_dir = learn(tmp_path, HEAT, nets, tensors=data,
                                     epochs=1, **begin)
    else:
        trained, run_dir = learn(tmp_path, HEAT, nets, tensors=data, epochs=1,
                                 **begin)
    for model in (trained.model, trained.ema_model.module):
        unit = model.networks["f"].nodes["x_standard"]
        assert unit.mean.tolist() == ([0, 0] if old else [5, 6])
        assert unit.scale.tolist() == ([1, 1] if old else [7, 8])
    row, = recorded(run_dir)
    assert row["used"] is not old
    if not old:
        assert row["mean"] == [5, 6] and row["scale"] == [7, 8]
