# 満たす式を破った量を, 比べる値に対する割合でも残すことのテスト
import math
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from ml_found import load_evaluations
from ml_found.compose import Composition
from ml_found.compose.breach import Sizer
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.utils.batch import move_to_device
from test_compose import LAYOUT, Net, learn, needs_mps


def share_of(
    formula: str, found: dict, known: Optional[dict] = None,
    values: Optional[dict] = None
) -> Any:
    """
    求める値が決まった値になったときの, 破った量の割合を返す関数

    Parameters
    ----------
    formula: str
        満たす式
    found: dict
        求める値の名前から, 求まった値
    known: Optional[dict] = None
        決まっている値
    values: Optional[dict] = None
        途中の量

    Returns
    ----------
    share: Any
        割合 (決められなければ None)
    """
    found = {name: torch.as_tensor(value, dtype=torch.float32)
             for name, value in found.items()}
    composition = Composition({
        "unknowns": {name: {"shape": list(value.shape)} if value.ndim else {}
                     for name, value in found.items()},
        "constants": known or {}, "values": values or {},
        "terms": {"条件": {"formula": formula}}
    })
    joint = joint_of(composition, None, 0)
    scope = composition.scope(joint, {}).child(found)
    share = composition.breach_shares(scope)["条件"]

    return share


@pytest.mark.parametrize(("formula", "found", "known", "wanted"), [
    # 同じくらい破っていても, 比べる値の大きさで割合が変わる
    ("x >= 850", {"x": 849.9}, {}, 0.1 / 850),
    ("w >= 0.0001", {"w": 0.00004}, {}, 0.6),
    ("x >= 850", {"x": 900.0}, {}, 0.0),
    # 並べた上限は, 要素ごとの割合の最大. 番号で選んだ値も, 選んだ値で見る
    ("v <= top", {"v": [51.0, 1e9]}, {"top": [50.0, 1e9]}, 1 / 51),
    ("v[0] <= 50", {"v": [51.0, 1e9]}, {}, 1 / 51),
    ("v[0] = 50", {"v": [51.0, 1e9]}, {}, 1 / 51),
    # 求める値が 0 でも, 相手が 0 でなければ, 相手の値で割る
    ("v >= need", {"v": [0.0, 1e5]}, {"need": [50.0, 1e5]}, 1.0),
    # 大きい値どうしの差を決まった値にする条件は, 決まった値と比べる
    ("a - b >= 100", {"a": 10000.0, "b": 9905.0}, {}, 0.05),
    ("a - b = 1", {"a": 1000.0, "b": 999.2}, {}, 0.2),
    ("sum((a - b)^2) - 1 = 0", {"a": [100.0, 50.0], "b": [99.0, 49.5]}, {},
     0.25 / 2.25),
    # 相手が 0 なら, 条件の中で最も大きい値で割る
    ("p >= 0", {"p": [-1e-5, 388.0, 339.0]}, {}, 1e-5 / 388),
    ("0 <= p", {"p": [-1e-5, 388.0, 339.0]}, {}, 1e-5 / 388),
    ("x >= 0", {"x": -3.0}, {}, 1.0),
    # どの値もほぼ 0 なら, 割合を決めない
    ("x >= 0", {"x": -1e-8}, {}, None),
    ("a - b == 0", {"a": 3e-7, "b": 1e-7}, {}, None)
])
def test_share_is_relative_to_compared_values(
    formula: str, found: dict, known: dict, wanted: Optional[float]
) -> None:
    """
    破った量を, 式の左と右の値の大きさで割ることを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    found: dict
        求まった値
    known: dict
        決まっている値
    wanted: Optional[float]
        割合

    Returns
    ----------
    None
    """
    share = share_of(formula, found, known)
    assert share == (wanted if wanted is None else (
        pytest.approx(wanted, rel=1e-2)
    ))


@pytest.mark.parametrize(("formula", "wanted"), [
    ("x * y = 500", 500), ("500 = x * y", 500), ("x * y - 500 = 0", 500),
    ("500 - x * y >= 0", 500), ("-(x * y - 500) = 0", 500),
    ("2 * (x * y - 量) / 4 = 0", 250), ("積 - 量 = 0", 500),
    ("差 = 0", 500), ("x + 2 = y + 5", 3), ("x * y <= 量 - 100", 400),
    # 要素ごとに違う量と, 量を書いていない所
    ("p <= 上限", [600, 400, math.inf]),
    ("cat(x, y) = 上限[:2]", [600, 400]),
    # 差の中に書いた量は, 求める値の大きさで決まり, 条件の量にはならない
    ("(x - 3)^2 = 0", math.inf), ("x = y", math.inf), ("x = 0", math.inf),
    ("500 / x = y", math.inf), ("x = sin(pi)", math.inf),
    ("x * y = 500 * t", math.inf)
])
def test_written_amount_is_read(formula: str, wanted: Any) -> None:
    """
    条件に書いた量を, 片側に寄せても数を掛けても読めることを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    wanted: Any
        書いた量 (無ければ無限大)

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"x": {"low": 1, "high": 9}, "y": {"low": 1, "high": 9},
                     "p": {"shape": [3], "low": 0, "high": 900}},
        "constants": {"量": 500, "上限": [600, 400, 0]},
        "values": {"積": "x * y", "差": "積 - 量"},
        "terms": {"条件": {"formula": formula.replace(" t", " progress")}}
    })
    joint = joint_of(composition, None, 0)
    amount = composition.written("条件", composition.scope(joint, {}))
    assert amount.squeeze().tolist() == wanted


@pytest.mark.parametrize(("formula", "values"), [
    ("a == b", {}), ("a - b == 0", {}), ("0 = b - a", {}),
    ("-(b - a) - 0 == 0", {}), ("差 == 0", {"差": "a - b"}),
    ("2 * (a - b) / 4 = 0", {}), ("(a - b) * c = 0", {"c": "1 + 2"})
])
def test_moved_terms_keep_the_share(formula: str, values: dict) -> None:
    """
    同じ等式は, 片側へ寄せても, 数を掛けても, 割合がほぼ変わらない (2 倍まで)
    ことを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    values: dict
        途中の量

    Returns
    ----------
    None
    """
    share = share_of(formula, {"a": 1000.0, "b": 1001.0}, values=values)
    assert 0.99 / 2001 < share < 1.01 / 1001


# 棒の温度. 端が 0 で, 2 階の差分が熱の量と釣り合う
GRID = torch.linspace(0, 1, 21)
BAR = torch.sin(torch.pi * GRID)
# 頂点どうしの流れ. 入る量と出る量がどの頂点でも等しい
FLOW = torch.tensor([[0.0, 3.0, 1.0], [2.0, 0.0, 3.0], [2.0, 2.0, 0.0]])


@pytest.mark.parametrize(("formula", "found", "known"), [
    ("sum(w) = 0", {"w": [0.5, 0.3, 0.2, -0.1, -0.4, -0.5]}, {}),
    ("mean(w) = 0", {"w": [0.5, 0.3, 0.2, -0.1, -0.4, -0.5]}, {}),
    ("u[0] = 0", {"u": BAR}, {}),
    # 式の右が 0 の所と, 丸めで 0 にならない所 (sin(2 * pi) など)
    ("k * (u[2:] - 2 * u[1:-1] + u[:-2]) = f[1:-1]", {"u": 0 * BAR + 1.0},
     {"k": 400.0, "f": [0.0] * 21}),
    ("u = sin(2 * pi * x)", {"u": torch.sin(2 * torch.pi * GRID)},
     {"x": GRID.tolist()}),
    ("conv(u, r) = 0", {"u": 2 + GRID.reshape(1, 1, 21)},
     {"r": [[[1.0, -2.0, 1.0]]]}),
    ("diff(u) = 0", {"u": 0 * BAR + 1.0}, {}),
    ("A @ v = 0", {"v": [1.0, 1.0, 1.0]},
     {"A": [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [1.0, 1.0, -2.0]]}),
    ("sum(q, dim=1) - sum(q, dim=0) = 0", {"q": FLOW + 0.0}, {}),
    ("einsum('ij->i', q) - einsum('ij->j', q) = 0", {"q": FLOW + 0.0}, {})
])
def test_balance_is_kept_with_small_errors(
    formula: str, found: dict, known: dict
) -> None:
    """
    右が 0 の釣り合いの式は, 打ち消し合う前の値の大きさで割ることを確かめる関
    数. 少しのずれでは割合が小さく, 大きくずれると割合も大きい

    Parameters
    ----------
    formula: str
        満たす式
    found: dict
        釣り合う値
    known: dict
        決まっている値

    Returns
    ----------
    None
    """
    (name, value), = found.items()
    value = torch.as_tensor(value)
    noise = torch.zeros(value.numel())
    noise[:2] = 1.0
    for step, low, high in ((1e-5, 1e-8, 1e-4), (0.5, 0.02, 2.0)):
        moved = value + step * noise.reshape(value.shape)
        assert low < share_of(formula, {name: moved}, known) < high


@pytest.mark.parametrize(("kept", "plain"), [
    ("sum(q, dim=1, keepdim=True) = 4", "sum(q, dim=1) = 4"),
    ("q / sum(q, dim=1, keepdim=True) <= 0.5",
     "q / reshape(sum(q, dim=1), 3, 1) <= 0.5"),
    ("mean(q, dim=0, keepdim=True) - 1 = 0", "mean(q, dim=0) - 1 = 0"),
    ("sum(q - 1, keepdim=True) = 0", "sum(q - 1) = 0")
])
def test_kept_axes_have_the_same_share(kept: str, plain: str) -> None:
    """
    まとめた軸を長さ 1 で残す条件でも, 残さない条件と同じ割合になることを確か
    める関数

    Parameters
    ----------
    kept: str
        軸を残す条件
    plain: str
        軸を残さない, 同じ意味の条件

    Returns
    ----------
    None
    """
    share = share_of(kept, {"q": FLOW})
    assert share > 0
    assert share == pytest.approx(share_of(plain, {"q": FLOW}))


def test_shared_values_are_sized_once() -> None:
    """
    前の量を 2 回ずつ使う途中の量が続いても, 計算が増え続けないことを確かめる
    関数 (使うたびに計算し直すと, 40 段では終わらない)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {"s0": "x - y"}
    values.update({f"s{i}": f"(s{i - 1} + s{i - 1}) / 2"
                   for i in range(1, 41)})
    share = share_of("s40 = 0", {"x": 1.0, "y": 1.001}, values=values)
    assert share == pytest.approx(1e-3 / 2.001, rel=0.02)


def test_equation_is_divided_by_the_largest_point() -> None:
    """
    座標の点ごとに計算する方程式は, 値が 0 を横切る点でも, 全ての点の大きさで割
    ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "places": {"x": [0, 1]}, "models": {"u": {"inputs": ["x"]}},
        "terms": {"条件": {"formula": "x + 0.01 = x"},
                  "学ぶ": {"formula": "mean(u^2)"}}
    })
    joint = joint_of(composition, {"u": Net(1, 1)}, 0)
    scope = composition.scope(joint, {"x": torch.linspace(0, 1, 11)[:, None]})
    assert composition.breach_shares(scope) == {
        "条件": pytest.approx(0.01, rel=0.02)
    }


def test_random_conditions_do_not_change_other_values() -> None:
    """
    乱数を引く条件の割合を計算しても, 後で測る値が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "unknowns": {"p": {}}, "values": {"揺れ": "p + normal(3)"},
        "terms": {"条件": {"formula": "揺れ + normal(3) <= 0"}},
        "measures": {"量": {"formula": "mean(normal(100))"}}
    })
    joint = joint_of(composition, None, 0)
    scope = composition.scope(joint, {}, composition.generator("test"))
    composition.breaches(scope)
    before = scope.generator.get_state()
    share = composition.breach_shares(scope)["条件"]
    assert share is not None and share >= 0
    assert torch.equal(scope.generator.get_state(), before)
    found = [totals_of(composition, joint, loaders_of(composition)["test"],
                       "test", torch.device("cpu")) for _ in range(2)]
    assert found[0] == found[1]


def test_share_is_saved_in_the_result(tmp_path: Path) -> None:
    """
    式ごとの値の表に, 満たす式だけの割合が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, LAYOUT, epochs=2)
    table = next(item for item in load_evaluations(run_dir)
                 if item["name"] == "terms")
    rows = {row["name"]: row for row in table["rows"]}
    assert rows["近さ"]["worst_share"] is None
    row = rows["間隔"]
    assert 0 <= row["worst_share"] <= 1
    assert (row["worst_share"] > 0) == (row["worst"] > 0)
    assert "worst_share" in table["description"]


# 式に書いた数, 決まっている値, 求める値, 微分を使う条件
CONDITIONS = [
    "w >= 1", "w <= limit", "w <= table", "w[0] = 0", "1 <= mean(w)",
    "diff(w) >= 0.1", "d(g(x), x) = limit * d(g(x), x, x)"
]


def compared(formula: str) -> tuple[Composition, Any]:
    """
    条件を 1 つだけ持つ課題を作る関数

    Parameters
    ----------
    formula: str
        満たす式

    Returns
    ----------
    composition: Composition
        課題
    joint: Any
        求める値とモデル
    """
    composition = Composition({
        "places": {"x": [0, 1]}, "constants": {"limit": 0.5, "table": [1, 2]},
        "unknowns": {"w": {"shape": [2]}}, "models": {"g": {}},
        "terms": {"条件": {"formula": formula}}
    })
    torch.manual_seed(0)
    joint = joint_of(composition, {"g": Net(1, 1)}, 0)

    return composition, joint


@pytest.mark.parametrize("formula", CONDITIONS)
def test_sizes_are_on_the_device_of_values(formula: str) -> None:
    """
    式に書いた数の大きさも, ほかの値と同じ機器に置くことを確かめる関数. GPU の
    無い環境でも確かめられるように, 計算する機器を meta (形だけの機器) とする

    Parameters
    ----------
    formula: str
        満たす式

    Returns
    ----------
    None
    """
    composition, joint = compared(formula)
    loader = loaders_of(composition)["test"]
    with torch.enable_grad():
        scope = composition.scope(joint, composition.prepared(
            joint, next(iter(loader)), composition.generator("test")
        ))
        scope.device = torch.device("meta")
        tree = composition.terms["条件"].formula.tree
        for side in (tree.left, tree.comparators[0]):
            size = Sizer(scope, composition.book.rows).size(side, False)
            assert size.device == scope.device


@needs_mps
@pytest.mark.parametrize("formula", CONDITIONS)
def test_share_is_the_same_on_gpu(formula: str) -> None:
    """
    GPU で計算しても, 条件を破った割合が cpu で計算したときと同じになることを
    確かめる関数

    Parameters
    ----------
    formula: str
        満たす式

    Returns
    ----------
    None
    """
    composition, joint = compared(formula)
    loader, totals = loaders_of(composition)["test"], []
    for device in map(torch.device, ("cpu", "mps")):
        composition.fixed = move_to_device(composition.fixed, device)
        totals.append(totals_of(composition, joint.to(device), loader, "test",
                                device))
    for part, wanted in totals[0].items():
        assert totals[1][part] == pytest.approx(wanted, rel=1e-3, abs=1e-5)


@pytest.mark.parametrize(("written", "weight"), [
    ({"formula": "dist(p) >= 1", "weight": 10}, 10),
    ({"formula": "0.001 * (dist(p) >= 1)"}, 0.001),
    ({"formula": "dist(p) >= 1"}, None),
    ({"formula": "dist(p) >= 1", "weight": 1}, None)
], ids=["item", "formula", "none", "one"])
def test_weight_is_saved_in_the_result(
    tmp_path: Path, written: dict, weight: Optional[float]
) -> None:
    """
    式ごとの値は重みを掛ける前のものなので, 重みのある課題では, 重みも表とログに
    残し, 無い課題では今までどおりの表になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    written: dict
        満たす式の書き方
    weight: Optional[float]
        残る重み (残さない課題では None)

    Returns
    ----------
    None
    """
    terms = {**LAYOUT["terms"], "間隔": written}
    composer, run_dir = learn(tmp_path, {**LAYOUT, "terms": terms}, epochs=2)
    table = next(item for item in load_evaluations(run_dir)
                 if item["name"] == "terms")
    rows = {row["name"]: row for row in table["rows"]}
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    if weight is None:
        assert "weight" not in table["columns"]
        assert "weight" not in table["description"]
        assert "を掛ける前の値" not in log
        return
    assert {name: row["weight"] for name, row in rows.items()} == {
        "近さ": 1, "間隔": weight
    }
    assert "重みを掛ける前の値" in table["description"]
    lines = [line for line in log.splitlines() if "を掛ける前の値" in line]
    assert len(lines) == 1
    assert "間隔: " in lines[0] and f"重み {weight:g} を掛ける前" in lines[0]

    # 表の値は, 破った量の 2 乗の平均のまま
    place = composer.model.unknowns.actual()["p"].detach()
    short = (1 - torch.pdist(place)).clamp_min(0)
    assert rows["間隔"]["value"] == pytest.approx(
        float((short ** 2).mean()), rel=1e-3
    )
