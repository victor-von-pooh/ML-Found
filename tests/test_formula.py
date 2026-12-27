import math
import subprocess
import sys
from typing import Callable

import pytest
import torch
from torch import nn, optim

from ml_found.formula import COMPUTERS, Formula, Scope
from ml_found.formula_syntax import (
    FUNCTIONS, FormulaError, clean_text, formula_error, formula_names,
    parse_formula, relation_of, split_weight
)


class Field(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Field, self).__init__()

        # 座標 2 つから値 1 つを返す層の定義
        self.layers = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, values: dict) -> dict:
        """
        座標から u を計算する関数

        Parameters
        ----------
        values: dict
            x と t を持つ値

        Returns
        ----------
        outputs: dict
            u の値
        """
        outputs = {"u": self.layers(torch.cat([values["x"], values["t"]], 1))}

        return outputs


def value_of(text: str, **values: object) -> torch.Tensor:
    """
    式を渡した値で計算する関数

    Parameters
    ----------
    text: str
        式
    values: object
        名前ごとの値

    Returns
    ----------
    value: torch.Tensor
        式の値
    """
    value = Formula(text).value(Scope(values))

    return value


def solve(
    texts: list[str], parameters: list, scope_of: Callable, steps: int,
    rate: float
) -> Scope:
    """
    式の合計を小さくする関数

    Parameters
    ----------
    texts: list[str]
        重みを付けた式
    parameters: list
        動かす値
    scope_of: Callable
        1 歩ごとの Scope を返す関数
    steps: int
        歩数
    rate: float
        学習率

    Returns
    ----------
    scope: Scope
        最後の Scope
    """
    terms = [split_weight(text) for text in texts]
    terms = [(weight, Formula(text)) for weight, text in terms]
    optimizer = optim.Adam(parameters, rate)
    for _ in range(steps):
        scope = scope_of()
        loss = sum(weight * term.value(scope) for weight, term in terms)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return scope


def test_heat_equation_from_formulas() -> None:
    """
    熱の方程式を, 方程式と端の条件の式だけで解けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    model = Field()

    def scope_of() -> Scope:
        # 範囲の中の点を毎回引く
        points = {name: torch.rand(128, 1, requires_grad=True)
                  for name in ("x", "t")}
        return Scope({**points, "D": 0.1}, model, ("u",))

    scope = solve([
        "d(u, t) = D * d(u, x, x)",
        "10 * (at(u, t=0) == sin(π * x))",
        "10 * mean(at(u, x=0)^2)", "10 * mean(at(u, x=1)^2)"
    ], list(model.parameters()), scope_of, 900, 5e-3)

    # 厳密解との相対誤差
    exact = "exp(-D * pi^2 * t) * sin(pi * x)"
    error = Formula(f"norm(u - {exact}) / norm({exact})").value(scope)
    assert error.item() < 0.08


def test_spaced_layout_from_formulas() -> None:
    """
    8 つの点を, 間隔を 1 以上あけて近くに置く配置を, 費用と条件の式だけで
    求められることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    place = nn.Parameter(2 * torch.randn(8, 2))
    before = value_of("mean(dist(p))", p=place).item()
    solve(["mean(dist(p))", "1000 * (dist(p) >= 1)"], [place],
          lambda: Scope({"p": place}), 800, 2e-2)
    assert value_of("min(dist(p))", p=place).item() > 0.98
    assert value_of("mean(dist(p))", p=place).item() < before


def test_complex_matrix_from_formulas() -> None:
    """
    位相を回す複素数の行列を, 差の式だけで求められることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    answer, x = torch.randn(4, 4, dtype=torch.cfloat), torch.randn(
        64, 4, dtype=torch.cfloat
    )
    weight = nn.Parameter(torch.zeros(4, 4, dtype=torch.cfloat))
    solve(["mse(x @ w, y)"], [weight],
          lambda: Scope({"x": x, "w": weight, "y": x @ answer}), 600, 3e-2)
    assert value_of("max(abs(w - a))", w=weight, a=answer).item() < 1e-2


@pytest.mark.parametrize("text", [
    "x.data", "x.__class__", "__import__('os')", "(lambda: 1)()", "[1, 2]",
    "[i for i in x]", "x if x else y", "'a'", "True", "None", "a and b",
    "not a", "foo(x)", "mean(x", "sum(x, axis=0)", "0 < x < 1", "2x",
    "sqrt(x, 2)", "at(u)", "x[y.z]", "x := 3", "f'{x}'", "mean(*x)",
    "mean(**x)", "d(u)", "mean(x, dim=y)", "a in b", "a is b", "a != b", "",
    "1; 2", "x\ny", "(" * 60 + "x" + ")" * 60 + "+" + "-" * 60 + "x",
    "+".join("x" * 900)
])
def test_unusable_formulas_are_refused(text: str) -> None:
    """
    式として使えない書き方を, 計算の前に理由を付けて断ることを確かめる関数

    Parameters
    ----------
    text: str
        断る式

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="。$"):
        parse_formula(text)


@pytest.mark.parametrize(("text", "part"), [
    ("mean(v)", "v という名前がありません"),
    ("mean(tempreature)", "近い名前: temperature"),
    ("at(u, u=0)", "at で使えるのは座標の名前だけ"),
    ("d(u, x + t)", "d で使えるのは座標の名前だけ"),
    ("menn(u)", "近い名前の関数: mean"),
])
def test_names_are_checked_before_training(text: str, part: str) -> None:
    """
    無い名前と使えない座標を, 計算の前に伝えることを確かめる関数

    Parameters
    ----------
    text: str
        直す所のある式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    names = ["x", "t", "u", "temperature"]
    assert part in formula_error(text, names, ["x", "t"])
    assert formula_error("d(u, x, x) = at(u, t=0) + pi", names,
                         ["x", "t"]) is None


def test_signs_and_weights_are_read() -> None:
    """
    数式の記号の読み替え, 重み, 比べる記号, 使う名前を読めることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert clean_text("d(u, t) = at(u, x=0)²") == "d(u, t) == at(u, x=0)**2"
    assert clean_text("a ≤ b") == "a <= b"
    assert clean_text("a >= b") == "a >= b"
    assert split_weight("10 * mean(u)") == (10.0, "mean(u)")
    assert split_weight("2 * a * b") == (2.0, "a * b")
    assert split_weight("5 * (a == b)") == (5.0, "a == b")
    assert split_weight("a * 10") == (1.0, "a * 10")
    assert relation_of(parse_formula("a > b")) == ">="
    assert relation_of(parse_formula("mean(a > b)")) is None
    assert formula_names(parse_formula("at(d(u, x), t=0) * pi")) == [
        "t", "u", "x"
    ]


@pytest.mark.parametrize(("text", "values", "part"), [
    ("mean(a - b)", {"a": torch.ones(4, 1), "b": torch.ones(4)}, "形が合い"),
    ("mse(a, b)", {"a": torch.ones(4, 1), "b": torch.ones(4)}, "形が違い"),
    ("mean(a @ b)", {"a": torch.ones(4, 3), "b": torch.ones(4)}, "4 × 3"),
    ("a", {"a": torch.ones(4)}, "1 つの数になりません"),
    ("sum(a)", {"a": torch.ones(2, dtype=torch.cfloat)}, "複素数です"),
    ("sum(a[b])", {"a": torch.ones(2), "b": torch.ones(2)}, "整数か"),
    ("mean(d(a, b))", {"a": torch.ones(2), "b": torch.ones(2)}, "微分できる"),
])
def test_wrong_shapes_are_told(text: str, values: dict, part: str) -> None:
    """
    形の合わない計算を, 別の件どうしを混ぜて続けずに断ることを確かめる関数

    Parameters
    ----------
    text: str
        式
    values: dict
        名前ごとの値
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part):
        value_of(text, **values)


def test_every_function_is_listed_and_computed() -> None:
    """
    画面に出す関数の表と, 計算できる関数がそろうことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(COMPUTERS) | {"at"} == set(FUNCTIONS)
    a, b = torch.rand(3, 3) + 0.1, torch.rand(3, 3) + 0.1
    c = torch.complex(a, b)
    samples = {
        "mean": (a.mean(), "mean(a)"),
        "sum": (a.sum(1)[0], "sum(a, dim=1)[0]"),
        "prod": (a.prod(), "prod(a)"), "var": (a.var(), "var(a)"),
        "max": (torch.maximum(a, b).sum(), "sum(max(a, b))"),
        "min": (a.min(), "min(a)"), "norm": (a.norm(), "norm(a)"),
        "abs": (c.abs().sum(), "sum(abs(c))"),
        "angle": (c.angle().sum(), "sum(angle(c))"),
        "polar": (c.real.sum(), "sum(real(polar(abs(c), angle(c))))"),
        "fft": (torch.tensor(0.0), "max(abs(ifft(fft(c)) - c))"),
        "fft2": (c.abs().square().sum(), "sum(abs(fft2(c))^2)"),
        "ce": (nn.CrossEntropyLoss()(a, torch.tensor([0, 2, 1])), "ce(a, k)"),
        "det": (torch.linalg.det(a), "det(a)"),
        "inv": (torch.tensor(3.0), "trace(a @ inv(a))"),
        "kl": (torch.tensor(0.0), "kl(a, a)"),
        "gauss_kl": (torch.tensor(0.0), "gauss_kl(z, z)"),
        "chamfer": (torch.tensor(0.0), "chamfer(a, a)"),
        "cosine": (torch.tensor(1.0), "mean(cosine(a, 2 * a))"),
        "clip": (a.clamp(0.3, 0.5).sum(), "sum(clip(a, 0.3, 0.5))"),
        "where": (a[a > b].sum(), "sum(where(a > b, a, 0))"),
        "count": ((a > b).sum().float(), "count(a > b)"),
        "roll": (a.roll(1, 0)[0].sum(), "sum(roll(a, 1, dim=0)[0])"),
        "route": (b[[2, 0, 1], [0, 1, 2]].sum(), "sum(b[k, roll(k, 1)])"),
    }
    values = {"a": a, "b": b, "c": c, "z": torch.zeros(3, 3)}
    for name, (wanted, text) in samples.items():
        order = torch.tensor([2, 0, 1] if name == "route" else [0, 2, 1])
        if name == "route":
            wanted = b[order, order.roll(1)].sum()
        found = value_of(text, **values, k=order)
        assert found.item() == pytest.approx(wanted.item(), abs=1e-4), name


def test_gradient_stays_finite_at_same_points() -> None:
    """
    同じ場所の点と 0 の長さでも, 勾配が有限になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    place = torch.zeros(3, 2, requires_grad=True)
    (value_of("sum(dist(p))", p=place) + value_of("norm(p)", p=place)
     + value_of("mse(p, 0)", p=place)).backward()
    assert torch.isfinite(place.grad).all()


def test_syntax_is_read_without_torch() -> None:
    """
    書き方の確認だけなら, PyTorch を読み込まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from ml_found.formula_syntax import formula_error; "
        "assert formula_error('mean(u)', ['u']) is None"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_constant_power_does_not_hang() -> None:
    """
    数だけの大きなべき乗で, 計算が終わらなくならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="計算できません"):
        value_of("9**9**9**9")
    assert value_of("2**3").item() == 8
    assert value_of("cos(pi)").item() == pytest.approx(math.cos(math.pi))
