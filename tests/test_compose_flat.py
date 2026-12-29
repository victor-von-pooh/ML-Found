"""
いつも平均を答えたときの値を, 学習した後の値と並べて実験に残すテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import torch
from torch import nn

from ml_found import load_evaluations
from ml_found.compose import Composition, flat
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.flat import flat_values
from test_compose import evaluation, learn

# データの件数
ROWS = 30


class Net(nn.Module):
    def __init__(
        self, size: int, shape: tuple[int, ...] = (), whole: bool = False
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Net, self).__init__()

        # 1 件分の答えの形と, 複素数を答えるかを保存
        self.shape = shape
        self.whole = whole

        # 層の定義
        count = torch.Size(shape).numel()
        self.layers = nn.Linear(size, count * (1 + whole))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        答えを計算する関数

        Parameters
        ----------
        x: torch.Tensor
            入力 (先頭の軸に件が並ぶ)

        Returns
        ----------
        answer: torch.Tensor
            答え
        """
        answer = self.layers(x.flatten(1))
        if self.whole:
            answer = torch.complex(*answer.chunk(2, dim=1))
        answer = answer.reshape(len(x), *self.shape)

        return answer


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
        名前から値. x は受け取る値, y は 2 列の正解, image は場所ごとに平均の
        違う画像, wave は複素数, seen は 1 件ごとの印, scale は 1 件ごとの重み
    """
    generator = torch.Generator().manual_seed(seed)
    draw = torch.randn(count, 40, generator=generator)
    places = torch.arange(16).reshape(1, 4, 4) / 4
    data = {
        "x": draw[:, :3], "y": 5 + 2 * draw[:, 3:5],
        "image": places + 0.3 * draw[:, 5:21].reshape(count, 1, 4, 4),
        "wave": torch.complex(draw[:, 21:24] + 3, draw[:, 24:27] - 1),
        "seen": (draw[:, 27:29] > -0.3).float(),
        "scale": draw[:, 29:30].exp(),
        "even": torch.full((count, 2), 7.0) + 1e-5 * draw[:, 30:32]
    }

    return data


# それぞれのモデルの, 1 件分の答えの形
SHAPES = {"f": (2,), "絵": (1, 4, 4), "波": (3,), "列": (1,), "g": (2,)}


def measured(
    formula: str, batch: int = 7, values: Optional[dict] = None, **rest: object
) -> tuple[dict, int]:
    """
    1 つの式を小さくする課題で, いつも平均を答えたときの値を計算する関数

    Parameters
    ----------
    formula: str
        小さくする式
    batch: int = 7
        1 回に渡す件数
    values: Optional[dict] = None
        途中の量
    **rest: object
        定義のほかの項目

    Returns
    ----------
    found: tuple[dict, int]
        式の名前から値と, 件数
    """
    models = {name: {} for name in SHAPES}
    composition = Composition({
        "models": {**models, **rest.pop("models", {})},
        "values": values or {}, "terms": {"式": {"formula": formula}}, **rest
    })
    networks = {name: Net(3, shape, name == "波")
                for name, shape in SHAPES.items()}
    data = rows()
    joint = joint_of(composition, networks, 0)
    loader = loaders_of(composition, {"train": data, "valid": data},
                        batch)["valid"]
    found = flat_values(composition, joint, loader, "valid",
                        torch.device("cpu"), [*data])

    return found


def weighed(target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """
    場所ごとの, 重みの付いた件の平均を計算する関数

    Parameters
    ----------
    target: torch.Tensor
        正解 (先頭の軸に件が並ぶ)
    weight: torch.Tensor
        重み

    Returns
    ----------
    mean: torch.Tensor
        平均
    """
    return (weight * target).sum(dim=0) / weight.expand_as(target).sum(dim=0)


D = rows()
SPREAD = D["y"] - D["y"].mean(dim=0)
SEEN = D["y"] - weighed(D["y"], D["seen"])
SCALED = D["y"] - weighed(D["y"], D["scale"])


@pytest.mark.parametrize("formula, values, expected", [
    ("mse(f(x), y)", {}, SPREAD.square().mean()),
    ("mse(y, f(x))", {}, SPREAD.square().mean()),
    ("mean((f(x) - y)^2)", {}, SPREAD.square().mean()),
    ("mean(abs(f(x) - y)^2)", {}, SPREAD.square().mean()),
    # 平方根と, 学習で変わらない値を掛けた式
    ("3 * sqrt(mean((f(x) - y)^2)) / 2", {"半分": "0.5"},
     1.5 * SPREAD.square().mean().sqrt()),
    # 名前を付けた答え, 差, 差の 2 乗
    ("mean(ずれ^2)", {"答え": "f(x)", "ずれ": "答え - y"},
     SPREAD.square().mean()),
    ("mean(悪さ)", {"答え": "f(x)", "悪さ": "(答え - y)^2"},
     SPREAD.square().mean()),
    # 差の絶対値も, 中央の値でなく平均を答えたときの値
    ("mae(f(x), y)", {}, SPREAD.abs().mean()),
    ("mean(abs(f(x) - y))", {}, SPREAD.abs().mean()),
    ("mean(norm(f(x) - y, dim=1))", {}, SPREAD.norm(dim=1).mean()),
    # 件ごとの印と重み. 平均にも同じ印と重みを使う
    ("sum(seen * (f(x) - y)^2) / sum(seen)", {}, None),
    ("mean(seen * (f(x) - y)^2)", {},
     (D["seen"] * SEEN.square()).mean()),
    ("mean((seen * (f(x) - y))^2)", {}, (D["seen"] * SEEN).square().mean()),
    ("mse(seen * f(x), seen * y)", {}, (D["seen"] * SEEN).square().mean()),
    ("mse(where(seen > 0, f(x), 0), where(seen > 0, y, 0))", {},
     (D["seen"] * SEEN).square().mean()),
    ("mean(where(seen > 0, (f(x) - y)^2, 0))", {},
     (D["seen"] * SEEN.square()).mean()),
    ("mean(scale * (f(x) - y)^2)", {},
     (D["scale"] * SCALED.square()).mean()),
    # 画像は画素ごとの平均. 複素数は実部と虚部のそれぞれの平均
    ("mse(絵(x), image)", {},
     (D["image"] - D["image"].mean(dim=0)).square().mean()),
    ("mean(abs(波(x) - wave)^2)", {},
     (D["wave"] - D["wave"].mean(dim=0)).abs().square().mean()),
    # 計算した正解
    ("mse(f(x), y^2)", {},
     (D["y"].square() - D["y"].square().mean(dim=0)).square().mean())
])
def test_mean_answer_is_measured(
    formula: str, values: dict, expected: Optional[torch.Tensor]
) -> None:
    """
    いつも平均を答えたときの値は, 場所ごとの平均から手で計算した値と合う. 1 回に
    渡す件数を変えても変わらない
    """
    if expected is None:
        # 印の数で割る式は 1 回分ごとに計算するので, 全件を一度に渡す
        found, count = measured(formula, ROWS, values)
        expected = (D["seen"] * SEEN.square()).sum() / D["seen"].sum()
    else:
        batch = ROWS if "sqrt" in formula else 7
        found, count = measured(formula, batch, values)
    assert (found, count) == ({"式": pytest.approx(float(expected), 1e-4)},
                              ROWS)
    if "sqrt" not in formula and "sum" not in formula:
        assert measured(formula, ROWS, values)[0]["式"] == pytest.approx(
            found["式"], 1e-4
        )


def test_mean_of_each_place_is_smaller_than_one_mean() -> None:
    """
    場所ごとに平均の違う画像では, 全体で 1 つの平均を答えるより小さい値になる
    """
    found, _ = measured("mse(絵(x), image)")
    one = (D["image"] - D["image"].mean()).square().mean()
    assert found["式"] < 0.1 * float(one)


@pytest.mark.parametrize("formula, values, rest", [
    # 正解の無い式. 方程式, 報酬, 大きさだけを小さくする式
    ("mean(d(列(x), x)^2)", {}, {}),
    ("-mean(f(x))", {}, {}),
    ("mean(f(x)^2)", {}, {}),
    ("mean((f(x) - 3)^2)", {}, {}),
    # 差の両側とも学習で変わる式
    ("mse(f(x), g(x))", {}, {}),
    ("mse(f(x), y * g(x))", {}, {}),
    # 初めからいつも同じ値を答える, 求める値
    ("mean((中心 - y)^2)", {}, {"unknowns": {"中心": {"shape": [2]}}}),
    # 正解がどの件もほとんど同じ
    ("mse(f(x), even)", {}, {}),
    # 確率を当てる式
    ("bce(f(x), seen)", {}, {}),
    # 答えの形に件の軸が無い
    ("mse(mean(f(x)), y)", {}, {}),
    # 等号の条件
    ("f(x) = y", {}, {})
])
def test_formula_without_an_answer_is_skipped(
    formula: str, values: dict, rest: dict
) -> None:
    """
    正解との差を小さくする式でないものと, 正解がほとんど同じものは計算しない
    """
    assert measured(formula, values=values, **rest)[0] == {}


def test_nearly_same_answers_are_skipped_only_when_tiny() -> None:
    """
    正解の散らばりが大きさの 0.1% より大きければ計算する
    """
    spread = "mse(f(x), 7 + {} * (y - 5) / 2)"
    assert measured(spread.format("0.0001"))[0] == {}
    assert measured(spread.format("0.03"))[0]["式"] == pytest.approx(
        float(SPREAD.square().mean()) * 0.015 ** 2, 1e-2
    )


def test_frozen_model_gives_the_answer() -> None:
    """
    固定したモデルの出力は正解として使い, 後から追いかけるモデルの出力は使わない
    """
    formula = "mse(f(x), g(x))"
    assert measured(formula, models={"g": {"frozen": True}})[0]["式"] > 0
    assert measured(formula, models={"g": {"follows": "f"}})[0] == {}


@pytest.mark.parametrize("formula, values", [
    ("mse(f(x), 当てる)", {"当てる": "5 + noise(y)"}),
    ("mse(f(x + 0.1 * noise(x)), 当てる)", {"当てる": "5 + noise(y)"}),
    ("mse(f(x), 5 + noise(y))", {})
])
def test_drawn_answer_is_the_same_for_every_calculation(
    formula: str, values: dict
) -> None:
    """
    乱数で作る正解でも, 同じ正解から平均を求めて比べる. 違う正解の平均と比べる
    と, 平均を答えたときの値が, 正解の散らばりからずれる
    """
    first, second = (measured(formula, values=values)[0]["式"]
                     for _ in range(2))
    assert first == second and 0.6 < first < 1.3


def test_steady_model_is_never_better() -> None:
    """
    いつも同じ値を答えるモデルの値は, 平均を答えたときの値より小さくならない
    """
    for formula in ("mse(f(x), 当てる)", "mean(scale * (f(x) - 当てる)^2)"):
        composition = Composition({
            "models": {"f": {}}, "values": {"当てる": "y + noise(y)"},
            "terms": {"式": {"formula": formula}}
        })
        network, data = Net(3, (2,)), rows()
        nn.init.zeros_(network.layers.weight)
        nn.init.constant_(network.layers.bias, 5.0)
        joint = joint_of(composition, {"f": network}, 0)
        loader = loaders_of(composition, {"train": data, "valid": data},
                            7)["valid"]
        place = torch.device("cpu")
        after = totals_of(composition, joint, loader, "valid", place)
        found, _ = flat_values(composition, joint, loader, "valid", place,
                               [*data])
        assert found["式"] <= after["values"]["式"] < 1.5 * found["式"]


def test_targets_are_not_gathered(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    正解を溜めず, 1 件分の大きさの合計だけを持つ
    """
    kept, learned = [], flat.Mean.learn

    def watched(self: flat.Mean, *args: object) -> None:
        """
        足した後に持っている値の数を数える関数

        Parameters
        ----------
        self: flat.Mean
            平均を求めるもの
        *args: object
            learn の引数

        Returns
        ----------
        None
        """
        learned(self, *args)
        kept.append(sum(value.numel() for value in vars(self).values()
                        if torch.is_tensor(value))
                    + sum(slope.numel() for slope in self.slopes))

    monkeypatch.setattr(flat.Mean, "learn", watched)
    measured("mse(絵(x), image)", 3)
    assert kept == [2 * 16] * 10


def definition(formula: str = "mse(f(x), y)", **rest: object) -> dict:
    """
    正解を当てる課題の定義を返す関数

    Parameters
    ----------
    formula: str = "mse(f(x), y)"
        小さくする式
    **rest: object
        定義のほかの項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    return {"models": {"f": {}}, "terms": {"ずれ": {"formula": formula}},
            **rest}


def test_table_has_every_split(tmp_path: Path) -> None:
    """
    検証, テスト, 学習の行を並べる. 学習した後の値は, ほかの表と記録の値と同じ
    """
    tensors = {"train": rows(40, 1), "valid": rows(24, 2), "test": rows(20, 3)}
    composer, run_dir = learn(tmp_path, definition(), {"f": Net(3, (2,))},
                              tensors=tensors, epochs=3, batch_size=8)
    found = evaluation(run_dir, "flat")
    valid, test, train = found["rows"]
    assert [(row["name"], row["split"], row["count"])
            for row in found["rows"]] == [
        ("ずれ", "valid", 24), ("ずれ", "test", 20), ("ずれ", "train", None)
    ]
    for row in (valid, test):
        target = tensors[row["split"]]["y"]
        assert row["flat"] == pytest.approx(float(
            (target - target.mean(dim=0)).square().mean()
        ), 1e-4)
    record = next(item for item in composer.history.records
                  if item["epoch"] == found["epoch"])
    assert valid["value"] == record["valid/ずれ"]
    assert (train["value"], train["flat"]) == (record["train/ずれ"], None)
    terms = evaluation(run_dir, "terms")["rows"]
    assert test["value"] == terms[0]["value"]
    assert "場所ごと" in found["description"]


def test_task_without_answers_has_no_table(tmp_path: Path) -> None:
    """
    正解の無い課題では, 表を書かない
    """
    _, run_dir = learn(tmp_path, definition("mean((f(x) - 1)^2)"),
                       {"f": Net(3, (2,))}, epochs=1,
                       tensors={"train": rows(), "valid": rows()})
    assert "flat" not in {item["name"] for item in load_evaluations(run_dir)}


def test_failure_does_not_stop_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    平均を答えたときの値を測れなくても, 学習の結果は残し, 理由を伝える
    """
    def broken(*_: object) -> None:
        """
        メモリが足りないときと同じ例外を出す関数

        Parameters
        ----------
        *_: object
            使わない引数

        Returns
        ----------
        None

        Raises
        ----------
        RuntimeError
            いつも
        """
        raise RuntimeError("out of memory")

    monkeypatch.setattr(flat, "flat_values", broken)
    _, run_dir = learn(tmp_path, definition(), {"f": Net(3, (2,))},
                       epochs=1, tensors={"train": rows(), "valid": rows()})
    names = {item["name"] for item in load_evaluations(run_dir)}
    assert "terms" in names and "flat" not in names
    text = "".join(path.read_text() for path in run_dir.rglob("*.log"))
    assert "平均を答えたときの値を測れませんでした: RuntimeError" in text
