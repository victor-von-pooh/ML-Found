"""
求める式 (models の行に formula と書いた, 形ごと探す式) のテスト.
元の式が分かっている値を作り, 見つけた式の値と比べる
"""

import re
import warnings
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch import nn

from ml_found.compose import Composition, definition_errors
from ml_found.compose.definition import joint_of
from ml_found.compose.finder import Finder
from ml_found.compose.laws import Law, percent_text, table_of
from test_compose import evaluation, learn

# 表の課題. 式を小分けにして探すように, 1 エポックの回数を少なくする
TABLE = {
    "models": {"f": {"inputs": ["x", "z"], "formula": {"budget": 1200}}},
    "terms": {"測った値": {"formula": "f(x, z) = y"}}, "steps": 3
}


def made_data(
    noise: float = 0.0, counts: tuple[int, ...] = (100, 40, 40),
    double: bool = False
) -> dict[str, dict[str, torch.Tensor]]:
    """
    y = 2.1 * x^2 / z の値を, 分割ごとに作る関数

    Parameters
    ----------
    noise: float = 0.0
        y に足す雑音の, 標準偏差に対する割合
    counts: tuple[int, ...] = (100, 40, 40)
        学習, 検証, テストの件数
    double: bool = False
        倍精度で作るか

    Returns
    ----------
    tensors: dict[str, dict[str, torch.Tensor]]
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    kind = torch.float64 if double else torch.float32
    tensors = {}
    for split, count in zip(("train", "valid", "test"), counts):
        x, z = 1 + 4 * torch.rand(2, count, 1, generator=generator,
                                  dtype=torch.float64)
        y = 2.1 * x ** 2 / z
        if noise:
            y = y + noise * y.std() * torch.randn(y.shape, generator=generator)
        tensors[split] = {name: value.to(kind) for name, value
                          in {"x": x, "z": z, "y": y}.items()}

    return tensors


def chosen_row(run_dir: Path) -> dict[str, Any]:
    """
    実験に書いた式の候補から, 結果に使った行を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    row: dict[str, Any]
        式, 長さ, 誤差など
    """
    row, = [row for row in evaluation(run_dir, "laws")["rows"]
            if row["chosen"]]

    return row


@pytest.mark.parametrize("double", [False, True])
def test_law_is_found_from_table(tmp_path: Path, double: bool) -> None:
    """
    測った表から元の式を見つけ, 結果とチェックポイントに残すかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    double: bool
        データを倍精度で渡すか (単精度では, 正しい式も丸めの分だけずれる)

    Returns
    ----------
    None
    """
    definition = {
        **TABLE, "measures": {"傾き": {
            "formula": "mean(abs(d(f(x, z), x) - 4.2 * x / z))"
        }}, "uses": {"予測": {"formula": "f(x, z)", "beside": ["y"]}}
    }
    finder, run_dir = learn(tmp_path, definition, tensors=made_data(
        double=double
    ), epochs=4)
    row = chosen_row(run_dir)
    assert row["exact"] and row["error"] < 1e-6 and row["size"] == 7
    assert finder.search.found and finder.search.tried < 1200
    assert finder.law.formula.text == row["formula"]

    # 学習のデータの範囲の外でも, 元の式と同じ値
    law = Law(["x", "z"], row["formula"])
    x, z = torch.tensor([20.0, 0.1]), torch.tensor([0.5, 30.0])
    torch.testing.assert_close(law(x=x, z=z), 2.1 * x ** 2 / z)

    # 式ごとの値と測る式は, 見つけた式での値. 比べる相手は平均を答える式
    terms = evaluation(run_dir, "terms")
    assert terms["baseline"] == "いつも平均を答える式"
    assert terms["rows"][0]["value"] < 1e-10
    assert terms["rows"][0]["value_baseline"] > 10
    assert evaluation(run_dir, "measures")["rows"][0]["傾き"] < 1e-5
    assert "全ての行に合います" in evaluation(run_dir, "laws")["description"]

    # 式の文は, 学習を終えたモデルのファイルからも読める
    state = torch.load(run_dir / "final_model.pt", weights_only=True)
    assert state["networks.f._extra_state"] == {"formula": row["formula"]}
    assert torch.get_default_dtype() == torch.float32


def test_noisy_table_is_told(tmp_path: Path) -> None:
    """
    雑音のある表では, 長さごとの式を残し, ずれがあることを伝えるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, TABLE, tensors=made_data(0.02), epochs=3)
    found = evaluation(run_dir, "laws")
    sizes = [row["size"] for row in found["rows"]]
    assert sizes == sorted(set(sizes)) and len(sizes) > 2
    assert found["title"] == "f の式の候補" and found["split"] == "test"
    assert "ずれています" in found["description"]
    assert "1,200 個の式を試し" in found["description"]
    row = chosen_row(run_dir)
    assert not row["exact"]
    assert 0.01 < row["error"] < 0.04 and 0.01 < row["error_train"] < 0.03


def test_shorter_law_is_chosen_with_reason(tmp_path: Path) -> None:
    """
    とても小さい余分な項まで合わせた式より短い式を選び, その理由を伝えるかのテ
    スト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = made_data(double=True)
    for data in tensors.values():
        data["y"] = 2.1 * data["x"] + 1e-5 * data["z"] ** 2
    formula = {"budget": 5000}
    _, run_dir = learn(tmp_path, {
        **TABLE, "models": {"f": {"inputs": ["x", "z"], "formula": formula}}
    }, tensors=tensors, epochs=1)
    row, laws = chosen_row(run_dir), evaluation(run_dir, "laws")
    assert row["size"] <= 3 and not row["exact"] and row["error"] < 1e-4
    assert laws["rows"][-1]["exact"] and "z^2" in laws["rows"][-1]["formula"]
    assert "短い方を選びました" in laws["description"]


def test_right_side_of_equation_is_found(tmp_path: Path) -> None:
    """
    範囲から引いた点で, 微分方程式の右辺を見つけるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 3], "t": [0, 2]},
        "models": {"f": {"inputs": ["u0", "u1", "u2"], "formula": True}},
        "values": {"u": "exp(-0.1 * t) * sin(x) + exp(-0.4 * t) * sin(2 * x)"},
        "terms": {"方程式": {
            "formula": "d(u, t) = f(u, d(u, x), d(u, x, x))"
        }}, "points": 200, "steps": 2
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    row = chosen_row(run_dir)
    assert row["formula"] in ("0.1 * u2", "u2 * 0.1") and row["exact"]
    assert row["error"] < 1e-9


@pytest.mark.parametrize(("terms", "values", "models", "given"), [
    # 値の側が左
    ({"formula": "y = f(x)"}, {}, {}, {}),
    # 括弧を付けない書き方と, 途中の量に書いた呼び出し
    ({"formula": "f = y"}, {}, {}, {}),
    ({"formula": "guess = 0 + y"}, {"guess": "f(x)"}, {}, {}),
    # 重みを掛けた条件と, 数 1 つの引数
    ({"formula": "3 * (f(x) = y)"}, {}, {}, {}),
    ({"formula": "f(x, 2) = y"}, {}, {"inputs": ["x", "k"]}, {}),
    # 格子に並べた値
    ({"formula": "(y[1:] - y[:-1]) + 0 = f(x[:-1])"}, {}, {},
     {"x": (12, 5)}),
    # 軸の違う値を広げて渡す
    ({"formula": "f(x, k) = y"}, {}, {"inputs": ["x", "k"]},
     {"x": (12, 5), "k": (5,)})
])
def test_table_follows_written_formula(
    terms: dict, values: dict, models: dict, given: dict
) -> None:
    """
    どの書き方でも, 式が受け取る値と取るべき値の行がそろうかのテスト

    表から計算したずれの 2 乗の平均が, 小さくする式の値と同じになる

    Parameters
    ----------
    terms: dict
        小さくする式
    values: dict
        途中の量
    models: dict
        求める式の行に足す項目
    given: dict
        毎回渡す値の形

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    shapes = {"x": (30,), **given}
    data = {name: 1 + torch.rand(shape, generator=generator,
                                 dtype=torch.float64)
            for name, shape in shapes.items()}
    data["y"] = data["x"] ** 2 + data.get("k", 0)
    definition = {
        "models": {"f": {"inputs": ["x"], "formula": True, **models}},
        "values": values, "terms": {"式": terms}
    }
    assert definition_errors(definition, given=data) == []
    composition = Composition(definition, data)
    joint = joint_of(composition, None, 0)
    names = composition.settings["models"]["f"]["inputs"]
    joint.networks["f"].hold(" + ".join(f"3 * {name}" for name in names))
    table = table_of(composition, joint, {})
    assert list(table.columns) == names
    gap = joint.networks["f"](**table.columns) - table.target
    value = composition.losses(composition.scope(joint, {}))["式"]
    torch.testing.assert_close((gap ** 2).mean(), value)


def test_frozen_model_gives_values(tmp_path: Path) -> None:
    """
    固定したモデルの出力と微分から式を探し, 渡したモデルは変えないかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    network = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
    before = {name: value.clone()
              for name, value in network.state_dict().items()}
    definition = {
        "places": {"x": [-1, 1]},
        "models": {"u": {"inputs": ["x"], "frozen": True},
                   "f": {"inputs": ["a", "b"], "formula": True}},
        "terms": {"式": {"formula": "2 * d(u, x) + 1 = f(u, d(u, x))"}},
        "points": 100, "steps": 1
    }
    _, run_dir = learn(tmp_path, definition, {"u": network}, epochs=2)
    law = Law(["a", "b"], chosen_row(run_dir)["formula"])
    a, b = torch.rand(2, 5)
    torch.testing.assert_close(law(a=a, b=b), 2 * b + 1)
    for name, value in network.state_dict().items():
        assert value.dtype == torch.float32
        assert torch.equal(value, before[name])


def test_values_of_law_are_used_with_given_table(tmp_path: Path) -> None:
    """
    見つけた式の値と毎回渡す表から, 学習の後に使う値を計算するかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = made_data()

    # 検証の分割が無くても, テストの値で測る
    del tensors["valid"]
    prices = torch.arange(1.0, 41.0)
    _, run_dir = learn(tmp_path, {
        **TABLE, "uses": {"金額": {"formula": "f(x, z)[:, 0] * price"}}
    }, given={"price": prices}, tensors=tensors, epochs=2, eval_train=True)
    x, z = tensors["test"]["x"][:, 0], tensors["test"]["z"][:, 0]
    rows = evaluation(run_dir, "use_1")["rows"]
    found = torch.tensor([row["金額"] for row in rows])
    torch.testing.assert_close(found, 2.1 * x ** 2 / z * prices, rtol=1e-4,
                               atol=1e-4)


def test_counts_and_made_values_are_columns(tmp_path: Path) -> None:
    """
    整数と真偽値の列, 値を作り替える関数が足した列から式を探すかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count = torch.arange(1, 41)[:, None]
    flag = count % 3 == 0
    data = {"count": count, "flag": flag}

    def remake(values: dict, networks: dict, generator: Any) -> dict:
        """
        列から, 取るべき値を作る関数

        Parameters
        ----------
        values: dict
            渡す値
        networks: dict
            名前ごとのモデル
        generator: Any
            乱数生成器

        Returns
        ----------
        made: dict
            取るべき値を足した値
        """
        made = {**values, "y": 3.0 * values["count"] + 5 * values["flag"]}

        return made

    definition = {
        "models": {"f": {"inputs": ["n", "b"], "formula": {
            "functions": [], "size": 7, "budget": 3000
        }}}, "terms": {"式": {"formula": "f(count, flag) = y"}}, "steps": 1
    }
    finder, run_dir = learn(tmp_path, definition, tensors={
        "train": data, "test": data
    }, epochs=2, remake=remake)
    assert finder.search.functions == () and finder.search.size == 7
    law = Law(["n", "b"], chosen_row(run_dir)["formula"])
    torch.testing.assert_close(law(n=torch.tensor([100]),
                                   b=torch.tensor([True])),
                               torch.tensor([305.0]))


@pytest.mark.parametrize("word", ["", "now"])
def test_stopped_search_resumes(
    word: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中で止めて再開しても, 止めずに探したときと同じ結果になるかのテスト

    Parameters
    ----------
    word: str
        STOP に書く言葉 (空ならエポックの終わり, now なら途中で止める)
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数を差し替えるもの

    Returns
    ----------
    None
    """
    tensors = made_data(0.05)
    whole, whole_dir = learn(tmp_path / "whole", TABLE, tensors=tensors,
                             epochs=4)
    original = Finder.step

    def step(self: Finder, batch: dict, phase: str) -> dict:
        """
        3 エポック目の途中で STOP を書いてから, 続きを進める関数

        Parameters
        ----------
        self: Finder
            探している途中の Finder
        batch: dict
            渡す値
        phase: str
            train か valid

        Returns
        ----------
        outputs: dict
            元の関数の値
        """
        self.run_status.progress_interval = 0.0
        outputs = original(self, batch, phase)
        if phase == "train" and (self.epoch, self.position) == (3, 2):
            (self.experiment.run_dir / "STOP").write_text(word)

        return outputs

    with monkeypatch.context() as patch:
        patch.setattr(Finder, "step", step)
        half, run_dir = learn(tmp_path / "half", TABLE, tensors=tensors,
                              epochs=4)
    assert half.stopped_by_request
    assert 0 < half.search.tried < whole.search.tried == 1200
    assert f"1,200 個のうち {half.search.tried:,} 個の式だけを試し" in (
        evaluation(run_dir, "laws")["description"]
    )
    again, again_dir = learn(tmp_path / "again", TABLE, tensors=tensors,
                             epochs=4, resume_from=str(run_dir / "last.pt"))
    assert (again_dir / "history.csv").read_text() == (
        (whole_dir / "history.csv").read_text()
    )
    for name in ("laws", "terms"):
        assert evaluation(again_dir, name)["rows"] == (
            evaluation(whole_dir, name)["rows"]
        )


def test_finished_search_goes_on_with_larger_budget(tmp_path: Path) -> None:
    """
    試し終えた実験から再開すると, 続け方を伝え, 試す数を増やせば続きから探すか
    のテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = made_data(0.05)

    def run(
        folder: str, budget: int, epochs: int, path: Optional[str] = None
    ) -> tuple[Finder, Path]:
        """
        試す数を変えて探す関数

        Parameters
        ----------
        folder: str
            実験を置くディレクトリの名前
        budget: int
            試す式の数
        epochs: int
            エポック数
        path: Optional[str] = None
            再開するチェックポイント

        Returns
        ----------
        result: tuple[Finder, Path]
            探し終えた Finder と, 実験のディレクトリ
        """
        row = {**TABLE["models"]["f"], "formula": {"budget": budget}}
        result = learn(tmp_path / folder, {**TABLE, "models": {"f": row}},
                       tensors=tensors, epochs=epochs, resume_from=path)

        return result

    first, run_dir = run("first", 300, 1)
    path = str(run_dir / "last.pt")
    with pytest.warns(UserWarning, match="budget と trainer の epochs を増や"):
        same, _ = run("same", 300, 2, path)
    assert same.search.tried == first.search.tried == 300
    assert same.chosen == first.chosen
    more, _ = run("more", 600, 2, path)
    assert more.search.tried == 600


def test_used_up_formulas_are_told(tmp_path: Path) -> None:
    """
    短い上限で作れる式を試し尽くしたら, 直し方を伝えるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    row = {"inputs": ["x", "z"], "formula": {"size": 3, "functions": []}}
    finder, run_dir = learn(tmp_path / "first", {
        **TABLE, "models": {"f": row}
    }, tensors=made_data(), epochs=1)
    assert finder.search.empty and finder.search.tried < 1000
    assert "size を大きくするか" in evaluation(run_dir, "laws")["description"]
    with pytest.warns(UserWarning, match="続けても、結果は変わりません"):
        learn(tmp_path / "again", {**TABLE, "models": {"f": row}},
              tensors=made_data(), epochs=2,
              resume_from=str(run_dir / "last.pt"))


def test_uncomputable_law_is_not_chosen(tmp_path: Path) -> None:
    """
    検証の値で計算できない式は選ばず, テストの値で計算できない式は伝えるかのテ
    スト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    x = 1 + torch.rand(60, 1, generator=generator, dtype=torch.float64)
    train = {"x": x, "y": torch.log(x - 0.9)}

    # 学習の値の範囲の外では, 元の式の log の中が負になる
    outside = {"x": x - 0.5, "y": x}
    definition = {
        "models": {"f": {"inputs": ["x"], "formula": {"budget": 1200}}},
        "terms": {"測った値": {"formula": "f(x) = y"}}, "steps": 1
    }
    _, run_dir = learn(tmp_path / "valid", definition, tensors={
        "train": train, "valid": outside, "test": train
    }, epochs=2, seed=0)
    found = evaluation(run_dir, "laws")
    assert found["rows"][-1]["exact"] and not found["rows"][-1]["chosen"]
    assert "log" not in chosen_row(run_dir)["formula"]
    assert "は log(x - 0.9) ですが、検証の値に" in found["description"]

    _, run_dir = learn(tmp_path / "test", definition, tensors={
        "train": train, "valid": train, "test": outside
    }, epochs=2, seed=0)
    row = chosen_row(run_dir)
    assert row["formula"] == "log(x - 0.9)" and row["error"] is None
    found = evaluation(run_dir, "laws")["description"]
    assert "評価に使った値には、見つけた式で計算できない行があります" in found
    assert "選びませんでした" not in found
    assert evaluation(run_dir, "terms")["rows"][0]["value"] is None


@pytest.mark.parametrize(("change", "part"), [
    ({"models": {"f": {"formula": True}}}, "inputs に"),
    ({"models": {"f": {"inputs": {"a": "x"}, "formula": True}}}, "inputs に"),
    ({"models": {"f": {"inputs": ["x", "x"], "formula": True}}},
     "「x」という名前が 2 つ"),
    ({"models": {"f": {"inputs": ["x", "pi"], "formula": True}}},
     "いつでも使える名前"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": {"sizes": 3}}}},
     "functions、size、budget"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": "x + z"}}},
     "functions、size、budget"),
    ({"models": {"f": {"inputs": ["x", "z"],
                       "formula": {"functions": "sin exp"}}}},
     "並べて書いてください (sin exp)"),
    ({"models": {"f": {"inputs": ["x", "z"],
                       "formula": {"functions": True}}}},
     "並べて書いてください (True)"),
    ({"models": {"f": {"inputs": ["x", "z"],
                       "formula": {"functions": ["sin", "tan"]}}}},
     "書けるのは sqrt、sin、cos、exp、log です"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": {"size": 99}}}},
     "size (式の長さの上限) には、1 から 30 までの整数"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": {"budget": 0}}}},
     "budget (試す式の数) には、1 以上の整数"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": {"budget": 1e5}}}},
     "budget (試す式の数) には、1 以上の整数"),
    ({"models": {"f": {"inputs": ["x", "z"], "formula": True,
                       "frozen": True}}}, "frozen は書けません"),
    ({"models": {**TABLE["models"], "g": {"inputs": ["x"],
                                          "formula": True}}},
     "1 つだけにしてください"),
    ({"models": {**TABLE["models"], "u": {"inputs": ["x"]}}},
     "学習するモデル (u) は一緒には使えません"),
    ({"unknowns": {"k": {}}}, "unknowns を使えません"),
    ({"search": True}, "search を使えません"),
    ({"starts": 4}, "starts を使えません"),
    ({"measures": {"値": {"formula": "mean(f(x, z))", "better": "lower"}},
      "best": "値"}, "best を使えません"),
    ({"terms": {"測った値": {"formula": "f(x, z) = y", "moves": ["f"]}}},
     "moves は"),
    # 「f(…) = 値」でない式
    ({"terms": {"差": {"formula": "mean((f(x, z) - y)^2)"}}},
     "の形の式を 1 つだけ"),
    ({"terms": {"差": {"formula": "f(x, z) - y = 0"}}}, "の形の式を 1 つだけ"),
    ({"terms": {"上限": {"formula": "f(x, z) <= y"}}}, "の形の式を 1 つだけ"),
    ({"terms": {"二重": {"formula": "f(f(x, z), z) = y"}}},
     "の形の式を 1 つだけ"),
    ({"terms": {"両方": {"formula": "f(x, z) = y * f(z, x)"}}},
     "の形の式を 1 つだけ"),
    ({"terms": {**TABLE["terms"], "端": {"formula": "f(1, 1) = 2"}}},
     "の形の式を 1 つだけ"),
    # 表にできない値
    ({"terms": {"測った値": {"formula": "f(x) = y"}}}, "渡す値の数が合いません"),
    ({"terms": {"測った値": {"formula": "f(x, z) = log(y - 5)"}}},
     "有限の数になりません"),
    ({"terms": {"測った値": {"formula": "f(x, z) = 3"}}},
     "全ての行で同じ"),
    ({"terms": {"測った値": {"formula": "f(x, z) = exp(1j * y)"}}}, "複素数"),
    ({"terms": {"測った値": {"formula": "f(x, z) = y[:5]"}}}, "形が合いません"),
    ({"terms": {"測った値": {"formula": "f(x * ones(1, 3), z) = y"}}},
     "100 × 3) が、取るべき値の形 (100 × 1) より大きい")
])
def test_mistakes_are_told_before_search(change: dict, part: str) -> None:
    """
    書き間違いと, 探せない書き方を, 学習の前に伝えるかのテスト

    Parameters
    ----------
    change: dict
        定義の変える所
    part: str
        文に出る言葉

    Returns
    ----------
    None
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        errors = definition_errors({**TABLE, **change}, tensors=made_data())
    assert len(errors) == 1, errors
    assert part in errors[0]


@pytest.mark.parametrize("counts", [(40, 1, 1), (40, 40, 1), (40, 1, 40)])
def test_law_is_chosen_with_single_row(
    tmp_path: Path, counts: tuple[int, ...]
) -> None:
    """
    検証かテストの値が 1 行だけでも, 正しい式を選び, 誤差を測れるかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    counts: tuple[int, ...]
        学習, 検証, テストの件数

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, TABLE, tensors=made_data(counts=counts),
                       epochs=2)
    row = chosen_row(run_dir)
    assert row["exact"] and row["size"] == 7 and row["error"] < 1e-6
    found = evaluation(run_dir, "laws")
    assert not re.search("選びませんでした|評価に使った値には",
                         found["description"])

    # 合わない式の誤差は, どの分割でも同じ物差しで測る
    first = found["rows"][0]
    assert 0.01 < first["error"] < 10 and 0.5 < first["error_train"] < 1.5


def test_law_is_chosen_with_equal_checks(tmp_path: Path) -> None:
    """
    検証の値が全て同じでも, 正しい式を選ぶかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x = torch.linspace(-3, 3, 50, dtype=torch.float64)[:, None]
    same = torch.full((20, 1), 1.3, dtype=torch.float64)
    tensors = {split: {"x": value, "y": 2 * torch.sin(value)}
               for split, value in (("train", x), ("valid", same))}
    _, run_dir = learn(tmp_path, {
        "models": {"f": {"inputs": ["x"], "formula": {"budget": 1200}}},
        "terms": {"測った値": {"formula": "f(x) = y"}}, "steps": 1
    }, tensors=tensors, epochs=2)
    row = chosen_row(run_dir)
    assert row["exact"] and "sin" in row["formula"] and row["error"] < 1e-9


@pytest.mark.parametrize(("share", "text"), [
    (0, "0%"), (1.1e-5, "0.0011%"), (3.2e-9, "0.00000032%"),
    (0.0204, "2%"), (0.123, "12%"), (0.996, "100%"), (2.5, "250%"),
    (12.345, "1,234%")
])
def test_percent_is_written_without_exponent(share: float, text: str) -> None:
    """
    小さい割合も 100% 以上の割合も, 指数を使わずに書くかのテスト

    Parameters
    ----------
    share: float
        割合
    text: str
        文

    Returns
    ----------
    None
    """
    assert percent_text(share) == text


def test_measure_may_be_uncomputable_with_law(tmp_path: Path) -> None:
    """
    見つけた式では計算できない測る式があっても, 式を結果に残すかのテスト

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {**TABLE, "measures": {
        "計算できない値": {"formula": "mean(log(f(x, z) - 5))"},
        "計算できる値": {"formula": "mean(sqrt(10000 - f(x, z)^2))"}
    }}
    _, run_dir = learn(tmp_path, definition, tensors=made_data(), epochs=2)
    row, = evaluation(run_dir, "measures")["rows"]
    assert row["計算できない値"] is None and 90 < row["計算できる値"] < 100
    assert chosen_row(run_dir)["exact"]


def test_passed_model_and_few_rows_are_told() -> None:
    """
    求める式の名前でモデルを渡したときと, 行が足りないときに伝えるかのテスト

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    errors = definition_errors(TABLE, {"f": nn.Linear(2, 1)}, made_data())
    assert len(errors) == 1 and "モデルは渡さないでください" in errors[0]
    errors = definition_errors(TABLE, tensors=made_data(counts=(9, 5, 5)))
    assert len(errors) == 1 and "10 行以上が必要" in errors[0]

    # 検証とテストの行は少なくてもよい
    assert definition_errors(
        TABLE, tensors=made_data(counts=(10, 1, 1))
    ) == []
