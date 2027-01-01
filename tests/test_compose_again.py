# 求めた値を新しい測定から求め直すのに要るもの (again/) を, 実験に残すかのテスト
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock

import pytest
import torch
from torch import nn
import yaml

from ml_found.compose import again as part
from ml_modelcontrol import build_model
from test_compose import learn
from test_compose_portable import hub_eyes, network

# 測った場所と値
PLACES = torch.linspace(0.1, 1, 24)[:, None]
GIVEN = {"長さ": PLACES, "値": 2.5 * PLACES}

# 6 個の部品を, 8 か所ずつ測った表
PARTS = torch.arange(48) // 6
SPOTS = torch.linspace(0, 1, 48)[:, None]
TABLE = {"部品": (PARTS % 6)[:, None], "x": SPOTS,
         "値": SPOTS * (1 + PARTS % 6)[:, None], "重さ": SPOTS + 1}


def splits(table: dict) -> dict:
    """
    1 つの表を, 学習用と検証用の両方に使う関数

    Parameters
    ----------
    table: dict
        名前からデータ

    Returns
    ----------
    tensors: dict
        分割の名前からデータ
    """
    return {"train": table, "valid": table}


def left(run_dir: Path) -> tuple[dict, dict, dict]:
    """
    実験に残した一覧, 設定, 値を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    index: dict
        一覧
    settings: dict
        設定 (求め直せない課題では空)
    state: dict
        値 (求め直せない課題では空)
    """
    place = run_dir / "again"
    index = json.loads((place / "index.json").read_text(encoding="utf-8"))
    if index["reason"] is not None:
        assert [path.name for path in place.iterdir()] == ["index.json"]
        return index, {}, {}
    settings = yaml.safe_load((place / index["settings"]).read_text("utf-8"))
    state = torch.load(place / index["weights"], weights_only=True)

    return index, settings, state


def code_problem(formula: str = "f(cat(z[部品[:, 0]], x, dim=1))") -> dict:
    """
    部品ごとの値を, モデルと一緒に求める課題の定義を作る関数

    Parameters
    ----------
    formula: str = "f(cat(z[部品[:, 0]], x, dim=1))"
        測った値を当てる式

    Returns
    ----------
    definition: dict
        定義
    """
    definition = {
        "unknowns": {"z": {"shape": [6, 2], "low": -3, "high": 3}},
        "models": {"f": {}},
        "terms": {"差": {"formula": f"mse({formula}, 値)"},
                  "大きさ": {"formula": "mean(z ** 2)", "weight": 0.001}}
    }

    return definition


def test_measured_value_is_left(tmp_path: Path) -> None:
    """
    測定から求めた値の, 渡す測定, 決まった数, 学習のときの差を残すことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"a": {"low": 0, "high": 5, "start": "始め"}, "b": {}},
        "constants": {"始め": 1.0, "ずれ": 0.5, "半分": "ずれ / 2",
                      "向き": [1, 0]},
        "terms": {"差": {"formula": "mse(a * 長さ + 半分 * 向き[1], 値)"},
                  "条件": {"formula": "b == ずれ"}},
        "measures": {"真の値との差": {"formula": "mean(abs(a - 真の値))"},
                     "差の最大": {"formula": "max(abs(a * 長さ - 値))"}},
        "uses": {"係数": {"formula": "a"}}
    }
    composer, run_dir = learn(
        tmp_path, definition, given={**GIVEN, "真の値": torch.tensor([2.5])},
        epochs=2, written={"names": {"長さ": "nagasa", "値": "atai",
                                     "真の値": "shin"}},
        monitor="valid/真の値との差", mode="max",
        monitor_tiebreak="valid/差の最大"
    )
    index, settings, state = left(run_dir)
    assert index["solved"] == [
        {"name": name, "shape": [1], "codes": {}, "each": False}
        for name in ("a", "b")
    ]
    assert index["inputs"] == {
        name: {"shape": [2, 1], "dtype": "float32", "source": source}
        for name, source in (("長さ", "nagasa"), ("値", "atai"))
    }
    assert index["numbers"] == {"始め": 1.0, "ずれ": 0.5, "向き": [1, 0]}
    assert index["whole"] and not index["parted"] and index["models"] == {}
    assert index["updates"] == composer.global_step

    # 測定を使う式だけが, 学習のときの差と比べられる
    terms = {item["name"]: item for item in index["terms"]}
    assert terms["差"]["measured"] and not terms["条件"]["measured"]
    assert terms["差"]["value"] > 0 and terms["条件"]["worst"] >= 0

    # 新しい物では分からない正解と比べる式は, 使わない
    assert [*settings["compose"]["measures"]] == ["差の最大"]
    assert {key: settings["trainer"][key] for key in
            ("monitor", "mode", "monitor_tiebreak")} == {
        "monitor": None, "mode": "min", "monitor_tiebreak": "valid/差の最大"
    }
    assert settings["compose"]["unknowns"] == definition["unknowns"]
    assert {*state} == {"solved.a", "solved.b"}


def test_code_of_part_is_left(tmp_path: Path) -> None:
    """
    部品ごとの値だけを求め直し, モデルを固定する決まりを残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    model = network({"x": 3}, 1)
    composer, run_dir = learn(
        tmp_path, code_problem(), {"f": model}, tensors=splits(TABLE),
        epochs=2, batch_size=16
    )
    index, settings, state = left(run_dir)
    assert index["solved"] == [{
        "name": "z", "shape": [None, 2], "each": False,
        "codes": {"0": {"input": "部品", "first": 0}}
    }]
    assert index["parted"] and not index["whole"]

    # 使わない列は, 渡す測定に入れない
    assert [*index["inputs"]] == ["部品", "x", "値"]
    assert settings["compose"]["models"] == {"f": {"frozen": True}}
    assert settings["data"] == {"batch_size": 16}

    # 残した定義と重みから, 学習したモデルを組み立てられる
    built = build_model(run_dir / "again" / index["models"]["f"],
                        load_weights=False)
    built.load_state_dict({key.removeprefix("models.f."): value
                           for key, value in state.items()
                           if key.startswith("models.f.")})
    inputs = torch.rand(4, 3)
    assert torch.equal(built.eval()(inputs), model.eval()(inputs))
    assert torch.equal(state["solved.z"],
                       composer.model.unknowns.actual()["z"].detach())


def test_code_can_start_from_one(tmp_path: Path) -> None:
    """
    1 から始まる番号を 1 引いて使う課題でも, 番号を付け直せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = {**TABLE, "部品": TABLE["部品"] + 1}
    _, run_dir = learn(
        tmp_path, code_problem("f(cat(z[部品[:, 0] - 1], x, dim=1))"),
        {"f": network({"x": 3}, 1)}, tensors=splits(table), epochs=1
    )
    assert left(run_dir)[0]["solved"][0]["codes"] == {
        "0": {"input": "部品", "first": 1}
    }


def test_each_row_is_left_with_known_model(tmp_path: Path) -> None:
    """
    固定したモデルの値を先に計算してデータと入れ替える課題でも, 書いたままの式
    とモデルを残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"z": {"each": True, "shape": [2]}, "表": {"shape": [2]}},
        "models": {"f": {}, "目": {"frozen": True}},
        "terms": {"差": {"formula": "mse(f(z + 表), 目(x))"}}
    }
    with pytest.warns(UserWarning, match="検証も学習用の件で測りました"):
        composer, run_dir = learn(
            tmp_path, definition,
            {"f": network({"x": 2}, 3), "目": network({"x": 1}, 3, 1)},
            tensors={"train": {"x": SPOTS}, "valid": {"x": SPOTS[:8]}},
            epochs=2
        )
    index, settings, state = left(run_dir)
    assert index["solved"] == [
        {"name": "z", "shape": [None, 2], "codes": {}, "each": True}
    ]
    assert [*index["inputs"]] == ["x"] and [*index["models"]] == ["f", "目"]
    assert not index["parted"]
    assert settings["compose"]["terms"] == definition["terms"]
    assert settings["compose"]["unknowns"] == {
        "z": definition["unknowns"]["z"]
    }

    # モデルと一緒に働く値は固定する
    assert state["held.表"].shape == (2,)
    assert "目" not in composer.model.fixed


def test_many_rows_are_not_given_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 件ごとの値を小分けに学んだ課題では, 番号を付け替えられるかを, 学習と同じ
    件数で確かめることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        件数が少なくても小分けに学ばせるもの

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    saver = Mock(wraps=part.save_again)
    monkeypatch.setattr("ml_found.compose.composer.save_again", saver)
    definition = {
        "unknowns": {"z": {"each": True, "shape": [2]},
                     "s": {"shape": [6, 2]}},
        "models": {"f": {}},
        "terms": {"差": {"formula": "mse(f(z + s[部品[:, 0]]), 値)"}}
    }
    tensors = splits({name: TABLE[name] for name in ("部品", "値")})
    model = network({"x": 2}, 1)
    composer, run_dir = learn(tmp_path, definition, {"f": model},
                              tensors=tensors, epochs=2, batch_size=8)
    index, _, _ = left(run_dir)
    assert composer.composition.followed == ("z",)
    assert [item["name"] for item in index["solved"]] == ["z", "s"]
    assert [*index["solved"][1]["codes"]] == ["0"]

    # もう 1 度残す間に, モデルに渡した件数
    counts = []
    composer.model.networks["f"].register_forward_hook(
        lambda module, given, made: counts.append(len(made))
    )
    part.save_again(*saver.call_args.args)
    assert left(run_dir)[0] == index
    assert counts and set(counts) == {8}


def test_designed_value_is_left(tmp_path: Path) -> None:
    """
    測った表で学んだモデルに渡して選ぶ値は, 使う値に書かなくても, モデルを固定
    して条件の数だけを変えられる形に残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"寸法": {"low": 0, "high": 1}},
        "models": {"たわみ": {}}, "constants": {"上限": 0.5},
        "terms": {
            "記録": {"formula": "mse(たわみ(x), 値)"},
            "入力データ": {"formula": "sum(寸法)"},
            "守る上限": {"formula": "たわみ(cat(寸法)) <= 上限",
                     "moves": ["寸法"]}
        }
    }
    _, run_dir = learn(tmp_path, definition, {"たわみ": network({"x": 1}, 1)},
                       tensors=splits(TABLE), epochs=2)
    index, settings, state = left(run_dir)
    assert [item["name"] for item in index["solved"]] == ["寸法"]
    assert index["inputs"] == {} and index["numbers"] == {"上限": 0.5}
    assert index["whole"] and not index["parted"]

    # 学習では 48 件を 64 件までに分けるので, 1 エポックに 1 回だけ更新する
    assert index["updates"] == 2

    # モデルを測定に合わせる式は使わない
    assert [*settings["compose"]["terms"]] == ["入力データ", "守る上限"]
    assert settings["compose"]["models"] == {"たわみ": {"frozen": True}}
    assert any(key.startswith("models.たわみ.") for key in state)


def test_order_can_be_solved_again(tmp_path: Path) -> None:
    """
    番号を選ぶ課題でも, 決まった数を変えて求め直すのに要るものを残すことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"順番": {"order": 4}},
        "constants": {"重さ": [3, 1, 2, 4]},
        "terms": {"待ち": {"formula": "sum(arange(4) * 重さ[順番])"}},
        "search": {"budget": 50}
    }
    _, run_dir = learn(tmp_path, definition, epochs=2)
    index, settings, _ = left(run_dir)
    assert index["numbers"] == {"重さ": [3, 1, 2, 4]} and index["whole"]
    assert settings["compose"]["search"] == {"budget": 50}


def remade(values: dict, networks: dict, generator: Any) -> dict:
    """
    データを作り替える関数

    Parameters
    ----------
    values: dict
        1 回分の値
    networks: dict
        モデル
    generator: Any
        乱数生成器

    Returns
    ----------
    values: dict
        作り替えた値
    """
    return {**values, "x": values["x"] * 2}


class Plain(nn.Module):
    # 部品をつないだ定義の無いモデル
    def __init__(self):
        super(Plain, self).__init__()
        self.layer = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        出力を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            入力

        Returns
        ----------
        y: torch.Tensor
            出力
        """
        return self.layer(x)


# 求め直せない課題の定義, モデル, データ, 学習の関数に足すもの, 理由の一部
REFUSED = {
    # 温度の分布 u を固定すると, どの壁を測っても同じ係数になる
    "分布": ({
        "places": {"s": [0, 1]}, "unknowns": {"D": {"low": 0, "high": 2}},
        "models": {"u": {}},
        "terms": {"記録": {"formula": "mse(u(x), 値)"},
                  "方程式": {"formula": "D * d(u(s), s) == 1"}},
        "uses": {"係数": {"formula": "D"}}
    }, {"u": network({"x": 1}, 1)}, TABLE, {},
        "式「記録」は、測ったデータにモデル u を合わせる式"),
    # 使う値に書いても求め直せないので, 書くことは勧めない
    "分布の使う値": ({
        "places": {"s": [0, 1]}, "unknowns": {"D": {"low": 0, "high": 2}},
        "models": {"u": {}},
        "terms": {"記録": {"formula": "mse(u(x), 値)"},
                  "方程式": {"formula": "D * d(u(s), s) == 1"}}
    }, {"u": network({"x": 1}, 1)}, TABLE, {},
        "新しい測定で学習し直してください"),
    # 方程式だけから学んだモデルは, 選んだ値の近くでしか合っていない
    "方程式で学ぶモデル": ({
        "places": {"s": [0, 1]}, "unknowns": {"k": {"low": 0, "high": 2}},
        "constants": {"目標": 1.0}, "models": {"u": {}},
        "terms": {"方程式": {"formula": "d(u(cat(s, 0 * s + k, dim=1)), s)"
                           " == k"},
                  "終わり": {"formula": "u(cat(ones(1), k)) == 目標"}}
    }, {"u": network({"x": 2}, 1)}, None, {},
        "求めた値 k は、モデルと一緒に働くように決めた値"),
    "モデルの一部": ({
        **code_problem("f(cat(x, x, x, dim=1) * w)"),
        "unknowns": {"w": {}}, "terms": {
            "差": {"formula": "mse(f(cat(x, x, x, dim=1) * w), 値)"}}
    }, {"f": network({"x": 3}, 1)}, TABLE, {},
        "求めた値 w は、モデルと一緒に働くように決めた値"),
    # モデルの答えから選ぶ記号の表
    "記号の表": ({
        "unknowns": {"表": {"shape": [4, 3]}},
        "models": {"f": {"frozen": True}, "g": {}},
        "terms": {"差": {"formula": "mse(g(表[argmax(f(x), dim=1)]), 値)"}}
    }, {"f": network({"x": 1}, 4), "g": network({"x": 3}, 1)}, TABLE, {},
        "求めた値 表 は、モデルと一緒に働くように決めた値"),
    "ほかの表": ({
        **code_problem("f(cat(z[部品[:, 0]], x, dim=1)) * 倍[部品[:, 0]]"),
        "constants": {"倍": [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]}
    }, {"f": network({"x": 3}, 1)}, TABLE, {},
        "番号のデータ 部品 は、求める値 z の行を選ぶほかにも"),
    "渡すもの無し": ({
        "unknowns": {"a": {"low": 0, "high": 5}},
        "terms": {"差": {"formula": "(a - 3)^2"}}
    }, None, None, {}, "渡し直せる測定も、決まった数もありません"),
    "作り替え": (code_problem(), {"f": network({"x": 3}, 1)}, TABLE,
             {"remake": remade}, "式に渡す前にデータを作り替えています"),
    "定義の無いモデル": (code_problem(), {"f": Plain()}, TABLE, {},
                 "モデル f は、部品をつないだ定義から組み立てたものではない"),
    "グラフ": (code_problem(), {"f": network({"x": 3}, 1)}, TABLE,
            {"written": {"tables": {"x": {"table": "nodes"}}}},
            "1 件ごとに行の数が違うデータ")
}


@pytest.mark.parametrize("name", REFUSED)
def test_reason_is_left(tmp_path: Path, name: str) -> None:
    """
    求め直すと間違った答えが出る課題と, まだ求め直せない課題では, 理由だけを残
    すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        課題

    Returns
    ----------
    None
    """
    definition, networks, table, more, words = REFUSED[name]
    _, run_dir = learn(
        tmp_path, definition, networks,
        tensors=None if table is None else splits(table), epochs=1, **more
    )
    index = left(run_dir)[0]
    assert words in index["reason"]
    assert {*index} == {"format_version", "reason"}


@pytest.mark.parametrize("before", [False, True])
def test_tuned_model_is_left(tmp_path: Path, before: bool) -> None:
    """
    LoRA で調整したモデルは足した重みを足し込んで残し, 調整する前のモデルも別に
    残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: bool
        調整する前のモデルも式で使うか

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    row = {"inputs": ["image"]}
    feature = "mean(E(image) - 前のE(image), dim=1)" if before else (
        "mean(E(image), dim=1)"
    )
    definition = {
        "unknowns": {"z": {"shape": [4, 2], "low": -3, "high": 3}},
        "models": {"E": {**row, "lora": {"rank": 2}}, "P": {},
                   **({"前のE": {**row, "of": "E", "lora": "off"}}
                      if before else {})},
        "terms": {"差": {"formula": f"mse(P(cat({feature}, z[部品[:, 0]], "
                                   "dim=1)), 値)"}}
    }
    image = torch.rand(8, 3, 28, 28,
                       generator=torch.Generator().manual_seed(0))
    composer, run_dir = learn(
        tmp_path, definition,
        {"E": hub_eyes(tmp_path / "origin"), "P": network({"x": 10}, 1)},
        tensors=splits({"image": image, "部品": torch.arange(8)[:, None] % 4,
                        "値": image.mean(dim=(1, 2, 3))[:, None]}), epochs=3
    )
    index, settings, state = left(run_dir)
    names = ["E", *(["前のE"] if before else [])]
    assert settings["compose"]["models"] == {
        "P": {"frozen": True}, **{name: {**row, "frozen": True}
                                  for name in names}
    }
    networks = composer.model.eval().callables
    for name in names:
        built = build_model(run_dir / "again" / index["models"][name],
                            load_weights=False).eval()
        built.load_state_dict({key.removeprefix(f"models.{name}."): value
                               for key, value in state.items()
                               if key.startswith(f"models.{name}.")})
        with torch.no_grad():
            torch.testing.assert_close(built(image), networks[name](image))


def test_problem_without_unknowns_leaves_nothing(tmp_path: Path) -> None:
    """
    求める値の無い課題では, 何も残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {"models": {"f": {}},
                  "terms": {"差": {"formula": "mse(f(x), 値)"}}}
    _, run_dir = learn(tmp_path, definition, {"f": network({"x": 1}, 1)},
                       tensors=splits(TABLE), epochs=1)
    assert not (run_dir / "again").exists()


def broken(*args: Any) -> Optional[dict]:
    """
    空きの無いディスクに書いたときのエラーを起こす関数

    Parameters
    ----------
    args: Any
        書くもの

    Returns
    ----------
    None
    """
    raise OSError("No space left on device")


def test_failed_writing_keeps_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書けなくても学習の結果は残り, 途中まで書いたものは残らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        書く関数を置き換えるもの

    Returns
    ----------
    None
    """
    monkeypatch.setattr(part, "settings_of", broken)
    definition = {"unknowns": {"a": {}},
                  "terms": {"差": {"formula": "mse(a * 長さ, 値)"}}}
    _, run_dir = learn(tmp_path, definition, given=GIVEN, epochs=1)
    assert (run_dir / "solution.json").exists()
    assert not (run_dir / "again").exists()
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "求め直せる形に残せませんでした" in log
