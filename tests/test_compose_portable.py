"""
学習の後に使う値を, 学習のコードが無くても計算できる定義と重みにして残すテスト.
残した定義だけで計算した値を, 学習を終えたモデルで直接計算した値と比べる
"""
import json
from pathlib import Path
import shutil
from typing import Any, Optional

from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from ml_found.compose import portable, tuning
from ml_found.compose.tuning import lora_layers
from ml_modelcontrol import build_model, default_spec, dump_spec, load_spec
from test_compose import evaluation, learn
from test_compose_laws import TABLE, made_data
from test_compose_uses import (
    GUESS, IMAGES, image_nets, image_tensors, road_splits
)


# 差し替える前の, 式で使うモデルを集める関数
MODELS_OF = portable.models_of


def network(inputs: dict, outputs: int, seed: int = 0) -> nn.Module:
    """
    列の並びを受け取り, 列の並びを返すモデルを, 定義から組み立てる関数

    Parameters
    ----------
    inputs: dict
        入力の名前から, 列の数
    outputs: int
        出力の列の数
    seed: int = 0
        重みの種

    Returns
    ----------
    network: nn.Module
        モデル
    """
    spec = default_spec(
        {name: {"shape": [size]} for name, size in inputs.items()},
        {"out": {"shape": [outputs]}}, width=16, depth=2
    )
    network = build_model(spec, seed=seed)

    return network


def rows(size: int) -> dict:
    """
    分割ごとの, 列の並びのデータを作る関数

    Parameters
    ----------
    size: int
        列の数

    Returns
    ----------
    tensors: dict
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"x": torch.rand(8, size, generator=generator)}
               for split in ("train", "valid")}

    return tensors


def left(run_dir: Path) -> tuple[dict, dict]:
    """
    実験に残した一覧を読み, 定義から組み立てたモデルと, 残せなかった理由を返す
    関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    models: dict
        使う値の名前から, 重みを読んだモデル
    reasons: dict
        使う値の名前から, 残せなかった理由
    """
    place = run_dir / "formulas"
    index = json.loads((place / "index.json").read_text("utf-8"))
    assert index["format_version"] == 1
    models, reasons = {}, {}
    state = {} if index["weights"] is None else torch.load(
        place / index["weights"], weights_only=True
    )
    for item in index["formulas"]:
        if item["spec"] is None:
            reasons[item["name"]] = item["reason"]
            continue
        assert item["reason"] is None
        model = build_model(place / item["spec"], load_weights=False,
                            pretrained=False)
        model.load_state_dict({key: state[key] for key in model.state_dict()},
                              assign=True)
        models[item["name"]] = model.eval()

    return models, reasons


def test_joined_models_are_left(tmp_path: Path) -> None:
    """
    つないだモデルの式と, 雑音から作る式を, 学習の後の重みと一緒に残すことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"wave": torch.randn(20, 6, generator=generator)}
               for split in ("train", "valid", "test")}
    definition = {
        "constants": {"scale": 0.5, "shift": [0.1] * 6},
        "models": {"E": {}, "G": {}}, "values": {"code": "E(wave)"},
        "terms": {"誤差": {"formula": "mse(scale * G(code) + shift, wave)"}},
        "uses": {
            "戻した波": {"formula": "scale * G(code) + shift"},
            "作った波": {"formula": "G(normal(件数, 2))[:, :3]"}
        }
    }
    composer, run_dir = learn(tmp_path, definition, {
        "E": network({"x": 6}, 2), "G": network({"x": 2}, 6, 1)
    }, tensors=tensors, epochs=3)
    models, reasons = left(run_dir)
    assert not reasons and sorted(models) == ["作った波", "戻した波"]
    nets = composer.model.networks.eval()
    wave = torch.randn(7, 6)
    with torch.no_grad():
        torch.testing.assert_close(models["戻した波"](wave=wave), (
            0.5 * nets["G"](nets["E"](wave)) + 0.1
        ))
        made = models["作った波"]
        assert made.needs == ["generator", "count"]
        noise = torch.randn(9, 2, generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(made(
            count=9, generator=torch.Generator().manual_seed(3)
        ), nets["G"](noise)[:, :3])
    spec = made.spec
    assert list(spec["models"]) == ["G"] and "fixed" not in spec
    assert spec["outputs"] == {"value": {"shape": [2, 3],
                                         "dtype": "float32"}}


def test_slope_and_unknown_are_left(tmp_path: Path) -> None:
    """
    座標で微分する式と, 求めた値を使う式を, 学習した範囲と一緒に残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1], "t": [0, 2]},
        "constants": {"known": 0.3},
        "unknowns": {"D": {"start": 1.0}},
        "models": {"u": {"inputs": ["x", "t"]}},
        "terms": {"方程式": {"formula": "d(u, t) = D * d(u, x, x)"},
                  "始め": {"formula": "u(x, 0) = sin(pi * x)"},
                  "値": {"formula": "D = known"}},
        "uses": {"流れ": {"formula": "-D * d(u, x)"},
                 "広がりやすさ": {"formula": "D"}},
        "points": 32, "steps": 2
    }
    composer, run_dir = learn(tmp_path, definition,
                              {"u": network({"x": 1, "t": 1}, 1)}, epochs=2)
    models, reasons = left(run_dir)
    assert list(reasons) == ["広がりやすさ"]
    assert "学習の結果で見られます" in reasons["広がりやすさ"]

    # 1 つに決まった答えは困ることではないので, ログでは注意にしない
    line, = [text for text in (run_dir / "train.log").read_text(
        encoding="utf-8"
    ).splitlines() if "使う値「広がりやすさ」は、" in text]
    assert " INFO " in line and line.endswith(reasons["広がりやすさ"])
    assert "残せませんでした" not in line

    model = models["流れ"]
    ranges = {name: (item["low"], item["high"])
              for name, item in model.spec["inputs"].items()}
    assert ranges == {"x": (0.0, 1.0), "t": (0.0, 2.0)}
    x, t = torch.rand(5, 1, requires_grad=True), torch.rand(5, 1)
    unknown = composer.model.unknowns.actual()["D"].detach()
    slope, = torch.autograd.grad(
        composer.model.networks["u"](x=x, t=t).sum(), x
    )
    with torch.inference_mode():
        value = model(x=x.detach() * 1, t=t * 1)
    torch.testing.assert_close(value, -unknown * slope)


@pytest.mark.parametrize("key, axes, words", [
    ("surface", "xyz", "(立体の中)"), ("outline", "xy", "(形の中)")
])
def test_solid_is_left_as_gap(
    tmp_path: Path, key: str, axes: str, words: str
) -> None:
    """
    立体の表面や平面の形の輪郭を取り出す式は, 満たすかどうかでなく, 中で負にな
    る差の式にして残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    key: str
        形を取り出す項目の名前
    axes: str
        座標の名前を並べたもの
    words: str
        定義の説明に入る言葉

    Returns
    ----------
    None
    """
    call = f"f({', '.join(axes)})"
    definition = {
        "places": {name: [-1, 1] for name in axes},
        "models": {"f": {"inputs": [*axes]}},
        "terms": {"距離": {"formula": f"{call} = {' + '.join(axes)}"}},
        "uses": {"形": {"formula": f"{call} <= 0.1", key: 8}},
        "points": 32, "steps": 2
    }
    composer, run_dir = learn(
        tmp_path, definition, {"f": network(dict.fromkeys(axes, 1), 1)},
        epochs=1
    )
    models, reasons = left(run_dir)
    assert not reasons
    points = {name: torch.rand(5, 1) for name in axes}
    with torch.no_grad():
        expected = composer.model.networks["f"].eval()(**points) - 0.1
        torch.testing.assert_close(models["形"](**points), expected)
    assert models["形"].spec["formula"] == f"{call} - 0.1"
    assert words in models["形"].spec["description"]

    # 答えは差なので, 比べる式には替えずに, 推論の画面に出す読み方を残す
    assert [*models["形"].spec["ui"]] == ["notes"]
    assert words in models["形"].spec["ui"]["notes"][0]


@pytest.mark.parametrize("use, hint", [
    ({"formula": "reshape(f(x), -1, 1, 3, 4, 5) >= 0.1", "surface": True},
     {"form": "surface", "relation": ">=", "cell": [1, 1, 1]}),
    ({"formula": "reshape(f(x), -1, 6, 10) <= 0.1", "outline": True,
      "cell": [2, 0.5]},
     {"form": "outline", "relation": "<=", "cell": [2, 0.5]}),
    ({"formula": "reshape(f(x), -1, 1, 6, 10) <= 0.1", "outline": True,
      "axes": [{"name": "幅", "low": 0, "high": 5, "count": 6},
               {"name": "y", "low": -1, "high": 1, "count": 10}]},
     {"form": "outline", "relation": "<=", "axes": [
         {"name": "幅", "low": 0, "high": 5},
         {"name": "y", "low": -1, "high": 1}
     ]}),
    ({"formula": "reshape(f(x), -1, 6, 10)"}, None)
])
def test_shape_of_each_answer_is_left(
    tmp_path: Path, use: dict, hint: Optional[dict]
) -> None:
    """
    1 件の答えが立体か平面の形の配列なら, 新しい件でもファイルを作れるように, 形の
    書き方を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    use: dict
        使う値の書き方
    hint: Optional[dict]
        残る書き方 (残らなければ None)

    Returns
    ----------
    None
    """
    definition = {"models": {"f": {}}, "uses": {"形": use}, "terms": {
        "差": {"formula": "mean(f(x)^2)"}
    }}
    _, run_dir = learn(tmp_path, definition, {"f": network({"x": 2}, 60)},
                       tensors=rows(2), epochs=1)
    models, reasons = left(run_dir)
    assert not reasons
    assert models["形"].spec.get("ui", {}).get("shape") == hint


def test_loop_and_complex_are_left(tmp_path: Path) -> None:
    """
    繰り返しと複素数の値を使う式を, 求めた値と一緒に残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    waves = torch.randn(16, 3, dtype=torch.complex64, generator=generator)
    definition = {
        "constants": {"first": 1},
        "unknowns": {"w": {"shape": [3, 2], "complex": True}},
        "loops": {"回す": {"steps": 3, "state": {
            "q": {"start": "受け @ w", "next": "q - 0.1 * q * step"}
        }}},
        "terms": {"差": {"formula": "mean(abs(q[-1] - 送り)^2)"}},
        "uses": {"送った波": {"formula": "q[-1][:, first]"}}
    }
    tensors = {split: {"受け": waves, "送り": waves[:, :2]}
               for split in ("train", "valid")}
    composer, run_dir = learn(tmp_path, definition, tensors=tensors,
                              epochs=3)
    models, reasons = left(run_dir)
    assert not reasons
    model = models["送った波"]
    assert model.spec["inputs"]["受け"]["dtype"] == "complex64"
    assert model.spec["fixed"]["first"] == {"value": 1}
    weight = composer.model.unknowns.actual()["w"].detach()
    expected = (waves[:4] @ weight)[:, 1] * (1 - 0.1) * (1 - 0.2)
    torch.testing.assert_close(model(waves[:4]), expected)


@pytest.mark.parametrize("size", [1, 4, 20])
def test_rows_behind_other_axes_come_first(tmp_path: Path, size: int) -> None:
    """
    件が先頭に並ばない値は, 件を先頭に移して残すことを確かめる関数

    繰り返しの全ての回の値では, 確かめに使う件の数や学習の件の数が, 回の数と同じ
    でも取り違えない. 1 件だけで学習しても, 新しい何件かを渡せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    size: int
        学習の件の数 (4 と 20 は, 始めの値も入れた回の数と同じ)

    Returns
    ----------
    None
    """
    tensors = {split: {"x": values["x"][:1].repeat(size, 1)
                       + torch.arange(size)[:, None] / size}
               for split, values in rows(2).items()}
    definition = {
        "models": {"L": {}},
        "loops": {
            "短く": {"steps": 3, "state": {
                "p": {"start": "x", "next": "p + 0.1 * L(p)"}
            }},
            "長く": {"steps": 19, "state": {
                "q": {"start": "x", "next": "q + 0.1 * L(q)"}
            }}
        },
        "terms": {"着く": {"formula": "mean((p[-1] - 1)^2)"}},
        "uses": {
            "短い道": {"formula": "p"}, "長い道": {"formula": "q"},
            "横": {"formula": "q[:, :, 0]"},
            "縦": {"formula": "transpose(L(x))"},
            "正か": {"formula": "q > 0"}, "着いた所": {"formula": "q[-1]"}
        }
    }
    composer, run_dir = learn(
        tmp_path, definition, {"L": network({"x": 2}, 2)}, tensors=tensors,
        epochs=2
    )
    models, reasons = left(run_dir)
    assert not reasons
    net, fresh = composer.model.eval().callables["L"], torch.rand(5, 2)
    with torch.no_grad():
        path = [fresh]
        for _ in range(19):
            path.append(path[-1] + 0.1 * net(path[-1]))
        long = torch.stack(path, dim=1)
        for name, expected in {
            "短い道": long[:, :4], "長い道": long, "横": long[:, :, 0],
            "縦": net(fresh), "正か": (long > 0).float(),
            "着いた所": long[:, -1]
        }.items():
            torch.testing.assert_close(models[name](fresh), expected)

    # 軸を動かしたことを, 値の説明に残す
    specs = {name: model.spec for name, model in models.items()}
    assert specs["長い道"]["formula"] == "einsum('abc->bac', q)"
    assert specs["長い道"]["outputs"]["value"]["shape"] == [2, 20, 2]
    assert specs["長い道"]["description"] == (
        "q の 2 番目の軸に件が並ぶので, 件を先頭に移した値. 1 件の形は 20 x 2 "
        "で, ほかの軸の順は変わらない"
    )

    # 推論の画面には, 件を移すために包んだ式でなく, 書いた式を出す
    assert specs["長い道"]["ui"] == {"formula": "q", "notes": [
        "式の値は 2 番目の軸に件が並ぶので、件を先頭に移しています。1 件の答え"
        "の形は 20 x 2 で、ほかの軸の順は変わりません。"
    ]}
    assert specs["縦"]["ui"]["formula"] == "transpose(L(x))"
    assert specs["着いた所"]["formula"] == "q[-1]"
    assert not {"description", "ui"} & {*specs["着いた所"]}


@pytest.mark.parametrize("formula, word", [
    ("L(x) - mean(L(x), dim=0)", "ほかの件の値も使って"),
    # 0 と比べても一番大きい件か小さい件が変わらない式
    ("x / max(x, dim=0)", "ほかの件の値も使って"),
    ("min(-x, dim=0) * x", "ほかの件の値も使って"),
    ("x / min(x + 1, dim=0)", "ほかの件の値も使って"),
    ("x @ transpose(x)", "値の形が変わります"),
    ("mean(L(x), dim=0)", "件ごとの値になりません")
])
def test_lone_row_needs_values_of_rows(
    tmp_path: Path, formula: str, word: str
) -> None:
    """
    1 件だけで学習しても, 件どうしで計算する値は残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        使う値の式
    word: str
        残せなかった理由に入る文

    Returns
    ----------
    None
    """
    tensors = {split: {"x": values["x"][:1]}
               for split, values in rows(2).items()}
    noisy = "L(x + normal(件数, 2) + normal(3, 1)[0])"
    definition = {
        "models": {"L": {}},
        "terms": {"着く": {"formula": "mean((L(x) - 1)^2)"}},
        "uses": {"値": {"formula": formula}, "ずらした値": {"formula": noisy}}
    }
    _, run_dir = learn(tmp_path, definition, {"L": network({"x": 2}, 2)},
                       tensors=tensors, epochs=1)
    models, reasons = left(run_dir)
    assert [*models] == ["ずらした値"] and [*reasons] == ["値"]
    assert word in reasons["値"]


def test_data_only_for_shapes_is_left_out(tmp_path: Path) -> None:
    """
    乱数の形を決めるためだけに使うデータは, 受け取らない定義にして残すことを確
    かめる関数

    1 か所でも値を使うデータは, 外さない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {
        "動き": torch.rand(8, 2, generator=generator),
        "距離": torch.rand(8, 1, generator=generator)
    } for split in ("train", "valid")}
    definition = {
        "models": {"V": {}},
        "values": {
            "幅": "2 * 動き", "始め": "noise(幅)",
            "揺れ": "noise(noise(動き) + 距離 * ones(1, 2))"
        },
        "loops": {"戻す": {"steps": 3, "state": {"s": {
            "start": "始め", "next": "s + V(cat(s, 距離, dim=1)) / 3"
        }}}},
        "terms": {"差": {
            "formula": "mse(V(cat(noise(動き), 距離, dim=1)), 動き)"
        }},
        "uses": {
            "次の動き": {"formula": "s[-1]"},
            "全ての回": {"formula": "s"},
            "横": {"formula": "V(cat(noise(動き), 距離, dim=1))[:, 0]"},
            "作った動き": {"formula": "uniform_noise(動き) + 始め"},
            "揺れた距離": {"formula": "距離 + mean(揺れ, dim=1, keepdim=True)"},
            "ずらした動き": {"formula": "動き + 始め"}
        }
    }
    composer, run_dir = learn(tmp_path, definition, {
        "V": network({"x": 3}, 2)
    }, tensors=tensors, epochs=2)
    models, reasons = left(run_dir)
    assert not reasons
    assert {name: [*model.spec["inputs"]] for name, model in models.items()
            } == {
        "次の動き": ["距離"], "全ての回": ["距離"], "横": ["距離"],
        "作った動き": [], "揺れた距離": ["距離"], "ずらした動き": ["動き"]
    }
    spec = models["次の動き"].spec
    assert spec["values"] == {"始め": "noise(zeros(件数, 2))"}
    assert spec["loops"]["戻す"]["state"]["s"]["start"] == "始め"
    assert spec["needs"] == ["generator", "count"]
    assert spec["description"] == (
        "動き は, 乱数の形を決めるためだけに使うので, 受け取らない"
    )
    told = "動き は、乱数の形を決めるためだけに式にあるので、値は使いません。"
    assert spec["ui"] == {"notes": [told]}
    assert models["横"].spec["ui"] == {
        "formula": definition["uses"]["横"]["formula"], "notes": [told]
    }
    assert models["全ての回"].spec["ui"]["notes"][0] == told
    assert len(models["全ての回"].spec["ui"]["notes"]) == 2
    assert "description" not in models["ずらした動き"].spec
    assert models["ずらした動き"].spec["values"]["始め"] == "noise(幅)"

    # 新しい距離だけを渡して, 同じ乱数から計算した値と比較
    net, fresh = composer.model.eval().callables["V"], torch.rand(5, 1)
    with torch.no_grad():
        path = [torch.randn(5, 2, generator=torch.Generator().manual_seed(3))]
        for _ in range(3):
            path.append(path[-1] + net(torch.cat([path[-1], fresh], 1)) / 3)
        for name, expected in {
            "次の動き": path[-1], "全ての回": torch.stack(path, dim=1),
            "横": net(torch.cat([path[0], fresh], 1))[:, 0]
        }.items():
            torch.testing.assert_close(models[name](
                fresh, count=5, generator=torch.Generator().manual_seed(3)
            ), expected)


def test_given_rows_are_left(tmp_path: Path) -> None:
    """
    件に依らず毎回渡す表は, 1 行を 1 件とみなす式では受け取るデータに, 雑音から
    作る式では決まった値にして残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = torch.rand(12, 3, generator=torch.Generator().manual_seed(0))
    definition = {
        "models": {"L": {}},
        "terms": {"差": {"formula": "mse(L(表), 表[:, :2])"}},
        "uses": {"予想": {"formula": "L(表)"},
                 "作った値": {"formula": "L(normal(件数, 3)) * mean(表)"}}
    }
    composer, run_dir = learn(
        tmp_path, definition, {"L": network({"x": 3}, 2)},
        given={"表": table}, epochs=2
    )
    models, reasons = left(run_dir)
    assert not reasons
    guess, made = models["予想"], models["作った値"]
    assert [*guess.spec["inputs"]] == ["表"] and "fixed" not in guess.spec
    assert guess.spec["inputs"]["表"]["shape"] == [2, 3]
    assert not made.spec["inputs"]
    assert made.spec["fixed"]["表"]["shape"] == [12, 3]
    net = composer.model.networks["L"].eval()
    fresh, noise = torch.rand(5, 3), torch.Generator().manual_seed(3)
    with torch.no_grad():
        torch.testing.assert_close(guess(fresh), net(fresh))
        torch.testing.assert_close(
            made(count=4, generator=noise), net(torch.randn(
                4, 3, generator=torch.Generator().manual_seed(3)
            )) * table.mean()
        )


def remade(values: dict, networks: dict, generator: Any) -> dict:
    """
    渡したデータを 2 倍にする関数

    Parameters
    ----------
    values: dict
        名前から値
    networks: dict
        名前からモデル
    generator: Any
        乱数生成器

    Returns
    ----------
    made: dict
        2 倍にした値
    """
    made = {name: 2 * value for name, value in values.items()}

    return made


@pytest.mark.parametrize("case, words", [
    ("plain", "モデル E は、部品をつないだ定義から組み立てたものではない"),
    ("remade", "データを作り替えています"),
    ("graphs", "1 件ごとに行の数が違うデータ"),
    ("paired", "求める値 z は、学習用の件と 1 つずつ対応している"),
    ("followed", "求める値 z は、学習用の件と 1 つずつ対応している"),
])
def test_reason_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, words: str
) -> None:
    """
    定義に残せない値は, 理由を残し, 学習は最後まで終えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        件と対応する値を, 軽い課題でも小分けに渡すために使う
    case: str
        残せない課題の種類
    words: str
        理由に入る言葉

    Returns
    ----------
    None
    """
    definition: dict = {**IMAGES, "uses": {"縮めた数": {
        "formula": "E(image)"
    }}}
    networks: Optional[dict] = image_nets()
    tensors, remake = image_tensors(), None
    if case == "remade":
        remake = remade
    elif case == "graphs":
        networks, tensors = {"L": nn.Linear(1, 1)}, road_splits()
        definition = {**GUESS, "uses": {"道のり": {
            "formula": "L(stack(出発点, dim=1))[:, 0]"
        }}}
    elif case in ("paired", "followed"):
        networks, tensors = {"G": network({"z": 3}, 3)}, rows(3)
        definition = {
            "unknowns": {"z": {"shape": [8, 3]}}, "models": {"G": {}},
            "terms": {"差": {"formula": "mse(G(z), x)"}},
            "uses": {"残り": {"formula": "x - G(z)"}}
        }
    if case == "followed":
        monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    composer, run_dir = learn(
        tmp_path, definition, networks, tensors=tensors, epochs=1,
        remake=remake, batch_size=1 if case == "followed" else None
    )
    assert bool(composer.composition.followed) == (case == "followed")
    models, reasons = left(run_dir)
    assert not models
    assert words in next(iter(reasons.values()))
    assert not (run_dir / "formulas/weights.pt").exists()
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    line, = [text for text in log.splitlines() if "残せませんでした" in text]
    assert " WARNING " in line and words in line


def other_models(*args: Any) -> tuple[dict, dict]:
    """
    学習したものと重みの違うモデルを返す, models_of の代わりの関数

    Parameters
    ----------
    args: Any
        models_of に渡す引数

    Returns
    ----------
    networks: dict
        名前から, 重みの違うモデル
    items: dict
        名前から定義
    """
    _, items = MODELS_OF(*args)
    networks = {name: build_model(item["spec"], seed=9)
                for name, item in items.items()}

    return networks, items


def test_different_value_is_not_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    残した定義の値が学習のときと違えば, 定義を残さず, 理由を残すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(portable, "models_of", other_models)
    definition = {
        "models": {"L": {}},
        "terms": {"小さく": {"formula": "mean(L(x)^2)"}},
        "uses": {"値": {"formula": "L(x)"}}
    }
    _, run_dir = learn(tmp_path, definition, {"L": network({"x": 3}, 2)},
                       tensors=rows(3), epochs=1)
    models, reasons = left(run_dir)
    assert not models and "学習のときの値と違いました" in reasons["値"]


def full_disk(*args: Any) -> None:
    """
    ディスクの空きが足りないときのエラーを出す, 書く関数の代わりの関数

    Parameters
    ----------
    args: Any
        書く関数に渡す引数

    Returns
    ----------
    None

    Raises
    ----------
    OSError
        いつも
    """
    raise OSError("No space left on device")


def test_failed_writing_keeps_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    定義を書けなくても学習の結果は残し, 途中まで書いたものは消すことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(portable, "write_json_file", full_disk)
    definition = {
        "models": {"L": {}},
        "terms": {"小さく": {"formula": "mean(L(x)^2)"}},
        "uses": {"値": {"formula": "L(x)"}}
    }
    _, run_dir = learn(tmp_path, definition, {"L": network({"x": 3}, 2)},
                       tensors=rows(3), epochs=1)
    assert not (run_dir / "formulas").exists()
    assert (run_dir / "final_model.pt").exists()
    assert evaluation(run_dir, "terms")["rows"]


def test_found_law_is_left(tmp_path: Path) -> None:
    """
    学習で見つけた式を, 定義の式に書き込んで残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        **TABLE, "values": {"倍": "2 * f(x, z)"},
        "uses": {"予測": {"formula": "f(x, z)"},
                 "入れ替え": {"formula": "倍 + f(z + 1, x)"}}
    }
    finder, run_dir = learn(tmp_path, definition, tensors=made_data(),
                            epochs=4)
    assert finder.search.found
    models, reasons = left(run_dir)
    assert not reasons
    assert not (run_dir / "formulas/weights.pt").exists()
    x, z = torch.tensor([[1.5], [4.0]]), torch.tensor([[2.0], [3.0]])
    first, second = 2.1 * x ** 2 / z, 2.1 * (z + 1) ** 2 / x
    for name, value in (("予測", first), ("入れ替え", 2 * first + second)):
        # 式を探す課題は倍精度で計算するので, 値も倍精度で返る
        found = models[name](x=x, z=z)
        assert torch.allclose(found, value.double(), rtol=1e-4)


def hub_eyes(origin: Path) -> nn.Module:
    """
    画像の特徴を取り出す小さな公開のモデルの代わりを, 保存して読む関数

    Parameters
    ----------
    origin: Path
        保存する場所

    Returns
    ----------
    eyes: nn.Module
        画像を受け取り, 場所ごとの特徴を返すモデル
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    transformers.Dinov2Model(transformers.Dinov2Config(
        image_size=28, patch_size=14, hidden_size=8, mlp_ratio=2,
        num_hidden_layers=1, num_attention_heads=2
    )).save_pretrained(origin)
    transformers.BitImageProcessor(
        size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28}
    ).save_pretrained(origin)
    eyes = build_model({
        "format_version": 1, "name": "eyes",
        "inputs": {"image": {"shape": [2, 3, 28, 28]}},
        "nodes": {"eyes": {
            "unit": "hf.ImageFeatures", "params": {"model_name": str(origin)},
            "inputs": {"image": "image"}
        }}, "outputs": {"features": "eyes:features"}
    })

    return eyes


def test_hub_model_is_left(tmp_path: Path) -> None:
    """
    公開のモデルを使う式を, 元のモデルが無くても組み立てられる形で残すことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    origin = tmp_path / "origin"
    eyes = hub_eyes(origin)
    definition = {
        "models": {"E": {"frozen": True, "inputs": ["image"],
                         "outputs": ["f"]}, "P": {}},
        "values": {"縮めた": "mean(f, dim=1)"},
        "terms": {"小さく": {"formula": "mean(P(縮めた)^2)"}},
        "uses": {"値": {"formula": "P(縮めた)"}}
    }
    generator = torch.Generator().manual_seed(0)
    composer, run_dir = learn(
        tmp_path, definition, {"E": eyes, "P": network({"x": 8}, 2)},
        tensors={split: {"image": torch.rand(4, 3, 28, 28,
                                             generator=generator)}
                 for split in ("train", "valid")}, epochs=1
    )
    image = torch.rand(3, 3, 28, 28)
    networks = composer.model.eval().callables
    with torch.no_grad():
        features = networks["E"](image).mean(dim=1)
        expected = networks["P"](features)
    shutil.rmtree(origin)
    models, reasons = left(run_dir)
    assert not reasons
    with torch.no_grad():
        torch.testing.assert_close(models["値"](image=image), expected)


def test_tuned_model_is_left(tmp_path: Path) -> None:
    """
    LoRA を足したモデルは, 足した重みを元の重みに足し込んで残し, 学習したモデル
    は LoRA を足したままにすることを確かめる関数. LoRA を切って呼ぶモデルは, 元の
    重みで残す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    origin, shared = tmp_path / "origin", {"inputs": ["image"]}
    definition = {
        "models": {"E": {**shared, "lora": {"rank": 2, "dropout": 0.5}},
                   "前のE": {**shared, "of": "E", "lora": "off"}, "P": {}},
        "values": {"特徴": "mean(E(image), dim=1)"},
        "terms": {"近く": {"formula": "mean((P(特徴) - 3)^2)"}},
        "uses": {"縮めた": {"formula": "特徴"}, "答え": {"formula": "P(特徴)"},
                 "動いた分": {"formula": "特徴 - mean(前のE(image), dim=1)"}}
    }
    generator = torch.Generator().manual_seed(0)
    composer, run_dir = learn(
        tmp_path, definition,
        {"E": hub_eyes(origin), "P": network({"x": 8}, 2)},
        tensors={split: {"image": torch.rand(8, 3, 28, 28,
                                             generator=generator)}
                 for split in ("train", "valid")}, epochs=20
    )
    nets, image = composer.model.networks.eval(), torch.rand(3, 3, 28, 28)
    plain = build_model(nets["E"].spec).eval()
    shutil.rmtree(origin)
    models, reasons = left(run_dir)
    assert not reasons
    weights = torch.load(run_dir / "formulas/weights.pt", weights_only=True)
    assert not any("lora" in key or "base_layer" in key for key in weights)

    # 学習に使っていない件を, 学習を終えたモデルで計算した値と比べる
    assert len(lora_layers(nets["E"])) > 0
    with torch.no_grad():
        code, start = (item(image).mean(dim=1) for item in (nets["E"], plain))
        torch.testing.assert_close(models["縮めた"](image=image), code)
        torch.testing.assert_close(models["答え"](image=image),
                                   nets["P"](code))
        torch.testing.assert_close(models["動いた分"](image=image),
                                   code - start)
        assert (code - start).abs().max() > 0.01


def test_unmerged_model_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足した重みを足し込めないモデルでは, 何が原因かを, 残せない理由に書くことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ふつうの精度の重みを, 半分の精度とみなすために使う (画像の特徴のモデル
        は, 読み込むときにふつうの精度に直るため)

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    monkeypatch.setattr(tuning, "HALVES", (torch.float32,))
    definition = {
        "models": {"E": {"inputs": ["image"], "lora": {"rank": 2}}},
        "terms": {"近く": {"formula": "mean((E(image) - 3)^2)"}},
        "uses": {"特徴": {"formula": "mean(E(image), dim=1)"}}
    }
    _, run_dir = learn(
        tmp_path, definition,
        {"E": hub_eyes(tmp_path / "origin")},
        tensors={split: {"image": torch.rand(4, 3, 28, 28)}
                 for split in ("train", "valid")}, epochs=1
    )
    models, reasons = left(run_dir)
    assert not models
    assert "E の重みは、半分の精度" in reasons["特徴"]


def test_shared_weight_is_written_once(tmp_path: Path) -> None:
    """
    入口と出口で同じ重みを使うモデルでは, その重みを 1 回だけ書くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    model = nn.Sequential(nn.Embedding(500, 20), nn.Linear(20, 500, False))
    model[1].weight = model[0].weight
    weights = portable.weights_of({"f": model})
    assert [*weights] == ["models.f.0.weight", "models.f.1.weight"]
    torch.save(weights, tmp_path / "weights.pt")
    assert (tmp_path / "weights.pt").stat().st_size < 1.1 * 4 * 500 * 20
    read = torch.load(tmp_path / "weights.pt")
    assert all(torch.equal(value, model[0].weight) for value in read.values())

    # 写した後に学習を続けても, 写した重みは変わらない
    before = weights["models.f.0.weight"].clone()
    with torch.no_grad():
        model[0].weight += 1
    assert torch.equal(weights["models.f.0.weight"], before)


def test_source_is_left(tmp_path: Path) -> None:
    """
    式の名前と違うデータの中の名前を, 定義の入力に残すことを確かめる関数. 前後
    の何行かの値を並べた名前では, 列の並びのまま残す. 写真などの前後の行の値で
    は, 元の値と, 並べる行がどの件かの列を, 辞書のまま残す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    class Settings:
        cfg = OmegaConf.create({"data": {"names": {
            "min_": "min", "x": "x", "今まで": ["位置_prev1", "位置"],
            "次の写真": {"of": "x", "rows": ["path_next1"]},
            "次の角度": {"of": ["columns.肩", "columns.肘"],
                         "rows": ["path_next1"]}
        }}})

    sources = portable.sources_of(Settings())
    assert sources == {
        "min_": "min", "x": "x", "今まで": ["位置_prev1", "位置"],
        "次の写真": {"of": "x", "rows": ["path_next1"]},
        "次の角度": {"of": ["columns.肩", "columns.肘"],
                     "rows": ["path_next1"]}
    }
    assert portable.sources_of(object()) == {}
    item = portable.input_of("min_", torch.rand(4, 1), {}, {"min_": "min"})
    assert item == {"shape": [2, 1], "dtype": "float32", "source": "min"}

    # 定義のファイルに書いて読んでも, 並びのまま
    item = portable.input_of("今まで", torch.rand(4, 2), {}, sources)
    path = tmp_path / "spec.yaml"
    dump_spec({"format_version": 4, "formula": "mean(今まで, dim=1)",
               "inputs": {"今まで": item}, "models": {}}, path)
    read = load_spec(path)["inputs"]["今まで"]
    assert read == {"shape": [2, 2], "dtype": "float32",
                    "source": ["位置_prev1", "位置"]}
