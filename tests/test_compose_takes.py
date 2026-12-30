"""
学習の後に使う値で, 式の途中の名前に測った値を渡すテスト. 残した定義に作り直した
値を渡した答えを, 学習を終えたモデルで直接計算した答えと比べる
"""
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch

from ml_found.compose import definition_errors, portable
from ml_modelcontrol import compare_seen
from test_compose import learn
from test_compose_portable import left, network


# 向きから受ける電波を式で作り, 電波から向きを当てる課題
WAVES = {
    "constants": {"並び": [list(range(6))]}, "places": {"向き": [-1, 1]},
    "models": {"A": {}},
    "values": {
        "きれいな波": "exp(1j * pi * sin(向き) * 並び)",
        "波": "きれいな波 + 0.05 * (noise(向き * 並び) + 1j * noise(向き * 並び))",
        "特徴": "cat(real(波), imag(波), dim=1)"
    },
    "terms": {"差": {"formula": "mean((A(特徴) - 向き)^2)"}}, "points": 32
}

# 2 つの音を重ねて, 分ける課題. 渡すのは, 重なった 1 チャンネルの音
SOUNDS = {
    "models": {"S": {}}, "values": {"重なった音": "音[:, :1] + 音[:, 1:]"},
    "terms": {"差": {"formula": "mean((S(重なった音[:, 0]) - 音[:, 0])^2)"}},
    "uses": {"分けた音": {"formula": "S(重なった音[:, 0])",
                         "takes": {"重なった音": "音"}}}
}


def heard(angles: torch.Tensor) -> torch.Tensor:
    """
    向きから, 雑音の無い電波を作る関数

    Parameters
    ----------
    angles: torch.Tensor
        (件数, 1) の向き

    Returns
    ----------
    waves: torch.Tensor
        (件数, 6) の電波
    """
    turns = math.pi * torch.sin(angles) * torch.arange(6)
    waves = torch.polar(torch.ones_like(turns), turns)

    return waves


def sounds() -> dict:
    """
    分割ごとの, 2 チャンネルの音を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    tensors: dict
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {"音": torch.randn(20, 2, 16, generator=generator)}
               for split in ("train", "valid")}

    return tensors


def test_measured_values_are_taken(tmp_path: Path) -> None:
    """
    式で作った電波の代わりに, 測った電波を渡して向きを計算できることと, 学習で見
    た範囲と見本が残ること, 学習の結果が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composers = []
    for name, use in (("before", {}), ("after", {"takes": {"波": None}})):
        definition = {**WAVES, "uses": {
            "推定した向き": {"formula": "A(特徴)", **use}
        }}
        composers.append(learn(tmp_path / name, definition,
                               {"A": network({"x": 12}, 1)}, epochs=3))
    (before, first), (composer, run_dir) = composers
    for old, new in zip(before.model.parameters(),
                        composer.model.parameters()):
        assert torch.equal(old, new)
    for path in (first / "samples").glob("use_1*"):
        if path.is_file():
            assert path.read_bytes() == (
                run_dir / "samples" / path.name
            ).read_bytes()

    # 渡すのは波だけで, 答えを知りたい向きは渡さない
    models, reasons = left(run_dir)
    assert not reasons
    model = models["推定した向き"]
    assert list(model.spec["inputs"]) == ["波"]
    item = model.spec["inputs"]["波"]
    assert item["shape"] == [2, 6] and item["dtype"] == "complex64"
    assert not {"low", "high", "source"} & {*item}
    waves = heard(torch.linspace(-1, 1, 9)[:, None])
    network_of = composer.model.eval().callables["A"]
    with torch.no_grad():
        expected = network_of(torch.cat([waves.real, waves.imag], dim=1))
        torch.testing.assert_close(model(波=waves), expected)

    # 学習で見た範囲から, 単位の違う値を見分ける
    assert item["seen"]["count"] == 1024
    assert not compare_seen(item["seen"], waves).outside.any()
    assert compare_seen(item["seen"], 1000 * waves).outside.all()

    # 見本を渡すと, 元の向きに近い答えでなくても, 有限の答えが返る
    samples = np.load(run_dir / "formulas" / "1_takes.npz")
    assert samples.files == ["波"] and samples["波"].shape == (8, 6)
    assert samples["波"].dtype == np.complex64
    with torch.no_grad():
        assert model(波=torch.from_numpy(samples["波"])).isfinite().all()


def test_files_are_taken_like_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音のファイルで渡す値には, 読み方を借りるデータの名前と, 途中の値の形が残るこ
    とと, 元のデータから作った値は見本に残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(portable, "sources_of", lambda _: {"音": "audio"})
    composer, run_dir = learn(tmp_path, SOUNDS, {"S": network({"x": 16}, 16)},
                              tensors=sounds(), epochs=1)
    models, reasons = left(run_dir)
    assert not reasons
    model = models["分けた音"]
    item = model.spec["inputs"]["重なった音"]
    assert item["shape"] == [2, 1, 16] and item["source"] == "audio"
    assert item["seen"]["count"] == 20
    mixed = torch.randn(3, 1, 16)
    with torch.no_grad():
        expected = composer.model.eval().callables["S"](mixed[:, 0])
        torch.testing.assert_close(model(重なった音=mixed), expected)
    assert not [*(run_dir / "formulas").glob("*_takes.npz")]


@pytest.mark.parametrize("source, rates", [
    ("音", {"重なった音": 8000}), (None, None)
])
def test_rate_of_borrowed_sound_is_left(
    source: Optional[str], rates: Optional[dict], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音のファイルで渡す値には, 読み方を借りる音の周波数が一覧に残り, 配列で渡す値
    には残らないことを確かめる関数

    Parameters
    ----------
    source: Optional[str]
        読み方を借りるデータの名前 (配列で渡すなら None)
    rates: Optional[dict]
        一覧に残る, 渡す名前からの周波数
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(portable, "sources_of", lambda _: {"音": "x"})
    use = {**SOUNDS["uses"]["分けた音"], "takes": {"重なった音": source}}
    _, run_dir = learn(
        tmp_path, {**SOUNDS, "uses": {"分けた音": use}},
        {"S": network({"x": 16}, 16)}, tensors=sounds(), epochs=1,
        sample_rates={"音": 8000}
    )
    index = json.loads(
        (run_dir / "formulas" / "index.json").read_text("utf-8")
    )
    item = index["formulas"][0]
    assert item["reason"] is None and item["rates"] == rates


def test_columns_of_taken_data_are_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データの値を表で渡す名前には, データセットの中の列の名前が定義の ui に残り, 計算
    した値を渡す名前には残らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    names = {"材質": "材質 (棒)", "強さ": "強さ", "温度": "温度"}
    monkeypatch.setattr(portable, "sources_of", lambda _: names)
    generator = torch.Generator().manual_seed(0)
    tensors = {split: {
        "材質": torch.randint(3, (20, 1), generator=generator).float(),
        "強さ": torch.rand(20, 1, generator=generator),
        "温度": torch.rand(20, 1, generator=generator)
    } for split in ("train", "valid")}
    passed = "cat(one_hot(材質[:, 0], 3), 強さ, 場所, dim=1)"
    definition = {
        "models": {"u": {}},
        "values": {"場所": "uniform_noise(強さ)", "渡す値": passed},
        "terms": {"差": {"formula": "mean((u(渡す値) - 温度)^2)"}},
        "uses": {
            "好きな場所の温度": {
                "formula": "u(渡す値)",
                "takes": {"場所": None, "強さ": None, "材質": None}
            },
            "途中からの温度": {"formula": "u(渡す値)",
                             "takes": {"渡す値": None}},
            "棒の温度": {"formula": f"u({passed.replace('場所', '0 * 強さ')})"}
        }
    }
    _, run_dir = learn(tmp_path, definition, {"u": network({"x": 5}, 1)},
                       tensors=tensors, epochs=1)
    models, reasons = left(run_dir)
    assert not reasons
    spec = models["好きな場所の温度"].spec
    assert spec["ui"] == {"columns": {
        name: names[name] for name in spec["inputs"] if name != "場所"
    }}
    assert not any("source" in item for item in spec["inputs"].values())
    assert "ui" not in models["途中からの温度"].spec
    assert "ui" not in models["棒の温度"].spec


def test_source_name_is_needed(tmp_path: Path) -> None:
    """
    データセットの中の名前が分からなければ, ファイルで渡す定義を残さずに理由を書
    くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, SOUNDS, {"S": network({"x": 16}, 16)},
                       tensors=sounds(), epochs=1)
    index = json.loads(
        (run_dir / "formulas" / "index.json").read_text("utf-8")
    )
    assert "データセットの中の名前が分からない" in index["formulas"][0]["reason"]


def test_loop_values_and_conditions_are_taken(tmp_path: Path) -> None:
    """
    繰り返しで進めた動きと, 一緒に使う座標を渡して, 係数を計算できることを確かめ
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
        "places": {"減り": [0.1, 1], "始め": [1, 2]}, "models": {"K": {}},
        "loops": {"進む": {"steps": 5, "state": {
            "u": {"start": "始め", "next": "u - 0.1 * 減り * u"}
        }}},
        "values": {"動き": "einsum('abc->bac', u)[:, :, 0]"},
        "terms": {"差": {"formula": "mean((K(動き, 始め) - 減り)^2)"}},
        "uses": {"減り方": {"formula": "K(動き, 始め) + 0 * noise(始め)",
                          "takes": {"動き": None, "始め": None}}}
    }
    composer, run_dir = learn(
        tmp_path, definition, {"K": network({"x": 6, "y": 1}, 1)}, epochs=1
    )
    models, reasons = left(run_dir)
    assert not reasons
    model = models["減り方"]
    assert list(model.spec["inputs"]) == ["動き", "始め"]
    assert "loops" not in model.spec and model.needs == ["generator"]
    moves, start = torch.rand(4, 6), torch.rand(4, 1)
    with torch.no_grad():
        torch.testing.assert_close(
            model(動き=moves, 始め=start, generator=torch.Generator()),
            composer.model.eval().callables["K"](moves, start)
        )


def test_steps_of_measured_start_are_left(tmp_path: Path) -> None:
    """
    測った始めの値を渡して, 繰り返しの全ての回の値を計算できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"始め": [1, 2]}, "unknowns": {"減り": {"low": 0.1, "high": 1}},
        "values": {"熱": "2 * 始め"},
        "loops": {"進む": {"steps": 5, "state": {
            "u": {"start": "熱", "next": "u - 0.1 * 減り * u"}
        }}},
        "terms": {"差": {"formula": "mean((u[-1] - 始め)^2)"}},
        "uses": {"冷め方": {"formula": "u", "takes": {"熱": None}}}
    }
    composer, run_dir = learn(tmp_path, definition, {}, epochs=1)
    models, reasons = left(run_dir)
    assert not reasons
    model, fresh = models["冷め方"], torch.rand(3, 1)
    assert list(model.spec["inputs"]) == ["熱"]
    rate = composer.model.unknowns.actual()["減り"].detach()
    torch.testing.assert_close(model(熱=fresh), torch.stack([
        fresh * (1 - 0.1 * rate) ** step for step in range(6)
    ], dim=1))


def test_values_made_together_are_told() -> None:
    """
    同じ繰り返しで進める 2 つの値の片方だけを渡すと, もう片方を計算し直せないこ
    とを, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "places": {"始め": [1, 2]}, "models": {"K": {}},
        "loops": {"進む": {"steps": 3, "state": {
            "u": {"start": "始め", "next": "u + 0.1 * v"},
            "v": {"start": "0 * 始め", "next": "v - 0.1 * u"}
        }}},
        "terms": {"差": {"formula": "mean((K(u[-1], v[-1]) - 始め)^2)"}},
        "uses": {"始まり": {"formula": "K(u[-1], v[-1])",
                          "takes": {"u": None}}}
    }
    nets = {"K": network({"x": 1, "y": 1}, 1)}
    errors = definition_errors(definition, nets)
    assert len(errors) == 1 and "takes に v: null も足して" in errors[0]


@pytest.mark.parametrize("values, formula, takes, words", [
    ({"点": "uniform(64, 1)", "物": "uniform(8, 3)"},
     "K(点) @ transpose(物)", ["点", "物"], "点 は 64 件、物 は 8 件なので"),
    ({"点": "uniform(8, 1)", "物": "uniform(64, 3)"},
     "K(点) @ transpose(物) + 0.1 * noise(K(点) @ transpose(物))",
     ["点", "物"], "点 は 8 件、物 は 64 件なので"),
    ({"物": "uniform(5, 3)"}, "K(始め) @ transpose(物)", ["始め", "物"],
     "始め は学習で 1 回に使う件数、物 は 5 件なので"),
])
def test_uneven_values_are_told(
    values: dict, formula: str, takes: list, words: str
) -> None:
    """
    件の数が違う値は, 使うときに 1 件ずつ組にして渡せないことを, 学習の前に伝える
    ことを確かめる関数

    Parameters
    ----------
    values: dict
        途中の量
    formula: str
        使う値の式
    takes: list
        渡す名前
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {
        "places": {"始め": [1, 2]}, "models": {"K": {}}, "values": values,
        "terms": {"差": {"formula": f"mean(({formula})^2)"}},
        "uses": {"答え": {"formula": formula, "takes": dict.fromkeys(takes)}}
    }
    error, = definition_errors(definition, {"K": network({"x": 1}, 3)})
    assert "一緒に渡す値は、件数をそろえてください" in error and words in error

    # どの件にも同じ値として constants に移すと, 残りの値だけで使える
    kept, _ = takes
    moved = {name: text for name, text in values.items() if name != kept}
    assert not definition_errors({
        **definition, "constants": moved,
        "values": {name: text for name, text in values.items()
                   if name == kept},
        "uses": {"答え": {"formula": formula, "takes": {kept: None}}}
    }, {"K": network({"x": 1}, 3)})


@pytest.mark.parametrize("values, takes", [
    ({"点": "uniform(64, 1)", "条件": "2 * uniform(1, 1)"}, ["点", "条件"]),
    ({"点": "uniform(64, 1)", "条件": "2 * uniform(1, 1)"}, ["条件", "点"]),
    ({"条件": "2 * uniform(1, 1)"}, ["点", "条件"])
])
def test_a_single_value_is_given_with_every_item(
    tmp_path: Path, values: dict, takes: list
) -> None:
    """
    1 件だけ作り, 学習ではどの件にも同じ値を使う条件も, 使うときには件ごとに違う値
    を渡せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    values: dict
        途中の量 (点 が無ければ, 点 は座標)
    takes: list
        渡す名前

    Returns
    ----------
    None
    """
    formula = "K(点 + 条件)"
    definition = {
        "places": {"点": [1, 2]} if "点" not in values else {},
        "models": {"K": {}}, "values": values,
        "terms": {"差": {"formula": f"mean(({formula} - 点 * 条件)^2)"}},
        "uses": {"答え": {"formula": formula, "takes": dict.fromkeys(takes)}}
    }
    composer, run_dir = learn(tmp_path, definition,
                              {"K": network({"x": 1}, 1)}, epochs=1)
    models, reasons = left(run_dir)
    assert not reasons
    model, network_of = models["答え"], composer.model.eval().callables["K"]
    point, condition = torch.rand(5, 1), 2 * torch.rand(5, 1)
    with torch.no_grad():
        torch.testing.assert_close(model(点=point, 条件=condition),
                                   network_of(point + condition))

    # 条件の範囲は, 学習のときと同じように何回か引き直した値で測る
    seen = model.spec["inputs"]["条件"]["seen"]
    assert seen["count"] == 16
    assert not compare_seen(seen, torch.ones(1, 1)).outside.any()
    assert compare_seen(seen, torch.full((1, 1), 1000.0)).outside.all()


@pytest.mark.parametrize("use, words", [
    ({"takes": ["波"]}, "{波: null} のように書いて"),
    ({"takes": {"波": 3}}, "{波: null} のように書いて"),
    ({"takes": {"波": "向き", "きれいな波": None}}, "混ぜられません"),
    ({"formula": "A(特徴) <= 0", "takes": {"波": None}, "outline": True},
     "どちらか 1 つだけ"),
    ({"takes": {"電波": None}},
     "takes の 電波 は、測った値を渡せる名前ではありません。渡せる名前: 向き、"
     "きれいな波、波、特徴。"),
    ({"takes": {"並び": None}}, "takes の 並び は、測った値を渡せる名前では"),
    ({"takes": {"波": None, "向き": None}},
     "takes の 向き は、この式の計算に使いません"),
    ({"formula": "A(特徴) - 向き", "takes": {"波": None}},
     "波 を渡しても、計算には 向き も要ります。測った値を一緒に渡すなら、takes を "
     "{波: null, 向き: null} としてください"),
    ({"takes": {"波": "音"}}, "音 は、データの名前ではありません"),
])
def test_wrong_takes_are_told(use: dict, words: str) -> None:
    """
    測った値を渡せない書き方を, 学習の前に理由と一緒に止めることを確かめる関数

    Parameters
    ----------
    use: dict
        使う値の書き方
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {**WAVES, "uses": {
        "答え": {"formula": "A(特徴)", **use}
    }}
    errors = definition_errors(definition, {"A": network({"x": 12}, 1)})
    assert len(errors) == 1 and words in errors[0], errors


@pytest.mark.parametrize("values, takes, words", [
    ({"重なった音": "音 - mean(音, dim=0)"}, "音",
     "ほかの件の値も使って計算しているので"),
    ({"重なった音": "einsum('abc->cab', 音)"}, None,
     "takes の 重なった音 は、2 番目の軸に件が並んでいます。einsum('abc->bac', "
     "重なった音) を途中の量にして"),
    ({"重なった音": "mean(音)"}, None, "件ごとの値になりません"),
    ({"重なった音": "音[:, :1, ::2]"}, "音",
     "重なった音 の 1 件の形 (1, 8) は、音 の形 (2, 16) と同じ読み方のファイルで"
     "は渡せません"),
    ({"重なった音": "音 * (1 + 0j)"}, "音", "ファイルでは渡せません"),
])
def test_unusable_values_are_told(
    values: dict, takes: str, words: str
) -> None:
    """
    件ごとに決まらない値と, ファイルで読めない形の値を, 学習の前に止めることを確
    かめる関数

    Parameters
    ----------
    values: dict
        途中の量
    takes: str
        読み方を借りるデータの名前
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {
        **SOUNDS, "values": values,
        "terms": {"差": {"formula": "mean((S(音[:, 0]) - 音[:, 1])^2)"}},
        "uses": {"答え": {"formula": "abs(重なった音)",
                         "takes": {"重なった音": takes}}}
    }
    errors = definition_errors(definition, {"S": network({"x": 16}, 16)},
                               sounds())
    assert len(errors) == 1 and words in errors[0], errors
