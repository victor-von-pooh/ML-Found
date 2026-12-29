"""
使う値のうち音になるものを, 聞ける WAV にして実験に残すテスト. 残した WAV の値を,
学習を終えたモデルで直接計算した値と比べる
"""

import json
import math
from pathlib import Path
import wave

import numpy as np
import pytest
import torch
from torch import nn

from ml_found import load_evaluations
from ml_found.compose import definition_errors
from ml_found.compose import sounds
from ml_found.experiment.results import load_samples
from ml_modelcontrol import build_model, default_spec
from test_compose import learn, solution

# 1 つの音のサンプル数と, サンプリング周波数
SAMPLES, RATE = 400, 8000

# 混ざった音を, 高い音と低い音に分ける課題
UNMIX = {
    "models": {"S": {}},
    "terms": {"分ける誤差": {
        "formula": "mse(S(mix)[:, 0:1], high) + mse(S(mix)[:, 1:2], low)"
    }}
}

# 分けた音の横に, もとの音と正解の音を並べる使う値
HIGH = {"formula": "S(mix)[:, 0:1]", "beside": ["high", "mix"]}


def sound_net(channels: int = 2) -> dict:
    """
    音を受け取り, 同じ長さの音を返す小さいモデルを作る関数

    Parameters
    ----------
    channels: int = 2
        返す音の数

    Returns
    ----------
    nets: dict
        名前からモデル
    """
    torch.manual_seed(0)
    nets = {"S": nn.Conv1d(1, channels, 9, padding=4)}

    return nets


def sound_tensors(samples: int = SAMPLES, loud: float = 0.4) -> dict:
    """
    分割ごとの, 高い音と低い音と, その 2 つを混ぜた音を作る関数

    Parameters
    ----------
    samples: int = SAMPLES
        1 つの音のサンプル数
    loud: float = 0.4
        1 つの音の大きさ (混ぜた音は, この 2 倍まで)

    Returns
    ----------
    tensors: dict
        分割の名前から, 名前を付けたデータ
    """
    generator = torch.Generator().manual_seed(0)
    times, tensors = torch.arange(samples) / RATE, {}
    for split, count in (("train", 12), ("valid", 6), ("test", 6)):
        starts = 6 * torch.rand(count, 1, 1, generator=generator)
        high = loud * torch.sin(2 * math.pi * 1500 * times + starts)
        low = loud * torch.sin(2 * math.pi * 200 * times + starts)
        tensors[split] = {"mix": high + low, "high": high, "low": low}

    return tensors


def heard(run_dir: Path) -> dict[str, tuple[dict, np.ndarray, int]]:
    """
    実験に残した音を全て読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: dict[str, tuple[dict, np.ndarray, int]]
        見本の名前から, 一覧の項目と, (チャンネル, サンプル) の値と, サンプリング周波数
    """
    found = {}
    for item in load_samples(run_dir):
        if item["kind"] != "audio":
            continue
        with wave.open(str(run_dir / "samples" / item["file"])) as file:
            values = np.frombuffer(file.readframes(file.getnframes()), "<i2")
            values = values.reshape(-1, file.getnchannels()).T / 32767
            found[item["name"]] = item, values, file.getframerate()

    return found


def rates(*names: str) -> dict:
    """
    音のデータのサンプリング周波数を書く関数

    Parameters
    ----------
    names: str
        音のデータの名前

    Returns
    ----------
    rates: dict
        名前から数
    """
    rates = {name: RATE for name in names}

    return rates


def test_sounds_beside(tmp_path: Path) -> None:
    """
    もとの音, 求めた音, 比べる音が, 同じ件の順に WAV で残り, 波の図も残ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = sound_tensors()
    definition = {**UNMIX, "uses": {"高い音": HIGH}}
    composer, run_dir = learn(
        tmp_path, definition, sound_net(), tensors=tensors, epochs=2,
        sample_rates=rates("mix", "high", "low")
    )
    data = tensors["test"]
    with torch.no_grad():
        made = composer.model.networks["S"](data["mix"])[:, :1]
    found = heard(run_dir)
    assert list(found) == [f"use_1_{item}_sound_{order}"
                           for item in range(1, 5) for order in range(1, 4)]
    right = {"もとの音「mix」": data["mix"], "求めた音「高い音」": made,
             "比べる音「high」": data["high"]}
    for item in range(4):
        for order, (words, values) in enumerate(right.items(), 1):
            sample, sound, rate = found[f"use_1_{item + 1}_sound_{order}"]
            assert rate == RATE
            np.testing.assert_allclose(sound, values[item].numpy(),
                                       atol=1e-4)
            assert sample["caption"] == (
                f"{words}(テスト用の {item + 1} 件目、8,000 Hz、0.05 秒)。"
            )
            assert (sample["title"], sample["split"]) == ("高い音", "test")
            assert "partial" not in sample

    # 波の図も, 音が無いときと同じように残る
    curves = [item for item in load_evaluations(run_dir)
              if item["name"].startswith("use_")]
    assert [item["name"] for item in curves] == [
        f"use_1_{item}" for item in range(1, 5)
    ]
    assert curves[0]["columns"] == ["番号", "high", "mix", "高い音"]


@pytest.mark.parametrize("item, given, names", [
    # サンプリング周波数が分からなければ, 波の図だけ
    ({"formula": "S(mix)[:, 0:1]"}, {}, []),
    # 音のデータと長さの違う値は, 音とみなさない
    ({"formula": "S(mix)[:, 0:1, 0:100]"}, rates("mix"), []),
    # 長さが同じ音の数が 2 通りあれば, 使う値の数は決められない
    ({"formula": "S(mix)[:, 0:1]"}, {"mix": RATE, "high": 4000},
     ["もとの音「mix」"]),
    # 数を書けば, 音のデータが無くても残り, 同じ長さの値にも使う
    ({"formula": "S(mix)[:, 0:1, 0:100]", "sound": 16000,
      "beside": ["low", "low[:, :, 0:100]"]}, {},
     ["求めた音「値」", "比べる音「low[:, :, 0:100]」"]),
    ({"formula": "S(mix)[:, 0]", "sound": 16000}, rates("mix"),
     ["求めた音「値」"]),
    # 数の少ない値の横の音も聞ける
    ({"formula": "mean(S(mix), dim=2)", "beside": ["mix"]}, rates("mix"),
     ["もとの音「mix」"]),
    # もとの音と数の違う音は, 左右の音にせず 1 つずつに分ける
    ({"formula": "S(mix)", "beside": ["mix"]}, rates("mix"),
     ["もとの音「mix」", "求めた音「値 1」", "求めた音「値 2」"]),
    ({"formula": "S(mix)", "sound": RATE}, {},
     ["求めた音「値 1」", "求めた音「値 2」"])
])
def test_which_are_sounds(
    tmp_path: Path, item: dict, given: dict, names: list
) -> None:
    """
    サンプリング周波数が分かる値だけを, 音にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    item: dict
        使う値の設定
    given: dict
        音のデータのサンプリング周波数
    names: list
        1 件目に残る音の説明の始め

    Returns
    ----------
    None
    """
    _, run_dir = learn(tmp_path, {**UNMIX, "uses": {"値": item}}, sound_net(),
                       tensors=sound_tensors(), epochs=1, sample_rates=given)
    found = {name: values for name, values in heard(run_dir).items()
             if name.startswith("use_1_1_")}
    assert [sample["caption"].split("(テスト用の")[0]
            for sample, *_ in found.values()] == names
    if item.get("sound"):
        assert {rate for name, (sample, _, rate) in found.items()
                if "もとの音" not in sample["caption"]} == {item["sound"]}


def test_stereo_sounds(tmp_path: Path) -> None:
    """
    音のデータが左右の 2 チャンネルなら, 求めた音も 1 つの左右の音で残すことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = {split: {"pair": torch.cat([data["high"], data["low"]], dim=1)}
               for split, data in sound_tensors().items()}
    definition = {"models": {"S": {}}, "terms": {"差": {
        "formula": "mse(S(pair[:, 0:1]), pair)"
    }}, "uses": {"左右の音": {"formula": "S(pair[:, 0:1])"}}}
    _, run_dir = learn(tmp_path, definition, sound_net(), tensors=tensors,
                       epochs=1, sample_rates=rates("pair"))
    found = heard(run_dir)
    assert [name for name in found if name.startswith("use_1_1_")] == [
        "use_1_1_sound_1", "use_1_1_sound_2"
    ]
    _, sound, _ = found["use_1_1_sound_1"]
    np.testing.assert_allclose(sound, tensors["test"]["pair"][0].numpy(),
                               atol=1e-4)
    assert found["use_1_1_sound_2"][1].shape == (2, SAMPLES)


def test_same_loudness(tmp_path: Path) -> None:
    """
    大きい値の音は, 同じ件の音を全て同じ倍率で小さくし, 説明に書くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    tensors = sound_tensors(loud=3.0)
    definition = {**UNMIX, "uses": {"高い音": HIGH}}
    composer, run_dir = learn(
        tmp_path, definition, sound_net(), tensors=tensors, epochs=1,
        sample_rates=rates("mix")
    )
    data, found = tensors["test"], heard(run_dir)
    with torch.no_grad():
        made = composer.model.networks["S"](data["mix"])[:, :1]
    for item in range(4):
        values = [value[item] for value in (data["mix"], made, data["high"])]
        scale = 1 / max(float(value.abs().max()) for value in values)
        assert scale < 0.5
        for order, value in enumerate(values, 1):
            sample, sound, _ = found[f"use_1_{item + 1}_sound_{order}"]
            np.testing.assert_allclose(sound, scale * value.numpy(),
                                       atol=1e-4)
            assert (f"大きい値で音が割れないように、この件の音を全て {scale:.3g} "
                    "倍にしています。") in sample["caption"]


@pytest.mark.parametrize("limits, seconds", [
    # 秒の上限と, ファイルの大きさの上限 (1 サンプルが 2 バイト)
    ({"SECONDS": 0.02}, 0.02), ({"MOST_BYTES": 480}, 0.03)
])
def test_long_sounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limits: dict,
    seconds: float
) -> None:
    """
    長い音は, どの音も始めの同じ秒数だけを残し, 切ったと書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする道具
    limits: dict
        上限の名前から値
    seconds: float
        残る秒数

    Returns
    ----------
    None
    """
    for name, value in limits.items():
        monkeypatch.setattr(sounds, name, value)
    tensors = sound_tensors()
    _, run_dir = learn(
        tmp_path, {**UNMIX, "uses": {"高い音": HIGH}}, sound_net(),
        tensors=tensors, epochs=1, sample_rates=rates("mix")
    )
    found = heard(run_dir)
    assert len(found) == 12
    for sample, sound, _ in found.values():
        assert sound.shape == (1, round(seconds * RATE))
        assert sample["partial"] is True
        assert (f"長いので、全部で 0.05 秒あるうちの、始めの {seconds} 秒だけを残し"
                "ています。") in sample["caption"]
    np.testing.assert_allclose(
        found["use_1_1_sound_1"][1],
        tensors["test"]["mix"][0, :, :round(seconds * RATE)].numpy(),
        atol=1e-4
    )


def test_broken_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    値に無限大があれば, 音だけを残さず, 波の図と学習の結果は残すことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        エラーの文を集める道具

    Returns
    ----------
    None
    """
    definition = {**UNMIX, "uses": {
        "割った値": {"formula": "S(mix)[:, 0:1] / (mix > 0.2)"}, "高い音": HIGH
    }}
    _, run_dir = learn(tmp_path, definition, sound_net(),
                       tensors=sound_tensors(), epochs=1,
                       sample_rates=rates("mix"))
    names = {name.split("_sound")[0] for name in heard(run_dir)}
    assert names == {f"use_2_{item}" for item in range(1, 5)}
    assert {item["name"][:5] for item in load_evaluations(run_dir)
            if item["name"].startswith("use_")} == {"use_1", "use_2"}
    log = next(run_dir.glob("*.log")).read_text(encoding="utf-8")
    assert "使う値「割った値」の見本を残せませんでした: 音の値に nan か無限大" in log


@pytest.mark.parametrize("high, count", [(0.25, 2000), (3.0, 20000)])
def test_sound_of_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, high: float, count: int
) -> None:
    """
    時刻の座標から音を作る式を, サンプリング周波数に合わせた間隔の時刻で計算して残
    すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする道具
    high: float
        時刻の範囲の終わり
    count: int
        残るサンプル数

    Returns
    ----------
    None
    """
    monkeypatch.setattr(sounds, "SECONDS", 2.5)
    monkeypatch.setattr(sounds, "POINTS", 999)
    definition = {
        "places": {"t": [0, high], "x": [0, 1]}, "unknowns": {"a": {}},
        "values": {"u": "a * sin(3.141592653589793 * x) * cos(1000 * t)"},
        "terms": {"始め": {"formula": "mean((at(u, t=0, x=0.5) - 0.8)^2)"}},
        "uses": {"弦の音": {"formula": "at(u, x=0.5)", "sound": RATE},
                 "弦の動き": {"formula": "u"}}
    }
    _, run_dir = learn(tmp_path, definition, epochs=3)
    (name, (sample, sound, rate)), = heard(run_dir).items()
    assert (name, rate) == ("use_1_sound_1", RATE)
    times = torch.linspace(0, high, round(high * RATE))[:count]
    size = solution(run_dir)["a"]
    np.testing.assert_allclose(
        sound[0], size * torch.cos(1000 * times).numpy(), atol=2e-3
    )
    partial = high > 2.5
    assert sample.get("partial", False) == partial
    assert ("求めた音「弦の音」(t の 1 を 1 秒とみなした音、8,000 Hz"
            in sample["caption"])
    assert ("全部で 3 秒あるうちの、始めの 2.5 秒だけ" in sample["caption"]) == (
        partial
    )


def test_sounds_of_calculation(tmp_path: Path) -> None:
    """
    学習の無い計算だけの課題でも, 時刻の座標から作った音と, 音のデータから計算した
    音を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "places": {"t": [0, 0.25]},
        "values": {"和音": "0.4 * (sin(1000 * t) + sin(1500 * t))"},
        "uses": {"作った音": {"formula": "和音", "sound": RATE},
                 "半分の音": {"formula": "0.5 * mix", "beside": ["mix"]}}
    }
    tensors = sound_tensors()
    composer, run_dir = learn(tmp_path, definition, tensors=tensors,
                              sample_rates=rates("mix"))
    assert composer.composition.calculated
    found = heard(run_dir)
    assert {rate for _, _, rate in found.values()} == {RATE}
    times = torch.linspace(0, 0.25, 2000)
    chord = 0.4 * (torch.sin(1000 * times) + torch.sin(1500 * times))
    np.testing.assert_allclose(
        found["use_1_sound_1"][1][0], chord.numpy(), atol=2e-3
    )

    # もとの音と, 求めた半分の音の順
    mix = tensors["test"]["mix"][0, 0].numpy()
    for order, size in ((1, 1), (2, 0.5)):
        np.testing.assert_allclose(
            found[f"use_2_1_sound_{order}"][1][0], size * mix, atol=2e-3
        )


@pytest.mark.parametrize("shape, formula", [
    ([SAMPLES], "s"), ([3, SAMPLES], "s[1]")
])
def test_unknown_sounds(tmp_path: Path, shape: list, formula: str) -> None:
    """
    求める値そのものが音の課題でも, 数を書けば聞けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    shape: list
        求める値の形
    formula: str
        使う値の式

    Returns
    ----------
    None
    """
    definition = {
        "unknowns": {"s": {"shape": shape, "low": -1, "high": 1}},
        "terms": {"差": {"formula": "mean((s - 0.5)^2)"}},
        "uses": {"求めた波": {"formula": formula, "sound": RATE}}
    }
    _, run_dir = learn(tmp_path, definition, epochs=3)
    (name, (sample, sound, _)), = heard(run_dir).items()
    assert name == "use_1_sound_1"
    value = np.array(solution(run_dir)["s"])
    value = value if value.ndim == 1 else value[1]
    np.testing.assert_allclose(sound[0], value, atol=1e-4)
    # 件の無い値なので, 何の何件目かは書かない
    assert sample["caption"].startswith(
        "求めた音「求めた波」(8,000 Hz、0.05 秒)。"
    )


@pytest.mark.parametrize("definition, nets, starts", [
    # 雑音から作る音は, 作った件とデータの件を分けて書く
    ({"models": {"S": {}}, "terms": {"差": {
        "formula": "(mean(S(normal(16, 1, 400))^2) - mean(mix^2))^2"
    }}, "uses": {"音": {
        "formula": "S(normal(件数, 1, 400))[:, 0:1]", "beside": ["mix"]
    }}}, True, ["求めた音「音」(作った 1 件目、", "比べる音「mix」(テスト用の 1 件目、"]),
    # データの件ごとに求める音
    ({"unknowns": {"s": {"shape": [1, SAMPLES], "each": True}},
      "terms": {"差": {"formula": "mse(s, mix)"}},
      "uses": {"音": {"formula": "s", "beside": ["mix"]}}}, False,
     ["求めた音「音」(学習用の 1 件目、", "比べる音「mix」(学習用の 1 件目、"])
])
def test_items_of_sounds(
    tmp_path: Path, definition: dict, nets: bool, starts: list
) -> None:
    """
    モデルにデータを渡さない課題でも, 音ごとに何の何件目かを書くことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    definition: dict
        config の compose
    nets: bool
        モデルを使うか
    starts: list
        1 件目の音の説明の始め

    Returns
    ----------
    None
    """
    _, run_dir = learn(
        tmp_path, definition, sound_net() if nets else None,
        tensors=sound_tensors(), epochs=2, sample_rates=rates("mix")
    )
    found = heard(run_dir)
    assert len(found) == 8
    for order, words in enumerate(starts, 1):
        caption = found[f"use_1_1_sound_{order}"][0]["caption"]
        assert caption.startswith(f"{words}8,000 Hz、0.05 秒)。")


@pytest.mark.parametrize("item, words", [
    ({"formula": "S(mix)", "sound": 16}, "16 kHz なら 16000 です"),
    ({"formula": "S(mix)", "sound": "16000"}, "整数で書いてください"),
    ({"formula": "S(mix)", "sound": True}, "整数で書いてください"),
    ({"formula": "S(mix)", "sound": 500_000}, "384,000"),
    ({"formula": "x^2 + y^2 < 1", "sound": RATE, "outline": True},
     "sound (音) と outline (平面の形の輪郭) は、どちらか 1 つだけ"),
    ({"formula": "mean(S(mix), dim=2)", "sound": RATE},
     "この値は、1 件が 2 です。"),
    ({"formula": "mean(mean(S(mix), dim=2), dim=1)", "sound": RATE},
     "この値は、1 件が 1 つの数 です。"),
    ({"formula": "reshape(S(mix), -1, 2, 20, 20)", "sound": RATE},
     "この値は、1 件が 2 × 20 × 20 です。"),
    ({"formula": "x + y", "sound": RATE}, "動かす座標を時刻の 1 つだけ"),
    ({"formula": "0.1 * z", "sound": 1000}, "時刻の範囲が短すぎます")
])
def test_sound_errors(item: dict, words: str) -> None:
    """
    音にできない値を, 学習の前に理由と一緒に止めることを確かめる関数

    Parameters
    ----------
    item: dict
        使う値の設定
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    definition = {**UNMIX, "places": {
        "x": [0, 1], "y": [0, 1], "z": [0, 0.01]
    }, "uses": {"答え": item}}
    errors = definition_errors(definition, sound_net(), sound_tensors())
    assert len(errors) == 1, errors
    assert "「答え」" in errors[0] and words in errors[0]


@pytest.mark.parametrize("item, given, sound, known", [
    # もとの音と数の違う音は, 別々の音
    ({"formula": "S(mix)"}, rates("mix", "high"),
     {"rate": RATE, "axis": 1, "apart": True}, rates("mix")),
    ({"formula": "S(mix)[:, 0:1]"}, rates("mix"),
     {"rate": RATE, "axis": 1, "apart": False}, rates("mix")),
    # サンプルの軸が先にある値と, 1 本の波形
    ({"formula": "transpose(S(mix))"}, rates("mix"),
     {"rate": RATE, "axis": 0, "apart": True}, rates("mix")),
    ({"formula": "S(mix)[:, 0]"}, rates("mix"),
     {"rate": RATE, "axis": 0, "apart": False}, rates("mix")),
    # 書いた数は, 長さの違う値にも使う
    ({"formula": "S(mix)[:, 0:1, 0:100]", "sound": 16000}, rates("mix"),
     {"rate": 16000, "axis": 1, "apart": False}, rates("mix")),
    # 音とみなさない値
    ({"formula": "S(mix)[:, 0:1, 0:100]"}, rates("mix"), None, rates("mix")),
    ({"formula": "S(mix)[:, 0:1]"}, {}, None, None),
    # 雑音から作る音は, データの音を使わない
    ({"formula": f"S(normal(件数, 1, {SAMPLES}))[:, 0:1]"}, rates("mix"),
     {"rate": RATE, "axis": 1, "apart": False}, None)
])
def test_rates_are_left(
    tmp_path: Path, item: dict, given: dict, sound: dict, known: dict
) -> None:
    """
    新しいデータで計算した値も音として書けるように, 周波数, サンプルの軸, 別々の
    音とみなすかが, 式の値の一覧に残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    item: dict
        使う値の設定
    given: dict
        音のデータのサンプリング周波数
    sound: dict
        値を音として書くための決まり (音とみなさなければ None)
    known: dict
        値の計算に使う音のデータのサンプリング周波数 (使わなければ None)

    Returns
    ----------
    None
    """
    spec = default_spec({"x": {"shape": [1, SAMPLES]}},
                        {"out": {"shape": [2, SAMPLES]}}, width=4, depth=1)
    _, run_dir = learn(
        tmp_path, {**UNMIX, "uses": {"値": item}},
        {"S": build_model(spec, seed=0)}, tensors=sound_tensors(), epochs=1,
        sample_rates=given
    )
    index = json.loads(
        (run_dir / "formulas" / "index.json").read_text(encoding="utf-8")
    )
    [row] = index["formulas"]
    assert row["reason"] is None
    assert (row["sound"], row["rates"]) == (sound, known)

    # 学習の側で WAV にした値と, 音とみなす値が同じ
    made = [name for name, (sample, _, _) in heard(run_dir).items()
            if sample["caption"].startswith("求めた音")]
    assert bool(made) == (sound is not None)
    if sound:
        assert len({name.rpartition("_")[2] for name in made}) == (
            2 if sound["apart"] else 1
        )
