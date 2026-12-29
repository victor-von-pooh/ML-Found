from pathlib import Path
from typing import Optional

from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from ml_found.compose import Composition, definition_errors, whole
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.streams import generator_of
import ml_modelcontrol.formula.compute
from ml_modelcontrol.formula.syntax import FormulaError
from test_compose import evaluation, learn

# テストに使うデータの件数と, 測る式の値を比べるときの行
ROWS = 67
DEFINITION = {
    "places": {"p": [0, 1]}, "check_points": 40,
    "unknowns": {"a": {"start": 0.5}},
    "constants": {"mix": [[1, 2, 0], [0, 1, 0.5], [1, 0, 1]],
                  "table": [[1, 2], [3, 4], [5, 6]],
                  "grid": [[0], [0.5], [1]],
                  "cloud": [[index / 40, 1, index % 3]
                            for index in range(90)]},
    "models": {"u": {}, "logits": {}, "curve": {"inputs": ["x"]},
               "both": {"inputs": ["x"], "outputs": ["head", "tail"]},
               "after": {"inputs": ["centered"]}},
    "values": {
        "gap": "u(x) - y", "centered": "x - mean(x, dim=0)",
        "relation": "mean((y - mean(y)) * (curve - mean(curve)))",
        "share": "gap / max(abs(gap))", "slope": "d(curve, x)",
        "way": "normal(3, 8)", "shaken": "z + noise(z)",
        "twice": "2 * p", "thrice": "3 * p", "cubic": "twice^2 * thrice",
        "turned": "stack(z @ turn, sin(z @ turn), dim=2)[:, :, 1]",
        "paced": "z @ turn / (1 + step)"
    },
    "loops": {
        "進む": {"steps": 3, "state": {
            "s": {"start": "x", "next": "s + 0.1 * u(s) + a * y"},
            "total": {"start": "0", "next": "total + s"}
        }},
        "混ざる": {"steps": 2, "state": {
            "near": {"start": "y", "next": "near - 0.5 * mean(near, dim=0)"}
        }},
        "回す": {"steps": 3, "state": {
            "turn": {"start": "mix", "next": "turn - 0.1 * turn @ turn"},
            "size": {"start": "1", "next": "0.9 * size"}
        }}
    },
    "terms": {"差": {"formula": "mean(gap^2)"}}
}

# 1 回に渡す件数を変えても, 値が変わらない式
FORMULAS = [
    # 平均, 合計, 最大, 最小
    "mean(gap^2)", "sum(gap^2)", "max(abs(gap))", "min(curve)",
    "count(y > 0)", "sum(where(y > 0, y, 0)) / count(y > 0)", "mse(u(x), y)",
    "bce(u(x), y > 0)", "ce(logits(z), kind)", "ce(logits(z), partly)",
    "gauss_kl(x, y)", "kl(logits(z), 2 * logits(z))", "abs(mean(wave))",
    # 全件の値の並び, ばらつき, 関係
    "sqrt(mean(gap^2))", "relation / (std(y) * std(curve))", "std(gap)",
    "mean(sort(gap, dim=0)[10:20])", "norm(y)", "mean(share)",
    "sum(mean(z, dim=0)^2)", "chamfer(z, z @ mix)", "sum(dist(z))",
    # 件ごとの点の集まり. cloud と mix は, 件に依らない 1 つの集まり
    "chamfer(tables, 2 * tables)", "chamfer(tables, cloud)",
    "chamfer(cloud, tables @ mix)", "chamfer(tables, mix[:1]) / a",
    "chamfer(reshape(z, -1, 1, 3), tables)", "chamfer(z, cloud)",
    "chamfer(transpose(z), transpose(z @ mix))", "chamfer(mix, cloud)",
    "std(dist(tables))", "std(dist(tables, 2 * tables))",
    "mean(min(dist(tables, cloud), dim=2))", "std(dist(cloud, tables)[:, 3])",
    "std(min(dist(reshape(z, -1, 1, 3), tables), dim=2))",
    "max(dist(z, cloud))", "std(dist(stack(tables, 2 * tables, dim=1)))",
    "nce(z, z @ mix)", "max(cumsum(y, dim=0))", "sum(diff(y, dim=0)^2)",
    "std(max(x, y))", "max(sum(x), sum(y))", "std(roll(y, 1, dim=0))",
    "mean(cumprod(cos(y), dim=0))", "std(cumprod(z, dim=1)[:, -1])",
    "std(floor(3 * y) + 2 * ceil(x))",
    # 軸と形
    "max(sum(z^2, dim=1))", "std(softmax(logits(z), dim=-1)[:, 0])",
    "max(softmax(logits(z), dim=0))", "std(cosine(z, z @ mix))",
    "std(transpose(tables) @ tables)", "std(trace(tables))",
    "std(tables[:, 0, :] + z)", "std(table[kind])", "std(table[kind, 1])",
    "std(tables[:, kind])", "std(mix[1, kind])", "std(z[0, kind])",
    "std(mix[kind[0]])", "mean(y[argsort(-x[:, 0])[:9]])",
    "mean((z - (transpose(one_hot(kind, 3)) @ z)[kind])^2)",
    "sum(z[3])", "std(line)", "sum(line * line)", "std(x * a)",
    # まとめた軸を残す式
    "std(z / norm(z, dim=1, keepdim=True))",
    "std(z / max(z, dim=0, keepdim=True))", "std(y / sum(y, keepdim=True))",
    "std(sum(tables, dim=1, keepdim=True)[:, 0] * z)",
    "std(sum(s, dim=0, keepdim=True)[0] - y)",
    # 方程式と, 学習の進み具合
    "max(abs(y - z @ lstsq(z, y)))", "sum(lstsq(z, line, 0.1)^2)",
    "std(solve(tables + 9 * eye(3), z))",
    "std(solve(transpose(z) @ z, transpose(z) @ y))",
    "std(y * progress)", "std(at(y * progress, progress=0.5))",
    # モデル, 微分, 場所, 繰り返し
    "std(head) + max(tail)", "sum(after)", "std(slope)",
    "max(abs(d(slope, x)))", "std(at(curve, x=x + 1))",
    "sum(at(curve, x=0.5))", "sum(at(curve, x=grid)^2)", "std(s[-1])",
    "max(s)", "std(s - x)", "std(total[-1] / 3)", "sum(near[-1])", "a * 2",
    # 繰り返しの 1 歩の値で計算し直す式
    "std(at(turned, turn=turn[-1]))", "sum(at(z * size, size=size[-1]))",
    "std(at(paced, turn=turn[-1], step=2))", "std(at(y / (1 + step), step=2))",
    # 範囲から引いた点
    "sum(p^2)", "max(u(p)) - max(u(x))", "mean(dist(p))", "std(d(u(p), p))",
    "sum(at(curve, x=p))", "mean(at(d(cubic, twice), thrice=twice))",
    # 等号と不等号
    "mean(y) = 0.2", "y <= u(x)"
]

# 2 枚のグラフの頂点の値と, 辺の両端の頂点の番号
GRAPHS = [
    {"h": torch.tensor([[1.0], [2.0], [4.0]]),
     "head": torch.tensor([0, 1]), "tail": torch.tensor([1, 2])},
    {"h": torch.tensor([[7.0], [0.0]]), "head": torch.tensor([0, 1, 0]),
     "tail": torch.tensor([1, 0, 0])}
]


class Net(nn.Module):
    def __init__(self, inputs: int, outputs: int, parts: int = 1):
        # 親クラスのコンストラクタを呼び出す
        super(Net, self).__init__()

        # 出力を分ける数を保存
        self.parts = parts

        # 層の定義
        self.layers = nn.Sequential(
            nn.Linear(inputs, 16), nn.Tanh(), nn.Linear(16, outputs)
        )

    def forward(self, x: torch.Tensor) -> object:
        """
        出力を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            入力

        Returns
        ----------
        outputs: object
            出力か, 1 列ずつに分けた出力の組
        """
        outputs = self.layers(x)
        if self.parts > 1:
            outputs = outputs.chunk(self.parts, -1)

        return outputs


def networks_of() -> dict:
    """
    テストに使うモデルを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    networks: dict
        名前からモデル
    """
    torch.manual_seed(0)
    networks = {"u": Net(1, 1), "logits": Net(3, 3), "curve": Net(1, 1),
                "both": Net(1, 2, 2), "after": Net(1, 1)}

    return networks


def tensors_of(rows: int = ROWS) -> dict:
    """
    テストに使うデータを作る関数

    Parameters
    ----------
    rows: int = ROWS
        件数

    Returns
    ----------
    tensors: dict
        名前から値
    """
    torch.manual_seed(1)
    kind = torch.randint(0, 3, (rows,))
    # 始めの 20 件は, 正解の番号が無い
    partly = torch.where(torch.arange(rows) < 20, -100, kind)
    tensors = {
        "x": torch.randn(rows, 1), "y": torch.randn(rows, 1) + 0.3,
        "z": torch.randn(rows, 3), "line": torch.randn(rows), "kind": kind,
        "partly": partly, "tables": torch.randn(rows, 3, 3),
        "wave": torch.complex(torch.randn(rows, 2), torch.randn(rows, 2))
    }

    return tensors


def measured(
    formulas: list, size: int, definition: Optional[dict] = None
) -> list[float]:
    """
    1 回に渡す件数を決めて, 測る式の値を計算する関数

    Parameters
    ----------
    formulas: list
        測る式
    size: int
        1 回に渡す件数
    definition: Optional[dict] = None
        config の compose (None なら DEFINITION)

    Returns
    ----------
    values: list[float]
        測る式の値
    """
    composition = Composition({
        **(definition or DEFINITION),
        "measures": {str(index): {"formula": formula}
                     for index, formula in enumerate(formulas)}
    })
    joint = joint_of(composition, networks_of(), 0)
    tensors = {split: tensors_of() for split in ("train", "test")}
    loader = loaders_of(composition, tensors, size)["test"]
    found = totals_of(composition, joint, loader, "test",
                      torch.device("cpu"))["values"]
    values = [found[str(index)] for index in range(len(formulas))]

    return values


@pytest.mark.parametrize("size", [1, 16, 50])
def test_measures_do_not_depend_on_batch_size(size: int) -> None:
    """
    測る式の値が, 全件を 1 回で渡したときの値と同じことを確かめる関数

    Parameters
    ----------
    size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    wanted, found = measured(FORMULAS, ROWS), measured(FORMULAS, size)
    for formula, value, answer in zip(FORMULAS, found, wanted):
        assert value == pytest.approx(answer, rel=1e-4, abs=1e-5), formula


def gauged(
    definition: dict, batches: list[dict], networks: Optional[dict] = None
) -> whole.Gauge:
    """
    分けた値を順に渡した, 測る式を全件で計算するものを作る関数

    Parameters
    ----------
    definition: dict
        config の compose
    batches: list[dict]
        1 回ごとの値
    networks: Optional[dict] = None
        名前からモデル (None なら, 1 つの入力と出力を持つ u)

    Returns
    ----------
    gauge: whole.Gauge
        全ての回を渡したもの
    """
    composition = Composition({
        "models": {"u": {}}, "terms": {"差": {"formula": "mean(u(h))"}},
        **definition
    })
    joint = joint_of(composition, networks or {"u": Net(1, 1)}, 0)
    gauge = whole.gauge_of(composition, joint, generator_of("test"),
                           len(batches), True)
    for batch in batches:
        gauge.add(batch, composition.scope(joint, batch))

    return gauge


def test_whole_values_are_right() -> None:
    """
    合計, 最大, 相関が, データから直に計算した値と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = tensors_of()
    y, line = values["y"][:, 0], values["line"]
    found = measured(["sum(y)", "max(abs(y))", (
        "mean((y[:, 0] - mean(y)) * (line - mean(line)))"
        " / (std(y) * std(line))"
    )], 16)
    share = (ROWS - 1) / ROWS
    assert found == pytest.approx([
        float(y.sum()), float(y.abs().max()),
        float(torch.corrcoef(torch.stack([y, line]))[0, 1]) * share
    ], rel=1e-4)


def test_values_outside_loop_are_held_when_place_moves() -> None:
    """
    繰り返しの中の at に, 外で計算した途中の量を渡しても, その量だけの微分に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition({
        "places": {"p": [0, 1]},
        "values": {"s": "2 * p", "t": "3 * p", "v": "s^2 * t"},
        "loops": {"進む": {"steps": 1, "state": {
            "g": {"start": "0 * s", "next": "at(d(v, s), t=s)"}
        }}},
        "terms": {"差": {"formula": "mean(g[-1] - 2 * s^2)"}}
    })
    joint = joint_of(composition, {}, 0)
    scope = composition.scope(joint, {"p": torch.rand(9, 1)})
    value = composition.losses(scope)["差"].detach()
    assert float(value) == pytest.approx(0, abs=1e-6)


def test_random_numbers_are_same_in_every_batch() -> None:
    """
    件に依らない乱数は, 分けて計算する部分でも, 全件が揃ってから計算する部分
    でも同じ値になり, 測り直しても値が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    formulas = ["mean(z @ way) - mean(mean(z, dim=0) @ way)",
                "std(shaken - shaken)", "std(shaken)", "max(abs(way))"]
    found = measured(formulas, 16)
    assert found[:2] == pytest.approx([0, 0], abs=1e-6)
    assert found == measured(formulas, 16)


def test_losses_are_not_changed_by_measures() -> None:
    """
    点と乱数を使う小さくする式と満たす式は, 測る式を書いても, 1 回ごとに引い
    た点と乱数で計算した値の平均のままであることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {**DEFINITION, "terms": {
        "点": {"formula": "mean((u(p) - sin(6 * p))^2)"},
        "乱数": {"formula": "mean((u(x) - way[0, 0])^2)"},
        "条件": {"formula": "u(p) <= 0"}
    }, "measures": {"最大": {"formula": "max(abs(u(p))) + max(way)"}}}
    composition = Composition(definition)
    joint = joint_of(composition, networks_of(), 0)
    loader = loaders_of(composition, {"train": tensors_of(),
                                      "test": tensors_of()}, 16)["test"]
    found = totals_of(composition, joint, loader, "test",
                      torch.device("cpu"))

    # 1 回ごとに, 続きの乱数で計算した値
    generator = composition.generator("test")
    sums, worst = dict.fromkeys(("点", "乱数", "条件"), 0.0), 0.0
    for batch in loader:
        scope = composition.scope(joint, batch, generator)
        losses = composition.losses(scope)
        for name in sums:
            share = len(batch["x"]) / ROWS
            sums[name] += share * float(losses[name].detach())
        worst = max(worst, float(composition.breaches(scope)["条件"]))
    values = {name: found["values"][name] for name in sums}
    assert values == pytest.approx(sums)
    assert found["breaches"]["条件"] == pytest.approx(worst)


def test_large_outputs_are_not_kept() -> None:
    """
    平均, 合計, 最大の式では, モデルの出力を全件分は持たないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    formulas = ["ce(logits(z), kind)", "max(logits(z))",
                "mean(sum(logits(z)^2, dim=1))", "sum(s[-1])", "std(gap)"]
    gauge = gauged({**DEFINITION, "measures": {
        formula: {"formula": formula} for formula in formulas
    }}, [{**tensors_of(8), "p": torch.rand(4, 1)}] * 2, networks_of())
    sizes = {name: sum(value[0].numel() if isinstance(value, tuple)
                       else value.numel() for value in values)
             for name, values in gauge.kept.items()}
    assert sizes.pop("gap") == 16
    assert set(sizes.values()) == {2} and len(sizes) == 4


@pytest.mark.parametrize("light, most", [
    ("rays(image, pose, lens)", 5),
    ("rays(image, pose, lens, spots)", 5),
    ("rays(zeros(3, 4, 5), pose, lens)", 5),
    # 件に並ぶ番号を 1 列で渡すと, 全ての写真で使う画素になるので分けない
    ("rays(image, pose, lens, spots[:, 0])", 12)
])
def test_rays_are_measured_photo_by_photo(light: str, most: int) -> None:
    """
    写真の画素を通る光線を使う測る式は, 写真を 1 回の枚数ずつモデルに渡し, 全て
    の写真を 1 回で渡したときと同じ値になることを確かめる関数

    Parameters
    ----------
    light: str
        光線の式
    most: int
        12 枚を 5 枚ずつに分けたときに, 1 回にモデルに渡す枚数の最大

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    photos = {
        "image": torch.rand(12, 3, 4, 5), "pose": torch.randn(12, 3, 4),
        "lens": torch.rand(12, 4) + 0.5,
        "spots": torch.randint(0, 20, (12, 6))
    }
    composition = Composition({
        "models": {"u": {}}, "values": {"light": light},
        "terms": {"差": {"formula": "mse(x, y)"}}, "measures": {
            "PSNR": {"formula": "-log(mse(u(light[0] + light[1]), light[2]))"},
            "ばらつき": {"formula": "std(sum(u(light[1]), dim=1))"}
        }
    })
    network, given = Net(3, 3), []
    network.register_forward_pre_hook(
        lambda _, inputs: given.append(len(inputs[0]))
    )
    joint = joint_of(composition, {"u": network}, 0)
    rows = {**photos, "x": torch.rand(12, 1), "y": torch.rand(12, 1)}
    found = {}
    for size in (12, 5):
        given.clear()
        loader = loaders_of(composition, {"train": rows, "test": rows},
                            size)["test"]
        found[size] = totals_of(composition, joint, loader, "test",
                                torch.device("cpu"))["values"]
    assert max(given) == most
    for name in composition.measures:
        assert found[5][name] == pytest.approx(found[12][name], rel=1e-5)


@pytest.mark.parametrize("formula, size, apart", [
    # フィルタと, チャンネルを混ぜる重み
    ("conv(sound, line)", 62, True), ("conv(image, tile)", 98, True),
    ("conv(image, mix, pad=1)", 256, True),
    # 音に戻す式 (長さを書かない, 元の波形に合わせる)
    ("istft(stft(sound, 16, 4), 16, 4)", 64, True),
    ("istft(stft(sound, 16, 4), 16, 4, sound)", 64, True),
    # 件ごとの場所, 全ての件で同じ場所, 件に依らない格子
    ("resample(sound, spots)", 9, True), ("resample(image, same)", 6, True),
    ("resample(tile, spots @ [[0.1, 0.1]])", 9, True),
    # 最後の 2 つの軸, 並べた広がりの数の軸, 書いた軸だけをぼかす式
    ("blur(image, 1.5)", 128, True), ("blur(image, [1, 2, 0.5])", 128, True),
    ("blur(sound, 2, dim=1)", 64, True), ("blur(image, 2, dim=-3)", 128, True),
    # 件の並ぶ軸もぼかす式
    ("blur(sound, 2)", 64, False), ("blur(image, 2, dim=0)", 128, False),
    ("blur(square, [1, 0, 1])", 96, False),
    # 件ごとに違う重みと, 件の並ぶ軸に沿って掛ける重み
    ("conv(sound, each)", 62, False), ("conv(alone, line)", 1, False),
    # 件に並ぶ 1 列に合わせた長さ
    ("istft(stft(sound, 16, 4), 16, 4, alone)", 12, False),
    # 件の並ぶ格子の軸と, 件の並ぶ軸が違う値と場所
    ("resample(alone, spots[:, 0])", 1, False),
    ("resample(square, stack(spots))", 9, False)
])
def test_filters_are_measured_row_by_row(
    formula: str, size: int, apart: bool
) -> None:
    """
    畳み込み, 音に戻す式, 決めた場所の値を取り出す式, ぼかす式は, 件ごとに決まる
    ときだけ 1 回の件数ずつ計算し, どの書き方でも全件を 1 回で渡したときと同じ値
    になることを確かめる関数

    Parameters
    ----------
    formula: str
        式
    size: int
        1 件分の値の数
    apart: bool
        1 回の件数ずつ計算できるか

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    rows = {
        "sound": torch.randn(12, 64), "image": torch.randn(12, 2, 8, 8),
        "each": torch.randn(12, 3), "alone": torch.randn(12),
        "spots": 7 * torch.rand(12, 9, 1), "square": torch.randn(12, 12, 8),
        "x": torch.rand(12, 1), "y": torch.rand(12, 1)
    }
    composition = Composition({
        "models": {"u": {}}, "constants": {
            "line": [1.0, 2.0, 0.5], "tile": [[1.0, 0.5], [0.2, 0.1]],
            "mix": torch.randn(4, 2, 3, 3).tolist(),
            "same": [[[[1.5, 2.0], [0.0, 6.5], [3.2, 9.0]]]]
        }, "values": {"made": formula},
        "terms": {"差": {"formula": "mse(x, y)"}}, "measures": {
            "値": {"formula": f"-log(mean(u(reshape(made, -1, {size}, 1))^2))"}
        }
    })
    network, given, found = Net(1, 1), {12: [], 5: []}, {}
    joint = joint_of(composition, {"u": network}, 0)
    for count, seen in given.items():
        hook = network.register_forward_pre_hook(
            lambda _, inputs, seen=seen: seen.append(len(inputs[0]))
        )
        loader = loaders_of(composition, {"train": rows, "test": rows},
                            count)["test"]
        found[count] = totals_of(composition, joint, loader, "test",
                                 torch.device("cpu"))["values"]["値"]
        hook.remove()
    assert found[5] == pytest.approx(found[12], rel=1e-5)
    assert max(given[5]) == 5 if apart else given[5] == given[12]


@pytest.mark.parametrize("formula, most", [
    ("chamfer(made, given)", 1), ("chamfer(made, one)", 1),
    ("mean(min(dist(made, given), dim=2))", 1),
    ("std(min(dist(made, given), dim=2))", 3 * 9),
    # 1 件が 1 つの点の値は, 全ての件を 1 つの集まりとみなすので, つなげる
    ("chamfer(made[:, 0], one)", 3 * 3)
])
def test_clouds_are_measured_item_by_item(formula: str, most: int) -> None:
    """
    件ごとの点の集まりどうしの距離は, 点どうしの距離の表を残さずに 1 回ずつ計算し,
    最後の回の件数が少なくても, 1 件ずつの値の平均になることを確かめる関数

    Parameters
    ----------
    formula: str
        測る式. made と given は件ごとの点の集まり, one は件に依らない集まり
    most: int
        1 回分の値として残す数の上限

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    made, given = torch.randn(7, 9, 3), 3 * torch.rand(7, 20, 3)
    one = torch.randn(90, 3)
    definition = {"constants": {"one": one.tolist()},
                  "measures": {"値": {"formula": formula}}}
    rows = {"made": made, "given": given, "h": made[:, 0, :1]}
    gauge = gauged(definition, [
        {name: value[start:start + 3] for name, value in rows.items()}
        for start in (0, 3, 6)
    ])
    sizes = [(item[0] if isinstance(item, tuple) else item).numel()
             for values in gauge.kept.values() for item in values]
    assert max(sizes) == most

    # 1 件ずつの表から, 直に計算した値
    tables = [torch.cdist(first, second) for first, second
              in zip(made, [one] * 7 if "one" in formula else given)]
    gaps = torch.stack([table.amin(1) for table in tables])
    if "made[" in formula:
        table = torch.cdist(made[:, 0], one)
        wanted = (table.amin(0) ** 2).mean() + (table.amin(1) ** 2).mean()
    elif "chamfer" in formula:
        wanted = (gaps ** 2).mean() + torch.stack([
            table.amin(0) ** 2 for table in tables
        ]).mean()
    else:
        wanted = gaps.std() if "std" in formula else gaps.mean()
    assert float(gauge.values()["値"]) == pytest.approx(float(wanted),
                                                       rel=1e-5)


def test_rows_of_graph_are_gathered_in_each_batch() -> None:
    """
    1 回に渡した中での番号で選ぶ式は, 1 回ごとに選ぶことを確かめる関数 (頂点
    の番号は, 渡したグラフの中の番号なので)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    gauge = gauged({
        "values": {"far": "h[head] - h[tail]"},
        "loops": {"動く": {"steps": 2, "state": {
            "g": {"start": "h", "next": "2 * g"}
        }}},
        "measures": {"最大": {"formula": "max(abs(far))"},
                     "ばらつき": {"formula": "std(far)"},
                     "後": {"formula": "std(g[-1, head])"},
                     "中心から": {"formula": "std(h[head] - mean(h))"}}
    }, GRAPHS)
    found = {name: float(value) for name, value in gauge.values().items()}
    assert found == pytest.approx({
        "最大": 7, "ばらつき": float(torch.tensor([-1.0, -2, 7, -7, 0]).std()),
        "後": float(torch.tensor([4.0, 8, 28, 0, 28]).std()),
        "中心から": float(torch.tensor([1.0, 2, 7, 0, 7]).std())
    })


@pytest.mark.parametrize("formula", [
    "std((h - mean(h, dim=0))[head])", "std(sort(h, dim=0)[head])",
    "std(h[roll(head, 1)])", "std(centered[near])", "std(moved[-1])"
])
def test_batch_numbers_do_not_choose_from_whole(formula: str) -> None:
    """
    全件をつなげた値から, 1 回に渡した中での番号で件を選ぶ式は, 別の件の値を
    黙って使わずに, 理由と直し方を伝えることを確かめる関数

    Parameters
    ----------
    formula: str
        測る式

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match="「値」の式: .*件をデータの番号で"):
        gauged({
            "values": {"centered": "h - mean(h, dim=0)", "near": "head + 0"},
            "loops": {"動く": {"steps": 2, "state": {"moved": {
                "start": "h", "next": "moved - mean(moved) + h[head][0]"
            }}}},
            "measures": {"値": {"formula": formula}}
        }, GRAPHS)


def test_training_records_whole_values(tmp_path: Path) -> None:
    """
    学習の途中の検証と結果のどちらにも全件での値が残り, その値で最良の時点を
    選べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "models": {"u": {}}, "terms": {"差": {"formula": "mse(u(x), y)"}},
        "measures": {"最大の誤差": {"formula": "max(abs(u(x) - y))",
                                "better": "lower"},
                     "学習の後": {"formula": "sum(u(x))", "final": True}},
        "best": "最大の誤差"
    }
    counts = {"train": 64, "valid": 100, "test": 150}
    tensors = {split: {name: tensors_of(rows)[name] for name in ("x", "y")}
               for split, rows in counts.items()}
    composer, run_dir = learn(tmp_path, definition, {"u": Net(1, 1)},
                              tensors=tensors, epochs=3)

    # 選んだ時点の重みで, 全件を 1 度に計算した値と比べる
    model = composer.model.eval().networks["u"]
    with torch.no_grad():
        worst = {
            split: float((model(values["x"]) - values["y"]).abs().max())
            for split, values in tensors.items()
        }
        summed = float(model(tensors["test"]["x"]).sum())
    assert composer.checkpoint.best_value == pytest.approx(worst["valid"])
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["最大の誤差"] == pytest.approx(worst["test"])
    assert row["学習の後"] == pytest.approx(summed, rel=1e-4)


class Watched(Net):
    def __init__(self, inputs: int, outputs: int):
        # 親クラスのコンストラクタを呼び出す
        super(Watched, self).__init__(inputs, outputs)

        # 渡した行数ごとの, 勾配を計算する状態か, 学習の形かの入れ物
        self.seen: dict = {}

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        """
        計算したときの状態を残して, 出力を計算する関数

        Parameters
        ----------
        values: torch.Tensor
            値 (最後の軸が列)

        Returns
        ----------
        outputs: torch.Tensor
            出力
        """
        self.seen.setdefault(values[0].shape[-2], set()).add(
            (torch.is_grad_enabled(), self.training)
        )
        outputs = super(Watched, self).forward(*values)

        return outputs


@pytest.mark.parametrize("formula, tracked", [
    ("mean(u(many)^2)", False), ("mean(d(u(many), many)^2)", True)
])
def test_measures_are_tried_without_gradients(
    formula: str, tracked: bool
) -> None:
    """
    学習の前の確認で, 測る式を検証のときと同じ形で計算し, 途中の値を残さないこ
    とを確かめる関数 (微分を書いた式は, 勾配を計算できる状態のままにする)

    Parameters
    ----------
    formula: str
        測る式
    tracked: bool
        勾配を計算できる状態で計算するか

    Returns
    ----------
    None
    """
    tensors = {split: {"x": torch.randn(8, 2), "y": torch.randn(8, 1)}
               for split in ("train", "valid")}
    network = Watched(2, 1)
    assert definition_errors({
        "models": {"u": {}}, "values": {"many": "cat(x, 2 * x, dim=0)"},
        "terms": {"差": {"formula": "mse(u(x), y)"}},
        "measures": {"値": {"formula": formula}}
    }, {"u": network}, tensors) == []
    assert (True, True) in network.seen[8]
    assert network.seen[16] == {(tracked, False)}
    assert network.training


@pytest.mark.parametrize("order", [("terms", "measures"),
                                   ("measures", "terms")])
def test_measures_do_not_stop_learning_of_shared_values(order: tuple) -> None:
    """
    小さくする式と測る式で同じ途中の量を使っても, 学習の前の確認で, 小さくする
    式の計算に勾配が届くことを確かめる関数

    Parameters
    ----------
    order: tuple
        書く順

    Returns
    ----------
    None
    """
    tensors = {split: {"x": torch.randn(8, 2), "y": torch.randn(8, 1)}
               for split in ("train", "valid")}
    rows = {"terms": {"差": {"formula": "mse(made, y)"}},
            "measures": {"最大": {"formula": "max(abs(made - y))"}}}
    network = Watched(2, 1)
    assert definition_errors({
        "models": {"u": {}}, "values": {"made": "u(x)"},
        **{name: rows[name] for name in order}
    }, {"u": network}, tensors) == []

    # 測る式は, 学習の形で計算した途中の量を使い回し, 計算し直さない
    assert (False, False) not in network.seen[8]


def test_measures_are_tried_with_whole_rows() -> None:
    """
    件数の少ない回だけでは計算できない測る式も, 全件で計算できれば学習の前に
    断らず, 全件でも計算できない式は断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 検証の最後の回は 1 件だけ
    tensors = {split: {"x": torch.randn(rows, 20), "y": torch.randn(rows, 1)}
               for split, rows in (("train", 64), ("valid", 65))}
    config = OmegaConf.create({
        "data": {"batch_size": 16}, "optimizer": {"name": "Adam"},
        "trainer": {"early_stopping": {"use": False}}
    })
    for formula, part in (
        ("std(y)", None), ("mean(sort(y, dim=0)[64])", None),
        ("sum(where(y > 0, y, 0)) / count(y > 0)", None),
        ("logdet(transpose(x) @ x)", None),
        ("mean(sort(y, dim=0)[65])", "検証の全件で計算すると、「値」の式: "),
        ("std(y) / 0", "有限の数になりません (検証の全件)"),
        ("std(wrong)", "wrong という名前がありません。使える名前: x、y、u、")
    ):
        errors = definition_errors({
            "models": {"u": {}}, "terms": {"差": {"formula": "mse(u(x), y)"}},
            "measures": {"値": {"formula": formula}}
        }, {"u": Net(20, 1)}, tensors, cfg=config)
        assert errors == [] if part is None else part in errors[0], formula

    # 検証は学習の 1 回分と同じ件数で, テストだけを分けて計算する場合
    tensors["valid"] = {name: value[:16]
                        for name, value in tensors["train"].items()}
    tensors["test"] = tensors["train"]
    errors = definition_errors({
        "models": {"u": {}}, "terms": {"差": {"formula": "mse(u(x), y)"}},
        "measures": {"値": {"formula": "mean(sort(y, dim=0)[20])"}}
    }, {"u": Net(20, 1)}, tensors, cfg=config)
    assert len(errors) == 1 and "検証の 16 件" in errors[0]


def test_values_too_large_to_join_are_told(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    つなげる値が大きすぎるときに, 学習の前に理由と直し方を伝えることを確かめ
    る関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        上限を小さくするもの

    Returns
    ----------
    None
    """
    tensors = {split: tensors_of() for split in ("train", "valid")}
    definition = {
        "models": {"logits": {}},
        "terms": {"差": {"formula": "ce(logits(z), kind)"}},
        "measures": {"ばらつき": {"formula": "std(logits(z))"}}
    }
    config = OmegaConf.create({
        "data": {"batch_size": 16}, "optimizer": {"name": "Adam"},
        "trainer": {"early_stopping": {"use": False}}
    })
    networks = {"logits": Net(3, 3)}
    assert definition_errors(definition, networks, tensors, cfg=config) == []
    monkeypatch.setattr(ml_modelcontrol.formula.compute, "MAX_SIZE",
                        ROWS * ROWS - 1)
    for formula, part in (("mean(z @ transpose(z))", "@ で作る値が多すぎます"),
                          ("mean(dist(z, z))", "dist で作る値が多すぎます")):
        errors = definition_errors({
            **definition, "measures": {"値": {"formula": formula}}
        }, networks, tensors, cfg=config)
        assert part in errors[0] and "件数を減らして" in errors[0]

    # つなげる値は, 1 つずつではなく合計で比べる
    definition["measures"]["中央"] = {"formula": "mean(sort(z, dim=0)[33])"}
    assert definition_errors(definition, networks, tensors, cfg=config) == []
    monkeypatch.setattr(whole, "SIZE_LIMIT", 5 * 16 * 3 * 4 * 1.5)
    errors = definition_errors(definition, networks, tensors, cfg=config)
    assert "検証の全件で計算すると、「中央」の式: " in errors[0]
    assert "件数を減らして" in errors[0]


def test_values_that_cannot_join_are_told() -> None:
    """
    長さが件ごとに違う値や値の組など, つなげられない値の直し方を伝え, 平均や
    最大なら計算できることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [{"h": torch.tensor([[1.0, 2.0]])},
            {"h": torch.tensor([[3.0, 3.0, 3.0]])}]
    for formula, wanted in (("max(h)", 3), ("sum(h)", 12)):
        gauge = gauged({"terms": {"差": {"formula": "mean(h)"}},
                        "measures": {"値": {"formula": formula}}}, rows)
        assert float(gauge.values()["値"]) == wanted
    gauge = gauged({"terms": {"差": {"formula": "mean(h)"}},
                    "measures": {"値": {"formula": "std(h)"}}}, rows)
    with pytest.raises(FormulaError, match="長さが件ごとに違う"):
        gauge.values()
    for formula in ("std(both)", "mean(both)", "both", "mean(both * 2)"):
        with pytest.raises(FormulaError, match="「both」は 2 つ以上の値の組"):
            gauged({**DEFINITION, "measures": {"値": {"formula": formula}}},
                   [{**tensors_of(8), "p": torch.rand(4, 1)}] * 2,
                   networks_of())
