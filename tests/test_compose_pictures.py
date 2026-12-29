"""
学習の後に使う値の絵で, 色とみなせない 3 つのチャンネルを 1 つずつの絵にし, 明るさ
をチャンネルごとに合わせることと, 座標から決まる絵を何点か並べることを確かめるテス
ト
"""

from pathlib import Path

from PIL import Image
import numpy as np
import pytest
import torch

from ml_found.compose.figures import GAP, SIDE, is_alike, joined_picture
from ml_found.experiment.results import load_evaluations, load_samples
from test_compose import Net, learn
from test_compose_uses import IMAGES, image_nets, image_tensors, sample


def flows(scales: list, low: float = 0.0) -> torch.Tensor:
    """
    チャンネルごとに値の大きさの違う, 小さい場を作る関数

    Parameters
    ----------
    scales: list
        チャンネルごとの値の大きさ
    low: float = 0.0
        大きさを掛ける前の下限 (上限は 1)

    Returns
    ----------
    fields: torch.Tensor
        (6, チャンネル, 8, 8) の値
    """
    random = torch.Generator().manual_seed(0)
    values = torch.rand(6, len(scales), 8, 8, generator=random)

    # どのチャンネルも, 下限から上限までを使う
    values[0, :, 0, 0], values[0, :, 0, 1] = 0, 1
    fields = (low + (1 - low) * values) * torch.tensor(scales).reshape(
        -1, 1, 1
    )

    return fields


@pytest.mark.parametrize(("scales", "low", "alike"), [
    # 0 から 1 の画像, -1 から 1 の画像, 標準化した画像, 0 から 255 の画像
    ([1.0, 0.6, 0.3], 0.0, True), ([1.0, 0.6, 0.4], -1.0, True),
    ([2.6, 2.4, 2.3], -0.8, True), ([255.0, 255.0, 200.0], 0.0, True),
    # 横と縦の速さと圧力, 小さい波
    ([3.0, 1.5, 20.0], -1.0, False), ([0.03, 0.02, 0.01], -1.0, False),
    ([4.0, 2.0, 2.0], 0.0, False)
])
def test_colors_and_fields(scales: list, low: float, alike: bool) -> None:
    """
    画像の 3 つの色と, 違う量の並んだチャンネルを見分けることを確かめる関数

    Parameters
    ----------
    scales: list
        チャンネルごとの値の大きさ
    low: float
        大きさを掛ける前の下限
    alike: bool
        色とみなすか

    Returns
    ----------
    None
    """
    fields = flows(scales, low)
    assert is_alike([fields]) is alike
    fields[1, 1, 2, 3] = float("nan")
    assert is_alike([fields, 0.9 * fields]) is alike
    assert is_alike([torch.full((2, 3, 8, 8), float("nan"))])

    # 学習の足りない答えの隣に元の画像があれば, 色のまま並べる
    assert is_alike([fields, flows([1.0, 0.9, 0.8])])


def test_channel_brightness() -> None:
    """
    明るさをチャンネルごとに合わせ, 同じチャンネルの段どうしはそろえることを確か
    める関数
    """
    ones = torch.ones(1, 1, 8, 8)
    picture, text = joined_picture({
        "正解 1": 4 * ones, "正解 2": 100 * ones, "答え 1": 2 * ones,
        "答え 2": 300 * ones, "形": ones
    }, {"正解 1": "1", "答え 1": "1", "正解 2": "2", "答え 2": "2"})
    rows = [float(picture[0, row * (SIDE + GAP), 0]) for row in range(5)]
    assert rows == [1, 0, 0, 1, 1]
    assert text == (
        "明るさはチャンネルごとに合わせ、1 は黒が 2、白が 4、2 は黒が 100、白が "
        "300、ほかは黒が 0、白が 1 です。"
    )


@pytest.mark.parametrize(("values", "words"), [
    ([0.0, 0.9], ""), ([0.3, 0.3], ""),
    ([-0.1, 1.1], "0 から 1 をはみ出した色の値は、0 か 1 にしています。"),
    ([-1.0, 3.0], "赤、緑、青の値は、-1 を一番暗く、3 を一番明るく描いています。"),
    ([0.0, 0.9, float("nan")],
     "値にならない所 (192 か所) は黒にしています。")
])
def test_color_words(values: list, words: str) -> None:
    """
    色の付いた絵だけのときは黒と白の値を書かず, 白黒の絵が並ぶときは書くことを確
    かめる関数

    Parameters
    ----------
    values: list
        左からの帯ごとの値
    words: str
        期待する文

    Returns
    ----------
    None
    """
    image = torch.tensor(values).repeat_interleave(4)[:, None]
    image = image.expand(-1, 8).T.expand(1, 3, -1, -1)
    _, text = joined_picture({"元": image, "絵": image})
    assert text == words
    _, text = joined_picture({"元": image, "形": image[:, :1]})
    assert text.startswith("黒が ") and "赤" not in text


def test_photo_keeps_its_brightness() -> None:
    """
    写真と深度が並ぶ絵では, 写真を元の明るさで描き, 深度どうしの明るさはそろえる
    ことを確かめる関数
    """
    ones = torch.ones(1, 1, 8, 8)
    photo = torch.tensor([0.2, 0.9])[:, None, None, None] * ones.expand(
        2, 3, -1, -1
    )
    depth = torch.tensor([0.0, 5.0])[:, None, None, None] * ones
    rows = {"image": photo, "depth": depth, "答え": 0.5 * depth}
    picture, text = joined_picture(rows)
    side = SIDE + GAP
    drawn = [[round(float(picture[0, row * side, column * side]), 3)
              for column in range(2)] for row in range(3)]
    assert drawn == [[0.2, 0.9], [0, 1], [0, 0.5]]
    assert text == (
        "image は元の明るさのままです。ほかは黒が 0、白が 5 です。"
    )

    # 標準化した写真は, 写真の値の範囲で描く
    picture, text = joined_picture({**rows, "image": 4 * photo - 2})
    assert float(picture[0, 0, side]) == 1
    assert text.startswith("image は黒が -1.2、白が 1.6 です。ほかは")

    # チャンネルごとに合わせる段と並んでも同じ
    _, text = joined_picture({"image": photo, "場 1": depth, "場 2": -1 - depth},
                             {"場 1": "1", "場 2": "2"})
    assert text == (
        "image は元の明るさのままです。明るさはチャンネルごとに合わせ、1 は黒が "
        "0、白が 5、2 は黒が -6、白が -1 です。"
    )


@pytest.mark.parametrize(("scales", "count"), [
    ([3.0, 1.5, 20.0], 6), ([1.0, 1.0, 1.0], 2), ([3.0, 20.0], 4)
])
def test_field_pictures(tmp_path: Path, scales: list, count: int) -> None:
    """
    違う量の並んだ値は, チャンネルごとの段の絵で残り, 画像の色は 1 枚の絵のまま
    残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    scales: list
        チャンネルごとの値の大きさ
    count: int
        絵の段の数

    Returns
    ----------
    None
    """
    tensors = image_tensors()
    for given in tensors.values():
        given["流れ"] = flows(scales).repeat(2, 1, 1, 1)[:len(given["image"])]
    _, run_dir = learn(tmp_path, {**IMAGES, "uses": {
        "半分": {"formula": "0.5 * 流れ", "beside": ["流れ"]}
    }}, image_nets(), tensors=tensors, epochs=1)
    item, path = sample(run_dir, "use_1")
    drawn = np.asarray(Image.open(path).convert("L"), dtype=float) / 255
    assert drawn.shape[0] == count * (SIDE + GAP) - GAP
    parted = "明るさはチャンネルごとに合わせ、" in item["caption"]
    assert parted is (count > 2)
    if not parted:
        assert "上から 流れ、半分。" in item["caption"]
        assert "黒が" not in item["caption"]
        return
    names = [f"{name} {channel + 1}" for name in ("流れ", "半分")
             for channel in range(len(scales))]
    assert f"上から {'、'.join(names)}。" in item["caption"]

    # 一番大きい値は, どのチャンネルでも元の値の段で白, 半分の段で中ほど
    for row, name in enumerate(names):
        top = drawn[row * (SIDE + GAP):][:SIDE, :SIDE].max()
        assert top == pytest.approx(1 if "流れ" in name else 0.5, abs=0.02)


class Shaped(Net):
    def __init__(self, inputs: int, shape: list[int]):
        # 親クラスのコンストラクタを呼び出す
        super(Shaped, self).__init__(inputs, int(np.prod(shape)))

        # 1 点の値の形
        self.shape = shape

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        """
        座標から, 決めた形の値を計算する関数

        Parameters
        ----------
        values: torch.Tensor
            座標 (最後の軸が列)

        Returns
        ----------
        shaped: torch.Tensor
            値
        """
        shaped = super().forward(*values).reshape(-1, *self.shape)

        return shaped


def test_places_show_some_pictures(tmp_path: Path) -> None:
    """
    座標から決まる値で, 1 点の値が絵や線や立体になるものは, 画素を列にした大きな表で
    なく, 座標を 1 つ動かした何点かの図で残し, 図ごとの座標の値を伝えることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, {
        "places": {"a": [-1, 1], "b": [0, 1]}, "points": 8, "check_points": 8,
        "steps": 1, "models": {
            "G": {"inputs": ["a", "b"]}, "L": {"inputs": ["b"]},
            "W": {"inputs": ["a", "b"]}, "u": {"inputs": ["a", "b"]}
        }, "terms": {"差": {"formula": (
            "mean(G**2) + mean(L**2) + mean(W**2) + mean(u**2)"
        )}}, "uses": {
            "絵": {"formula": "G", "beside": ["2 * G"]}, "線": {"formula": "L"},
            "立体": {"formula": "W"}, "同じ絵": {"formula": "0 * G + 1"},
            "点": {"formula": "u"}
        }
    }, {"G": Shaped(2, [1, 16, 16]), "L": Shaped(1, [40]),
        "W": Shaped(2, [12, 12, 12]), "u": Net(2, 1)}, epochs=1)
    captions = {item["name"]: item["caption"]
                for item in load_samples(run_dir)}

    # 動かす座標は 1 つで, もう 1 つは範囲の真ん中にする
    spots = "a が -1、-0.333、0.333、1 (b が 0.5 のとき) の値"
    assert "絵 = G。上から 2 * G、絵。" in captions["use_1"]
    for name in ("use_1", "use_3", "use_3_picture"):
        assert spots in captions[name]
    lines = [item for item in load_evaluations(run_dir)
             if item["name"].startswith("use_2_")]
    assert [item["description"] for item in lines] == [
        f"線 = L (b が {spot} の値)" for spot in ("0", "0.333", "0.667", "1")
    ]
    with torch.no_grad():
        value = composer.model.networks["L"](torch.tensor([[1.0]]))[0]
    assert [row["線"] for row in lines[-1]["rows"]] == pytest.approx(
        value.tolist(), abs=1e-5
    )

    # 1 点が 1 つの値なら, 今までどおり範囲全体の色の図と, 点ごとの表で残す
    assert "縦が a (上ほど大きい)、横が b" in captions["use_5"]
    assert "use_5_values" in captions
    assert not {f"use_{index}_values" for index in range(1, 5)} & {*captions}
