"""
立体の格子や, 繰り返しの回ごとの画像を, 断面を並べた絵にして残すことを確かめる
テスト
"""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml_found.compose.slices import sheet_places, sheet_rows
from ml_found.compose.uses import Shown
from test_compose import learn
from test_compose_uses import sample


def test_volume_uses(tmp_path: Path) -> None:
    """
    モデルが出す立体と元の立体を, 件ごとに断面の並んだ 1 枚の絵にし, 配列も残す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    # 奥ほど明るい立体
    depth = (torch.arange(12) / 11)[:, None, None].expand(12, 8, 10)
    volumes = depth.expand(6, 1, 12, 8, 10).clone()
    composer, run_dir = learn(tmp_path, {
        "models": {"G": {"inputs": ["array"]}},
        "terms": {"差": {"formula": "mse(G(array), array)"}},
        "uses": {"後の温度": {"formula": "G(array)", "beside": ["array"]}}
    }, {"G": nn.Conv3d(1, 1, 3, padding=1)}, tensors={
        "train": {"array": volumes}, "valid": {"array": volumes[:3]},
        "test": {"array": volumes[:3]}
    }, epochs=1)
    item, path = sample(run_dir, "use_1_picture")
    assert item["kind"] == "image" and item["title"] == "後の温度"
    for words in (
        "後の温度 = G(array)。縦と横の前の軸の 1、3、4、6、7、9、10、12 番目の断面 "
        "(全部で 12 枚)を、左から並べています。",
        "上から 1 件目の array、1 件目の 後の温度、2 件目の array、",
        "テスト用の 1〜3 件目です。"
    ):
        assert words in item["caption"]

    # 一番上の段は, 元の立体の断面. 左ほど暗い
    picture = np.asarray(Image.open(path).convert("L"))
    width = (picture.shape[1] + 4) // 8
    first = picture[20, width // 2::width]
    assert len(first) == 8 and (np.diff(first.astype(int)) > 0).all()

    # 配列は今までの名前で残る
    kept = np.load(sample(run_dir, "use_1")[1])
    with torch.no_grad():
        made = composer.model.networks["G"](volumes[:3])
    np.testing.assert_allclose(kept, made, atol=1e-5)
    assert sample(run_dir, "use_1_beside_1")[0]["kind"] == "file"


def test_steps_of_images(tmp_path: Path) -> None:
    """
    繰り返しで育てた画像の, 始めから終わりまでを並べた絵を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = learn(tmp_path, {
        "unknowns": {"k": {"shape": [3, 3], "low": 0, "high": 0.3}},
        "loops": {"育つ": {"steps": 4, "state": {"s": {
            "start": "1.0 * (reshape(arange(81), 1, 9, 9) == 40)",
            "next": "conv(s, k, pad=1)"
        }}}},
        "terms": {"合計": {"formula": "(sum(s[-1]) - 1)^2"}},
        "uses": {"育つ様子": {"formula": "s[:, 0]"}}
    }, epochs=1)[1]
    item, path = sample(run_dir, "use_1_picture")
    assert item["caption"].startswith(
        "育つ様子 = s[:, 0]。縦と横の前の軸の 1、2、3、4、5 番目の断面を、左から"
        "並べています。黒が"
    )
    picture = np.asarray(Image.open(path).convert("L"))
    assert picture.shape[1] > 4 * picture.shape[0]
    assert np.load(sample(run_dir, "use_1")[1]).shape == (5, 9, 9)


@pytest.mark.parametrize("count, places", [
    (1, [0]), (8, list(range(8))), (9, [0, 1, 2, 3, 5, 6, 7, 8]),
    (64, [0, 9, 18, 27, 36, 45, 54, 63])
])
def test_sheet_places(count: int, places: list) -> None:
    """
    断面を, 両端を含めて重ならずに選ぶことを確かめる関数

    Parameters
    ----------
    count: int
        断面の数
    places: list
        選ぶ番号

    Returns
    ----------
    None
    """
    assert sheet_places(count) == places


@pytest.mark.parametrize("shape, kind, titles, names, count", [
    ((4, 20, 8, 8), torch.float32, ["a"],
     ["1 件目の a", "2 件目の a", "3 件目の a", "4 件目の a"], 4),
    # 段が増えすぎないように, チャンネルの多い値では件を減らす
    ((4, 3, 6, 8, 8), torch.float32, ["a", "b"],
     ["a 1", "a 2", "a 3", "b 1", "b 2", "b 3"], 1),
    ((1, 1, 6, 8, 8), torch.complex64, ["波"], ["波 (大きさ)"], 1)
])
def test_sheet_rows(
    shape: tuple, kind: torch.dtype, titles: list, names: list, count: int
) -> None:
    """
    段の名前と数が, 件, 値, チャンネルの数で決まることを確かめる関数

    Parameters
    ----------
    shape: tuple
        件数の軸を含む, 値の形
    kind: torch.dtype
        値の型
    titles: list
        値の見出し
    names: list
        段の名前
    count: int
        並べる件の数

    Returns
    ----------
    None
    """
    value = torch.full(shape, -1, dtype=kind)
    rows, listed = sheet_rows([Shown(title, value) for title in titles], 1)
    assert (list(rows), listed) == (names, count)
    layers = min(shape[-3], 8)
    for row in rows.values():
        assert row.shape == (layers, 1, 8, 8) and not row.is_complex()
        assert float(row[0, 0, 0, 0]) == (1 if kind.is_complex else -1)
