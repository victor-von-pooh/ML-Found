"""
学習に使ったデータセットの説明から, 絵にする値が写真か数値の場かを見分け, 数値の場
の絵を値の幅に合わせて描くことを確かめるテスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
import yaml

from ml_found.compose.figures import joined_picture
from ml_found.compose.photos import Photos, is_field, read_photos
from test_compose import learn
from test_compose_uses import IMAGES, image_nets, sample

# 書き出したデータセットを置く場所と, 式の名前からデータの中の名前
DATASET, NAMES = "outputs/dataset", {"image": "x", "target": "y", "熱": "heat"}

# 画素の値を, 元の数のまま使う手順
RAW = [{"op": "raw_values", "scale": 0.001}, {"op": "resize", "width": 8}]


def write_notes(folder: Path, info: dict, recipe: Optional[dict]) -> None:
    """
    データセットの説明を書く関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    info: dict
        dataset.yaml の中身
    recipe: Optional[dict]
        recipe.yaml の中身 (None なら置かない)

    Returns
    ----------
    None
    """
    place = folder / DATASET
    place.mkdir(parents=True)
    for name, notes in (("dataset.yaml", info), ("recipe.yaml", recipe)):
        if notes is not None:
            (place / name).write_text(
                yaml.safe_dump(notes, allow_unicode=True), encoding="utf-8"
            )


def with_heat(main: str, kind: str) -> dict:
    """
    1 件の中身に, 組の相手 heat を足したデータセットの説明を作る関数

    Parameters
    ----------
    main: str
        1 件の中身の種類
    kind: str
        組の相手の種類

    Returns
    ----------
    info: dict
        dataset.yaml の中身
    """
    info = {"kind": main, "materials": [
        {"name": "x", "kind": main}, {"name": "heat", "kind": kind}
    ]}

    return info


@pytest.mark.parametrize(("info", "recipe", "photos"), [
    # 数値の配列だけの課題と, 写真だけの課題
    ({"kind": "array"}, None, ({"image": False, "target": False}, False)),
    (with_heat("array", "array"), None,
     ({"image": False, "target": False, "熱": False}, False)),
    ({"kind": "image"}, None, ({"image": True}, None)),
    # 数値の配列と写真が並ぶ課題では, 名前から分かる値だけを決める
    (with_heat("array", "image"), None,
     ({"image": False, "target": False, "熱": True}, None)),
    (with_heat("image", "array"), {"item_steps": [{"op": "resize"}]},
     ({"image": True, "熱": False}, None)),
    # 深度のように, 元の数のまま使う画像は数値
    ({"kind": "image"}, {"item_steps": RAW}, ({"image": False}, False)),
    (with_heat("image", "image"), {"item_steps": [], "materials": [
        {"name": "heat", "item_steps": RAW}
    ]}, ({"image": True, "熱": False}, None)),
    # 表や音だけの課題に写真は無い. 文だけから絵を作る課題は決めない
    ({"kind": "table"}, None, ({}, False)),
    ({"kind": "text"}, None, ({}, None)),
    # 説明の形が違う
    ({"kind": "image", "materials": "x"}, None, ({"image": True}, None))
])
def test_photos_from_notes(
    tmp_path: Path, info: dict, recipe: Optional[dict], photos: tuple
) -> None:
    """
    データセットの説明から, 名前ごとに写真か数値かを決めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    info: dict
        dataset.yaml の中身
    recipe: Optional[dict]
        recipe.yaml の中身
    photos: tuple
        期待する, 名前ごとの種類と, ほかの値の種類

    Returns
    ----------
    None
    """
    write_notes(tmp_path, info, recipe)
    experiment = SimpleNamespace(project_dir=tmp_path, cfg={"data": {
        "dataset": DATASET, "names": NAMES
    }})
    found = read_photos(experiment)
    assert found == Photos(*photos)
    assert found.is_photo("G(image)") is photos[1]


def test_rows_of_photos(tmp_path: Path) -> None:
    """
    前後の行の写真を並べた名前も写真とみなし, 表の列を並べた名前では止まらないこと
    を確かめる関数
    """
    write_notes(tmp_path, {"kind": "image"}, None)
    experiment = SimpleNamespace(project_dir=tmp_path, cfg={"data": {
        "dataset": DATASET, "names": {
            "続き": {"of": "x", "rows": ["前", "後"]}, "角度": ["a", "b"]
        }
    }})
    assert read_photos(experiment).known == {"続き": True}


@pytest.mark.parametrize("data", [
    None, {}, {"dataset": ""}, {"dataset": "無い場所"}, {"dataset": "壊れた"}
])
def test_unread_notes(tmp_path: Path, data: Any) -> None:
    """
    データセットの説明が無いか読めないときは, 値の範囲から決めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    data: Any
        config の data

    Returns
    ----------
    None
    """
    (tmp_path / "壊れた").mkdir()
    (tmp_path / "壊れた" / "dataset.yaml").write_text("kind: [", "utf-8")
    experiment = SimpleNamespace(project_dir=tmp_path, cfg={"data": data})
    assert read_photos(experiment) == Photos({}, None)


def test_mixed_looks() -> None:
    """
    写真と並べる値は写真の決め方にそろえ, 数値と分かる値だけなら場とみなすことを
    確かめる関数
    """
    assert is_field([None, False]) and is_field([False])
    assert not is_field([True, False]) and not is_field([None])


@pytest.mark.parametrize(("values", "field", "words"), [
    ([-0.1, 0.63], True, "黒が -0.1、白が 0.63 です。"),
    ([0.0, 1.2], True, "黒が 0、白が 1.2 です。"),
    ([-0.1, 0.63], False,
     "黒が 0、白が 1 です。はみ出した値は黒か白にしています。"),
    # 全て同じ値の絵は, 真っ黒にしない
    ([0.3, 0.3], True, "黒が 0、白が 1 です。")
])
def test_field_brightness(values: list, field: bool, words: str) -> None:
    """
    数値の場は, 0 から 1 の画像に見える範囲でも値の幅に合わせることを確かめる関数

    Parameters
    ----------
    values: list
        左半分と右半分の値
    field: bool
        数値の場か
    words: str
        期待する文

    Returns
    ----------
    None
    """
    image = torch.tensor(values).repeat_interleave(4).expand(1, 1, 8, 8)
    _, text = joined_picture({"正解": image, "答え": image},
                             looks={"正解": False} if field else None)
    assert text == words


@pytest.mark.parametrize(("kind", "shape", "words"), [
    # 1 つの場, 横と縦の動き, 3 つの向きの動き, 断面にする立体の場
    ("array", (1, 8, 8), "黒が -0.1、白が 0.6 です。"),
    ("array", (2, 8, 8), "明るさはチャンネルごとに合わせ、"),
    ("array", (3, 8, 8), "明るさはチャンネルごとに合わせ、"),
    ("array", (8, 8, 8), "黒が -0.1、白が 0.6 です。"),
    ("image", (1, 8, 8),
     "黒が 0、白が 1 です。はみ出した値は黒か白にしています。"),
    ("image", (3, 8, 8), "0 から 1 をはみ出した色の値は、0 か 1 にしています。"),
    ("image", (8, 8, 8),
     "黒が 0、白が 1 です。はみ出した値は黒か白にしています。")
])
def test_saved_field_picture(
    tmp_path: Path, kind: str, shape: tuple, words: str
) -> None:
    """
    数値の配列の課題では絵を値の幅に合わせ, 写真の課題では黒を 0, 白を 1 のままに
    することを, 学習の結果で確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    kind: str
        データの種類
    shape: tuple
        1 件の形
    words: str
        説明に入る文

    Returns
    ----------
    None
    """
    write_notes(tmp_path, {"kind": kind}, None)
    random = torch.Generator().manual_seed(0)
    tensors = {}
    for split, count in (("train", 12), ("valid", 6), ("test", 6)):
        moved = 0.1 * torch.rand(count, *shape, generator=random)

        # 1 件目の始めと終わりの点だけを, 一番小さい値と大きい値にする
        moved.view(count, -1)[0, 0] = -0.1
        moved.view(count, -1)[0, -1] = 0.6
        tensors[split] = {
            "image": torch.rand(count, 1, 8, 8, generator=random),
            "target": moved
        }
    _, run_dir = learn(tmp_path, {**IMAGES, "uses": {
        "動いた量": {"formula": "0.5 * target", "beside": ["target"]}
    }}, image_nets(), tensors=tensors, epochs=1, written={
        "dataset": DATASET, "names": {"image": "x", "target": "target"}
    })
    name = "use_1_picture" if shape == (8, 8, 8) else "use_1"
    assert words in sample(run_dir, name)[0]["caption"]
