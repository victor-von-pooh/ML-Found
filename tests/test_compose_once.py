# 固定したモデルの値を, 学習の前に 1 回だけ計算して残す部分の確認. モデルは,
# 小さな画像から位置ごとの特徴を出す, 手元で作ったもの
import os
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Callable, Optional

import pytest
import torch
from torch import nn

from ml_found.compose import Composition, composer, once
from ml_found.compose.definition import joint_of
from ml_found.compose.once import Picker, keep_fixed, room
from test_compose import evaluation, learn

# 位置の数と, 特徴の数
PLACES, WIDTH = 4, 6

# 途中の量 z から計算する, 小さくする式
AIM = {"小さく": {"formula": "mean(P(z)**2)"}}


class Eyes(nn.Module):
    # 位置ごとの特徴を出し, 渡された件数を数えるモデル
    def __init__(self, change: Optional[Callable] = None):
        # 親クラスのコンストラクタを呼び出す
        super(Eyes, self).__init__()

        # 層の定義
        self.layer = nn.Conv2d(3, WIDTH, 4, 4)

        # 特徴を作り替える関数と, 渡された件数を保存
        self.change = change
        self.count = 0

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        画像から, 位置ごとの特徴を計算する関数

        Parameters
        ----------
        image: torch.Tensor
            (件数, 3, 8, 8) の画像

        Returns
        ----------
        features: torch.Tensor
            (件数, 位置, 特徴) の値
        """
        self.count += len(image)
        features = torch.tanh(self.layer(image)).flatten(2).transpose(1, 2)
        if self.change is not None:
            features = self.change(features)

        return features


def pictures(count: int, seed: int) -> dict[str, torch.Tensor]:
    """
    同じ模様に違うノイズを足した, 2 枚ずつの画像を作る関数

    Parameters
    ----------
    count: int
        組の数
    seed: int
        種

    Returns
    ----------
    columns: dict[str, torch.Tensor]
        画像 a と b と, 組ごとの数 t
    """
    dice = torch.Generator().manual_seed(seed)
    base = torch.rand(count, 3, 8, 8, generator=dice)
    columns = {name: base + 0.1 * torch.rand(count, 3, 8, 8, generator=dice)
               for name in "ab"}
    columns["t"] = torch.rand(count, 1, generator=dice)

    return columns


def parts() -> tuple[dict, dict]:
    """
    毎回同じ重みのモデルと, 3 つの分割のデータを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    parts: tuple[dict, dict]
        名前ごとのモデル (位置ごとの特徴を出す E, 1 本にまとめた特徴を別の表現
        に移す P, 特徴を画像の大きさに戻す D) と, 分割ごとのデータ
    """
    torch.manual_seed(0)
    networks = {
        "E": Eyes(), "P": nn.Linear(WIDTH, 4),
        "D": nn.Sequential(nn.Flatten(), nn.Linear(PLACES * WIDTH, 192))
    }
    tensors = {split: pictures(count, seed) for seed, (split, count)
               in enumerate({"train": 33, "valid": 12, "test": 10}.items())}

    return networks, tensors


def picked(definition: dict, eyes: Optional[nn.Module] = None) -> list[str]:
    """
    学習の前に計算して残す部分の名前を返す関数

    Parameters
    ----------
    definition: dict
        config の compose
    eyes: Optional[nn.Module] = None
        固定するモデル (None なら Eyes)

    Returns
    ----------
    names: list[str]
        名前順に並べたもの
    """
    networks, tensors = parts()
    networks["E"] = eyes or networks["E"]
    networks = {name: networks[name] for name in definition["models"]}
    composition = Composition(definition)
    joint = joint_of(composition, networks, 0)
    with torch.no_grad():
        names = sorted(Picker(composition, joint, tensors["train"],
                              torch.device("cpu")).parts)

    return names


# 対照学習, 満たす式と繰り返し, 学習の後に使う値
CONTRAST = {
    "models": {"E": {"frozen": True}, "P": {}},
    "values": {
        "ha": "E(a)", "hb": "E(b)", "pa": "P(mean(ha, dim=1))",
        "pb": "P(mean(hb, dim=1))", "za": "pa / norm(pa, dim=1, keepdim=True)",
        "zb": "pb / norm(pb, dim=1, keepdim=True)",
        "S": "za @ transpose(zb) / 0.1"
    },
    "terms": {"結び付ける": {
        "formula": "mean(logsumexp(S, dim=1) - sum(za * zb, dim=1) / 0.1)"
    }},
    "measures": {
        "近さ": {"formula": "mean(cosine(za, zb))", "better": "higher"},
        "広がり": {"formula": "std(za[:, 0])", "better": "higher"}
    }
}
LOOPED = {
    "models": {"E": {"frozen": True, "inputs": ["a"], "outputs": ["h"]},
               "P": {}},
    "unknowns": {"s": {"low": 0, "high": 2}},
    "loops": {"進める": {"steps": 3, "state": {"w": {
        "start": "0 * mean(h, dim=1)", "next": "w + s * t * mean(h, dim=1)"
    }}}},
    "terms": {"近づける": {"formula": "mean((P(w[-1]) - 1)**2)"},
              "守る": {"formula": "P(h[:, 0]) <= 0.2"}},
    "measures": {"大きさ": {"formula": "mean(abs(h))", "better": "lower"}}
}
USED = {**CONTRAST, "uses": {"表現": {"formula": "za"},
                            "元の特徴": {"formula": "mean(ha, dim=1)"}}}


@pytest.mark.parametrize(("definition", "place"), [
    (CONTRAST, "memory"), (LOOPED, "memory"), (USED, "memory"),
    (CONTRAST, "disk"), (CONTRAST, "nowhere")
], ids=["contrast", "looped", "used", "disk", "nowhere"])
def test_same_result_as_every_step(
    definition: dict, place: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    残した値で学習しても, 更新ごとに計算し直したときと同じ結果になることを確か
    める関数

    Parameters
    ----------
    definition: dict
        config の compose
    place: str
        残す場所 (nowhere はディスクの空きが無いとき)
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数や環境変数を一時的に差し替えるための pytest のフィクスチャ

    Returns
    ----------
    None
    """
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    if place != "memory":
        monkeypatch.setattr(once, "MEMORY_LIMIT", 0)
    if place == "nowhere":
        monkeypatch.setattr(once.shutil, "disk_usage",
                            lambda _: namedtuple("Usage", "free")(0))
    found, counts = {}, {}
    for way, epochs in (("once", 3), ("once", 1), ("every", 3)):
        if way == "every":
            monkeypatch.setattr(composer, "keep_fixed",
                                lambda *items: items[2])
        networks, tensors = parts()
        del networks["D"]
        folder = tmp_path / f"{way}{epochs}"
        trained, run_dir = learn(folder, definition, networks, None, tensors,
                                 epochs=epochs, batch_size=8)
        counts[way, epochs] = networks["E"].count
        found[way, epochs] = (
            networks["P"].state_dict(),
            {name: evaluation(run_dir, name)["rows"]
             for name in ("terms", "measures")}
        )
        assert set(tensors["train"]) == {"a", "b", "t"}
        assert ("E" in trained.model.fixed) == (
            way == "every" or place == "nowhere" or "uses" in definition
        )
    states, rows = zip(*(found[key] for key in (("once", 3), ("every", 3))))
    for name, value in states[0].items():
        assert torch.allclose(value, states[1][name], atol=1e-5), name
    for name in rows[0]:
        for one, other in zip(rows[0][name], rows[1][name], strict=True):
            assert one == pytest.approx(other, abs=1e-4)

    # 残せば, エポックを増やしても固定したモデルを計算する件数は増えない
    assert (counts["once", 1] == counts["once", 3]) == (place != "nowhere")
    assert (counts["once", 3] < counts["every", 3]) == (place != "nowhere")
    assert not any((tmp_path / "temp").glob("ml_found_*"))


@pytest.mark.parametrize(("values", "more", "wanted"), [
    # 平均や 1 つの位置だけを使うなら, 小さくなった値だけを残す
    ({"h": "E(a)", "z": "mean(h, dim=1)"}, {}, ["mean(h, dim=1)"]),
    ({"z": "stop(E(a)[:, 0]) * t + mean(E(b)[:, 1:], dim=1) * s"},
     {"unknowns": {"s": {}}}, ["E(a)[:, 0]", "mean(E(b)[:, 1:], dim=1)"]),
    ({"z": "mean(reshape(E(a), -1, 2, 2, 6), dim=2)"}, {},
     ["mean(reshape(E(a), -1, 2, 2, 6), dim=2)"]),
    ({"z": "mean(reshape(E(a), -1, 6), dim=0)"}, {}, ["E(a)"]),
    # 2 つの値を足した後の方が小さければ, 足した値を残す
    ({"z": "mean(E(a), dim=1) + mean(E(b), dim=1)"}, {},
     ["(mean(E(a), dim=1) + mean(E(b), dim=1))"]),
    # 大きさの変わらない計算の外側は残さない
    ({"h": "E(a)", "z": "tanh(h) * s + 2 * h"}, {"unknowns": {"s": {}}},
     ["E(a)"]),
    # 学ぶモデル, 求める値, 乱数, 進み具合を使う部分だけを毎回計算する
    ({"z": "s * E(a) + noise(E(b)) * progress"},
     {"unknowns": {"s": {}}}, ["E(a)", "E(b)"]),
    ({"z": "E(a + 0.1 * noise(a))"}, {}, []),
    ({"z": "E(s * a)"}, {"unknowns": {"s": {}}}, []),
    ({"z": "E(progress * a)"}, {}, []),
    # 件どうしを混ぜる計算の結果は, 渡す件の組で変わるので残さない
    ({"h": "mean(E(a), dim=1)", "z": "h - mean(h, dim=0)"}, {},
     ["mean(E(a), dim=1)"]),
    ({"h": "mean(E(a), dim=1)", "z": "(h @ transpose(h)) @ h"}, {},
     ["mean(E(a), dim=1)"]),
    ({"z": "E(a[:4])"}, {}, []), ({"z": "E(roll(a, 1, dim=0))"}, {}, []),
    ({"z": "E(a - mean(a))"}, {}, []),
    # データで微分する値と, at で値を替える部分は残さない
    ({"z": "E(a) + mean(d(sum(E(a)**2), a))"}, {}, []),
    ({"z": "at(E(a), a=b) + mean(E(a))"}, {}, []),
    ({"z": "at(E(a)[:, 0] * t, t=0)"}, {}, ["E(a)[:, 0]"]),
    # 固定したモデルに, 固定したモデルの値を渡す計算も 1 回にまとめる
    ({"z": "E(reshape(D(E(a)), -1, 3, 8, 8))"}, {
        "models": {"E": {"frozen": True}, "D": {"frozen": True}, "P": {}}
    }, ["E(reshape(D(E(a)), -1, 3, 8, 8))"]),
    # 渡す値を決めたモデルとその出力は, 括弧を付けずに書いても残す
    ({"z": "h + 1"}, {"models": {
        "E": {"frozen": True, "inputs": ["a"], "outputs": ["h"]}, "P": {}
    }}, ["(h)"]),
    # 固定しないモデルと, 固定した式の無い課題では何も残さない
    ({"z": "E(a)"}, {"models": {"E": {}, "P": {}}}, []),
    ({"z": "E(0 * a[:1] + 1)"}, {}, [])
])
def test_smallest_fixed_part_is_kept(
    values: dict, more: dict, wanted: list
) -> None:
    """
    固定したモデルとデータだけで件ごとに決まる部分のうち, 一番小さい所だけを残
    すことを確かめる関数

    Parameters
    ----------
    values: dict
        途中の量
    more: dict
        定義に足す行
    wanted: list
        残すはずの部分

    Returns
    ----------
    None
    """
    definition = {"models": {"E": {"frozen": True}, "P": {}},
                  "values": values, "terms": AIM, **more}
    assert picked(definition) == wanted


@pytest.mark.parametrize("change", [
    lambda value: value + torch.rand_like(value),
    lambda value: value - value.mean(0),
    lambda value: value / 0,
    lambda value: value[[1, 0]].flip(0)
], ids=["random", "mixed", "broken", "several"])
def test_unsteady_model_is_not_kept(change: Callable) -> None:
    """
    乱数を引くモデル, 件どうしを混ぜるモデル, 計算できない値を返すモデル, 1 件
    だけでは計算できないモデルの値を残さないことを確かめる関数

    Parameters
    ----------
    change: Callable
        モデルの出力を作り替える関数

    Returns
    ----------
    None
    """
    definition = {"models": {"E": {"frozen": True}, "P": {}},
                  "terms": {"小さく": {"formula": "mean(P(E(a))**2)"}}}
    assert picked(definition) == ["E(a)"]
    assert picked(definition, Eyes(change)) == []


class Single(nn.Module):
    # 件の軸も含めて, 長さが 1 の軸を全て無くすモデル
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Single, self).__init__()

        # 層の定義
        self.layer = nn.Conv2d(3, 1, 8)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        画像ごとに 1 つの数を計算する関数

        Parameters
        ----------
        image: torch.Tensor
            (件数, 3, 8, 8) の画像

        Returns
        ----------
        values: torch.Tensor
            (件数,) の値. 1 件だけなら軸の無い値
        """
        values = self.layer(image).squeeze()

        return values


@pytest.mark.parametrize("disk", [False, True], ids=["memory", "disk"])
@pytest.mark.parametrize(("name", "formula", "kept"), [
    ("single", "mean((P(t)[:, 0] - E(a))**2)", False),
    ("sizes", "mean(P(E(a))**2)", True)
])
def test_unusual_shapes_train_as_before(
    name: str, formula: str, kept: bool, disk: bool, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 件だけ渡すと件の軸が無くなるモデルと, 分割によって画像の大きさが違う課題
    でも, 更新ごとに計算し直したときと同じ結果になることを確かめる関数

    Parameters
    ----------
    name: str
        課題の名前
    formula: str
        小さくする式
    kept: bool
        固定したモデルの値を残すなら True
    disk: bool
        残す値をディスクに置くなら True
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数や環境変数を一時的に差し替えるための pytest のフィクスチャ

    Returns
    ----------
    None
    """
    if disk:
        monkeypatch.setattr(once, "MEMORY_LIMIT", 0)
    definition = {"models": {"E": {"frozen": True}, "P": {}},
                  "terms": {"近づける": {"formula": formula}}}
    found = {}
    for way in ("once", "every"):
        if way == "every":
            monkeypatch.setattr(composer, "keep_fixed",
                                lambda *items: items[2])
        tensors = parts()[1]
        torch.manual_seed(0)
        if name == "single":
            networks = {"E": Single(), "P": nn.Linear(1, 1)}
        else:
            networks = {"E": nn.Conv2d(3, WIDTH, 4, 4),
                        "P": nn.Conv2d(WIDTH, 1, 1)}
            tensors["test"]["a"] = torch.rand(10, 3, 16, 16)
        trained, run_dir = learn(tmp_path / way, definition, networks, None,
                                 tensors, epochs=2, batch_size=8)
        found[way] = evaluation(run_dir, "terms")["rows"]
        assert ("E" in trained.model.fixed) == (way == "every" or not kept)
    for one, other in zip(found["once"], found["every"], strict=True):
        assert one == pytest.approx(other, abs=1e-5)


@pytest.mark.parametrize("split", [True, False], ids=["split", "whole"])
def test_values_of_each_row_train_as_before(
    split: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像 1 枚ごとの求める値がある課題でも, 更新ごとに計算し直したときと同じ結果
    になることを確かめる関数

    Parameters
    ----------
    split: bool
        件を小分けに渡すなら True, 全ての件を一度に渡すなら False
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数や環境変数を一時的に差し替えるための pytest のフィクスチャ

    Returns
    ----------
    None
    """
    if split:
        monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)
    definition = {
        "models": {"E": {"frozen": True}, "P": {}},
        "unknowns": {"c": {"shape": [33, 4]}},
        "values": {"g": "mean(E(a), dim=1)"},
        "terms": {"作り直す": {"formula": "mean((P(c) - g)**2)"}},
        "measures": {"近さ": {"formula": "mean(cosine(P(c), g))",
                            "better": "higher"}},
        "uses": {"作った特徴": {"formula": "P(c)"},
                 "公開の特徴": {"formula": "g"}}
    }
    found, rows, counts = {}, {}, {}
    for way in ("once", "every"):
        if way == "every":
            monkeypatch.setattr(composer, "keep_fixed",
                                lambda *items: items[2])
        networks, tensors = parts()
        networks = {"E": networks["E"], "P": nn.Linear(4, WIDTH)}
        trained, run_dir = learn(
            tmp_path / way, definition, networks, None,
            dict.fromkeys(("train", "test"), tensors["train"]), epochs=4,
            batch_size=8
        )
        assert trained.composition.followed == (("c",) if split else ())
        found[way] = [trained.model.unknowns.actual()["c"].detach().cpu(), *(
            torch.tensor([
                [float(cell) for cell in line.split(",")[1:]] for line in
                path.read_text(encoding="utf-8-sig").splitlines()[1:]
            ]) for path in sorted(run_dir.glob("samples/*/*.csv"))
        )]
        rows[way] = [row for name in ("terms", "measures")
                     for row in evaluation(run_dir, name)["rows"]]
        counts[way] = networks["E"].count
    assert [len(value) for value in found["once"]] == [33, 33, 33]
    for one, other in zip(found["once"], found["every"], strict=True):
        assert torch.allclose(one, other, atol=1e-4)
    for one, other in zip(rows["once"], rows["every"], strict=True):
        assert one == pytest.approx(other, abs=1e-4)
    assert counts["once"] < counts["every"]


def test_remade_values_are_left(tmp_path: Path) -> None:
    """
    1 歩分の値を作り替える課題では, 何も残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    networks, tensors = parts()
    composition = Composition(CONTRAST, None, lambda values, *_: values)
    joint = joint_of(composition, networks, 0)
    assert keep_fixed(composition, joint, tensors, None) is tensors
    assert "E" in joint.fixed and not composition.saved


@pytest.mark.parametrize("kind", [torch.float32, torch.float16, torch.int64,
                                  torch.bool, torch.complex64])
def test_values_are_written_to_disk(
    kind: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    どの種類の値もディスクに置いて読み戻せて, ファイルが残らないことを確かめる
    関数

    Parameters
    ----------
    kind: torch.dtype
        値の種類
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数や環境変数を一時的に差し替えるための pytest のフィクスチャ

    Returns
    ----------
    None
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    wanted = (3 * torch.rand(5, 2, 3)).to(kind)
    values = room([5, 2, 3], kind, True)
    values[0:3], values[3:5] = wanted[:3], wanted[3:]
    order = torch.tensor([4, 0, 2])
    assert torch.equal(values[order], wanted[order])
    assert os.listdir(tmp_path) == []
