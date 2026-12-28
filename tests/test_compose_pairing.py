"""
データの件と 1 つずつ対応する値がある課題で, 値とデータの行がそろったまま学習する
ことを確かめるテスト
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from ml_found import load_samples
from ml_found.compose import Composer, Composition, definition_errors
from ml_found.compose.definition import joint_of, loaders_of, pair_rows

from test_compose import evaluation, learn, solution

# 5 銘柄の利回り. 答えの割合は, この 10 倍
RETURNS = {"利回り": torch.tensor([0.02, 0.09, 0.03, 0.05, 0.01])}
SHARES = {
    "unknowns": {"割合": {"shape": [5], "low": 0, "high": 1}},
    "terms": {"差": {"formula": "mean((割合 - 10 * 利回り)^2)"}}
}


class Drawer(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Drawer, self).__init__()

        # 4 つの数から, 3 × 3 の画像を作る層を定義
        self.layers = nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 9)
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """
        潜在変数から画像を作る関数

        Parameters
        ----------
        codes: torch.Tensor
            (件数, 4) の潜在変数

        Returns
        ----------
        images: torch.Tensor
            (件数, 1, 3, 3) の画像
        """
        images = self.layers(codes).reshape(-1, 1, 3, 3)

        return images


def images_of(count: int, seed: int = 0) -> dict:
    """
    無作為な画像を作る関数

    Parameters
    ----------
    count: int
        枚数
    seed: int = 0
        乱数の種

    Returns
    ----------
    values: dict
        名前から, (枚数, 1, 3, 3) の値と, 画像の番号
    """
    generator = torch.Generator().manual_seed(seed)
    values = {"image": torch.rand(count, 1, 3, 3, generator=generator),
              "番号": torch.arange(count)}

    return values


def coded(count: int, code: str = "z") -> dict:
    """
    画像 1 枚ごとの潜在変数を, 画像に戻すモデルと一緒に学ぶ課題を作る関数

    Parameters
    ----------
    count: int
        潜在変数の行の数
    code: str = "z"
        モデルに渡す式

    Returns
    ----------
    definition: dict
        config の compose
    """
    loss = f"mse(G({code}), image)"
    definition = {
        "unknowns": {"z": {"shape": [count, 4]}}, "models": {"G": {}},
        "terms": {"戻す誤差": {"formula": loss}},
        "measures": {"平均の画像との比": {
            "formula": f"{loss} / mean((image - mean(image, dim=0))^2)",
            "better": "lower"
        }}
    }

    return definition


def paired_of(
    definition: dict, train: dict, networks: dict, size: int = 64,
    **given: torch.Tensor
) -> Composition:
    """
    件と対応する値を決めた, 並べた行を作る関数

    Parameters
    ----------
    definition: dict
        config の compose
    train: dict
        学習用のデータ
    networks: dict
        名前ごとのモデル
    size: int = 64
        1 回に渡す件数
    given: torch.Tensor
        毎回渡す値

    Returns
    ----------
    composition: Composition
        並べた行
    """
    composition = Composition(definition, given)
    joint = joint_of(composition, networks, 0)
    pair_rows(composition, joint, {"train": train}, size)

    return composition


@pytest.mark.parametrize("batch_size", [64, 5, 2, 1])
def test_shares_match_rows(tmp_path: Path, batch_size: int) -> None:
    """
    銘柄ごとの割合が, 1 回に渡す件数に関わらず, 同じ行の利回りから決まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    batch_size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    tensors = {"train": RETURNS, "test": RETURNS}
    composer, run_dir = learn(tmp_path, SHARES, tensors=tensors, epochs=400,
                              rate=0.05, batch_size=batch_size)
    assert composer.composition.paired == ["割合"]

    # 更新の回数は, 小分けに渡すときと同じ (2 件ずつなら, 1 件余る回を除く 2 回)
    turns = {64: 1, 5: 1, 2: 2, 1: 5}[batch_size]
    assert composer.global_step == 400 * turns
    assert solution(run_dir)["割合"] == pytest.approx(
        [0.2, 0.9, 0.3, 0.5, 0.1], abs=0.01
    )

    # 同じ件で測ったので, 結果に読み方の文は足さない
    assert "初めて見る件" not in evaluation(run_dir, "terms")["description"]


@pytest.mark.parametrize(("count", "held"), [(20, 20), (20, 6), (70, 6)])
def test_codes_match_images(tmp_path: Path, count: int, held: int) -> None:
    """
    画像 1 枚ごとの潜在変数を学べて, 検証用の画像の代わりに学習用の画像で測った
    ことを結果に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        学習用の枚数
    held: int
        検証用の枚数

    Returns
    ----------
    None
    """
    tensors = {"train": images_of(count), "valid": images_of(held, 1)}
    networks, definition = {"G": Drawer()}, {
        **coded(count), "uses": {"明暗を逆にした画像": {"formula": "1 - image"}}
    }
    assert definition_errors(definition, networks, tensors) == []
    with pytest.warns(UserWarning, match="検証も学習用の件で測りました"):
        _, run_dir = learn(tmp_path, definition, networks, tensors=tensors,
                           epochs=400, rate=0.01)
    found = evaluation(run_dir, "measures")
    assert found["rows"][0]["平均の画像との比"] < 0.5
    assert "z は、学習用の件と 1 つずつ対応します" in found["description"]
    assert "初めて見る件での良さではありません" in found["description"]

    # 使う値の見出しも, 測った件のとおりに書く
    captions = [item["caption"] for item in load_samples(run_dir)
                if "明暗を逆にした画像" in item["caption"]]
    assert captions and all(
        "学習用の" in text and "検証用の" not in text for text in captions
    ), captions


def test_crowded_rows_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    全ての件を一度に渡してメモリが足りなければ, 学習の前でも途中でも, 直し方を伝
    えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        メモリ不足のエラーを出すために使う

    Returns
    ----------
    None
    """
    def crowded(*_: object) -> None:
        raise RuntimeError("MPS backend out of memory")

    train = images_of(70)
    tensors, network = {"train": train, "test": train}, Drawer()
    with monkeypatch.context() as patch:
        patch.setattr(Composer, "fit", crowded)
        with pytest.raises(MemoryError, match="70 件を一度に渡しました"):
            learn(tmp_path, coded(70), {"G": network}, tensors=tensors)
        # 件と対応する値の無い課題では, 元のエラーのまま
        with pytest.raises(RuntimeError, match="^MPS backend"):
            learn(tmp_path, coded(70, "z[番号]"), {"G": network},
                  tensors=tensors)
    monkeypatch.setattr(network, "forward", crowded)
    errors = definition_errors(coded(70), {"G": network}, tensors)
    assert "メモリが足りません" in errors[0]
    assert "70 件を一度に渡しました" in errors[-1]


def test_ends_of_edges_point_to_rows(tmp_path: Path) -> None:
    """
    行を指す番号の並びがある課題も, 番号と行がそろったまま学習することを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    places = images_of(8)["image"][:, 0, 0, :2]
    heights = places[:, 0] - places[:, 1]
    starts, ends = torch.arange(6), torch.arange(1, 7)
    definition = {
        "models": {"F": {}},
        "constants": {"元": starts.tolist(), "先": ends.tolist(),
                      "差": (heights[starts] - heights[ends]).tolist()},
        "terms": {"流れ": {
            "formula": "mean((F(座標)[元, 0] - F(座標)[先, 0] - 差)^2)"
        }}
    }
    tensors = {"train": {"座標": places}, "test": {"座標": places}}
    composer, run_dir = learn(tmp_path, definition, {"F": nn.Linear(2, 1)},
                              tensors=tensors, epochs=800, rate=0.02)
    # 7 番目までの行しか指していなくても, 見つけられる
    assert composer.composition.paired == ["先"]
    assert evaluation(run_dir, "terms")["rows"][0]["value"] < 1e-4


@pytest.mark.parametrize(("definition", "count", "size"), [
    # 番号の列で選ぶ書き方は, 件と一緒に番号も並べ替わる
    (coded(20, "z[番号]"), 20, 64), (coded(70, "z[番号]"), 70, 16),
    # 層の幅が, たまたま件数と同じ
    ({"unknowns": {"W": {"shape": [9, 20]}}, "terms": {"差": {
        "formula": "mean((sum(reshape(image, -1, 9) @ W, dim=1) - 1)^2)"
    }}}, 20, 64),
    ({"unknowns": {"W": {"shape": [9, 20]}}, "terms": {"差": {
        "formula": "mean((sum(reshape(image, -1, 9) @ W, dim=1) - 1)^2)"
    }}}, 20, 8),
    # 種類の番号の並びは, 行を指していない
    ({"unknowns": {"表": {"shape": [30]}}, "constants": {"種類": [0, 3, 12]},
      "terms": {"差": {"formula": "mean((mean(image) - 表[種類])^2)"}}},
     20, 64)
])
def test_other_values_keep_batches(
    definition: dict, count: int, size: int
) -> None:
    """
    件と対応しない値だけの課題では, 件を並べ替えて小分けに渡したままにすること
    を確かめる関数

    Parameters
    ----------
    definition: dict
        config の compose
    count: int
        件数
    size: int
        1 回に渡す件数

    Returns
    ----------
    None
    """
    train = images_of(count)
    composition = paired_of(
        definition, train, {"G": Drawer()} if "models" in definition else {},
        size
    )
    assert composition.paired == []
    loader = loaders_of(composition, {"train": train}, size)["train"]
    assert loader.shuffle and loader.size == size


def test_finding_does_not_pass_many_rows() -> None:
    """
    大きい種類の番号の並びがあっても, 1 回に渡す件数より多くの件をモデルに渡さず
    に確かめることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    passed = []
    network = nn.Sequential(nn.Flatten(), nn.Linear(9, 400))
    network.register_forward_hook(
        lambda _, inputs, __: passed.append(len(inputs[0]))
    )
    definition = {
        "models": {"F": {}}, "constants": {"種類": [0, 150, 299]},
        "terms": {"差": {"formula": "mean(F(image)[:, 種類]^2)"}}
    }
    composition = paired_of(definition, images_of(300), {"F": network}, 16)
    assert composition.paired == [] and passed and max(passed) <= 16


def test_given_values_match_rows() -> None:
    """
    毎回渡す値が件と 1 つずつ対応する課題も, 件を並べ替えずに渡すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    train = images_of(6)
    definition = {
        "models": {"F": {}},
        "terms": {"差": {"formula": "mean((F(image)[:, 0] - 目標)^2)"}}
    }
    networks = {"F": nn.Sequential(nn.Flatten(), nn.Linear(9, 1))}
    composition = paired_of(definition, train, networks, 4,
                            目標=torch.rand(6))
    assert composition.paired == ["目標"]
    loader = loaders_of(composition, {"train": train}, 4)["train"]
    batches = list(loader)
    assert len(batches) == len(loader) == 2
    assert all(torch.equal(batch["image"], train["image"])
               for batch in batches)
