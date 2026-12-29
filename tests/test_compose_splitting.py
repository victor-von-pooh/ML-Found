"""
データの件と 1 つずつ対応する値を, 件と一緒に小分けに渡しても, 全ての件を一度に渡す
ときと同じことを学ぶことを確かめるテスト
"""

import re
import warnings
from pathlib import Path
from typing import Callable, Optional

import pytest
import torch
from torch import nn

from ml_found import load_samples
from ml_found.compose import Composer, Composition, definition_errors
from ml_found.compose.definition import (
    joint_of, loaders_of, pair_rows, normal_keys
)
from ml_found.compose.pairing import FULL_TURNS, crowd_advice, paired_names
from ml_found.compose.parts import Batches
from ml_found.compose.splitting import LIGHT, choose_rows, way_note
from ml_found.training.callbacks import load_checkpoint

from test_compose import evaluation, learn, solution
from test_compose_pairing import Drawer, coded, images_of

# 件数と, 1 回に渡す件数 (1 エポックの更新は 5 回)
COUNT, SIZE = 40, 8

RANDOM = torch.Generator().manual_seed(1)
TABLE = torch.randn(COUNT, COUNT, generator=RANDOM)
ROWS = {"x": torch.randn(COUNT, 5, generator=RANDOM),
        "y": torch.randn(COUNT, generator=RANDOM), "表": TABLE,
        "種類": torch.arange(COUNT) % 5, "親": torch.arange(COUNT) // 2}

# 1 件ごとの 4 つの数と, 1 件ごとの割合
CODES = {"z": {"shape": [COUNT, 4]}}
SHARE = {"w": {"shape": [COUNT], "low": 0, "high": 1}}


@pytest.fixture(autouse=True)
def split_light_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    計算の軽い小さな課題でも, 小分けに渡すようにする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        全ての件を一度に渡す課題の重さの上限を変えるために使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.splitting.LIGHT", 0)


class Mixer(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Mixer, self).__init__()

        # 渡した件どうしを混ぜる層を定義
        self.attention = nn.MultiheadAttention(4, 2, batch_first=True)
        self.head = nn.Linear(4, 5)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """
        渡した件の全てを見て, 件ごとの値を返す関数

        Parameters
        ----------
        codes: torch.Tensor
            (件数, 4) の値

        Returns
        ----------
        values: torch.Tensor
            (件数, 5) の値
        """
        codes = codes[None]
        values = self.head(codes + self.attention(codes, codes, codes)[0])[0]

        return values


def noisy() -> nn.Module:
    """
    学習のときだけ, 渡した件の平均や無作為な値を使うモデルを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    network: nn.Module
        モデル
    """
    network = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8),
                            nn.Dropout(0.5), nn.ReLU(), nn.Linear(8, 5))

    return network


def task(unknowns: dict, *formulas: str, **parts: dict) -> dict:
    """
    モデル G を使う課題の定義を作る関数

    Parameters
    ----------
    unknowns: dict
        求める値
    formulas: str
        小さくする式か満たす式
    parts: dict
        ほかの部分

    Returns
    ----------
    definition: dict
        config の compose
    """
    definition = {
        "unknowns": unknowns, "models": {"G": {}},
        "terms": {f"式{number}": {"formula": formula}
                  for number, formula in enumerate(formulas, 1)}, **parts
    }

    return definition


def learn_codes(
    folder: Path, count: int = COUNT, batch_size: int = SIZE,
    definition: Optional[dict] = None, **options: object
) -> tuple[Composer, Path]:
    """
    画像 1 枚ごとの潜在変数を, 小分けに渡して学ぶ関数

    Parameters
    ----------
    folder: Path
        プロジェクトのディレクトリ
    count: int = COUNT
        枚数
    batch_size: int = SIZE
        1 回に渡す枚数
    definition: Optional[dict] = None
        config の compose (None なら coded の課題)
    options: object
        learn に渡す設定

    Returns
    ----------
    result: tuple[Composer, Path]
        学習を終えた Composer と, 実験のディレクトリ
    """
    torch.manual_seed(0)
    images = images_of(count)
    with warnings.catch_warnings():
        # 学習用の画像で測ったことの通知は, ほかのテストで確かめる
        warnings.filterwarnings("ignore", message=".*学習用の件で測りました")
        result = learn(
            folder, definition or coded(count), {"G": Drawer()},
            tensors={"train": images, "test": images}, batch_size=batch_size,
            **options
        )

    return result


def averages(
    composition: Composition, joint: object, loader: Batches
) -> dict:
    """
    分けて渡した値から, 式ごとの全件の平均を計算する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: object
        モデルと求める値
    loader: Batches
        件を順に返すもの

    Returns
    ----------
    values: dict
        式の名前から値
    """
    values: dict = {}
    joint.eval()
    with torch.no_grad():
        for batch in loader:
            scope = composition.scope(joint, batch,
                                      composition.generator("valid"))
            for name, value in composition.losses(scope).items():
                values[name] = values.get(name, 0) + (
                    len(batch.index) / COUNT * float(value)
                )

    return values


@pytest.mark.parametrize(("definition", "network", "followed", "apart"), [
    (task(CODES, "mse(G(z), x)"), None, ["z"], []),
    (task(CODES, "ce(G(z), 種類)"), None, ["z"], []),
    (task(CODES, "mse(G(z), x)"), noisy, ["z"], []),
    (task(CODES, "mse(G(z + 0.1 * noise(z)), x)"), None, ["z"], []),
    # 1 件ごとの点の集まりどうしの距離は, 件での平均
    (task(CODES, "chamfer(reshape(G(z), -1, 5, 1), reshape(x, -1, 5, 1))"),
     None, ["z"], []),
    (task(CODES, "2 * mse(G(z), x) - 0.1 * mean(abs(z)) / 3"), None, ["z"],
     []),
    (task(CODES, "差", values={"戻した": "G(z)",
                              "差": "mean((戻した - x)^2)"}), None, ["z"], []),
    # 決まった値も, 件と 1 つずつ対応するなら行を選ぶ
    (task(CODES, "mean(重み * mean((G(z) - x)^2, dim=1))", constants={
        "重み": [1.0 + number for number in range(COUNT)]
    }), None, ["z", "重み"], []),
    # データを使わない式は, 小分けにしても求める値の全てで計算する
    (task(CODES, "mse(G(z), x)", "0.01 * sum(z^2)"), None, ["z"], ["式2"]),
    (task(SHARE, "mean((w - y)^2)", "sum(w) == 1"), None, ["w"], ["式2"]),
    (task(SHARE, "mean((w - y)^2)", "mean(diff(w)^2)"), None, ["w"],
     ["式2"]),
    # 行と列の数が同じ表の分解. 件と対応するのは片方だけで, もう片方は, いつも
    # 全てを使う
    (task({"U": {"shape": [COUNT, 3]}, "V": {"shape": [COUNT, 3]}},
          "mse(U @ transpose(V), 表)"), None, ["U"], []),
    (task({"z": {"shape": [COUNT, 2]}, "W": {"shape": [2, COUNT]}},
          "mse(z @ W, 表)"), None, ["z"], []),
    (task({"z": {"shape": [COUNT, COUNT]}, "W": {"shape": [COUNT, COUNT]}},
          "mse(z @ W, 表)"), None, ["z"], []),
    # 全ての件で 1 つの値になる式. 小分けの平均とは違う値になる
    (task(SHARE, "mean((w - y)^2)", "sum(w * y) >= 3"), None, [], []),
    (task(SHARE, "sum((w - y)^2)"), None, [], []),
    (task(CODES, "mse(G(z), x) + 0.01 * sum(z^2)"), None, [], []),
    (task(CODES, "mse(G(z), x) / mean(x^2)"), None, [], []),
    (task(CODES, "sqrt(mse(G(z), x))"), None, [], []),
    # ほかの件の値も使う式とモデル
    (task(SHARE, "mean((w - w[親] - y)^2)"), None, [], []),
    (task(CODES, "mse(G(z), x)"), Mixer, [], [])
], ids=["codes", "classes", "norm", "noise", "clouds", "scaled", "rows",
        "constant", "penalty", "total-share", "smooth", "factors",
        "codes-weights", "square-weights", "total-return", "sum",
        "sum-penalty", "ratio", "root", "parents", "attention"])
def test_rows_are_chosen_when_averages_match(
    definition: dict, network: Optional[Callable], followed: list[str],
    apart: list[str]
) -> None:
    """
    小分けの平均が全ての件での値と合う課題だけで, 渡した件の行だけを選ぶことを
    確かめる関数

    Parameters
    ----------
    definition: dict
        config の compose
    network: Optional[Callable]
        モデルを作る関数 (None なら 1 層)
    followed: list[str]
        行を選ぶ値の名前 (選べない課題では空)
    apart: list[str]
        求める値の全てで計算する式の名前

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    network = nn.Linear(4, 5) if network is None else network()
    composition = Composition(definition)
    joint = joint_of(composition, {"G": network}, 0)
    pair_rows(composition, joint, {"train": ROWS}, SIZE)
    assert composition.paired
    assert sorted(composition.followed) == sorted(followed)
    assert sorted(composition.apart) == apart
    assert composition.divisible == bool(followed)

    loader = loaders_of(composition, {"train": ROWS}, SIZE)["train"]
    assert loader.shuffle == bool(followed)
    assert loader.size == (SIZE if followed else COUNT)

    # 並べ替えて小分けに渡した値の平均は, 全ての件を一度に渡した値と同じ
    loader.turns = 1
    found = averages(composition, joint, loader)
    composition.follow()
    whole = averages(composition, joint, Batches(ROWS, COUNT, False))
    if "noise" not in str(definition):
        assert found == pytest.approx(whole, rel=1e-4)


@pytest.mark.parametrize(("batch_size", "optimizer", "scheduler"), [
    # 1 エポックの更新が 4 回までなら, 全ての件を渡しても時間がかからない
    (10, "Adam", None), (SIZE, "LBFGS", None),
    # どの値の学習率も同じにする設定
    (SIZE, "Adam", {"name": "OneCycleLR"})
])
def test_all_rows_are_passed_otherwise(
    batch_size: int, optimizer: str, scheduler: Optional[dict]
) -> None:
    """
    小分けにすると学びが遅れるのを補えない設定と, 更新の回数の少ない課題では, 全
    ての件を一度に渡すことを確かめる関数

    Parameters
    ----------
    batch_size: int
        1 回に渡す件数
    optimizer: str
        optimizer の名前
    scheduler: Optional[dict]
        scheduler の設定

    Returns
    ----------
    None
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"optimizer": {"name": optimizer},
                            "scheduler": scheduler or {"name": None}})
    composition = Composition(task(CODES, "mse(G(z), x)"))
    joint = joint_of(composition, {"G": nn.Linear(4, 5)}, 0)
    pair_rows(composition, joint, {"train": ROWS}, batch_size, cfg)
    assert composition.paired == ["z"] and composition.followed == ()

    # batch_size を減らせば小分けにできる課題では, その値を伝える
    advice = crowd_advice(composition, {"train": ROWS})
    assert "40 件を一度に渡しました" in advice
    assert ("data.batch_size を 9 以下に" in advice) == (batch_size == 10)


@pytest.mark.parametrize(("side", "channels", "followed"), [
    # 1 件の計算で覚えておくのは, 0.1 MB と 1.7 MB. 40 件では 4 MB と 70 MB
    (16, 16, ()), (64, 16, ("z",))
], ids=["light", "heavy"])
def test_light_tasks_use_all_rows(
    monkeypatch: pytest.MonkeyPatch, side: int, channels: int,
    followed: tuple[str, ...]
) -> None:
    """
    全ての件を一度に計算しても軽い課題では小分けにせず, メモリを多く使う課題だけ
    小分けにすることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        重さの上限を元に戻すために使う
    side: int
        画像の縦と横の画素数
    channels: int
        途中の画像のチャンネル数
    followed: tuple[str, ...]
        行を選ぶ値の名前 (全ての件を一度に渡す課題では空)

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.compose.splitting.LIGHT", LIGHT)
    network = nn.Sequential(
        nn.Linear(4, side ** 2), nn.Unflatten(1, (1, side, side)),
        nn.Conv2d(1, channels, 3, padding=1), nn.SiLU(),
        nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
        nn.Conv2d(channels, 1, 1)
    )
    composition = Composition({
        **task(CODES, "mse(G(z), image)", "mean(H(u)^2)"),
        "models": {"G": {}, "H": {}}, "places": {"u": [0, 1]}, "points": 50000
    })
    joint = joint_of(composition, {"G": network, "H": nn.Sequential(
        nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1)
    )}, 0)
    rows = {"image": torch.rand(COUNT, 1, side, side, generator=RANDOM)}
    pair_rows(composition, joint, {"train": rows}, SIZE)
    assert composition.paired == ["z"] and composition.followed == followed

    # 軽い課題には, 小分けにならない直し方を伝えない
    advice = crowd_advice(composition, {"train": rows})
    assert ("data.batch_size を" in advice) == bool(followed)


def test_advised_sizes_change_how_rows_are_passed() -> None:
    """
    文で伝える data.batch_size が, 小分けになる一番大きい値と, 全ての件を一度に渡
    すことになる値であることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    composition = Composition(task(CODES, "mse(G(z), x)"))
    composition.paired, composition.divisible = ["z"], True
    plan = {"names": ["z"], "updates": 5, "rate": 0.1, "raised": 0.3}
    composition.follow(["z"])
    for count in range(5, 100):
        rows = {"x": torch.zeros(count)}
        turns = {size: len(Batches(rows, size, False))
                 for size in range(1, count + 1)}
        small = max(size for size, turn in turns.items() if turn > FULL_TURNS)
        advice = crowd_advice(composition, {"train": rows})
        assert f"data.batch_size を {small} 以下に" in advice, count
        note = way_note(composition, plan, count)
        large = int(re.search(r"batch_size を (\d+) 以上に", note)[1])
        assert all(turns[size] <= FULL_TURNS
                   for size in range(large, count + 1)), count


def test_values_without_models_use_all_rows() -> None:
    """
    モデルの無い課題では, 正確に解けるように全ての件を一度に渡すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {"unknowns": {"U": {"shape": [COUNT, 3]},
                               "V": {"shape": [COUNT, 3]}},
                  "terms": {"差": {"formula": "mse(U @ transpose(V), 表)"}}}
    composition = Composition(definition)
    joint = joint_of(composition, None, 0)
    pair_rows(composition, joint, {"train": ROWS}, SIZE)
    assert composition.paired == ["U", "V"] and composition.followed == ()

    # 行を選べる値を調べるときも, V の行は選ばない
    batches = Batches(ROWS, SIZE, False)
    assert paired_names(composition, joint, batches) == ["U", "V"]
    choose_rows(composition, joint, batches)
    assert composition.followed == ("U",)


@pytest.mark.parametrize(("optimizer", "rate", "raised"), [
    # 1 エポックに 5 回更新するので 20 倍. 上限は 0.3
    ("Adam", 1e-3, 0.02), ("AdamW", 0.1, 0.3), ("RMSprop", 0.5, 0.5),
    # SGD は, 1 回に渡す件数が少ないほど 1 件の勾配が大きいので変えない
    ("SGD", 1e-2, 1e-2)
])
def test_only_rows_learn_faster(
    tmp_path: Path, optimizer: str, rate: float, raised: float
) -> None:
    """
    小分けに渡す値の学習率だけを上げて, そのことを学習の始めと結果に書くことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    optimizer: str
        optimizer の名前
    rate: float
        config の学習率
    raised: float
        小分けに渡す値の学習率

    Returns
    ----------
    None
    """
    composer, run_dir = learn_codes(tmp_path, epochs=1, rate=rate,
                                    optimizer=optimizer)
    assert composer.composition.followed == ("z",)
    rates = {id(param): group["lr"] for group
             in composer.optimizer.param_groups for param in group["params"]}
    codes = composer.model.unknowns.scaled["z"]
    assert rates.pop(id(codes)) == pytest.approx(raised)
    assert len(rates) == 4 and set(rates.values()) == {rate}

    log = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "z は、学習用の件と 1 つずつ対応します。全ての件を一度に渡す" in log
    assert "小分けに渡し、渡した件の行だけを選んで計算します。" in log
    told = f"学習率を config の {rate:g} から {raised:g} に上げて学習しました"
    found = evaluation(run_dir, "measures")["description"]
    if raised == rate:
        assert "z の学習率は、config のままです。" in log
        assert "学習率" not in found
        return
    assert told in found
    assert told in evaluation(run_dir, "terms")["description"]
    assert not any("学習率" in item["caption"]
                   for item in load_samples(run_dir))
    assert (
        f"config の {rate:g} の 20 倍の {raised:g} に上げます" in log
        or f"config の {rate:g} から、上限の {raised:g} に上げます" in log
    )
    assert "data.batch_size を 10 以上に" in log


def test_updates_are_counted_after_gathering(tmp_path: Path) -> None:
    """
    勾配を何回か貯めてから更新する学習では, 更新の回数から学習率を決めることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn_codes(tmp_path, epochs=2, rate=1e-3,
                              accumulate_grad_batches=2)
    assert composer.global_step == 2 * 3
    assert composer.plan == {"names": ["z"], "updates": 3, "rate": 1e-3,
                             "raised": pytest.approx(0.012)}


def test_rates_fall_together(tmp_path: Path) -> None:
    """
    学習率を下げる設定では, 小分けに渡す値の学習率も同じ割合で下がることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn_codes(tmp_path, epochs=4, rate=1e-3, settle=True)
    rates = [group["lr"] for group in composer.optimizer.param_groups]
    assert rates == pytest.approx([0, 0], abs=1e-9)
    assert [group["initial_lr"] for group
            in composer.optimizer.param_groups] == pytest.approx([1e-3, 0.02])


@pytest.mark.parametrize(("optimizer", "coasts"), [
    ("Adam", True), ("SGD", False)
])
def test_rows_that_are_not_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer: str,
    coasts: bool
) -> None:
    """
    渡していない件の値の動き方を確かめる関数

    まだ 1 度も渡していない件の値は動かない. 前に渡した件の値は, Adam では前の勢
    いの分だけ動き, SGD では動かない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        更新の前後の値を残すために使う
    optimizer: str
        optimizer の名前
    coasts: bool
        前に渡した件の値が動くか

    Returns
    ----------
    None
    """
    # 更新ごとの, 渡した件の番号と, 更新の前と後の値
    passed, codes = [], []
    step, finish = Composer.step, Composer.after_update

    def kept(self: Composer) -> None:
        codes.append(self.model.unknowns.scaled["z"].detach().clone())

    def stepped(self: Composer, batch: dict, phase: str) -> dict:
        if phase == "train":
            passed.append(batch.index.tolist())
            if not codes:
                kept(self)
        return step(self, batch, phase)

    def updated(self: Composer) -> None:
        finish(self)
        kept(self)

    monkeypatch.setattr(Composer, "step", stepped)
    monkeypatch.setattr(Composer, "after_update", updated)
    learn_codes(tmp_path, epochs=1, rate=1e-2, optimizer=optimizer)
    assert len(passed) == 5 and len(codes) == 6
    seen: set = set()
    for index, before, after in zip(passed, codes, codes[1:]):
        moved = {*(before != after).any(dim=1).nonzero()[:, 0].tolist()}
        now = {*index}
        assert moved == (now | seen if coasts else now)
        seen |= now


def test_resume_gives_same_codes(tmp_path: Path) -> None:
    """
    小分けに渡す課題を途中から再開しても, 通しで学習した場合と同じ値になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    whole, _ = learn_codes(tmp_path / "whole", epochs=6, rate=1e-3)
    _, half = learn_codes(tmp_path / "half", epochs=3, rate=1e-3)
    path = str(half / "last.pt")
    again, _ = learn_codes(tmp_path / "again", epochs=6, rate=1e-3,
                           resume_from=path)
    state = again.model.state_dict()
    for name, value in whole.model.state_dict().items():
        assert torch.equal(state[name], value), name

    # config の学習率を変えても, 再開元の学習率で続ける. そのことを伝える
    with pytest.warns(UserWarning, match="z は再開元の 0.02、モデルは再開元の "
                                         "0.001 から続けます"):
        changed, _ = learn_codes(tmp_path / "changed", epochs=4, rate=2e-3,
                                 resume_from=path)
    rates = [group["lr"] for group in changed.optimizer.param_groups]
    assert rates == pytest.approx([1e-3, 0.02])


@pytest.mark.parametrize(("first", "second", "words"), [
    # 小分けから全件へ, 全件から小分けへ, 1 エポックの更新の回数が違う小分けへ
    (SIZE, COUNT, ["再開元は z を小分けに渡す", "今回は学習用の全ての件を一度に"]),
    (COUNT, SIZE, ["再開元は学習用の全ての件を一度に", "今回は z を小分けに渡す"]),
    (SIZE, 5, ["再開元は 5 回、今回は 8 回"])
])
def test_resume_stops_when_rates_differ(
    tmp_path: Path, first: int, second: int, words: list[str]
) -> None:
    """
    値の学習率が再開元と違う課題では, 続きを学習せずに理由を伝えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    first: int
        再開元で 1 回に渡した件数
    second: int
        今回 1 回に渡す件数
    words: list[str]
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    _, half = learn_codes(tmp_path / "half", batch_size=first, epochs=2)
    with pytest.raises(ValueError, match="続きから学習できません") as told:
        learn_codes(tmp_path / "again", batch_size=second, epochs=4,
                    resume_from=str(half / "last.pt"))
    assert all(word in str(told.value) for word in words), told.value
    assert "data.batch_size と" in str(told.value)


def test_resume_from_before_splitting(tmp_path: Path) -> None:
    """
    小分けに渡せなかった頃の途中の状態から, 小分けに渡す課題の続きを学習しないこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, half = learn_codes(tmp_path / "half", batch_size=COUNT, epochs=2)
    path = half / "last.pt"
    state = load_checkpoint(str(path), torch.device("cpu"))
    del state["extra"]["rows"]
    torch.save(state, path)

    # 全ての件を一度に渡す課題は, 今までどおり続けられる
    learn_codes(tmp_path / "again", batch_size=COUNT, epochs=3,
                resume_from=str(path))
    with pytest.raises(ValueError, match="始めから学習してください") as told:
        learn_codes(tmp_path / "small", epochs=4, resume_from=str(path))
    assert "data.batch_size と" not in str(told.value)


def test_codes_match_their_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 回に渡す枚数より多くの潜在変数をモデルに渡さずに学び, どの行も同じ番号の画
    像に対応することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モデルに渡した件数を数えるために使う

    Returns
    ----------
    None
    """
    passed, forward = [], Drawer.forward

    def counted(self: Drawer, codes: torch.Tensor) -> torch.Tensor:
        passed.append(len(codes))
        return forward(self, codes)

    monkeypatch.setattr(Drawer, "forward", counted)
    count = 5 * SIZE + 4
    composer, run_dir = learn_codes(tmp_path, count, definition={
        **coded(count), "uses": {"戻した画像": {"formula": "G(z)"}}
    }, epochs=300, rate=3e-3, settle=True)
    assert composer.composition.followed == ("z",)
    assert max(passed) <= SIZE

    # 測った値は, 全ての画像を一度に計算した値と同じ. 行がずれていれば 1 に近い
    images = images_of(count)["image"]
    joint = composer.model.cpu().eval()
    with torch.no_grad():
        made = joint.callables["G"](joint.unknowns.actual()["z"])
    spread = ((images - images.mean(dim=0)) ** 2).mean()
    ratio = float(((made - images) ** 2).mean() / spread)
    found = evaluation(run_dir, "measures")["rows"][0]["平均の画像との比"]
    assert ratio == pytest.approx(found, rel=1e-3) and ratio < 0.2
    assert torch.tensor(solution(run_dir)["z"]).shape == (count, 4)


def test_crowded_batch_keeps_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    小分けに渡していてもメモリが足りないときは, 全ての件を一度に渡したとは伝えな
    いことを確かめる関数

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

    monkeypatch.setattr(Composer, "fit", crowded)
    with pytest.raises(RuntimeError, match="^MPS backend"):
        learn_codes(tmp_path)


def test_answers_have_every_row(tmp_path: Path) -> None:
    """
    小分けに渡しても, 求めた値から決まる値とモデルの出力の表に, 全ての件の行を残す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count = 250
    values = {name: torch.rand(count, *shape, generator=RANDOM)
              for name, shape in (("x", (4,)), ("y", ()))}
    names = [f"{number} 番の店" for number in range(count)]
    with pytest.warns(UserWarning, match="も学習用の件で測りました"):
        composer, run_dir = learn(tmp_path, {
            "models": {"G": {}},
            "unknowns": {"w": {"shape": [count], "rows": names}},
            "terms": {"差": {"formula": "mean((w * G(x)[:, 0] - y)^2)"}},
            "uses": {"割合": {"formula": "w"},
                     "割合の 2 倍": {"formula": "2 * w"},
                     "出力": {"formula": "w * G(x)[:, 0]"},
                     "割合の合計": {"formula": "sum(w)"},
                     "一番大きい出力": {"formula": "max(w * G(x)[:, 0])"}}
        }, {"G": nn.Linear(4, 1)}, tensors={
            "train": values, "valid": values,
            "test": {name: value[:40] for name, value in values.items()}
        }, batch_size=32, epochs=3)
    assert composer.composition.followed == ("w",)
    joint = composer.model.cpu()
    shares = joint.unknowns.actual()["w"].detach()
    with torch.no_grad():
        outputs = shares * joint.callables["G"](values["x"])[:, 0]
    tables = {
        item["title"]: [
            line.split(",") for line in (run_dir / "samples" / item["file"])
            .read_text(encoding="utf-8-sig").splitlines()
        ] for item in load_samples(run_dir)
    }
    for title, wanted in {
        "割合": shares, "割合の 2 倍": 2 * shares, "出力": outputs,
        "割合の合計": shares.sum()[None], "一番大きい出力": outputs.max()[None]
    }.items():
        found = [float(row[-1]) for row in tables[title][1:]]
        assert found == pytest.approx(wanted.tolist(), rel=1e-3), title
    assert tables["割合"][0] == ["件", "名前", "割合"]
    assert [row[1] for row in tables["割合"][1:]] == names


def test_rates_do_not_depend_on_units(tmp_path: Path) -> None:
    """
    範囲を書かない値の大きさを学習の前にそろえた課題で, 上げた学習率が二重に掛か
    らず, 求める値の単位を 1,000 倍にしても同じ答えに届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count = 640
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(count, 4, generator=generator)
    shares = 0.5 + torch.rand(count, 1, generator=generator)
    values = {"x": inputs, "y": shares * torch.sin(inputs)}
    sizes, found = [], []
    for unit in (1.0, 1000.0):
        torch.manual_seed(0)
        composer, run_dir = learn(tmp_path / str(unit), {
            "unknowns": {"w": {"shape": [count, 1]}}, "models": {"G": {}},
            "terms": {
                "差": {"formula": f"mean((w * G(x) / {unit} - y)^2)"},
                "平均": {"formula": f"mean(w / {unit}) == "
                                    f"{float(shares.mean()):.4f}"}
            }
        }, {"G": nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 4)
        )}, tensors={"train": values, "test": values}, batch_size=64,
            epochs=200, rate=1e-3, settle=True)
        assert composer.composition.followed == ("w",)
        assert composer.composition.apart == {"平均"}
        assert composer.plan["raised"] == pytest.approx(1e-3 * 4 * 10)
        sizes.append(float(composer.model.unknowns.sizes))
        found.append(torch.tensor(solution(run_dir)["w"]) / unit)
        rows = evaluation(run_dir, "terms")["rows"]
        assert rows[1]["name"] == "平均" and rows[1]["worst"] < 0.01

    # 大きさは 10 倍ずつ変えて選ぶので, 1 つ上の大きさになることがある
    assert sizes[0] == 1 and sizes[1] in (1000, 10000)
    for item in found:
        assert (item - shares).abs().mean() < 0.1


def test_points_are_drawn_beside_rows(tmp_path: Path) -> None:
    """
    範囲から引く点も使う課題で, 小分けに渡した件の行と点がそろったまま学ぶことを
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
        "unknowns": CODES, "models": {"G": {}, "H": {}},
        "places": {"u": [0, 1]}, "points": 32,
        "terms": {"差": {"formula": "mse(G(z), x)"},
                  "点": {"formula": "mean((H(u) - mean(z^2) * u)^2)"}}
    }
    torch.manual_seed(0)
    networks = {"G": nn.Linear(4, 5), "H": nn.Linear(1, 1)}
    tensors = {"train": ROWS, "test": ROWS}
    # 学習の設定を一部だけ書いた config でも, 学習の前に確かめられる
    assert definition_errors(definition, networks, tensors, cfg={
        "data": {"batch_size": SIZE}
    }) == []
    with pytest.warns(UserWarning, match="も学習用の件で測りました"):
        composer, run_dir = learn(
            tmp_path, definition, networks, tensors={
                "train": ROWS, "test": {**ROWS, "x": ROWS["x"] + 1}
            }, batch_size=SIZE, epochs=200, rate=5e-3, settle=True
        )
    assert composer.composition.followed == ("z",)
    assert composer.composition.apart == {"点"}
    for row in evaluation(run_dir, "terms")["rows"]:
        assert row["value"] < 0.25 * row["value_baseline"], row
