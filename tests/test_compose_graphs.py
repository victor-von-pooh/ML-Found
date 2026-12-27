# 頂点と辺のデータを, 番号ごとの合計, 最小, 最大の式で学習するテスト
import math
from pathlib import Path
from typing import Optional

import pytest
from test_compose import Net, evaluation, learn
import torch
from torch import nn

from ml_found.compose import Composition, definition_errors
from ml_found.compose.composer import totals_of
from ml_found.compose.definition import joint_of, loaders_of
from ml_found.compose.parts import Batches, batch_count

# 網の 1 つの頂点から, ほかの頂点までの最短の道のりを求める手順. 毎回, つな
# がる頂点の道のりに道の長さを足し, 最も短いものを選ぶ. モデル hop が, 道のり
# と道の長さから「その道を通ったときの道のり」を学ぶ
FAR = "10 * (1 - 出発点)"
ROADS = {
    "models": {"hop": {}},
    "loops": {
        "本当の手順": {"steps": 5, "state": {"t": {
            "start": FAR, "next": "min(t, min_at(t[src] + 道, dst, t))"
        }}},
        "本当の手順を最後まで": {"steps": 30, "state": {"a": {
            "start": FAR, "next": "min(a, min_at(a[src] + 道, dst, a))"
        }}},
        "モデルだけの手順": {"steps": 30, "state": {"m": {
            "start": FAR,
            "next": "stop(min(m, min_at(hop(stack(m[src], 道, dim=1))"
                    "[:, 0], dst, m)))"
        }}}
    },
    "values": {"前": "reshape(t[:-1][:, src], -1)",
               "長さ": "reshape(道 + 0 * t[:-1][:, src], -1)"},
    "terms": {"1 歩": {
        "formula": "mse(hop(stack(前, 長さ, dim=1))[:, 0], 前 + 長さ)"
    }},
    "measures": {
        "手順のずれ": {"formula": "max(abs(a[-1] - 答え))"},
        "学んだ手順のずれ": {"formula": "mae(m[-1], 答え)"}
    }
}

# 網を何枚ずつに分けて測っても, 値が変わらない式. 網は 7 枚で, 所属は頂点が
# どの網のものか, 大きさは網ごとの頂点の数, 両端は src と dst を並べた表
WHOLES = [
    # 1 回ごとに番号で選び, まとめる部分
    "sum(sum_at(道, dst, 答え)^2)", "max(sum_at(道, dst, 答え))",
    "std(答え[src] + 道 - 答え[dst])", "std(sum_at(1, dst, 答え))",
    "std(min_at(答え[src] + 道, dst, 答え) - 答え)", "std(m[-1])",
    "std(t[:, src])", "std(sum_at(t[:, src], dst, 答え, dim=1))",
    "std(答え[両端[:, 0]] - 答え[両端[:, 1]])", "std(passing(答え, src, dst))",
    "std(sum_at(道, stack(src, dst, dim=1)[:, 1], 答え))",
    "std(sum_at(答え, 所属, 大きさ) / 大きさ)",
    "std(答え - max_at(答え, 所属, 大きさ)[所属])",
    "std(d(sum_at(答え[src]^2 * 道, dst, 答え), 答え))",
    # 全件の値を番号で選び, まとめる部分. 番号は, 全ての網をつなげた後の位置
    # を指す
    "std((答え - mean(答え))[src] * 道)", "std(答え[stack(src, dst)])",
    "sum(sum_at(道 - mean(道), dst, 答え)^2)", "sum(src < dst)", "max(src)",
    "sum(sum_at(道, dst, sum(大きさ))^2)", "std(roll(src, 1))",
    "mean(道[0 * src])", "std(答え[src - 1 + 1])",
    "std(答え[stack(src, 1 + 0 * src, dim=1)])",
    "std(passing(答え - mean(答え), src, dst))",
    "std(d(sum(sum_at(答え[src]^2 * 道, dst, 答え)), 答え))",
    # 網に依らない, 道の長さの区切りごとの合計
    "sum(sum_at(道, int(10 * 道), 20)^2)"
]


class Passing(nn.Module):
    # つながる頂点の値を集めて, 頂点ごとの値を返すモデル
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Passing, self).__init__()

        # 層の定義
        self.layer = nn.Linear(2, 1)

    def forward(
        self, value: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        """
        頂点ごとの値を計算する関数

        Parameters
        ----------
        value: torch.Tensor
            頂点ごとの値
        src: torch.Tensor
            辺の始まりの頂点の番号
        dst: torch.Tensor
            辺の終わりの頂点の番号

        Returns
        ----------
        output: torch.Tensor
            頂点ごとの値
        """
        total = torch.zeros_like(value).index_add(0, dst, value[src])
        output = self.layer(torch.stack([value, total], 1))

        return output


class Rows:
    # 件ごとに行の数が違う値をつなげて持ち, 選んだ件だけをつなげて返す入れ物.
    # 番号の並びでだけ選べる
    def __init__(self, values: list, targets: Optional[list] = None):
        # 件ごとの値と, 値が番号のときに指す先の, 件ごとの行の数を保存
        self.values = values
        self.targets = targets

    def __len__(self) -> int:
        """
        件数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            件数
        """
        count = len(self.values)

        return count

    def __getitem__(self, index: torch.Tensor) -> torch.Tensor:
        """
        選んだ件の値をつなげて返す関数

        Parameters
        ----------
        index: torch.Tensor
            件の番号

        Returns
        ----------
        chosen: torch.Tensor
            つなげた値. 番号は, つなげた後の位置を指すようにずらす
        """
        chosen, passed = [], 0
        for number in index.tolist():
            chosen.append(self.values[number] + passed)
            passed += self.targets[number] if self.targets else 0
        joined = torch.cat(chosen)

        return joined


def networks_of_roads(count: int, low: int, high: int, seed: int) -> dict:
    """
    頂点の数の違う道の網と, 0 番の頂点からの最短の道のりを作る関数

    Parameters
    ----------
    count: int
        網の数
    low: int
        頂点の数の下限
    high: int
        頂点の数の上限
    seed: int
        乱数の種

    Returns
    ----------
    tensors: dict
        名前から, 網を 1 件とする入れ物
    """
    generator = torch.Generator().manual_seed(seed)
    columns: dict = {name: [] for name in ("出発点", "答え", "src", "dst",
                                           "道")}
    sizes = torch.randint(low, high + 1, (count,), generator=generator)
    for size in sizes.tolist():
        # 一列につないだ道と, 無作為に足した道. どちらの向きにも通れる
        extra = torch.randint(size, (2, size), generator=generator)
        ends = torch.cat([torch.stack([torch.arange(size - 1),
                                       torch.arange(1, size)]), extra], 1)
        ends = ends[:, ends[0] != ends[1]]
        length = 0.2 + torch.rand(ends.shape[1], generator=generator)

        # 全ての頂点の組の道のりを, 途中の頂点を 1 つずつ増やして求める
        table = torch.full((size, size), math.inf).fill_diagonal_(0)
        for first, second, road in zip(*ends.tolist(), length.tolist()):
            table[first, second] = min(float(table[first, second]), road)
            table[second, first] = table[first, second]
        for middle in range(size):
            table = torch.minimum(
                table, table[:, middle, None] + table[None, middle]
            )
        columns["出発点"].append((torch.arange(size) == 0).float())
        columns["答え"].append(table[0])
        columns["src"].append(torch.cat([ends[0], ends[1]]))
        columns["dst"].append(torch.cat([ends[1], ends[0]]))
        columns["道"].append(torch.cat([length, length]))
    tensors = {
        name: Rows(values, sizes.tolist() if name in ("src", "dst") else None)
        for name, values in columns.items()
    }

    return tensors


def tube(around: int, along: int) -> dict:
    """
    半径 1, 高さ 1 の筒の形の網の目を作る関数

    Parameters
    ----------
    around: int
        一周の頂点の数
    along: int
        高さの向きの頂点の数

    Returns
    ----------
    given: dict
        place (頂点の場所), face (三角形ごとの 3 つの頂点の番号), edge (上と
        下の縁の頂点なら 1)
    """
    turn = 2 * math.pi * torch.arange(around) / around
    height = torch.linspace(0, 1, along)
    place = torch.stack([
        turn.cos()[:, None].expand(around, along),
        turn.sin()[:, None].expand(around, along),
        height.expand(around, along)
    ], -1).reshape(-1, 3)
    number = torch.arange(around * along).reshape(around, along)
    corners = [number[:, :-1], number.roll(-1, 0)[:, :-1],
               number[:, 1:], number.roll(-1, 0)[:, 1:]]
    first, side, up, across = (item.reshape(-1) for item in corners)
    face = torch.cat([torch.stack([first, side, up], 1),
                      torch.stack([side, across, up], 1)])
    edge = ((place[:, 2] == 0) | (place[:, 2] == 1)).float()[:, None]
    given = {"place": place, "face": face, "edge": edge}

    return given


def test_roads_learned_on_small_networks_hold_on_large_ones(
    tmp_path: Path
) -> None:
    """
    小さな網で学んだ最短の道の手順が, 学習より大きい網でも正しいことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    tensors = {"train": networks_of_roads(200, 5, 10, 0),
               "valid": networks_of_roads(20, 5, 10, 1),
               "test": networks_of_roads(10, 30, 50, 2)}
    _, run_dir = learn(tmp_path, ROADS, {"hop": Net(2, 1)}, None, tensors,
                       epochs=120, rate=2e-2, settle=True)
    found = evaluation(run_dir, "measures")["rows"][0]
    assert found["手順のずれ"] < 1e-4
    assert found["学んだ手順のずれ"] < 0.1
    assert found["学んだ手順のずれ_baseline"] > 1


def test_mesh_reaches_smallest_area(tmp_path: Path) -> None:
    """
    縁を止めた筒の形の膜が, 面積の最も小さい形になることを確かめる関数

    答えは, 縁の間に張った石けんの膜の形 (懸垂面) の面積 5.99179. 網の目は
    内側に折れた平らな面なので, 少し小さくなる. 筒のままなら 6.283

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    given = tube(32, 13)
    definition = {
        "unknowns": {"w": {"shape": [32 * 13, 3], "low": -0.5, "high": 0.5,
                           "start": 0}},
        "values": {
            "v": "place + (1 - edge) * w",
            "normal": "cross(v[face[:, 1]] - v[face[:, 0]], "
                      "v[face[:, 2]] - v[face[:, 0]]) / 2",
            # 三角形の面積を, 頂点に 1/3 ずつ分ける
            "share": "sum_at(stack(norm(normal, dim=1), norm(normal, dim=1), "
                     "norm(normal, dim=1), dim=1), face, v) / 3"
        },
        "terms": {"面積": {"formula": "sum(norm(normal, dim=1))"}},
        "measures": {"面積の合計": {"formula": "sum(share)"}},
        "steps": 100
    }
    _, run_dir = learn(tmp_path, definition, None, given, epochs=20,
                       rate=2e-2, settle=True)
    area = evaluation(run_dir, "measures")["rows"][0]["面積の合計"]
    assert 0.997 * 5.99179 < area < 5.99179


def test_two_groups_cut_most_links(tmp_path: Path) -> None:
    """
    つながりの表を日ごとに渡し, 組をまたぐつながりが全ての日の合計で最も多く
    なる 2 組への分け方を, 試しながら探せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    generator = torch.Generator().manual_seed(0)
    links = [torch.randint(10, (2, count), generator=generator)
             for count in (12, 9, 15)]
    days = {name: Rows([pair[place] for pair in links])
            for place, name in enumerate(("src", "dst"))}

    # 全ての分け方を試したときの, またぐつながりの数の最大
    sides = (torch.arange(2 ** 10)[:, None] >> torch.arange(10)) % 2
    first, second = torch.cat(links, 1)
    best = int((sides[:, first] != sides[:, second]).sum(1).max())
    crossed = "sum(abs(side[src] - side[dst]))"
    _, run_dir = learn(tmp_path, {
        "unknowns": {"side": {"shape": [10], "binary": True}},
        "terms": {"組分け": {"formula": f"-{crossed}"}},
        "measures": {"またぐ数": {"formula": crossed}}, "steps": 50
    }, tensors={"train": days, "valid": days}, epochs=5)
    found = evaluation(run_dir, "measures")["rows"][0]
    assert found["またぐ数"] == best


@pytest.mark.parametrize(("change", "part"), [
    ({}, None),
    ({"dst": torch.tensor([1, 2, 3])},
     r"sum_at の番号が、0 から 2 の範囲にありません (範囲の外は 1 個で、"
     r"始めは 3、番号の並びの位置 [2] (0 から数える) にあります)"),
    ({"src": torch.tensor([0, 1, 7])},
     "[ ] の中の番号に当たる値がありません (番号 7、選ぶ並びの長さ 3)。"),
])
def test_wrong_numbers_are_told_before_training(
    change: dict, part: Optional[str]
) -> None:
    """
    頂点の番号が範囲の外を指すときに, どの番号かを学習の前に伝えることを
    確かめる関数

    Parameters
    ----------
    change: dict
        替える番号
    part: Optional[str]
        伝える文の一部 (正しい番号では None)

    Returns
    ----------
    None
    """
    given = {"src": torch.tensor([0, 1, 2]), "dst": torch.tensor([1, 2, 0]),
             **change}
    errors = definition_errors({
        "unknowns": {"a": {"shape": [3]}},
        "terms": {"つりあい": {"formula": "sum_at(a[src], dst, a) = 1"}}
    }, given=given)
    assert (errors == []) if part is None else any(
        part in message for message in errors
    ), errors


def test_items_are_networks_not_nodes() -> None:
    """
    頂点の数が違う網を渡しても, 件数を網の数で数え, 番号が選んだ網の中を指す
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = networks_of_roads(7, 5, 10, 0)
    batches = Batches(tensors, 3, False)
    counts = []
    for batch in [*batches, *batches.samples()]:
        batch = batch.to(torch.device("cpu"))
        counts.append(batch_count(batch))
        assert len(batch["src"]) == len(batch["道"])
        assert len(batch["答え"]) == int(batch["src"].max()) + 1
    assert counts == [3, 3, 1, 3, 1]


def test_only_first_items_are_read_to_find_numbers() -> None:
    """
    辺の両端のような番号の入れ物だけを見分け, そのために読むのは始めの件だけ
    であることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    links, seen = torch.tensor([0, 1]), []

    class Pictures(Rows):
        # 読んだ件の番号を記録する, 整数の画像の入れ物
        def __getitem__(self, index: torch.Tensor) -> torch.Tensor:
            seen.extend(index.tolist())
            return super().__getitem__(index)

    batches = Batches({
        "絵": Pictures([torch.full((1, 2, 2), 7)] * 500),
        "src": Rows([links] * 500, [2] * 500),
        "分類": torch.arange(500) % 3
    }, 10, False)
    assert list(batches.numbered) == ["src"]
    assert max(seen) < 64


def test_measures_do_not_depend_on_how_networks_are_divided() -> None:
    """
    網を何枚ずつに分けて渡しても, 測る式の値が, 全ての網を 1 度に渡したときと
    同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = networks_of_roads(7, 5, 10, 0)
    sizes = [len(value) for value in tensors["答え"].values]
    tensors["大きさ"] = torch.tensor(sizes)
    tensors["所属"] = Rows([torch.zeros(size, dtype=torch.long)
                            for size in sizes], [1] * len(sizes))
    tensors["両端"] = Rows([torch.stack(pair, 1) for pair in zip(
        tensors["src"].values, tensors["dst"].values
    )], sizes)
    definition = {**ROADS, "models": {"hop": {}, "passing": {}}, "measures": {
        formula: {"formula": formula} for formula in WHOLES
    }}
    torch.manual_seed(0)
    networks = {"hop": Net(2, 1), "passing": Passing()}
    found = []
    for size in (7, 1, 3):
        composition = Composition(definition)
        joint = joint_of(composition, networks, 0)
        loader = loaders_of(composition, {"test": tensors}, size)["test"]
        found.append(totals_of(composition, joint, loader, "test",
                               torch.device("cpu"))["values"])
    for formula in WHOLES:
        for parted in found[1:]:
            assert parted[formula] == pytest.approx(
                found[0][formula], rel=1e-4
            ), formula

    # モデルの計算を含む部分は, 全ての網をつなげずに 1 回ごとに計算する
    parts = composition.divisions["std(passing(答え, src, dst))"].parts
    assert list(parts) == ["passing(答え, src, dst)"]


def with_twice(
    values: dict, models: dict, generator: Optional[torch.Generator]
) -> dict:
    """
    1 歩分の値に, 答えの 2 倍の値を足す関数

    Parameters
    ----------
    values: dict
        名前から 1 歩分の値
    models: dict
        名前からモデル
    generator: Optional[torch.Generator]
        乱数生成器

    Returns
    ----------
    made: dict
        値を足したもの
    """
    made = {**values, "倍": 2 * values["答え"]}

    return made


def test_numbers_of_networks_survive_remaking() -> None:
    """
    1 歩分の値を作り替える関数を渡しても, 網を何枚ずつに分けたときも測る式の値
    が同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tensors = networks_of_roads(7, 5, 10, 0)
    formulas = ["std((倍 - mean(倍))[src] * 道)", "sum(sum_at(道, dst, 倍)^2)",
                "max(src)"]
    definition = {**ROADS, "measures": {
        formula: {"formula": formula} for formula in formulas
    }}
    torch.manual_seed(0)
    networks, found = {"hop": Net(2, 1)}, []
    for size in (7, 1, 3):
        composition = Composition(definition, remake=with_twice)
        joint = joint_of(composition, networks, 0)
        loader = loaders_of(composition, {"test": tensors}, size)["test"]
        found.append(totals_of(composition, joint, loader, "test",
                               torch.device("cpu"))["values"])
    for formula in formulas:
        for parted in found[1:]:
            assert parted[formula] == pytest.approx(
                found[0][formula], rel=1e-4
            ), formula


def test_one_network_in_splits_is_told() -> None:
    """
    1 枚の網の頂点と辺を分割のデータに渡したときに, 渡し方を伝えることを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    one = {"x": torch.rand(5), "src": torch.tensor([0, 1, 2]),
           "dst": torch.tensor([1, 2, 3])}
    errors = definition_errors({
        "unknowns": {"a": {"shape": [1]}},
        "terms": {"差": {"formula": "mean((sum_at(a * x[src], dst, x) - x)^2)"}}
    }, None, {"train": one, "valid": one})
    assert "x は 5 件、src は 3 件" in errors[0]
    assert "毎回渡すデータ (given) にしてください" in errors[0]
