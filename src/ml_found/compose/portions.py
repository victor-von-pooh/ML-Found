# 点や件を何回に分けて計算するかを, 途中の値の大きさから決める部分. 座標や乱数から
# 画像や立体を作り, そこから数を 1 つ答える式では, 答えの大きさを見ても, 途中で使う
# メモリは分からない
import math
from typing import Any, NamedTuple, Optional

import torch
from torch.overrides import TorchFunctionMode

# 1 回の計算で一度に持つ, 途中の値の数の上限. 単精度の数で 512 MB になる. 128 x 128
# 点を一度に計算する数だけの場では, 1 層の幅が 2,048 までは分けない
HELD = 2 ** 27

# 途中の値を残さない計算で, 同じ大きさの値を一度にいくつ持つか (層が受け取る値, 返す
# 値, 計算の中で並べ直した値など)
COPIES = 4

# 1 つの図で計算する, 途中の値の数の上限. 64 x 64 の画像を作るモデルまでは 128 x 128
# 点のまま, 24 x 24 x 24 の立体を作るモデルは 64 x 64 点になり, 1 分ほどまでで終わる
WORKED = 2 ** 31

# 図の点の数を減らすときの, 軸 1 つの点の数の下限
LEAST_POINTS = 16

# CPU では, 受け取った値をカーネルの大きさの分だけ並べ直した表を作ってから計算する関数
UNFOLDED = ("conv3d", "conv_transpose3d")


class Load(NamedTuple):
    # 点を 1 つ増やすごとに増える, 途中の一番大きい値の数と, 一度に使う場所の大きさ
    # (値の数で数える)
    size: int
    room: int


class Weight(TorchFunctionMode):
    # 式を計算する間に作った値の大きさを, 関数を呼んだ順に残す部分
    def __init__(self):
        super(Weight, self).__init__()

        # 返した値の数と, 計算の間だけ使う場所, 微分のために残す場所の入れ物を用意
        self.sizes: list[int] = []
        self.spaces: list[int] = []
        self.kept: list[int] = []

        # pick で番号を引いたか. 分けて引くと, 一度に引いたときと違う番号になる
        self.picked = False

    def __torch_function__(
        self, func: Any, types: Any, args: tuple = (),
        kwargs: Optional[dict] = None
    ) -> Any:
        """
        PyTorch の関数を呼び, 返した値の大きさを残す関数

        Parameters
        ----------
        func: Any
            呼ぶ関数
        types: Any
            渡した値の型 (使わない)
        args: tuple = ()
            引数
        kwargs: Optional[dict] = None
            名前を付けた引数

        Returns
        ----------
        value: Any
            関数の値
        """
        value = func(*args, **(kwargs or {}))
        self.picked = self.picked or func is torch.multinomial
        made = value if isinstance(value, (tuple, list)) else [value]
        size = max((part.numel() for part in made
                    if isinstance(part, torch.Tensor)), default=0)
        unfolded = 0
        if getattr(func, "__name__", "") in UNFOLDED and len(args) > 1:
            unfolded = max(size, args[0].numel()) * math.prod(
                args[1].shape[2:]
            )
        # 微分する式では, 途中の値を全て残したまま計算する
        kept = torch.is_grad_enabled()
        self.sizes.append(size)
        self.spaces.append(unfolded + (0 if kept else COPIES * size))
        self.kept.append(size if kept else 0)

        return value

    def load(self) -> Load:
        """
        残した大きさを, 1 点ごとの大きさの上限にして返す関数

        1 点で計算した大きさには, 点の数に依らない表なども入るので, 1 点ごとに増え
        る大きさより小さくならない

        Parameters
        ----------
        None

        Returns
        ----------
        load: Load
            途中の一番大きい値の数と, 一度に使う場所の大きさ
        """
        load = Load(max(self.sizes, default=0) or 1,
                    sum(self.kept) + max(self.spaces, default=0) or 1)

        return load


def load_of(one: Weight, two: Weight) -> Load:
    """
    1 点と 2 点で計算した大きさの差から, 1 点ごとに増える大きさを返す関数

    点の数に依らない表や画像は, 点を分けても減らないので数えない

    Parameters
    ----------
    one: Weight
        1 点で計算した大きさ
    two: Weight
        2 点で計算した大きさ

    Returns
    ----------
    load: Load
        1 点ごとに増える大きさ (増えなければ 1)
    """
    sizes, spaces, kept = (
        [max(after - before, 0) for before, after in zip(first, second)]
        for first, second in ((one.sizes, two.sizes),
                              (one.spaces, two.spaces), (one.kept, two.kept))
    )
    load = Load(max(sizes, default=1) or 1,
                sum(kept) + max(spaces, default=1) or 1)

    return load


def points_of(load: Load, count: int, axes: int) -> int:
    """
    図の軸 1 つの点の数を, 計算が長くなりすぎないように決める関数

    Parameters
    ----------
    load: Load
        1 点ごとに増える大きさ
    count: int
        計算が軽いときの, 軸 1 つの点の数
    axes: int
        動かす座標の数

    Returns
    ----------
    count: int
        軸 1 つの点の数
    """
    while load.size * count ** axes > WORKED and count // 2 >= LEAST_POINTS:
        count //= 2

    return count
