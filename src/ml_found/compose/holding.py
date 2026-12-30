# 小さくする式と一緒に書いた守る条件のうち, モデル, 範囲の点, データを使うものの強
# さを決める部分. 破った量の 2 乗をそのまま足すだけでは, 小さくする式に負け, 大き
# く破ったまま止まる. 必要な強さは課題ごとに何万倍も違い, 強過ぎると小さくする式の
# 方が進まない. 弱い強さから始め, 学習しながら破った量を見て, 足りない条件だけを強
# くする
#
# 強さとは別に, 条件ごとの乗数も足す. 乗数が小さくする式の引く力と釣り合うので, そ
# こまで強くしなくても守れる. 値の数がいつも同じ条件 (全体の平均など) は要素ごと
# に, 範囲の点ごとの条件は座標の滑らかな関数として持つ
#
# 始めの値の違う組を同時に解く課題では, 組によって破り方が違うので, 強さと乗数を
# 組ごとに持つ. 組は 1 つ目の軸に並べる
import ast
from functools import partial
from itertools import chain, combinations_with_replacement, islice
import math
from statistics import median_low
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Union

import torch
from torch import nn

from ml_found.compose.balance import SAMPLES, fewer_points
from ml_found.compose.checks import untouched
from ml_found.compose.definition import (
    STAGES, Composition, learned_models
)
from ml_found.compose.parts import Batch, Joint, batch_count
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.compute import Formula, compute, tensor_of
from ml_modelcontrol.formula.syntax import DRAWS, FUNCTIONS

# 学習を通して強さを見直す回数と, 見直すまでに重ねる更新の回数の下限
ROUNDS = 50
LEAST_STEPS = 20

# 学習を通した更新の回数がこれより少なければ, 見直す回数が足りず, 弱い始めの強さの
# まま終わるので, 重み 1 のまま学習する
LEAST_TOTAL = 200

# 始めの強さ. 左と右の値と同じ大きさだけ破ったときの力が, 小さくする式の力のこの
# 割合になるようにする. 強いと, 始めから破れが小さく, どこまで守ればよいかの
# 目安 (一番大きく破った量) が小さくなり過ぎる
START = 0.01

# 重み 1 の罰と同じ強さ (破った量の 2 乗をそのまま足す). 測れないときの始めの強さ
# にも使う
PLAIN = 2.0

# 小さくする式の全てに LIGHT 以下の係数を書いた課題は, 弱い正則化を足した課題とみ
# なす. 左と右の値と同じ大きさだけ破ったときの重み 1 の罰の力が, どの条件でも小さく
# する式の力の ENOUGH 倍より大きければ, 値の大きさの 1/1000 も破らずに釣り合うの
# で, 強さを変えない. 弱い強さから始めると, 答えを決めている条件が後回しになり, か
# えって守れないまま終わる. 係数を書いていない課題では, 条件の値の単位が大きいだけ
# かもしれないので, 力だけでは決めない
LIGHT = 0.01
ENOUGH = 1000.0

# 中の値を何倍かすると, 結果も同じ倍率の, 決まった乗の倍になる関数と, その乗
SCALED = {
    "mean": 1, "sum": 1, "max": 1, "min": 1, "abs": 1, "relu": 1, "norm": 1,
    "std": 1, "var": 2, "sqrt": 0.5, "d": 1
}

# 守れたとみなす, 一番大きく破った量に対する割合. 足される値が小さくする式の FAR
# 倍より大きければ, まだ守れていないとみなす (始めだけ大きく破った課題では, 一番
# 大きく破った量が目安にならない)
MET = 0.02
FAR = 0.1

# 強くする倍率. 一番大きく破ったときの半分までも減っていない間は, 速く上げる
RAISES = (3.0, 2.0)

# 破ったことで足される値が, 小さくする式の動いた幅のこの割合より小さければ, それ
# 以上強くしない. 強くするほど, 小さくする式は進みにくくなる
SHARE = 0.02

# 破った量が, 条件に書いた決まった値 (上限, 目標, 件ごとの必要な量など) の大きさの
# この割合より大きければ, 上の目安に届いていなくても, まだ守れていないとみなして強
# くする. 強さが弱過ぎると, 大きく破っていても足される値は小さい. 決まった値が 0 の
# 条件と, 両方が学習で変わる条件では, 何と比べればよいかが決まらないので使わない
LARGE = 0.01

# 小さくする式の値が, 一番小さかったときより, 動いた幅のこの割合を超えて大きけれ
# ば, 条件と競い合っているとみなす. 競い合わない課題 (測った値に合わせながら, 物理
# の式も守るなど) では, 両方が同じ速さで縮む強さまでしか上げない. 強くし過ぎると,
# 測った値に合わせる方が進まない
PRICE = 0.02

# 前の見直しからこの割合より減っていれば, 今の強さのまま待つ
FALLING = 0.5

# 条件が引く力 (強さと破った量の積) が, 前に強くしたときのこの倍より大きければ,
# 強くした効き目がまだ出ていないので待つ. 待っても破った量がこの割合より減らなけ
# れば強くする
SETTLED = 1.3
STILL = 0.9

# 学習のこの割合を過ぎたら強くしない (残りで, 小さくする式を小さくする)
UNTIL = 0.6

# 強さの上限 (始めの強さの何倍か)
LIMIT = 1e6

# 始めの値の違う組ごとに, 始めの強さを測る組の数の上限. 残りの組は, 測った組の中
# 央値から始める
MEASURED_GROUPS = 16

# 座標の滑らかな関数を作るために足し合わせる余弦の数と, 係数が大きくなり過ぎない
# ようにする割合
WAVES = 32
RIDGE = 1e-3


class Waves(nn.Module):
    # 範囲の点から, 余弦の積の値を計算する部分. 係数を掛けて足すと, 座標の滑らか
    # な関数になる
    def __init__(self, places: Mapping[str, Mapping]):
        # 親クラスのコンストラクタを呼び出す
        super(Waves, self).__init__()

        # 座標の名前と, 列ごとの範囲の下端と幅を保存
        self.names = list(places)
        lows, wides = [], []
        for item in places.values():
            lows += [float(item["low"])] * int(item["size"])
            wides += [float(item["high"]) - float(item["low"])] * int(
                item["size"]
            )

        # 列ごとの山の数を並べる
        for name, values in (("low", lows), ("wide", wides),
                             ("turns", gentle_waves(len(lows)))):
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.float32),
                persistent=False
            )

    def forward(self, batch: Mapping) -> torch.Tensor:
        """
        点ごとの余弦の積を計算する関数

        Parameters
        ----------
        batch: Mapping
            1 回分の点とデータ

        Returns
        ----------
        waves: torch.Tensor
            (点の数, 余弦の数) の値
        """
        points = torch.cat([
            batch[name].detach().reshape(len(batch[name]), -1)
            for name in self.names
        ], 1).float()
        points = (points - self.low) / self.wide
        waves = torch.cos(math.pi * self.turns * points[:, None]).prod(-1)

        return waves


class Hold(nn.Module):
    # 守る条件 1 つを, 強さと乗数を見直しながら守らせる部分
    def __init__(
        self, gap: torch.Tensor, relation: str,
        strength: Union[float, list[float]], single: bool,
        waves: Optional[Waves] = None,
        pace: Union[float, list[float]] = math.inf, size: float = math.inf
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Hold, self).__init__()

        # 比べる記号, 値の数がいつも同じか, 座標の関数を作る部分を保存
        self.relation = relation
        self.single = single
        self.waves = waves

        # 強さ, 強さの上限, 小さくする式の動いた幅で割ると同じ速さで縮む強さにな
        # る値, 条件に書いた決まった値の大きさ, 学習を通して一番大きく破った量,
        # 前の見直しで破った量, 前に強くしたときの力, 前の見直しで強くしたかを
        # 定義 (再開できるように一緒に保存する). 始めの値の違う組を同時に解くと
        # きは, 強さを組ごとに渡し, どれも組ごとに持つ
        begin = torch.tensor(strength, dtype=torch.float64)
        rows = self.rows = list(begin.shape)
        self.register_buffer("strength", begin.float())
        self.register_buffer("limit", (begin * LIMIT).float())
        self.register_buffer("pace", torch.zeros(rows) + torch.tensor(pace))
        self.register_buffer("size", torch.tensor(float(size)))
        self.register_buffer("most", torch.zeros(rows))
        self.register_buffer("last", torch.full(rows, math.inf))
        self.register_buffer("push", torch.zeros(rows))
        self.register_buffer("raised", torch.zeros(rows, dtype=torch.bool))

        # 見直すまでに計算した, 破った量の 2 乗の平均の合計と, 計算した回数
        self.register_buffer("squares", torch.zeros(rows))
        self.register_buffer("count", torch.tensor(0.0))

        # 乗数 (要素ごとの値か, 余弦の係数) と, 見直すまでの合計を定義
        if single:
            shape = [*rows, *gap.shape]
        else:
            shape = [*rows, WAVES, 0 if waves is None else gap[0].numel()]
        if single or waves is not None:
            self.register_buffer("value", gap.new_zeros(shape))
            self.register_buffer("total", gap.new_zeros(shape))
        if waves is not None:
            self.register_buffer("cross", torch.zeros(WAVES, WAVES))

    def forward(self, batch: Mapping, gap: torch.Tensor) -> torch.Tensor:
        """
        小さくする値を計算し, 破った量を記録する関数

        Parameters
        ----------
        batch: Mapping
            差を計算した 1 回分の点とデータ
        gap: torch.Tensor
            左と右の差 (0 以下なら満たす. == では 0 のときだけ満たす)

        Returns
        ----------
        value: torch.Tensor
            条件を守らせるために足す値
        """
        made = self.made(batch)
        self.record(gap.detach(), made)
        value = self.pressed(gap, made, self.multiplier(), self.strength)

        return value

    def made(self, batch: Mapping) -> Optional[torch.Tensor]:
        """
        乗数を座標の関数で持つ条件で, 点ごとの余弦の積を計算する関数

        Parameters
        ----------
        batch: Mapping
            1 回分の点とデータ

        Returns
        ----------
        made: Optional[torch.Tensor]
            (点の数, 余弦の数) の値 (座標の関数を持たない条件では None)
        """
        made = None if self.waves is None else (
            self.waves(batch).to(self.value.dtype)
        )

        return made

    def multiplier(self) -> torch.Tensor:
        """
        乗数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        value: torch.Tensor
            要素ごとの値か, 余弦の係数 (乗数を持たない条件では 0). 組を並べたと
            きは, 1 つ目の軸が組
        """
        held = self.single or self.waves is not None
        value = self.value if held else torch.zeros_like(self.strength)

        return value

    def pressed(
        self, gap: torch.Tensor, made: Optional[torch.Tensor],
        value: torch.Tensor, strength: torch.Tensor
    ) -> torch.Tensor:
        """
        渡した乗数と強さで, 小さくする値を計算する関数

        Parameters
        ----------
        gap: torch.Tensor
            左と右の差 (組を並べたときは, 1 組分)
        made: Optional[torch.Tensor]
            点ごとの余弦の積 (座標の関数で乗数を持つ条件だけ)
        value: torch.Tensor
            1 組分の乗数
        strength: torch.Tensor
            1 組分の強さ

        Returns
        ----------
        value: torch.Tensor
            条件を守らせるために足す値
        """
        pull = self.pull_at(made, value, gap)
        if self.relation == "==":
            size = gap.real ** 2 + gap.imag ** 2 if gap.is_complex() else (
                gap ** 2
            )
            value = strength / 2 * size
            if isinstance(pull, torch.Tensor):
                drawn = pull.conj() * gap
                value = value + (drawn.real if drawn.is_complex() else drawn)
        else:
            raised = torch.relu(pull + strength * gap)
            value = (raised ** 2 - pull ** 2) / (2 * strength)
        value = value.mean()

        return value

    def pull_at(
        self, made: Optional[torch.Tensor], value: torch.Tensor,
        gap: torch.Tensor
    ) -> Union[float, torch.Tensor]:
        """
        差の要素ごとの乗数を返す関数

        Parameters
        ----------
        made: Optional[torch.Tensor]
            点ごとの余弦の積 (座標の関数で乗数を持つ条件だけ)
        value: torch.Tensor
            乗数
        gap: torch.Tensor
            左と右の差

        Returns
        ----------
        pull: Union[float, torch.Tensor]
            差と同じ形の乗数 (乗数を持たない条件では 0)
        """
        if self.single:
            pull = value
        elif made is not None:
            pull = self.allowed((made @ value).reshape(gap.shape))
        else:
            pull = 0.0

        return pull

    def allowed(self, pull: torch.Tensor) -> torch.Tensor:
        """
        乗数を, 比べる記号に合う向きだけにする関数

        Parameters
        ----------
        pull: torch.Tensor
            乗数

        Returns
        ----------
        pull: torch.Tensor
            <= の条件では, 破っていない向きに引く値を 0 にしたもの
        """
        pull = pull if self.relation == "==" else torch.relu(pull)

        return pull

    @torch.no_grad()
    def record(
        self, gap: torch.Tensor, made: Optional[torch.Tensor]
    ) -> None:
        """
        次の見直しで使う合計に, 今の破った量を足す関数

        Parameters
        ----------
        gap: torch.Tensor
            左と右の差 (組を並べたときは, 1 つ目の軸が組)
        made: Optional[torch.Tensor]
            点ごとの余弦の積 (座標の関数で乗数を持つ条件だけ)

        Returns
        ----------
        None
        """
        broken = gap if self.relation == "==" else torch.relu(gap)
        self.squares += self.flat(broken.abs().square()).mean(-1)
        self.count += 1
        if self.single:
            self.total += gap
        elif made is not None:
            wanted = self.allowed(self.pull_at(made, self.value, gap)
                                  + self.wide(self.strength, gap) * gap)
            wanted = wanted.reshape(*self.rows, len(made), -1)
            self.cross += (made.mT @ made).real / len(made)
            self.total += made.mT @ wanted / len(made)

    def flat(self, value: torch.Tensor) -> torch.Tensor:
        """
        組の軸を残して, 1 列に並べる関数

        Parameters
        ----------
        value: torch.Tensor
            差と同じ形の値

        Returns
        ----------
        flat: torch.Tensor
            1 列に並べた値 (組を並べたときは, 1 つ目の軸が組)
        """
        flat = value.reshape(*self.rows, -1)

        return flat

    def wide(self, value: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
        """
        組ごとの数を, 組を並べた差に掛けられる形にする関数

        Parameters
        ----------
        value: torch.Tensor
            組ごとの数 (組を並べていなければ 1 つの数)
        gap: torch.Tensor
            左と右の差

        Returns
        ----------
        wide: torch.Tensor
            形を直した数
        """
        if self.rows:
            value = value.reshape(-1, *[1] * (gap.ndim - 1))

        return value

    @torch.no_grad()
    def update(
        self, goal: torch.Tensor, span: torch.Tensor, late: bool,
        rival: torch.Tensor
    ) -> None:
        """
        前の見直しからの破った量を見て, 乗数と強さを直す関数

        Parameters
        ----------
        goal: torch.Tensor
            小さくする式の値の大きさ
        span: torch.Tensor
            小さくする式の値の, 学習の始めから動いた幅
        late: bool
            強くするのをやめる時点を過ぎたか
        rival: torch.Tensor
            条件と小さくする式が競い合っているか (真偽 1 つ. 組を並べたときは,
            どれも組ごと)

        Returns
        ----------
        None
        """
        worst, added = self.renew()
        self.most.copy_(torch.fmax(self.most, worst))
        push = self.strength * worst
        weak = worst > self.most / 2
        ready = weak | (push <= SETTLED * self.push) | (
            ~self.raised & (worst > STILL * self.last)
        )
        large = worst > LARGE * self.size
        broken = (worst > MET * self.most) | (added > FAR * goal) | large
        needed = (added > SHARE * goal) | large

        # 競い合わない課題でも, 破った量が全く減っていなければ, 同じ速さで縮む強
        # さを超えて上げる
        limit = torch.where(rival | (worst > STILL * self.most), self.limit,
                            torch.fmin(self.limit, self.pace / span))
        self.raised.copy_(
            ready & broken & needed & (worst > FALLING * self.last)
            & (self.strength < limit) & (not late)
        )
        self.push.copy_(torch.where(self.raised, push, self.push))
        self.strength.mul_(torch.where(
            self.raised, torch.where(weak, *RAISES), 1.0
        ))

        # 計算できない値が出た組は, 前の見直しの量のまま比べる
        self.last.copy_(torch.where(worst.isfinite(), worst, self.last))
        for total in (self.squares, self.count):
            total.zero_()

    def renew(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        乗数を直し, 破った量と, そのために足されている値の大きさを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        worst: torch.Tensor
            破った量 (要素ごとの乗数を持つ条件では, 一番大きい要素)
        added: torch.Tensor
            足されている値の大きさ
        """
        worst = (self.squares / self.count).sqrt()
        added = self.strength * worst ** 2
        if self.single:
            mean = self.total / self.count
            strength = self.wide(self.strength, mean)
            raised = self.value + strength * mean

            # <= では, 余裕があるのに残っている乗数も, 破った量と同じに扱う
            broken = mean.abs() if self.relation == "==" else torch.maximum(
                mean, -self.value / strength
            ).abs()
            worst = self.flat(broken).amax(-1)
            added = self.flat(self.value.abs() * broken
                              + strength * broken ** 2).mean(-1)
            self.renew_value(self.allowed(raised))
        elif self.waves is not None:
            self.renew_value(self.fitted())
            size = self.flat(self.value.abs().square()).sum(-1).sqrt()
            added = added + worst * size
            self.cross.zero_()

        return worst, added

    def renew_value(self, value: torch.Tensor) -> None:
        """
        乗数を新しい値に替え, 見直すまでの合計を 0 に戻す関数

        計算できない値になった組は, 前の乗数のままにする (乗数まで計算できなくな
        り, 元に戻れないため)

        Parameters
        ----------
        value: torch.Tensor
            新しい乗数

        Returns
        ----------
        None
        """
        self.value.copy_(torch.where(value.isfinite(), value, self.value))
        self.total.zero_()

    def fitted(self) -> torch.Tensor:
        """
        点ごとの新しい乗数に一番近い, 余弦の係数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        value: torch.Tensor
            (余弦の数, 1 つの点での値の数) の係数 (組を並べたときは, 1 つ目の軸
            が組)
        """
        # Mac の GPU は倍精度の計算と連立方程式を解く計算に対応しない
        kind = torch.complex128 if self.total.is_complex() else torch.float64
        cross = self.cross.cpu().double()
        cross = cross + RIDGE * float(self.count) * torch.eye(WAVES).double()
        value = torch.linalg.solve(cross.to(kind), self.total.cpu().to(kind))
        value = value.to(self.value)

        return value


class Holds(nn.Module):
    # 強さを見直しながら守らせる条件をまとめ, 小さくする式の値の動きを, 同じもの
    # を動かす組ごとに記録する部分
    def __init__(self, sides: list[tuple[Mapping[str, Hold], Iterable[str]]]):
        # 親クラスのコンストラクタを呼び出す
        super(Holds, self).__init__()

        # 組ごとの, 強さを決める条件と, 小さくする式の合計に入れない式の名前. 式
        # の名前には . も使えるので, 条件は番号で持つ
        self.names = [name for holds, _ in sides for name in holds]
        self.parts = nn.ModuleList(
            hold for holds, _ in sides for hold in holds.values()
        )
        self.sides = [side for side, (holds, _) in enumerate(sides)
                      for _ in holds]
        self.apart = [frozenset(apart) for _, apart in sides]

        # 見直すまでの, 小さくする式の値の合計と回数, 見直しごとの平均の最小と最
        # 大を定義 (再開できるように一緒に保存する). 始めの値の違う組を同時に解く
        # ときは, 2 つ目の軸に並べる
        rows = [len(sides), *self.parts[0].rows]
        self.register_buffer("total", torch.zeros(rows))
        self.register_buffer("count", torch.tensor(0.0))
        self.register_buffer("least", torch.full(rows, math.inf))
        self.register_buffer("most", torch.full(rows, -math.inf))

    @property
    def named(self) -> dict[str, Hold]:
        """
        条件の名前から, 守らせる部分を引く辞書を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        named: dict[str, Hold]
            名前から, 守らせる部分
        """
        named = dict(zip(self.names, self.parts))

        return named

    def pressures(self, batch: Mapping) -> dict:
        """
        条件の名前から, 差を渡すと小さくする値を返すものを引く辞書を返す関数

        Parameters
        ----------
        batch: Mapping
            1 回分の点とデータ

        Returns
        ----------
        pressures: dict
            名前から, 差を渡して呼び出すもの
        """
        pressures = {name: partial(hold, batch)
                     for name, hold in self.named.items()}

        return pressures

    @torch.no_grad()
    def record(self, goal: torch.Tensor) -> None:
        """
        小さくする式の値を記録する関数

        Parameters
        ----------
        goal: torch.Tensor
            同じものを動かす組ごとの, 強さを決める条件を除いた式の, 重みを掛けた
            合計

        Returns
        ----------
        None
        """
        # 計算できない値は, 最小と最大に入れない (fmin と fmax は NaN を除く)
        goal = torch.where(goal.isfinite(), goal, math.nan)

        # 1 回目の値は, まだ何も学んでいないときの値なので, そのまま比べる
        first = torch.isinf(self.least)
        self.least.copy_(torch.where(first, goal, self.least))
        self.most.copy_(torch.where(first, goal, self.most))
        self.total += goal
        self.count += 1

    @torch.no_grad()
    def update(self, step: int, total: int) -> None:
        """
        決めた回数だけ更新を重ねるごとに, 全ての条件の強さを見直す関数

        Parameters
        ----------
        step: int
            ここまでの更新の回数
        total: int
            学習を通した更新の回数

        Returns
        ----------
        None
        """
        if step % max(LEAST_STEPS, round(total / ROUNDS)):
            return
        goal = self.total / self.count
        self.least.copy_(torch.fmin(self.least, goal))
        self.most.copy_(torch.fmax(self.most, goal))

        # 値に決まった数を足しただけの式で変わらないように, 動いた幅とも比べる
        span = self.most - self.least
        rival = goal - self.least > PRICE * span
        goal = torch.minimum(span, goal.abs())
        for hold, side in zip(self.parts, self.sides):
            hold.update(goal[side], span[side], step >= UNTIL * total,
                        rival[side])
        self.total.zero_()
        self.count.zero_()


def gentle_waves(width: int) -> list[list[int]]:
    """
    座標の列ごとの山の数を, 緩やかな波から順に決めた数だけ並べる関数

    Parameters
    ----------
    width: int
        座標の列の数

    Returns
    ----------
    turns: list[list[int]]
        余弦の積ごとの, 列ごとの山の数
    """
    chosen = islice(chain.from_iterable(
        combinations_with_replacement(range(width), total)
        for total in range(WAVES)
    ), WAVES)
    turns = [[columns.count(column) for column in range(width)]
             for columns in chosen]

    return turns


class Side(NamedTuple):
    # 同じものを動かす式の組. 動かすものの名前 (None なら全て), 式の名前, そのう
    # ち学習しながら強さを決める条件の名前
    moves: Optional[list[str]]
    terms: list[str]
    names: list[str]


def held_sides(composition: Composition, joint: Joint) -> list[Side]:
    """
    学習しながら強さを決める守る条件を, 同じものを動かす組ごとに返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値 (条件ごとの乗数を用意した後のもの)

    Returns
    ----------
    sides: list[Side]
        小さくする式と, 重みを書いていない条件の両方がある組. 1 と書いた重みも,
        書いたとおりに使うので除く
    """
    terms, written = composition.terms, composition.settings["terms"]

    # 競わせるモデルや stop を使う課題では, 式の合計が良さを表さない. 文章の課題
    # と値を作り替える課題では, 1 回ごとに式の意味が変わる
    if (
        composition.searched or composition.remake is not None
        or bool(composition.settings["sequences"])
        or bool(composition.stopped(terms))
    ):
        return []
    parts = lone_sides(composition) if composition.grouped else [
        (None, list(terms))
    ]
    sides = []
    for moves, group in parts:
        names = [name for name in group
                 if terms[name].formula.relation is not None]
        if len(names) == len(group):
            continue
        names = [name for name in names if name not in joint.conditions
                 and "weight" not in written[name]
                 and terms[name].weight == 1]
        if names:
            sides.append(Side(moves, group, names))

    return sides


def lone_sides(composition: Composition) -> list[tuple[list[str], list[str]]]:
    """
    式ごとに動かすものを分けた課題で, ほかと競い合わない組を返す関数

    モデルにまねさせ, そのモデルを使って設計を探す課題では, 設計の側がモデルを
    見るだけなので, どちらの側でも, 式の合計が良さを表す. 敵対的な学習のよう
    に, 互いに相手の動かすものを使う組では, 相手が動くと合計の意味が変わるので
    除く

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    sides: list[tuple[list[str], list[str]]]
        動かすものの名前と, それを動かす式の名前
    """
    models = composition.settings["models"]
    learned = {*learned_models(models), *composition.settings["unknowns"]}

    # 追いかけるモデルは, 相手のモデルと一緒に動く
    leaders = {name: item["follows"] for name, item in models.items()
               if (item or {}).get("follows")}
    used, moved = {}, {}
    for name, term in composition.terms.items():
        used[name] = learned & {
            leaders.get(one, one) for one in composition.uses(term.formula)
        }
        moved[name] = used[name] & (
            learned if term.moves is None else {*term.moves}
        )

    # 動かすものが重なる式を, 1 つの組にまとめる
    sides: list[tuple[set, list]] = []
    for name in composition.terms:
        joined = [side for side in sides if side[0] & moved[name]]
        sides = [side for side in sides if not side[0] & moved[name]]
        sides.append((
            moved[name].union(*(moves for moves, _ in joined)),
            [*chain.from_iterable(names for _, names in joined), name]
        ))

    lone = []
    for moves, names in sides:
        # 組の動かすものを使うのに動かさない式があると, 更新の向きが合計の勾配と
        # 違う
        if any(used[name] & moves - moved[name] for name in names):
            continue

        # 組が使うものと, それを動かす組が使うものを順にたどり, 自分に戻るかを見る
        seen: set = set().union(*(used[name] for name in names)) - moves
        while True:
            wider = seen.union(*(
                used[name] for others, terms in sides if others & seen
                for name in terms
            ))
            if wider == seen:
                break
            seen = wider
        if not seen & moves:
            lone.append((sorted(moves), names))

    return lone


def hold_terms(
    composition: Composition, joint: Joint, loader: Any, data: Iterable[str],
    seed: int, updates: int
) -> list[str]:
    """
    守る条件ごとに, 始めの強さを測って決め, 学習しながら見直す部分を用意する関数

    測るときに引く点と乱数は元に戻すので, 学習で引く点は変わらない

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習する前のモデルと求める値. 用意したものを holds に入れる
    loader: Any
        学習用の値を順に返すもの (loaders_of が返す train)
    data: Iterable[str]
        渡したデータの名前
    seed: int
        実験の種
    updates: int
        学習を通した更新の回数

    Returns
    ----------
    texts: list[str]
        条件の強さをどう決めるかを伝える, ログの文
    """
    sides, data = held_sides(composition, joint), set(data)
    names = [name for side in sides for name in side.names]
    if not names:
        return []
    if updates < LEAST_TOTAL:
        return [f"更新が全部で {updates:,} 回しか無く、学習しながら強さを決めら"
                f"れないので、守る条件の {'、'.join(names)} は重み 1 のまま学習"
                "します。守れていなければ、エポック数を増やすか、terms の weight "
                "に大きな値を書いてください。"]
    kept, light, fitted = [], [], []
    with untouched(joint), torch.enable_grad():
        batch = fewer_points(composition, loader.even())
        made = composition.prepared(joint, batch)
        begins = [
            Begin(composition, composition.scope(
                joint, made, generator_of("hold terms", seed), scaled
            ), generator_of("hold", seed))
            for scaled in measured_groups(composition, joint)
        ]
        single = {name: is_single(composition, joint, name, batch, data, seed)
                  for name in names}
        for side in sides:
            # 件ごとにデータと等しくする式は, 測った値に合わせる式. 強くすると,
            # 測ったときの誤差にまで合わせてしまうので, 小さくする式と同じに扱う
            equal = [name for name in side.names if not single[name]
                     and composition.terms[name].formula.relation == "=="
                     and composition.uses(composition.terms[name].formula)
                     & data]
            names = [name for name in side.names if name not in equal]
            apart = {*names, *joint.conditions, *(
                name for name in composition.terms if name not in side.terms
            )}
            params = joint.movable(side.moves)
            found = [begin.measured(names, apart, params) for begin in begins]
            holds = {}
            for name in names:
                formula = composition.terms[name].formula
                first, used = found[0][name], composition.uses(formula)
                holds[name] = Hold(
                    first.gap, formula.relation,
                    by_group(composition, [
                        item[name].strength for item in found
                    ]), single[name],
                    None if single[name] else waves_of(
                        composition, used - data, made, first.gap,
                        bool(used & data)
                    ),
                    by_group(composition, [item[name].pace for item in found]),
                    first.size
                )
            enough = [item[name].enough for item in found for name in names]
            fitted += equal
            if holds and all(enough) and not equal and is_light(
                composition, begins[0].scope, side.terms
            ):
                light += holds
            elif holds:
                kept.append((holds, apart))
    texts = []
    if light:
        texts.append(
            f"守る条件の {'、'.join(light)} は、小さくする式よりずっと強く効くの"
            "で、学習しながら強くはしません。守れていなければ、terms の weight "
            "に大きな値を書いてください。"
        )
    if kept:
        joint.holds = Holds(kept)
        whose = "始めの値の組ごとに、" if composition.several else ""
        texts.append(
            f"守る条件の {'、'.join(joint.holds.names)} は、学習しながら、{whose}"
            "守れていない分だけ強さを上げます。途中の時点では条件を守れていないの"
            "で、最良の時点は選ばず、最後の時点を残します。強さを自分で決めるとき"
            "は、terms の weight に書いてください。"
        )
    if fitted:
        texts.append(
            f"{'、'.join(fitted)} は、1 件ごとにデータと等しくする式なので、測っ"
            "た値に合わせる式とみなして、重み 1 のまま学習します。必ず守らせると"
            "きは、terms の weight に大きな値を書いてください。"
        )

    return texts


def measured_groups(
    composition: Composition, joint: Joint
) -> list[Optional[dict]]:
    """
    始めの強さを測る, 求める値を並べる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習する前のモデルと求める値

    Returns
    ----------
    groups: list[Optional[dict]]
        始めの値の違う組を同時に解く課題では, 組ごとの, 名前から範囲を -1 から 1
        に直した値 (MEASURED_GROUPS 組まで). ほかの課題では None が 1 つ
    """
    if not composition.several:
        return [None]
    count = min(int(composition.settings["starts"]), MEASURED_GROUPS)
    groups: list[Optional[dict]] = [
        {name: value[index] for name, value in joint.unknowns.scaled.items()}
        for index in range(count)
    ]

    return groups


def by_group(
    composition: Composition, values: list[float]
) -> Union[float, list[float]]:
    """
    測った数を, 始めの値の組の数だけ並べる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    values: list[float]
        測った組ごとの数

    Returns
    ----------
    values: Union[float, list[float]]
        組の順に並べた数. 測っていない組は, 測った組の中央値にする. 組を並べない
        課題では 1 つの数
    """
    if not composition.several:
        return values[0]
    rest = int(composition.settings["starts"]) - len(values)

    return [*values, *[median_low(values)] * rest]


class Measured(NamedTuple):
    # 学習の前に測った条件 1 つ. 左と右の差, 始めの強さ, 小さくする式と同じ速さで
    # 縮む強さに動いた幅を掛けた値, 重み 1 で十分に強いか, 書いた値の大きさ
    gap: torch.Tensor
    strength: float
    pace: float
    enough: bool
    size: float


class Begin:
    # 学習の前の値で, 式が引く力を測る部分. 始めの値の違う組を同時に解くときは, 組
    # ごとに用意する. 乱数はどの組も同じ値を引く
    def __init__(
        self, composition: Composition, scope: Any, choice: torch.Generator
    ):
        # 並べた行, 名前から値を引くもの, 差を選ぶ乱数を保存
        self.composition = composition
        self.scope = scope
        self.choice = choice

        # 式ごとの値を計算
        self.losses = composition.losses(scope)

    def measured(
        self, names: Iterable[str], apart: Iterable[str],
        params: list[nn.Parameter]
    ) -> dict[str, Measured]:
        """
        条件ごとに, 小さくする式と比べた引く力を測る関数

        Parameters
        ----------
        names: Iterable[str]
            測る条件の名前
        apart: Iterable[str]
            小さくする式の合計に入れない式の名前
        params: list[nn.Parameter]
            動かすパラメータ

        Returns
        ----------
        measured: dict[str, Measured]
            条件の名前から, 測ったもの
        """
        composition, measured = self.composition, {}
        force = slope_size(composition.goal(self.losses, apart), params)
        for name in names:
            formula = composition.terms[name].formula
            inner = composition.scope_of(name, self.scope)
            gap = formula.gap(inner)
            left, right = formula.sizes(inner)
            size = float((left + right).square().mean().sqrt())
            pull = pull_of(gap, params, self.choice)

            # 左も右も 0 の条件は, 比べる値の大きさが決まらない
            needed = (size or pull) * pull
            measured[name] = Measured(
                gap.detach(), start_strength(force, needed),
                even_pace(force, pull), PLAIN * needed > ENOUGH * force,
                fixed_size(formula, composition, inner)
            )

        return measured


def is_light(
    composition: Composition, scope: Any, names: Iterable[str]
) -> bool:
    """
    小さくする式の全てに, 小さな係数を書いたかを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    scope: Any
        名前から値を引くもの
    names: Iterable[str]
        調べる組の, 式の名前

    Returns
    ----------
    light: bool
        重みと係数の積が, どの式でも LIGHT 以下なら True
    """
    light = all(
        abs(term.weight) * coefficient_of(
            term.formula.tree, composition, scope
        ) <= LIGHT
        for term in map(composition.terms.get, names)
        if term.formula.relation is None
    )

    return light


def coefficient_of(
    node: ast.AST, composition: Composition, scope: Any
) -> float:
    """
    式の値の全体に掛かる, 決まった数の大きさを返す関数

    同じ計算の式なら, 係数に名前を付けても, 途中の量に分けても, 平均や合計の中
    に書いても, 同じ大きさになる

    Parameters
    ----------
    node: ast.AST
        式の構文木
    composition: Composition
        並べた行
    scope: Any
        名前から値を引くもの

    Returns
    ----------
    size: float
        例: 1e-6 * mean(u^2) / 2 は 5e-7, mean((0.1 * u)^2) は 0.01, mean(u^2)
        は 1. いくつかの式の和では, 一番大きいもの (足しただけの決まった数は,
        学習で変わらないので数えない)
    """
    value = fixed_value(node, composition, scope)
    if value is not None:
        return float(value.abs().max())
    rows, inner = composition.book.rows, []
    if isinstance(node, ast.Name) and node.id in rows:
        inner = [rows[node.id]]
    elif isinstance(node, ast.UnaryOp):
        inner = [node.operand]
    elif isinstance(node, ast.Subscript):
        inner = [node.value]
    elif isinstance(node, ast.BinOp):
        inner = [node.left, node.right]
    elif isinstance(node, ast.Call) and node.func.id in SCALED:
        # d(f, x) の x のような 2 つ目からの引数は, 結果に掛からない
        inner = node.args[:None if node.func.id in ("max", "min") else 1]
    sizes = [coefficient_of(item, composition, scope) for item in inner]
    size = max(sizes, default=1.0)
    if isinstance(node, ast.Call):
        size **= SCALED.get(node.func.id, 1)
    elif isinstance(node, ast.BinOp):
        fixed = [fixed_value(item, composition, scope) for item in inner]
        if isinstance(node.op, ast.Mult):
            size = sizes[0] * sizes[1]
        elif isinstance(node.op, ast.Div):
            size = sizes[0] / (sizes[1] or 1.0)
        elif isinstance(node.op, (ast.Add, ast.Sub)):
            size = max(one for one, still in zip(sizes, fixed)
                       if still is None)
        elif isinstance(node.op, ast.Pow):
            power = fixed[1]
            size = sizes[0] ** float(power) if (
                power is not None and power.numel() == 1 and sizes[0] > 0
            ) else 1.0

    return size


def fixed_value(
    node: ast.AST, composition: Composition, scope: Any
) -> Optional[torch.Tensor]:
    """
    学習で変わらない式の値を返す関数

    Parameters
    ----------
    node: ast.AST
        式の構文木
    composition: Composition
        並べた行
    scope: Any
        名前から値を引くもの

    Returns
    ----------
    value: Optional[torch.Tensor]
        実数の値. 学習で変わる値, 点やデータで変わる値, 乱数, 複素数, 空の値を
        使う式なら None
    """
    names = composition.reached(node)
    if names & {*DRAWS} or (
        names - {*composition.fixed, *composition.book.rows, *FUNCTIONS}
    ):
        return None
    value = tensor_of(compute(node, scope))
    if value.is_complex() or not value.numel():
        return None

    # Mac の GPU は倍精度の計算に対応しない
    return value.cpu().double()


def fixed_size(
    formula: Formula, composition: Composition, scope: Any
) -> float:
    """
    条件に書いた, 学習しても変わらない値の大きさを返す関数

    Parameters
    ----------
    formula: Formula
        条件
    composition: Composition
        並べた行
    scope: Any
        名前から値を引くもの

    Returns
    ----------
    size: float
        2 乗の平均の平方根. 左も右も学習で変わるか 0 なら, 足し引きした変わらな
        い値のうち一番大きいもの (下限 - 幅 <= 0 は, 幅 >= 下限 と同じ). それも
        無ければ無限大
    """
    sides = [formula.tree.left, formula.tree.comparators[0]]
    size, whole = 0.0, True
    while sides:
        moving = []
        for side in sides:
            value = tensor_of(compute(side, scope))
            if value.requires_grad:
                moving += added_parts(side, composition)
            else:
                # Mac の GPU は倍精度の計算に対応しない
                value = value.abs().cpu().double()
                size = max(size, float(value.square().mean().sqrt()))

        # 左か右の全体が決まった値なら, もう片方の足し引きは見ない
        sides, whole = [] if whole and size else moving, False
    size = size or math.inf

    return size


def added_parts(node: ast.AST, composition: Composition) -> list[ast.AST]:
    """
    足し引きした式を, 足した値ごとに分ける関数

    Parameters
    ----------
    node: ast.AST
        式の構文木
    composition: Composition
        並べた行

    Returns
    ----------
    parts: list[ast.AST]
        足した値の構文木 (符号は付けない). 途中の量は, 元の式に替える. 足し引き
        でなければ空
    """
    rows, parts = composition.book.rows, []
    if isinstance(node, ast.Name) and node.id in rows:
        parts = [rows[node.id]]
    elif isinstance(node, ast.UnaryOp):
        parts = [node.operand]
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub)
    ):
        parts = [node.left, node.right]

    return parts


def pull_of(
    gap: torch.Tensor, params: list[nn.Parameter], choice: torch.Generator
) -> float:
    """
    条件の差 1 つの, パラメータに対する勾配の大きさを見積もる関数

    Parameters
    ----------
    gap: torch.Tensor
        左と右の差
    params: list[nn.Parameter]
        学習するパラメータ
    choice: torch.Generator
        差を選ぶ乱数

    Returns
    ----------
    pull: float
        無作為に選んだ差の, 勾配のノルムの 2 乗の平均の平方根
    """
    parts = (torch.view_as_real(gap) if gap.is_complex() else gap).reshape(-1)
    picked = torch.randperm(parts.numel(), generator=choice)[:SAMPLES]
    squares = [slope_size(part, params) ** 2
               for part in parts[picked.to(gap.device)]]
    pull = math.sqrt(sum(squares) / max(1, len(squares)))

    return pull


def start_strength(force: float, needed: float) -> float:
    """
    始めの強さを, 小さくする式と条件が引く力の比から決める関数

    式や単位に何倍を掛けても, 同じように学習が進む

    Parameters
    ----------
    force: float
        小さくする式の勾配のノルム
    needed: float
        左と右の値と同じ大きさだけ破ったときに, 強さ 1 の条件が引く力

    Returns
    ----------
    strength: float
        始めの強さ
    """
    strength = START * force / needed if needed > 0 else 0.0
    if not math.isfinite(strength) or strength <= 0:
        strength = PLAIN

    return strength


def even_pace(force: float, pull: float) -> float:
    """
    条件が小さくする式と同じ速さで縮む強さに, 式の動く幅を掛けた値を返す関数

    ずれの 2 乗の平均は, 勾配のノルムの 2 乗を値で割った速さで縮む. 条件の, 強さ
    の半分を掛けた差の 2 乗の平均も, 同じ割り算で比べられる. 小さくする式の値
    は, 決まった数を足した式や負になる式では縮む量を表さないので, 学習しながら
    測った動いた幅を使う

    Parameters
    ----------
    force: float
        小さくする式の勾配のノルム
    pull: float
        条件の差 1 つの勾配の大きさ

    Returns
    ----------
    pace: float
        動いた幅で割ると, 同じ速さになる強さ. どちらかの勾配が 0 なら, 比べられ
        ないので無限大
    """
    pace = force ** 2 / (2 * pull ** 2) if pull > 0 else math.inf
    pace = pace if pace > 0 else math.inf

    return pace


def slope_size(value: torch.Tensor, params: list[nn.Parameter]) -> float:
    """
    1 つの数の, パラメータに対する勾配のノルムを計算する関数

    Parameters
    ----------
    value: torch.Tensor
        1 つの数
    params: list[nn.Parameter]
        学習するパラメータ

    Returns
    ----------
    size: float
        ノルム (パラメータに依らなければ 0)
    """
    if not value.requires_grad:
        return 0.0
    slopes = torch.autograd.grad(value, params, retain_graph=True,
                                 allow_unused=True)
    size = math.sqrt(sum(float(slope.abs().square().sum())
                         for slope in slopes if slope is not None))

    return size


def is_single(
    composition: Composition, joint: Joint, name: str, batch: Mapping,
    data: set, seed: int
) -> bool:
    """
    条件の値が, いつも同じものを同じ数だけ並べたものかを返す関数

    点やデータを半分にしても値の数が変わらなければ, 1 回分をまとめた値とみなす

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習する前のモデルと求める値
    name: str
        条件の名前
    batch: Mapping
        1 回分の点とデータ
    data: set
        渡したデータの名前
    seed: int
        実験の種

    Returns
    ----------
    single: bool
        要素ごとに乗数を持てるなら True
    """
    formula = composition.terms[name].formula
    used, count = composition.uses(formula), batch_count(batch)
    moving = bool(used & {*composition.places, *data})
    values = dict(batch)
    if moving:
        # つなげたグラフは, 頂点や辺の数が 1 回ごとに違う
        if count < 2 or getattr(batch, "numbered", None):
            return False
        # 点とデータは, 数が違うことがある
        values = {
            key: value[:len(value) // 2] if isinstance(value, torch.Tensor)
            and value.dim() > 0 else value for key, value in batch.items()
        }
    if isinstance(batch, Batch):
        values = Batch(values, batch.index[:count // 2] if moving
                       else batch.index)
    shapes = set()
    for given, stage in ((batch, 1.0), *((values, stage) for stage in STAGES)):
        try:
            scope = composition.scope(
                joint, composition.prepared(joint, given),
                generator_of("hold terms", seed), progress=stage
            )
            shapes.add(formula.gap(composition.scope_of(name, scope)).shape)
        except (IndexError, RuntimeError, ValueError):
            # 決まった件数でしか計算できない式
            return False
    single = len(shapes) == 1

    # 乱数で引いた値の条件は, 値の数が同じでも, 1 回ごとに違うものを比べる
    if used & {*DRAWS}:
        single = single and shapes.pop().numel() == 1

    return single


def waves_of(
    composition: Composition, used: Iterable[str], batch: Mapping,
    gap: torch.Tensor, mixed: bool
) -> Optional[Waves]:
    """
    範囲の点ごとの条件の, 座標の関数を作る部分を用意する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    used: Iterable[str]
        条件の式で使う名前
    batch: Mapping
        1 回分の点とデータ
    gap: torch.Tensor
        左と右の差
    mixed: bool
        データも使うか

    Returns
    ----------
    waves: Optional[Waves]
        用意したもの. 差が点と座標だけで決まらない条件では None (乗数を持たず,
        強さだけで守らせる)
    """
    used = set(used)
    names = [name for name in composition.places if name in used]
    if mixed or not names or used & {*DRAWS} or gap.dim() == 0 or (
        len(gap) != len(batch[names[0]])
    ):
        return None
    waves = Waves({name: composition.places[name] for name in names})

    return waves
