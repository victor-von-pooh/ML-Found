# 小さくする式と一緒に書いた守る条件のうち, モデル, 範囲の点, データを使うものの強
# さを決める部分. 破った量の 2 乗をそのまま足すだけでは, 小さくする式に負け, 大き
# く破ったまま止まる. 必要な強さは課題ごとに何万倍も違い, 強過ぎると小さくする式の
# 方が進まない. 弱い強さから始め, 学習しながら破った量を見て, 足りない条件だけを強
# くする
#
# 強さとは別に, 条件ごとの乗数も足す. 乗数が小さくする式の引く力と釣り合うので, そ
# こまで強くしなくても守れる. 値の数がいつも同じ条件 (端の値, 全体の平均など) は要
# 素ごとに, 範囲の点ごとの条件は座標の滑らかな関数として持つ
from functools import partial
from itertools import chain, combinations_with_replacement, islice
import math
from typing import Any, Iterable, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.balance import SAMPLES, fewer_points
from ml_found.compose.checks import untouched
from ml_found.compose.definition import STAGES, Composition
from ml_found.compose.parts import Batch, Joint, batch_count
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.syntax import DRAWS

# 学習を通して強さを見直す回数と, 見直すまでに重ねる更新の回数の下限
ROUNDS = 50
LEAST_STEPS = 20

# 始めの強さ. 条件を比べる値の大きさの分だけ破ったときの力が, 小さくする式の力の
# この割合になるようにする. 強いと, 始めから破れが小さく, どこまで守ればよいかの
# 目安 (一番大きく破った量) が小さくなり過ぎる
START = 0.01

# 測れないときの始めの強さ (破った量の 2 乗をそのまま足すのと同じ)
PLAIN = 2.0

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
        self, gap: torch.Tensor, relation: str, strength: float,
        single: bool, waves: Optional[Waves] = None, even: float = math.inf
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Hold, self).__init__()

        # 比べる記号, 値の数がいつも同じか, 座標の関数を作る部分を保存
        self.relation = relation
        self.single = single
        self.waves = waves

        # 強さ, 強さの上限, 小さくする式と同じ速さで縮む強さ, 学習を通して一番大
        # きく破った量, 前の見直しで破った量, 前に強くしたときの力, 前の見直し
        # で強くしたかを定義 (再開できるように一緒に保存する)
        self.register_buffer("strength", torch.tensor(float(strength)))
        self.register_buffer("limit", torch.tensor(float(strength) * LIMIT))
        self.register_buffer("even", torch.tensor(float(even)))
        self.register_buffer("most", torch.tensor(0.0))
        self.register_buffer("last", torch.tensor(math.inf))
        self.register_buffer("push", torch.tensor(0.0))
        self.register_buffer("raised", torch.tensor(False))

        # 見直すまでに計算した, 破った量の 2 乗の平均の合計と, 計算した回数
        self.register_buffer("squares", torch.tensor(0.0))
        self.register_buffer("count", torch.tensor(0.0))

        # 乗数 (要素ごとの値か, 余弦の係数) と, 見直すまでの合計を定義
        if single:
            self.register_buffer("value", torch.zeros_like(gap))
            self.register_buffer("total", torch.zeros_like(gap))
        elif waves is not None:
            width = gap[0].numel()
            self.register_buffer("value", gap.new_zeros((WAVES, width)))
            self.register_buffer("total", gap.new_zeros((WAVES, width)))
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
        made, pull = None, 0.0
        if self.single:
            pull = self.value
        elif self.waves is not None:
            made = self.waves(batch).to(self.value.dtype)
            pull = self.allowed((made @ self.value).reshape(gap.shape))
        self.record(gap.detach(), pull, made)
        if self.relation == "==":
            size = gap.real ** 2 + gap.imag ** 2 if gap.is_complex() else (
                gap ** 2
            )
            value = self.strength / 2 * size
            if isinstance(pull, torch.Tensor):
                drawn = pull.conj() * gap
                value = value + (drawn.real if drawn.is_complex() else drawn)
        else:
            raised = torch.relu(pull + self.strength * gap)
            value = (raised ** 2 - pull ** 2) / (2 * self.strength)
        value = value.mean()

        return value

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
        self, gap: torch.Tensor, pull: Any, made: Optional[torch.Tensor]
    ) -> None:
        """
        次の見直しで使う合計に, 今の破った量を足す関数

        Parameters
        ----------
        gap: torch.Tensor
            左と右の差
        pull: Any
            今の乗数 (無ければ 0)
        made: Optional[torch.Tensor]
            点ごとの余弦の積 (座標の関数で乗数を持つ条件だけ)

        Returns
        ----------
        None
        """
        broken = gap if self.relation == "==" else torch.relu(gap)
        self.squares += broken.abs().square().mean()
        self.count += 1
        if self.single:
            self.total += gap
        elif made is not None:
            wanted = self.allowed(pull + self.strength * gap)
            self.cross += (made.mT @ made).real / len(made)
            self.total += made.mT @ wanted.reshape(len(made), -1) / len(made)

    @torch.no_grad()
    def update(
        self, goal: torch.Tensor, late: bool, rival: bool = True
    ) -> None:
        """
        前の見直しからの破った量を見て, 乗数と強さを直す関数

        Parameters
        ----------
        goal: torch.Tensor
            小さくする式の値の大きさ
        late: bool
            強くするのをやめる時点を過ぎたか
        rival: bool = True
            条件と小さくする式が競い合っているか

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
        broken = (worst > MET * self.most) | (added > FAR * goal)
        limit = self.limit if rival else self.even
        self.raised.copy_(
            ready & broken & (worst > FALLING * self.last)
            & (added > SHARE * goal) & (self.strength < limit) & (not late)
        )
        self.push.copy_(torch.where(self.raised, push, self.push))
        self.strength.mul_(torch.where(
            self.raised, torch.where(weak, *RAISES), 1.0
        ))
        self.last.copy_(worst)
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
            raised = self.value + self.strength * mean

            # <= では, 余裕があるのに残っている乗数も, 破った量と同じに扱う
            broken = mean.abs() if self.relation == "==" else torch.maximum(
                mean, -self.value / self.strength
            ).abs()
            worst = broken.amax()
            added = (self.value.abs() * broken
                     + self.strength * broken ** 2).mean()
            self.value.copy_(self.allowed(raised))
            self.total.zero_()
        elif self.waves is not None:
            self.value.copy_(self.fitted())
            added = added + worst * self.value.abs().square().sum().sqrt()
            self.total.zero_()
            self.cross.zero_()

        return worst, added

    def fitted(self) -> torch.Tensor:
        """
        点ごとの新しい乗数に一番近い, 余弦の係数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        value: torch.Tensor
            (余弦の数, 1 つの点での値の数) の係数
        """
        # Mac の GPU は倍精度の計算と連立方程式を解く計算に対応しない
        kind = torch.complex128 if self.total.is_complex() else torch.float64
        cross = self.cross.cpu().double()
        cross = cross + RIDGE * float(self.count) * torch.eye(WAVES).double()
        value = torch.linalg.solve(cross.to(kind), self.total.cpu().to(kind))
        value = value.to(self.value)

        return value


class Holds(nn.Module):
    # 強さを見直しながら守らせる条件をまとめ, 小さくする式の値の動きを記録する部分
    def __init__(self, holds: Mapping[str, Hold]):
        # 親クラスのコンストラクタを呼び出す
        super(Holds, self).__init__()

        # 式の名前には . も使えるので, 条件は番号で持つ
        self.names = list(holds)
        self.parts = nn.ModuleList(holds.values())

        # 見直すまでの, 小さくする式の値の合計と回数, 見直しごとの平均の最小と最
        # 大を定義 (再開できるように一緒に保存する)
        self.register_buffer("total", torch.tensor(0.0))
        self.register_buffer("count", torch.tensor(0.0))
        self.register_buffer("least", torch.tensor(math.inf))
        self.register_buffer("most", torch.tensor(-math.inf))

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
                     for name, hold in zip(self.names, self.parts)}

        return pressures

    @torch.no_grad()
    def record(self, goal: torch.Tensor) -> None:
        """
        小さくする式の値を記録する関数

        Parameters
        ----------
        goal: torch.Tensor
            小さくする式の, 重みを掛けた合計

        Returns
        ----------
        None
        """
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
        rival = bool(goal - self.least > PRICE * span)
        goal = torch.minimum(span, goal.abs())
        for hold in self.parts:
            hold.update(goal, step >= UNTIL * total, rival)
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


def held_terms(composition: Composition, joint: Joint) -> list[str]:
    """
    学習しながら強さを決める守る条件を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値 (条件ごとの乗数を用意した後のもの)

    Returns
    ----------
    names: list[str]
        1 つの合計で学習し, 小さくする式がある課題の, 重みを書いていない条件の
        名前. 1 と書いたものも, 書いた重みのまま使うので除く
    """
    terms, written = composition.terms, composition.settings["terms"]
    names = [name for name, term in terms.items()
             if term.formula.relation is not None]

    # 競わせるモデルや stop を使う課題では, 式の合計が良さを表さない. 文章の課題
    # と値を作り替える課題では, 1 回ごとに式の意味が変わる
    special = (
        composition.searched or composition.grouped or composition.several
        or composition.remake is not None
        or bool(composition.settings["sequences"])
        or bool(composition.stopped(terms))
    )
    if special or len(names) == len(terms):
        return []
    names = [name for name in names if name not in joint.conditions
             and "weight" not in written[name] and terms[name].weight == 1]

    return names


def hold_terms(
    composition: Composition, joint: Joint, loader: Any, data: Iterable[str],
    seed: int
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

    Returns
    ----------
    names: list[str]
        用意した条件の名前
    """
    names, data = held_terms(composition, joint), set(data)
    if not names:
        return []
    params = [param for param in joint.parameters() if param.requires_grad]
    choice, holds = generator_of("hold", seed), {}
    with untouched(joint), torch.enable_grad():
        batch = fewer_points(composition, loader.even())
        made = composition.prepared(joint, batch)
        scope = composition.scope(joint, made,
                                  generator_of("hold terms", seed))
        goal = composition.goal(composition.losses(scope))
        force = slope_size(goal, params)
        goal = float(goal.detach())
        for name in names:
            formula = composition.terms[name].formula
            inner = composition.scope_of(name, scope)
            gap = formula.gap(inner)
            single = is_single(composition, joint, name, batch, data, seed)

            # 件ごとにデータと等しくする式は, 測った値に合わせる式. 強くすると,
            # 測ったときの誤差にまで合わせてしまう
            used = composition.uses(formula)
            if not single and formula.relation == "==" and used & data:
                continue
            left, right = formula.sizes(inner)
            size = float((left + right).square().mean().sqrt())
            pull = pull_of(gap, params, choice)
            holds[name] = Hold(
                gap.detach(), formula.relation,
                start_strength(force, pull, size), single,
                None if single else waves_of(composition, used - data, made,
                                             gap, bool(used & data)),
                even_strength(force, pull, goal)
            )
    if holds:
        joint.holds = Holds(holds)

    return list(holds)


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


def start_strength(force: float, pull: float, size: float) -> float:
    """
    始めの強さを, 小さくする式と条件が引く力の比から決める関数

    式や単位に何倍を掛けても, 同じように学習が進む

    Parameters
    ----------
    force: float
        小さくする式の勾配のノルム
    pull: float
        条件の差 1 つの勾配の大きさ
    size: float
        左と右の値の大きさ

    Returns
    ----------
    strength: float
        始めの強さ
    """
    # 左も右も 0 の条件は, 比べる値の大きさが決まらない
    needed = (size or pull) * pull
    strength = START * force / needed if needed > 0 else 0.0
    if not math.isfinite(strength) or strength <= 0:
        strength = PLAIN

    return strength


def even_strength(force: float, pull: float, goal: float) -> float:
    """
    条件が, 小さくする式と同じ速さで縮む強さを返す関数

    ずれの 2 乗の平均は, 勾配のノルムの 2 乗を値で割った速さで縮む. 条件の, 強さ
    の半分を掛けた差の 2 乗の平均も, 同じ割り算で比べられる

    Parameters
    ----------
    force: float
        小さくする式の勾配のノルム
    pull: float
        条件の差 1 つの勾配の大きさ
    goal: float
        学習する前の, 小さくする式の値

    Returns
    ----------
    strength: float
        同じ速さになる強さ. 値が 0 以下の式は, ずれの大きさを表さないので無限
        大 (上限を付けない)
    """
    speed = 2 * goal * pull ** 2
    strength = force ** 2 / speed if speed > 0 else math.inf
    strength = strength if strength > 0 else math.inf

    return strength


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
