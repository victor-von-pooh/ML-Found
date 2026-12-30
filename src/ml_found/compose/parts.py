# 学習で動くもの (モデルと求める値) と, 1 歩ごとに用意する値 (範囲から引いた
# 点と, データの件)
import math
from typing import (
    TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Optional, Sequence, Union
)

import torch
from torch import nn

from ml_found.compose.ranges import Limit, limit_of, shape_of
from ml_found.compose.sequences import Padded
from ml_found.compose.streams import generator_of
from ml_found.compose.tuning import WithoutLora
from ml_found.utils.batch import move_to_device

if TYPE_CHECKING:
    from ml_found.compose.holding import Holds

# 満たす式の強さを, 始めの強さの何倍まで上げるか (守れない条件で, 強さが数の
# 範囲を超えるのを防ぐ)
STRENGTH_LIMIT = 1e6

# 条件を破ったまま止まり, 始めの値からやり直すときに, 始めの強さを最初の何倍ま
# で上げるか. 範囲の広い掛け算の条件では, 上の上限より強くしないと, 小さくする
# 式に負けて同じ所で止まる
RESTART_LIMIT = 1e10

# 満たす式の始めの強さを, 散らばりから見積もった強さの何倍にするか. 足りなけれ
# ば後から上がるが, 強過ぎると下がらず, 残りの式が小さくなる前に近くの値で止ま
# る. 範囲の端で値が極端に大きい式では, 見積もりが何百倍も大きくなる
GENTLE = 0.01

# 強さを 1 回直すときに何倍にするか. 弱過ぎる間は大きく上げないと, 届く前に短い
# 学習が終わり, 条件を破ったまま残る. その後も大きく上げると強くなり過ぎ, 残り
# の式が小さくなるのが遅くなる
RAISES = (3.0, 1.5)

# 入れ物の値が, 1 回に渡した中での位置を指す番号かを調べるときに読む件数.
# 画像のように, 選ぶたびにファイルを読む入れ物もあるので, 全件は読まない
INSPECTED = 64

# 学習の前に全ての件を調べるときに, 少なくとも何件ずつまとめて計算するか. 1 回
# に渡す件数が少ないと, 件数の多いデータで時間がかかり過ぎる
CHUNK = 1024

# 満たす式の乗数と強さを直してから, 次に直すまでに待つ更新の回数. 待たずに
# 直すと, 求める値が追いつく前に強さだけが上がり, 条件を破ったまま止まる
SETTLE_STEPS = 20

# 破った量がこれより小さければ満たしたとみなし, 強さを上げない. 比べる大きさ
# (Multiplier.size) に対する割合
MET = 1e-3

# 一番大きく破った量が散らばりの何倍を超えたら, 散らばりが小さく出過ぎたとみな
# すか. 3 倍や 5 倍では, 散らばりで足りている課題の強さまで変わる
APART = 10

# 乗数を 1 回直したときの変化が, 今の乗数の MOVING 倍より大きい間は, 強さを上げ
# ない. 強くしなくても条件に近づくため. ただし, 比べる大きさの分だけ破ったとき
# に押し戻す力が乗数の FIRM 倍に届くまでは, 弱過ぎるとみなして上げる
MOVING = 0.3
FIRM = 10


class Unknowns(nn.Module):
    def __init__(
        self, settings: Mapping[str, Mapping], seed: int = 0,
        starts: Optional[Mapping[str, torch.Tensor]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Unknowns, self).__init__()

        # 求める値ごとの形, 範囲, 複素数かどうかを保存
        self.settings = {name: dict(item) for name, item in settings.items()}

        # 範囲の片側か両側が無い値の大きさ (1 として動かす量) と, 始めの値を
        # 書いた名前を定義. 大きさは, 学習の前に fit_sizes が決め直す. 1 のまま
        # の課題では, 保存する重みの項目を増やさない (_save_to_state_dict)
        self.register_buffer("sizes", torch.ones(len(self.settings)),
                             persistent=False)
        self.begun = frozenset(starts or ())

        # 始めの値 (書いていなければ, 範囲の中から引いた値) で始める変数を
        # 定義. 範囲を -1 から 1 に直した値で持つので, 範囲の大きさが違って
        # も同じ学習率で動かせる
        generator = generator_of("unknown", seed)
        begin = {**self.draw(generator), **{
            name: self.inward(name, value)
            for name, value in (starts or {}).items()
        }}
        self.scaled = nn.ParameterDict({
            name: nn.Parameter(value) for name, value in begin.items()
        })

    def draw(self, generator: torch.Generator) -> dict:
        """
        範囲の中から, 全ての求める値を 1 組引く関数

        Parameters
        ----------
        generator: torch.Generator
            乱数生成器

        Returns
        ----------
        scaled: dict
            名前から, 範囲を -1 から 1 に直した値 (範囲の片側か両側が無ければ
            標準正規分布の値. 元の単位では, その大きさ倍になる)
        """
        scaled = {}
        for name, item in self.settings.items():
            shape, loose = tuple(shape_of(item)), name in self.loose()
            low, high = self.ends(name, generator.device) if loose else (
                None, None
            )
            parts = [
                beyond(torch.randn(shape, generator=generator), low, high)
                if loose else 2 * torch.rand(shape, generator=generator) - 1
                for _ in range(2 if item.get("complex") else 1)
            ]
            scaled[name] = torch.complex(*parts) if len(parts) == 2 else (
                parts[0]
            )

        return scaled

    def _save_to_state_dict(
        self, destination: dict, prefix: str, keep_vars: bool
    ) -> None:
        """
        保存する重みに, 1 から変わった大きさがあるときだけ大きさを足す関数

        Parameters
        ----------
        destination: dict
            保存する名前と値 (書き足す)
        prefix: str
            名前の前に付ける文字
        keep_vars: bool
            計算の記録を残したまま渡すか (大きさには記録が無い)

        Returns
        ----------
        None
        """
        super(Unknowns, self)._save_to_state_dict(
            destination, prefix, keep_vars
        )
        if bool((self.sizes != 1).any()):
            destination[f"{prefix}sizes"] = self.sizes

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *rest: Any
    ) -> None:
        """
        保存した重みから大きさを読む関数. 保存に無ければ, 1 のままの課題とする

        Parameters
        ----------
        state_dict: dict
            保存した名前と値 (読んだ大きさは除く)
        prefix: str
            名前の前に付ける文字
        rest: Any
            torch が渡す, 残りの値 (読めない名前を書き足す並びなど)

        Returns
        ----------
        None
        """
        sizes = state_dict.pop(f"{prefix}sizes", None)
        super(Unknowns, self)._load_from_state_dict(state_dict, prefix, *rest)
        with torch.no_grad():
            self.sizes.copy_(torch.ones_like(self.sizes) if sizes is None
                             else sizes)

    def loose(self) -> list[str]:
        """
        範囲の片側か両側が無い求める値の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            名前 (書いた順)
        """
        names = [name for name, item in self.settings.items()
                 if None in (item.get("low"), item.get("high"))]

        return names

    def size_of(self, name: str) -> float:
        """
        範囲の片側か両側が無い求める値の, 1 として動かす大きさを返す関数

        Parameters
        ----------
        name: str
            求める値の名前

        Returns
        ----------
        size: float
            元の単位での大きさ
        """
        size = float(self.sizes[list(self.settings).index(name)])

        return size

    def ends(
        self, name: str, device: Optional[torch.device] = None
    ) -> tuple[Limit, Limit]:
        """
        範囲の片側だけを書いた値の下限と上限を, 大きさで割って返す関数

        Parameters
        ----------
        name: str
            求める値の名前
        device: Optional[torch.device] = None
            要素ごとの範囲を置く機器 (None なら, 求める値と同じ機器)

        Returns
        ----------
        ends: tuple[Limit, Limit]
            下限と上限 (書いていない側は None)
        """
        ends = tuple(
            None if limit is None else limit / self.size_of(name)
            for limit in self.limits(name, device)
        )

        return ends

    def limits(
        self, name: str, device: Optional[torch.device] = None
    ) -> tuple[Limit, Limit]:
        """
        求める値の, 書いた下限と上限を返す関数

        Parameters
        ----------
        name: str
            求める値の名前
        device: Optional[torch.device] = None
            要素ごとの範囲を置く機器 (None なら, 求める値と同じ機器)

        Returns
        ----------
        limits: tuple[Limit, Limit]
            下限と上限. 全ての要素で同じなら 1 つの数, 要素ごとに違えばその
            並び (書いていない側は None)
        """
        limits = tuple(
            limit.to(self.sizes.device if device is None else device)
            if torch.is_tensor(limit) else limit for limit in (
                limit_of(self.settings[name], key) for key in ("low", "high")
            )
        )

        return limits

    def edge(self, name: str) -> Union[complex, torch.Tensor]:
        """
        範囲の片側か両側が無い値を引くときの, 起点を返す関数

        Parameters
        ----------
        name: str
            求める値の名前

        Returns
        ----------
        edge: Union[complex, torch.Tensor]
            大きさで割った下限か上限 (どちらも無ければ 0). 複素数の値では,
            実部と虚部が同じ
        """
        edge = next((end for end in self.ends(name) if end is not None), 0.0)
        if self.settings[name].get("complex"):
            edge = paired(edge)

        return edge

    def assign(self, sizes: Mapping[str, float]) -> None:
        """
        範囲の片側か両側が無い値の大きさだけを書き換える関数

        Parameters
        ----------
        sizes: Mapping[str, float]
            求める値の名前から, 1 として動かす大きさ

        Returns
        ----------
        None
        """
        names = list(self.settings)
        for name, size in sizes.items():
            self.sizes[names.index(name)] = size

    @torch.no_grad()
    def resize(self, sizes: Mapping[str, float]) -> None:
        """
        範囲の片側か両側が無い値の大きさを決め直す関数

        引いて決めた始めの値は, 新しい大きさで引いた値にする. 書いた始めの値は
        変えない

        Parameters
        ----------
        sizes: Mapping[str, float]
            求める値の名前から, 1 として動かす大きさ

        Returns
        ----------
        None
        """
        for name, size in sizes.items():
            value = self.scaled[name]
            ratio, away = self.size_of(name) / size, value - self.edge(name)
            self.assign({name: size})
            value.copy_(value * ratio if name in self.begun
                        else self.edge(name) + away)

    def actual(self, scaled: Optional[Mapping] = None) -> dict:
        """
        範囲を -1 から 1 に直した値を, 元の範囲の値に戻す関数

        Parameters
        ----------
        scaled: Optional[Mapping] = None
            直した値 (None なら今の変数の値)

        Returns
        ----------
        values: dict
            名前から, 式で使う値
        """
        values = {}
        for name, value in (self.scaled if scaled is None else scaled).items():
            middle, half = self.span(name, value.is_complex())
            value = middle + half * value
            values[name] = torch.exp(value) if self.settings[name].get(
                "log"
            ) else value

        return values

    def span(self, name: str, double: bool) -> tuple:
        """
        求める値の範囲の, 中央と幅の半分を返す関数

        Parameters
        ----------
        name: str
            求める値の名前
        double: bool
            複素数か (範囲は, 実部と虚部のそれぞれの範囲)

        Returns
        ----------
        span: tuple
            中央と幅の半分. log: true なら対数の範囲. 範囲の片側か両側が
            無ければ, 0 と, 1 として動かす大きさ
        """
        if name in self.loose():
            return 0.0, self.size_of(name)
        low, high = self.limits(name)
        if self.settings[name].get("log"):
            low, high = (torch.log(end) if torch.is_tensor(end)
                         else math.log(end) for end in (low, high))
        middle, half = (low + high) / 2, (high - low) / 2

        return paired(middle) if double else middle, half

    def inward(self, name: str, value: torch.Tensor) -> torch.Tensor:
        """
        元の範囲の値を, 範囲を -1 から 1 に直した値にする関数

        Parameters
        ----------
        name: str
            求める値の名前
        value: torch.Tensor
            元の範囲の値

        Returns
        ----------
        scaled: torch.Tensor
            直した値
        """
        middle, half = self.span(name, value.is_complex())
        if self.settings[name].get("log"):
            value = torch.log(value)
        scaled = (value - middle) / half

        return scaled

    @torch.no_grad()
    def settle(self) -> None:
        """
        更新で範囲の外に出た値を, 範囲の端に戻す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        for name, value in self.scaled.items():
            parts, limits = self.bounds(name, value)
            if limits:
                parts.clamp_(**limits)

    @torch.no_grad()
    def inner(self, away: Mapping[str, float]) -> dict:
        """
        範囲の端と, その近くにいる値を, 内側へ動かした値を返す関数

        Parameters
        ----------
        away: Mapping[str, float]
            求める値の名前から, 端から離す幅 (範囲を -1 から 1 に直した幅. 範
            囲の片側だけを書いた値では, 1 として動かす大きさが 1)

        Returns
        ----------
        values: dict
            名前から, 範囲を -1 から 1 に直した値 (今の値は変えない)
        """
        values = {}
        for name, value in self.scaled.items():
            values[name] = value.detach().clone()
            parts, limits = self.bounds(name, values[name])
            if limits:
                parts.clamp_(**{
                    key: end + (away[name] if key == "min" else -away[name])
                    for key, end in limits.items()
                })

        return values

    def bounds(self, name: str, value: torch.Tensor) -> tuple:
        """
        値を範囲の中に収めるときに使う, 実数の並びと端を返す関数

        Parameters
        ----------
        name: str
            求める値の名前
        value: torch.Tensor
            範囲を -1 から 1 に直した値

        Returns
        ----------
        bounds: tuple[torch.Tensor, dict]
            実数の並び (複素数なら, 実部と虚部を最後の軸に並べたもの. 書き換え
            ると元の値も変わる) と, clamp に渡す端 (範囲が無ければ空)
        """
        ends = self.ends(name) if name in self.loose() else (-1.0, 1.0)
        double = value.is_complex()
        limits = {
            key: end[..., None] if double and torch.is_tensor(end) else end
            for key, end in zip(("min", "max"), ends) if end is not None
        }
        parts = torch.view_as_real(value) if double else value

        return parts, limits


class Team(Unknowns):
    # 始めの値だけが違う組を, 1 つ目の軸に並べて持つ求める値. 値を聞かれた
    # ときは一番良い組の値を返すので, 測る所と書き出す所は 1 組のときと同じに
    # 書ける
    def __init__(self, members: Sequence[Unknowns]):
        # 親クラスのコンストラクタを呼び出す
        super(Team, self).__init__({})

        # 求める値ごとの設定と大きさを保存し, 組の値を並べて変数にする
        self.settings = members[0].settings
        self.begun = members[0].begun
        self.sizes = members[0].sizes.clone()
        self.scaled = nn.ParameterDict({
            name: nn.Parameter(torch.stack([
                member.scaled[name].detach() for member in members
            ])) for name in self.settings
        })

        # 一番良い組の番号を定義 (再開できるように一緒に保存する)
        self.register_buffer("leader", torch.tensor(0))

    def actual(self, scaled: Optional[Mapping] = None) -> dict:
        """
        範囲を -1 から 1 に直した値を, 元の範囲の値に戻す関数

        Parameters
        ----------
        scaled: Optional[Mapping] = None
            1 組分の直した値 (None なら一番良い組の値)

        Returns
        ----------
        values: dict
            名前から, 式で使う値
        """
        if scaled is None:
            leader = int(self.leader)
            scaled = {name: value[leader]
                      for name, value in self.scaled.items()}
        values = super(Team, self).actual(scaled)

        return values

    def same(self) -> bool:
        """
        全ての組が同じ値かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        same: bool
            同じなら True (何組を解いても同じ答えになる)
        """
        same = all(bool((value == value[:1]).all())
                   for value in self.scaled.values())

        return same


class Multiplier(nn.Module):
    # 満たす式を, 条件ごとの乗数を使って小さくする値にする部分 (拡張
    # ラグランジュ法). 破った量の 2 乗だけでは, 重みが小さいと条件を破った
    # まま止まり, 大きいと残りの式が小さくならない. 乗数を足すと, 重みを
    # 大きくしなくても条件を満たす解に近づく
    def __init__(
        self, gap: torch.Tensor, relation: str, weight: float,
        groups: Optional[int] = None, spread: float = 1.0, rest: float = 1.0,
        written: Union[float, torch.Tensor] = math.inf
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Multiplier, self).__init__()

        # 比べる記号を保存
        self.relation = relation

        # 始めの強さを計算. 条件の値の散らばり (spread) の分だけ破ったときに,
        # 残りの式の散らばり (rest) の重み倍の GENTLE 倍になるようにそろえる.
        # 式や単位に何倍を掛けても, 同じように学習が進む
        strength = 2.0 * GENTLE * weight * rest / spread ** 2

        # 条件ごとの乗数 (0 から始める), 強さ, 始めの強さ, 前に直したときの破
        # った量の最大, 学習を通した破った量の最大, 直してからの更新の回数, 測
        # った散らばり, 強さの上限を定義 (再開できるように一緒に保存する). 始め
        # の値の違う組を同時に解くときは, 組ごとに 1 つ目の軸に並べる
        rows = [] if groups is None else [groups]
        sizes = rows + [1] * gap.ndim if rows else []
        self.register_buffer("value", gap.new_zeros([*rows, *gap.shape]))
        self.register_buffer("strength", torch.full(sizes, strength))
        self.register_buffer("base", torch.full(sizes, strength))
        self.register_buffer("last", torch.full(sizes, math.inf))
        self.register_buffer("most", torch.zeros(sizes))
        self.register_buffer("waited", torch.tensor(0))
        self.register_buffer("spread", torch.tensor(float(spread)))
        self.register_buffer("limit", torch.tensor(strength * STRENGTH_LIMIT))

        # 条件に書いた量 (無い所は無限大) と, 前に乗数を直したときに条件を破っ
        # ていたかを定義. 書いた量は config で決まり, 破っていたかは更新のたび
        # に決め直すので, 保存しない
        written = torch.as_tensor(written, device=gap.device)
        self.register_buffer("written", written, persistent=False)
        self.missed = torch.ones(groups or 1, dtype=torch.bool)

    def forward(self, gap: torch.Tensor) -> torch.Tensor:
        """
        小さくする値を計算する関数

        Parameters
        ----------
        gap: torch.Tensor
            左と右の差 (0 以下なら満たす. == では 0 のときだけ満たす)

        Returns
        ----------
        value: torch.Tensor
            乗数が 0 なら, 破った量の 2 乗の平均に重みを掛けた値と同じ
        """
        if self.relation == "==":
            pull = self.value.conj() * gap
            size = gap.real ** 2 + gap.imag ** 2 if gap.is_complex() else (
                gap ** 2
            )
            value = (pull.real if pull.is_complex() else pull) + (
                self.strength / 2 * size
            )
        else:
            raised = torch.relu(self.value + self.strength * gap)
            value = (raised ** 2 - self.value ** 2) / (2 * self.strength)
        value = value.mean()

        return value

    def due(self) -> bool:
        """
        更新を 1 回数え, 乗数と強さを直す時になったかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        due: bool
            前に直してから SETTLE_STEPS 回以上更新していれば True
        """
        self.waited += 1
        due = int(self.waited) >= SETTLE_STEPS

        return due

    @torch.no_grad()
    def update(self, gap: torch.Tensor) -> None:
        """
        今の破った量に合わせて, 乗数と強さを直す関数

        Parameters
        ----------
        gap: torch.Tensor
            左と右の差 (組を並べたときは, 1 つ目の軸が組)

        Returns
        ----------
        None
        """
        # 計算できない差は使わない (組を並べたとき, その組の乗数まで計算できなく
        # なり, 元に戻れないため)
        raised = torch.where(gap.isfinite(), self.value + self.strength * gap,
                             self.value)

        # <= では, 余裕があるのに残っている乗数も, 破った量と同じに扱う. 大きく
        # 破っている間に増え過ぎた乗数が減らず, 範囲の端に張り付くのを防ぐ
        broken = gap.abs() if self.relation == "==" else torch.maximum(
            gap, -self.value / self.strength
        ).abs()
        self.value.copy_(raised if self.relation == "==" else (
            torch.relu(raised)
        ))

        # 破った量の最大があまり減らず, 乗数も少ししか動いていない組は, 強くす
        # る. 満たした後の破った量は丸め誤差で増減するだけなので, 比べない. 強
        # くし過ぎると, 条件を破ったり満たしたりを繰り返し, 残りの式が小さくな
        # らない
        worst, held = (
            part.abs().reshape(self.last.numel(), -1).amax(1).reshape(
                self.last.shape
            ) for part in (broken, self.value)
        )
        self.most.copy_(torch.fmax(self.most, worst))
        size = self.size()
        met = worst <= MET * size
        weak = self.strength * size <= FIRM * held
        moving = (self.strength * worst > MOVING * held) & ~weak
        slow = (worst > 0.8 * self.last) & (self.strength < self.limit)
        self.strength.mul_(torch.where(
            slow & ~met & ~moving, torch.where(weak, *RAISES), 1.0
        ))
        self.last.copy_(worst)
        self.waited.zero_()
        self.judge(broken)

    def judge(
        self, broken: torch.Tensor, row: Optional[int] = None
    ) -> None:
        """
        条件を破っているかを決め直す関数

        Parameters
        ----------
        broken: torch.Tensor
            破った量
        row: Optional[int] = None
            破った量を測った組の番号 (None なら全ての組)

        Returns
        ----------
        None
        """
        bound = MET * torch.minimum(self.size(), self.written)
        if row is None:
            self.missed = (broken.abs() > bound).reshape(
                self.last.numel(), -1
            ).any(1)
        else:
            self.missed[row] = bool((broken.abs() > bound[row]).any())

    def size(self) -> torch.Tensor:
        """
        破った量が小さいか大きいかを決めるときに, 比べる大きさを返す関数

        ふだんは, 学習を通して一番大きく破った量と, 値の散らばりの小さい方. 無
        作為に引いた値が打ち消し合う式 (たくさんの力を足した位置など) では, 散
        らばりが, 実際に縮める差よりずっと小さく出る. その散らばりで比べると,
        満たした後の揺れでも強さが上がり続けるので, 一番大きく破った量を使う

        Parameters
        ----------
        None

        Returns
        ----------
        size: torch.Tensor
            大きさ (組を並べたときは, 組ごと)
        """
        size = torch.where(self.most > APART * self.spread, self.most,
                           torch.minimum(self.most, self.spread))

        return size

    def broken(self) -> torch.Tensor:
        """
        前に乗数を直したときに, 条件を破っていたかを返す関数

        値の散らばりだけでなく, 条件に書いた量とも比べる. 範囲の広い課題では,
        散らばりの MET 倍が, 書いた量より大きくなる. 半径と高さが 0 から 200 で
        体積を 500 にする条件では, 体積が 0 でも守ったことになってしまう

        Parameters
        ----------
        None

        Returns
        ----------
        broken: torch.Tensor
            組の順に並べた真偽 (1 組だけなら長さ 1). まだ 1 度も直していなけ
            れば True
        """
        return self.missed

    def raised(self) -> torch.Tensor:
        """
        始めの強さを上げてやり直したことがあるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        raised: torch.Tensor
            組の順に並べた真偽 (1 組だけなら長さ 1)
        """
        raised = (self.base * STRENGTH_LIMIT > 2 * self.limit).reshape(-1)

        return raised

    def raisable(self, factor: float) -> torch.Tensor:
        """
        やり直すときの始めの強さを, 上限を超えずに上げられるかを返す関数

        Parameters
        ----------
        factor: float
            何倍にするか

        Returns
        ----------
        raisable: torch.Tensor
            組の順に並べた真偽 (1 組だけなら長さ 1)
        """
        # 10 倍を何回も掛けたときの丸めの誤差は許す
        most = self.limit * (RESTART_LIMIT / STRENGTH_LIMIT) * (1 + MET)
        raisable = (self.base * factor <= most).reshape(-1)

        return raisable

    @torch.no_grad()
    def restart(self, rows: torch.Tensor, factor: torch.Tensor) -> None:
        """
        始めの強さを上げ, 乗数を 0 からやり直す関数

        Parameters
        ----------
        rows: torch.Tensor
            組の順に並べた, やり直すか (1 組だけなら長さ 1)
        factor: torch.Tensor
            組の順に並べた, 始めの強さを何倍にするか

        Returns
        ----------
        None
        """
        rows, factor = (part.reshape(self.base.shape)
                        for part in (rows, factor))
        self.base.mul_(torch.where(rows, factor, torch.ones_like(factor)))
        self.strength.copy_(torch.where(rows, self.base, self.strength))
        self.last.masked_fill_(rows, math.inf)
        self.most.masked_fill_(rows, 0)
        self.value.masked_fill_(rows, 0)
        self.missed = self.missed.to(rows.device) | rows.reshape(-1)


class Joint(nn.Module):
    def __init__(
        self, networks: Mapping[str, nn.Module], unknowns: Unknowns,
        settings: Optional[Mapping[str, Mapping]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Joint, self).__init__()

        # モデルごとの設定 (固定するか, どのモデルを追いかけるか, どのモデル
        # を調整の前の状態で呼ぶか) を保存
        self.views = {name: item["of"] for name, item in (
            settings or {}
        ).items() if (item or {}).get("of")}
        settings = {name: dict((settings or {}).get(name) or {})
                    for name in networks}
        self.follows = {
            name: (item["follows"], float(item.get("rate", 0.01)))
            for name, item in settings.items() if item.get("follows")
        }

        # 固定したモデルは, 学習で変わらないので保存と更新の対象にしない
        self.fixed = {name: network.requires_grad_(False).eval()
                      for name, network in networks.items()
                      if settings[name].get("frozen")}
        self.networks = nn.ModuleDict({
            name: network for name, network in networks.items()
            if name not in self.fixed
        })
        self.unknowns = unknowns

        # 満たす式の名前と, その乗数の入れ物を用意 (再開できるように一緒に
        # 保存する. 名前には . も使えるように, 乗数は番号で持つ)
        self.conditions: list[str] = []
        self.multipliers = nn.ModuleList()

        # 学習しながら強さを決める条件をまとめたもの (使わない課題では None)
        self.holds: Optional["Holds"] = None

        # 追いかけるモデルは, 相手と同じ重みから始める
        for name, (leader, _) in self.follows.items():
            follower = self.networks[name].requires_grad_(False)
            follower.load_state_dict(self.networks[leader].state_dict())

    @property
    def callables(self) -> dict:
        """
        式から呼べる全てのモデルを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        networks: dict
            名前からモデル
        """
        networks = {**dict(self.networks.items()), **self.fixed}
        networks.update({name: WithoutLora(networks[owner])
                         for name, owner in self.views.items()})

        return networks

    @property
    def pressures(self) -> dict:
        """
        満たす式の名前から, 条件ごとの乗数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        pressures: dict
            名前から乗数 (乗数を使わない式は入らない)
        """
        pressures = dict(zip(self.conditions, self.multipliers))

        return pressures

    @torch.no_grad()
    def follow(self) -> None:
        """
        追いかけるモデルの重みを, 相手の今の重みに少しだけ近づける関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        for name, (leader, rate) in self.follows.items():
            pairs = zip(self.networks[name].state_dict().values(),
                        self.networks[leader].state_dict().values())
            for old, new in pairs:
                if old.is_floating_point() or old.is_complex():
                    old.lerp_(new, rate)
                else:
                    old.copy_(new)

    def movable(self, names: Optional[Iterable[str]] = None) -> list:
        """
        名前のモデルと求める値の, 学習するパラメータを返す関数

        Parameters
        ----------
        names: Optional[Iterable[str]] = None
            名前 (None なら全て)

        Returns
        ----------
        params: list
            学習するパラメータ
        """
        if names is None:
            params = list(self.parameters())
        else:
            params = []
            for name in names:
                params += (
                    list(self.networks[name].parameters())
                    if name in self.networks else [self.unknowns.scaled[name]]
                )
        params = [param for param in params if param.requires_grad]

        return params


class Points:
    def __init__(
        self, places: Mapping[str, Mapping], count: int, batches: int,
        split: Optional[str] = None, draw: int = 0
    ):
        # 座標の範囲と列の数, 1 回に引く点の数, 引く回数を保存
        self.places = dict(places)
        self.count = count
        self.batches = batches

        # 毎回同じ点にする場合の分割の名前と乱数の番号を保存 (名前が None なら学
        # 習の乱数で引く)
        self.split = split
        self.draw = draw

    def __len__(self) -> int:
        """
        1 エポックに引く回数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: int
            引く回数
        """
        return self.batches

    def __iter__(self) -> Iterator[dict]:
        """
        範囲の中から一様に引いた点を, 順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        points: Iterator[dict]
            座標の名前から (点の数, 列の数) の値 (座標が無ければ空の辞書)
        """
        generator = None
        if self.split is not None:
            generator = generator_of(f"points {self.split}", self.draw)
        for _ in range(self.batches):
            yield {
                name: item["low"] + (item["high"] - item["low"]) * torch.rand(
                    self.count, item["size"], generator=generator
                ) for name, item in self.places.items()
            }

    def samples(self) -> list[dict]:
        """
        件数の違う回を, 1 回ずつ返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        samples: list[dict]
            始めの回 (どの回も同じ件数)
        """
        samples = [next(iter(self))]

        return samples

    def even(self) -> dict:
        """
        式の値を学習の前に調べるときに使う, 1 回分の点を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batch: dict
            始めの回の点 (どの回も同じ範囲から引く)
        """
        batch = self.samples()[0]

        return batch

    def glance(self, count: int) -> Iterator[dict]:
        """
        値の大きさを学習の前に測るときに使う点を, 順に返す関数

        Parameters
        ----------
        count: int
            点の数の目安

        Returns
        ----------
        batches: Iterator[dict]
            1 回分ずつの点
        """
        for _ in range(math.ceil(count / self.count)):
            yield self.even()

    def rest(self) -> Iterator[dict]:
        """
        even で値が変わらなかったときに, 続けて調べる値を順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict]
            空 (データの件が無い)
        """
        yield from ()

    def spans(self) -> Iterator[dict]:
        """
        件を順に調べるときの値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict]
            空 (データの件が無い)
        """
        yield from ()


class Batch(dict):
    # 名前から 1 回分の値を引く辞書. 1 枚のグラフを 1 件とするデータでは, 頂点
    # や辺の数が値の長さになり, 長さから件数が分からないので, 選んだ件の番号も
    # 持つ
    def __init__(
        self, values: Mapping[str, Any], index: torch.Tensor,
        numbered: Optional[Mapping[str, Any]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Batch, self).__init__(values)

        # 選んだ件の番号と, 1 回に渡した中での位置を指す番号の入れ物を保存
        self.index = index
        self.numbered = dict(numbered or {})

    def to(self, device: torch.device) -> "Batch":
        """
        値を学習の機器に移す関数

        Parameters
        ----------
        device: torch.device
            移す機器

        Returns
        ----------
        moved: Batch
            移した 1 回分の値
        """
        moved = Batch(move_to_device(dict(self), device), self.index,
                      self.numbered)

        return moved

    def renewed(self, values: Mapping[str, Any]) -> "Batch":
        """
        値を作り替えても, 選んだ件の番号を残す関数

        Parameters
        ----------
        values: Mapping[str, Any]
            作り替えた 1 回分の値

        Returns
        ----------
        made: Batch
            作り替えた値と, 選んだ件の番号
        """
        # 位置を指す番号も作り替えていれば, 元の入れ物からは取り直せない
        numbered = {name: value for name, value in self.numbered.items()
                    if values.get(name) is self[name]}
        made = Batch(values, self.index, numbered)

        return made


def batch_count(batch: Mapping) -> int:
    """
    1 回に渡した件数を返す関数

    Parameters
    ----------
    batch: Mapping
        引いた点とデータ

    Returns
    ----------
    count: int
        データの件数か, データが無ければ点の数 (何も渡さない課題では 1)
    """
    count = 1
    if isinstance(batch, Batch):
        count = len(batch.index)
    elif batch:
        count = len(next(iter(batch.values())))

    return count


def points_inside(value: Any) -> bool:
    """
    1 回に渡した中での位置を指す番号の入れ物かを返す関数

    つなげたグラフの辺の両端は, 選んだグラフをつなげた後の頂点の位置を指す.
    何回かに分けて選ぶと, 1 度に選んだときと違う番号になるので見分けられる

    Parameters
    ----------
    value: Any
        件ごとの値 (tensor か入れ物)

    Returns
    ----------
    inside: bool
        分けて選ぶと番号が変わる入れ物なら True
    """
    if isinstance(value, torch.Tensor) or len(value) < 2:
        return False
    order = torch.arange(min(len(value), INSPECTED))
    if value[order[:1]].is_floating_point():
        return False
    whole = value[order]
    halves = [value[index] for index in order.tensor_split(2)]
    alike = all(half.shape[1:] == whole.shape[1:] for half in halves)
    inside = alike and not torch.equal(whole, torch.cat(halves))

    return inside


class Batches:
    # データを 1 回分ずつ渡すもの. 値は, 件ごとに並べた tensor か, len() で
    # 件数を返し, 番号の tensor で選んだ件をつなげて返す入れ物. 大きさの違う
    # グラフは, 頂点と辺の表をつなげたまま入れ物で渡す
    def __init__(
        self, tensors: Mapping[str, Any], size: int, shuffle: bool,
        turns: int = 1
    ):
        # 件ごとの値, 1 回に渡す件数, 並べ替えるか, 1 エポックに全ての件を渡す
        # 回数を保存
        self.tensors = dict(tensors)
        self.size = size
        self.shuffle = shuffle
        self.turns = turns

        # 件数と, 学習で最後に 1 件だけ余るかを保存. 1 件ではモデルの
        # BatchNorm が計算できないので, 余った件はその回だけ使わない
        self.count = len(next(iter(self.tensors.values())))
        self.numbered = {name: value for name, value in self.tensors.items()
                         if points_inside(value)}
        self.lone = shuffle and size > 1 and self.count > size and (
            self.count % size == 1
        )

    def __len__(self) -> int:
        """
        1 エポックに渡す回数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: int
            渡す回数
        """
        batches = math.ceil(self.count / self.size) - int(self.lone)

        return batches * self.turns

    def __iter__(self) -> Iterator[dict]:
        """
        名前を付けたデータを, 決めた件数ずつ返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict]
            名前から, 選んだ件の値
        """
        for _ in range(self.turns):
            order = (
                torch.randperm(self.count) if self.shuffle
                else torch.arange(self.count)
            )
            if self.lone:
                order = order[:-1]
            for index in order.split(self.size):
                yield self.picked(index)

    def picked(self, index: torch.Tensor) -> Batch:
        """
        番号で選んだ件の値を返す関数

        Parameters
        ----------
        index: torch.Tensor
            件の番号

        Returns
        ----------
        batch: Batch
            名前から, 選んだ件の値
        """
        batch = Batch({name: value[index]
                       for name, value in self.tensors.items()}, index,
                      self.numbered)

        return batch

    def samples(self) -> list[dict]:
        """
        件数の違う回を, 1 回ずつ返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        samples: list[dict]
            始めの回と, 件数が少なければ最後の回. 長さの違う列があれば,
            列ごとに一番短い 1 件 (長さも件数も違う回の代わり) を最後に足す
        """
        rest = 0 if self.lone else self.count % self.size
        order = torch.arange(self.count)
        parts = [order[:self.size]]
        if rest and self.count > self.size:
            parts.append(order[self.count - rest:])
        samples = [self.picked(index) for index in parts]
        if any(isinstance(value, Padded) for value in self.tensors.values()):
            samples.append(Batch({
                name: value.shortest() if isinstance(value, Padded)
                else value[order[:1]] for name, value in self.tensors.items()
            }, order[:1], self.numbered))

        return samples

    def even(self) -> Batch:
        """
        式の値を学習の前に調べるときに使う, 1 回分の値を返す関数

        始めの回だけを見ると, 時刻や値の順に並んだデータでは, 始めの方の件だけ
        で全体を決めつけてしまう

        Parameters
        ----------
        None

        Returns
        ----------
        batch: Batch
            全体から同じ間隔で選んだ件 (1 回に渡す件数と同じ数)
        """
        index = torch.linspace(0, self.count - 1, min(self.size, self.count),
                               dtype=torch.float64)
        batch = self.picked(index.round().long())

        return batch

    def glance(self, count: int) -> Iterator[Batch]:
        """
        値の大きさを学習の前に測るときに使う件を, 順に返す関数

        Parameters
        ----------
        count: int
            件の数の上限

        Returns
        ----------
        batches: Iterator[Batch]
            全体から同じ間隔で選んだ件を, 1 回に渡す件数までに分けた値. 件と 1 つ
            ずつ対応する値を選べるように, 小分けに渡さない課題では全ての件
        """
        if self.size >= self.count:
            yield self.even()
            return
        index = torch.linspace(0, self.count - 1, min(count, self.count),
                               dtype=torch.float64).round().long()
        for part in index.split(self.size):
            yield self.picked(part)

    def rest(self) -> Iterator[Batch]:
        """
        even で値が変わらなかったときに, 続けて調べる値を順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[Batch]
            全ての件を分けた値 (even が全ての件なら空). 最後の回だけ件数が少な
            いと計算できない式があるので, どの回も同じ件数にする
        """
        if self.count > self.size:
            yield from self.spans(max(self.size, CHUNK))

    def spans(self, size: Optional[int] = None) -> Iterator[Batch]:
        """
        全ての件を, 並べ替えずに, 同じ件数ずつ返す関数

        Parameters
        ----------
        size: Optional[int] = None
            1 回の件数 (None なら, 学習で 1 回に渡す件数)

        Returns
        ----------
        batches: Iterator[Batch]
            件を分けた値. 最後の回は, 件数がそろうように前の回と重ねる
        """
        size = min(size or self.size, self.count)
        for start in range(0, self.count, size):
            start = min(start, self.count - size)
            yield self.picked(torch.arange(start, start + size))


class Mixed:
    def __init__(self, batches: Batches, points: Points):
        # データを順に返すものと, その 1 回ごとに引く点を保存
        self.batches = batches
        self.points = points

    def __len__(self) -> int:
        """
        1 エポックに渡す回数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: int
            データを渡す回数
        """
        return len(self.batches)

    def __iter__(self) -> Iterator[dict]:
        """
        データの件と, 範囲から引いた点を組にして返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[dict]
            名前から値 (データの件数と点の数は違ってよい)
        """
        for batch, points in zip(self.batches, self.points):
            yield Batch({**batch, **points}, batch.index, batch.numbered)

    def samples(self) -> list[dict]:
        """
        件数の違う回を, 1 回ずつ返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        samples: list[dict]
            始めの回と, 件数が少なければ最後の回
        """
        points = self.points.samples()[0]
        samples = [Batch({**batch, **points}, batch.index, batch.numbered)
                   for batch in self.batches.samples()]

        return samples

    def even(self) -> Batch:
        """
        式の大きさを測るときに使う, 1 回分の値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batch: Batch
            データの全体から同じ間隔で選んだ件と, 始めの回の点
        """
        points, batch = self.points.even(), self.batches.even()
        batch = Batch({**batch, **points}, batch.index, batch.numbered)

        return batch

    def glance(self, count: int) -> Iterator[Batch]:
        """
        値の大きさを学習の前に測るときに使う値を, 順に返す関数

        Parameters
        ----------
        count: int
            件の数の上限

        Returns
        ----------
        batches: Iterator[Batch]
            データの全体から同じ間隔で選んだ件と, 始めの回と同じ範囲の点
        """
        for batch in self.batches.glance(count):
            yield Batch({**batch, **self.points.even()}, batch.index,
                        batch.numbered)

    def spans(self) -> Iterator[Batch]:
        """
        全ての件を, 並べ替えずに, 1 回に渡す件数ずつ返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batches: Iterator[Batch]
            データの件と, 始めの回と同じ範囲の点
        """
        for batch in self.batches.spans():
            yield Batch({**batch, **self.points.even()}, batch.index,
                        batch.numbered)


def paired(
    value: Union[float, torch.Tensor]
) -> Union[complex, torch.Tensor]:
    """
    実部と虚部が同じ複素数を作る関数

    Parameters
    ----------
    value: Union[float, torch.Tensor]
        実部と虚部にする数

    Returns
    ----------
    paired: Union[complex, torch.Tensor]
        複素数
    """
    if torch.is_tensor(value):
        return torch.complex(value, value)

    return complex(value, value)


def beyond(
    value: torch.Tensor, low: Limit, high: Limit
) -> torch.Tensor:
    """
    下限か上限の片方だけを書いた値を, その内側に移す関数

    Parameters
    ----------
    value: torch.Tensor
        標準正規分布から引いた値
    low: Limit
        下限 (書いていなければ None)
    high: Limit
        上限 (書いていなければ None)

    Returns
    ----------
    moved: torch.Tensor
        下限以上か, 上限以下の値 (どちらも無ければ, 渡した値のまま)
    """
    moved = value
    if low is not None:
        moved = low + value.abs()
    elif high is not None:
        moved = high - value.abs()

    return moved
