# 学習の間に 1 度も動かなかった求める値と, その理由を調べる部分. 学習に使う件に出て
# こない種類の係数などは, 始めの値のまま結果の表に並び, 求めた値と見分けられない. 理
# 由は, 学習の後に値を変えて式を計算し直して見分ける
from itertools import product
import math
from time import perf_counter
from typing import (
    TYPE_CHECKING, Any, Collection, Iterable, Mapping, NamedTuple, Optional,
    Sequence
)

import torch

from ml_found.compose.checks import number_of, untouched
from ml_found.compose.definition import learned_models
from ml_found.compose.labels import first_number
from ml_found.compose.parts import Unknowns
from ml_found.compose.penalties import is_penalty
from ml_found.compose.streams import generator_of
from ml_found.compose.stuck import amounts_of, is_equal
from ml_found.utils.batch import move_to_device

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 文に名前か番号を並べる数の上限
SHOWN = 5

# 理由を調べるときに, 始めの値の代わりに引く値の組の数の上限と, かける秒数の上限
DRAWS = 8
SECONDS = 20.0

# 引いた値の組に足す, 範囲の下の端と上の端の近くの値 (範囲を -1 から 1 に直した値).
# min(計算した値, 上限) のように, 端の近くだけで効く値は, 引いた値では当たらないこ
# とがある
SIDES = (-0.9, 0.9)

# 始めの値のすぐ近くを見るために, 引いた値の方へずらす割合と, 引いた値で勾配が出た要
# 素のうち, ずらすだけで勾配が出た要素がこの割合より多ければ, ちょうど始めの値の所だ
# け勾配が 0 とみなす割合. 要素が多いと, 0 に切れた値の中にも, たまたま境目のすぐ近く
# の要素がある
NUDGE, MOSTLY = 1e-3, 0.5

# 例に出す始めの値を探すときに, 書いた始めの値を範囲の内側へずらす幅 (範囲を -1 か
# ら 1 に直した値. 範囲の 1 割にあたる)
SHIFT = 0.2

# ずらす向きの組を全て試す, 一緒にずらす値の数の上限
PAIRED = 3

# 例に出す始めの値から進めて, 小さくする値が下がるかを見るときの, 1 回に進める幅 (範
# 囲を -1 から 1 に直した値) と回数. 範囲の端から端まで進める
PACE, PACES = 0.05, 40

# 始めの値が近くで一番良いかを見るために, 引いた値の方へずらす割合. 山の底では式の値
# の変わり方が幅の 2 乗で小さくなるので, 単精度でも差が出るように, NUDGE より広くする
STEP = 0.02

# 始めの値より小さくする値が下がる値を探すときに, 始めの値から引いた値までの間も調べ
# る組の数と, 式の値が変わり始める所を半分ずつ狭めて探す回数と, その先で調べる割合.
# 引いた値は行き過ぎて, かえって悪くなることがある
PATHS, HALVES, BEYOND = 4, 10, (0.0, 0.01, 0.05)
WITHIN = (0.25, 0.5, 0.75)

# 小さくする値が下がったとみなす, 今の値に対する割合. 単精度の丸めでも, 値の組を変え
# ると終わりの桁が変わる
LOWER = 1e-6

# 条件をもう守れているとみなす, 引いた値で一番大きく破った量に対する, 今の破った量の
# 割合. 合計を 1 にする条件などでは, 単精度の丸めの分だけ, ちょうど 0 にはならない
KEPT = 1e-4

# 動かなかった理由. 式が値を使っていない, 使っていてもどの値でも式の値が同じ, もう守
# れている条件か罰の式にしか使っていない, 始めの値が近くでは一番良い, ちょうど始めの
# 値の所だけ勾配が 0, 始めの値のまわりで勾配が 0, 式の値は変わるのにどこでも勾配が 0,
# 勾配はあるのに動かなかった, 分からない. 評価の表にも書くので, 名前を変えるときは読
# む側も合わせる
UNUSED, IDLE, MET, BEST, POINT, CUT, FLAT, PULLED, UNKNOWN = (
    "unused", "idle", "met", "best", "point", "cut", "flat", "pulled",
    "unknown"
)

# 始めの値のまわりで勾配が 0 でも, 試したほかの値で良くならなかった理由. 同じ良さの値
# があれば 1 つに決まらない. 悪くなる値しか無ければ, いくつか試しただけでは, 決まるか
# 決まらないかを言えない
FREE, LEAST = "free", "least"

# 始めの値を変えなくてよい理由
RIGHT = (MET, BEST, FREE, LEAST)

# 試した値で良くならなかった値の, 名前の後に続く文
TRIED = (
    "は、学習の間に 1 度も動かず、始めの値のままです。ほかの値をいくつか試しました"
    "が、小さくする値は今より良くなりませんでした。"
)

# どの値でも式の値が変わらないときの, 名前の後に続く文
SAME = (
    "は、学習の間に式の値を 1 度も変えなかったので、始めの値のままです。求めた値と"
    "しては使えません。"
)

# 始めの値がたまたま答えになっている値もあるので, 使えないとは言い切らない
UNSURE = (
    "は、学習の間に 1 度も動かず、始めの値のままです。始めの値がもう答えになってい"
    "るときのほかは、求めた値としては使えません。"
)

# 理由ごとの, 名前の後に続く文
MESSAGES = {
    UNUSED: SAME + (
        "学習に使う件に出てこない種類の値や、式で使わない番号の値で起きます。"
    ),
    IDLE: SAME + (
        "式では使っていますが、範囲の中のほかの値をいくつか試しても、式の値は変わり"
        "ませんでした。0 を掛けて消している値や、relu、max、min などでいつも選ばれな"
        "い値で起きます。"
    ),
    MET: (
        "は、もう守れている条件か、relu などで書いた罰がもう 0 の式にしか使っていな"
        "いので、学習の間に動かず、始めの値のままです。始めの値のままで、条件を守れて"
        "います。"
    ),
    BEST: (
        "は、始めの値から少し動かすと式の値が悪くなるので、学習の間に動かず、始めの"
        "値のままです。始めの値が、近くでは一番良い値です。"
    ),
    POINT: UNSURE + (
        "ちょうど始めの値の所だけ、勾配が 0 でした。0 どうしを掛けている所などで起"
        "きます。"
    ),
    CUT: UNSURE + (
        "始めの値のまわりでは、勾配が 0 でした。relu や max で 0 に切れている所や、"
        "sigmoid や softmax が 0 か 1 に張り付いている所で起きます。"
    ),
    FREE: TRIED + (
        "今と変わらない値もあったので、この値は、この式からは 1 つに決まりません。求"
        "めた値としては使えません。"
    ),
    LEAST: TRIED + "今の値のままで構いません。",
    FLAT: UNSURE + (
        "ほかの値に変えると式の値は変わりますが、勾配は 0 のままでした。大小の比べ"
        "や四捨五入、番号を選ぶ計算にだけ使う値で起きます。どれにも当てはまらなけれ"
        "ば、動かなかった理由は分かりません。"
    ),
    PULLED: UNSURE + (
        "勾配は 0 ではないので、動かなかった理由は分かりません。exp や sigmoid に大"
        "きな値を渡して、勾配がとても小さくなっていないかと、学習率が小さ過ぎないか"
        "を確認してください。"
    ),
    UNKNOWN: UNSURE + (
        "学習に使う件に出てこない種類の値や、式で使わない番号の値、relu や max など"
        "で 0 に切れている値で起きます。どれに当たるかは分かりませんでした。"
    )
}

# ほかの始めの値からなら動くときの直し方. 始めの値を書いたか, 引いたかで違う
SHIFTED = (
    "ほかの値からなら動くので、動かすには、書いた始めの値を消すか、少しずらしてくだ"
    "さい。"
)
WRITTEN = (
    "ほかの値からなら動くので、動かすには、書いた始めの値を変えるか、0 に切れない式"
    "にしてください。"
)
DRAWN = (
    "ほかの値からなら動くので、動かすには、勾配が 0 にならない所から始まるように範囲"
    "か始めの値を決めるか、0 に切れない式にしてください。"
)


# relu で 0 に切れた値に掛ける値のように, ほかの求める値が動かないので動かなかった値
LED = UNSURE + (
    "この値だけをほかの値に変えても、勾配は 0 のままでした。{0} も変えると動くの"
    "で、{0} を先に直してください。"
)


class Unmoved(NamedTuple):
    # 動かなかった値と理由を伝える文と, 評価の表の行 (どちらも, 無ければ空)
    note: str
    rows: list[dict[str, Any]]


class Still(NamedTuple):
    # 動かなかった要素 (True) と, その理由と, この値だけを変えても勾配が出るかと, 勾
    # 配が出ることを確かめた始めの値 (元の単位. 1 つの数の値だけ. 無ければ None)
    name: str
    marks: torch.Tensor
    reason: str
    alone: bool = False
    works: Optional[float] = None


class Rules(NamedTuple):
    # 条件の名前から, 始めの値より破ったとみなす境の量と, 始めの値でもう守れている条件
    # の名前
    limits: dict[str, float]
    kept: frozenset


class Look:
    # 1 つの求める値の, 動かなかった要素と, 調べて分かったこと
    def __init__(self, marks: torch.Tensor, held: torch.Tensor, alone: bool):
        # 動かなかった要素と, そのうち範囲の端にある要素と, 値を変えると勾配が出た要
        # 素を保存
        self.marks, self.held = marks, held
        self.sloped = torch.zeros_like(marks)

        # 理由 (分かるまでは None), 勾配の出ない要素も計算に使っているか, その値で式
        # の値が変わるか, 残りの件を調べなくても理由が決まったかを保存
        self.reason: Optional[str] = None
        self.used = self.changed = self.settled = False

        # 動かなかったほかの値を変えずに, この値だけを変えても勾配が出たかを保存 (ほ
        # かに動かなかった値が無ければ, 調べずに True)
        self.alone = alone

        # もう守れている条件か罰の式にしか使っていないかと, 始めの値が近くでは一番良い
        # かと, 試したほかの値では良くならないか (どれも, 調べるまでは None) と, 小さく
        # する値が今と変わらなかった組の番号と, 今より良くなることを確かめた始めの値を
        # 保存
        self.met: Optional[bool] = None
        self.best: Optional[bool] = None
        self.least: Optional[bool] = None
        self.ties: Optional[frozenset] = None
        self.works: Optional[float] = None

    @property
    def rest(self) -> torch.Tensor:
        """
        値を変えても勾配が出ていない要素を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        rest: torch.Tensor
            要素ごとに, 出ていなければ True
        """
        rest = self.marks & ~self.sloped

        return rest

    @property
    def wrong(self) -> bool:
        """
        始めの値のままでは良くないかもしれない要素が残っているかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        wrong: bool
            条件や範囲の端が止めている値と, もう守れているか一番良い値では False
        """
        wrong = bool(self.marks.any()) and not (self.met or self.best)

        return wrong

    def release(self, stopped: torch.Tensor) -> None:
        """
        範囲の端や条件が止めている要素を, 動かなかった要素から除く関数

        Parameters
        ----------
        stopped: torch.Tensor
            要素ごとに, 止めていれば True

        Returns
        ----------
        None
        """
        self.marks = self.marks & ~stopped

    def add(self, near: torch.Tensor, far: torch.Tensor) -> None:
        """
        値を変えて求めた勾配から, 理由を決める関数

        Parameters
        ----------
        near: torch.Tensor
            要素ごとに, 始めの値から少しずらすと勾配が出たら True
        far: torch.Tensor
            要素ごとに, 引き直した値で勾配が出たら True

        Returns
        ----------
        None
        """
        found = (near | far) & self.marks
        if self.reason is None and found.any():
            self.reason = POINT if int((near & self.marks).sum()) > (
                MOSTLY * int(found.sum())
            ) else CUT
        self.sloped |= found

    def told(self, name: str, finished: bool) -> list[Still]:
        """
        動かなかった要素を, 理由ごとに分けて返す関数

        Parameters
        ----------
        name: str
            求める値の名前
        finished: bool
            学習に使う全ての件を調べたか

        Returns
        ----------
        told: list[Still]
            理由ごとの要素
        """
        reason = self.reason or (
            (FLAT if self.changed else IDLE) if self.used
            else UNUSED if finished else UNKNOWN
        )
        if self.met and reason in (POINT, CUT, FLAT):
            reason = MET
        elif self.best and reason == POINT:
            reason = BEST
        elif self.least and reason == CUT and finished:
            reason = FREE if self.ties else LEAST
        if reason == UNKNOWN:
            # 端にある要素は, 外へ動こうとしているだけのことが多い
            self.marks = self.marks & ~self.held
        if not self.marks.any():
            told = []
        elif self.reason and finished and not (
            self.settled or self.used
        ) and self.rest.any():
            # 残りの要素は, どの件の計算にも使っていない
            told = [Still(name, self.sloped, reason, self.alone, self.works),
                    Still(name, self.rest, UNUSED)]
        else:
            told = [Still(name, self.marks, reason, self.alone, self.works)]

        return told


def beginning_of(unknowns: Unknowns) -> dict[str, torch.Tensor]:
    """
    学習を始める直前の求める値を写す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前から, 範囲を直した値
    """
    values = {name: value.detach().clone()
              for name, value in unknowns.scaled.items()}

    return values


def at_ends(
    unknowns: Unknowns, name: str, value: torch.Tensor
) -> torch.Tensor:
    """
    範囲の端にある要素を調べる関数

    端で始めた値は, 端の外へ動こうとしている間も, 端から動かない. 勾配が 0 で動かな
    かったのかは, 今の値で勾配を求めて見分ける

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    name: str
        名前
    value: torch.Tensor
        範囲を直した値

    Returns
    ----------
    held: torch.Tensor
        要素ごとに, 端にあれば True (複素数は, 実部か虚部のどちらかが端のとき)
    """
    low, high = unknowns.ends(name, value.device) \
        if name in unknowns.loose() else (-1.0, 1.0)
    held = torch.zeros(value.shape, dtype=torch.bool, device=value.device)
    for part in (value.real, value.imag) if value.is_complex() else (value,):
        if low is not None:
            held |= part <= low
        if high is not None:
            held |= part >= high

    return held


def unmoved_values(
    composer: "Composer", before: Mapping[str, torch.Tensor],
    loader: Iterable[Mapping[str, Any]]
) -> Unmoved:
    """
    学習で 1 度も動かなかった求める値と理由を, 伝える文と表の行にする関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    before: Mapping[str, torch.Tensor]
        学習を始める直前の値 (beginning_of の結果)
    loader: Iterable[Mapping[str, Any]]
        学習用の値を順に返すもの

    Returns
    ----------
    unmoved: Unmoved
        文と行 (無ければ, どちらも空)
    """
    marks = still_marks(composer, before, ends=True)
    found = reasons_of(composer, marks, loader) if marks else []
    if not found:
        return Unmoved("", [])
    unknowns, parts, rows = composer.model.unknowns, {}, []
    first = "、".join(still.name for still in found
                     if still.alone and still.reason not in RIGHT)
    for still in found:
        name, message = still.name, MESSAGES[still.reason]
        led = bool(still.reason in (POINT, CUT) and first and not still.alone)
        if led:
            message = LED.format(first)
        elif still.reason in (POINT, CUT):
            message += DRAWN if name not in unknowns.begun else (
                SHIFTED if still.reason == POINT else WRITTEN
            )

        # 全ての要素が動かなかった値は, 名前だけを書く
        text = "" if still.marks.all() else (
            still_text(unknowns, name, still.marks)
        )
        parts.setdefault(message, {})[name] = text
        rows.append({
            "name": name, "part": text.strip(), "reason": still.reason,
            "led": led, "begun": name in unknowns.begun,
            "start": number_of(unknowns.settings[name].get("start")),
            "works": None if led else still.works
        })
    note = "".join(f"求める値の {listed(texts)}{message}"
                   for message, texts in parts.items())
    composer.logger.warning(note)

    return Unmoved(note, rows)


def listed(texts: Mapping[str, str]) -> str:
    """
    求める値の名前と, 動かなかった要素を並べる関数

    Parameters
    ----------
    texts: Mapping[str, str]
        名前から, 要素を表す文 (全ての要素なら空)

    Returns
    ----------
    text: str
        例: 「a、b 」「a の 鉄、銅 と b の 番号 3 」
    """
    items = [f"{name} の{text}" if text else f"{name} "
             for name, text in texts.items()]
    mark = " と " if any(texts.values()) else "、"
    text = mark.join([*(item.rstrip() for item in items[:-1]), items[-1]])

    return text


def still_marks(
    composer: "Composer", before: Mapping[str, torch.Tensor],
    ends: bool = False
) -> dict[str, torch.Tensor]:
    """
    学習で 1 度も動かなかった要素を, 求める値ごとに調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    before: Mapping[str, torch.Tensor]
        学習を始める直前の値
    ends: bool = False
        範囲の端で始めて, 端のままの要素も含めるか

    Returns
    ----------
    marks: dict[str, torch.Tensor]
        名前から, 要素ごとに, 動かなかったら True (動かなかった要素のある名前だけ.
        始めの値の違う組を並べたときは, 答えにした組). 1 度も更新していない学習
        と, 始めの解に戻した学習では空
    """
    unknowns, marks = composer.model.unknowns, {}
    if not composer.global_step or composer.final_weights == "begin":
        return {}
    for name, begun in before.items():
        value = unknowns.scaled[name].detach()
        still = value == begun.to(value.device)
        if not ends:
            still &= ~at_ends(unknowns, name, value)
        if composer.starts is not None:
            # 1 つ目の軸は, 始めの値の違う組
            still = still[int(unknowns.leader)]

        # データの 1 件ごとの値は, 一部だけが動かないことを伝える表にならない
        told = still.all() if unknowns.settings[name].get("each") \
            else still.any()
        if still.numel() and told and is_driven(composer, name):
            marks[name] = still

    return marks


def is_driven(composer: "Composer", name: str) -> bool:
    """
    求める値を, 0 より大きい学習率で動かしたかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    name: str
        名前

    Returns
    ----------
    driven: bool
        動かしたなら True. 学習の終わりに 0 まで下げる課題では, 始めの学習率を見る
    """
    value = composer.model.unknowns.scaled[name]
    driven = any(
        group.get("initial_lr", group["lr"]) > 0
        for group in composer.optimizer.param_groups
        if any(param is value for param in group["params"])
    )

    return driven


def reasons_of(
    composer: "Composer", marks: Mapping[str, torch.Tensor],
    loader: Iterable[Mapping[str, Any]]
) -> list[Still]:
    """
    動かなかった理由を, 値を変えて式を計算し直して見分ける関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    marks: Mapping[str, torch.Tensor]
        名前から, 要素ごとに, 動かなかったら True
    loader: Iterable[Mapping[str, Any]]
        学習用の値を順に返すもの

    Returns
    ----------
    reasons: list[Still]
        求める値と理由ごとの, 動かなかった要素
    """
    composition, joint = composer.composition, composer.model
    values = {name: value.detach() for name, value
              in joint.unknowns.scaled.items()}
    if composer.starts is not None:
        values = {name: value[int(joint.unknowns.leader)]
                  for name, value in values.items()}

    # 0 どうしを掛けた値は, 片方だけを変えても勾配が 0 のままなので, 動かなかった値を
    # 全て同時に引き直す
    draws = [joint.unknowns.draw(generator_of("unmoved", seed))
             for seed in range(DRAWS)]
    draws += [sided(joint.unknowns, draws[0], side) for side in SIDES]
    tried = [{**values, **{
        name: torch.where(still, draw[name].to(still.device), values[name])
        for name, still in marks.items()
    }} for draw in draws]
    looks = {name: Look(still, still & at_ends(
        joint.unknowns, name, values[name]
    ), len(marks) == 1) for name, still in marks.items()}
    limit, finished = perf_counter() + SECONDS, False
    try:
        with untouched(joint):
            joint.eval()
            for batch in loader:
                look_at(composer, composition.prepared(
                    joint, move_to_device(batch, composer.device),
                    generator_of("trial")
                ), looks, values, tried, limit)
                if all(look.settled for look in looks.values()) or (
                    perf_counter() > limit
                ):
                    break
            else:
                finished = True
    except (RuntimeError, ValueError):
        # 引き直した値では計算できない式や, メモリが足りない課題でも, 学習の結果は残
        # す
        composer.logger.debug("動かなかった理由の計算に失敗", exc_info=True)
    reasons = [still for name, look in looks.items()
               for still in look.told(name, finished)]

    return reasons


def sided(
    unknowns: Unknowns, draw: Mapping[str, torch.Tensor], side: float
) -> dict[str, torch.Tensor]:
    """
    引いた値の組を, 全て範囲の端の近くの値に替える関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    draw: Mapping[str, torch.Tensor]
        引いた値の組
    side: float
        替える値 (範囲を -1 から 1 に直した値)

    Returns
    ----------
    values: dict[str, torch.Tensor]
        名前から値 (範囲の片側か両側が無い値は, 引いた値のまま)
    """
    loose = unknowns.loose()
    values = {name: value if name in loose else torch.full_like(
        value, complex(side, side) if value.is_complex() else side
    ) for name, value in draw.items()}

    return values


def look_at(
    composer: "Composer", made: Mapping[str, Any], looks: Mapping[str, Look],
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], limit: float
) -> None:
    """
    1 回分の値で, 動かなかった要素の勾配と, 計算に使っているかを調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    looks: Mapping[str, Look]
        名前から, 分かったこと (書き足す)
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    limit: float
        調べるのをやめる時刻 (1 組目は, 過ぎていても調べる)

    Returns
    ----------
    None
    """
    base = amounts(composer, made, values)

    # ほかの値では良くならないとみなすのは, 全ての件で確かめた後
    waiting = [name for name, look in looks.items() if look.least]

    # 使っていない値の勾配は 0 なので, 勾配は使っている値だけで求める
    hits = {name: look for name, look in looks.items()
            if not look.settled and name not in waiting
            and is_used(composer, made, name, look.rest, values, tried[0],
                        base)}
    if not hits and not waiting:
        return
    near = {name: value + NUDGE * (tried[0][name] - value)
            for name, value in values.items()}
    rules = rules_of(composer, made, values, tried)
    now, close = (slopes_of(composer, made, item, rules)
                  for item in (values, near))
    far = {name: torch.zeros_like(look.marks) for name, look in hits.items()}
    for item in tried:
        slopes = slopes_of(composer, made, item, rules)
        far = {name: found | slopes[name] for name, found in far.items()}
        if all(bool((far[name] & look.marks).any())
               for name, look in hits.items()) or perf_counter() > limit:
            break
    for name, look in hits.items():
        # 範囲の端の外へ動こうとしている要素と, ちょうど守っている条件が止めている要素
        # は, 勾配が 0 でなくても, 動かないのが正しい
        look.release(look.held & now[name])
        if look.marks.any():
            look.release(gripped(composer, made, name, values, rules))
        if not look.marks.any():
            look.settled = True
            continue
        if bool((now[name] & look.marks).any()):
            look.reason, look.settled = PULLED, True
            continue
        look.add(close[name], far[name])

        # softmax に渡す値のように, 範囲の端がもう一番良く, 勾配が 0 に張り付いた値.
        # 一緒に動かしても良くならないので, 端にない要素も伝えない
        if look.reason == CUT and bool((look.held & look.marks).any()) and (
            is_least(composer, made, name, values, tried, limit)
        ):
            look.release(look.marks)
            look.settled = True
            continue
        if look.met is not False:
            look.met = is_met(composer, made, name, values, tried, limit)
        if look.best is not False and look.reason == POINT:
            look.best = is_best(composer, made, name, values, tried, rules)
        left = bool(look.rest.any()) and is_used(
            composer, made, name, look.rest, values, tried[0], base
        )
        look.used |= left
        look.settled = look.reason is not None and (
            left or not bool(look.rest.any())
        )
        tell_apart(composer, made, name, look, values, tried, base, rules,
                   limit)

    # 直し方の例では, 伝える値だけを動かすので, 全ての値を調べた後に探す
    for name in (*hits, *waiting):
        look, value = looks[name], values[name]
        single = value.numel() == 1 and not value.is_complex()
        if look.reason not in (POINT, CUT) or not look.wrong or (
            look.works is not None or (look.least is False and not single)
        ):
            continue
        found = better_values(composer, made, name, looks, values, tried,
                              rules, limit)
        look.least = look.least is not False and look.reason == CUT and (
            found is None
        ) and is_least(composer, made, name, values, tried, limit)
        if look.least:
            look.settled = False
            same = same_draws(composer, made, name, values, tried, rules)
            look.ties = same if look.ties is None else look.ties & same
        if found is not None and single:
            look.works = float(found)


def gripped(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor], rules: Rules
) -> torch.Tensor:
    """
    ちょうど守っている条件が止めている要素を調べる関数

    道の始めと終わりを条件で決めて, 始めの道もそこを通る課題では, 条件に書いた要素だけ
    が始めの値のままになる. ほかの式の勾配は 0 でないが, 動くと条件を破る

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    rules: Rules
        条件をどれだけ破っているか

    Returns
    ----------
    held: torch.Tensor
        要素ごとに, 差が 0 の = の条件だけで値が決まるか, 勾配のとおりに動くと差が 0
        の条件を破るなら True. たまたま大小の条件の境目にいて勾配が 0 の要素と, 条件
        を守る側へ動ける要素は False
    """
    composition = composer.composition
    held = torch.zeros_like(values[name], dtype=torch.bool)
    terms = {
        key: term for key, term in composition.terms.items()
        if key in rules.limits and name in composition.uses(term.formula)
        and (term.moves is None or name in term.moves)
    }
    if not terms:
        return held
    slope = torch.nan_to_num(gradients_of(composer, made, values)[name],
                             posinf=0.0, neginf=0.0)
    given = {key: value.clone().requires_grad_()
             for key, value in values.items()}
    models = {*learned_models(composition.settings["models"])}
    with torch.enable_grad():
        scope = composition.scope(composer.model, made, generator_of("trial"),
                                  given)
        for key, term in terms.items():
            gap = term.formula.gap(composition.scope_of(key, scope))
            exact = gap[gap.abs() <= (
                rules.limits[key] if key in rules.kept else 0
            )]
            if not exact.numel() or not exact.requires_grad:
                continue
            slopes = dict(zip(given, torch.autograd.grad(
                exact.sum(), [*given.values()], retain_graph=True,
                allow_unused=True
            )))
            found = slopes[name]
            if found is None:
                continue

            # 差を変えられる要素の数. a + b = 0 のように, ほかの値と一緒に決まる条
            # 件では, どちらも動ける
            free = sum(int((item != 0).sum()) for item in slopes.values()
                       if item is not None)
            alone = free <= exact.numel() and not (
                models & composition.uses(term.formula)
            )

            # 勾配と逆の向きに動くと, 差がどちらへ変わるか. 大小の条件は, 大きくな
            # る向きだけが破る向き. = の条件は, 1 つの差が 1 つの要素で決まるなら,
            # 勾配が 0 でも動けない (合計を決める条件では, 他の要素と一緒に動ける)
            turn = -(found.conj() * slope).real
            if term.formula.relation != "==":
                held |= turn > 0
            elif alone:
                held |= found != 0
            else:
                held |= turn != 0

    return held


def is_met(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], limit: float
) -> bool:
    """
    求める値を, もう守れている条件か罰の式にしか使っていないかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    limit: float
        調べるのをやめる時刻

    Returns
    ----------
    met: bool
        条件と罰の式にだけ使っていて, どの条件も破っておらず, 値を変えても罰が今より
        下がらなければ True
    """
    composition = composer.composition
    terms = {key: term for key, term in composition.terms.items()
             if (term.moves is None or name in term.moves)
             and name in composition.uses(term.formula)}
    costs = [term.formula.tree for term in terms.values()
             if term.formula.relation is None]
    if not terms or not all(is_penalty(composition, tree, name)
                            for tree in costs):
        return False
    breaches = composition.breaches(composition.scope(
        composer.model, made, generator_of("trial"), values
    ))
    met = all(float(breaches[key]) == 0 for key, term in terms.items()
              if term.formula.relation is not None) and not (
        costs and not is_least(composer, made, name, values, tried, limit)
    )

    return met


def is_best(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], rules: Rules
) -> bool:
    """
    始めの値が, 近くのどの値よりも良いかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値 (この向きへ少しずらす)
    rules: Rules
        条件をどれだけ破っているか

    Returns
    ----------
    best: bool
        この値だけをどの向きへずらしても, 小さくする値が大きくなれば True. 0 どうしの
        掛け算のように, 片方だけでは変わらなければ False. a + b = 0 のような条件で
        は, 片方だけをずらすと破るので, もう守れている条件は入れない
    """
    left = rules.kept
    begun = values[name]
    now = cost_of(composer, made, (name,), values, left)
    best = all(cost_of(composer, made, (name,), {
        **values, name: begun + STEP * (item[name] - begun)
    }, left) > now for item in tried)

    return best


def is_least(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], limit: float
) -> bool:
    """
    求める値を変えても, 小さくする値が今より下がらないかを返す関数

    罰の式は, 0 に切れた所がもう一番良い. -relu(k) のように 0 に切れて動けない値なら,
    切れていない所のどこかで下がる. 動かなかったほかの値と一緒に変えないと下がらない値
    もあるので, ほかの値も変えた所でも調べる

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    limit: float
        調べるのをやめる時刻

    Returns
    ----------
    least: bool
        どの値でも下がらなければ True (時刻までに調べ終わらなければ, 分からないので
        False)
    """
    begun, now = values[name], cost_of(composer, made, (name,), values)
    alone = all(item[other] is value for item in tried
                for other, value in values.items() if other != name)
    pairs = [(others, item) for item in tried
             for others in ((values,) if alone else (values, item))]
    paths = PATHS * (1 if alone else 2)

    # 引いた値だけで分かることが多いので, 途中は後で調べる
    for between, chosen in ((False, pairs), (True, pairs[:paths])):
        for others, item in chosen:
            first = {**others, name: begun}
            floor = cost_of(composer, made, (name,), first)
            costs = path_costs(
                composer, made, name, first, item[name], floor
            ) if between else [
                cost_of(composer, made, (name,), {**first, name: item[name]})
            ]

            # ほかの値を変えて下がった分は, この値の働きではない
            floor = min(floor, now)
            if any(cost < floor - LOWER * abs(floor) for cost in costs) or (
                perf_counter() > limit
            ):
                return False

    return True


def same_draws(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], rules: Rules
) -> frozenset:
    """
    1 つの求める値だけを引いた値に替えても, 小さくする値が今と変わらない組を探す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    rules: Rules
        条件をどれだけ破っているか

    Returns
    ----------
    same: frozenset
        組の番号. 差が単精度の丸めの範囲で, 今より条件を破らない組だけ
    """
    now, same = cost_of(composer, made, (name,), values), set()
    for index, item in enumerate(tried):
        given = {**values, name: item[name]}
        cost = cost_of(composer, made, (name,), given)
        if abs(cost - now) <= LOWER * abs(now) and (
            not torch.equal(item[name], values[name])
        ) and all(broken <= rules.limits[key] for key, broken
                  in broken_by(composer, made, given).items()):
            same.add(index)

    return frozenset(same)


def path_costs(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor], goal: torch.Tensor, floor: float
) -> list[float]:
    """
    1 つの求める値を引いた値へ動かす途中の, 小さくする値を並べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 動かし始める値
    goal: torch.Tensor
        引いた値
    floor: float
        動かし始める値での, 小さくする値

    Returns
    ----------
    costs: list[float]
        式の値が変わり始める所のすぐ先と, 途中の 3 か所の値
    """
    begun = values[name]
    low, high = 0.0, 1.0
    for _ in range(HALVES):
        middle = (low + high) / 2
        cost = cost_of(composer, made, (name,), {
            **values, name: begun + middle * (goal - begun)
        })
        low, high = (middle, high) if cost == floor else (low, middle)
    costs = [cost_of(composer, made, (name,), {
        **values, name: begun + min(share, 1.0) * (goal - begun)
    }) for share in (*(high + part for part in BEYOND), *WITHIN)]

    return costs


def cost_of(
    composer: "Composer", made: Mapping[str, Any], chosen: Collection[str],
    values: Mapping[str, torch.Tensor], left: Collection[str] = ()
) -> float:
    """
    選んだ求める値のどれかを使い, 動かす式の, 小さくする値の合計を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    chosen: Collection[str]
        求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値
    left: Collection[str] = ()
        入れない式の名前

    Returns
    ----------
    cost: float
        合計
    """
    composition = composer.composition
    with torch.set_grad_enabled(composition.sloped):
        scope = composition.scope(composer.model, made, generator_of("trial"),
                                  values)
        shares = composition.shares(scope, composition.losses(scope))
        cost = float(sum(
            shares[term].detach()
            for moves, names in composition.groups().items()
            for term in names if term not in left and any(
                (moves is None or name in moves)
                and name in composition.uses(composition.terms[term].formula)
                for name in chosen
            )
        ))

    return cost


def better_values(
    composer: "Composer", made: Mapping[str, Any], name: str,
    looks: Mapping[str, Look], values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]], rules: Rules, limit: float
) -> Optional[torch.Tensor]:
    """
    直し方の例に出すために, 学習すると今より良くなる始めの値を 1 つ探す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    looks: Mapping[str, Look]
        動かなかった値の名前から, 分かったこと
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    rules: Rules
        条件をどれだけ破っているか
    limit: float
        調べるのをやめる時刻

    Returns
    ----------
    start: Optional[torch.Tensor]
        元の単位の値. この値だけを変えても勾配が出なければ, 動かなかった値を全て一緒
        に変えたときの値. 今の値の近くから先に探し, 今より条件を破る値と, 小さくする
        値が今より下がらない値は, 学習するとまた動かない所に戻るので選ばない. 見つか
        らなければ None
    """
    unknowns = composer.model.unknowns
    moved = [name] if looks[name].alone else [
        other for other, look in looks.items() if look.wrong
    ]

    # 0 どうしの掛け算では, 大きい側と小さい側のどちらへずらすかで, 着く所が違う. 全
    # てを同じ側へずらした組を先に試す
    sides = [(back,) * len(moved) for back in (False, True)]
    if len(moved) <= PAIRED:
        sides += [side for side in product((False, True), repeat=len(moved))
                  if side not in sides]
    near = [{**values, **{
        other: shifted(unknowns, other, values[other], back)
        for other, back in zip(moved, side)
    }} for side in sides]
    now, later = cost_of(composer, made, moved, values), []
    now -= LOWER * abs(now)
    for item in (*near, *tried):
        given = {**values, **{other: torch.where(
            looks[other].marks, item[other], values[other]
        ) for other in moved}}
        if bool(slopes_of(composer, made, given, rules)[name].any()) and all(
            broken <= rules.limits[key] for key, broken
            in broken_by(composer, made, given).items()
        ):
            if cost_of(composer, made, moved, given) < now:
                return unknowns.actual({name: given[name]})[name]
            later.append(given)
        if perf_counter() > limit:
            return None
    for given in later:
        if leads_down(composer, made, given, {
            other: looks[other].marks for other in moved
        }, now, limit):
            return unknowns.actual({name: given[name]})[name]

    return None


def leads_down(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor], marks: Mapping[str, torch.Tensor],
    goal: float, limit: float
) -> bool:
    """
    選んだ値から勾配の逆の向きへ進めると, 小さくする値が決めた値より下がるかを返す関
    数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 進め始める値
    marks: Mapping[str, torch.Tensor]
        進める求める値の名前から, 要素ごとに, 進めるなら True
    goal: float
        決めた値
    limit: float
        調べるのをやめる時刻

    Returns
    ----------
    down: bool
        下がれば True. a * b を負の数に合わせる課題で, どちらも同じ正の数から始めた
        ときのように, 元の動けない所へ戻るなら False
    """
    loose = composer.model.unknowns.loose()
    for _ in range(PACES):
        slopes = gradients_of(composer, made, values)
        values = {**values, **{
            name: values[name] - PACE * mark * slopes[name].nan_to_num().sgn()
            for name, mark in marks.items()
        }}
        values = {name: value if name in loose or value.is_complex()
                  else value.clamp(-1, 1) for name, value in values.items()}
        if cost_of(composer, made, [*marks], values) < goal:
            return True
        if perf_counter() > limit:
            break

    return False


def rules_of(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]]
) -> Rules:
    """
    始めの値で, 条件をどれだけ破っているかを調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値

    Returns
    ----------
    rules: Rules
        条件ごとの, 今の破った量か, 守れているとみなす量の大きい方と, もう守れている条
        件
    """
    broken = broken_by(composer, made, values)
    far = [broken_by(composer, made, item)
           for item in tried[-len(SIDES) - 1:]] if broken else []
    margins = {name: KEPT * max((
        item[name] for item in far if math.isfinite(item[name])
    ), default=0.0) for name in broken}
    rules = Rules(
        {name: max(size, margins[name]) for name, size in broken.items()},
        frozenset(name for name, size in broken.items()
                  if size <= margins[name])
    )

    return rules


def broken_by(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """
    選んだ値で, 条件をどれだけ破るかを調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値

    Returns
    ----------
    broken: dict[str, float]
        条件の名前から, 一番大きく破った量 (守れていれば 0. 計算できなければ無限大)
    """
    composition, broken = composer.composition, {}
    if all(term.formula.relation is None
           for term in composition.terms.values()):
        return broken
    with torch.set_grad_enabled(composition.sloped):
        scope = composition.scope(composer.model, made, generator_of("trial"),
                                  values)
        for name, term in composition.terms.items():
            if term.formula.relation is None:
                continue
            gap = term.formula.gap(composition.scope_of(name, scope)).detach()
            size = gap.abs() if term.formula.relation == "==" else (
                gap.clamp(min=0)
            )
            broken[name] = max(size.nan_to_num(math.inf).flatten().tolist(),
                               default=0.0)

    return broken


def shifted(
    unknowns: Unknowns, name: str, value: torch.Tensor, back: bool = False
) -> torch.Tensor:
    """
    求める値を, 範囲の内側へ少しずらす関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    name: str
        名前
    value: torch.Tensor
        範囲を -1 から 1 に直した値
    back: bool = False
        逆の向きへずらすか

    Returns
    ----------
    moved: torch.Tensor
        ずらした値. 範囲の真ん中の向きか, 範囲の片側だけがある値では, その端から離れ
        る向き. 逆の向きでは範囲の外に出る要素も, この向きにずらす
    """
    low, high = unknowns.ends(name, value.device) \
        if name in unknowns.loose() else (-1.0, 1.0)
    if (low is None) == (high is None):
        step = torch.where(value.real > 0, -SHIFT, SHIFT)
    else:
        step = SHIFT if high is None else -SHIFT
    moved = value + step
    if back:
        other = value - step
        inside = torch.ones_like(other, dtype=torch.bool)
        inside &= True if low is None else other.real >= low
        inside &= True if high is None else other.real <= high
        moved = torch.where(inside, other, moved)

    return moved


def tell_apart(
    composer: "Composer", made: Mapping[str, Any], name: str, look: Look,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]],
    base: Optional[list[torch.Tensor]], rules: Rules, limit: float
) -> None:
    """
    1 つの求める値だけを変えて, 勾配が出るか, 式の値が変わるかを調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    look: Look
        分かったこと (勾配が出た値では alone, 出ない値では changed を決める)
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Sequence[Mapping[str, torch.Tensor]]
        組ごとの, 名前から引き直した値
    base: Optional[list[torch.Tensor]]
        今の値での, 式ごとの値
    rules: Rules
        条件をどれだけ破っているか
    limit: float
        調べるのをやめる時刻

    Returns
    ----------
    None
    """
    for item in tried:
        if look.changed if look.reason is None else look.alone:
            return
        other = {**values, name: item[name]}
        if look.reason is None:
            look.changed = is_changed(composer, made, name, other, base)
        else:
            slopes = slopes_of(composer, made, other, rules)
            look.alone = bool((slopes[name] & look.marks).any())
        if perf_counter() > limit:
            return


def slopes_of(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor], rules: Rules
) -> dict[str, torch.Tensor]:
    """
    選んだ値での, 小さくする値の勾配が 0 でない要素を調べる関数

    始めの値で守れている条件の勾配は, 破る所へ動かしたときだけ出る. 条件に押し戻され
    るだけで, 答えには近づかないので, その条件にしか使わない値のほかでは数えない

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値
    rules: Rules
        条件をどれだけ破っているか

    Returns
    ----------
    sloped: dict[str, torch.Tensor]
        名前から, 要素ごとに, 勾配が 0 でなければ True (計算できない勾配は 0 とみな
        す)
    """
    composition = composer.composition
    slopes = gradients_of(composer, made, values, rules.kept)
    bound = {name for name in values if rules.kept and not any(
        name in composition.uses(term.formula)
        for key, term in composition.terms.items() if key not in rules.kept
    )}
    if bound:
        whole = gradients_of(composer, made, values)
        slopes.update({name: whole[name] for name in bound})
    sloped = {name: slope.isfinite() & (slope != 0)
              for name, slope in slopes.items()}

    return sloped


def gradients_of(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor], left: Collection[str] = ()
) -> dict[str, torch.Tensor]:
    """
    選んだ値での, 小さくする値の勾配を計算する関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値
    left: Collection[str] = ()
        入れない式の名前

    Returns
    ----------
    slopes: dict[str, torch.Tensor]
        名前から勾配 (動かすものを式ごとに決めた課題では, その値を動かす式だけの勾
        配)
    """
    composition = composer.composition
    given = {name: value.clone().requires_grad_()
             for name, value in values.items()}
    slopes = {name: torch.zeros_like(value) for name, value in values.items()}
    with torch.enable_grad():
        scope = composition.scope(composer.model, made, generator_of("trial"),
                                  given)
        shares = composition.shares(scope, composition.losses(scope))
        for moves, names in composition.groups().items():
            cost = sum(shares[name] for name in names if name not in left)
            chosen = [name for name in given if moves is None or name in moves]
            if not chosen or not getattr(cost, "requires_grad", False):
                continue
            found = torch.autograd.grad(
                cost, [given[name] for name in chosen], retain_graph=True,
                allow_unused=True
            )
            for name, slope in zip(chosen, found):
                if slope is not None:
                    slopes[name] = slopes[name] + slope

    return slopes


def amounts(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor]
) -> Optional[list[torch.Tensor]]:
    """
    選んだ値での, 小さくする式の値と, 守る条件の左と右の差を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    values: Mapping[str, torch.Tensor]
        名前から, 範囲を -1 から 1 に直した値

    Returns
    ----------
    found: Optional[list[torch.Tensor]]
        式ごとの値 (計算できない式があれば None)
    """
    found = amounts_of(
        composer.composition, composer.model,
        [term.formula for term in composer.composition.terms.values()], made,
        values
    )

    return found


def is_changed(
    composer: "Composer", made: Mapping[str, Any], name: str,
    values: Mapping[str, torch.Tensor], base: Optional[list[torch.Tensor]]
) -> bool:
    """
    1 つの求める値を替えると, それを動かす式の値が変わるかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        替えた求める値の名前
    values: Mapping[str, torch.Tensor]
        名前から, 替えた後の値
    base: Optional[list[torch.Tensor]]
        替える前の, 式ごとの値

    Returns
    ----------
    changed: bool
        変わるか, 計算できなければ True
    """
    found = amounts(composer, made, values)
    if base is None or found is None:
        return True
    changed = any(
        not is_equal(first, second, 0.0) for term, first, second in zip(
            composer.composition.terms.values(), base, found
        ) if term.moves is None or name in term.moves
    )

    return changed


def is_used(
    composer: "Composer", made: Mapping[str, Any], name: str,
    rest: torch.Tensor, values: Mapping[str, torch.Tensor],
    tried: Mapping[str, torch.Tensor], base: Optional[list[torch.Tensor]]
) -> bool:
    """
    選んだ要素を, 小さくする値の計算に使っているかを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    made: Mapping[str, Any]
        1 回分の値
    name: str
        求める値の名前
    rest: torch.Tensor
        要素ごとに, 選ぶなら True
    values: Mapping[str, torch.Tensor]
        名前から, 今の値
    tried: Mapping[str, torch.Tensor]
        名前から, 引き直した値
    base: Optional[list[torch.Tensor]]
        今の値での, 式ごとの値

    Returns
    ----------
    used: bool
        使っていれば True. 0 に切れた値も計算には使っているので, 数でない値 (NaN) に
        替えて, 式の値が変わるかを見る. 大小の比べだけに使う値は NaN では変わらない
        ので, 引き直した値でも見る
    """
    begun = values[name]
    used = any(
        is_changed(composer, made, name, {**values, name: value}, base)
        for value in (begun.masked_fill(rest, torch.nan),
                      torch.where(rest, tried[name], begun))
    )

    return used


def still_text(unknowns: Unknowns, name: str, still: torch.Tensor) -> str:
    """
    1 度も動かなかった要素を, 行か列の名前か, 個数で表す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値
    name: str
        名前
    still: torch.Tensor
        要素ごとに, 動かなかったら True

    Returns
    ----------
    text: str
        例: 「 鉄、銅 (4 個のうち 2 個) 」「 12 個の値のうち 3 個」
    """
    item, table = unknowns.settings[name], still.reshape(len(still), -1).cpu()
    first = first_number(unknowns.settings)
    for key, marks in (("rows", table), ("columns", table.T)):
        whole = marks.all(dim=1)
        if key == "columns" and item.get(key) is None or not torch.equal(
            marks, whole[:, None].expand_as(marks)
        ):
            continue
        names = item.get(key) or [f"番号 {index + first}"
                                  for index in range(len(whole))]
        found = [str(names[index]) for index in whole.nonzero()[:, 0]]
        more = f" など {len(found):,} 個" if len(found) > SHOWN else ""
        text = f" {'、'.join(found[:SHOWN])}{more} "
        return text
    text = f" {still.numel():,} 個の値のうち {int(still.sum()):,} 個"

    return text
