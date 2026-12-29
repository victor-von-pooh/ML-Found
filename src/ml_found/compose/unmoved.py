# 学習の間に 1 度も動かなかった求める値と, その理由を調べる部分. 学習に使う件に出て
# こない種類の係数などは, 始めの値のまま結果の表に並び, 求めた値と見分けられない. 理
# 由は, 学習の後に値を変えて式を計算し直して見分ける
from time import perf_counter
from typing import (
    TYPE_CHECKING, Any, Iterable, Mapping, NamedTuple, Optional, Sequence
)

import torch

from ml_found.compose.checks import untouched
from ml_found.compose.labels import first_number
from ml_found.compose.parts import Unknowns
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

# 動かなかった理由. 式が値を使っていない, 使っていてもどの値でも式の値が同じ, ちょう
# ど始めの値の所だけ勾配が 0, 始めの値のまわりで勾配が 0, 式の値は変わるのにどこでも
# 勾配が 0, 勾配はあるのに動かなかった, 分からない
UNUSED, IDLE, POINT, CUT, FLAT, PULLED, UNKNOWN = (
    "unused", "idle", "point", "cut", "flat", "pulled", "unknown"
)

# どの値でも式の値が変わらないときの, 名前の後に続く文
SAME = (
    "は、学習の間に式の値を 1 度も変えなかったので、始めの値のままです。求めた値と"
    "しては使えません。"
)

# 始めの値が答えになっている値 (もう満たしている条件にしか使わない値など) もあるので,
# 使えないとは言い切らない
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
    POINT: UNSURE + (
        "ちょうど始めの値の所だけ、勾配が 0 でした。0 どうしを掛けている所などで起"
        "きます。"
    ),
    CUT: UNSURE + (
        "始めの値のまわりでは、勾配が 0 でした。relu や max で 0 に切れている所や、"
        "sigmoid や softmax が 0 か 1 に張り付いている所、もう満たしている条件にし"
        "か使わない値で起きます。"
    ),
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
    "ほかの値からなら動くので、動かすには、始めの値 (unknowns の start) を消すか、"
    "少しずらしてください。"
)
WRITTEN = (
    "ほかの値からなら動くので、動かすには、書いた始めの値 (unknowns の start) を変え"
    "るか、0 に切れない式にしてください。"
)
DRAWN = (
    "ほかの値からなら動くので、動かすには、勾配が 0 にならない所から始まるように範囲"
    "か始めの値 (unknowns の start) を決めるか、0 に切れない式にしてください。"
)


# relu で 0 に切れた値に掛ける値のように, ほかの求める値が動かないので動かなかった値
LED = UNSURE + (
    "この値だけをほかの値に変えても、勾配は 0 のままでした。{0} も変えると動くの"
    "で、{0} を先に直してください。"
)


class Still(NamedTuple):
    # 動かなかった要素 (True) と, その理由と, この値だけを変えても勾配が出るか
    name: str
    marks: torch.Tensor
    reason: str
    alone: bool = False


class Look:
    # 1 つの求める値の, 動かなかった要素と, 調べて分かったこと
    def __init__(self, marks: torch.Tensor, alone: bool):
        # 動かなかった要素と, 値を変えると勾配が出た要素を保存
        self.marks, self.sloped = marks, torch.zeros_like(marks)

        # 理由 (分かるまでは None), 勾配の出ない要素も計算に使っているか, その値で式
        # の値が変わるか, 残りの件を調べなくても理由が決まったかを保存
        self.reason: Optional[str] = None
        self.used = self.changed = self.settled = False

        # 動かなかったほかの値を変えずに, この値だけを変えても勾配が出たかを保存 (ほ
        # かに動かなかった値が無ければ, 調べずに True)
        self.alone = alone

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
        if self.reason and finished and not self.settled:
            # 残りの要素は, どの件の計算にも使っていない
            told = [Still(name, self.sloped, self.reason, self.alone),
                    Still(name, self.rest, UNUSED)]
        else:
            reason = self.reason or (
                (FLAT if self.changed else IDLE) if self.used
                else UNUSED if finished else UNKNOWN
            )
            told = [Still(name, self.marks, reason, self.alone)]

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

    端で始めた値は, 端の外へ動こうとしている間も, 端から動かない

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


def unmoved_note(
    composer: "Composer", before: Mapping[str, torch.Tensor],
    loader: Iterable[Mapping[str, Any]]
) -> str:
    """
    学習で 1 度も動かなかった求める値を伝える, 結果の読み方の文を返す関数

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
    note: str
        文 (無ければ空)
    """
    marks = still_marks(composer, before)
    if not marks:
        return ""
    unknowns, parts = composer.model.unknowns, {}
    found = reasons_of(composer, marks, loader)
    first = "、".join(still.name for still in found if still.alone)
    for name, still, reason, alone in found:
        message = MESSAGES[reason]
        if reason in (POINT, CUT) and first and not alone:
            message = LED.format(first)
        elif reason in (POINT, CUT):
            message += DRAWN if name not in unknowns.begun else (
                SHIFTED if reason == POINT else WRITTEN
            )

        # 全ての要素が動かなかった値は, 名前だけを書く
        parts.setdefault(message, {})[name] = "" if still.all() else (
            still_text(unknowns, name, still)
        )
    note = "".join(f"求める値の {listed(texts)}{message}"
                   for message, texts in parts.items())
    composer.logger.warning(note)

    return note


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
    composer: "Composer", before: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """
    学習で 1 度も動かなかった要素を, 求める値ごとに調べる関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    before: Mapping[str, torch.Tensor]
        学習を始める直前の値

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
        still = (value == begun.to(value.device)) & ~at_ends(
            unknowns, name, value
        )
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
    looks = {name: Look(still, len(marks) == 1)
             for name, still in marks.items()}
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

    # 使っていない値の勾配は 0 なので, 勾配は使っている値だけで求める
    hits = {name: look for name, look in looks.items()
            if not look.settled and is_used(composer, made, name, look.rest,
                                            values, tried[0], base)}
    if not hits:
        return
    near = {name: value + NUDGE * (tried[0][name] - value)
            for name, value in values.items()}
    now, close = (slopes_of(composer, made, item) for item in (values, near))
    far = {name: torch.zeros_like(look.marks) for name, look in hits.items()}
    for item in tried:
        slopes = slopes_of(composer, made, item)
        far = {name: found | slopes[name] for name, found in far.items()}
        if all(bool((far[name] & look.marks).any())
               for name, look in hits.items()) or perf_counter() > limit:
            break
    for name, look in hits.items():
        if bool((now[name] & look.marks).any()):
            look.reason, look.settled = PULLED, True
            continue
        look.add(close[name], far[name])
        left = bool(look.rest.any()) and is_used(
            composer, made, name, look.rest, values, tried[0], base
        )
        look.used |= left
        look.settled = look.reason is not None and (
            left or not bool(look.rest.any())
        )
        tell_apart(composer, made, name, look, values, tried, base, limit)


def tell_apart(
    composer: "Composer", made: Mapping[str, Any], name: str, look: Look,
    values: Mapping[str, torch.Tensor],
    tried: Sequence[Mapping[str, torch.Tensor]],
    base: Optional[list[torch.Tensor]], limit: float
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
            slopes = slopes_of(composer, made, other)
            look.alone = bool((slopes[name] & look.marks).any())
        if perf_counter() > limit:
            return


def slopes_of(
    composer: "Composer", made: Mapping[str, Any],
    values: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """
    選んだ値での, 小さくする値の勾配が 0 でない要素を調べる関数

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
    sloped: dict[str, torch.Tensor]
        名前から, 要素ごとに, 勾配が 0 でなければ True (動かすものを式ごとに決めた
        課題では, その値を動かす式だけの勾配. 計算できない勾配は 0 とみなす)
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
            cost = sum(shares[name] for name in names)
            chosen = [name for name in given if moves is None or name in moves]
            if not chosen or not cost.requires_grad:
                continue
            found = torch.autograd.grad(
                cost, [given[name] for name in chosen], retain_graph=True,
                allow_unused=True
            )
            for name, slope in zip(chosen, found):
                if slope is not None:
                    slopes[name] = slopes[name] + slope
    sloped = {name: slope.isfinite() & (slope != 0)
              for name, slope in slopes.items()}

    return sloped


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
