# 守る条件を破ったまま, どの値を動かしても直らない所で止まったときに, 条件を強
# くしてやり直す部分. 掛け算の条件 (x * y * z = 1000 など) は, 全ての値が 0 に
# なると傾きも 0 になる. 条件がまだ弱い間に, 小さくする式だけでそこに着くと, そ
# の後で条件をいくら強くしても戻れない
#
# 1 回目は始めの値からやり直す. 範囲の広い課題では, 始めの値で条件の値が大き過
# ぎ, 小さくする式と条件のどちらも値を小さくする向きに押すので, 何回やり直して
# も同じ端に着く. そのため 2 回目からは, 端に着いた値を少しだけ内側に戻し, そこ
# から続ける. 内側でも値を動かせない課題 (確率を softmax で書いて, 端の近くで傾
# きがほとんど 0 になる場合など) では, 2 回目からも始めの値からやり直す
from typing import TYPE_CHECKING, Mapping

import torch

from ml_found.compose.parts import MET, Multiplier

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# やり直すたびに, 直らなかった条件の始めの強さを何倍にするか. 100 倍では, 範囲
# の広い課題で強くなり過ぎ, 答えに届かない
RAISE = 10.0

# 範囲を -1 から 1 に直した値の, 端から端までの幅
WIDTH = 2.0

# 端に着いた値を, 更新で動く量 (学習率) の何回分だけ内側に戻すか. 学習率が下が
# るほど端の近くから始めるので, 答えが範囲に比べてずっと小さい課題でも, いつか
# 届く. 戻す幅は, 端から端までの MOST_BACK 倍までにする
UPDATES_BACK = 5
MOST_BACK = 0.05


def retry_stuck(composer: "Composer", due: Mapping[str, Multiplier]) -> None:
    """
    破った条件が直らない所で止まっていれば, 条件を強くしてやり直す関数

    始めの値の違う組を同時に解くときは, 止まった組だけをやり直す. 始めの値でも
    同じように止まっている条件は, やり直しても変わらないので, そのまま続ける

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer
    due: Mapping[str, Multiplier]
        今の破った量で直したばかりの乗数

    Returns
    ----------
    None
    """
    broken = {name: item for name, item in due.items()
              if bool(item.broken().any())}
    if not broken:
        return
    here = stuck_rows(composer, broken, composer.model.unknowns.scaled)
    if not any(bool(rows.any()) for rows in here.values()):
        return
    there = stuck_rows(composer, broken, composer.begin)

    dead = {name: here[name] & ~there[name] for name in broken}

    # 一度やり直した組は, 端に着いた値を内側に戻して続ける. 戻した所でも値を動
    # かせなければ, 続けても同じなので, 始めの値からやり直す. 強さの上限に着い
    # た後も, 学習率が下がれば届くことがあるので, 強くせずに続ける
    pressures = composer.model.pressures
    values, moved = away_from_ends(composer)
    after = stuck_rows(composer, broken, values)
    inside = moved & torch.stack([
        item.raised() for item in pressures.values()
    ]).any(0) & ~torch.stack([
        dead[name] & after[name] for name in broken
    ]).any(0)
    dead = {name: dead[name] & (item.raisable(RAISE) | inside)
            for name, item in broken.items()}
    rows = torch.stack(list(dead.values())).any(0)
    if not bool(rows.any()):
        return
    put_values(composer, rows & ~inside, composer.begin)
    put_values(composer, rows & inside, values)

    # 直らなかった条件だけを強くする. 始めの値からやり直す組では, 全ての条件の
    # 乗数を 0 から始める. 端から続ける組では, 直らなかった条件だけにする. 守れ
    # ない条件が 1 つあっても, 残りの条件は守れるように
    calm = torch.zeros_like(rows)
    stronger = {name: dead.get(name, calm) & item.raisable(RAISE)
                for name, item in pressures.items()}
    for name, item in pressures.items():
        item.restart(rows & (~inside | dead.get(name, calm)),
                     torch.where(stronger[name], RAISE, 1.0))
    names = [name for name, each in stronger.items() if bool(each.any())]
    if names:
        spent = any(bool((each & inside & ~pressures[name].raisable(RAISE)
                          ).any()) for name, each in stronger.items())
        composer.logger.info(retry_text(composer, names, rows, inside, spent))


def retry_text(
    composer: "Composer", names: list[str], rows: torch.Tensor,
    inside: torch.Tensor, spent: bool
) -> str:
    """
    やり直したことを知らせるログの文を作る関数

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer
    names: list[str]
        強くした条件の名前
    rows: torch.Tensor
        組の順に並べた, やり直したか
    inside: torch.Tensor
        組の順に並べた, 端に着いた値を内側に戻すか (戻さなければ, 始めの値から
        やり直す)
    spent: bool
        強さの上限に着いたか. この後のやり直しは, 何回も続くのでログに書かない

    Returns
    ----------
    text: str
        文
    """
    groups = "" if composer.starts is None else (
        f"{len(rows):,} 組のうち {int(rows.sum()):,} 組で、"
    )
    hows = {
        "始めの値からやり直します": rows & ~inside,
        "範囲の端に着いた値を少し内側に戻して続けます": rows & inside
    }
    how = "。残りの組は、".join(text for text, each in hows.items()
                              if bool(each.any()))
    text = (
        f"{groups}守る条件の {'、'.join(names)} を破ったまま、どの値を動かして"
        f"も直らない所で止まりました。その条件を {RAISE:g} 倍に強くして、"
        f"{how}。"
    )
    if spent:
        text += "強さの上限に着いたので、この後は強くせずに続けます。"

    return text


@torch.no_grad()
def away_from_ends(composer: "Composer") -> tuple[dict, torch.Tensor]:
    """
    範囲の端に着いた値を, 少しだけ内側に戻した値を返す関数

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer

    Returns
    ----------
    values: dict
        名前から, 範囲を -1 から 1 に直した値
    moved: torch.Tensor
        組の順に並べた, 端に着いた値があったか (1 組だけなら長さ 1)
    """
    unknowns = composer.model.unknowns
    rates = {id(param): group["lr"] for group
             in composer.optimizer.param_groups for param in group["params"]}
    values = unknowns.inner({
        name: min(UPDATES_BACK * float(rates.get(id(value), 0.0)),
                  MOST_BACK * WIDTH)
        for name, value in unknowns.scaled.items()
    })
    count = 1 if composer.starts is None else len(next(iter(values.values())))
    moved = torch.stack([
        (values[name] != value).reshape(count, -1).any(1)
        for name, value in unknowns.scaled.items()
    ]).any(0)

    return values, moved


def stuck_rows(
    composer: "Composer", broken: Mapping[str, Multiplier],
    values: Mapping[str, torch.Tensor]
) -> dict:
    """
    条件ごとに, 最も大きく破った量が, どの値を動かしても減らないかを返す関数

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer
    broken: Mapping[str, Multiplier]
        破った条件の名前と, その乗数
    values: Mapping[str, torch.Tensor]
        求める値 (範囲を -1 から 1 に直したもの)

    Returns
    ----------
    stuck: dict
        名前から, 組の順に並べた真偽 (1 組だけなら長さ 1). 全ての値を範囲の端
        から端まで動かしても, 減る見込みが破った量の MET 倍以下なら True
    """
    composition, starts = composer.composition, composer.starts
    leaves = {name: value.detach().clone().requires_grad_()
              for name, value in values.items()}
    count = 1 if starts is None else len(next(iter(leaves.values())))
    stuck = {}
    with torch.enable_grad():
        if starts is None:
            scope = composition.scope(composer.model, {}, None, leaves,
                                      composer.progress)
            gaps = {name: composition.terms[name].formula.gap(scope)
                    for name in broken}
        else:
            gaps = starts.gaps(composer.model, broken, composer.progress,
                               leaves)
        for name, item in broken.items():
            gap = gaps[name].reshape(count, -1)
            worst = (gap.abs() if item.relation == "==" else (
                torch.relu(gap)
            )).amax(1)
            slopes = torch.autograd.grad(
                worst.sum(), list(leaves.values()), retain_graph=True,
                allow_unused=True
            ) if worst.requires_grad else ()
            reach = sum((
                slope.abs().reshape(count, -1).sum(1)
                for slope in slopes if slope is not None
            ), torch.zeros_like(worst))
            stuck[name] = (worst > 0) & worst.isfinite() & (
                WIDTH * reach <= MET * worst
            )

    return stuck


@torch.no_grad()
def put_values(
    composer: "Composer", rows: torch.Tensor,
    values: Mapping[str, torch.Tensor]
) -> None:
    """
    止まった組の求める値を書き換え, Optimizer の記憶を消す関数

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer
    rows: torch.Tensor
        組の順に並べた, 書き換えるか (1 組だけなら長さ 1)
    values: Mapping[str, torch.Tensor]
        名前から, 書き換える値

    Returns
    ----------
    None
    """
    if not bool(rows.any()):
        return
    states = composer.optimizer.state
    if composer.use_closure:
        # LBFGS は, 全ての値の記憶を 1 つ目の値の所にまとめて持つ
        states.clear()
    for name, value in composer.model.unknowns.scaled.items():
        if composer.starts is None:
            value.copy_(values[name])
            states.pop(value, None)
            continue

        # 組を並べた値では, 残りの組の記憶を残す
        chosen = rows.reshape(-1, *[1] * (value.ndim - 1))
        value.copy_(torch.where(chosen, values[name], value))
        for held in states.get(value, {}).values():
            if torch.is_tensor(held) and held.shape == value.shape:
                held.masked_fill_(chosen, 0)
