# 守る条件を破ったまま, どの値を動かしても直らない所で止まったときに, 条件を強
# くして, 求める値を始めの値からやり直す部分. 掛け算の条件 (x * y * z = 1000 な
# ど) は, 全ての値が 0 になると傾きも 0 になる. 条件がまだ弱い間に, 小さくする
# 式だけでそこに着くと, その後で条件をいくら強くしても戻れない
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


def retry_stuck(composer: "Composer", due: Mapping[str, Multiplier]) -> None:
    """
    破った条件が直らない所で止まっていれば, 強くして始めの値からやり直す関数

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
    dead = {name: here[name] & ~there[name] & item.raisable(RAISE)
            for name, item in broken.items()}
    rows = torch.stack(list(dead.values())).any(0)
    if not bool(rows.any()):
        return

    # 止まった組の求める値を始めの値に戻し, 全ての条件の乗数を 0 から始める
    return_to_begin(composer, rows)
    calm = torch.zeros_like(rows)
    for name, item in composer.model.pressures.items():
        item.restart(rows, torch.where(dead.get(name, calm), RAISE, 1.0))
    names = "、".join(name for name, each in dead.items() if bool(each.any()))
    groups = "" if composer.starts is None else (
        f"{len(rows):,} 組のうち {int(rows.sum()):,} 組で、"
    )
    composer.logger.info(
        f"{groups}守る条件の {names} を破ったまま、どの値を動かしても直らない"
        f"所で止まりました。その条件を {RAISE:g} 倍に強くして、始めの値から"
        "やり直します。"
    )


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
def return_to_begin(composer: "Composer", rows: torch.Tensor) -> None:
    """
    止まった組の求める値を始めの値に戻し, Optimizer の記憶を消す関数

    Parameters
    ----------
    composer: Composer
        学習の途中の Composer
    rows: torch.Tensor
        組の順に並べた, やり直すか (1 組だけなら長さ 1)

    Returns
    ----------
    None
    """
    states = composer.optimizer.state
    if composer.use_closure:
        # LBFGS は, 全ての値の記憶を 1 つ目の値の所にまとめて持つ
        states.clear()
    for name, value in composer.model.unknowns.scaled.items():
        if composer.starts is None:
            value.copy_(composer.begin[name])
            states.pop(value, None)
            continue

        # 組を並べた値では, 残りの組の記憶を残す
        chosen = rows.reshape(-1, *[1] * (value.ndim - 1))
        value.copy_(torch.where(chosen, composer.begin[name], value))
        for held in states.get(value, {}).values():
            if torch.is_tensor(held) and held.shape == value.shape:
                held.masked_fill_(chosen, 0)
