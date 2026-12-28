# 範囲から点を引いてモデルを学習する課題で, 満たす式ごとの重みを学習の前に決め
# る部分. 微分の回数や単位が違う条件は, 小さくなる速さが何万倍も違う. 重みが全
# て 1 だと, 速く小さくなる条件だけが合い, 端や始めの値が合わないまま止まる
import math
from typing import Any, Iterable, Mapping

import torch

from ml_found.compose.checks import untouched
from ml_found.compose.definition import Composition
from ml_found.compose.parts import Joint
from ml_found.compose.streams import generator_of

# 縮む速さを見積もるときに, 1 つの式で勾配を求める差の数
SAMPLES = 16

# 測るときに使う点の数の上限. 学習は GPU でも, 測るのは CPU なので, 点が多いと
# 学習より長くかかることがある. 差を 16 個選んで平均するので, 点を増やしても変
# わらない
MAX_POINTS = 512

# 一番大きい重みの上限. メートルや秒のまま書いた課題では, 縮む速さの比が 1e28
# にもなる. そのまま重みにすると, 勾配の 2 乗が 32 bit の数の範囲を超える
WEIGHT_LIMIT = 1e6


def balanced_terms(composition: Composition, joint: Joint) -> list[str]:
    """
    重みを自動で決める満たす式を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    names: list[str]
        範囲から点を引き, 1 つの合計でモデルを学習する課題の, 等しくする式の名
        前. ほかの課題と, 等しくする式が 1 つだけの課題と, どれかの式に重みを
        書いた (1 と書いたものも含む) 課題と, 条件を守らせる強さを別に決める
        課題では空
    """
    names = [name for name, term in composition.terms.items()
             if term.formula.relation == "=="]
    drawn = bool(composition.places) and any(
        param.requires_grad for param in joint.networks.parameters()
    )

    # 競わせるモデルや文章の課題は重みの意味が違い, 乗数を使う課題は強さを別に
    # 決める
    special = (
        composition.searched or composition.grouped
        or len(joint.multipliers) > 0 or joint.holds is not None
        or composition.remake is not None
        or bool(composition.settings["sequences"])
    )
    written = composition.settings["terms"]
    if not drawn or special or len(names) < 2 or any(
        "weight" in written[name] or composition.terms[name].weight != 1
        for name in names
    ):
        return []

    return names


def shrink_speeds(
    composition: Composition, joint: Joint, names: Iterable[str],
    batch: Mapping, seed: int
) -> dict[str, float]:
    """
    満たす式ごとに, 破った量が 1 回の更新で縮む速さを見積もる関数

    差のパラメータに対する勾配のノルムの 2 乗を, 差ごとに求めて平均した値. 同じ
    学習率なら, 差の 2 乗の平均はこの値に比例する速さで小さくなる. 全ての差で求
    めると時間がかかるので, 無作為に選んだ差だけで平均する

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習する前のモデルと求める値
    names: Iterable[str]
        満たす式の名前
    batch: Mapping
        1 回分の点とデータ
    seed: int
        実験の種

    Returns
    ----------
    speeds: dict[str, float]
        式の名前から, 縮む速さ
    """
    params = [param for param in joint.parameters() if param.requires_grad]
    choice, speeds = generator_of("balance", seed), {}
    with untouched(joint), torch.enable_grad():
        scope = composition.scope(joint, composition.prepared(joint, batch),
                                  generator_of("balance terms", seed))
        for name in names:
            gap = composition.terms[name].formula.gap(
                composition.scope_of(name, scope)
            )

            # 複素数の差の 2 乗は, 実部と虚部の 2 乗の合計
            parts = 2 if gap.is_complex() else 1
            gap = torch.view_as_real(gap) if parts > 1 else gap
            picked = torch.randperm(gap.numel(), generator=choice)[:SAMPLES]
            squares = [
                sum(float(slope.abs().square().sum()) for slope
                    in torch.autograd.grad(part, params, retain_graph=True,
                                           allow_unused=True)
                    if slope is not None)
                for part in gap.reshape(-1)[picked.to(gap.device)]
            ] if gap.requires_grad else [0.0]
            speeds[name] = parts * sum(squares) / len(squares)

    return speeds


def balance_weights(speeds: Mapping[str, float]) -> dict[str, float]:
    """
    どの式も同じ速さで縮むようにする重みを返す関数

    Parameters
    ----------
    speeds: Mapping[str, float]
        式の名前から, 縮む速さ

    Returns
    ----------
    weights: dict[str, float]
        式の名前から重み. 一番速く縮む式を 1 とし, 上から 3 桁に丸める (ログの
        数を config に書けば, 同じ学習になる). 一番大きい重みが上限を超えると
        きは, 比を保って全てを小さくする. 速さが 0 か数にならない式は, 一番速
        く縮む式と同じ重み
    """
    known = [speed for speed in speeds.values()
             if math.isfinite(speed) and speed > 0] or [1.0]
    share = min(1.0, WEIGHT_LIMIT * min(known) / max(known))
    weights = {
        name: float(f"{share * max(known) / speed:.3g}"
                    if speed in known else f"{share:.3g}")
        for name, speed in speeds.items()
    }

    return weights


def fewer_points(composition: Composition, batch: dict) -> dict:
    """
    引いた点が多すぎるときに, 測るのに使う数まで減らす関数

    Parameters
    ----------
    composition: Composition
        並べた行
    batch: dict
        1 回分の点とデータ

    Returns
    ----------
    batch: dict
        点だけを減らした値. 点と同じ長さのデータや決まった値があるときは, 点と
        組にして計算する式があるかもしれないので減らさない. 範囲の無い課題では
        そのまま返す
    """
    places = [name for name in composition.places if name in batch]
    count = len(batch[places[0]]) if places else 0
    others = [value for name, value in (*composition.fixed.items(),
                                        *batch.items()) if name not in places]
    if count <= MAX_POINTS or any(
        isinstance(value, torch.Tensor) and value.dim() > 0
        and len(value) == count for value in others
    ):
        return batch
    batch.update({name: batch[name][:MAX_POINTS] for name in places})

    return batch


def even_speeds(
    composition: Composition, joint: Joint, names: Iterable[str], loader: Any,
    seed: int
) -> dict[str, float]:
    """
    縮む速さを 1 回測り, 満たす式の重みを決める関数

    測るときに引く点と乱数は元に戻すので, 学習で引く点は変わらない

    Parameters
    ----------
    composition: Composition
        並べた行. names の式の重みを書き換える
    joint: Joint
        学習する前のモデルと求める値
    names: Iterable[str]
        満たす式の名前
    loader: Any
        学習用の値を順に返すもの (loaders_of が返す train)
    seed: int
        実験の種

    Returns
    ----------
    weights: dict[str, float]
        式の名前から, 決めた重み
    """
    with untouched(joint):
        batch = fewer_points(composition, loader.even())
    weights = balance_weights(
        shrink_speeds(composition, joint, names, batch, seed)
    )
    for name, weight in weights.items():
        composition.terms[name].weight = weight

    return weights
