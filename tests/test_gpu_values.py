"""
GPU にある値を渡しても, CPU の値と同じ結果になることのテスト. GPU の無い環境で
も, Mac の GPU (mps) と同じく float64 を扱えないふりをする tensor で確かめる
"""
from typing import Any, Callable

import pytest
import torch

from ml_found.rl.actor_critic import generalized_advantages
from ml_found.training.anomaly import average_precision, precision_at_k
from ml_found.training.demand import order_cost, pinball_loss
from ml_found.training.fid import FeatureStatistics, frechet_distance
from ml_found.training.price import price_elasticity, profit_lift
from ml_found.training.uplift import qini_coefficient, uplift_at_k
from test_compose import needs_mps


class Pretended(torch.Tensor):
    # CPU にあるが, Mac の GPU にあるふりをする tensor. そのまま float64 か
    # NumPy の配列にすると止まり, CPU に写すと普通の tensor になる
    @classmethod
    def __torch_function__(
        cls, func: Callable, types: tuple, args: tuple = (), kwargs: Any = None
    ) -> Any:
        """
        tensor の計算のたびに呼ばれ, GPU ではできない計算を止める関数

        Parameters
        ----------
        func: Callable
            呼ばれた計算
        types: tuple
            渡した値の型
        args: tuple = ()
            渡した値
        kwargs: Any = None
            名前を付けて渡した値

        Returns
        ----------
        value: Any
            計算した値
        """
        kwargs = kwargs or {}
        if func in (torch.Tensor.double, torch.Tensor.numpy) or (
            any(item is torch.float64 for item in (*args, *kwargs.values()))
        ):
            raise RuntimeError("GPU の上の値を float64 にしています")
        value = super().__torch_function__(func, types, args, kwargs)
        if func is torch.Tensor.cpu:
            value = value.as_subclass(torch.Tensor)

        return value


# 値を CPU の float64 に直して計算する関数と, 渡す値
SCORES = torch.tensor([0.9, 0.2, 0.7, 0.4, 0.1, 0.6])
MARKS = torch.tensor([1, 0, 1, 0, 0, 1])
FLAGS = torch.tensor([True, False, False, True, False, True])
AMOUNTS = torch.tensor([3.0, 1.0, 2.0, 5.0, 0.0, 4.0])
TABLE = torch.tensor([[2.0, 3.0], [1.0, 2.0], [1.0, 4.0], [3.0, 5.0],
                      [0.5, 1.0], [2.0, 6.0]])


def feature_stats(features: torch.Tensor) -> list:
    """
    特徴を足し合わせて, 平均と共分散を返す関数

    Parameters
    ----------
    features: torch.Tensor
        特徴

    Returns
    ----------
    values: list
        平均と共分散
    """
    statistics = FeatureStatistics()
    statistics.add(features)
    values = [part.tolist() for part in statistics.mean_cov()]

    return values


CASES: dict[str, tuple[Callable, tuple]] = {
    "利得": (
        lambda *values: generalized_advantages(
            *values, [4, 2], 0.9, 0.8
        ).tolist(), (AMOUNTS, SCORES, SCORES[:2])
    ),
    "異常検知の適合率": (average_precision, (SCORES, FLAGS)),
    "上位の適合率": (lambda *values: precision_at_k(*values, 2),
               (SCORES, MARKS)),
    "効果の並べ方": (qini_coefficient, (SCORES, FLAGS, AMOUNTS)),
    "上位の効果": (lambda *values: uplift_at_k(*values, 0.5),
              (SCORES, FLAGS, AMOUNTS)),
    "分位点の予測": (lambda *values: pinball_loss(*values, [0.5, 0.9]),
               (AMOUNTS, TABLE)),
    "発注の損": (lambda *values: order_cost(*values, 3, 1, AMOUNTS * 0),
             (AMOUNTS, TABLE[:, 1])),
    "値段の弾力性": (price_elasticity, (AMOUNTS + 1, AMOUNTS + 0.5)),
    "値段の利益": (lambda price, units: profit_lift(price, [0, 0.1], units),
              (AMOUNTS + 1, TABLE)),
    "特徴の平均と共分散": (feature_stats, (TABLE,)),
    "特徴の分布の距離": (
        frechet_distance, (TABLE[0], torch.eye(2), TABLE[1], 2 * torch.eye(2))
    )
}


@pytest.mark.parametrize("place", [
    "pretended", pytest.param("mps", marks=needs_mps)
])
@pytest.mark.parametrize("name", CASES)
def test_values_on_gpu_are_measured(name: str, place: str) -> None:
    """
    GPU にある値を渡しても, CPU の値を渡したときと同じ結果になることを確かめる
    関数

    Parameters
    ----------
    name: str
        確かめる関数の名前
    place: str
        値を置く所 (pretended は, GPU のふりをする tensor)

    Returns
    ----------
    None
    """
    measure, values = CASES[name]
    moved = [value.as_subclass(Pretended) if place == "pretended"
             else value.to(place) for value in values]
    assert measure(*moved) == measure(*values)
