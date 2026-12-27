import math
from typing import Optional

import numpy as np

from ml_found.search.variables import Variable

# 初めの分布の幅 (0 から 1 に直した範囲に対する割合)
SIGMA_START = 0.3

# 計算できない組ばかりの場合に狭める, 分布の幅の下限. 式に渡す値は float32
# なので, これより狭めても値はほとんど変わらない
SIGMA_FLOOR = 1e-6

# 最近の世代の良さの幅が, 最良の値に対してこれより小さければ, 収束とみなす.
# 決まった大きさや初めの世代の幅は基準にしない. 費用の単位が小さい場合や, 初めの
# 費用だけが桁違いに大きい場合に, 途中で収束とみなすため
VALUE_TOLERANCE = 1e-12

# 分布の幅が, 初めの幅のこの割合より小さくなれば収束, 大きくなれば発散
SIGMA_LIMITS = (1e-12, 1e4)

# 共分散行列の条件数の上限
CONDITION_LIMIT = 1e14

# 守る条件を守れた組の割合が, この範囲を外れたら重みを変える
FEASIBLE_RANGE = (0.2, 0.5)

# 1 世代で守る条件の重みに掛ける倍率
WEIGHT_FACTOR = 1.1

# 破った量が, 最近の平均のこの割合より減っていれば, 重みを増やさない
COOLING = 0.97

# 0 で割らないための, 割る数の下限
TINY = 1e-300


class CmaEs:
    # 良い点の散らばり方を共分散行列で学びながら, 分布を寄せていく進化戦略.
    # 式の番号と既定の値は Hansen, The CMA Evolution Strategy: A Tutorial
    # (arXiv:1604.00772) の付録 A
    def __init__(
        self, mean: np.ndarray, sigma: float, size: Optional[int] = None
    ):
        # 次元, 1 世代の点の数 (48), 良い方から数えて使う点の数
        self.dim = len(mean)
        self.size = size or 4 + int(3 * math.log(self.dim))
        self.half = self.size // 2

        # 分布の中心と幅, 世代の数
        self.mean = np.array(mean, dtype=float)
        self.sigma = float(sigma)
        self.first_sigma = float(sigma)
        self.generation = 0

        # 分布の幅と共分散行列の進化パス (最近の動きの和), 共分散行列
        self.path_sigma = np.zeros(self.dim)
        self.path = np.zeros(self.dim)
        self.cov = np.eye(self.dim)

        # 共分散行列の固有値の平方根と固有ベクトル, 計算した世代
        self.scales = np.ones(self.dim)
        self.basis = np.eye(self.dim)
        self.decomposed = 0

        # 重みと学習率の計算
        self.set_rates()

    def set_rates(self) -> None:
        """
        重みと学習率を, 次元と 1 世代の点の数から決める関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 重みの元の形 (49) と, 良い半分, 悪い半分の有効な点の数
        dim = self.dim
        ranks = np.arange(1, self.size + 1)
        raw = math.log((self.size + 1) / 2) - np.log(ranks)
        good, bad = raw[:self.half], raw[self.half:]
        effective = float(good.sum() ** 2 / (good ** 2).sum())
        effective_bad = float(bad.sum() ** 2 / (bad ** 2).sum())
        self.effective = effective

        # 進化パスの学習率 (56) と, 共分散行列の学習率 (57), (58)
        ratio = effective / dim
        self.rate_path = (4 + ratio) / (dim + 4 + 2 * ratio)
        self.rate_one = 2 / ((dim + 1.3) ** 2 + effective)
        self.rate_many = min(
            1 - self.rate_one,
            2 * (0.25 + effective + 1 / effective - 2)
            / ((dim + 2) ** 2 + effective)
        )

        # 重み (50) から (53). 良い半分の和は 1, 悪い半分は, 共分散行列が
        # 正定値のままになる大きさの負の値
        limit = min(
            1 + self.rate_one / self.rate_many,
            1 + 2 * effective_bad / (effective + 2),
            (1 - self.rate_one - self.rate_many) / (dim * self.rate_many)
        )
        self.weights = np.where(
            raw >= 0, raw / good.sum(), limit * raw / -bad.sum()
        )

        # 幅の学習率と変化の抑え (55), 標準正規分布に従う点の長さの期待値.
        # 学習率の分母の 5 は論文の値 (著者の実装の pycma では 3)
        self.rate_sigma = (effective + 2) / (dim + effective + 5)
        self.damping = 1 + self.rate_sigma + 2 * max(
            0.0, math.sqrt((effective - 1) / (dim + 1)) - 1
        )
        self.length = math.sqrt(dim) * (
            1 - 1 / (4 * dim) + 1 / (21 * dim ** 2)
        )

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """
        今の分布から 1 世代分の点を選ぶ関数, (38) から (40)

        Parameters
        ----------
        rng: np.random.Generator
            乱数生成器

        Returns
        ----------
        points: np.ndarray
            点の数, 次元の順の配列
        """
        normal = rng.standard_normal((self.size, self.dim))
        steps = (normal * self.scales) @ self.basis.T
        points = self.mean + self.sigma * steps

        return points

    def update(self, points: np.ndarray) -> None:
        """
        良い順に並べた点から, 分布を直す関数

        Parameters
        ----------
        points: np.ndarray
            sample の点を, 良い順に並べたもの

        Returns
        ----------
        None
        """
        # 良い半分の重み付きの平均に, 分布の中心を移動 (41), (42)
        self.generation += 1
        steps = (points - self.mean) / self.sigma
        step = self.weights[:self.half] @ steps[:self.half]
        self.mean = self.mean + self.sigma * step

        # 散らばりの向きをそろえた動きから, 幅の進化パスを更新 (43)
        rate = self.rate_sigma
        even = self.basis @ ((step @ self.basis) / self.scales)
        self.path_sigma = (1 - rate) * self.path_sigma + even * math.sqrt(
            rate * (2 - rate) * self.effective
        )
        ratio = float(np.linalg.norm(self.path_sigma)) / self.length

        # 共分散行列の進化パスを更新 (45). 幅が急に広がる間は動きを足さない
        fade = 1 - (1 - rate) ** (2 * self.generation)
        steady = ratio / math.sqrt(fade) < 1.4 + 2 / (self.dim + 1)
        self.path = (1 - self.rate_path) * self.path
        if steady:
            self.path = self.path + step * math.sqrt(
                self.rate_path * (2 - self.rate_path) * self.effective
            )

        # 共分散行列 (46), (47) と, 幅 (44) を更新
        self.update_cov(steps, steady)
        self.sigma *= math.exp(min(1.0, rate / self.damping * (ratio - 1)))

        # 固有値の計算は重いので, 行列が少し変わるまでの世代は省く (B.2)
        period = 1 / (10 * self.dim * (self.rate_one + self.rate_many))
        if self.generation - self.decomposed >= max(1, int(period)):
            self.decomposed = self.generation
            values, self.basis = np.linalg.eigh(self.cov)
            self.scales = np.sqrt(np.maximum(values, TINY))

    def update_cov(self, steps: np.ndarray, steady: bool) -> None:
        """
        共分散行列を直す関数, (46), (47)

        Parameters
        ----------
        steps: np.ndarray
            良い順に並べた, 中心からの動き (幅で割ったもの)
        steady: bool
            進化パスに動きを足したかどうか

        Returns
        ----------
        None
        """
        # 負の重みは, 動きの長さによらず行列が正定値のままになる大きさに調整
        lengths = (((steps @ self.basis) / self.scales) ** 2).sum(axis=1)
        weights = np.where(
            self.weights >= 0, self.weights,
            self.weights * self.dim / np.maximum(lengths, TINY)
        )

        # 今の行列を残す割合. 進化パスに動きを足さなかった分の減りを補う
        keep = 1 - self.rate_one - self.rate_many * self.weights.sum()
        if not steady:
            keep += self.rate_one * self.rate_path * (2 - self.rate_path)

        # 進化パスの向きと 1 世代の点の散らばりを加え, 丸めのずれを対称に修正
        cov = (
            keep * self.cov
            + self.rate_one * np.outer(self.path, self.path)
            + self.rate_many * (steps.T * weights) @ steps
        )
        self.cov = (cov + cov.T) / 2

    def is_finished(self) -> bool:
        """
        分布がこれ以上は意味のある動きをしないかを判定する関数 (B.3)

        Parameters
        ----------
        None

        Returns
        ----------
        finished: bool
            分布が縮みきったか, 広がりすぎたか, 数値が不安定になった場合は
            True
        """
        # 幅の変化と, 共分散行列の条件数の確認
        growth = self.sigma / self.first_sigma
        low, high = float(self.scales.min()), float(self.scales.max())
        finished = (
            not math.isfinite(growth * high)
            or growth * high < SIGMA_LIMITS[0]
            or growth * high > SIGMA_LIMITS[1]
            or (high / max(low, TINY)) ** 2 > CONDITION_LIMIT
        )

        return finished

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            1 世代の点の数と, 分布の状態
        """
        state = {name: getattr(self, name) for name in CMA_NAMES}

        return state


# 1 回の CMA-ES の状態として保存する属性の名前 (配列は書き換えずに置き換える
# ので, 写さずに保存できる)
CMA_NAMES = (
    "size", "mean", "sigma", "first_sigma", "generation", "path_sigma",
    "path", "cov", "scales", "basis", "decomposed"
)


class Evolution:
    # 連続の値だけを探す CMA-ES. 収束するたびに, 1 世代の点の数を 2 倍にして
    # 別の場所から始め直す (Auger, Hansen 2005 の IPOP-CMA-ES). 計算できない
    # 組ばかりの場合は, 計算できた点の周りに範囲を狭める.
    # ask で試す組を受け取り, tell で費用と破った量を返すと 1 世代進む
    def __init__(self, variables: dict[str, Variable], seed: int):
        # 決めるものと乱数生成器を保存
        self.variables = variables
        self.rng = np.random.default_rng([seed, 0])

        # 名前ごとの値を 1 列に並べた場合の, 下限と範囲の広さ
        items = list(variables.values())
        counts = [item.count for item in items]
        self.low, high = (np.concatenate([
            np.broadcast_to(limit, count)
            for limit, count in zip(limits, counts)
        ]) for limits in ([item.low for item in items],
                          [item.high for item in items]))
        self.span = high - self.low
        self.splits = np.cumsum(counts)[:-1]

        # 1 回目の分布を, 無作為に選んだ場所に用意
        self.asked = np.zeros((0, len(self.low)))
        self.start(None, None)

    def start(
        self, size: Optional[int], center: Optional[np.ndarray],
        sigma: float = SIGMA_START
    ) -> None:
        """
        分布を作り直す関数

        Parameters
        ----------
        size: Optional[int]
            1 世代の点の数, None の場合は次元から決める
        center: Optional[np.ndarray]
            分布の中心, None の場合は範囲の中から無作為に選ぶ
        sigma: float = SIGMA_START
            分布の幅

        Returns
        ----------
        None
        """
        # 計算できない組ばかりになった場合に中心にする, 計算できた点を初期化
        # (世代ごとに, その世代の最良の点に更新)
        self.anchor = center
        if center is None:
            center = self.rng.random(len(self.low))

        # 分布を用意. 狭い幅から始めても, 収束と発散は同じ幅を基準に判定
        self.cma = CmaEs(center, sigma, size)
        self.cma.first_sigma = SIGMA_START

        # 世代ごとの最良の値, 守る条件の重み, 破った量の平均を初期化
        self.recent: list[float] = []
        self.weight: Optional[float] = None
        self.amount: Optional[float] = None

    def ask(self) -> dict[str, np.ndarray]:
        """
        次の 1 世代で試す組を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        batch: dict[str, np.ndarray]
            名前ごとの値, 1 つ目の次元が組
        """
        # 範囲を出た値は端で折り返して評価し, 分布は折り返す前の点で更新
        # (端に寄せた点で更新すると, 分布の幅が正しく学べないため)
        self.asked = self.cma.sample(self.rng)
        offset = np.mod(self.asked, 2)
        folded = np.where(offset <= 1, offset, 2 - offset)
        parts = np.split(
            self.low + self.span * folded, self.splits, axis=1
        )
        batch = dict(zip(self.variables, parts))

        return batch

    def tell(self, costs: list[float], broken: list[float]) -> None:
        """
        試した組の結果を受け取り, 分布を直す関数

        Parameters
        ----------
        costs: list[float]
            ask の組ごとの費用, 計算できない組は無限大
        broken: list[float]
            ask の組ごとの, 守る条件を破った量. 計算できない組は無限大

        Returns
        ----------
        None
        """
        # 良い順に並べ, 1 つも計算できなかった場合は範囲を狭めて始め直す
        fitness = self.rank_values(np.array(costs), np.array(broken))
        order = np.argsort(fitness, kind="stable")
        best = float(fitness[order[0]])
        if not math.isfinite(best):
            self.narrow()
            return

        # 最良の点を保存し, 分布を更新
        self.anchor = self.asked[order[0]].copy()
        self.cma.update(self.asked[order])

        # 収束したかを判定し, 収束した場合は別の場所から始め直す
        self.recent.append(best)
        length = 10 + math.ceil(30 * self.cma.dim / self.cma.size)
        self.recent = self.recent[-length:]
        flat = False
        if len(self.recent) == length:
            values = [*self.recent, *fitness.tolist()]
            flat = max(values) - min(values) <= VALUE_TOLERANCE * abs(best)
        if flat or self.cma.is_finished():
            self.start(2 * self.cma.size, None)

    def narrow(self) -> None:
        """
        1 世代の組を 1 つも計算できなかった場合に, 分布を作り直す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 計算できた点があれば, そこを中心に幅を半分にする. 計算できる範囲が
        # 狭いと, 別の場所や多くの点を試しても, ほとんどが範囲の外になるため.
        # 計算できた点が無いか, 狭めきった場合は, 別の場所から始め直す
        sigma = min(self.cma.sigma, SIGMA_START) / 2
        if self.anchor is None or sigma < SIGMA_FLOOR:
            self.start(self.cma.size, None)
        else:
            self.start(self.cma.size, self.anchor, sigma)

    def rank_values(
        self, costs: np.ndarray, broken: np.ndarray
    ) -> np.ndarray:
        """
        組を並べる値を, 費用に重みを掛けた破った量を足して求める関数

        Parameters
        ----------
        costs: np.ndarray
            費用
        broken: np.ndarray
            守る条件を破った量

        Returns
        ----------
        fitness: np.ndarray
            小さいほど良い値
        """
        # 条件を破る組が出るまでは, 費用だけで比較
        known = np.isfinite(costs) & np.isfinite(broken)
        bad = known & (broken > 0)
        if self.weight is None and not bad.any():
            return np.where(known, costs, np.inf)

        # 初めの重みは, 破った量の差が, 費用の差と同じくらいに効く大きさ
        if self.weight is None:
            spread = float(np.ptp(costs[known]))
            self.weight = (spread or 1.0) / float(np.median(broken[bad]))

        # 守れた組が少なく, 破った量が減ってもいなければ重く, 多ければ軽くする
        if known.any():
            share = float((broken[known] == 0).mean())
            amount = float(np.median(broken[known]))
            stuck = self.amount is None or amount > COOLING * self.amount
            if share < FEASIBLE_RANGE[0] and stuck:
                self.weight *= WEIGHT_FACTOR
            elif share > FEASIBLE_RANGE[1]:
                self.weight /= WEIGHT_FACTOR
            before = amount if self.amount is None else self.amount
            self.amount = 0.8 * before + 0.2 * amount
        fitness = np.full(len(costs), np.inf)
        fitness[known] = costs[known] + self.weight * broken[known]

        return fitness

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            分布, 渡している点, 計算できた点, 守る条件の重み, 乱数の状態など
        """
        state = {
            "cma": self.cma.state_dict(), "asked": self.asked,
            "anchor": self.anchor,
            "recent": list(self.recent), "weight": self.weight,
            "amount": self.amount, "rng": self.rng.bit_generator.state
        }

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        state_dict で取得した状態を戻す関数

        Parameters
        ----------
        state: dict
            分布, 渡している点, 計算できた点, 守る条件の重み, 乱数の状態など

        Returns
        ----------
        None
        """
        # 重みと学習率は点の数から計算し直し, 分布の状態を復元
        saved = state["cma"]
        self.cma = CmaEs(saved["mean"], saved["sigma"], saved["size"])
        for name in CMA_NAMES:
            setattr(self.cma, name, saved[name])
        self.asked = state["asked"]
        self.anchor = state["anchor"]
        self.recent = list(state["recent"])
        self.weight = state["weight"]
        self.amount = state["amount"]
        self.rng.bit_generator.state = state["rng"]
