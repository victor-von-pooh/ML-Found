import math
import random

import numpy as np

from ml_found.search.moves import Mover
from ml_found.search.variables import Variable, random_batch

# 初めの温度を決めるために, 全て採用しながら動く回数の上限と, 全体に対する割合
WARMUP_COUNT = 300
WARMUP_SHARE = 0.1

# 悪くなる動きを, 初めにこの割合で採用する温度から始める
START_ACCEPT = 0.4

# 温度を決める段で計算できる組が続かなかった場合に, 冷やす段で温度を決める
# までに見る動きの数
SCALE_COUNT = 20

# 終わりの温度の, 初めの温度に対する割合
END_TEMPERATURE = 1e-3

# 最後に, 良くなる動きだけを採用して仕上げる回数の割合
FINISH_SHARE = 0.1

# 守る条件の重みを見直す回数と, 1 回に変える倍率
WEIGHT_PERIOD = 50
WEIGHT_FACTOR = 1.5

# 守る条件の重みの, 初めの値に対する下限と上限
WEIGHT_LIMITS = (1e-6, 1e9)

# 最近の採用した割合を数えるときに, 1 回ごとに昔の回を薄める割合
MEMORY = 0.99

# 採用が続いているとみなす, 最近の採用した割合の下限. これより大きいと, 次に採用
# されるまでに試す見込みの数が 1 になり, まとめて渡せなくなる
CHAINED_RATE = 2 / 3

# 計算できない組の費用と破った量
UNKNOWN = (math.inf, math.inf)


class Annealing:
    # 順番, 整数, 番号の選択と, 連続の値の混ざったものを探す焼きなまし.
    # ask で試す組を受け取り, tell で費用と破った量を返すと 1 段進む
    def __init__(
        self, variables: dict[str, Variable], budget: int, seed: int,
        batch_size: int = 1
    ):
        # 決めるもの, 試す回数, 一度に渡せる組の数を保存
        self.variables = variables
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.mover = Mover(variables, self.rng)

        # 温度を決める段, 冷やす段, 仕上げの段の終わりの回数
        warmup = min(WARMUP_COUNT, int(budget * WARMUP_SHARE))
        self.warm_end = 1 + warmup
        self.cool_end = max(
            self.warm_end, budget - int(budget * FINISH_SHARE)
        )

        # 今の組と最良の組, その費用と破った量 (初めは無作為に選んだ組)
        first = random_batch(variables, np.random.default_rng([seed, 0]), 1)
        self.state = {name: array[0] for name, array in first.items()}
        self.now = UNKNOWN
        self.best_state = self.state
        self.best = UNKNOWN

        # 試した回数, 温度, 守る条件の重み, 最近の採用した割合. 温度は, 費用の
        # 変化の大きさが分かるまで無限大 (計算できる組への動きを全て採用)
        self.tried = 0
        self.start_temperature = math.inf
        self.weight = 1.0
        self.first_weight = 1.0
        self.rate = 0.5

        # 重みを見直すまでの, 条件を守った回数と破った回数
        self.seen = [0, 0]

        # 温度を決める段で見た, 動く前と後の費用と破った量
        self.changes: list[tuple[float, float, float, float]] = []

        # 渡して結果を待っている組と, その動かし方
        self.asked: list[dict[str, np.ndarray]] = []
        self.moved: list[tuple[str, int, list[int]]] = []

    def ask(self) -> dict[str, np.ndarray]:
        """
        次に試す組を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        batch: dict[str, np.ndarray]
            名前ごとの値, 1 つ目の次元が組
        """
        # 初めの 1 回は, 今の組そのもの
        if self.tried == 0:
            self.asked, self.moved = [self.state], []
        else:
            # まとめて渡せる場合は, 次に採用されるまでに試す見込みの数だけ作る.
            # 採用が続いていれば, 次に断られるまでの数にする (その組より後ろの結
            # 果は使わずに捨てる)
            width, chained = min(self.batch_size, self.steps_left()), False
            if self.tried >= self.warm_end:
                chained = self.chained
                rare = 1 - self.rate if chained else self.rate
                expected = round(1 / max(rare, 1 / self.batch_size))
                width = min(width, max(expected, 1))

            # 採用が続いていれば, 採用されるとみなして前の組から順に, そうでな
            # ければ, どれも今の組から動かす
            self.asked, self.moved, state = [], [], self.state
            for _ in range(width):
                candidate, moved = self.mover.propose(state)
                self.asked.append(candidate)
                self.moved.append(moved)
                if chained:
                    state = candidate
        batch = {
            name: np.stack([candidate[name] for candidate in self.asked])
            for name in self.variables
        }

        return batch

    @property
    def chained(self) -> bool:
        """
        採用が続いているとみなすかを取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        chained: bool
            最近の採用した割合が CHAINED_RATE より大きければ True
        """
        chained = self.rate > CHAINED_RATE

        return chained

    def steps_left(self) -> int:
        """
        今の段で試せる残りの回数を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        left: int
            1 以上の回数 (仕上げの段は数えず, まとめて渡せる上限)
        """
        # 段の途中で採用の決まりが変わらないように, 段の終わりまでに制限
        left = self.batch_size
        for end in (self.warm_end, self.cool_end):
            if self.tried < end:
                left = end - self.tried
                break

        return left

    def tell(self, costs: list[float], broken: list[float]) -> None:
        """
        試した組の結果を受け取り, 次の組に進む関数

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
        # 試した回数で段を判定し, 最良の組を更新
        results = list(zip(costs, broken))
        tried = self.tried
        self.tried += len(results)
        for candidate, result in zip(self.asked, results):
            if is_better(result, self.best):
                self.best, self.best_state = result, candidate

        # 段ごとの決まりで, 今の組を更新
        if tried == 0:
            self.now = results[0]
        elif tried < self.warm_end:
            self.changes += [(*self.now, *result) for result in results]
            self.state, self.now = self.asked[-1], results[-1]
        else:
            self.select(results, tried)

        # 温度を決める段と冷やす段の終わりでは, 最良の組に戻る
        for end in (self.warm_end, self.cool_end):
            if tried < end <= self.tried:
                self.state, self.now = self.best_state, self.best
                self.rate = 0.5 if end == self.warm_end else 0.01
        if tried < self.warm_end <= self.tried:
            self.set_scale()

    def select(self, results: list[tuple[float, float]], tried: int) -> None:
        """
        冷やす段と仕上げの段で, 採用する組を決める関数

        Parameters
        ----------
        results: list[tuple[float, float]]
            ask の組ごとの費用と破った量
        tried: int
            この結果より前に試した回数

        Returns
        ----------
        None
        """
        # 計算できない組ばかりで温度が決まっていなければ, ここで決定
        if math.isinf(self.start_temperature):
            changes = [(*self.now, *result) for result in results]
            self.changes += [item for item in changes if is_known(item)]
            if len(self.changes) >= SCALE_COUNT:
                self.set_scale()

        # 前から順に見て, 後ろの組が続きにならない所で終了 (採用が続くとみなし
        # て作った組なら採用しなかった組, そうでなければ採用した組)
        chained, finishing = self.chained, tried >= self.cool_end
        temperature = self.temperature(tried)
        for candidate, moved, result in zip(self.asked, self.moved, results):
            if finishing:
                accepted = not is_better(self.now, result)
            else:
                rise = energy_change(self.now, result, self.weight)
                accepted = rise <= 0 or (
                    math.isfinite(rise)
                    and self.rng.random() < math.exp(-rise / temperature)
                )
            self.mover.learn(moved, accepted, result != self.now)
            self.rate = MEMORY * self.rate + (1 - MEMORY) * accepted
            if accepted:
                self.state, self.now = candidate, result
            self.adjust_weight()
            if accepted != chained:
                break

    def temperature(self, tried: int) -> float:
        """
        冷やす段の温度を求める関数

        Parameters
        ----------
        tried: int
            試した回数

        Returns
        ----------
        temperature: float
            初めの温度から終わりの温度まで, 同じ割合で下がる値. 初めの温度が
            決まるまでは無限大
        """
        # 冷やす段の中の進み具合から計算
        length = max(self.cool_end - self.warm_end, 1)
        progress = (tried - self.warm_end) / length
        temperature = self.start_temperature * END_TEMPERATURE ** progress

        return temperature

    def adjust_weight(self) -> None:
        """
        守る条件の重みを, 条件を守れているかに合わせて変える関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 破ってばかりなら重く, 守ってばかりなら軽くする. 条件を守る組と破る
        # 組の境目に良い組があることが多く, 境目の両側を行き来させるため
        self.seen[self.now[1] > 0] += 1
        if sum(self.seen) < WEIGHT_PERIOD:
            return
        if self.seen[0] == 0:
            self.weight *= WEIGHT_FACTOR
        elif self.seen[1] == 0:
            self.weight /= WEIGHT_FACTOR
        low, high = (limit * self.first_weight for limit in WEIGHT_LIMITS)
        self.weight = min(max(self.weight, low), high)
        self.seen = [0, 0]

    def set_scale(self) -> None:
        """
        動いた結果から, 守る条件の重みと初めの温度を決める関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 計算できた組どうしの, 費用と破った量の変化
        pairs = [item for item in self.changes if is_known(item)]
        costs = [abs(new[2] - new[0]) for new in pairs if new[2] != new[0]]
        amounts = [abs(new[3] - new[1]) for new in pairs if new[3] != new[1]]

        # 破った量の変化が, 費用の変化と同じくらいに効く重みから開始
        if amounts:
            cost = sum(costs) / len(costs) if costs else 1.0
            self.weight = cost / (sum(amounts) / len(amounts))
        self.first_weight = self.weight

        # 悪くなった動きの平均の大きさを, 決めた割合で採用する温度
        # (Ben-Ameur 2004 の初めの見積もり)
        rises = [
            rise for item in pairs
            if (rise := energy_change(item[:2], item[2:], self.weight)) > 0
        ]
        if rises:
            average = sum(rises) / len(rises)
            self.start_temperature = -average / math.log(START_ACCEPT)
        self.changes = []

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            今の組と最良の組, 温度, 重み, 乱数の状態など
        """
        # 組の配列は書き換えないので, 写さずに保存
        state = {name: getattr(self, name) for name in STATE_NAMES}
        state["seen"] = list(self.seen)
        state["changes"] = list(self.changes)
        state["mover"] = self.mover.state_dict()
        state["rng"] = self.rng.getstate()

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        state_dict で取得した状態を戻す関数

        Parameters
        ----------
        state: dict
            今の組と最良の組, 温度, 重み, 乱数の状態など

        Returns
        ----------
        None
        """
        # 後で書き換えるリストは写して保存
        for name in STATE_NAMES:
            setattr(self, name, state[name])
        self.seen = list(state["seen"])
        self.changes = list(state["changes"])
        self.mover.load_state_dict(state["mover"])
        self.rng.setstate(state["rng"])


# 状態として保存する属性の名前
STATE_NAMES = (
    "state", "now", "best_state", "best", "tried", "start_temperature",
    "weight", "first_weight", "rate", "seen", "changes", "asked", "moved"
)


def is_better(
    new: tuple[float, float], old: tuple[float, float]
) -> bool:
    """
    守る条件を破った量, 費用の順に比べ, 良くなったかを判定する関数

    Parameters
    ----------
    new: tuple[float, float]
        新しい組の費用と破った量
    old: tuple[float, float]
        前の組の費用と破った量

    Returns
    ----------
    better: bool
        破った量が減ったか, 同じ量で費用が減った場合は True
    """
    better = (new[1], new[0]) < (old[1], old[0])

    return better


def is_known(numbers: tuple[float, ...]) -> bool:
    """
    費用と破った量を, 全て計算できたかを判定する関数

    Parameters
    ----------
    numbers: tuple[float, ...]
        1 つ以上の組の費用と破った量

    Returns
    ----------
    known: bool
        全て有限の数なら True
    """
    known = all(math.isfinite(number) for number in numbers)

    return known


def energy_change(
    old: tuple[float, float], new: tuple[float, float], weight: float
) -> float:
    """
    費用に, 重みを掛けた破った量を足した値の変化を求める関数

    Parameters
    ----------
    old: tuple[float, float]
        動く前の費用と破った量
    new: tuple[float, float]
        動いた後の費用と破った量
    weight: float
        守る条件の重み

    Returns
    ----------
    change: float
        正の値なら悪化. 計算できない組に動く場合は無限大, 計算できない組から
        動く場合は負の無限大か 0
    """
    # 計算できない組どうしは同じ良さ, 計算できる組を優先
    if not is_known(new):
        change = math.inf if is_known(old) else 0.0
    elif not is_known(old):
        change = -math.inf
    else:
        change = new[0] - old[0] + weight * (new[1] - old[1])

    return change
