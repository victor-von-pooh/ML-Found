import math
import random

import numpy as np

from ml_found.search.variables import Variable

# 連続の値と整数を動かす幅の, 初めの値と下限, 上限
STEP_START = 0.2
STEP_LIMITS = (1e-9, 0.5)

# 動かす幅は採用した割合がこの値に近づくように 1 回ごとに変える
STEP_TARGET = 0.3
STEP_RATE = 0.2

# 連続の値と整数を, 今の値と関係なく範囲の中から選び直す割合
RESET_RATE = 0.05

# 動かし方を選ぶ割合のうち, 全てに同じだけ配る分の合計
EVEN_SHARE = 0.3

# 動かし方ごとの採用した割合を数えるときに, 1 回ごとに昔の回を薄める割合
MEMORY = 0.995

# 種類ごとの動かし方
ORDER_MOVES = ("reverse", "insert", "swap", "rotate")
ELEMENT_MOVES = ("one", "swap", "two")
STEP_MOVES = (*ELEMENT_MOVES, "transfer")


def fold(value: float, low: float, high: float) -> float:
    """
    範囲を出た値を, 端で折り返して範囲に戻す関数

    Parameters
    ----------
    value: float
        動かした後の値
    low: float
        下限
    high: float
        上限

    Returns
    ----------
    folded: float
        範囲の中の値
    """
    # 端で跳ね返る動きと同じ位置を計算
    span = high - low
    offset = (value - low) % (2 * span)
    folded = low + (offset if offset <= span else 2 * span - offset)
    folded = min(max(folded, low), high)

    return folded


def move_order(row: np.ndarray, move: str, rng: random.Random) -> None:
    """
    並べ替えを 1 か所だけ変える関数

    Parameters
    ----------
    row: np.ndarray
        並べ替え
    move: str
        ORDER_MOVES のどれか
    rng: random.Random
        乱数生成器

    Returns
    ----------
    None
    """
    # 2 つの入れ替えでは直せない割り当てのため, 離れた 3 つの値を回す
    size = len(row)
    if move == "rotate" and size > 2:
        places = rng.sample(range(size), 3)
        row[places] = row[[places[1], places[2], places[0]]]
        return

    # 近い位置ほど採用されやすいので, 区間の長さは対数で一様に選択
    gap = min(int(math.exp(rng.random() * math.log(size))), size - 1)
    start = rng.randrange(size - gap)
    last = start + gap

    # 区間の反転, 端の 1 個から 3 個の並びの移動, 両端の入れ替え
    if move == "reverse":
        row[start:last + 1] = row[start:last + 1][::-1].copy()
    elif move == "insert":
        length = min(rng.randint(1, 3), gap)
        shift = length if rng.random() < 0.5 else -length
        row[start:last + 1] = np.roll(row[start:last + 1], shift)
    else:
        row[start], row[last] = row[last], row[start]


class Mover:
    def __init__(self, variables: dict[str, Variable], rng: random.Random):
        # 決めるものと乱数生成器を保存
        self.variables = variables
        self.rng = rng

        # 動かす名前を選ぶ割合. 半分は名前ごとに同じ, 残りは要素の数に比例
        self.names = list(variables)
        total = sum(item.elements for item in variables.values())
        self.weights = [
            0.5 / len(variables) + 0.5 * item.elements / total
            for item in variables.values()
        ]

        # 連続の値と整数の, 要素ごとの動かす幅 (1 行目と 2 行目で別)
        self.steps = {
            name: np.full((2, item.count), STEP_START)
            for name, item in variables.items()
            if item.kind in ("real", "integer")
        }

        # 名前と動かし方ごとの, 採用した回数と試した回数
        self.moves = {
            name: ORDER_MOVES if item.kind == "order"
            else STEP_MOVES if name in self.steps else ELEMENT_MOVES
            for name, item in variables.items()
        }
        self.counts = {
            name: [[1.0, 2.0] for _ in moves]
            for name, moves in self.moves.items()
        }

    def choose_move(self, name: str) -> int:
        """
        動かし方を, 最近の採用した割合に応じて選ぶ関数

        Parameters
        ----------
        name: str
            動かす名前

        Returns
        ----------
        move: int
            動かし方の番号
        """
        # 課題に合う動かし方を増やし, 合わないものも少しは試し続ける
        counts = self.counts[name]
        rates = [accepted / tried for accepted, tried in counts]
        total = max(sum(rates), 1e-300)
        shares = [
            EVEN_SHARE / len(rates) + (1 - EVEN_SHARE) * rate / total
            for rate in rates
        ]
        move = self.rng.choices(range(len(shares)), shares)[0]

        return move

    def propose(
        self, state: dict[str, np.ndarray]
    ) -> tuple[dict[str, np.ndarray], tuple[str, int, list[int]]]:
        """
        今の組を少しだけ変えた組を作る関数

        Parameters
        ----------
        state: dict[str, np.ndarray]
            今の組

        Returns
        ----------
        candidate: dict[str, np.ndarray]
            1 つの名前の値だけを変えた組
        moved: tuple[str, int, list[int]]
            変えた名前, 動かし方の番号, 動かす幅を直す要素の番号
        """
        # 動かす名前と動かし方を選択
        name = self.names[0]
        if len(self.names) > 1:
            name = self.rng.choices(self.names, self.weights)[0]
        variable = self.variables[name]
        single = variable.kind != "order" and variable.count == 1
        move = 0 if single else self.choose_move(name)

        # 選んだ名前の値だけを変更
        array = state[name].copy()
        stepped: list[int] = []
        if variable.kind == "order":
            row = array[self.rng.randrange(variable.count)]
            move_order(row, self.moves[name][move], self.rng)
        else:
            stepped = self.move_elements(
                array, self.moves[name][move], variable
            )
        candidate = {**state, name: array}

        return candidate, (name, move, stepped)

    def move_elements(
        self, array: np.ndarray, move: str, variable: Variable
    ) -> list[int]:
        """
        順番ではない値の要素を 1 つか 2 つ動かす関数

        Parameters
        ----------
        array: np.ndarray
            要素の並び
        move: str
            STEP_MOVES のどれか
        variable: Variable
            決めるもの

        Returns
        ----------
        stepped: list[int]
            動かす幅を使った要素の番号
        """
        # 1 つだけ動かす場合
        first = self.rng.randrange(variable.count)
        if move == "one":
            return self.move_one(array, first, variable)

        # 2 つ目の要素を選び, 値を入れ替えるか, 片方から片方に移す
        second = self.rng.randrange(variable.count - 1)
        second += second >= first
        if move == "swap" and array[first] != array[second] and all(
            low <= array[other] <= high for (low, high), other in (
                (variable.ends(first), second), (variable.ends(second), first)
            )
        ):
            array[first], array[second] = array[second], array[first]
            return []
        if move == "transfer":
            shift = min(
                abs(self.draw_shift(1, first, variable)),
                variable.ends(first)[1] - array[first],
                array[second] - variable.ends(second)[0]
            )
            array[first] += shift
            array[second] -= shift
            return [first]

        # 入れ替えても変わらないか範囲を出る場合は, 別々に動かす
        stepped = self.move_one(array, first, variable)
        stepped += self.move_one(array, second, variable)

        return stepped

    def move_one(
        self, array: np.ndarray, index: int, variable: Variable
    ) -> list[int]:
        """
        要素を 1 つ, 別の値に動かす関数

        Parameters
        ----------
        array: np.ndarray
            要素の並び
        index: int
            動かす要素の番号
        variable: Variable
            決めるもの

        Returns
        ----------
        stepped: list[int]
            動かす幅を使った要素の番号
        """
        # binary は反転, choice は今と違う番号に変更
        if variable.kind == "binary":
            array[index] = 1 - array[index]
            return []
        if variable.kind == "choice":
            other = self.rng.randrange(variable.size - 1)
            array[index] = other + (other >= array[index])
            return []

        # 連続の値と整数は, ときどき選び直す
        low, high = variable.ends(index)
        if self.rng.random() >= RESET_RATE:
            value = float(array[index]) + self.draw_shift(0, index, variable)
            array[index] = fold(value, low, high)
            return [index]
        if variable.kind == "integer":
            array[index] = self.rng.randint(low, high)
        else:
            array[index] = self.rng.uniform(low, high)

        return []

    def draw_shift(self, row: int, index: int, variable: Variable) -> float:
        """
        連続の値と整数を動かす量を, 要素の幅から決める関数

        Parameters
        ----------
        row: int
            動かす幅の行
        index: int
            動かす要素の番号
        variable: Variable
            決めるもの

        Returns
        ----------
        shift: float
            足す量
        """
        # 正規分布から選び, 整数では 1 以上動かす
        width = self.steps[variable.name][row, index]
        low, high = variable.ends(index)
        shift = self.rng.gauss(0.0, 1.0) * float(width) * (high - low)
        if variable.kind == "integer":
            shift = round(shift) or self.rng.choice((-1, 1))

        return shift

    def learn(
        self, moved: tuple[str, int, list[int]], accepted: bool,
        changed: bool
    ) -> None:
        """
        採用したかどうかから, 動かし方の選び方と動かす幅を直す関数

        Parameters
        ----------
        moved: tuple[str, int, list[int]]
            propose が返した値
        accepted: bool
            変えた組を採用したかどうか
        changed: bool
            費用か破った量が, 変える前と違ったかどうか

        Returns
        ----------
        None
        """
        # 良さの変わらない動きは偏るので, 変わった動きだけを数える
        name, move, stepped = moved
        count = self.counts[name][move]
        count[0] = MEMORY * count[0] + (accepted and changed)
        count[1] = MEMORY * count[1] + 1

        # 動かす幅は採用すれば広げ, 採用しなければ狭める
        factor = math.exp(STEP_RATE * (accepted - STEP_TARGET))
        row = int(self.moves[name][move] == "transfer")
        for index in stepped:
            step = float(self.steps[name][row, index]) * factor
            self.steps[name][row, index] = min(
                max(step, STEP_LIMITS[0]), STEP_LIMITS[1]
            )

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            動かす幅と, 動かし方ごとの回数
        """
        state = {
            "steps": {name: step.copy() for name, step in self.steps.items()},
            "counts": {
                name: [list(count) for count in counts]
                for name, counts in self.counts.items()
            }
        }

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        state_dict で取得した状態を戻す関数

        Parameters
        ----------
        state: dict
            動かす幅と, 動かし方ごとの回数

        Returns
        ----------
        None
        """
        # 受け取った状態を書き換えないよう写す
        self.steps = {
            name: np.array(step) for name, step in state["steps"].items()
        }
        self.counts = {
            name: [list(count) for count in counts]
            for name, counts in state["counts"].items()
        }
