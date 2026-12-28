import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch

from ml_found.search.annealing import Annealing, is_better
from ml_found.search.cma_es import Evolution
from ml_found.search.variables import (
    Variable, check_variables, random_batch, to_integer, to_number, to_values
)

# 探し方の名前. auto は, 連続の値だけなら cma_es, 他は annealing
METHODS = ("auto", "annealing", "cma_es", "random")

# auto が CMA-ES を選ぶ, 連続の値の数の上限. これより多いと, 共分散行列を
# 学ぶ前に回数が尽き, 1 回の計算も重くなるので, 焼きなましの方が良くなる
CMA_LIMIT = 300

# 無作為に試すときに, 1 回に作る組の数
RANDOM_BLOCK = 64

# 試す回数を決めない場合の, 回数の下限と上限. 下限は, 配送 8 か所や 8 人の
# 割り当てのような小さい課題で, 乱数の種を変えても最良に届いた回数
BUDGET_LIMITS = (8000, 300_000)

# run_search で, 途中の結果を渡す間隔の秒数の目安
CALLBACK_SECONDS = 1.0

# 組の値を受け取り, 費用か, 費用と破った量のタプルを返す関数. order と choice
# の値は添字に使える int64, 他は既定の浮動小数の型のテンソル
Score = Callable[[dict[str, torch.Tensor]], Any]


class RandomSearch:
    # 比べる相手として, 範囲の中から無作為に選んだ組を試す探し方
    def __init__(self, variables: dict[str, Variable], seed: int):
        # 決めるものと乱数生成器を保存 (探す側とは別の乱数の並び)
        self.variables = variables
        self.rng = np.random.default_rng([seed, 1])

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
        batch = random_batch(self.variables, self.rng, RANDOM_BLOCK)

        return batch

    def tell(self, costs: list[float], broken: list[float]) -> None:
        """
        結果を受け取る関数 (次に試す組は, 結果によらない)

        Parameters
        ----------
        costs: list[float]
            ask の組ごとの費用
        broken: list[float]
            ask の組ごとの, 守る条件を破った量

        Returns
        ----------
        None
        """
        pass

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            乱数の状態
        """
        state = {"rng": self.rng.bit_generator.state}

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        state_dict で取得した状態を戻す関数

        Parameters
        ----------
        state: dict
            乱数の状態

        Returns
        ----------
        None
        """
        self.rng.bit_generator.state = state["rng"]


@dataclass
class SearchResult:
    # 最良の組 (1 つも計算できなければ None), その費用と, 条件を破った量
    best: Optional[dict[str, torch.Tensor]]
    best_cost: float
    best_broken: float

    # 守る条件を満たした組が見つかったか
    feasible: bool

    # 試した回数, 探し方, 途中で止めたか
    tried: int
    method: str
    stopped: bool = False

    # 最良の組が変わった回の, 回数 (tried), 費用 (cost), 破った量 (broken)
    history: list[dict] = field(default_factory=list)

    # 同じ回数だけ無作為に試した結果 (比べなかった場合は None)
    random: Optional["SearchResult"] = None


def convert_arrays(value: Any, to_tensor: bool) -> Any:
    """
    状態の中の NumPy の配列とテンソルを変換する関数

    チェックポイントは, テンソルと基本の型だけを読む決まり (weights_only)
    なので, 保存するときは配列をテンソルにする

    Parameters
    ----------
    value: Any
        状態の値, 辞書とリストとタプルは中身も変換する
    to_tensor: bool
        True なら配列をテンソルに, False ならテンソルを配列にする

    Returns
    ----------
    converted: Any
        変換した値 (配列とテンソルは写したもの)
    """
    # 入れ物の中を順に変換し, NumPy の数は Python の数に変換
    if isinstance(value, dict):
        converted = {
            key: convert_arrays(item, to_tensor)
            for key, item in value.items()
        }
    elif isinstance(value, (list, tuple)):
        converted = type(value)(
            convert_arrays(item, to_tensor) for item in value
        )
    elif to_tensor and isinstance(value, np.ndarray):
        converted = torch.from_numpy(value.copy())
    elif not to_tensor and isinstance(value, torch.Tensor):
        converted = value.detach().cpu().numpy().copy()
    elif isinstance(value, np.generic):
        converted = value.item()
    else:
        converted = value

    return converted


def read_numbers(value: Any, count: Optional[int], label: str) -> list[float]:
    """
    式が返した値を, 組ごとの数にする関数

    Parameters
    ----------
    value: Any
        数, または 1 つの値のテンソル. まとめて渡した場合は組の数のテンソル
    count: Optional[int]
        まとめて渡した組の数, 1 組だけ渡した場合は None
    label: str
        エラーの文に出す名前

    Returns
    ----------
    numbers: list[float]
        組ごとの数
    """
    # 数にできない値 (return を書き忘れた場合の None, 文字列など) はエラー
    kind = "1 つの実数" if count is None else f"{count} 組それぞれの実数"
    if value is None:
        raise ValueError(
            f"{label}が None です。良さを返す関数が、{kind}を return している"
            "かを確認してください。"
        )
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError, OverflowError) as error:
        raise ValueError(
            f"{label}は {kind}にしてください "
            f"(返した値の型は {type(value).__name__})。"
        ) from error

    # 1 組なら 1 つの数, まとめた場合は組の数だけの並びかを確認
    tensor = tensor.detach().cpu()
    expected = (1,) if count is None else (count,)
    single = count is None and tensor.numel() == 1
    if tensor.is_complex() or not (single or tensor.shape == expected):
        raise ValueError(
            f"{label}は {kind}にしてください (形は {tuple(tensor.shape)}、"
            f"型は {tensor.dtype})。"
        )
    numbers = tensor.double().reshape(-1).tolist()

    return numbers


def default_budget(settings: Any) -> int:
    """
    試す回数の目安を, 決めるものの数から求める関数

    Parameters
    ----------
    settings: Any
        決めるものの説明 (check_variables と同じ)

    Returns
    ----------
    budget: int
        試す回数
    """
    # 順番は 2 つの位置の組の数, 他は要素の数に比例した回数. 連続の値は,
    # 共分散行列の要素の数に比例した回数も追加
    budget = 0
    for variable in check_variables(settings).values():
        count = variable.count
        if variable.kind == "order":
            budget += 20 * count * variable.size ** 2
        else:
            budget += 1000 * count
        if variable.kind == "real":
            budget += 30 * count ** 2
    budget = min(max(budget, BUDGET_LIMITS[0]), BUDGET_LIMITS[1])

    return budget


class Search:
    # 決めるものと, 良さを返す関数から, 費用の小さい組を少しずつ探す.
    # advance をどう区切って呼んでも, 同じ種なら同じ結果になる
    def __init__(
        self, settings: Any, score: Score, seed: int = 0,
        budget: Optional[int] = None, batch_size: int = 1,
        tolerance: float = 1e-6, method: str = "auto"
    ):
        # 決めるものの説明と, 良さを返す関数を保存
        self.variables = check_variables(settings)
        self.score = score

        # 試す回数の合計. 温度の下げ方がこの回数で決まるので, 初めに決める
        if budget is None:
            budget = default_budget(settings)
        self.budget = to_integer(budget, "試す回数")
        self.seed = to_integer(seed, "乱数の種")
        self.batch_size = to_integer(batch_size, "一度に渡す組の数")
        if self.budget < 1 or self.seed < 0 or self.batch_size < 1:
            raise ValueError(
                "試す回数と一度に渡す組の数は 1 以上、乱数の種は 0 以上に"
                f"してください ({budget}、{batch_size}、{seed})。"
            )

        # 破った量が tolerance 以下なら, 丸めのずれとみなして守ったことにする
        self.tolerance = to_number(tolerance, "破った量の許す大きさ")

        # 探し方を選んで用意
        self.method = choose_method(self.variables, method)
        if self.method == "annealing":
            self.engine = Annealing(
                self.variables, self.budget, self.seed, self.batch_size
            )
        elif self.method == "cma_es":
            self.engine = Evolution(self.variables, self.seed)
        else:
            self.engine = RandomSearch(self.variables, self.seed)

        # 試した回数と, 最良の組, 最良の組が変わった記録
        self.tried = 0
        self.best_arrays: Optional[dict[str, np.ndarray]] = None
        self.best_cost = math.inf
        self.best_broken = math.inf
        self.history: list[dict] = []

        # 探し方から受け取って試している途中の組と, 終えた分の結果
        self.batch: Optional[dict[str, np.ndarray]] = None
        self.costs: list[float] = []
        self.broken: list[float] = []

    @property
    def best(self) -> Optional[dict[str, torch.Tensor]]:
        """
        これまでで最良の組を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        best: Optional[dict[str, torch.Tensor]]
            名前ごとの値, まだ 1 つも計算できていなければ None
        """
        best = None
        if self.best_arrays is not None:
            best = to_values(self.variables, self.best_arrays)

        return best

    @property
    def feasible(self) -> bool:
        """
        最良の組が, 守る条件を満たしているかを取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        feasible: bool
            満たしていれば True (守る条件が無い場合も True)
        """
        feasible = self.best_broken == 0

        return feasible

    @property
    def done(self) -> bool:
        """
        決めた回数を全て試したかを取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        done: bool
            試し終えていれば True
        """
        done = self.tried >= self.budget

        return done

    def advance(
        self, count: Optional[int] = None, seconds: Optional[float] = None
    ) -> int:
        """
        探す続きを進める関数

        Parameters
        ----------
        count: Optional[int] = None
            進める回数, None の場合は残りの全て
        seconds: Optional[float] = None
            この秒数を過ぎたら, count の前でも戻る. 0 の場合は, 1 回に渡す組
            だけを試して戻る. None の場合は戻らない

        Returns
        ----------
        advanced: int
            実際に試した回数 (決めた回数を終えていれば 0)
        """
        # 決めた回数を超えないように, 進める回数を制限
        left = self.budget - self.tried
        if count is not None:
            left = min(left, to_integer(count, "進める回数"))
        start = self.tried
        end = start + max(left, 0)
        limit = None if seconds is None else time.monotonic() + seconds

        # 探し方から組を受け取り, 結果がそろったら返して次の組に進行
        while self.tried < end:
            if self.batch is None:
                self.batch = self.engine.ask()
                self.costs, self.broken = [], []
            self.evaluate(end - self.tried)
            if len(self.costs) == len(next(iter(self.batch.values()))):
                self.engine.tell(self.costs, self.broken)
                self.batch = None
            if limit is not None and time.monotonic() >= limit:
                break
        advanced = self.tried - start

        return advanced

    def evaluate(self, limit: int) -> None:
        """
        受け取った組の続きを, 一度に渡せる数だけ計算する関数

        Parameters
        ----------
        limit: int
            計算してよい組の数の上限

        Returns
        ----------
        None
        """
        # まだ計算していない組を, 一度に渡せる数だけ選択
        first = len(self.costs)
        count = min(limit, self.batch_size)
        arrays = {
            name: array[first:first + count]
            for name, array in self.batch.items()
        }
        count = len(next(iter(arrays.values())))
        if self.batch_size == 1:
            arrays = {name: array[0] for name, array in arrays.items()}

        # 良さの計算. 勾配は使わないので記録しない (式の中で微分する場合に
        # enable_grad で戻せるように, inference_mode にはしない)
        with torch.no_grad():
            returned = self.score(to_values(self.variables, arrays))
        costs, broken = self.read_score(
            returned, None if self.batch_size == 1 else count
        )

        # 組ごとに, 最良の組を更新して記録
        for index, result in enumerate(zip(costs, broken)):
            self.tried += 1
            if is_better(result, (self.best_cost, self.best_broken)):
                self.best_cost, self.best_broken = result
                self.best_arrays = {
                    name: array[first + index].copy()
                    for name, array in self.batch.items()
                }
                self.history.append({
                    "tried": self.tried, "cost": result[0],
                    "broken": result[1]
                })
        self.costs += costs
        self.broken += broken

    def read_score(
        self, returned: Any, count: Optional[int]
    ) -> tuple[list[float], list[float]]:
        """
        良さを返す関数の戻り値を, 組ごとの費用と破った量にする関数

        Parameters
        ----------
        returned: Any
            費用, または費用と破った量のタプル
        count: Optional[int]
            まとめて渡した組の数, 1 組だけ渡した場合は None

        Returns
        ----------
        costs: list[float]
            費用, 計算できない組 (無限大か, 数でない値) は無限大
        broken: list[float]
            破った量, tolerance 以下は 0, 計算できない組は無限大
        """
        # 費用だけの場合は, 守る条件が無いものとして計算. まとめて渡した場合の
        # リストは, 2 組の費用と区別できないので, 組ごとの費用として読む
        kinds = (tuple, list) if count is None else tuple
        if isinstance(returned, kinds) and len(returned) == 2:
            costs = read_numbers(returned[0], count, "費用")
            broken = read_numbers(returned[1], count, "守る条件を破った量")
        else:
            costs = read_numbers(returned, count, "費用")
            broken = [0.0] * len(costs)
        if any(amount < 0 for amount in broken):
            raise ValueError(
                "守る条件を破った量は 0 以上にしてください "
                f"({min(broken)})。守れている場合は 0 です。"
            )

        # 計算できない組は最も悪い組, 丸めのずれは守れたものとして扱う
        for index, pair in enumerate(zip(costs, broken)):
            if not all(math.isfinite(number) for number in pair):
                costs[index] = broken[index] = math.inf
            elif pair[1] <= self.tolerance:
                broken[index] = 0.0

        return costs, broken

    def result(self, stopped: bool = False) -> SearchResult:
        """
        ここまでの結果をまとめる関数

        Parameters
        ----------
        stopped: bool = False
            途中で止めたかどうか

        Returns
        ----------
        result: SearchResult
            最良の組, 費用, 破った量, 途中の記録など
        """
        result = SearchResult(
            self.best, self.best_cost, self.best_broken, self.feasible,
            self.tried, self.method, stopped, copy.deepcopy(self.history)
        )

        return result

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            テンソルと基本の型だけの辞書 (そのままチェックポイントに入る)
        """
        # 設定が同じかを確認するための値と, 途中の状態を配列から変換
        state = {name: getattr(self, name) for name in SEARCH_NAMES}
        state["settings"] = describe_settings(self)
        state["engine"] = self.engine.state_dict()
        state = convert_arrays(state, to_tensor=True)

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        state_dict で取得した状態を戻す関数

        Parameters
        ----------
        state: dict
            同じ設定の Search の state_dict で取得した状態

        Returns
        ----------
        None
        """
        # 設定の違う状態は, 途中から同じ結果にならないのでエラー
        current = describe_settings(self)
        saved = state["settings"]
        different = [
            SETTING_LABELS[key] for key in current
            if saved.get(key) != current[key]
        ]
        if different:
            raise ValueError(
                f"保存したときと {'、'.join(different)} が違うので、"
                "途中から続けられません。"
            )

        # 途中の状態を復元
        restored = convert_arrays(state, to_tensor=False)
        for name in SEARCH_NAMES:
            setattr(self, name, restored[name])
        self.engine.load_state_dict(restored["engine"])


# 途中の状態として保存する, Search の属性の名前
SEARCH_NAMES = (
    "tried", "best_arrays", "best_cost", "best_broken", "history", "batch",
    "costs", "broken"
)

# 再開で同じかを確認する設定と, エラーの文に出す名前
SETTING_LABELS = {
    "variables": "決めるもの", "budget": "試す回数", "seed": "乱数の種",
    "batch_size": "一度に渡す組の数", "tolerance": "破った量の許す大きさ",
    "method": "探し方"
}


def describe_settings(search: Search) -> dict:
    """
    再開で同じかを確認する設定を, 基本の型でまとめる関数

    Parameters
    ----------
    search: Search
        探している途中の Search

    Returns
    ----------
    settings: dict
        決めるもの, 試す回数, 乱数の種など
    """
    settings = {
        "variables": [
            [item.name, item.kind, list(item.shape),
             *(np.asarray(end).tolist() for end in (item.low, item.high))]
            for item in search.variables.values()
        ],
        "budget": search.budget, "seed": search.seed,
        "batch_size": search.batch_size, "tolerance": search.tolerance,
        "method": search.method
    }

    return settings


def choose_method(variables: dict[str, Variable], method: str) -> str:
    """
    探し方を決める関数

    Parameters
    ----------
    variables: dict[str, Variable]
        決めるもの
    method: str
        METHODS のどれか

    Returns
    ----------
    chosen: str
        annealing, cma_es, random のどれか
    """
    # 名前の確認と, 連続の値だけでない場合の CMA-ES の確認
    if method not in METHODS:
        raise ValueError(
            f"探し方は {'、'.join(METHODS)} のどれかにしてください "
            f"({method!r})。"
        )
    real = all(item.kind == "real" for item in variables.values())
    if method == "cma_es" and not real:
        raise ValueError("cma_es で探せるのは、連続の値だけです。")

    # auto は, 連続の値だけで, 数が多すぎなければ CMA-ES
    chosen = method
    if method == "auto":
        total = sum(item.count for item in variables.values())
        chosen = "cma_es" if real and total <= CMA_LIMIT else "annealing"

    return chosen


def random_best(
    settings: Any, score: Score, count: int, seed: int = 0,
    batch_size: int = 1, tolerance: float = 1e-6
) -> SearchResult:
    """
    無作為に選んだ組を決めた回数だけ試し, その中で最良の組を返す関数

    Parameters
    ----------
    settings: Any
        決めるものの説明 (check_variables と同じ)
    score: Score
        組の値を受け取り, 費用か, 費用と破った量のタプルを返す関数
    count: int
        試す回数
    seed: int = 0
        乱数の種
    batch_size: int = 1
        一度に渡す組の数 (Search と同じ)
    tolerance: float = 1e-6
        守ったことにする, 破った量の大きさ

    Returns
    ----------
    result: SearchResult
        最良の組と, その費用, 破った量など
    """
    # 無作為に試す探し方で, 最後まで進行
    search = Search(
        settings, score, seed, count, batch_size, tolerance, "random"
    )
    search.advance()
    result = search.result()

    return result


def run_search(
    settings: Any, score: Score, seed: int = 0, budget: Optional[int] = None,
    callback: Optional[Callable[[Search], Any]] = None, compare: bool = True,
    batch_size: int = 1, tolerance: float = 1e-6, method: str = "auto"
) -> SearchResult:
    """
    最後まで探し, 同じ回数だけ無作為に試した結果と一緒に返す関数

    計算できない組では, 費用に nan か inf を返す. その組は最も悪い組として
    扱い, 探し続ける. 例外を出すと, そこで止まり, それまでの最良の組も返らない.
    守る条件を満たさない組では, 費用と一緒に, 条件を破った量を返す. 費用を inf
    にしたり, 費用に大きな罰を足したりするより, 条件を満たす組に近づいているか
    が分かるので, 良い組を見つけやすい

    Parameters
    ----------
    settings: Any
        決めるものの説明 (check_variables と同じ)
    score: Score
        組の値を受け取り, 費用か, 費用と破った量のタプルを返す関数. 小さいほど
        良い. 費用より先に, 破った量の小ささで比べる
    seed: int = 0
        乱数の種
    budget: Optional[int] = None
        探す側が試す回数の合計, None の場合は決めるものの数から決める
    callback: Optional[Callable[[Search], Any]] = None
        約 1 秒ごとと, 探し終えたときに, Search を受け取る関数. 真の値を返すと
        止める. 全体の進み具合は, Search の tried (試した回数) を budget
        (試す回数の合計) で割った値になる
    compare: bool = True
        同じ回数だけ無作為に試すかどうか. 探す側と交互に試すので, 途中で
        止めても同じ回数の結果と比べられる. 式を呼ぶ回数は budget の 2 倍に
        なる
    batch_size: int = 1
        一度に渡す組の数. 1 なら 1 組ずつ渡す. 2 以上なら, 値の先頭に組の
        次元を付けて渡すので, 組の数だけの費用と破った量を返す
        (torch.vmap で作った関数など)
    tolerance: float = 1e-6
        守ったことにする, 破った量の大きさ
    method: str = "auto"
        探し方, METHODS のどれか

    Returns
    ----------
    result: SearchResult
        最良の組, 費用, 破った量, 途中の記録, 無作為に試した結果
    """
    # 探す側と, 比べる相手として無作為に試す側を用意
    search = Search(
        settings, score, seed, budget, batch_size, tolerance, method
    )
    rival = None
    if compare:
        rival = Search(
            settings, score, seed, search.budget, batch_size, tolerance,
            "random"
        )

    # 終わるか止める要求があるまで, 1 回に渡す組ごとに交互に進行. 交代を時間で
    # 決めると, 乱数を使う式の結果が実行のたびに変わるので, 回数で決める
    stopped = False
    notified = time.monotonic()
    while not search.done and not stopped:
        count = search.advance(seconds=0)
        if rival is not None:
            rival.advance(count)
        now = time.monotonic()
        if search.done or now - notified >= CALLBACK_SECONDS:
            stopped = bool(callback is not None and callback(search))
            notified = time.monotonic()

    # 途中で止めた場合も, 同じ回数の結果を追加
    result = search.result(stopped and not search.done)
    if rival is not None:
        result.random = rival.result()

    return result
