# 測った値の表に合う式を, 形ごと探す部分 (記号回帰). 長さごとに良い式を残し,
# それを少しずつ変えた式を試す. 式の中の数は, 試すたびに fitting.py で合わせる.
# 全ての値を NumPy で計算し, PyTorch は読まない
import math
import random
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np

from ml_found.search.fitting import Fit, fit_numbers
from ml_found.search.notation import neat_forms, written
from ml_found.search.trees import (
    FUNCTIONS, Node, changed_at_random, children_of, grown, is_nested,
    is_wave, neighbors_of, numbers_of, replaced, shape_of, size_near,
    size_of, spots_of, upright, values_of, with_numbers, without_ones
)
from ml_found.search.variables import to_integer, to_number

# 試す式の数と, 式の長さの上限の, 書かない場合の値
BUDGET = 100_000
SIZE = 16

# 式の長さに書ける上限と, 合わせるのに必要な行の数
MAX_SIZE = 30
MIN_ROWS = 10

# 始めから探し直すまでに試す式の数. 似た式ばかりになると, 長く続けても抜け出せ
# ないことがある
START_LENGTH = 20_000

# 探す間に使う行の数. これより多い行は無作為に選び, 最後に全ての行で合わせる
ROWS = 500

# 長さごとに残す式の数と, 探し直すたびに初めに作る無作為な式の数
KEPT = 40
FIRST = 300

# 残した式を選ぶときに比べる数, 2 つの式を組み合わせる割合, 良い式の隣を全て
# 試し始める割合 (隣は 1 回で 100 から 300 個あるので, 全体の半分ほどになる)
RIVALS = 3
CROSS_RATE = 0.3
SPREAD_RATE = 0.004

# 同じ形の式を試す回数の上限. 中の数の始めの値によって違う所に落ち着くので,
# 数のある式は何度か試す
SAME_SHAPE = {"plain": 1, "numbers": 3, "wave": 12}

# 新しい式を作れないことがこの回数続いたら, 試す式が尽きたとみなす
SKIPS = 2000

# 探すのを終える誤差と, 全ての行に合うとみなす誤差. 探す方を小さくするのは,
# 値が近いだけの式を, 本当の式より先に選ばないため
GOAL = 1e-9
EXACT = 1e-6

# 結果に使う式を選ぶときに, 同じとみなす誤差. これより小さい誤差の式どうしは, 長
# さだけで比較する. 値から差分で求めた速さや加速度には小さい誤差があり, その誤差
# に合わせた余分な項の付いた式を選んでしまうため. 全ての行に合うとみなす式も, 差
# 分の誤差まで合わせた別の式のことがあるので, 優先しない
SAME = 1e-4

# 短くした式と丸めた式を選んでよい, ずれの 2 乗の増え方の割合
SHORTER = 0.03
ROUNDED = 0.01

# 長い式を一覧に残すのに必要な, 誤差の減り方の割合
GAIN = 0.02

# 全ての行に合う式が, 長さの上限に収まるかを整えて確かめる回数の上限. 1 回に,
# 式を 10 個から 50 個ほど試すのと同じ時間がかかる
CHECKS = 100

# 途中の結果を渡す間隔の秒数の目安
CALLBACK_SECONDS = 1.0

# 続きから探すときに同じかを確認する設定と, エラーの文に出す呼び方
SETTING_LABELS = {
    "names": "列の名前", "table": "表の値", "functions": "使う関数",
    "size": "式の長さの上限", "seed": "乱数の種"
}

# 続きから探すときに同じ表とみなす, 値の平均と標準偏差の違いの割合. 計算し直し
# た表は, 計算する機械が違うと丸めの分だけずれることがある
SAME_TABLE = 1e-6

# 行の並びの違いを見分けるために, 行の番号に掛ける数. 掛けて小数の部分だけを残
# すと, 隣の行とも大きく違う 0 から 1 の重みになる
ROW_RATIO = 0.6180339887498949

# 途中の状態として, そのまま保存する FormulaSearch の属性の名前
STATE_NAMES = ("tried", "starts", "made", "checks", "found", "empty")


class FormulaChoice(NamedTuple):
    # 式 (累乗は ^), 長さ (列, 数, 四則, 累乗, 関数の数の合計), 誤差 (ずれの 2
    # 乗の平均の平方根を, 合わせる値の標準偏差で割った値. 0 なら全ての行に合
    # い, 1 ならいつも平均を答えるのと同じ)
    formula: str
    size: int
    error: float


@dataclass
class FormulaResult:
    # 選んだ式と, その長さと誤差 (FormulaChoice と同じ)
    formula: str
    size: int
    error: float

    # 計算の丸めの範囲で, 全ての行に合うか. False なら, 測った値に雑音があるか,
    # 本当の式が見つかっていない. どちらかは値だけからは分からないので, 誤差を
    # 測るときの細かさと比べて判断する
    exact: bool

    # 長さごとの一番良い式. 短い順で, 長い式ほど誤差が小さい
    choices: list[FormulaChoice]

    # 試した式の数と, 予定の前に止めたか
    tried: int
    stopped: bool = False


class Written(NamedTuple):
    # 掛ける数と足す数まで含めて上限に収まるように書いたときの誤差と, 元の式
    error: float
    fit: Fit


class FormulaSearch:
    # 測った値の表から, 合わせる値を表す式を形ごと探す. advance をどう区切って
    # 呼んでも, 途中の状態を保存して別の所で続けても, 同じ種なら同じ結果になる
    def __init__(
        self, columns: Mapping[str, Any], target: Any,
        functions: Sequence[str] = FUNCTIONS, size: int = SIZE,
        seed: int = 0, budget: int = BUDGET
    ):
        # 列の名前と値, 合わせる値を確認して保存
        self.names, self.columns, self.target, rounding = read_table(
            columns, target
        )

        # 使う関数, 式の長さの上限, 種, 試す式の数を確認して保存
        self.functions = check_functions(functions)
        self.size = to_integer(size, "式の長さの上限")
        self.seed = to_integer(seed, "乱数の種")
        self.budget = to_integer(budget, "試す式の数")
        if not 1 <= self.size <= MAX_SIZE:
            raise ValueError(
                f"式の長さの上限は 1 から {MAX_SIZE} までにしてください "
                f"({size})。"
            )
        if self.seed < 0 or self.budget < 1:
            raise ValueError(
                "乱数の種は 0 以上、試す式の数は 1 以上にしてください "
                f"({seed}、{budget})。"
            )

        # 探す間に使う行を選び, 終える誤差を, 渡した値の細かさに合わせて決定
        rows = np.arange(len(self.target))
        if len(rows) > ROWS:
            rows = np.sort(np.random.default_rng(self.seed).choice(
                rows, ROWS, replace=False
            ))
        self.part = [column[rows] for column in self.columns]
        self.part_target = self.target[rows]
        self.spread = float(self.target.std())

        # まれにしか変わらない値では, 選んだ行の値が全て同じになることがある
        self.part_spread = float(self.part_target.std()) or self.spread
        self.goal = max(GOAL, rounding)

        # 新しい数を作る目安にする, 列ごとの値の大きさ
        self.sizes = [size_near(column) for column in self.columns]

        # 長さごとの一番良い式と, 掛ける数と足す数まで書いて上限に収まる式の中
        # での一番良い式
        self.best: dict[int, Fit] = {}
        self.written: dict[int, Written] = {}

        # 全ての行に合う式を返せると分かったかと, それを確かめた回数
        self.found = False
        self.checks = 0

        # 試した式の数と, 探し直した回数を用意
        self.tried = 0
        self.starts = 0
        self.empty = False
        self.begin()

    def begin(self) -> None:
        """
        始めから探し直す準備をする関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 探し直すたびに別の乱数を使用
        self.rng = random.Random(f"{self.seed} {self.starts}")
        self.draws = np.random.default_rng([self.seed, self.starts])
        self.starts += 1

        # 長さごとに残した式, 形ごとに試した回数, 隣を試した形, 次に試す式
        self.shelves: dict[int, dict[str, Fit]] = {}
        self.seen: dict[str, int] = {}
        self.spread_out: set[str] = set()
        self.waiting: deque[Node] = deque()
        self.made = 0

    def settings(self) -> dict:
        """
        続きから探すときに同じかを確認する設定を, 基本の型でまとめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        settings: dict
            列の名前, 列と合わせる値の特徴 (行の数, 平均, 標準偏差, 行ごとに
            違う重みを掛けた平均), 使う関数, 長さの上限, 乱数の種
        """
        weights = np.arange(len(self.target)) * ROW_RATIO % 1
        settings = {
            "names": list(self.names),
            "table": [[len(values), float(values.mean()), float(values.std()),
                       float((weights * values).mean())]
                      for values in (*self.columns, self.target)],
            "functions": list(self.functions), "size": self.size,
            "seed": self.seed
        }

        return settings

    def state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            数, 文字, 真偽値と, それを並べたものだけの辞書 (そのままチェック
            ポイントに入る)
        """
        state = {
            **{name: getattr(self, name) for name in STATE_NAMES},
            "settings": self.settings(), "rng": self.rng.getstate(),
            "draws": self.draws.bit_generator.state,
            "seen": dict(self.seen), "spread_out": sorted(self.spread_out),
            "waiting": [plain_node(node) for node in self.waiting],
            "shelves": {
                size: {shape: plain_fit(fit) for shape, fit in shelf.items()}
                for size, shelf in self.shelves.items()
            },
            "best": {size: plain_fit(fit) for size, fit in self.best.items()},
            "written": {size: (item.error, plain_fit(item.fit))
                        for size, item in self.written.items()}
        }

        return state

    def load_state_dict(self, state: Mapping) -> None:
        """
        state_dict で取得した状態を戻す関数

        試す式の数の上限は, 保存したときと違ってもよい (増やすと, 続きから
        その数まで探す)

        Parameters
        ----------
        state: Mapping
            同じ表と設定の FormulaSearch の state_dict で取得した状態

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            表か設定が違う場合 (途中の式の良さが, 今の表での良さではないため)
        """
        current, saved = self.settings(), dict(state["settings"])
        same = {name: saved.get(name) == value
                for name, value in current.items()}
        same["table"] = is_same_table(current["table"], saved["table"])
        different = [label for name, label in SETTING_LABELS.items()
                     if not same[name]]
        if different:
            raise ValueError(
                f"保存したときと {'、'.join(different)} が違うので、途中から続"
                "けられません。"
            )

        for name in STATE_NAMES:
            setattr(self, name, state[name])
        self.rng.setstate(state["rng"])
        self.draws.bit_generator.state = state["draws"]
        self.seen = dict(state["seen"])
        self.spread_out = set(state["spread_out"])
        self.waiting = deque(state["waiting"])
        self.shelves = {
            size: {shape: Fit(*fit) for shape, fit in shelf.items()}
            for size, shelf in state["shelves"].items()
        }
        self.best = {size: Fit(*fit) for size, fit in state["best"].items()}
        self.written = {size: Written(error, Fit(*fit))
                        for size, (error, fit) in state["written"].items()}

    @property
    def done(self) -> bool:
        """
        探し終えたかを取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        done: bool
            決めた数を試したか, 全ての行に合う式を見つけたか, 試す式が尽きて
            いれば True
        """
        done = self.tried >= self.budget or self.empty or self.found

        return done

    def advance(
        self, count: Optional[int] = None, seconds: Optional[float] = None
    ) -> int:
        """
        探す続きを進める関数

        Parameters
        ----------
        count: Optional[int] = None
            試す式の数. None の場合は探し終えるまで
        seconds: Optional[float] = None
            この秒数を過ぎたら, count の前でも戻る. None の場合は戻らない

        Returns
        ----------
        advanced: int
            実際に試した式の数 (探し終えていれば 0)
        """
        start = self.tried
        end = self.budget if count is None else (
            start + to_integer(count, "進める数")
        )
        limit = None if seconds is None else time.monotonic() + seconds
        while self.tried < end and not self.done:
            self.try_next()
            if limit is not None and time.monotonic() >= limit:
                break
        advanced = self.tried - start

        return advanced

    def try_next(self) -> None:
        """
        まだ試していない式を 1 つ作って試す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 決めた数を試すたびに, 始めから探し直し
        if self.tried >= START_LENGTH * self.starts:
            self.begin()
        for _ in range(SKIPS):
            node = self.proposed()
            shape = self.new_shape(node)
            if shape is not None:
                break
        else:
            self.empty = True
            return
        self.tried += 1
        fit = fit_numbers(node, self.part, self.part_target, self.draws)
        if fit is None:
            return

        size = size_of(node)
        self.keep(size, fit)

        # 長さごとに, 次の式を作る元にする良い式を保存
        shelf = self.shelves.setdefault(size, {})
        if shape not in shelf or fit.loss < shelf[shape].loss:
            shelf[shape] = fit
        if len(shelf) > KEPT:
            del shelf[max(shelf, key=lambda name: shelf[name].loss)]

    def keep(self, size: int, fit: Fit) -> None:
        """
        答えの候補になる式を, 長さごとに残す関数

        探す間の長さには, 全体に掛ける数と足す数が入っていない. そのまま残すと,
        返せないほど長い式が, 少しだけ誤差の大きい返せる式を追い出すことがある
        ので, 上限に収まる式は別に残す

        Parameters
        ----------
        size: int
            探す間の長さ
        fit: Fit
            数を合わせた式

        Returns
        ----------
        None
        """
        # 平方根の中の符号が行によって違う式は, 1 つの式では書けない
        better = size not in self.best or fit.loss < self.best[size].loss
        error = math.sqrt(fit.loss) / self.part_spread
        least = self.written[size].error if size in self.written else math.inf
        if not (better or error < least) or (
            upright(fit.node, self.part) is None
        ):
            return
        if better:
            self.best[size] = fit
        whole = self.written_error(fit)
        if whole < least:
            self.written[size] = Written(whole, fit)

        # 全ての行に合う式でも, 短く整えて上限に収まらなければ探すのを続行
        if error <= self.goal and self.checks < CHECKS:
            self.checks += 1
            choices = self.choices_of(fit, np.random.default_rng(self.seed))
            self.found = any(self.is_exact(choice.error)
                             for choice in choices)

    def is_exact(self, error: float) -> bool:
        """
        計算の丸めの範囲で, 全ての行に合うとみなす誤差かを返す関数

        Parameters
        ----------
        error: float
            誤差

        Returns
        ----------
        exact: bool
            当てはまれば True
        """
        exact = error <= max(EXACT, self.goal)

        return exact

    def new_shape(self, node: Node) -> Optional[str]:
        """
        試してよい式なら, 形を記録して返す関数

        Parameters
        ----------
        node: Node
            式の木

        Returns
        ----------
        shape: Optional[str]
            式の形. 長すぎるか, 関数の中に関数があるか, 同じ形を十分に試して
            いれば None
        """
        if size_of(node) > self.size or is_nested(node):
            return None
        shape = shape_of(node)
        kind = "plain" if not numbers_of(node) else (
            "wave" if is_wave(node) else "numbers"
        )
        if self.seen.get(shape, 0) >= SAME_SHAPE[kind]:
            return None
        self.seen[shape] = self.seen.get(shape, 0) + 1

        return shape

    def proposed(self) -> Node:
        """
        次の候補にする式を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        node: Node
            式の木 (試したことのある式かもしれない)
        """
        rng, count = self.rng, len(self.columns)
        self.made += 1
        if self.waiting:
            return self.waiting.popleft()
        if self.made <= FIRST or not self.shelves:
            return grown(rng, count, self.functions, 2, self.sizes)

        # まだ隣を試していない, 一番良い式の隣を全て予約
        if rng.random() < SPREAD_RATE:
            shelf = self.shelves[rng.choice(list(self.shelves))]
            shape = min((name for name in shelf
                         if name not in self.spread_out),
                        key=lambda name: shelf[name].loss, default=None)
            if shape is not None:
                self.spread_out.add(shape)
                with np.errstate(all="ignore"):
                    self.waiting.extend(neighbors_of(
                        shelf[shape].node, self.part, self.functions
                    ))

        # 残した式を 1 つか 2 つ選んで変更
        node = self.picked()
        if rng.random() < CROSS_RATE:
            part = rng.choice(list(spots_of(self.picked())))[1]
            path = rng.choice(list(spots_of(node)))[0]
            node = replaced(node, path, part)
        else:
            for _ in range(rng.choice((1, 1, 2))):
                node = changed_at_random(node, rng, count, self.functions,
                                         self.sizes)

        return node

    def picked(self) -> Node:
        """
        残した式の中から, 良い式を選ぶ関数

        長さを先に選ぶので, 短い式も長い式も同じように使う

        Parameters
        ----------
        None

        Returns
        ----------
        node: Node
            式の木
        """
        size = self.rng.choice(list(self.shelves))
        shelf = list(self.shelves[size].values())
        rivals = self.rng.sample(shelf, min(RIVALS, len(shelf)))
        node = min(rivals, key=lambda fit: fit.loss).node

        return node

    def result(self, stopped: bool = False) -> FormulaResult:
        """
        ここまでに見つけた式をまとめる関数

        Parameters
        ----------
        stopped: bool = False
            途中で止めたかどうか

        Returns
        ----------
        result: FormulaResult
            選んだ式, 誤差, 長さごとの一番良い式など. 途中で呼んでも, その後の
            探し方は変わらない
        """
        # いつも平均を答える式から始め, 長くしても誤差がほとんど減らない式を
        # 除いて, 残りを短い形に整理
        rng = np.random.default_rng(self.seed)
        middle = float(self.part_target.mean())
        flat = Fit(self.part_spread ** 2, 0.0, middle, ("c", middle))
        found = self.choices_of(flat, rng)
        for size in sorted(self.best):
            fits = [self.best[size]]
            if size in self.written and self.written[size].fit != fits[0]:
                fits.append(self.written[size].fit)
            for fit in fits:
                least = min(choice.error for choice in found)
                error = math.sqrt(fit.loss) / self.part_spread
                if error < (1 - GAIN) * least:
                    found += self.choices_of(fit, rng)
        choices = improving(found)

        # 誤差と長さの両方を見て 1 つを選択
        chosen = self.ranked(choices)[0]
        exact = self.is_exact(chosen.error)
        result = FormulaResult(*chosen, exact, choices, self.tried, stopped)

        return result

    def choices_of(
        self, fit: Fit, rng: np.random.Generator
    ) -> list[FormulaChoice]:
        """
        探して見つけた式を, 短く読みやすい形にして誤差を測る関数

        Parameters
        ----------
        fit: Fit
            見つけた式
        rng: np.random.Generator
            計算できない数を引き直す乱数生成器

        Returns
        ----------
        choices: list[FormulaChoice]
            同じ値になる, 上限より短い式 (1 つの式で書けなければ空)
        """
        # 短くした式と, 形をそろえてから短くした式. 半周ずれた波をまとめると,
        # ずれを表す数が要らなくなることがある
        fits = [self.shortened(fit, rng)]
        neat = fit_numbers(neat_forms(fits[0].node)[0], self.part,
                           self.part_target, rng)
        if neat is not None and neat.loss <= self.limit_of(fits[0]):
            fits.append(self.shortened(neat, rng))

        choices = []
        for node in (upright(item.node, self.columns) for item in fits):
            whole = None if node is None else fit_numbers(
                node, self.columns, self.target, rng
            )
            if whole is None:
                continue
            # 一番正確な書き方と, 誤差が SAME より小さいままで短くなる書き方
            exact = self.whole_forms(whole)
            plain = sorted(exact, key=lambda form: self.balance(
                max(form[0], SAME), size_of(form[1])
            ))
            for forms in (exact,) if plain[:1] == exact[:1] else (exact, plain):
                choices += self.first_choices(forms)

        return choices

    def first_choices(
        self, forms: Sequence[tuple[float, Node]]
    ) -> list[FormulaChoice]:
        """
        上限に収まる初めの書き方を, 読みやすい形にして誤差を測る関数

        Parameters
        ----------
        forms: Sequence[tuple[float, Node]]
            同じ式の書き方の, 誤差と式の木. 使いたい順

        Returns
        ----------
        choices: list[FormulaChoice]
            形をそろえ, 数を丸めた式 (どれも上限より長ければ空)
        """
        for error, form in forms:
            neats = [self.rounded(neat, error) for neat in neat_forms(form)]
            choices = [
                FormulaChoice(written(neat, self.names), size_of(neat),
                              self.error_of(neat))
                for neat in neats
                if neat is not None and size_of(neat) <= self.size
            ]
            if choices:
                return choices

        return []

    def whole_forms(
        self, fit: Fit, part: bool = False
    ) -> list[tuple[float, Node]]:
        """
        全体に掛ける数と足す数を含めた, 1 つの式の木を作る関数

        Parameters
        ----------
        fit: Fit
            数を合わせた式
        part: bool = False
            探す間に使う行だけで計算するか

        Returns
        ----------
        forms: list[tuple[float, Node]]
            数を付けないものから両方を付けたものまでのうち, 計算できるものの
            誤差と式の木. 誤差と長さの釣り合いが良い順
        """
        columns, target = self.rows_of(part)
        with np.errstate(all="ignore"):
            value = np.broadcast_to(values_of(fit.node, columns)[0],
                                    target.shape)
            scale = float((value * target).mean() / (value ** 2).mean())
        scaled = ("*", ("c", fit.scale), fit.node)
        shift = ("c", float((target - value).mean()))
        nodes = (fit.node, ("*", ("c", scale), fit.node),
                 ("+", fit.node, shift), ("+", scaled, ("c", fit.shift)))
        forms = [(self.error_of(node, part), node) for node in nodes]
        forms = sorted(
            (form for form in forms if math.isfinite(form[0])),
            key=lambda form: self.balance(form[0], size_of(form[1]))
        )

        return forms

    def written_error(self, fit: Fit) -> float:
        """
        探して見つけた式を, 上限に収まるように書いたときの誤差を測る関数

        Parameters
        ----------
        fit: Fit
            見つけた式

        Returns
        ----------
        error: float
            誤差 (1 つの式で書けないか, どう書いても長すぎれば inf)
        """
        node = upright(fit.node, self.part)
        if node is None:
            return math.inf

        # 両方の数を付けても収まる長さなら, 書き方の確認は不要
        if size_of(node) + 4 <= self.size:
            return math.sqrt(fit.loss) / self.part_spread
        for error, form in self.whole_forms(fit._replace(node=node), True):
            limit = self.loosened(error, ROUNDED)
            if any(size_of(neat) <= self.size
                   and self.error_of(neat, True) <= limit
                   for neat in neat_forms(form)):
                return error

        return math.inf

    def rows_of(self, part: bool) -> tuple[list[np.ndarray], np.ndarray]:
        """
        計算に使う行の値を返す関数

        Parameters
        ----------
        part: bool
            探す間に使う行だけにするか

        Returns
        ----------
        rows: tuple[list[np.ndarray], np.ndarray]
            列ごとの値と, 合わせる値
        """
        rows = (self.part, self.part_target) if part else (
            self.columns, self.target
        )

        return rows

    def balance(self, error: float, size: int) -> float:
        """
        誤差の小ささと式の短さの両方を見る基準 (BIC) を計算する関数

        Parameters
        ----------
        error: float
            誤差
        size: int
            式の長さ

        Returns
        ----------
        cost: float
            小さいほど良い値. 全ての行に合う式どうしは, 長さだけで比較
        """
        rows = len(self.part_target)
        cost = 2 * (rows * math.log(max(error, EXACT, self.goal))
                    + size * math.log(rows))

        return cost

    def ranked(self, choices: Sequence[FormulaChoice]) -> list[FormulaChoice]:
        """
        見つけた式を, 結果に使うのに良い順に並べる関数

        Parameters
        ----------
        choices: Sequence[FormulaChoice]
            見つけた式

        Returns
        ----------
        ranked: list[FormulaChoice]
            誤差と長さの釣り合いが良い順の式. SAME より小さい誤差は同じとみな
            す
        """
        ranked = sorted(choices, key=lambda choice: self.balance(
            max(choice.error, SAME), choice.size
        ))

        return ranked

    def shortened(self, fit: Fit, rng: np.random.Generator) -> Fit:
        """
        無くても誤差が変わらない所を, 式から消す関数

        Parameters
        ----------
        fit: Fit
            見つけた式
        rng: np.random.Generator
            計算できない数を引き直す乱数生成器

        Returns
        ----------
        fit: Fit
            短くした式
        """
        changed = True
        while changed:
            changed = False
            limit = self.limit_of(fit)
            for path, spot in spots_of(fit.node):
                news = list(children_of(spot))
                if news and numbers_of(spot):
                    news.append(("c", 1.0))
                for new in news:
                    other = fit_numbers(replaced(fit.node, path, new),
                                        self.part, self.part_target, rng)
                    if other is not None and other.loss <= limit:
                        fit, changed = other, True
                        break
                if changed:
                    break

        return fit

    def rounded(self, node: Node, error: float) -> Optional[Node]:
        """
        誤差がほとんど変わらない範囲で, 式の中の数を短い桁に丸める関数

        Parameters
        ----------
        node: Node
            式の木
        error: float
            丸める前の誤差

        Returns
        ----------
        node: Optional[Node]
            丸めた式の木 (どの桁でも誤差が増えるなら, 値の違う式なので None)
        """
        limit = self.loosened(error, ROUNDED)
        for digits in range(1, 18):
            numbers = [float(f"{number:.{digits}g}")
                       for number in numbers_of(node)]
            short = without_ones(with_numbers(node, iter(numbers)))
            if self.error_of(short) <= limit:
                return short

        return None

    def limit_of(self, fit: Fit) -> float:
        """
        代わりに選んでよい短い式の, ずれの 2 乗の平均の上限を計算する関数

        Parameters
        ----------
        fit: Fit
            元の式

        Returns
        ----------
        limit: float
            上限
        """
        error = math.sqrt(fit.loss) / self.part_spread
        limit = (self.part_spread * self.loosened(error, SHORTER)) ** 2

        return limit

    def loosened(self, error: float, rate: float) -> float:
        """
        短くした式や丸めた式を選んでよい, 誤差の上限を計算する関数

        Parameters
        ----------
        error: float
            元の式の誤差
        rate: float
            ずれの 2 乗が増えてよい割合

        Returns
        ----------
        limit: float
            誤差の上限. 全ての行に合うとみなす誤差よりずっと小さければ, その
            10 分の 1 までは増えてもよい
        """
        limit = max(error * math.sqrt(1 + rate), EXACT / 10, self.goal)

        return limit

    def error_of(self, node: Node, part: bool = False) -> float:
        """
        誤差を測る関数

        Parameters
        ----------
        node: Node
            式の木
        part: bool = False
            探す間に使う行だけで測るか

        Returns
        ----------
        error: float
            ずれの 2 乗の平均の平方根を, 合わせる値の標準偏差で割った値 (計算
            できない行があれば inf)
        """
        columns, target = self.rows_of(part)
        spread = self.part_spread if part else self.spread
        with np.errstate(all="ignore"):
            gap = values_of(node, columns)[0] - target
            error = float(np.sqrt((gap ** 2).mean())) / spread
        error = error if math.isfinite(error) else math.inf

        return error


def plain_node(node: Node) -> Node:
    """
    式の木の中の数を, NumPy の数から普通の小数に直す関数

    Parameters
    ----------
    node: Node
        式の木

    Returns
    ----------
    plain: Node
        同じ値の式の木
    """
    plain = with_numbers(node, iter(numbers_of(node)))

    return plain


def plain_fit(fit: Fit) -> tuple:
    """
    数を合わせた式を, 保存できる普通の組にする関数

    Parameters
    ----------
    fit: Fit
        数を合わせた式

    Returns
    ----------
    plain: tuple
        ずれの 2 乗の平均, 掛ける数, 足す数, 式の木
    """
    plain = (float(fit.loss), float(fit.scale), float(fit.shift),
             plain_node(fit.node))

    return plain


def is_same_table(
    current: Sequence[Sequence[float]], saved: Sequence[Sequence[float]]
) -> bool:
    """
    続きから探してよい, 同じ表かを返す関数

    Parameters
    ----------
    current: Sequence[Sequence[float]]
        今の表の, 列ごとの行の数, 平均, 標準偏差, 行ごとに違う重みを掛けた平均
    saved: Sequence[Sequence[float]]
        保存したときの表の値 (同じ形)

    Returns
    ----------
    same: bool
        丸めの違いを除いて同じなら True
    """
    same = len(current) == len(saved) and all(
        now[0] == old[0] and all(
            abs(one - other) <= SAME_TABLE * (abs(old[1]) + old[2])
            for one, other in zip(now[1:], old[1:])
        ) for now, old in zip(current, saved)
    )

    return same


def improving(choices: Sequence[FormulaChoice]) -> list[FormulaChoice]:
    """
    長い式ほど誤差が小さくなるように, 式の一覧を整理する関数

    Parameters
    ----------
    choices: Sequence[FormulaChoice]
        見つけた式

    Returns
    ----------
    kept: list[FormulaChoice]
        短い順の式. 長くしても誤差がほとんど減らない式は除き, 同じ長さなら
        一番短く書ける式を選ぶ
    """
    kept: list[FormulaChoice] = []
    for size in sorted({choice.size for choice in choices}):
        same = [choice for choice in choices if choice.size == size]
        least = min(choice.error for choice in same)
        near = max(least * (1 + GAIN), EXACT)
        choice = min((item for item in same if item.error <= near),
                     key=lambda item: len(item.formula))
        if not kept or choice.error < (1 - GAIN) * kept[-1].error:
            kept.append(choice)

    return kept


def check_functions(functions: Any) -> tuple[str, ...]:
    """
    式に使う関数の名前を確認する関数

    Parameters
    ----------
    functions: Any
        名前の並び (空なら四則だけを使う)

    Returns
    ----------
    names: tuple[str, ...]
        重なりを除いた名前
    """
    names = (functions,) if isinstance(functions, str) else tuple(functions)
    unknown = [name for name in names if name not in FUNCTIONS]
    if unknown:
        raise ValueError(
            f"使える関数は {'、'.join(FUNCTIONS)} です "
            f"({'、'.join(map(str, unknown))})。"
        )
    names = tuple(dict.fromkeys(names))

    return names


def read_column(value: Any, label: str) -> tuple[np.ndarray, float]:
    """
    1 列の値を確認し, 倍精度の配列にする関数

    Parameters
    ----------
    value: Any
        数の並び (NumPy の配列, テンソル, リスト)
    label: str
        エラーの文に出す呼び方

    Returns
    ----------
    column: tuple[np.ndarray, float]
        値と, 元の型で表せる値の細かさ
    """
    # 勾配を持つテンソルと GPU の上のテンソルは, そのままでは配列にできない
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise TypeError
    except (TypeError, ValueError):
        raise ValueError(f"{label} は数の並びにしてください。") from None
    if array.ndim != 1:
        raise ValueError(
            f"{label} は 1 列の並びにしてください (今の形は {array.shape})。"
        )
    if not np.isfinite(array).all():
        raise ValueError(
            f"{label} に、数でない値 (nan か inf) があります。その行を除いてく"
            "ださい。"
        )
    fine = np.finfo(
        array.dtype if array.dtype.kind == "f" else np.float64
    ).eps
    column = array.astype(np.float64), float(fine)

    return column


def read_table(
    columns: Any, target: Any
) -> tuple[list[str], list[np.ndarray], np.ndarray, float]:
    """
    列の値と, 合わせる値を確認する関数

    Parameters
    ----------
    columns: Any
        列の名前から値の辞書
    target: Any
        合わせる値

    Returns
    ----------
    table: tuple[list[str], list[np.ndarray], np.ndarray, float]
        列の名前, 列ごとの値, 合わせる値, 値の丸めだけで出る誤差の目安
    """
    if not isinstance(columns, Mapping) or not columns:
        raise ValueError(
            "式で使う列は、名前から値の辞書にして、1 つ以上渡してください。"
        )
    names = list(columns)
    wrong = [str(name) for name in names
             if not isinstance(name, str) or not name.isidentifier()]
    if wrong:
        raise ValueError(
            "列の名前は、文字と数字と _ だけにし、数字で始めないでください "
            f"({'、'.join(wrong)})。"
        )
    taken = [name for name in names if name in FUNCTIONS]
    if taken:
        raise ValueError(
            "関数と同じ名前の列は使えません。別の名前にしてください "
            f"({'、'.join(taken)})。"
        )
    read = [read_column(value, f"列 {name}")
            for name, value in columns.items()]
    goal, fine = read_column(target, "合わせる値")
    uneven = [name for name, (column, _) in zip(names, read)
              if len(column) != len(goal)]
    if uneven:
        raise ValueError(
            f"行の数がそろっていません (合わせる値は {len(goal)} 行、違う列: "
            f"{'、'.join(uneven)})。"
        )
    if len(goal) < MIN_ROWS:
        raise ValueError(
            f"式を探すには {MIN_ROWS} 行以上が必要です ({len(goal)} 行)。"
        )
    if np.ptp(goal) == 0:
        raise ValueError(
            f"合わせる値が全ての行で同じ ({goal[0]:g}) なので、探す式がありま"
            "せん。"
        )

    # 単精度の値は, 正しい式でも丸めの分だけずれる
    finest = max(fine, *(eps for _, eps in read))
    rounding = 10 * finest * float(np.sqrt((goal ** 2).mean()) / goal.std())
    table = names, [column for column, _ in read], goal, rounding

    return table


def find_formula(
    columns: Mapping[str, Any], target: Any,
    functions: Sequence[str] = FUNCTIONS, size: int = SIZE, seed: int = 0,
    budget: int = BUDGET, seconds: Optional[float] = None,
    callback: Optional[Callable[[FormulaSearch], Any]] = None
) -> FormulaResult:
    """
    測った値の表から, 合わせる値を表す式を見つける関数

    見つけられる式には限りがある. 書かない場合の設定で 200 行の表を試すと,
    雑音が無ければ長さ 11 までの式はほとんど見つかり, 13 から 15 の式は見つか
    らないこともある. 合わせる値に 1% の雑音があると, 短い式でも, 値の近い別の
    式を選ぶことがある. 見つからない場合もエラーにはせず, それまでの一番良い式
    を, exact を False にして誤差と一緒に返す

    Parameters
    ----------
    columns: Mapping[str, Any]
        式で使う列の名前から値 (それぞれ 1 列の数の並び)
    target: Any
        合わせる値 (行ごとに 1 つの数)
    functions: Sequence[str] = FUNCTIONS
        四則のほかに使う関数 (空なら四則だけ)
    size: int = SIZE
        返す式の長さの上限 (列, 数, 四則, 累乗, 関数の数の合計)
    seed: int = 0
        乱数の種
    budget: int = BUDGET
        試す式の数の上限
    seconds: Optional[float] = None
        探す時間の上限の秒数. 機械の速さで試す数が変わるので, 使うと同じ種でも
        違う結果になることがある. None の場合は時間では止めない
    callback: Optional[Callable[[FormulaSearch], Any]] = None
        約 1 秒ごとに FormulaSearch を受け取る関数. 真の値を返すと止める

    Returns
    ----------
    result: FormulaResult
        選んだ式, 誤差, 長さごとの一番良い式など
    """
    search = FormulaSearch(columns, target, functions, size, seed, budget)
    left = math.inf if seconds is None else to_number(seconds, "時間の上限")
    if left <= 0:
        raise ValueError(
            f"時間の上限は 0 より大きい秒数にしてください ({seconds})。"
        )

    # 終わるか, 時間が来るか, 止める要求があるまで進行
    end = time.monotonic() + left
    stopped = False
    while not search.done and not stopped:
        search.advance(seconds=min(CALLBACK_SECONDS, left))
        left = end - time.monotonic()
        stopped = left <= 0 or bool(
            callback is not None and callback(search)
        )
    result = search.result(stopped and not search.done)

    return result
