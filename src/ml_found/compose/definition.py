# config の compose に並べた行を読み, 1 歩分の値から式の値を計算する. 学ばせ方
# は選ばせず, 書いた行から決まる (データがあればデータの件を, 無ければ範囲
# から引いた点を渡す)
import ast
import copy
import keyword
from contextlib import contextmanager, nullcontext
from itertools import chain, product
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.breach import breach_share, written_amount
from ml_found.compose.checks import (
    MAX_STARTS, RESERVED, batch_size_of, config_errors, count_texts,
    data_names, growth_text, model_errors, number_of, part_errors, place_name,
    tensor_errors, unfinished_text, untouched, value_errors
)
from ml_found.compose.constants import (
    begun_rows, constants_of, settled, starts_of
)
from ml_found.compose.counted import (
    counted_batch, uncounted_errors, untested_note
)
from ml_found.compose.each import fill_rows
from ml_found.compose.labels import label_errors
from ml_found.compose.laws import (
    Law, form_errors, law_errors, law_names, search_of, table_of
)
from ml_found.compose.pairing import (
    CROWDED, crowd_advice, is_same, paired_names
)
from ml_found.compose.parts import (
    Batch, Batches, Joint, Mixed, Points, Team, Unknowns, shape_of
)
from ml_found.compose.plan import (
    Plan, double_numbers, doubled, is_rounded, sample_errors, search_errors,
    searched_batch, wants_search
)
from ml_found.compose.ranges import range_errors
from ml_found.compose.sequences import (
    MASK, columns_of, loose_errors, row_lengths, sequence_errors,
    sequence_names, shape_errors
)
from ml_found.compose.slopes import Slopes
from ml_found.compose.splitting import choose_rows, is_splittable
from ml_found.compose.streams import generator_of
from ml_found.compose.stuck import is_moving, largest, stuck_errors
from ml_found.compose.tuning import (
    HALVES, add_lora, length_limit, lora_layers, lora_of, misplaced_mask,
    quiet, restored, save_memory, tuning_errors
)
from ml_found.compose.uses import use_errors, use_formulas
from ml_found.compose.whole import whole_errors
from ml_found.utils.requirements import MissingRequirementError
from ml_modelcontrol.formula.book import PROGRESS, STEP, Book
from ml_modelcontrol.formula.compute import Formula, compute
from ml_modelcontrol.formula.scope import RowError, Scope
from ml_modelcontrol.formula.syntax import (
    CONSTANTS, DRAWS, FUNCTIONS, FormulaError, formula_names, normal_name,
    parse_formula
)

# compose に書かなかった項目の値. points は範囲から 1 回に引く点の数, steps は
# データが無いときの 1 エポックの更新の回数, check_points は検証とテストの点
# の数, trials は比べる相手を無作為に試す回数の上限 (書かなければ, 1 分を超え
# る見込みのときに減らす), starts は始めの値を変えて同時に解く組の数, best は最
# 良の時点を選ぶ測る式の名前, search は勾配を使わずに試しながら探す設定 (true
# か, budget と method), uses は学習の後に使う値の式, unknown_lr はモデルと一緒
# に求める値だけの学習率 (書かなければ optimizer の学習率)
DEFAULTS = {
    "places": {}, "sequences": {}, "unknowns": {}, "constants": {},
    "models": {}, "values": {}, "loops": {}, "terms": {}, "measures": {},
    "points": 512, "steps": 20, "check_points": 2000, "trials": 2000,
    "starts": 1, "best": None, "search": None, "uses": {}, "unknown_lr": None
}

# それぞれの行に必ず書く項目と, 書いてもよい項目. measures の better を書かない
# 値 (使ったお金, 着いた位置など) は, 良し悪しを決めずに値だけを残す. terms の
# weight を書かないと 1. ただし, 次の 2 つの課題では自動で決める
# - 範囲から引いた点で, 微分方程式と境界などの条件だけを守らせる課題. 条件ごと
#   の重みを学習の前に決める (balance.py)
# - 小さくする式と守る条件を一緒に書いた課題. 条件を守らせる強さを, 学習しながら
#   上げる (holding.py)
KEYS = {
    "places": (("low", "high"), ("size",)),
    "sequences": ((), ("column", "prompt", "answer", "scored")),
    "unknowns": ((), ("shape", "low", "high", "log", "complex", "start",
                      "order", "choice", "binary", "integer", "names",
                      "rows", "columns", "each")),
    "models": ((), ("inputs", "outputs", "follows", "rate", "frozen", "lora",
                    "checkpointing", "of", "formula")),
    "loops": (("steps", "state"), ()),
    "terms": (("formula",), ("weight", "moves")),
    "measures": (("formula",), ("better", "known", "final")),
    "uses": (("formula",), ("beside", "rows", "columns", "path", "surface",
                            "outline", "cell", "sound", "takes", "table",
                            "written", "axes"))
}

# 1 以上の整数を書く項目
COUNTS = ("points", "steps", "check_points", "trials", "starts")

# 始めの値を変えた 2 組目からの種を, 組ごとに離す数. 実験の種を 1 ずつ変えて
# 比べても, 別の実験の組と同じ始めの値にならないように大きくする
SEED_STEP = 1_000_003

# 学習の進み具合を使う式を, 学習の前に試す時点
STAGES = (0.0, 0.25, 0.5, 0.75, 1.0)

# 実験の種を変えても, 毎回同じ点と乱数で比べる分割
CHECKS = ("valid", "test")

# 勾配が 0 でないかを見る所の数
FLAT_TRIALS = 8

# 丸めで違うだけかもしれない差の, 式が使う最も大きい数に対する割合 (単精度で
# 1,000 個ほどを足したときの丸めより大きい数)
FLAT_ROOM = 1e-4

# 長さの違う列を渡す課題で, 定義を確かめるときに渡す件数. 大きな言語モデルを
# CPU で計算することがあるので少なくする
TRIAL_SEQUENCES = 2

# 1 歩分の値を, 式の計算の前に作り替える関数. 渡すのは, 値, 名前ごとのモデル,
# 乱数生成器 (検証とテストで毎回同じ値にするため. 学習では None)
Remake = Callable[[dict, dict, Optional[torch.Generator]], Mapping]


class Term:
    def __init__(self, settings: Mapping, models: Iterable[str]):
        # 式, 重み, 動かすモデルと求める値の名前 (None なら全て) を保存
        self.formula = Formula(str(settings["formula"]), models)
        self.weight = float(settings.get("weight", 1.0))
        if self.formula.weight is not None:
            self.weight *= self.formula.weight
            self.formula.weight = None
        moves = settings.get("moves")
        self.moves = None if moves is None else tuple(moves)


class RowScope(Scope):
    # 件と対応する値から, 渡した件の行だけを引く Scope
    def __init__(
        self, *values: Any, whole: Optional[Scope] = None, **options: Any
    ):
        super(RowScope, self).__init__(*values, **options)

        # データを使わない式のための, 求める値の全てを引く Scope (その式が無け
        # れば None) を保存
        self.whole = whole


class Composition:
    def __init__(
        self, definition: Mapping, given: Optional[Mapping] = None,
        remake: Optional[Remake] = None, draw: int = 0
    ):
        # 1 歩分の値を作り替える関数と, 毎回同じにする乱数の番号を保存 (乱数を変
        # えて計算し直すときだけ, 0 でない数にする)
        self.remake = remake
        self.draw = draw

        # 使う値の表に並べる, 行の名前の入れ物を用意 (train_composition に渡し
        # た row_names)
        self.row_names: Mapping = {}

        # 音のデータの名前から, サンプリング周波数の入れ物を用意 (train_composition に
        # 渡した sample_rates)
        self.sample_rates: Mapping[str, int] = {}

        # 書かなかった項目を補った定義を保存
        definition = normal_definition(definition)
        self.settings = {
            name: definition.get(name) or default
            for name, default in DEFAULTS.items()
        }
        # search は, 中身が空でも探すと書いた印なので, そのまま残す
        self.settings["search"] = definition.get("search")
        models = self.settings["models"]
        self.places = {name: place_of(item)
                       for name, item in self.settings["places"].items()}

        # 小さくする式と満たす式, 測る式を保存
        self.terms = {name: Term(item, models)
                      for name, item in self.settings["terms"].items()}
        self.measures = {
            name: Formula(str(item["formula"]), models, mixed=True)
            for name, item in self.settings["measures"].items()
        }
        self.finals = {name for name, item in self.settings["measures"].items()
                       if item.get("final")}

        # 測る式ごとの, 分けて計算する部分の入れ物を用意 (1 回だけ調べる)
        self.divisions: dict = {}

        # 件と 1 つずつ対応すると書いた求める値の名前を保存 (形には, fill_rows で
        # 件の数を足してある)
        self.each_names = [name for name, item
                           in self.settings["unknowns"].items()
                           if item.get("each")]
        if any(self.settings["unknowns"][name]["each"] is True
               for name in self.each_names):
            raise ValueError("each と書いた値の形に、件の数が足してありません。")

        # 学習用の件と 1 つずつ対応する値の名前と, 代わりに学習用の件で測る分割
        # の入れ物を用意 (pair_rows で決める)
        self.paired: list[str] = []
        self.replaced: list[str] = []

        # そのうちの, 渡した件の行だけを選んで小分けに渡す値と, 小分けにしても求
        # める値の全てで計算する式の名前を用意 (splitting.py で決める)
        self.followed: tuple[str, ...] = ()
        self.apart: frozenset = frozenset()

        # 学習用の値を順に返すものを用意 (loaders_of で決める. 学習で見た値の範囲
        # を測るときに使う)
        self.learned: Any = None

        # 1 回に渡す件数を減らせば, 小分けに渡せる課題か
        self.divisible = False

        # 固定したモデルの値のうち, 学習の前に計算してデータに加えたものの名前を
        # 用意 (keep_fixed で決める)
        self.saved: frozenset = frozenset()

        # 途中の量と繰り返しを保存
        self.book = Book(
            models, self.settings["values"], self.settings["loops"],
            [*(term.formula.tree for term in self.terms.values()),
             *(formula.tree for formula in self.measures.values())]
        )

        # 決まっている値と, 件に依らず毎回渡すデータを保存
        given = normal_keys(given)
        with double_numbers(self.searched):
            self.fixed = constants_of(
                self.settings["constants"],
                doubled(given) if self.searched else given, draw
            )

        # 件に依らず毎回渡すデータの名前を保存
        self.handed = list(given)

        # 試しながら探す課題では, 単精度に丸めたデータと, それから計算した値の
        # 名前を保存 (条件の判定で, 丸めの分だけ幅を広げるため)
        rounded = {name for name, value in given.items()
                   if self.searched and is_rounded(value)}
        texts = Book(rows={
            name: item for name, item in self.settings["constants"].items()
            if isinstance(item, str)
        })
        self.rounded = frozenset(rounded | {
            name for name in texts.rows if texts.reach(name) & rounded
        })

    @property
    def searched(self) -> bool:
        """
        勾配を使わずに, 試しながら探す課題かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        searched: bool
            search を書いたか, 連続の値でない求める値か, 求める式があれば True
        """
        searched = wants_search(self.settings) or self.law is not None

        return searched

    @property
    def calculated(self) -> bool:
        """
        学ぶものが無く, 書いた計算をそのまま行う課題かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        calculated: bool
            小さくする式, 満たす式, 求める値, モデルのどれも無ければ True
        """
        calculated = not any(
            self.settings[part] for part in ("terms", "unknowns", "models")
        )

        return calculated

    @property
    def drawn(self) -> bool:
        """
        測る式の値が, 引く乱数で変わるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        drawn: bool
            範囲の点か, 乱数の関数を使うなら True (決まっている値の式も調べる)
        """
        fixed = [parse_formula(item, mixed=True) for item
                 in self.settings["constants"].values()
                 if isinstance(item, str)]
        used = frozenset().union(
            *(self.uses(formula) for formula in self.measures.values()),
            *(self.reached(tree) for tree in fixed)
        )
        drawn = bool(used & {*self.places, *DRAWS})

        return drawn

    @property
    def law(self) -> Optional[str]:
        """
        求める式の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        law: Optional[str]
            models の行に formula を書いた名前 (無ければ None)
        """
        law = next(iter(law_names(self.settings["models"])), None)

        return law

    @property
    def grouped(self) -> bool:
        """
        動かすものを決めた式があるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        grouped: bool
            1 つでもあれば True
        """
        grouped = any(term.moves is not None for term in self.terms.values())

        return grouped

    @property
    def staged(self) -> list[str]:
        """
        学習の進み具合で変わる式を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        staged: list[str]
            小さくする式と満たす式のうち, 進み具合を使うものの名前
        """
        staged = [name for name, term in self.terms.items()
                  if PROGRESS in self.uses(term.formula)]

        return staged

    def stopped(self, names: Iterable[str]) -> list[str]:
        """
        決めた式のうち, stop を使うものを返す関数

        stop は, ほかの式で動かすものを決まった数として扱うときに使う. 式ごとに
        別のものを良くするので, 足した値は良し悪しを表さない

        Parameters
        ----------
        names: Iterable[str]
            小さくする式と満たす式の名前

        Returns
        ----------
        stopped: list[str]
            途中の量や繰り返しを通して使うものも含めた, 式の名前
        """
        stopped = [name for name in names
                   if "stop" in self.uses(self.terms[name].formula)]

        return stopped

    @property
    def several(self) -> bool:
        """
        始めの値の違う組を同時に解くかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        several: bool
            2 組以上なら True
        """
        several = int(self.settings["starts"]) > 1

        return several

    @property
    def sloped(self) -> bool:
        """
        式の中に微分があるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        sloped: bool
            あれば True (検証でも勾配の計算が必要)
        """
        sloped = bool(self.book.slopes)

        return sloped

    @property
    def searchable(self) -> bool:
        """
        無作為に試した解と比べられる課題かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        searchable: bool
            求める値だけを, 1 つの合計で決める課題なら True
        """
        searchable = not (
            self.settings["models"] or self.places or self.grouped
        )

        return searchable

    def names_in(self, formula: Formula) -> frozenset:
        """
        式の値を計算するのに要る名前を, 途中の量の先までたどって返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        names: frozenset
            名前
        """
        names = frozenset().union(*(
            self.book.reach(name) for name in formula_names(formula.tree)
        ))

        return names

    def uses(self, formula: Formula) -> frozenset:
        """
        式の値に関わる全ての名前を, 呼び出すモデルと関数も含めて返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        used: frozenset
            値, モデル, 関数の名前
        """
        used = self.reached(formula.tree)

        return used

    def reached(
        self, tree: ast.AST, book: Optional[Book] = None
    ) -> frozenset:
        """
        式の一部の値に関わる全ての名前を, モデルと関数も含めて返す関数

        Parameters
        ----------
        tree: ast.AST
            式か, その一部の構文木
        book: Optional[Book] = None
            途中の量と繰り返しの式 (None なら, config に書いた式)

        Returns
        ----------
        used: frozenset
            値, モデル, 関数の名前
        """
        book = self.book if book is None else book
        names = frozenset().union(*(
            book.reach(name) for name in formula_names(tree)
        ))
        trees = [tree, *(book.rows[name] for name in names
                         if name in book.rows)]
        for name in names:
            if name in book.owners:
                loop = book.owners[name]
                trees += [*loop.starts.values(), *loop.nexts.values()]
        called = frozenset(
            node.func.id for tree in trees for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        )
        used = names | called

        return used

    def steady_terms(self, data: Iterable[str] = ()) -> list[str]:
        """
        いつも同じ条件になる満たす式を返す関数

        モデル, 範囲の点, データ, 乱数のどれも使わない式がこれに当たる. 条件
        ごとに乗数を持てるので, 重みを大きくしなくても条件を満たせる. ほかの
        満たす式は, 破った量の 2 乗に重みを掛けて小さくするだけになる. 学習の
        進み具合を使う式も, 値が少しずつしか変わらず乗数で追えるので, これに含
        める

        Parameters
        ----------
        data: Iterable[str] = ()
            渡したデータの名前

        Returns
        ----------
        steady: list[str]
            満たす式の名前 (値を作り替える関数があれば, 何が変わるか分からな
            いので空)
        """
        if self.remake is not None:
            return []
        moving = self.moving(data)
        steady = [name for name, term in self.terms.items()
                  if term.formula.relation is not None
                  and not self.uses(term.formula) & moving]

        return steady

    def moving(self, data: Iterable[str] = ()) -> set:
        """
        求める値のほかに, 更新ごとに値の変わる名前を返す関数

        Parameters
        ----------
        data: Iterable[str] = ()
            渡したデータの名前

        Returns
        ----------
        moving: set
            範囲の点, モデル, データ, 乱数の関数, 文章の並びの名前
        """
        moving = {*self.places, *self.settings["models"], *data, *DRAWS,
                  *sequence_names(self.settings["sequences"])}

        return moving

    def prepared(
        self, joint: Joint, values: Mapping[str, Any],
        generator: Optional[torch.Generator] = None
    ) -> dict:
        """
        1 歩分の値を, 渡された関数で作り替える関数

        作り替える間は, 学習するモデルも評価の状態 (dropout を切るなど) に
        し, 勾配を計算しない

        Parameters
        ----------
        joint: Joint
            学習するモデルと求める値
        values: Mapping[str, Any]
            引いた点とデータ
        generator: Optional[torch.Generator] = None
            乱数生成器 (None なら学習の乱数)

        Returns
        ----------
        made: dict
            式に渡す値 (関数が無ければ元の値)
        """
        made = dict(values)
        if self.remake is not None:
            with torch.no_grad(), quiet(joint):
                made = normal_keys(
                    self.remake(made, joint.callables, generator)
                )
        if isinstance(values, Batch):
            made = values.renewed(made)

        return made

    def scope(
        self, joint: Joint, values: Mapping[str, Any],
        generator: Optional[torch.Generator] = None,
        unknowns: Optional[Mapping[str, torch.Tensor]] = None,
        progress: float = 1.0
    ) -> Scope:
        """
        1 歩分の値から, 式が名前を引く Scope を作る関数

        Parameters
        ----------
        joint: Joint
            学習するモデルと求める値
        values: Mapping[str, Any]
            引いた点とデータ
        generator: Optional[torch.Generator] = None
            式の中の乱数の生成器 (None なら学習の乱数)
        unknowns: Optional[Mapping[str, torch.Tensor]] = None
            求める値の代わりに試す, 範囲を -1 から 1 に直した値 (None なら
            joint が持つ値). 方程式が解けないときは, 試した値だけを避けられる
            ように, エラーにせず NaN にする
        progress: float = 1.0
            学習の進み具合. 検証とテストでは, 途中の時点どうしを同じ条件で比べ
            られるように 1 のまま使う. 試しながら探す課題では, 試した組どうしを
            同じ条件で比べられるように, いつも 1

        Returns
        ----------
        scope: Scope
            式に渡す Scope
        """
        held = joint.unknowns.actual(unknowns)
        index = getattr(values, "index", None) if self.followed else None
        if self.searched:
            values, held = doubled(values), doubled(held)
        sample = next(chain(joint.parameters(), joint.buffers()), None)
        known = {**self.fixed, **values, **held, PROGRESS: progress}
        options = (self.book, joint.callables, generator,
                   None if sample is None else sample.device)
        skips = self.searched or unknowns is not None
        if index is None:
            return Scope(known, *options, skips=skips)

        # 件と対応する値は, 渡した件の行だけを選ぶ
        picked = {name: known[name][index.to(known[name].device)]
                  for name in self.followed}
        whole = Scope(known, *options, skips=skips) if self.apart else None
        scope = RowScope({**known, **picked}, *options, skips=skips,
                         whole=whole)

        return scope

    def follow(
        self, names: Iterable[str] = (), apart: Iterable[str] = ()
    ) -> None:
        """
        渡した件の行だけを選ぶ値を決める関数

        Parameters
        ----------
        names: Iterable[str] = ()
            値の名前 (空なら, どの値もいつも全てを使う)
        apart: Iterable[str] = ()
            求める値の全てで計算する式の名前

        Returns
        ----------
        None
        """
        self.followed, self.apart = tuple(names), frozenset(apart)
        self.divisions = {}

    def scope_of(self, name: str, scope: Scope) -> Scope:
        """
        小さくする式か満たす式の, 名前を引く Scope を返す関数

        Parameters
        ----------
        name: str
            式の名前
        scope: Scope
            渡した件の値を引く Scope

        Returns
        ----------
        scope: Scope
            データを使わない式で, 小分けにすると値が変わるもの (割合の合計な
            ど) なら, 求める値の全てを引く Scope
        """
        apart = name in self.apart and isinstance(scope, RowScope)

        return scope.whole if apart else scope

    def generator(self, split: str) -> torch.Generator:
        """
        毎回同じ乱数を引く生成器を作る関数

        Parameters
        ----------
        split: str
            分割の名前

        Returns
        ----------
        generator: torch.Generator
            乱数生成器. 試しながら探す課題では, どの分割でも同じ乱数にする
            (地図や需要を乱数で作った課題で, 探した課題とは別の課題で測らない
            ように)
        """
        generator = generator_of(
            "search" if self.searched else f"check {split}", self.draw
        )

        return generator

    def losses(
        self, scope: Scope, multipliers: Optional[Mapping] = None
    ) -> dict:
        """
        重みを掛けた合計と, 式ごとの値を計算する関数

        Parameters
        ----------
        scope: Scope
            式に渡す Scope
        multipliers: Optional[Mapping] = None
            満たす式の名前から, 条件ごとの乗数 (無ければ破った量の 2 乗だけ)

        Returns
        ----------
        losses: dict
            loss (合計) と, 式の名前ごとの重みを掛ける前の値 (小さくする式も
            満たす式も無い計算だけの課題では空)
        """
        if not self.terms:
            return {}
        parts = {name: term.formula.value(self.scope_of(name, scope))
                 for name, term in self.terms.items()}
        loss = sum(self.shares(scope, parts, multipliers).values())
        losses = {"loss": loss, **parts}

        return losses

    def shares(
        self, scope: Scope, parts: Mapping,
        multipliers: Optional[Mapping] = None
    ) -> dict:
        """
        式ごとに, 合計に足す値を計算する関数

        Parameters
        ----------
        scope: Scope
            式に渡す Scope
        parts: Mapping
            式の名前から, 重みを掛ける前の値
        multipliers: Optional[Mapping] = None
            満たす式の名前から, 条件ごとの乗数

        Returns
        ----------
        shares: dict
            式の名前から, 重みか乗数を使った値
        """
        multipliers = multipliers or {}
        shares = {
            name: multipliers[name](
                term.formula.gap(self.scope_of(name, scope))
            )
            if name in multipliers else term.weight * parts[name]
            for name, term in self.terms.items()
        }

        return shares

    def goal(self, parts: Mapping, held: Iterable[str]) -> torch.Tensor:
        """
        強さを別に決める条件を除いた式の, 重みを掛けた合計を返す関数

        Parameters
        ----------
        parts: Mapping
            式の名前から, 重みを掛ける前の値 (losses の結果でよい)
        held: Iterable[str]
            除く条件の名前

        Returns
        ----------
        goal: torch.Tensor
            合計 (残りの式が無ければ 0)
        """
        held = set(held)
        goal = sum((term.weight * parts[name]
                    for name, term in self.terms.items()
                    if name not in held), torch.zeros(()))

        return goal

    def known(self) -> dict:
        """
        測る式の, 既に分かっている最良の値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: dict
            最良の値を書いた測る式の名前から, 1 つの数

        Raises
        ----------
        FormulaError
            計算できないか, 1 つの数にならない場合
        """
        values = {}
        for name, item in self.settings["measures"].items():
            if item.get("known") is None:
                continue
            try:
                value = settled(item["known"], self.fixed)
            except FormulaError as error:
                raise FormulaError(
                    f"「{name}」の既知の値: {error}"
                ) from error
            if value.numel() != 1 or value.is_complex():
                raise FormulaError(
                    f"「{name}」の既知の値は、1 つの実数にしてください。"
                )
            values[name] = float(value)

        return values

    def measured(self, scope: Scope, final: bool = True) -> dict:
        """
        測る式の値を計算する関数

        検証とテストのデータを何件かずつに分けるときは, 代わりに whole.py の
        Gauge が全件の値を計算する. 1 件ごとに決まる値は分けて計算し, 全件を
        つなげて使う (合計 4 GB まで). 平均, 合計, 最大, 最小はつなげない.
        データの番号で件を選ぶ式 (h[head] など) は, 1 回に渡した中で選ぶ.
        小さくする式と満たす式の値は, 1 回ごとの値の平均

        Parameters
        ----------
        scope: Scope
            式に渡す Scope
        final: bool = True
            学習の後だけに測る式も計算するか

        Returns
        ----------
        values: dict
            測る式の名前から値
        """
        values = {name: formula.value(scope).detach()
                  for name, formula in self.measures.items()
                  if final or name not in self.finals}

        return values

    def breaches(self, scope: Scope) -> dict:
        """
        満たす式を破った量の最大を計算する関数

        Parameters
        ----------
        scope: Scope
            式に渡す Scope

        Returns
        ----------
        values: dict
            満たす式の名前から, 破った量の最大
        """
        values = {
            name: term.formula.broken(
                self.scope_of(name, scope)
            ).detach().abs().max()
            for name, term in self.terms.items()
            if term.formula.relation is not None
        }

        return values

    def written(self, name: str, scope: Scope) -> torch.Tensor:
        """
        条件に書いた量の大きさを, 要素ごとに返す関数

        Parameters
        ----------
        name: str
            満たす式の名前
        scope: Scope
            式に渡す Scope

        Returns
        ----------
        amount: torch.Tensor
            左と右の差と同じ形 (書いていない所は無限大). 点, データ, 学習の進
            み具合で変わる量は含めない
        """
        known = {*self.fixed, *self.book.rows, *CONSTANTS, *FUNCTIONS} - set(
            DRAWS
        )
        amount = written_amount(
            self.terms[name].formula, scope, self.book.rows,
            lambda tree: self.reached(tree) <= known
        )

        return amount

    def breach_shares(self, scope: Scope) -> dict:
        """
        満たす式を破った量の, 比べる値の大きさに対する割合を計算する関数

        Parameters
        ----------
        scope: Scope
            式に渡す Scope

        Returns
        ----------
        shares: dict
            満たす式の名前から割合 (決められなければ None)
        """
        # 乱数を引く条件を計算し直しても, 次の回の乱数を変えない
        generator = scope.generator
        state = None if generator is None else generator.get_state()
        moving = {*self.settings["unknowns"], *self.settings["models"], *DRAWS}
        shares = {}
        for name, term in self.terms.items():
            if term.formula.relation is None:
                continue
            tree = term.formula.tree
            shares[name] = breach_share(
                term.formula, self.scope_of(name, scope), self.book.rows,
                bool(self.names_in(term.formula) & set(self.places)),
                tuple(not self.reached(side) & moving
                      for side in (tree.left, tree.comparators[0]))
            )
        if state is not None:
            generator.set_state(state)

        return shares

    def groups(self) -> dict:
        """
        動かすものが同じ式をまとめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        groups: dict
            動かす名前の組 (None なら全て) から, 式の名前
        """
        groups: dict = {}
        for name, term in self.terms.items():
            groups.setdefault(term.moves, []).append(name)

        return groups


def normal_keys(values: Optional[Mapping[str, Any]]) -> dict:
    """
    渡した値の名前の字を, 式を読んだときと同じ形にそろえる関数

    Parameters
    ----------
    values: Optional[Mapping[str, Any]]
        名前から値

    Returns
    ----------
    normal: dict
        名前の字をそろえたもの
    """
    normal = {normal_name(name): value for name, value in (
        values or {}
    ).items()}

    return normal


def normal_definition(definition: Mapping) -> dict:
    """
    名前の字の形を, 式を読んだときと同じ形にそろえる関数

    式を読むと, 全角の英字などが別の字に直る. 同じ見た目の名前が「無い」と
    言われないように, 書いた名前も同じ字にする

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    normal: dict
        名前の字をそろえた定義
    """
    normal = dict(definition)
    for part in ("places", "sequences", "constants", "unknowns", "models",
                 "values"):
        normal[part] = {normal_name(name): item for name, item in (
            definition.get(part) or {}
        ).items()}
    normal["sequences"] = {
        name: {key: value and normal_name(value)
               for key, value in item.items()}
        for name, item in normal["sequences"].items()
    }
    normal["models"] = {
        name: {
            key: {taken: normal_name(given) for taken, given in value.items()}
            if key == "inputs" and isinstance(value, Mapping)
            else [normal_name(item) for item in value]
            if key in ("inputs", "outputs") and value
            else normal_name(value) if key in ("follows", "of") and value
            else value for key, value in (item or {}).items()
        } for name, item in normal["models"].items()
    }
    normal["loops"] = {
        loop: {**item, "state": {normal_name(name): formulas for name, formulas
                                 in item["state"].items()}}
        for loop, item in (definition.get("loops") or {}).items()
    }
    normal["terms"] = {
        name: item if item.get("moves") is None else {
            **item, "moves": [normal_name(target) for target in item["moves"]]
        } for name, item in (definition.get("terms") or {}).items()
    }

    return normal


def place_of(item: Any) -> dict:
    """
    座標の範囲の書き方をそろえる関数

    Parameters
    ----------
    item: Any
        [下限, 上限] か, low, high, size (1 点の数の数) の辞書

    Returns
    ----------
    place: dict
        low, high, size
    """
    if isinstance(item, Mapping):
        place = {"low": float(item["low"]), "high": float(item["high"]),
                 "size": int(item.get("size") or 1)}
    else:
        low, high = item
        place = {"low": float(low), "high": float(high), "size": 1}

    return place


def loaders_of(
    composition: Composition,
    tensors: Optional[Mapping[str, Mapping]] = None, batch_size: int = 64
) -> dict:
    """
    書いた行に合わせて, 1 歩ごとの値を順に返すものを作る関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前 (train, valid, test) から, 名前を付けたデータ (sequences
        の行で使う列は, 長さの違う並びのリストでよい)
    batch_size: int = 64
        データを 1 回に渡す件数

    Returns
    ----------
    loaders: dict
        分割の名前から, 値を順に返すもの. 学習用の件と 1 つずつ対応する値があ
        る課題では, 行がずれないように, 学習用の全ての件をいつも同じ順で一度に
        渡す (ほかの件に対応する値は無いので, どの分割でも学習用の件を渡す).
        1 エポックの更新の回数は, 小分けに渡すときから変えない. 渡した件の行だ
        けを選べる値 (followed) なら, 並べ替えて小分けに渡す
    """
    settings, places = composition.settings, composition.places
    points, checks = int(settings["points"]), int(settings["check_points"])
    if not tensors:
        loaders = {
            "train": Points(places, points, int(settings["steps"])),
            **{split: Points(places, checks, 1, split, composition.draw)
               for split in CHECKS}
        }
    else:
        loaders = {}
        for split, values in tensors.items():
            values = tensors["train"] if composition.paired else values
            columns = columns_of(settings["sequences"], normal_keys(values))
            batches = Batches(columns, batch_size, split == "train")
            if composition.paired and not composition.followed:
                batches = Batches(columns, batches.count, False,
                                  len(batches) if split == "train" else 1)
            loaders[split] = batches if not places else Mixed(batches, Points(
                places, points if split == "train" else checks,
                len(batches), split if split in CHECKS else None,
                composition.draw
            ))
    composition.learned = loaders.get("train")

    return loaders


def tested_splits(
    composition: Composition, joint: Joint,
    tensors: Optional[Mapping[str, Mapping]], batch_size: int
) -> tuple[Optional[Mapping[str, Mapping]], str]:
    """
    正解が全て数えない所のテストのデータを除く関数

    配られるデータには, テスト用の正解を公開せず, 全て数えない所の番号で埋めたものが
    ある. 検証のデータがあれば学習はできるので, 止めずにテストの値だけを出さない

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    batch_size: int
        データを 1 回に渡す件数

    Returns
    ----------
    kept: Optional[Mapping[str, Mapping]]
        学習に使う分割のデータ (除かなければ, 渡したデータのまま)
    note: str
        テストの値を出さない理由の文 (除かなければ空)
    """
    if not {"train", "valid", "test"} <= {*(tensors or {})}:
        return tensors, ""
    loaders = loaders_of(composition, tensors, batch_size)
    blank = counted_batch(composition, joint, loaders["test"])[1]
    note = untested_note(composition, blank)
    if note:
        tensors = {split: values for split, values in tensors.items()
                   if split != "test"}

    return tensors, note


def pair_rows(
    composition: Composition, joint: Joint,
    tensors: Optional[Mapping[str, Mapping]], batch_size: int, cfg: Any = None
) -> None:
    """
    学習用の件と 1 つずつ対応する値を見つけ, 並べた行に保存する関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired, replaced, followed, apart を決める)
    joint: Joint
        学習するモデルと求める値 (状態は変えない)
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    batch_size: int
        データを 1 回に渡す件数
    cfg: Any = None
        config (無ければ, 学習の設定を確かめない)

    Returns
    ----------
    None
    """
    if not tensors:
        return
    train = columns_of(composition.settings["sequences"],
                       normal_keys(tensors["train"]))
    batches = Batches(train, batch_size, False)
    composition.follow()
    composition.divisible = False
    with untouched(joint):
        composition.paired = paired_names(composition, joint, batches)
        if is_splittable(composition, cfg):
            choose_rows(composition, joint, batches)
    composition.replaced = [
        split for split, values in tensors.items()
        if composition.paired and not is_same(tensors["train"], values)
    ]


def whole_loaders(
    composition: Composition, tensors: Optional[Mapping[str, Mapping]]
) -> dict:
    """
    データを件に分けずに, 分割ごとに 1 回で渡すものを作る関数

    試しながら探す課題で使う. 合計の条件 (重さの合計など) を, 一部の件だけで
    測らないようにするため

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    loaders: dict
        分割の名前から, 値を順に返すもの
    """
    rows = [len(value) for values in (tensors or {}).values()
            for value in values.values()]
    loaders = loaders_of(composition, tensors, max([1, *rows]))

    return loaders


def joint_of(
    composition: Composition, networks: Optional[Mapping[str, nn.Module]],
    seed: int
) -> Joint:
    """
    学習で動くもの (モデルと求める値) を 1 つにまとめる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    networks: Optional[Mapping[str, nn.Module]]
        名前ごとのモデル (求める式の分は要らない)
    seed: int
        求める値の始めの値と, 足す LoRA の始めの値を引く種

    Returns
    ----------
    joint: Joint
        まとめたもの (lora などを書いたモデルは, 渡したモデル自身を加工する.
        始めの値の違う組を同時に解くときは, 求める値が Team. 1 組目は, 1 組だ
        けのときに初めに引く値と同じ. 学習の前に, 1 組だけのときはその値を, 組
        を並べたときは最後の組を, 無作為に試した中で最も良い解に替えることがあ
        る)

    Raises
    ----------
    FormulaError
        モデルを加工できないか, 始めの値を求められない場合
    """
    settings, networks = composition.settings, normal_keys(networks)

    # 式を探す課題では倍精度で計算するので, 固定したモデルの写しも倍精度にする
    law = composition.law
    if law is not None:
        networks = {name: copy.deepcopy(network).double()
                    for name, network in networks.items()}
        networks[law] = Law(settings["models"][law]["inputs"])
    if composition.searched and law is None:
        unknowns = Plan(settings["unknowns"], seed)
    else:
        fixed = {**composition.fixed, **begun_rows(
            settings["unknowns"], composition.book, composition.fixed
        )}
        members = [
            Unknowns(settings["unknowns"], each, starts_of(
                settings["unknowns"], fixed, each
            )) for each in (seed + SEED_STEP * index
                            for index in range(int(settings["starts"])))
        ]
        unknowns = Team(members) if composition.several else members[0]
    for name, item in settings["models"].items():
        lora = lora_of(item)
        if lora is not None:
            add_lora(name, networks[name], lora, seed)
        if (item or {}).get("checkpointing"):
            save_memory(name, networks[name])
        owner = (item or {}).get("of")
        if owner is not None and not (
            lora_of(settings["models"][owner])
            or lora_layers(networks[owner])
        ):
            raise FormulaError(
                f"モデル {name} は、LoRA を切った {owner} を呼びますが、"
                f"{owner} に LoRA が付いていません。{owner} の行に lora: 8 の"
                "ように書いてください。"
            )
    joint = Joint(networks, unknowns, settings["models"])

    return joint


def definition_errors(
    definition: Mapping, networks: Optional[Mapping[str, nn.Module]] = None,
    tensors: Optional[Mapping] = None, given: Optional[Mapping] = None,
    cfg: Any = None, remake: Optional[Remake] = None
) -> list[str]:
    """
    定義とモデルとデータの食い違いを, 学習の前に全て見つける関数

    Parameters
    ----------
    definition: Mapping
        config の compose
    networks: Optional[Mapping[str, nn.Module]] = None
        名前ごとのモデル
    tensors: Optional[Mapping] = None
        分割の名前から, 名前を付けたデータ
    given: Optional[Mapping] = None
        件に依らず毎回渡すデータ
    cfg: Any = None
        load_project_config で読んだ config. 渡すと, 1 回の件数を学習とそろ
        え, optimizer と早期終了の設定も確認
    remake: Optional[Remake] = None
        1 歩分の値を, 式の計算の前に作り替える関数

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if not isinstance(definition, Mapping):
        return ["compose には、terms などの項目の名前と中身を書いてください。"]
    definition = plain(definition)
    errors = row_errors(definition) or tensor_errors(tensors)
    if errors:
        return errors
    definition = normal_definition(definition)
    networks = normal_keys(networks)
    definition, errors = fill_rows(definition, tensors, given)
    errors = errors or column_errors(definition, tensors)
    if errors:
        return errors
    names = value_names(definition["sequences"], tensors, given)
    errors = setting_errors(definition, names) or syntax_errors(
        definition
    ) or model_errors(definition["models"], networks, definition["terms"])
    if errors:
        return errors

    # 決まっている値を求め, モデルを加工して計算した後は, 元のモデルに戻す
    try:
        composition = Composition(definition, given, remake)
        composition.known()
        with restored(networks, definition["models"]):
            errors = joint_errors(composition, networks, tensors, names, cfg)
    except (FormulaError, MissingRequirementError) as error:
        errors = [str(error)]

    return errors


def value_names(
    sequences: Mapping[str, Mapping], tensors: Optional[Mapping],
    given: Optional[Mapping]
) -> list[str]:
    """
    渡したデータから式で使えるようになる名前を返す関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ
    given: Optional[Mapping]
        件に依らず毎回渡すデータ

    Returns
    ----------
    names: list[str]
        長さのそろったデータ, 長さの違う列の行, 毎回渡すデータの順
    """
    ready = {
        split: {name: value for name, value in values.items()
                if not isinstance(value, (list, tuple))}
        for split, values in (tensors or {}).items()
    }
    names = [*data_names(ready), *sequence_names(sequences),
             *normal_keys(given)]

    return names


def column_errors(
    definition: Mapping, tensors: Optional[Mapping]
) -> list[str]:
    """
    モデルの加工の行と, 長さの違う列の行の, 直す所を返す関数

    Parameters
    ----------
    definition: Mapping
        名前の字をそろえた定義
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    sequences = definition["sequences"]
    errors = tuning_errors(definition["models"]) + shape_errors(sequences)
    if sequences and not tensors:
        errors.append(
            "sequences に書いた列のデータが渡されていません。train と、valid か "
            "test のデータに、その列を入れて渡してください。"
        )
    if errors:
        return errors
    columns = {split: normal_keys(values)
               for split, values in (tensors or {}).items()}

    # 1 つの分割にあれば, ほかの分割も同じ直しで済むことが多いので伝えない.
    # 列の名前の書き間違いなら, 使われていない列は間違いを直せば無くなる
    for split, values in columns.items():
        errors = errors or sequence_errors(sequences, split, values)
    errors = errors or loose_errors(sequences, columns.values())

    return errors


def model_calls(composition: Composition) -> dict[str, list[list]]:
    """
    式の中でモデルに渡す値の名前を集める関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    calls: dict[str, list[list]]
        モデルの名前から, 呼ぶ所ごとの渡す値の名前 (名前だけでない式は None).
        括弧を付けずに使うモデルは, inputs に書いた名前
    """
    book = composition.book
    calls = {name: [list(names)] if names else []
             for name, names in book.models.items()}
    trees = [
        *(term.formula.tree for term in composition.terms.values()),
        *(formula.tree for formula in composition.measures.values()),
        *book.rows.values(),
        *(tree for loop in book.loops.values()
          for part in (loop.starts, loop.nexts) for tree in part.values())
    ]
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.func.id in calls:
                calls[node.func.id].append([
                    item.id if isinstance(item, ast.Name) else None
                    for item in node.args
                ])

    return calls


def passing_errors(
    composition: Composition, networks: Mapping[str, nn.Module],
    tensors: Optional[Mapping]
) -> list[str]:
    """
    長さの違う列を, モデルが受け取れるかを確かめる関数

    長すぎる件が後ろにだけあると, 学習を始めてから止まる. 止まらずに, 学んで
    いない位置の値で計算が進むモデルもある

    Parameters
    ----------
    composition: Composition
        並べた行
    networks: Mapping[str, nn.Module]
        名前ごとのモデル
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    sequences, errors = composition.settings["sequences"], []
    if not sequences:
        return []
    for name, calls in model_calls(composition).items():
        item = composition.settings["models"][name] or {}
        network = networks[item.get("of") or name]

        # 引数の名前を書かずに並べて渡すと, 印が別の引数に入るモデル
        second = None if composition.book.takes.get(name) or getattr(
            network, "input_names", None
        ) else misplaced_mask(network)
        masked = next((call for call in calls if len(call) > 1 and (
            call[0] in sequences and call[1] == call[0] + MASK
        )), None)
        if second is not None and masked is not None:
            errors.append(
                f"モデル {name} が 2 つ目に受け取るのは {second} なので、"
                f"{masked[1]} を並べて渡せません。models の {name} の行に "
                f"inputs: {{input_ids: {masked[0]}, attention_mask: "
                f"{masked[1]}}} と書いてください。"
            )

        # 位置の数に上限があるモデルでは, 全ての分割の全ての件の長さを見る
        limit = length_limit(network)
        given = dict.fromkeys(part for call in calls for part in call
                              if part in sequences)
        for part, split in product(given if limit else (), tensors or {}):
            lengths = row_lengths(sequences[part], normal_keys(tensors[split]))
            long = [index for index, length in enumerate(lengths)
                    if length > limit]
            if long:
                errors.append(
                    f"{split} の {part} の {len(long)} 件は、モデル {name} に渡"
                    f"す長さが上限の {limit} を超えます (例: 0 から数えて "
                    f"{long[0]} 件目の長さは {lengths[long[0]]})。短くするか、"
                    "除いてください。"
                )

    return errors


def joint_errors(
    composition: Composition, networks: Mapping[str, nn.Module],
    tensors: Optional[Mapping], names: Iterable[str], cfg: Any
) -> list[str]:
    """
    学習の設定と一緒に使えるかを確かめ, 全ての式を 1 回計算する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    networks: Mapping[str, nn.Module]
        名前ごとのモデル (lora などを書いたモデルは加工する)
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ
    names: Iterable[str]
        渡したデータから式で使える名前
    cfg: Any
        config (無ければ None)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    joint = joint_of(composition, networks, 0)
    errors = zero_slopes(composition, data_names(tensors))[0] or (
        passing_errors(composition, normal_keys(networks), tensors)
        + weight_errors(composition) + half_errors(joint)
        + config_errors(composition, tensors, cfg)
    )
    if not errors and composition.several and joint.unknowns.same():
        errors.append(
            "求める値の全てに決まった始めの値 (start) を書いたので、starts で"
            "組を増やしても同じ答えになります。組ごとに変える求める値の start "
            "を消すか、uniform(3) のような乱数を足した式にしてください。"
        )
    if errors:
        return errors
    if composition.searched:
        checked = searched_errors if composition.law is None else (
            sought_errors
        )
        errors = checked(composition, joint, tensors) or use_errors(
            composition, joint, whole_loaders(composition, tensors)
        )
        return errors

    # 学習と同じ件数の値で計算 (長さの違う列は, 件数を減らす)
    tensors = tested_splits(composition, joint, tensors, batch_size_of(cfg))[0]
    pair_rows(composition, joint, tensors, batch_size_of(cfg), cfg)
    loaders = loaders_of(
        composition, tensors, TRIAL_SEQUENCES
        if composition.settings["sequences"] else batch_size_of(cfg)
    )
    with untouched(joint):
        errors = made_errors(composition, joint, loaders, names) or (
            trial_errors(composition, joint, loaders)
            or use_errors(composition, joint, loaders)
        )
    if composition.paired and not composition.followed and any(
        map(CROWDED.search, errors)
    ):
        errors.append(crowd_advice(composition, tensors))

    return errors


def half_errors(joint: Joint) -> list[str]:
    """
    学習する重みが半精度のモデルを伝える関数

    Parameters
    ----------
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"モデル {name} の学習する重みが半精度 ({param.dtype}) です。小さな更新"
        "が丸めで消えるので、float32 で読み込むか、models の行に lora を書いて"
        "ください。"
        for name, network in joint.networks.items()
        for param in [next((item for item in network.parameters()
                            if item.requires_grad and item.dtype in HALVES),
                           None)] if param is not None
    ]

    return errors


def made_errors(
    composition: Composition, joint: Joint, loaders: Mapping,
    names: Iterable[str]
) -> list[str]:
    """
    値を作り替える関数が足した名前が, ほかの行の名前と重なっていないかを確か
    める関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loaders: Mapping
        分割の名前から, 値を順に返すもの
    names: Iterable[str]
        渡したデータから式で使える名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if composition.remake is None:
        return []
    batch = loaders["train"].samples()[0]
    made = composition.prepared(joint, batch, generator_of("trial"))
    added = [name for name in made if name not in batch]
    errors = setting_errors(composition.settings, [*names, *added])

    return errors


class Single:
    def __init__(self, composition: Composition):
        # 決まっている値と, 求める値の代わりに使う同じ形の値を保存
        held = {
            name: torch.ones(
                [*(item.get("shape") or []), item["order"]]
                if item.get("order") else shape_of(item),
                dtype=torch.complex64 if item.get("complex") else None
            ) for name, item in (
                (name, item or {}) for name, item
                in composition.settings["unknowns"].items()
            )
        }
        self.scope = Scope({**composition.fixed, **held, PROGRESS: 1.0},
                           composition.book)

    def __call__(self, tree: ast.AST) -> bool:
        """
        決まっている値と求める値だけの式が, 1 つの数になるかを返す関数

        Parameters
        ----------
        tree: ast.AST
            構文木

        Returns
        ----------
        single: bool
            1 つの数なら True. 計算できない式も, 理由は後の確認が伝えるので
            True
        """
        try:
            value = compute(tree, self.scope)
        except FormulaError:
            return True
        single = not isinstance(value, tuple) and (
            torch.as_tensor(value).numel() == 1
        )

        return single


def zero_slopes(
    composition: Composition, data: Iterable[str]
) -> tuple[list[str], list[str]]:
    """
    いつも 0 になる微分を, 止めるものと, 0 として進めるものに分ける関数

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        渡したデータの列の名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    notes: list[str]
        0 として進める所を伝える文 (無ければ空)
    """
    book, unknowns = composition.book, composition.settings["unknowns"]
    aims = [
        *((name, term.formula.tree)
          for name, term in composition.terms.items()),
        *((name, formula.tree)
          for name, formula in composition.measures.items())
    ]
    rows = [
        *book.rows.items(),
        *((name, tree) for loop in book.loops.values()
          for part in (loop.starts, loop.nexts)
          for name, tree in part.items()),
        *((name, formula.tree) for name, formula
          in use_formulas(composition))
    ]

    # 長さの違う列と, 値を作り替える関数が足した値も, データの列として調べる
    known = {*composition.fixed, *composition.places, *unknowns, PROGRESS}
    used = {name for _, tree in [*aims, *rows] for name in formula_names(tree)}
    data = {*data, *(name for name in used - known if name not in book)}
    slopes = Slopes(book, composition.places, unknowns, data,
                    Single(composition))
    errors, notes = slopes.check(aims, rows)

    return errors, notes


def weight_errors(composition: Composition) -> list[str]:
    """
    満たす式の重みが 0 以下のときの文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"「{name}」は満たす式なので、重みを 0 より大きい数にしてください "
        f"({term.weight:g})。値を見るだけなら、測る式に書いてください。"
        for name, term in composition.terms.items()
        if term.formula.relation is not None and not term.weight > 0
    ]

    return errors


def trial_errors(
    composition: Composition, joint: Joint, loaders: Mapping
) -> list[str]:
    """
    件数の違う回ごとに全ての式を計算し, 計算できない所を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loaders: Mapping
        分割の名前から, 値を順に返すもの

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    formulas = [*(term.formula for term in composition.terms.values()),
                *composition.measures.values()]
    used = frozenset().union(*map(composition.uses, formulas))
    first, blank = counted_batch(composition, joint, loaders["train"])
    errors = uncounted_errors(composition, blank, "train")
    if errors:
        return errors
    joint.train()

    # 検証とテストを分けて計算する分割では, 測る式を 1 回分では試さない (件数
    # の少ない回だけでは計算できない式も, 全件なら計算できるため)
    parted = [split for split in CHECKS
              if split in loaders and len(loaders[split]) > 1]

    # 始めの値の違う組があれば, 計算できる組の値で確かめる
    lost = composition.several and not lead_usable(composition, joint, first)

    # 小さくする式が学習の進み具合を使うなら, 途中で長さや番号が合わなくならな
    # いかも確かめる. 測る式は, いつも進み具合が 1 の値で計算するので 1 だけ
    *early, last = STAGES if composition.staged else (None,)
    for stage in early:
        errors = errors or batch_errors(composition, joint, first, "", False,
                                        False, stage)
    errors = errors or batch_errors(composition, joint, first, "", True,
                                    not parted, last)
    if composition.searchable:
        errors = errors or stuck_errors(
            composition, joint, loaders["train"].even(), loaders["train"].rest
        )
    if errors and lost:
        count = int(composition.settings["starts"])
        errors.append(
            f"始めの値の違う {count:,} 組を全て試しましたが、式を計算できる組が"
            "ありませんでした。求める値の low と high を、計算できる範囲に狭め"
            "るか、start に計算できる始めの値を書いてください。"
        )
    if errors:
        return errors + unused_errors(composition, used)
    for split in [name for name in CHECKS if name in loaders]:
        blank = counted_batch(composition, joint, loaders[split])[1]
        errors += uncounted_errors(composition, blank, split)
    if errors:
        return errors
    seen = {(batch_shape(first), not parted)}
    for split, loader in sorted(loaders.items(),
                                key=lambda pair: pair[0] != "train"):
        joint.train(split == "train")
        measured = split in CHECKS and split not in parted

        # 長さの違う列は, 件数ではなく長さが毎回違うので, 始めの回だけを見る
        samples = loader.samples()[:1 if (
            composition.settings["sequences"]
        ) else None]
        for batch in samples:
            missing = missing_errors(first, batch, used, split)
            if missing:
                errors += missing
                break
            if (batch_shape(batch), measured) in seen:
                continue
            seen.add((batch_shape(batch), measured))
            errors += batch_errors(composition, joint, batch, split, False,
                                   measured)
        if split in parted and not errors:
            errors += whole_errors(composition, joint, loader, split)
    errors += unused_errors(composition, used)

    return errors


def lead_usable(
    composition: Composition, joint: Joint, batch: Mapping
) -> bool:
    """
    始めの値で式を計算できる初めの組を, 学習の前に値を測る組にする関数

    始めの値は組ごとに引くので, 1 組目だけが計算できないことがある (境目を無作
    為に引いて, 順が逆になったときなど). 計算できない組は学習で動かないので, 式
    の確認も大きさの測定も, 計算できる組で行う

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        組を並べた求める値 (使う組の番号を書き換える)
    batch: Mapping
        引いた点とデータ

    Returns
    ----------
    usable: bool
        小さくする式と満たす式を全て計算できる組があれば True. 無ければ, 1 組
        目のままにする
    """
    unknowns, second = joint.unknowns, None
    stages = STAGES if composition.staged else (1.0,)
    for index in range(int(composition.settings["starts"])):
        scaled = {name: value.detach()[index]
                  for name, value in unknowns.scaled.items()}
        generator = generator_of("trial")
        with torch.set_grad_enabled(composition.sloped):
            made = composition.prepared(joint, batch, generator)
            try:
                losses = [composition.losses(composition.scope(
                    joint, made, generator, scaled, stage
                ))["loss"] for stage in stages]
                if not all(bool(loss.isfinite().all()) for loss in losses):
                    continue
                second = index if second is None else second
                values = composition.measured(composition.scope(
                    joint, made, generator, scaled
                ), final=False).values()
            except FormulaError:
                # 書き間違いは, どの組でも同じように止まる. 直す所は, 後の確認
                # が伝える
                values = ()
        if all(bool(value.isfinite().all()) for value in values):
            unknowns.leader.fill_(index)
            return True

    # 測る式まで計算できる組が無ければ, 残りの式を計算できる組で伝える
    unknowns.leader.fill_(second or 0)

    return second is not None


def missing_errors(
    first: Mapping, batch: Mapping, used: Iterable[str], split: str
) -> list[str]:
    """
    式が使うデータが, 学習のほかの分割に無いときの文を返す関数

    Parameters
    ----------
    first: Mapping
        学習の始めの回の, 引いた点とデータ
    batch: Mapping
        ほかの分割の, 引いた点とデータ
    used: Iterable[str]
        全ての式が使う名前
    split: str
        分割の名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    missing = [name for name in first if name in used and name not in batch]
    errors = [
        f"{place_name(split)}のデータに {'、'.join(missing)} がありません。"
        "学習のデータと同じ名前で渡してください。"
    ] if missing else []

    return errors


def searched_errors(
    composition: Composition, joint: Joint, tensors: Optional[Mapping]
) -> list[str]:
    """
    試しながら探す課題で, 計算できない式と, 決めようのない求める値を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    terms = [term.formula for term in composition.terms.values()]
    used = frozenset().union(*map(
        composition.uses, [*terms, *composition.measures.values()]
    ))
    errors = idle_errors(composition, joint, frozenset().union(
        *map(composition.names_in, terms)
    ))
    with double_numbers():
        first = searched_batch(composition, tensors)
        loaders = whole_loaders(composition, tensors)
        errors += sample_errors(composition, joint, first)
        errors = errors or stuck_errors(composition, joint, first)
        if errors:
            return errors

        # 検証とテストの件数でも計算できるか
        seen = {batch_shape(first)}
        for split in [name for name in CHECKS if name in loaders]:
            batch = loaders[split].samples()[0]
            found = missing_errors(first, batch, used, split)
            if not found and batch_shape(batch) not in seen:
                seen.add(batch_shape(batch))
                found = sample_errors(composition, joint, batch, split)
            errors += found

    return errors


def sought_errors(
    composition: Composition, joint: Joint, tensors: Optional[Mapping]
) -> list[str]:
    """
    求める式を探す課題で, 計算できない式と, 探せない値の表を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める式と, 固定したモデル
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    formulas = [*(term.formula for term in composition.terms.values()),
                *composition.measures.values()]
    used = frozenset().union(*map(composition.uses, formulas))
    errors = form_errors(composition) + unused_errors(composition, used)
    if errors:
        return errors

    with double_numbers():
        first = searched_batch(composition, tensors)
        loaders = whole_loaders(composition, tensors)
        batches = {"": first, **{split: loaders[split].samples()[0]
                                 for split in CHECKS if split in loaders}}
        for split, batch in batches.items():
            found = missing_errors(first, batch, used, split) or batch_errors(
                composition, joint, batch, split, False, True
            )
            try:
                if not found:
                    table = table_of(composition, joint, batch)
                if not found and not split:
                    search_of(composition, table, 0)
            except ValueError as error:
                place = count_texts(batch, split, False)[0]
                found = [f"{error}{place}"]
            errors += found
            if errors:
                break

    return errors


def batch_shape(batch: Mapping) -> tuple:
    """
    1 回分の値の, 名前と形を返す関数

    Parameters
    ----------
    batch: Mapping
        引いた点とデータ

    Returns
    ----------
    shape: tuple
        名前と形の組 (同じなら, 式が計算できるかも同じ)
    """
    shape = tuple(sorted(
        (name, tuple(value.shape)) for name, value in batch.items()
    ))

    return shape


def batch_errors(
    composition: Composition, joint: Joint, batch: Mapping, split: str,
    learned: bool, measured: bool, progress: Optional[float] = None
) -> list[str]:
    """
    1 回分の値で式を計算し, 直す所の文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    batch: Mapping
        引いた点とデータ
    split: str
        分割の名前 (学習の始めの回では空)
    learned: bool
        求める値とモデルが, どれかの式で動くかも確かめるか
    measured: bool
        測る式も計算するか
    progress: Optional[float] = None
        学習の進み具合 (None なら 1. 式が使わないときは渡さない)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors, moved, rows = [], set(), set()
    place, advice = count_texts(batch, split, bool(composition.places))
    if progress is None:
        progress = 1.0
    else:
        place = f" ({PROGRESS} が {progress:g} のとき)"
    formulas = {name: term.formula for name, term in composition.terms.items()}
    tried = {**formulas, **(composition.measures if measured else {})}
    with torch.set_grad_enabled(learned or composition.sloped):
        generator = generator_of("trial")
        made = composition.prepared(joint, batch, generator)
        scope = composition.scope(joint, made, generator, progress=progress)
        for name, formula in tried.items():
            # 途中の量は, 初めに使った式の状態で計算した値を使い回す. 学習の形で
            # 計算した値を確かめるように, 小さくする式を先に並べておく
            with nullcontext() if name in formulas else measuring(
                composition, joint
            ):
                try:
                    value = formula.value(composition.scope_of(name, scope))
                except RowError as error:
                    # 途中の量は使う行の数だけエラーになるので, 1 回だけ追加
                    if error.row not in rows:
                        errors.append(
                            f"{error.row}{place}: {error.reason}{advice}"
                        )
                    rows.add(error.row)
                    continue
                except FormulaError as error:
                    errors.append(f"「{name}」の式{place}: {error}{advice}")
                    continue
                if not torch.isfinite(value):
                    # 求める式は探すまで決まらないので, 測る式が計算できるか
                    # も未定
                    if name in formulas or (
                        composition.law not in composition.uses(formula)
                    ):
                        errors.append(growth_text(
                            composition, name, formula,
                            composition.scope_of(name, scope), place
                        ) or unfinished_text(
                            name, place, not composition.calculated
                        ))
                elif learned and name in formulas:
                    found = moved_names(composition, joint, name, value)
                    moved |= found
                    errors += flat_errors(
                        composition, joint, name, made, progress
                    ) or still_errors(composition, name, found)
    if learned and not errors:
        errors = idle_errors(composition, joint, moved)

    return errors


@contextmanager
def measuring(composition: Composition, joint: Joint) -> Iterator[None]:
    """
    中にいる間だけ, 測る式を検証とテストで計算するときと同じ状態にする関数

    測る式は学習で小さくしないので, 微分を書いた式が無ければ勾配を求めない. 勾配
    のために途中の値を全て残すと, 画像の全ての画素を計算する式などで, 学習の前に
    メモリが足りなくなる

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    context: Iterator[None]
        出るときに元の状態に戻す範囲
    """
    with quiet(joint), torch.set_grad_enabled(composition.sloped):
        yield


def moved_names(
    composition: Composition, joint: Joint, name: str, value: torch.Tensor
) -> set:
    """
    1 つの式の値を小さくするときに動く, モデルと求める値の名前を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    name: str
        式の名前
    value: torch.Tensor
        式の値

    Returns
    ----------
    moved: set
        勾配が届く名前
    """
    names = composition.terms[name].moves
    if names is None:
        names = [*learned_models(composition.settings["models"]),
                 *composition.settings["unknowns"]]
    owners = [(target, param) for target in names
              for param in joint.movable([target])]
    if not owners or not value.requires_grad:
        return set()
    slopes = torch.autograd.grad(value, [param for _, param in owners],
                                 retain_graph=True, allow_unused=True)
    moved = {target for (target, _), slope in zip(owners, slopes)
             if slope is not None}

    return moved


def still_errors(
    composition: Composition, name: str, moved: Iterable[str]
) -> list[str]:
    """
    小さくする式が, 動かすものを使っていないときの文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    name: str
        式の名前
    moved: Iterable[str]
        その式で動く名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    if not moved:
        learned = composition.terms[name].moves or [
            *learned_models(composition.settings["models"]),
            *composition.settings["unknowns"]
        ]
        errors.append(
            f"「{name}」の式の値は、学ぶもの ({'、'.join(learned)}) を動かして"
            "も変わらないので、小さくできません。"
        )

    return errors


def learned_models(models: Mapping[str, Optional[Mapping]]) -> list[str]:
    """
    学習するモデルの名前を集める関数

    Parameters
    ----------
    models: Mapping[str, Optional[Mapping]]
        config の compose の models

    Returns
    ----------
    names: list[str]
        固定するもの, 追いかけるもの, 調整の前の状態で呼ぶものを除いた名前
    """
    names = [name for name, item in models.items()
             if not any((item or {}).get(key)
                        for key in ("frozen", "follows", "of"))]

    return names


def idle_errors(
    composition: Composition, joint: Joint, moved: Iterable[str]
) -> list[str]:
    """
    どの式を小さくしても動かない, モデルと求める値を伝える関数

    そのまま学習すると, 始めの値を求めた値として答えてしまう

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    moved: Iterable[str]
        どれかの式で動く名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    models = composition.settings["models"]
    names = [
        *(name for name in learned_models(models) if joint.movable([name])),
        *composition.settings["unknowns"]
    ]
    advice = "moves を書いた式では、moves にも名前を足してください。" if (
        composition.grouped
    ) else ""
    errors = [
        f"{'モデル' if name in models else '求める値'}「{name}」は、どの式を"
        "小さくしても変わらず、始めの状態のまま終わります。小さくする式か"
        f"満たす式の中で使うか、使わないなら消してください。{advice}"
        for name in names if name not in moved
    ]

    return errors


def unused_errors(
    composition: Composition, used: Iterable[str]
) -> list[str]:
    """
    どの式にも出てこない, 固定したモデルと追いかけるモデルを伝える関数

    Parameters
    ----------
    composition: Composition
        並べた行
    used: Iterable[str]
        全ての式が使う名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if composition.remake is not None:
        # 値を作り替える関数の中で使っているかは, 式からは分からない
        return []
    models = {name: item or {} for name, item
              in composition.settings["models"].items()}
    used = {*used}.union(*(composition.uses(formula) for _, formula
                           in use_formulas(composition)))
    leaders = {item.get("follows") for item in models.values()}
    errors = [
        f"モデル「{name}」は、どの式にも出てきません。式の中で使うか、使わ"
        "ないなら消してください。" for name, item in models.items()
        if name not in learned_models(models)
        and name not in used and name not in leaders
    ]

    return errors


def flat_errors(
    composition: Composition, joint: Joint, name: str,
    batch: Mapping[str, Any], progress: float = 1.0
) -> list[str]:
    """
    値は変わるのに, 勾配がどこでも 0 の式を伝える関数

    個数や四捨五入の式がこれに当たる. 勾配で学習しても動かないので, 試しながら
    探す書き方を案内する. 満たす式の左右の差には, 無作為な重みを掛けてから
    合計する (平均を引いた差のように, 足すと必ず 0 になる式があるため)

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    name: str
        式の名前
    batch: Mapping[str, Any]
        引いた点とデータ
    progress: float = 1.0
        学習の進み具合

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if not composition.searchable:
        return []

    # 無作為に選んだ所の値と勾配
    formula, found = composition.terms[name].formula, set()
    for seed in range(FLAT_TRIALS):
        generator = generator_of("flat", seed)
        values = {key: value.requires_grad_() for key, value
                  in joint.unknowns.draw(generator).items()}
        scope = composition.scope(
            joint, batch, generator_of("trial"), values, progress
        )
        # 満たす式は, 守れている所では破った量が 0 のままなので, 左右の差を見る
        value = formula.value(scope) if formula.relation is None else (
            weighted_sum(formula.gap(scope))
        )
        value = value.real + value.imag if value.is_complex() else value
        slopes = torch.autograd.grad(
            value, list(values.values()), allow_unused=True
        ) if value.requires_grad else []
        if any(slope is not None and bool(slope.abs().sum() != 0)
               for slope in slopes):
            return []
        found.add(float(value.detach()))

    # どこでも同じ値の式は, ほかの式と合わせて後で確認. 差が小さいときは, 足した
    # 値が丸めの分だけ違うこともあるので, 倍精度で確かめる
    spread = max(found) - min(found)
    room = FLAT_ROOM * largest({**composition.fixed, **batch})
    if spread == 0 or spread <= room and not any(
        is_moving(composition, joint, batch, target, [formula])
        for target in composition.settings["unknowns"]
    ):
        return []
    errors = [
        f"「{name}」の式は、個数や四捨五入のように値がとびとびに変わるので、"
        "勾配で少しずつ小さくすることができません。compose に search: true を"
        "書くと、値を試しながら探せます。"
    ]

    return errors


def weighted_sum(gap: torch.Tensor) -> torch.Tensor:
    """
    要素ごとに決まった無作為な重みを掛けて, 合計する関数

    Parameters
    ----------
    gap: torch.Tensor
        満たす式の左右の差

    Returns
    ----------
    total: torch.Tensor
        1 つの値
    """
    weights = torch.randn(gap.shape, generator=generator_of("flat weights"))
    total = (gap * weights.to(gap.device)).sum()

    return total


def syntax_errors(definition: Mapping) -> list[str]:
    """
    全ての式の書き方と, 途中の量のたどり方を確かめる関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    models = definition.get("models") or {}
    parts = {part: definition.get(part) or {} for part in (
        "terms", "measures", "constants", "values", "loops"
    )}
    texts = [
        *((name, item["formula"], models, False)
          for name, item in parts["terms"].items()),
        *((name, item["formula"], models, True)
          for name, item in parts["measures"].items()),
        *((name, text, (), True) for name, text in parts["constants"].items()
          if isinstance(text, str)),
        *((name, text, models, True)
          for name, text in parts["values"].items()),
        *((name, item[key], models, True) for loop in parts["loops"].values()
          for name, item in loop["state"].items() for key in ("start", "next"))
    ]
    errors = []
    for name, text, callables, mixed in texts:
        try:
            Formula(str(text), callables, mixed)
        except FormulaError as error:
            errors.append(f"「{name}」の式: {error}")
    if not errors:
        book = Book(models, parts["values"], parts["loops"])
        for name in [*book.rows, *book.owners]:
            try:
                book.reach(name)
            except FormulaError as error:
                errors.append(str(error))
                break

    return errors


def row_errors(definition: Mapping) -> list[str]:
    """
    書いた行の項目の, 名前の間違いと書き忘れを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"compose に {name} という項目はありません。使えるもの: "
        f"{'、'.join(DEFAULTS)}。" for name in definition
        if name not in DEFAULTS
    ] + part_errors(definition, DEFAULTS)
    if errors:
        return errors
    for name in COUNTS:
        count = definition.get(name)
        if count is not None and (type(count) is not int or count < 1):
            errors.append(f"{name} には、1 以上の整数を書いてください "
                          f"({count})。")
        elif name == "starts" and count is not None and count > MAX_STARTS:
            errors.append(f"starts は {MAX_STARTS:,} までにしてください "
                          f"({count:,})。")
    rate = definition.get("unknown_lr")
    if rate is not None and (number_of(rate) or 0) <= 0:
        errors.append("unknown_lr には、0 より大きい数を書いてください "
                      f"({rate})。例: 0.02。")
    rows = []
    for part, (needed, optional) in KEYS.items():
        rows += [(name, {} if item is None and part == "models" else item,
                  needed, optional)
                 for name, item in (definition.get(part) or {}).items()
                 if not (part == "places" and isinstance(item, (list, tuple))
                         and len(item) == 2)]
    for name, item, needed, optional in rows:
        errors.extend(key_errors(name, item, needed, optional))
    if errors:
        return errors
    for name, item in (definition.get("loops") or {}).items():
        if type(item["steps"]) is not int or item["steps"] < 1:
            errors.append(f"繰り返し「{name}」の steps には、1 以上の整数を"
                          f"書いてください ({item['steps']})。")
        if not isinstance(item["state"], Mapping) or not item["state"]:
            errors.append(f"繰り返し「{name}」の state に、進める値を 1 つ以上"
                          "書いてください。")
            continue
        for state, row in item["state"].items():
            errors.extend(key_errors(state, row, ("start", "next"), ()))
    for name, item in (definition.get("measures") or {}).items():
        if item.get("better") not in (None, "lower", "higher"):
            errors.append(f"「{name}」の better は、lower (小さいほど良い) か "
                          "higher (大きいほど良い) にしてください "
                          f"({item['better']})。")
    errors += value_errors(definition)

    return errors


def key_errors(
    name: str, item: Any, needed: Iterable[str], optional: Iterable[str]
) -> list[str]:
    """
    1 つの行の項目の, 名前の間違いと書き忘れを返す関数

    Parameters
    ----------
    name: str
        行の名前
    item: Any
        行の中身
    needed: Iterable[str]
        必ず書く項目
    optional: Iterable[str]
        書いてもよい項目

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    usable = "、".join([*needed, *optional])
    if not isinstance(item, Mapping):
        return [f"「{name}」には、{usable} を項目の名前と一緒に書いてください。"]
    errors = [
        f"「{name}」に {key} という項目はありません。使えるもの: {usable}。"
        for key in item if key not in (*needed, *optional)
    ]
    errors += [f"「{name}」に {key} を書いてください。"
               for key in needed if item.get(key) is None]

    return errors


def setting_errors(
    definition: Mapping, given: Iterable[str] = ()
) -> list[str]:
    """
    式のほかの項目の, 足りない所と食い違いを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose
    given: Iterable[str] = ()
        渡したデータの名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    parts = {name: definition.get(name) or {} for name in DEFAULTS
             if isinstance(DEFAULTS[name], dict)}
    errors = []
    best = definition.get("best")
    if best is not None and (
        best not in parts["measures"] or parts["measures"][best].get("final")
    ):
        errors.append(
            f"best には、最良の時点を選ぶ測る式の名前を書いてください ({best} "
            "は、測る式に無いか、学習の後だけに測る式です)。"
        )
    if parts["models"] or parts["unknowns"]:
        if not parts["terms"]:
            errors.append("小さくする式か、満たす式を 1 つ以上書いてください。")
    elif parts["terms"]:
        errors.append(
            "学習するモデルか、求める値を 1 つ以上書いてください。計算した値を"
            "見るだけなら、terms の式を measures に移してください。"
        )
    elif not parts["measures"] and not parts["uses"]:
        errors.append(
            "小さくする式と、学習するモデルか求める値を書いてください。計算した"
            "値を見るだけなら、measures か uses に式を書いてください。"
        )

    # 名前
    states = [state for loop in parts["loops"].values()
              for state in loop["state"]]
    outputs = [output for item in parts["models"].values()
               for output in (item or {}).get("outputs") or []]
    names = [
        *(name for part in ("places", "constants", "unknowns", "models",
                            "values") for name in parts[part]),
        *outputs, *states, *given
    ]
    errors.extend(name_errors(names))
    for name in [*parts["models"], *parts["unknowns"]]:
        if hasattr(nn.ModuleDict, name) or hasattr(nn.ParameterDict, name) or (
            name in FUNCTIONS and name in parts["models"]
        ):
            errors.append(
                f"「{name}」は、式の関数などで使っている名前です。別の名前に"
                "してください。"
            )
    for name, item in parts["terms"].items():
        for target in item.get("moves") or []:
            if target not in parts["models"] and (
                target not in parts["unknowns"]
            ):
                errors.append(
                    f"「{name}」で動かすもの {target} は、モデルにも求める値"
                    "にもありません。"
                )

    # 範囲
    for name, item in parts["places"].items():
        place = place_of(item)
        if not place["low"] < place["high"]:
            errors.append(
                f"{name} の範囲は、下限を上限より小さくしてください "
                f"({place['low']:g} と {place['high']:g})。"
            )
    errors.extend(range_errors(parts["unknowns"]))
    errors.extend(label_errors(parts["unknowns"]))

    # 試しながら探す課題の書き方 (先に見つけた間違いを直してから確認)
    if not errors:
        laws = law_names(parts["models"])
        errors.extend(law_errors(definition) if laws else (
            search_errors(definition)
        ))
        if laws and not errors:
            errors.extend(name_errors(parts["models"][laws[0]]["inputs"]))

    # 記録の名前に使えない式の名前
    seen = [*RESERVED]
    for name in [*parts["terms"], *parts["measures"]]:
        if "/" in str(name) or name in seen:
            errors.append(
                f"式の名前「{name}」は使えません。/ を含まない、ほかの式と"
                f"重ならない名前にしてください ({'、'.join(RESERVED)} も"
                "使えません)。"
            )
        seen.append(name)

    return errors


def name_errors(names: Iterable[str]) -> list[str]:
    """
    式の中で使えない名前と, 重なる名前を伝える関数

    Parameters
    ----------
    names: Iterable[str]
        全ての名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors, seen = [], []
    for name in map(str, names):
        if not name.isidentifier() or keyword.iskeyword(name):
            errors.append(
                f"「{name}」は名前に使えません。文字、数字、_ だけを使い、"
                "数字で始まらない名前にしてください。"
            )
        elif name in (*CONSTANTS, STEP, PROGRESS):
            errors.append(
                f"「{name}」は、いつでも使える名前として決まっています。別の"
                "名前にしてください。"
            )
        elif name in seen:
            errors.append(f"「{name}」という名前が 2 つあります。")
        seen.append(name)

    return errors


def plain(section: Any) -> dict:
    """
    config の一部を, 普通の辞書にする関数

    Parameters
    ----------
    section: Any
        DictConfig か辞書

    Returns
    ----------
    values: dict
        辞書
    """
    from omegaconf import OmegaConf

    values = (
        OmegaConf.to_container(section, resolve=True)
        if OmegaConf.is_config(section) else dict(section)
    )

    return values
