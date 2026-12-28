# 勾配を使わずに, 値を試しながら式の合計を小さくする学習. 実験に残すもの
# (進み具合, エポックごとの記録, チェックポイント, 結果) は, 勾配で学習する
# 場合と同じ形にする. 1 エポックは, 試す回数の全体をエポック数で割った分
import ast
import hashlib
import json
import math
import operator
import warnings
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

import torch

from ml_found.compose.composer import Composer, totals_of
from ml_found.compose.definition import (
    Composition, joint_of, whole_loaders
)
from ml_found.compose.parts import Joint, Points
from ml_found.compose.plan import (
    double_numbers, doubled, is_rounded, kind_of, search_options,
    searched_batch
)
from ml_found.compose.results import save_results
from ml_found.experiment.results import save_evaluation
from ml_found.search import Search, default_budget
from ml_found.utils.batch import move_to_device
from ml_modelcontrol.formula.compute import (
    Formula, aligned, compute, tensor_of
)

if TYPE_CHECKING:
    from ml_found.experiment import Experiment
    from ml_modelcontrol.formula.scope import Scope

# まとめて計算する組の数と, まとめるときに毎回渡す値の要素の数の上限 (大きい
# 表やデータを組の数だけ広げて, メモリを使い切らないように)
GROUP_SIZE = 32
GROUP_LIMIT = 2_000_000

# 守ったとみなす破った量の, 比べる値の大きさに対する割合. 倍精度の計算の丸め
# (1 京分の 1 ほど) の分だけにし, 100 億の中の 1 の違いも見分ける. 単精度に
# 丸めたデータを使う式では, その丸めの数倍まで守ったことにする. 連続の値に
# == の条件を付けた場合は, 試した値がちょうど同じになることが無いので広げる
ROUNDING = 1e-12
DATA_ROUNDING = 5e-7
EQUALITY = 1e-4

# < と > で両辺が等しいときに, 破った量とする値の割合 (差は 0 なので, 決めた
# 小さい値を使う)
TOUCHING = 1e-6

# 比べる値の大きさを測るために, 無作為に作る組の数
SCALE_TRIALS = 16

# 式の中に乱数がある課題で, 記録と結果の読み方に足す文
RANDOM_NOTE = (
    "式の中の乱数は 1 回だけ引き、探すときも測るときも同じ値を使いました。"
)

# 課題を決める, config の compose の項目と, 再開のエラーの文に出す呼び方
PROBLEM_LABELS = {
    "places": "座標", "constants": "決まっている値", "unknowns": "求める値",
    "values": "途中の量", "loops": "繰り返し", "terms": "式"
}


class Searcher(Composer):
    def __init__(
        self, composition: Composition, joint: Joint,
        experiment: "Experiment", batch: Mapping[str, Any],
        settled: Optional[Mapping[str, Any]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Searcher, self).__init__(composition, joint, experiment,
                                       settled=settled)

        # 全ての組を同じ条件で比べるために, 毎回渡す値を保存. 続きから探すと
        # きに同じ課題かを確かめる値も, ここで計算
        self.rounded = composition.rounded | {
            name for name, value in batch.items() if is_rounded(value)
        }
        self.given = doubled(move_to_device(dict(batch), self.device))
        self.problem = problem_of(composition, self.given)

        # 満たす式ごとに, 守ったとみなす破った量と, < と > で両辺が等しいとき
        # の破った量を保存 (どちらも要素ごと)
        self.margins, self.touches = self.measure_margins()

        # まとめて計算できる式なら, 組の並びを受け取って計算する関数に変換
        self.size = self.group_size()
        score = self.judge if self.size == 1 else (
            torch.vmap(self.judge, randomness="same")
        )

        # 探す側と, 比べる相手として無作為に試す側を, 同じ回数で用意
        # (守ったとみなす量は judge で引くので, 部品の側では許さない)
        settings = joint.unknowns.searched
        options = search_options(composition.settings)
        budget = options.get("budget") or default_budget(settings)
        self.searches = {
            name: Search(
                settings, score, int(experiment.cfg.experiment.seed), budget,
                self.size, 0.0, method
            ) for name, method in (
                ("found", options.get("method") or "auto"),
                ("rival", "random")
            )
        }

        # 学習の 1 エポックの中で, 続きを進めた回数を保存
        self.position = 0
        self.logger.info(
            f"探し方: {self.searches['found'].method}, 試す回数: {budget:,}, "
            f"まとめて計算する組の数: {self.size}"
        )
        if composition.book.random:
            self.logger.info(RANDOM_NOTE)

    def trains_by_itself(self) -> bool:
        """
        勾配で動かすパラメータが無くても, 学習のフェーズを回すことを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        trains: bool
            いつも True (学習のフェーズで, 探す続きを進める)
        """
        trains = True

        return trains

    def judge(self, values: Mapping[str, torch.Tensor]) -> tuple:
        """
        1 組の値の良さを計算する関数

        Parameters
        ----------
        values: Mapping[str, torch.Tensor]
            探す部品が渡す値

        Returns
        ----------
        score: tuple
            小さくする式の合計と, 満たす式を破った量の合計 (どちらも重みを
            掛ける)
        """
        cost = torch.zeros((), device=self.device)
        broken = torch.zeros((), device=self.device)

        # 式の中に微分があれば, 勾配を計算できるようにする
        with torch.set_grad_enabled(self.composition.sloped):
            scope = self.scope_of(values)
            for name, term in self.composition.terms.items():
                if term.formula.relation is None:
                    cost = cost + term.weight * (
                        term.formula.value(scope).detach()
                    )
                else:
                    broken = broken + term.weight * (
                        self.excess(name, term.formula, scope).sum()
                    )
        score = cost, broken

        return score

    def scope_of(
        self, values: Optional[Mapping[str, torch.Tensor]] = None
    ) -> "Scope":
        """
        1 組の値から, 式が名前を引く Scope を作る関数

        Parameters
        ----------
        values: Optional[Mapping[str, torch.Tensor]] = None
            探す部品が渡す値 (None なら, モデルが持つ値)

        Returns
        ----------
        scope: Scope
            式に渡す Scope. 式の中の乱数は, どの組でも同じ値にする
        """
        random = self.composition.book.random
        scope = self.composition.scope(
            self.model, self.given,
            self.composition.generator("train") if random else None,
            None if values is None else move_to_device(
                dict(values), self.device
            )
        )

        return scope

    def excess(
        self, name: str, formula: Formula, scope: "Scope"
    ) -> torch.Tensor:
        """
        満たす式を破った量を, 計算の丸めの分を引いて, 要素ごとに返す関数

        Parameters
        ----------
        name: str
            満たす式の名前
        formula: Formula
            満たす式
        scope: Scope
            式に渡す Scope

        Returns
        ----------
        amount: torch.Tensor
            破った量 (守れた所は 0). < と > では, 両辺が等しい所も守れて
            いないとする
        """
        gap, margin = formula.gap(scope).detach(), self.margins[name]
        if formula.relation == "==":
            gap = gap.abs()
        amount = torch.relu(gap - margin)
        if name in self.touches:
            touch = self.touches[name]
            amount = torch.where(
                gap >= -margin, torch.maximum(gap, touch), torch.relu(gap)
            )

        return amount

    def unmet(self) -> list[str]:
        """
        見つけた最も良い値で守れていない, 満たす式の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            名前 (全て守れていれば空)
        """
        with torch.set_grad_enabled(self.composition.sloped):
            scope = self.scope_of(self.searches["found"].best)
            names = [
                name for name, term in self.composition.terms.items()
                if term.formula.relation is not None
                and bool(self.excess(name, term.formula, scope).sum() > 0)
            ]

        return names

    def measure_margins(self) -> tuple[dict, dict]:
        """
        満たす式ごとに, 守ったとみなす破った量を要素ごとに決める関数

        1 つの条件に, 大きさの違う上限が並ぶことがある ([50, 1000000000] な
        ど). 全体の大きさから決めると, 小さい側の違反を見逃す

        Parameters
        ----------
        None

        Returns
        ----------
        margins: dict
            満たす式の名前から, 比べる値の大きさに合わせた量
        touches: dict
            < と > の式の名前から, 両辺が等しいときの破った量
        """
        margins, touches = {}, {}
        real = {name for name, item in self.model.unknowns.settings.items()
                if kind_of(item) == "real"}
        samples = self.model.unknowns.samples(1, SCALE_TRIALS)
        for name, term in self.composition.terms.items():
            formula = term.formula
            if formula.relation is None:
                continue
            names = self.composition.names_in(formula)
            left, right = self.side_sizes(formula, samples)
            size = torch.maximum(left, right)
            margins[name] = size * (
                DATA_ROUNDING if names & self.rounded else ROUNDING
            )

            # 連続の値に付けた == は, 0 でない側の小さい方を基準に広げる
            if formula.relation == "==" and names & real:
                scale = torch.where(
                    (left > 0) & (right > 0), torch.minimum(left, right), size
                )
                margins[name] = torch.maximum(margins[name], EQUALITY * scale)
            if isinstance(formula.tree.ops[0], (ast.Lt, ast.Gt)):
                touches[name] = TOUCHING * torch.where(
                    size > 0, size, torch.ones_like(size)
                )

        return margins, touches

    def side_sizes(self, formula: Formula, samples: list[dict]) -> tuple:
        """
        満たす式の左と右の値の, 大きさの目安を要素ごとに返す関数

        Parameters
        ----------
        formula: Formula
            満たす式
        samples: list[dict]
            無作為に作った組

        Returns
        ----------
        sizes: tuple
            左と右の, 組ごとの絶対値のうち最も大きいもの. 左右の差と同じ形に
            広げる (数にならない所は除く)
        """
        sizes = None
        for values in samples:
            with torch.set_grad_enabled(self.composition.sloped):
                scope = self.scope_of(values)
                left, right = (
                    torch.nan_to_num(
                        tensor_of(compute(side, scope)).detach().abs(),
                        nan=0.0, posinf=0.0
                    ) for side in (formula.tree.left,
                                   formula.tree.comparators[0])
                )
            found = (aligned(operator.add, left, torch.zeros_like(right)),
                     aligned(operator.add, torch.zeros_like(left), right))
            sizes = found if sizes is None else tuple(
                torch.maximum(*pair) for pair in zip(sizes, found)
            )

        return sizes

    def group_size(self) -> int:
        """
        1 回にまとめて計算する組の数を決める関数

        まとめて計算した値が 1 組ずつの値と合うかを試し, 合わないか, まとめて
        計算できない式があれば 1 組ずつにする

        Parameters
        ----------
        None

        Returns
        ----------
        size: int
            GROUP_SIZE か 1
        """
        elements = sum(
            value.numel() for value in (*self.composition.fixed.values(),
                                        *self.given.values())
            if isinstance(value, torch.Tensor)
        )
        if elements > GROUP_LIMIT:
            return 1
        samples = self.model.unknowns.samples(2, 4)
        together = {name: torch.stack([values[name] for values in samples])
                    for name in samples[0]}
        # まとめて計算できない式で起きるエラーの種類は, 式によって違う
        try:
            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter("ignore")
                grouped = torch.stack(
                    torch.vmap(self.judge, randomness="same")(together)
                )
        except Exception:
            return 1
        with torch.no_grad():
            single = torch.stack([
                torch.stack(self.judge(values)) for values in samples
            ], 1)
        near = torch.allclose(
            grouped, single, rtol=1e-8, atol=1e-9, equal_nan=True
        )

        return GROUP_SIZE if near else 1

    def on_epoch_start(self, phase: str) -> None:
        """
        学習のエポックの始めに, 続きを進めた回数を数え直す関数

        Parameters
        ----------
        phase: str
            train か valid

        Returns
        ----------
        None
        """
        super(Searcher, self).on_epoch_start(phase)
        if phase == "train":
            self.position = 0

    def step(self, batch: Any, phase: str) -> dict:
        """
        学習では探す続きを進め, 検証では今の最も良い値の良さを測る関数

        Parameters
        ----------
        batch: Any
            検証の点とデータ (学習では空の辞書)
        phase: str
            train か valid

        Returns
        ----------
        outputs: dict
            loss, 式ごとの値, 検証では測る式の値
        """
        # 学習用の件での評価し直し (train_eval) では, 毎回渡す値で測る
        if phase != "train":
            outputs = super(Searcher, self).step(
                self.given if phase == "train_eval" else batch, phase
            )
            return outputs

        # 予定の回数まで, 探す側と比べる相手を同じだけ進める
        steps = int(self.composition.settings["steps"])
        self.position += 1
        self.search_to(self.planned((self.epoch - 1) * steps + self.position,
                                    self.end_epoch * steps))

        # エポックの記録は平均でなく最後の値にするので, 途中の重みは 0
        if self.position < steps:
            cost = self.searches["found"].best_cost
            outputs = {"loss": torch.tensor(cost), "batch_size": 0}
            return outputs
        self.model.unknowns.hold(self.searches["found"].best)
        with torch.set_grad_enabled(self.composition.sloped):
            losses = self.composition.losses(self.scope_of())
        outputs = {**{name: value.detach() for name, value in losses.items()},
                   "batch_size": 1}

        return outputs

    def planned(self, index: int, count: int) -> int:
        """
        続きを進める何回目かから, そこまでに試す回数の合計を返す関数

        Parameters
        ----------
        index: int
            何回目か (1 から)
        count: int
            続きを進める回数の全体

        Returns
        ----------
        tried: int
            試す回数の合計. まとめて計算する組の数で割り切れる数にし, 最後
            だけ, 決めた回数の全て
        """
        budget = self.searches["found"].budget
        tried = budget if index >= count else (
            budget * index // count // self.size * self.size
        )

        return tried

    def search_to(self, tried: int) -> None:
        """
        試した回数の合計が決めた数になるまで, 探す続きを進める関数

        Parameters
        ----------
        tried: int
            試す回数の合計

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            決めた回数を試しても, 計算できる組が 1 つも無い場合
        """
        found = self.searches["found"]
        while True:
            for search in self.searches.values():
                search.advance(max(tried - search.tried, 0))
            if found.best is not None:
                break

            # 計算できる組が見つかるまでは, 予定より先まで進める
            if found.done:
                raise ValueError(
                    f"{found.tried:,} 回試しましたが、式の値が有限の数になる解"
                    "がありませんでした。0 で割る所や、log と sqrt に 0 以下の"
                    "値が入る所が無いかを確認してください。"
                )
            tried = found.tried + self.size

    def extra_state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための, 探す側と比べる相手の状態を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            チェックポイントに加える状態
        """
        state = {
            **super(Searcher, self).extra_state_dict(),
            "problem": self.problem,
            "searches": {name: search.state_dict()
                         for name, search in self.searches.items()}
        }

        return state

    def load_extra_state_dict(self, state: dict) -> None:
        """
        extra_state_dict で加えた状態を戻す関数

        Parameters
        ----------
        state: dict
            チェックポイントに加えた状態

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            再開元と課題の式か値が違う場合 (それまでに試した組の良さが, 今の
            課題の良さではないため)
        """
        super(Searcher, self).load_extra_state_dict(state)
        saved = state["problem"]
        changed = [name for name in {**self.problem, **saved}
                   if self.problem.get(name) != saved.get(name)]
        if changed:
            raise ValueError(
                "再開元と課題が違うので、続きから探せません (違う所: "
                f"{'、'.join(changed)})。課題を元に戻すか、初めから探してくだ"
                "さい。"
            )
        for name, search in self.searches.items():
            search.load_state_dict(state["searches"][name])
        if self.searches["found"].done:
            message = (
                f"決めた回数 ({self.searches['found'].budget:,} 回) を試し終え"
                "ているので、再開しても結果は変わりません。もっと試すときは、"
                "compose の search の budget を増やして、初めから探してくださ"
                "い。"
            )
            self.logger.warning(message)
            warnings.warn(message, stacklevel=2)


def settle_trainer(
    experiment: "Experiment", place: str = "compose の search の budget"
) -> dict[str, Any]:
    """
    trainer の設定のうち, 試しながら探す課題では意味の無いものを外す値を返す関数

    探す回数は初めに決めるので, 途中で早く終える設定は使わない. 最も良い組は
    探す部品が選んで持ち続けるので, エポックの記録からは選ばず, 最後の時点を
    使う (2 か所で選ぶと, 別の組を書き出すことがあるため)

    Parameters
    ----------
    experiment: Experiment
        実験
    place: str = "compose の search の budget"
        試す回数を書く所の呼び方

    Returns
    ----------
    settled: dict[str, Any]
        自動で決めた trainer の値 (Trainer にだけ渡し, config には書かない)
    """
    trainer = experiment.cfg.trainer
    settled: dict[str, Any] = {"select_best": False, "monitor_tiebreak": None}
    unused = []
    if trainer.early_stopping.use:
        settled["early_stopping"] = {"use": False}
        unused.append("early_stopping")
    if trainer.ema.decay is not None:
        settled["ema"] = {"decay": None}
        unused.append("ema")
    if unused:
        message = (
            f"試しながら探す課題なので、trainer の {'、'.join(unused)} は使い"
            f"ません。試す回数は、{place} で決めます。"
        )
        experiment.logger.warning(message)
        warnings.warn(message, stacklevel=2)

    return settled


def settle_device(experiment: "Experiment") -> None:
    """
    試しながら探す計算に使う機器を決める関数

    Parameters
    ----------
    experiment: Experiment
        実験

    Returns
    ----------
    None
    """
    # 1 回の計算が小さく, GPU に渡す時間の方が長いので, 機器を選んでいなけれ
    # ば CPU で計算. mps では, 条件の判定に使う倍精度の計算ができない
    if str(experiment.cfg.experiment.device) == "auto":
        experiment.device = torch.device("cpu")
    elif torch.device(experiment.device).type == "mps":
        experiment.device = torch.device("cpu")
        message = "試しながら探す課題は、mps では計算できないので、CPU を使います。"
        experiment.logger.warning(message)
        warnings.warn(message, stacklevel=2)


def digest_of(value: Any) -> str:
    """
    値が同じかを確かめるための, 短い文字を返す関数

    Parameters
    ----------
    value: Any
        config の値か tensor

    Returns
    ----------
    digest: str
        同じ値なら同じになる文字
    """
    if hasattr(value, "__array__"):
        value = torch.as_tensor(value)
    content = (
        f"{value.dtype}{tuple(value.shape)}".encode()
        + value.detach().cpu().resolve_conj().numpy().tobytes()
    ) if isinstance(value, torch.Tensor) else json.dumps(
        value, sort_keys=True, default=str
    ).encode()
    digest = hashlib.sha256(content).hexdigest()

    return digest


def problem_of(composition: Composition, given: Mapping[str, Any]) -> dict:
    """
    続きから探すときに, 同じ課題かを確かめるための値を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    given: Mapping[str, Any]
        毎回渡す点とデータ

    Returns
    ----------
    problem: dict
        呼び方と名前 (「式「距離」」など) から, 中身が同じなら同じになる文字.
        測る式は, 探す向きに関わらないので入れない
    """
    problem = {
        f"{label}「{name}」": digest_of(item)
        for part, label in PROBLEM_LABELS.items()
        for name, item in composition.settings[part].items()
    }
    names = [name for name in (*composition.fixed, *given)
             if name not in composition.settings["constants"]
             and name not in composition.places]
    problem.update({
        f"データ「{name}」": digest_of({**composition.fixed, **given}[name])
        for name in names
    })
    problem["点の数"] = digest_of(composition.settings["points"])

    return problem


def search_composition(
    composition: Composition, experiment: "Experiment",
    tensors: Optional[Mapping[str, Mapping]] = None
) -> Searcher:
    """
    並べた式の合計が小さい値を, 試しながら探し, 結果を実験に残す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    experiment: Experiment
        start_experiment で始めた実験
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    searcher: Searcher
        探し終えた Searcher
    """
    settle_device(experiment)
    settled = settle_trainer(experiment)

    with double_numbers():
        joint = joint_of(composition, None,
                         int(experiment.cfg.experiment.seed))
        searcher = Searcher(composition, joint, experiment,
                            searched_batch(composition, tensors), settled)
        loaders = whole_loaders(composition, tensors)

        # 学習では探す続きを進めるだけなので, 値の無い区切りだけを渡す
        searcher.fit(Points({}, 1, int(composition.settings["steps"])),
                     loaders.get("valid"))

        # 書き出す値は, 必ず探す部品が選んだ最も良い組 (1 組も試さずに止め
        # た場合は, 始めの値のまま)
        best = searcher.searches["found"].best
        if best is not None:
            searcher.model.unknowns.hold(best)
        report_search(searcher, loaders)

    return searcher


def report_search(searcher: Searcher, loaders: Mapping[str, Any]) -> None:
    """
    見つけた組と比べる相手を測り, 結果を実験に書く関数

    Parameters
    ----------
    searcher: Searcher
        探し終えた Searcher
    loaders: Mapping[str, Any]
        分割の名前から, 値を順に返すもの

    Returns
    ----------
    None
    """
    composition, experiment = searcher.composition, searcher.experiment
    found, rival = searcher.searches["found"], searcher.searches["rival"]
    split = "test" if "test" in loaders else "valid"
    after = totals_of(composition, searcher.model, loaders[split], split,
                      searcher.device)

    # 比べる相手は, 同じ回数だけ無作為に試した中で最も良い組
    other = joint_of(composition, None,
                     int(experiment.cfg.experiment.seed)).to(searcher.device)
    if rival.best is not None:
        other.unknowns.hold(rival.best)
    before = totals_of(composition, other, loaders[split], split,
                       searcher.device)
    name = f"無作為に {rival.tried:,} 回試した中で最も良い解"

    # 結果の読み方
    note = "試した中で最も良い解で、最良とは限りません。"
    if composition.book.random:
        note += RANDOM_NOTE
    if found.tried > 1 and is_level([*found.history, *rival.history]):
        note += (
            f"{found.tried:,} 回試しても、始めに無作為に選んだ組より良い組は"
            "ありませんでした。どの答えでも値が同じかもしれないので、式を確認し"
            "てください。"
        )
    if not found.feasible:
        names = "、".join(searcher.unmet()) or "なし"
        note += (
            "守る条件を全て満たす解は見つかりませんでした (守れていない条件: "
            f"{names})。"
        )
        message = (
            f"{found.tried:,} 回試しましたが、守る条件を全て満たす解は見つかり"
            f"ませんでした (守れていない条件: {names})。条件をゆるめるか、"
            "compose の search の budget で試す回数を増やしてください。"
        )
        experiment.logger.warning(message)
        warnings.warn(message, stacklevel=2)
    save_results(searcher, loaders[split], split, after, before,
                 name, note)
    save_search(searcher, name, note)


def is_level(history: Iterable[Mapping[str, Any]]) -> bool:
    """
    探し始めてから, 良さが丸めの分しか変わらなかったかを返す関数

    Parameters
    ----------
    history: Iterable[Mapping[str, Any]]
        最良の組が変わった記録 (cost と broken を読む)

    Returns
    ----------
    level: bool
        どの記録も同じ値なら True
    """
    history = list(history)
    level = bool(history) and all(
        math.isclose(item[key], history[0][key], rel_tol=1e-9, abs_tol=1e-12)
        for item in history for key in ("cost", "broken")
    )

    return level


def save_search(searcher: Searcher, name: str, note: str) -> None:
    """
    試した回数と, 見つけた組と比べる相手の合計を, 実験の評価に書く関数

    Parameters
    ----------
    searcher: Searcher
        探し終えた Searcher
    name: str
        比べる相手の名前
    note: str
        説明に足す, 結果の読み方の文

    Returns
    ----------
    None
    """
    found, rival = searcher.searches["found"], searcher.searches["rival"]
    row = {
        "method": found.method, "tried": found.tried,
        "cost": found.best_cost, "cost_baseline": rival.best_cost,
        "broken": found.best_broken, "broken_baseline": rival.best_broken
    }
    save_evaluation(
        searcher.experiment, "search", row, "train", baseline=name,
        description="試した回数 (tried)、小さくする式の合計 (cost)、満たす式を"
                    "破った量の合計 (broken。計算の丸めほどの差は 0 にする)。"
                    f"{note}",
        better={"cost": "lower", "broken": "lower"}
    )
