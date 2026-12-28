# 求める式 (models の行に formula と書いたもの) を, 形ごと探す学習. 先に, 式が
# 受け取る値と取るべき値の表を作り, その表に合う式を探す. 実験に残すもの (進み
# 具合, エポックごとの記録, チェックポイント, 結果) は, 勾配で学習する場合と同
# じ形にする. 1 エポックは, 試す式の数の全体をエポック数で割った分
import math
import warnings
from typing import TYPE_CHECKING, Any, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.composer import Composer, totals_of
from ml_found.compose.definition import (
    CHECKS, Composition, joint_of, whole_loaders
)
from ml_found.compose.laws import (
    Law, Table, percent_text, search_of, table_error, table_of
)
from ml_found.compose.parts import Joint, Points
from ml_found.compose.plan import double_numbers, doubled, searched_batch
from ml_found.compose.results import save_results
from ml_found.compose.searcher import settle_device, settle_trainer
from ml_found.experiment.results import save_evaluation
from ml_found.search.formulas import SAME, FormulaChoice, FormulaSearch
from ml_found.utils.batch import move_to_device

if TYPE_CHECKING:
    from ml_found.experiment import Experiment

# 比べる相手の名前
RIVAL = "いつも平均を答える式"


class Finder(Composer):
    def __init__(
        self, composition: Composition, joint: Joint,
        experiment: "Experiment", batch: Mapping[str, Any],
        search: FormulaSearch, checked: Optional[Table] = None,
        settled: Optional[Mapping[str, Any]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Finder, self).__init__(composition, joint, experiment,
                                     settled=settled)

        # 探すときに毎回使う値と, 式を探す部品, 検証の値の表を保存
        self.given = doubled(move_to_device(dict(batch), self.device))
        self.search = search
        self.checked = checked

        # 長さごとの一番良い式, その中から選んだ式と, 計算できない行があって選ば
        # なかった式, 前に整理したときの探す部品の状態, 選んだ式の合計を用意
        self.choices: list[FormulaChoice] = []
        self.chosen: Optional[FormulaChoice] = None
        self.passed: Optional[FormulaChoice] = None
        self.found: Optional[tuple[dict, dict]] = None
        self.losses: dict[str, torch.Tensor] = {}
        self.renew()

        # 学習の 1 エポックの中で, 続きを進めた回数を保存
        self.position = 0
        self.logger.info(
            f"求める式 {composition.law} を、最大 {search.budget:,} 個の式から"
            f"探します。式の長さは {search.size} まで、四則のほかに使う関数は "
            f"{'、'.join(search.functions) or 'なし'} です。"
        )

    @property
    def law(self) -> Law:
        """
        今の式を持つ部分を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        law: Law
            求める式
        """
        law = self.model.networks[self.composition.law]

        return law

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
        super(Finder, self).on_epoch_start(phase)
        if phase == "train":
            self.position = 0

    def step(self, batch: Any, phase: str) -> dict:
        """
        学習では探す続きを進め, 検証では今の一番良い式の値を測る関数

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
        # 学習用の件での評価し直し (train_eval) では, 探すときの値で測る
        if phase != "train":
            outputs = super(Finder, self).step(
                self.given if phase == "train_eval" else batch, phase
            )
            return outputs

        # 予定の数まで続きを探す. 全ての行に合う式を見つけた後は何もしない
        steps = int(self.composition.settings["steps"])
        self.position += 1
        done = (self.epoch - 1) * steps + self.position
        planned = self.search.budget * done // (self.end_epoch * steps)
        self.search.advance(max(planned - self.search.tried, 0))

        # エポックの記録は最後の値にするので, 途中の重みは 0 にし, 値も測らない
        if self.position < steps:
            outputs = {"loss": self.losses["loss"], "batch_size": 0}
            return outputs
        self.renew()
        outputs = {**self.losses, "batch_size": 1}

        return outputs

    def renew(self) -> None:
        """
        ここまでに見つけた式を整理し, 結果に使う式を選ぶ関数

        誤差と長さの釣り合いが一番良い式を選ぶ. 学習用の値では計算できても, 検
        証の値で計算できない式 (log の中が負になるなど) は選ばない

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 式の整理は全ての行で計算するので, 前から変わったときだけにする
        found = dict(self.search.best), dict(self.search.written)
        if found == self.found:
            return
        self.found = found
        self.choices = choices = self.search.result().choices
        ordered = self.search.ranked(choices)
        chosen = next((
            choice for choice in ordered if self.checked is None
            or table_error(choice.formula, self.checked, self.search.spread)
            is not None
        ), choices[0])
        self.passed = None if chosen == ordered[0] else ordered[0]
        if self.chosen is not None and chosen != self.chosen:
            self.logger.info(
                f"{self.search.tried:,} 個を試した中で一番良い式: "
                f"{chosen.formula} (長さ {chosen.size}、誤差 "
                f"{chosen.error:.3g})"
            )
        self.chosen = chosen
        self.law.hold(chosen.formula)

        # 選んだ式の, 学習用の値での合計を計算
        composition = self.composition
        generator = composition.generator("train")
        with torch.set_grad_enabled(composition.sloped):
            losses = composition.losses(composition.scope(
                self.model, composition.prepared(self.model, self.given,
                                                 generator), generator
            ))
        self.losses = {name: value.detach() for name, value in losses.items()}

    def extra_state_dict(self) -> dict:
        """
        途中から同じ結果で続けるための, 探している途中の状態を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            チェックポイントに加える状態
        """
        state = {**super(Finder, self).extra_state_dict(),
                 "formula_search": self.search.state_dict()}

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
            再開元と表か設定が違う場合
        """
        super(Finder, self).load_extra_state_dict(state)
        self.search.load_state_dict(state["formula_search"])
        self.renew()
        if self.search.done:
            message = (
                f"再開元は、式を {self.search.tried:,} 個試して探し終えていま"
                "す。" + (
                    "続けても、結果は変わりません。"
                    if self.search.found or self.search.empty else
                    "もっと探すときは、求める式の行の budget と trainer の "
                    "epochs を増やしてから再開してください。"
                )
            )
            self.logger.warning(message)
            warnings.warn(message, stacklevel=2)

    def note(self) -> str:
        """
        見つけた式の読み方の文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        note: str
            全ての行に合ったか, 予定の数まで探したか
        """
        search, error = self.search, self.chosen.error
        note = "見つけた式は、計算の丸めの範囲で全ての行に合います。" if (
            search.is_exact(error)
        ) else (
            "見つけた式の値は、取るべき値から、その標準偏差の "
            f"{percent_text(error)} ほどずれています。測った値に雑音や差分の誤差が"
            "入っているか、元の式が見つかっていないかのどちらかです。測るときの"
            "誤差の大きさと比べて判断してください。"
        )
        if self.passed is None and not search.is_exact(error) and (
            search.is_exact(self.choices[-1].error)
        ):
            note += (
                "候補の表には、全ての行に合う、もっと長い式もあります (exact が "
                "true の行)。差分の誤差まで合わせた式のことがあるので、短い方を"
                "選びました。"
            )
        if self.passed is not None:
            note += (
                f"探した中で一番良い式は {self.passed.formula} ですが、検証の値"
                "に、この式で計算できない行があるので選びませんでした。"
            )
        if search.empty and not search.found:
            note += (
                "この長さと関数で作れる式は、ほぼ全て試しました。ほかの式も探す"
                "ときは、size を大きくするか、functions を足してください。"
            )
        if not search.done:
            note += (
                f"途中で止めたので、{search.budget:,} 個のうち "
                f"{search.tried:,} 個の式だけを試しました。"
            )

        return note


def find_composition(
    composition: Composition, experiment: "Experiment",
    networks: Optional[Mapping[str, nn.Module]] = None,
    tensors: Optional[Mapping[str, Mapping]] = None
) -> Finder:
    """
    求める式を探し, 結果を実験に残す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (求める式が 1 つある)
    experiment: Experiment
        start_experiment で始めた実験
    networks: Optional[Mapping[str, nn.Module]] = None
        名前ごとの, 固定したモデル
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    finder: Finder
        探し終えた Finder
    """
    settle_device(experiment)
    settled = settle_trainer(
        experiment, f"求める式 {composition.law} の行の budget"
    )
    seed = int(experiment.cfg.experiment.seed)

    with double_numbers():
        joint = joint_of(composition, networks, seed)
        batch = searched_batch(composition, tensors)
        loaders = whole_loaders(composition, tensors)

        # 検証とテストの値の表は, 式を選ぶときと, 結果の誤差を測るときに使用
        tables = {split: table_of(composition, joint,
                                  loaders[split].samples()[0])
                  for split in CHECKS if split in loaders}
        search = search_of(
            composition, table_of(composition, joint, batch), seed
        )
        finder = Finder(composition, joint, experiment, batch, search,
                        tables.get("valid"), settled)

        # 学習では探す続きを進めるだけなので, 値の無い区切りだけを渡す
        finder.fit(Points({}, 1, int(composition.settings["steps"])),
                   loaders.get("valid"))
        finder.renew()
        report_law(finder, loaders, tables)

    return finder


def report_law(
    finder: Finder, loaders: Mapping[str, Any], tables: Mapping[str, Table]
) -> None:
    """
    見つけた式と比べる相手を測り, 結果を実験に書く関数

    Parameters
    ----------
    finder: Finder
        探し終えた Finder
    loaders: Mapping[str, Any]
        分割の名前から, 値を順に返すもの
    tables: Mapping[str, Table]
        検証とテストの, 求める式が受け取る値と取るべき値

    Returns
    ----------
    None
    """
    composition, search = finder.composition, finder.search
    split = "test" if "test" in loaders else "valid"
    after = totals_of(composition, finder.model, loaders[split], split,
                      finder.device)

    # 比べる相手は, 学習用の値の平均をいつも答える式
    finder.law.hold(repr(float(search.target.mean())))
    before = totals_of(composition, finder.model, loaders[split], split,
                       finder.device)
    finder.law.hold(finder.chosen.formula)

    # 長さごとの一番良い式を, 探すときに使っていない値でも測った表
    rows = [
        {"chosen": choice == finder.chosen, "formula": choice.formula,
         "size": choice.size,
         "error": table_error(choice.formula, tables[split], search.spread),
         "error_train": choice.error, "exact": search.is_exact(choice.error)}
        for choice in finder.choices
    ]
    note = finder.note()
    chosen = next(row for row in rows if row["chosen"])
    if chosen["error"] is None or not math.isfinite(chosen["error"]):
        note += (
            "評価に使った値には、見つけた式で計算できない行があります。学習用の"
            "値と範囲が違うかもしれません。"
        )
    name = composition.law
    save_evaluation(
        finder.experiment, "laws", rows, split,
        title=f"{name} の式の候補",
        epoch=len(finder.history.records), better={"error": "lower"},
        description=f"{search.tried:,} 個の式を試し、長さごとに一番良かった "
                    f"{name} の式を並べた表。{note}chosen は結果に使った式で"
                    f"す。誤差が {SAME} より小さい式どうしでは、短い方を選びま"
                    "す。size は長さ (列、数、四則、累乗、関数の数の合計) です。"
                    "error は、ずれの 2 乗の平均の平方根を、学習用の値の標準偏差"
                    "で割った誤差です。0 なら全ての行に合い、1 ならいつも平均を"
                    "答えるのと同じくらいずれています。計算できない行がある式で"
                    "は空にします。"
                    "error_train は、式を探すのに使った値での誤差です。exact は、"
                    "その値の全ての行に、計算の丸めの範囲で合ったかです。"
    )
    save_results(finder, loaders[split], split, after, before, RIVAL, note)
    inputs = ", ".join(finder.law.input_names)
    finder.logger.info(
        f"見つけた式: {name}({inputs}) = {finder.chosen.formula} (長さ "
        f"{finder.chosen.size})。{note}"
    )
