# 学ぶものの無い課題 (最短経路, 価値反復, 乱数で値段を出すなど) で, 書いた計算を
# そのまま行い, 結果を実験に残す部分. 実験に残すもの (進み具合, 記録, 評価, 見本)
# は, 学習する場合と同じ形にする. 1 エポックが, 1 回の計算にあたる
import math
from typing import (
    TYPE_CHECKING, Any, Container, Iterable, Mapping, Optional
)

import torch

from ml_found.compose.composer import Composer, totals_of
from ml_found.compose.definition import (
    Composition, Remake, joint_of, normal_keys, whole_loaders
)
from ml_found.compose.results import (
    noted, save_measures, save_paths, save_uses
)
from ml_found.experiment.results import save_evaluation

if TYPE_CHECKING:
    from ml_found.experiment import Experiment

# 乱数を使う計算で, 乱数を変えて計算する回数
ROUNDS = 5


class Calculator(Composer):
    def __init__(self, *args: Any, **kwargs: Any):
        # 親クラスのコンストラクタを呼び出す
        super(Calculator, self).__init__(*args, **kwargs)

        # 測る式の値の入れ物を用意 (計算の後に決まる)
        self.found: dict = {}

    def get_monitor(self, has_valid: bool) -> str:
        """
        実験の一覧に出す値の名前を決める関数

        Parameters
        ----------
        has_valid: bool
            検証用のデータがあるかどうか (使わない)

        Returns
        ----------
        monitor: str
            始めの測る式の値の名前 (測る式が無ければ valid/loss)
        """
        monitor = f"valid/{next(iter(self.composition.measures), 'loss')}"

        return monitor

    def get_monitor_value(self, record: dict, monitor: str) -> float:
        """
        一覧に出す値を返す関数

        Parameters
        ----------
        record: dict
            計算した値の記録
        monitor: str
            値の名前

        Returns
        ----------
        value: float
            値 (数にならなかったか, 測る式が無ければ NaN)
        """
        value = record.get(monitor, math.nan)

        return value

    def run_valid_epoch(
        self, loader: Iterable, phase: str = "valid"
    ) -> dict[str, float]:
        """
        書いた計算を行い, 測る式の値を記録にする関数

        Parameters
        ----------
        loader: Iterable
            点とデータを 1 回で渡すもの
        phase: str = "valid"
            記録の名前の始めに付ける言葉

        Returns
        ----------
        record: dict[str, float]
            測る式の名前から値. 小さくする式は無いので, loss は記録しない
        """
        self.found = totals_of(self.composition, self.model, loader, "test",
                               self.device)
        record = {f"{phase}/{name}": value
                  for name, value in self.found["values"].items()}

        return record


def calculate_composition(
    definition: Mapping, experiment: "Experiment",
    tensors: Optional[Mapping[str, Mapping]] = None,
    given: Optional[Mapping] = None, remake: Optional[Remake] = None,
    row_names: Optional[Mapping[str, Mapping]] = None,
    sample_rates: Optional[Mapping[str, int]] = None
) -> Calculator:
    """
    書いた計算を 1 回行い, 結果を実験に残す関数

    Parameters
    ----------
    definition: Mapping
        config の compose (小さくする式, 満たす式, 求める値, モデルの無いもの)
    experiment: Experiment
        start_experiment で始めた実験
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前から, 名前を付けたデータ. test (無ければ valid, train) だけを
        使う
    given: Optional[Mapping] = None
        件に依らず毎回渡すデータ. 全ての行を使う計算では, こちらに渡す
    remake: Optional[Remake] = None
        式の計算の前に値を作り替える関数
    row_names: Optional[Mapping[str, Mapping]] = None
        使う値の表に並べる, 行の名前 (train_composition と同じ形)
    sample_rates: Optional[Mapping[str, int]] = None
        音のデータの名前から, サンプリング周波数 (train_composition と同じ形)

    Returns
    ----------
    calculator: Calculator
        計算を終えた Calculator
    """
    # 1 回計算するだけなので, 学習の長さやベストの選び方の設定は使わない
    settled = {"epochs": 1, "select_best": False, "monitor_tiebreak": None,
               "early_stopping": {"use": False}, "ema": {"decay": None}}

    # 結果はどの分割で計算してもテストの名前で残すので, 行の名前もそろえる
    composition = Composition(definition, given, remake)
    composition.row_names = row_names or {}
    composition.sample_rates = normal_keys(sample_rates)
    if tensors:
        composition.row_names = {
            "test": composition.row_names.get(chosen_split(tensors)) or {}
        }
    calculator = Calculator(composition, joint_of(composition, None, 0),
                            experiment, settled=settled)
    loader = chosen_loader(composition, tensors)
    calculator.fit(loader, loader)

    values = [calculator.found["values"]]
    if composition.drawn:
        for draw in range(1, ROUNDS):
            other = Composition(definition, given, remake, draw)
            values.append(totals_of(
                other, calculator.model, chosen_loader(other, tensors), "test",
                calculator.device
            )["values"])
    save_calculation(calculator, loader, values)

    return calculator


def chosen_loader(
    composition: Composition, tensors: Optional[Mapping[str, Mapping]]
) -> Iterable:
    """
    計算に使う, 点とデータを 1 回で渡すものを選ぶ関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    loader: Iterable
        test, valid, train のうち始めにあるもの
    """
    loaders = whole_loaders(composition, tensors)
    loader = loaders[chosen_split(loaders)]

    return loader


def chosen_split(splits: Container[str]) -> str:
    """
    計算に使う分割の名前を返す関数

    Parameters
    ----------
    splits: Container[str]
        ある分割の名前

    Returns
    ----------
    split: str
        test, valid, train のうち始めにあるもの
    """
    split = next(split for split in ("test", "valid", "train")
                 if split in splits)

    return split


def save_calculation(
    calculator: Calculator, loader: Iterable, values: list[Mapping]
) -> None:
    """
    計算した値と, 学習の後に使う値を実験に書く関数

    Parameters
    ----------
    calculator: Calculator
        計算を終えた Calculator
    loader: Iterable
        点とデータを 1 回で渡すもの
    values: list[Mapping]
        計算した回ごとの, 測る式の名前から値. 使う値と見本は, 始めの回のもの

    Returns
    ----------
    None
    """
    composition, experiment = calculator.composition, calculator.experiment
    first = values[0]
    lost = [name for name, value in first.items() if not math.isfinite(value)]
    note = "学ぶものが無いので、書いた計算を 1 回だけ行いました。"
    if lost:
        note += (
            f"「{'」「'.join(lost)}」は、NaN か無限大になりました。0 で割る所"
            "や、log と sqrt に 0 以下の値が入る所が無いかを確認してください。"
        )
    rows = calculated_rows(composition, values)
    drawn = [row for row in rows if row.get("lowest") != row.get("highest")]
    text = "書いた式と、計算した値 (図や表にする値は、見本に残します)"
    if len(values) > 1:
        note = note.replace(" 1 回だけ行いました。", (
            f"行いました。乱数を使うので、乱数を変えて {len(values)} 回計算し、"
            "結果には 1 回目を使っています。"
        )) + "".join(
            f"{row['name']}は {row['lowest']:.4g} から {row['highest']:.4g} "
            "でした。" for row in drawn
        )
        text += (
            "。value は 1 回目の値、lowest と highest は最も小さい値と大きい値、"
            "mean は平均、count は計算した回数"
        )
    save_evaluation(experiment, "calculated", rows, "test", epoch=1,
                    title="計算した式", description=noted(text, note))
    if composition.measures:
        save_measures(composition, experiment, "test", first, 1, note)
    with torch.no_grad():
        save_paths(composition, calculator, next(iter(loader)), "test")
    save_uses(composition, calculator, loader, "test", 1, note)
    for name, value in first.items():
        calculator.logger.info(f"{name}: {value:.6g}")


def calculated_rows(
    composition: Composition, values: list[Mapping]
) -> list[dict]:
    """
    書いた式と計算した値を, 評価の表の行にする関数

    Parameters
    ----------
    composition: Composition
        並べた行
    values: list[Mapping]
        計算した回ごとの, 測る式の名前から値

    Returns
    ----------
    rows: list[dict]
        測る式と使う値の名前, 式, 種類, 値 (図や表にする使う値では None). 2 回以
        上計算したときは, 最も小さい値, 最も大きい値, 平均 (数にならない回があ
        った式では None) と, 計算した回数も
    """
    rows = [{"name": name, "formula": formula.text, "kind": "確認に使う値",
             "value": values[0][name]}
            for name, formula in composition.measures.items()]
    rows += [{"name": name, "formula": use.get("written", use["formula"]),
              "kind": "学習の後に使う値", "value": None}
             for name, use in composition.settings["uses"].items()]
    if len(values) < 2:
        return rows
    for row in rows:
        found = [each[row["name"]] for each in values if row["name"] in each]
        fine = bool(found) and all(map(math.isfinite, found))
        row.update(
            lowest=min(found) if fine else None,
            highest=max(found) if fine else None,
            mean=sum(found) / len(found) if fine else None,
            count=len(found) if fine else None
        )

    return rows
