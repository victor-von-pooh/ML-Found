# 勾配で少しずつ動かさずに, 試しながら探す求める値. 順番, 番号, するかしない
# か, 整数と, search と書いた課題の連続の値がこれに当たる. ここでは書き方の
# 確認と, 見つけた値を持つ部分を受け持つ. 探す手順は searcher.py
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional

import numpy as np
import torch

from ml_found.compose.checks import count_texts
from ml_found.compose.parts import Batches, Points, Unknowns, shape_of
from ml_found.search.variables import (
    KIND_NAMES, check_variables, random_batch, to_values
)
from ml_modelcontrol.formula.scope import RowError
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 求める値に書ける種類. order と choice は並べる数と番号の数, 他は true と書く
KINDS = ("order", "choice", "binary", "integer")

# search に書ける項目と, 選べる探し方
SEARCH_KEYS = ("budget", "method")
SEARCH_METHODS = ("auto", "annealing", "cma_es")

# 定義の確認で, 無作為に作って計算する組の数
TRIALS = 20


@contextmanager
def double_numbers(needed: bool = True) -> Iterator[None]:
    """
    作る数の型を, 使う間だけ倍精度 (float64) にする関数

    試しながら探す課題では, 条件を守ったかをぴったり判定する. 単精度の丸めを
    許すと, 大きい数の条件で, 1 や 2 の違いを見逃す

    Parameters
    ----------
    needed: bool = True
        False なら何も変えない

    Returns
    ----------
    context: Iterator[None]
        with で使う文脈
    """
    kind = torch.get_default_dtype()
    if needed:
        torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(kind)


def is_single(value: Any) -> bool:
    """
    倍精度より粗い型の, 小数か複素数の値かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    single: bool
        float32 などの tensor なら True
    """
    single = isinstance(value, torch.Tensor) and (
        value.is_floating_point() or value.is_complex()
    ) and value.dtype not in (torch.float64, torch.complex128)

    return single


def is_rounded(value: Any) -> bool:
    """
    単精度に丸めた跡のある値かを返す関数

    丸めた値で条件を判定するときは, 守れたとみなす幅を広げる. 個数や金額の
    ように, 単精度でもずれずに表せる整数だけの値は当てはまらない

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    rounded: bool
        ずれている場合があれば True
    """
    if not is_single(value):
        return False
    if value.is_complex():
        return True
    whole = 2 / torch.finfo(value.dtype).eps
    exact = (value == value.round()) & (value.abs() <= whole)
    rounded = not bool(exact.all())

    return rounded


def doubled(values: Mapping[str, Any]) -> dict:
    """
    小数と複素数の値を, 倍精度にする関数

    Parameters
    ----------
    values: Mapping[str, Any]
        名前から値

    Returns
    ----------
    precise: dict
        名前から, 倍精度の値 (整数と数はそのまま)
    """
    precise = {
        name: value if not is_single(value) else value.to(
            torch.complex128 if value.is_complex() else torch.float64
        ) for name, value in values.items()
    }

    return precise


def is_written(value: Any) -> bool:
    """
    項目に値が書いてあるかを返す関数

    Parameters
    ----------
    value: Any
        項目の値

    Returns
    ----------
    written: bool
        無いか false なら False (0 は書き間違いとして伝えるので True)
    """
    written = value is not None and value is not False

    return written


def kind_of(item: Mapping) -> str:
    """
    求める値の種類を返す関数

    Parameters
    ----------
    item: Mapping
        求める値の設定

    Returns
    ----------
    kind: str
        KINDS のどれか. 書いていなければ real (連続の値)
    """
    kind = next((name for name in KINDS if is_written(item.get(name))),
                "real")

    return kind


def wants_search(definition: Mapping) -> bool:
    """
    勾配を使わずに, 試しながら探す課題かを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    wants: bool
        search を書いたか, 連続の値でない求める値が 1 つでもあれば True
    """
    wants = is_written(definition.get("search")) or any(
        kind_of(item) != "real"
        for item in (definition.get("unknowns") or {}).values()
    )

    return wants


def search_options(definition: Mapping) -> dict:
    """
    search に書いた項目を返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    options: dict
        budget と method (true とだけ書いたか, 書いていなければ空)
    """
    options = definition.get("search")
    options = dict(options) if isinstance(options, Mapping) else {}

    return options


def search_settings(unknowns: Mapping[str, Mapping]) -> dict:
    """
    求める値の設定を, 探す部品 (Search) の書き方に直す関数

    連続の値は, 勾配で学習する場合と同じく, 範囲を -1 から 1 に直した値を
    探す. 複素数は, 実部と虚部の 2 つの値にする

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        名前から設定

    Returns
    ----------
    settings: dict
        名前から, kind と shape などの辞書
    """
    settings = {}
    for name, item in unknowns.items():
        kind = kind_of(item)
        # order の形は並べ替えの本数だけ. 他は, 書かなければ 1 個の並び
        shape = list(item.get("shape") or []) if kind == "order" else (
            shape_of(item)
        )
        if kind in ("order", "choice"):
            extra = {"size": item[kind]}
        elif kind == "integer":
            extra = {"low": item.get("low"), "high": item.get("high")}
        elif kind == "binary":
            extra = {}
        else:
            extra = {"low": -1.0, "high": 1.0}
            shape += [2] if item.get("complex") else []
        settings[name] = {"kind": kind, "shape": shape, **extra}

    return settings


class Plan(Unknowns):
    # 試しながら探した値を持つ部分. 勾配で動かす変数は無く, チェックポイント
    # に残るように, これまでで最も良い値をバッファで持つ
    def __init__(self, settings: Mapping[str, Mapping], seed: int = 0):
        # 親クラスのコンストラクタを呼び出す (勾配で動かす変数は無し)
        super(Plan, self).__init__({}, seed)

        # 求める値ごとの設定と, 探す部品に渡す書き方を保存
        self.settings = {name: dict(item) for name, item in settings.items()}
        self.searched = search_settings(self.settings)

        # 探し始める前の値として, 無作為に選んだ 1 組をバッファに保存
        for name, value in self.samples(seed, 1)[0].items():
            self.register_buffer(f"found_{name}", value)

    def samples(self, seed: int, count: int) -> list[dict]:
        """
        無作為に選んだ組を作る関数

        Parameters
        ----------
        seed: int
            乱数の種
        count: int
            作る組の数

        Returns
        ----------
        samples: list[dict]
            組ごとの, 名前から値 (探す部品が渡す値と同じ形)
        """
        variables = check_variables(self.searched)
        values = to_values(variables, random_batch(
            variables, np.random.default_rng(seed), count
        ))
        samples = [{name: value[index] for name, value in values.items()}
                   for index in range(count)]

        return samples

    def actual(self, scaled: Optional[Mapping] = None) -> dict:
        """
        探す部品が渡す値を, 式で使う値にする関数

        Parameters
        ----------
        scaled: Optional[Mapping] = None
            探す部品が渡す値 (None なら, バッファに持つ値)

        Returns
        ----------
        values: dict
            名前から, 式で使う値. order と choice は添字に使える整数
        """
        if scaled is None:
            scaled = {name: getattr(self, f"found_{name}")
                      for name in self.settings}

        # 連続の値だけを, 元の範囲に変換
        reals = {
            name: torch.complex(value[..., 0], value[..., 1])
            if self.settings[name].get("complex") else value
            for name, value in scaled.items()
            if self.searched[name]["kind"] == "real"
        }
        values = {**scaled, **super(Plan, self).actual(reals)}

        return values

    def hold(self, values: Mapping[str, torch.Tensor]) -> None:
        """
        見つけた値を, バッファに写す関数

        Parameters
        ----------
        values: Mapping[str, torch.Tensor]
            探す部品が渡す値

        Returns
        ----------
        None
        """
        for name, value in values.items():
            getattr(self, f"found_{name}").copy_(value)

    def settle(self) -> None:
        """
        範囲の外に出た値を戻す関数 (探す値は範囲の外に出ないので, 何もしない)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        pass


def searched_batch(
    composition: "Composition", tensors: Optional[Mapping[str, Mapping]]
) -> dict:
    """
    全ての組を同じ条件で比べるために, 毎回渡す値を作る関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    batch: dict
        学習用のデータの全ての件と, 範囲から 1 回だけ引いた点
    """
    points = Points(
        composition.places, int(composition.settings["points"]), 1, "search"
    )
    batch = next(iter(points))
    train = (tensors or {}).get("train")
    if train:
        count = len(next(iter(train.values())))
        batch = {**Batches(train, count, False).samples()[0], **batch}

    return batch


def search_errors(definition: Mapping) -> list[str]:
    """
    試しながら探す課題の, 書き方の間違いと, 一緒に使えないものを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    unknowns = definition.get("unknowns") or {}
    searching = wants_search(definition)
    errors = []
    for name, item in unknowns.items():
        errors.extend(kind_errors(name, item, searching))
    if not searching:
        return errors

    # 一緒に使えないもの
    if definition.get("models"):
        errors.append(
            "モデルの学習と、試しながら探す求める値 (order、choice、binary、"
            "integer、search) は、一緒には使えません。どちらかにしてください。"
        )
    if definition.get("best") is not None:
        errors.append(
            "best は、試しながら探す課題では使えません。いつも、探した中で最も"
            "良い解を使うので、消してください。"
        )
    if definition.get("starts") not in (None, 1):
        errors.append(
            "starts は、試しながら探す課題では使えません。探す間に、いつも多く"
            "の解を比べているので、消してください。"
        )
    for name, item in (definition.get("terms") or {}).items():
        if item.get("moves") is not None:
            errors.append(
                f"「{name}」の moves は、試しながら探す課題では使えません。全て"
                "の式の合計を小さくするので、消してください。"
            )
    errors.extend(option_errors(definition, all(
        kind_of(item) == "real" for item in unknowns.values()
    )))

    # 並べる数, 番号の数, 形, 範囲, 求める値の数の上限
    if not errors and unknowns:
        try:
            check_variables(search_settings(unknowns))
        except ValueError as error:
            errors.append(str(error))

    return errors


def kind_errors(name: str, item: Mapping, searching: bool) -> list[str]:
    """
    求める値の種類と, ほかの項目の食い違いを返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の設定
    searching: bool
        試しながら探す課題か

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    kinds = [kind for kind in KINDS if is_written(item.get(kind))]
    if len(kinds) > 1:
        return [f"「{name}」に {' と '.join(kinds)} が書いてあります。どれか "
                "1 つにしてください。"]

    # 連続の値. 探すときは範囲が必要で, 始めの値は使わない
    errors = []
    if not kinds:
        if searching and None in (item.get("low"), item.get("high")):
            errors.append(f"「{name}」を試しながら探すには、low と high に"
                          "範囲を書いてください。")
        if searching and item.get("start") is not None:
            errors.append(f"「{name}」の start は、試しながら探す課題では使え"
                          "ません。範囲の全体から探すので、消してください。")
        return errors

    # 種類の値と, その種類には書けない項目
    kind = kinds[0]
    value = item[kind]
    if kind in ("order", "choice"):
        if type(value) is not int or value < 2:
            errors.append(f"「{name}」の {kind} には、2 以上の整数を書いて"
                          f"ください ({value})。")
    elif value is not True:
        errors.append(f"「{name}」の {kind} には true を書いてください "
                      f"({value})。")
    usable = (kind, "shape", "each", "rows", "columns", "names",
              *(("low", "high") if kind == "integer" else ()))
    extra = [key for key, given in item.items()
             if key not in usable and is_written(given)]
    if extra:
        errors.append(f"「{name}」は{KIND_NAMES[kind]}を求める値なので、"
                      f"{'、'.join(extra)} は書けません。")

    return errors


def option_errors(definition: Mapping, continuous: bool) -> list[str]:
    """
    search に書いた項目の間違いを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose
    continuous: bool
        求める値が全て連続の値か

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    given = definition.get("search")
    if is_written(given) and given is not True and (
        not isinstance(given, Mapping)
    ):
        return ["search には、true か、budget (試す回数) と method (探し方) を"
                f"書いてください ({given})。"]
    options = search_options(definition)
    errors = [
        f"search に {key} という項目はありません。使えるもの: "
        f"{'、'.join(SEARCH_KEYS)}。" for key in options
        if key not in SEARCH_KEYS
    ]
    budget = options.get("budget")
    if budget is not None and (type(budget) is not int or budget < 1):
        errors.append("search の budget には、試す回数を 1 以上の整数で書いて"
                      f"ください ({budget})。")
    method = options.get("method")
    if method is not None and method not in SEARCH_METHODS:
        errors.append(f"search の method は、{'、'.join(SEARCH_METHODS)} の"
                      f"どれかにしてください ({method})。")
    elif method == "cma_es" and not continuous:
        errors.append("search の method の cma_es で探せるのは、連続の値だけ"
                      "です。auto か annealing にしてください。")

    return errors


def sample_errors(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any],
    split: str = ""
) -> list[str]:
    """
    無作為に選んだ組で全ての式を計算し, 直す所を返す関数

    計算できない値になる組が混ざるのは, 探すときに避けるので構わない. どの組
    でも計算できない式だけを伝える

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    batch: Mapping[str, Any]
        毎回渡す値
    split: str = ""
        分割の名前 (学習では空)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    place, advice = count_texts(batch, split, bool(composition.places))
    unknowns = list(composition.settings["unknowns"])
    formulas = {name: term.formula for name, term in composition.terms.items()}
    errors = [
        f"「{name}」の式の値は、求める値 ({'、'.join(unknowns)}) を変えても"
        "変わらないので、小さくできません。"
        for name, formula in formulas.items()
        if not composition.names_in(formula) & set(unknowns)
    ]

    # 有限の値になった式から順に除き, 残った式を伝える. 途中の量は使う行の数
    # だけエラーになるので, 起きた行ごとに 1 回だけ伝える
    waiting, rows = {**formulas, **composition.measures}, set()
    for values in joint.unknowns.samples(0, TRIALS):
        if not waiting:
            break
        scope = composition.scope(
            joint, batch, composition.generator("train"), values
        )
        for name, formula in list(waiting.items()):
            try:
                if not torch.isfinite(formula.value(scope)):
                    continue
            except RowError as error:
                if error.row not in rows:
                    errors.append(
                        f"{error.row}{place}: {error.reason}{advice}"
                    )
                rows.add(error.row)
            except FormulaError as error:
                errors.append(f"「{name}」の式{place}: {error}{advice}")
            del waiting[name]
    errors += [
        f"「{name}」の式の値が、無作為に選んだ {TRIALS} 組のどれでも有限の数に"
        f"なりません{place}。0 で割る所や、log と sqrt に 0 以下の値が入る所、"
        "solve と lstsq の答えが 1 つに決まらない所、データの欠損が無いかを確"
        "認してください。" for name in waiting
    ]

    return errors
