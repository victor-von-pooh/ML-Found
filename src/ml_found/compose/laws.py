# 求める式 (models の行に formula と書いた, 形ごと探す式) の部分. 書き方の確認,
# 式が受け取る値と取るべき値の表, 見つけた式を持つ部分を受け持つ. 探す手順は
# finder.py
import ast
import math
import operator
from typing import TYPE_CHECKING, Any, Iterable, Mapping, NamedTuple, Optional

import torch
from torch import nn

from ml_found.compose.plan import is_rounded, is_written
from ml_found.search.formulas import MAX_SIZE, FormulaSearch
from ml_found.search.trees import FUNCTIONS
from ml_modelcontrol.formula.compute import (
    Formula, aligned, compute, shape_text, tensor_of
)
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# models の行の formula に書ける項目 (四則のほかに使う関数, 式の長さの上限, 試
# す式の数) と, 同じ行に書ける項目
LAW_KEYS = ("functions", "size", "budget")
ROW_KEYS = ("formula", "inputs")

# 求める式と一緒には使えない compose の項目と, 使えない理由
UNUSABLE = {
    "unknowns": "求める値は、式と同時には決められません。値が分かっているなら "
                "constants に書いてください",
    "sequences": "求める式は、数を 1 つずつ受け取ります。文章の並びは渡せません",
    "search": "探す回数は、formula: {budget: 100000} のように、求める式の行に書"
              "いてください",
    "best": "いつも、探した中で最も良い式を使うので、消してください",
    "starts": "探す間に、いつも多くの式を比べているので、消してください"
}


class Table(NamedTuple):
    # 求める式が受け取る値 (名前から 1 列の値) と, 式が取るべき値
    columns: dict[str, torch.Tensor]
    target: torch.Tensor


class Law(nn.Module):
    # 求める式の今の形. 学習で動かす重みは無く, 式の文をチェックポイントに残す.
    # 決まるまでは, いつも 1 を答える式にする
    def __init__(self, names: Iterable[str], text: str = "1"):
        # 親クラスのコンストラクタを呼び出す
        super(Law, self).__init__()

        # 受け取る値の名前 (式から渡した順に対応する) と, 式を保存
        self.input_names = tuple(names)
        self.hold(text)

    def hold(self, text: str) -> None:
        """
        式を入れ替える関数

        Parameters
        ----------
        text: str
            式の文

        Returns
        ----------
        None
        """
        self.formula = Formula(text, mixed=True)

    def get_extra_state(self) -> dict:
        """
        チェックポイントに残す状態を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            式の文
        """
        state = {"formula": self.formula.text}

        return state

    def set_extra_state(self, state: Mapping) -> None:
        """
        チェックポイントに残した状態を戻す関数

        Parameters
        ----------
        state: Mapping
            式の文

        Returns
        ----------
        None
        """
        self.hold(state["formula"])

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """
        今の式の値を計算する関数

        Parameters
        ----------
        inputs: torch.Tensor
            受け取る値 (名前を付けて渡す)

        Returns
        ----------
        value: torch.Tensor
            位置ごとの式の値. 受け取る値を互いに広げた形
        """
        # 平方根などは整数のままでは計算できないので, 小数に変換
        inputs = {
            name: value if value.is_floating_point() or value.is_complex()
            else value.to(torch.get_default_dtype())
            for name, value in inputs.items()
        }
        sample = torch.broadcast_tensors(*inputs.values())[0]
        value = tensor_of(compute(self.formula.tree, Scope(inputs)))
        value = value.to(sample.device).expand(sample.shape)

        return value


class Recorder(nn.Module):
    # 求める式の代わりに置き, 渡された値を残す部分. 値の代わりに行の番号を返す
    # ので, 番号を右辺と並べれば, 右辺のどの値がどの行に対応するかが分かる
    def __init__(self, names: Iterable[str]):
        # 親クラスのコンストラクタを呼び出す
        super(Recorder, self).__init__()

        # 受け取る値の名前と, 渡された値の入れ物を用意
        self.input_names = tuple(names)
        self.inputs: dict[str, torch.Tensor] = {}

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """
        渡された値を残し, 行の番号を返す関数

        Parameters
        ----------
        inputs: torch.Tensor
            受け取る値

        Returns
        ----------
        rows: torch.Tensor
            0 から数えた番号. 受け取る値を互いに広げた形
        """
        spread = torch.broadcast_tensors(*inputs.values())
        self.inputs = {
            name: value.detach() if value.is_floating_point()
            or value.is_complex() else value.double()
            for name, value in zip(inputs, spread)
        }
        sample = spread[0]
        rows = torch.arange(
            sample.numel(), dtype=torch.float64, device=sample.device
        ).reshape(sample.shape)

        return rows


def law_names(models: Optional[Mapping[str, Optional[Mapping]]]) -> list[str]:
    """
    求める式の名前を集める関数

    Parameters
    ----------
    models: Optional[Mapping[str, Optional[Mapping]]]
        config の compose の models

    Returns
    ----------
    names: list[str]
        formula を書いた行の名前
    """
    names = [name for name, item in (models or {}).items()
             if is_written((item or {}).get("formula"))]

    return names


def law_errors(definition: Mapping) -> list[str]:
    """
    求める式の行の書き間違いと, 一緒に使えないものを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    models = {name: item or {} for name, item
              in (definition.get("models") or {}).items()}
    names = law_names(models)
    if len(names) > 1:
        return [
            f"求める式は 1 つだけにしてください (今は {'、'.join(names)})。分か"
            "っている式は values に書けます。"
        ]
    name, item = names[0], models[names[0]]

    # 行の中身
    errors = law_option_errors(name, item["formula"])
    inputs = item.get("inputs")
    if not isinstance(inputs, (list, tuple)) or not inputs:
        errors.append(
            f"求める式 {name} の inputs に、式が受け取る値の名前を [x, z] のよ"
            "うに並べて書いてください。見つけた式は、この名前で書きます。"
        )
    extra = [key for key in item if key not in ROW_KEYS
             and is_written(item[key])]
    if extra:
        errors.append(
            f"求める式 {name} の行に、{'、'.join(extra)} は書けません。書けるの"
            f"は {'、'.join(ROW_KEYS)} です。"
        )

    # 一緒に使えないもの
    learned = [key for key, row in models.items()
               if key != name and not row.get("frozen")]
    if learned:
        errors.append(
            f"求める式 {name} と、学習するモデル ({'、'.join(learned)}) は一緒"
            "には使えません。モデルを先に別の実験で学習し、行に frozen: true を"
            "書いて渡してください。"
        )
    used = [key for key in UNUSABLE if definition.get(key) and not (
        key == "starts" and definition[key] == 1
    )]
    errors += [f"求める式 {name} がある課題では、{key} を使えません。"
               f"{UNUSABLE[key]}。" for key in used]
    errors += [
        f"「{term}」の moves は、求める式 {name} がある課題では使えません。消し"
        "てください。" for term, row in (definition.get("terms") or {}).items()
        if row.get("moves") is not None
    ]

    return errors


def law_option_errors(name: str, settings: Any) -> list[str]:
    """
    求める式の探し方の, 書き間違いを返す関数

    Parameters
    ----------
    name: str
        求める式の名前
    settings: Any
        行の formula に書いたもの

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if settings is True:
        return []
    if not isinstance(settings, Mapping) or set(settings) - set(LAW_KEYS):
        return [
            f"求める式 {name} の formula には、true か、{'、'.join(LAW_KEYS)} "
            "を項目の名前と一緒に書いてください。"
        ]
    errors, functions = [], settings.get("functions")
    if functions is not None and not (
        isinstance(functions, (list, tuple))
        and all(item in FUNCTIONS for item in functions)
    ):
        errors.append(
            f"求める式 {name} の functions には、四則のほかに使う関数の名前を"
            f"並べて書いてください ({functions})。書けるのは "
            f"{'、'.join(FUNCTIONS)} です。"
        )
    for key, label, most in (("size", "式の長さの上限", MAX_SIZE),
                             ("budget", "試す式の数", None)):
        count = settings.get(key)
        if count is not None and not (
            type(count) is int and 1 <= count <= (most or count)
        ):
            limit = "1 以上の整数" if most is None else (
                f"1 から {most} までの整数"
            )
            errors.append(f"求める式 {name} の {key} ({label}) には、{limit}を"
                          f"書いてください ({count})。")

    return errors


def law_side(composition: "Composition") -> Optional[int]:
    """
    「f(…) = 値」の形の式の, 求める式を呼んでいる側を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (求める式が 1 つある)

    Returns
    ----------
    side: Optional[int]
        左なら 0, 右なら 1. この形の式が 1 つだけでなければ None
    """
    terms, name = list(composition.terms.values()), composition.law
    if len(terms) != 1 or terms[0].formula.relation != "==":
        return None
    tree = terms[0].formula.tree
    sides = [followed(part, composition.book.rows)
             for part in (tree.left, tree.comparators[0])]
    for index, side in enumerate(sides):
        called = isinstance(side, ast.Call) and side.func.id == name
        inner = side.args if called else []
        if (called or isinstance(side, ast.Name) and side.id == name) and (
            not any(name in composition.reached(part)
                    for part in (*inner, sides[1 - index]))
        ):
            return index

    return None


def followed(tree: ast.expr, rows: Mapping[str, ast.expr]) -> ast.expr:
    """
    途中の量の名前だけを書いた式を, その量の式に置き換える関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    rows: Mapping[str, ast.expr]
        途中の量の名前から式

    Returns
    ----------
    tree: ast.expr
        途中の量の名前だけではない式
    """
    while isinstance(tree, ast.Name) and tree.id in rows:
        tree = rows[tree.id]

    return tree


def form_errors(composition: "Composition") -> list[str]:
    """
    求める式を探せる形の式を書いていないときの文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (求める式が 1 つある)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if law_side(composition) is not None:
        return []
    name = composition.law
    inputs = ", ".join(composition.settings["models"][name]["inputs"])
    texts = "、".join(f"「{term.formula.text}」"
                     for term in composition.terms.values())
    errors = [
        f"求める式 {name} を探すには、「{name}({inputs}) = 値」の形の式を 1 つ"
        f"だけ書いてください (今の式: {texts})。片方は {name}(…) だけにし、もう"
        f"片方では {name} を使わないでください。"
    ]

    return errors


def table_of(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any]
) -> Table:
    """
    求める式が受け取る値と, 取るべき値の表を作る関数

    「f(…) = 値」の形の式では, 右辺の値がそのまま, 取るべき値になる

    Parameters
    ----------
    composition: Composition
        並べた行 (form_errors が空のもの)
    joint: Joint
        求める式と, 固定したモデル
    batch: Mapping[str, Any]
        引いた点とデータ

    Returns
    ----------
    table: Table
        右辺の値と同じ数の行がある表

    Raises
    ----------
    FormulaError
        表を作れない場合 (複素数の値, 右辺より数の多い値)
    """
    side, term = law_side(composition), next(iter(composition.terms))
    formula = composition.terms[term].formula
    recorder = Recorder(composition.settings["models"][composition.law][
        "inputs"
    ])

    # 乱数を引く式でも合計を計算するときと同じ値になるように, 左から順に計算
    with torch.set_grad_enabled(composition.sloped):
        generator = composition.generator("train")
        scope = composition.scope(joint, composition.prepared(
            joint, batch, generator
        ), generator)
        scope.networks[composition.law] = recorder
        sides = [tensor_of(compute(part, scope)).detach()
                 for part in (formula.tree.left, formula.tree.comparators[0])]
    rows, target = sides[side], sides[1 - side]
    inputs = recorder.inputs
    if any(value.is_complex() for value in (target, *inputs.values())):
        raise FormulaError(
            f"「{term}」の式に複素数の値があります。求める式は実数だけを扱うの"
            "で、real(…) か imag(…) で実数にしてください。"
        )
    if rows.numel() > target.numel() > 1:
        raise FormulaError(
            f"「{term}」の式で、求める式に渡す値の形 ({shape_text(rows)}) が、"
            f"取るべき値の形 ({shape_text(target)}) より大きいです。求める式は"
            "数を 1 つずつ受け取ります。v[:, 0] や s[-1] のように、取るべき値と"
            "同じ数になるように選んで渡してください。"
        )

    # 番号から行を選んで, 広げて比べる値の数だけ行を並べる
    index = aligned(operator.add, rows, torch.zeros_like(target))
    target = aligned(operator.add, torch.zeros_like(rows), target).reshape(-1)
    index = index.reshape(-1).long()
    table = Table({name: value.reshape(-1)[index]
                   for name, value in inputs.items()}, target)

    # 単精度に丸めた値から計算した表は, 丸めの分のずれを許すように単精度に戻す
    known = composition.rounded | {name for name, value in batch.items()
                                   if is_rounded(value)}
    if composition.names_in(formula) & known:
        table = Table({name: value.float() for name, value
                       in table.columns.items()}, target.float())

    return table


def search_of(
    composition: "Composition", table: Table, seed: int
) -> FormulaSearch:
    """
    求める式の行に書いた設定で, 式を探す部品を作る関数

    Parameters
    ----------
    composition: Composition
        並べた行
    table: Table
        求める式が受け取る値と, 取るべき値
    seed: int
        乱数の種

    Returns
    ----------
    search: FormulaSearch
        式を探す部品

    Raises
    ----------
    ValueError
        表か設定で式を探せない場合
    """
    name = composition.law
    settings = composition.settings["models"][name]["formula"]
    chosen = {} if settings is True else {
        key: value for key, value in settings.items() if value is not None
    }
    try:
        search = FormulaSearch(table.columns, table.target, seed=seed,
                               **chosen)
    except ValueError as error:
        raise ValueError(f"求める式 {name}: {error}") from error

    return search


def table_error(text: str, table: Table, spread: float) -> Optional[float]:
    """
    式の値と, 取るべき値との誤差を測る関数

    Parameters
    ----------
    text: str
        式の文
    table: Table
        求める式が受け取る値と, 取るべき値
    spread: float
        ずれを割る値. 分割ごとの誤差を比べられて, 1 行だけの分割でも測れるよ
        うに, いつも学習用の取るべき値の標準偏差を渡す

    Returns
    ----------
    error: Optional[float]
        ずれの 2 乗の平均の平方根を spread で割った値. 計算できない行があれば
        None
    """
    columns = {name: value.double() for name, value in table.columns.items()}
    target = table.target.double()
    gap = Law(columns, text)(**columns) - target
    error = float((gap ** 2).mean().sqrt()) / spread
    error = error if math.isfinite(error) else None

    return error


def percent_text(share: float) -> str:
    """
    割合を, 指数の書き方にならない百分率の文にする関数

    Parameters
    ----------
    share: float
        割合 (0 以上)

    Returns
    ----------
    text: str
        上から 2 桁までの百分率 (100% 以上なら整数). 例: 0.0011%, 2%, 250%
    """
    percent = 100 * share
    digits = 1 - math.floor(math.log10(percent)) if percent else 0
    text = f"{percent:,.{max(digits, 0)}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text

    return f"{text}%"
