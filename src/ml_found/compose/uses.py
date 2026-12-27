# 学習の後に使う値 (compose の uses に書いた式) を計算する部分. 使うときは 1 件
# だけを渡すこともあるので, ほかの件の値に依る式は学習の前に断る
import copy
from typing import TYPE_CHECKING, Any, Iterable, Mapping, NamedTuple

import torch

from ml_found.compose.book import Book
from ml_found.compose.checks import untouched
from ml_found.compose.pieces import check_single
from ml_found.compose.plan import double_numbers
from ml_found.formula import Formula, compute, tensor_of
from ml_found.formula_syntax import (
    DRAWS, FormulaError, formula_names, normal_name, parse_formula
)

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 雑音から作る式で使う, 作る件の数の名前. 例: G(normal(件数, 4))
COUNT = "件数"

# 学習の前に試す件の数
TRIED = 4

# 値が何から決まるか. データの件, 範囲の座標, 乱数, どれも使わない (決まって
# いる値と求めた値だけ)
DATA, PLACES, DRAWN, FIXED = "data", "places", "drawn", "fixed"

# 1 件だけを渡したときと値が変わる式を断る文 (使う値の名前の後に続ける)
COUPLED = (
    "ほかの{unit}の値も使って計算しているので、1 {unit}だけを渡すと答えが変わり"
    "ます。mean(x, dim=0) のように{unit}をまとめる計算を外してください。"
)
GATHERED = (
    "全ての{unit}をまとめた 1 つの値になります。1 {unit}ごとに値が決まる式にして"
    "ください。まとめた値を見たいときは、測る式に書いてください。"
)


class Shown(NamedTuple):
    # 計算した値. value は, 先頭の軸に件か点が並ぶ (FIXED だけは式のまま)
    title: str
    value: torch.Tensor


class Found(NamedTuple):
    # 使う値 1 つと, 並べて見せる値を計算した結果. sources は見出しから何で
    # 決まる値か, rows は渡した座標, axes は動かした座標 (名前と列)
    name: str
    text: str
    kind: str
    shown: list[Shown]
    sources: dict[str, str]
    rows: dict[str, torch.Tensor]
    axes: list[tuple[str, int]]


class Use:
    def __init__(self, item: Mapping, models: Iterable[str]):
        # 使う値の式と, 並べて見せる値の式を保存 (書いていなければ None)
        models = tuple(models)
        self.formula = read_formula(item["formula"], models)
        beside = item.get("beside")
        self.beside = None if beside is None else [
            read_formula(text, models) for text in beside
        ]


class Viewer:
    # 使う値を, 学習の式とは別に計算する部分
    def __init__(
        self, composition: "Composition", joint: "Joint",
        batch: Mapping[str, torch.Tensor], split: str
    ):
        # 使う値の式を保存
        settings = composition.settings
        self.uses = {name: Use(item, settings["models"])
                     for name, item in settings["uses"].items()}

        # 使う値の式だけに微分があることもあるので, 途中の量を読み直した写しで
        # 計算 (学習の計算は変えない)
        self.composition = copy.copy(composition)
        self.composition.book = Book(
            settings["models"], settings["values"], settings["loops"],
            [formula.tree for use in self.uses.values()
             for formula in (use.formula, *(use.beside or []))]
        )

        # モデルと求める値, データの件, 分割の名前を保存
        self.joint = joint
        self.data = {name: value for name, value in batch.items()
                     if name not in composition.places}
        self.split = split

    def taken(self) -> frozenset:
        """
        課題の式で使っている名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: frozenset
            データ, 座標, 決まっている値, 求める値, モデル, 途中の量の名前
        """
        composition = self.composition
        book = composition.book
        names = frozenset([
            *self.data, *composition.places, *composition.fixed,
            *composition.settings["unknowns"], *book.models, *book.outputs,
            *book.rows, *book.owners
        ])

        return names

    def kind(self, formula: Formula) -> str:
        """
        式の値が, 何から決まるかを返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        kind: str
            DATA, PLACES, DRAWN, FIXED のどれか

        Raises
        ----------
        FormulaError
            データと範囲の座標の両方を使う場合
        """
        used = self.composition.uses(formula)
        places = [name for name in self.composition.places if name in used]
        if places and used & self.data.keys():
            raise FormulaError(
                f"データと、範囲から引く座標 ({'、'.join(places)}) の両方を使う"
                "ので、見本を残せません。どちらか一方だけの式にしてください。"
            )
        kind = (
            DATA if used & self.data.keys() else PLACES if places
            else DRAWN if used & {*DRAWS} else FIXED
        )

        return kind

    def given(self, kind: str, count: int) -> dict[str, torch.Tensor]:
        """
        データの件を, 始めから何件か取り出す関数

        Parameters
        ----------
        kind: str
            値が何から決まるか
        count: int
            件の数

        Returns
        ----------
        rows: dict[str, torch.Tensor]
            名前から値 (データを使わなければ空)
        """
        rows = {name: value[:count] for name, value in self.data.items()
                } if kind == DATA else {}

        return rows

    def value(
        self, formula: Formula, rows: Mapping[str, torch.Tensor], count: int
    ) -> torch.Tensor:
        """
        渡した件か点で, 式の値を計算する関数

        Parameters
        ----------
        formula: Formula
            式
        rows: Mapping[str, torch.Tensor]
            データの件か座標
        count: int
            件の数

        Returns
        ----------
        value: torch.Tensor
            値 (呼ぶたびに同じ乱数を引く)
        """
        composition = self.composition
        with double_numbers(composition.searched), torch.set_grad_enabled(
            composition.sloped
        ):
            # 同じ名前を課題の中で使っていれば, その値を優先
            named = {
                name: value for name, value in {COUNT: count}.items()
                if name not in composition.fixed
                and name not in composition.settings["unknowns"]
            }
            scope = composition.scope(self.joint, {**named, **rows},
                                      composition.generator(self.split))
            value = compute(formula.tree, scope)
            check_single(formula.text, value)
            value = tensor_of(value).detach()

        return value

    def arranged(
        self, formula: Formula, kind: str, rows: Mapping[str, torch.Tensor],
        count: int, alone: bool = False
    ) -> torch.Tensor:
        """
        式の値を計算し, 件か点が並ぶ軸を先頭に動かす関数

        件の数を 1 つにして計算し, 長さが変わった軸に件が並ぶとみなす

        Parameters
        ----------
        formula: Formula
            式
        kind: str
            値が何から決まるか
        rows: Mapping[str, torch.Tensor]
            データの件か座標
        count: int
            件の数
        alone: bool = False
            1 件だけを渡したときと同じ値になるかも確かめるか

        Returns
        ----------
        value: torch.Tensor
            先頭の軸に件か点が並ぶ値 (FIXED なら式の値のまま)

        Raises
        ----------
        FormulaError
            件ごとに値が決まらない場合
        """
        value = self.value(formula, rows, count)
        if kind == FIXED:
            return value
        unit = "点" if kind == PLACES else "件"
        single = self.value(
            formula, {name: item[:1] for name, item in rows.items()}, 1
        )
        axes = [axis for axis, size in enumerate(value.shape)
                if axis < single.ndim and size != single.shape[axis]]
        if value.ndim and not axes and (count == 1 or kind == DRAWN):
            # 1 件しか無いときと, 作る数を式に書いたときは, 先頭の軸とみなす
            return value[:count]
        if value.shape == single.shape:
            raise FormulaError(GATHERED.format(unit=unit))
        if value.ndim != single.ndim or len(axes) != 1 or (
            value.shape[axes[0]] != count
        ):
            raise FormulaError(COUPLED.format(unit=unit))
        value = value.movedim(axes[0], 0)

        # ほかの件を全て同じ件に替えても, 値が変わらないかを確認 (件の数は
        # 変えないので, 引く乱数は同じになる)
        for index in (0, count - 1) if alone and rows else ():
            same = {name: item[[index] * count] for name, item in rows.items()}
            other = self.value(formula, same, count).movedim(axes[0], 0)
            if not is_same(value[index], other[index]):
                raise FormulaError(COUPLED.format(unit=unit))

        return value

    def found(self, name: str, count: int, alone: bool = False) -> Found:
        """
        使う値 1 つと, 並べて見せる値を計算する関数

        Parameters
        ----------
        name: str
            使う値の名前
        count: int
            件の数か, 座標の軸 1 つの点の数
        alone: bool = False
            1 件だけを渡したときと同じ値になるかも確かめるか

        Returns
        ----------
        found: Found
            計算した結果

        Raises
        ----------
        FormulaError
            計算できない場合と, 件ごとに値が決まらない場合
        """
        use = self.uses[name]
        kind = self.kind(use.formula)
        rows, axes = self.given(kind, count), []
        if kind == PLACES:
            rows, axes = self.grid(self.moving(use.formula), count)
        size = len(next(iter(rows.values()))) if rows else count
        value = self.arranged(use.formula, kind, rows, size, alone)

        # 並べて見せる値. 書いていなければ, 式に渡したデータのうち同じ形のもの
        shown, sources = [], {name: kind}
        chosen = self.passed(use.formula) if use.beside is None else use.beside
        for formula in chosen:
            title = formula.text
            try:
                source = self.kind(formula)
                if source == FIXED:
                    # 名前の書き間違いなら, ここで無い名前を伝える
                    self.value(formula, {}, 1)
                if not is_paired(kind, source) or title == name:
                    raise FormulaError(
                        f"「{name}」と件や点がそろわないので、並べられません。"
                    )
                part = self.arranged(
                    formula, source,
                    rows if source == kind else self.given(source, count),
                    size if source == kind else min(
                        count, len(next(iter(self.data.values()), []))
                    )
                )
            except FormulaError as error:
                if use.beside is None:
                    continue
                raise FormulaError(f"beside の「{title}」: {error}") from error
            if use.beside is None and part.shape[1:] != value.shape[1:]:
                continue
            shown.append(Shown(title, part))
            sources[title] = source
        shown.append(Shown(name, value))
        found = Found(name, use.formula.text, kind, shown, sources, rows, axes)

        return found

    def passed(self, formula: Formula) -> list[Formula]:
        """
        式に直に書いた名前のうち, データから決まる値を返す関数

        Parameters
        ----------
        formula: Formula
            使う値の式

        Returns
        ----------
        passed: list[Formula]
            名前だけの式 (式が名前 1 つだけなら空)
        """
        book = self.composition.book
        names = [name for name in formula_names(formula.tree)
                 if name != formula.text and name not in book.models
                 and name not in book.outputs]
        passed = [item for item in map(Formula, names)
                  if self.composition.uses(item) & self.data.keys()]

        return passed

    def moving(self, formula: Formula) -> list[tuple[str, int]]:
        """
        動かすと式の値が変わる座標を返す関数

        at(u, x=0) のように場所を決めた座標は, 動かしても値が変わらない

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        moving: list[tuple[str, int]]
            座標の名前と列の番号 (どれを動かしても変わらなければ, 式が使う
            全ての座標)
        """
        used = self.composition.uses(formula)
        axes = [(name, column)
                for name, item in self.composition.places.items()
                if name in used for column in range(item["size"])]
        moving = []
        for axis in axes:
            rows, _ = self.grid([axis], TRIED)
            value = self.value(formula, rows, TRIED)
            if value.ndim == 0 or not is_same(value, value[:1]):
                moving.append(axis)
        moving = moving or axes

        return moving

    def grid(
        self, moving: Iterable[tuple[str, int]], count: int
    ) -> tuple[dict, list]:
        """
        使う値が受け取る座標の格子を作る関数

        動かす座標は 2 つまでで, ほかは範囲の真ん中にする

        Parameters
        ----------
        moving: Iterable[tuple[str, int]]
            動かすと値が変わる座標の, 名前と列の番号
        count: int
            軸 1 つの点の数

        Returns
        ----------
        rows: dict
            座標の名前から (点の数, 列の数) の値
        axes: list
            動かした座標の, 名前と列の番号
        """
        axes, places = list(moving)[:2], self.composition.places
        lines = [
            torch.linspace(places[name]["low"], places[name]["high"], count)
            for name, _ in axes
        ]
        parts = dict(zip(axes, (
            part.flatten() for part in torch.meshgrid(*lines, indexing="ij")
        )))
        rows = {}
        for name, item in places.items():
            middle = torch.full((count ** len(axes),),
                                (item["low"] + item["high"]) / 2)
            rows[name] = torch.stack([
                parts.get((name, column), middle)
                for column in range(item["size"])
            ], dim=1).to(self.device())

        return rows, axes

    def device(self) -> torch.device:
        """
        モデルと求めた値がある機器を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        device: torch.device
            機器
        """
        sample = next(self.joint.parameters(), torch.empty(0))

        return sample.device


def read_formula(text: Any, models: Iterable[str]) -> Formula:
    """
    使う値の式を読む関数

    Parameters
    ----------
    text: Any
        式
    models: Iterable[str]
        モデルの名前

    Returns
    ----------
    formula: Formula
        読んだ式. 条件を書けば, 1 つずつの 0 か 1 になる
    """
    formula = Formula(str(text), models, mixed=True)

    # 重みを掛けた条件も, 学習の式と違って書いたままの値で計算
    formula.tree = parse_formula(str(text), models, mixed=True)

    return formula


def is_paired(kind: str, other: str) -> bool:
    """
    2 つの値を並べて見せられるかを返す関数

    Parameters
    ----------
    kind: str
        使う値が何から決まるか
    other: str
        並べる値が何から決まるか

    Returns
    ----------
    paired: bool
        同じものから決まるか, 作った値とデータの組なら True
    """
    paired = kind == other or {kind, other} == {DATA, DRAWN}

    return paired


def is_same(first: torch.Tensor, second: torch.Tensor) -> bool:
    """
    計算の丸めを除いて, 2 つの値が同じかを返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        もう一方の値

    Returns
    ----------
    same: bool
        同じなら True (どちらも値にならない所は同じとみなす)
    """
    size = first.abs().nan_to_num(0.0, 0.0, 0.0).max() if (
        first.numel()
    ) else 0.0
    same = bool(torch.isclose(
        first, second, rtol=1e-3, atol=1e-3 * float(size), equal_nan=True
    ).all())

    return same


def use_formulas(composition: "Composition") -> list[tuple[str, Formula]]:
    """
    使う値の名前と, 読んだ式を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    formulas: list[tuple[str, Formula]]
        名前と式 (読めない式は, 後で直す所を伝えるので除く)
    """
    formulas = []
    for name, item in composition.settings["uses"].items():
        try:
            formula = read_formula(item["formula"],
                                   composition.settings["models"])
        except FormulaError:
            continue
        formulas.append((name, formula))

    return formulas


def use_errors(
    composition: "Composition", joint: "Joint", loaders: Mapping
) -> list[str]:
    """
    学習の後に使う値の式を, 学習の前のモデルで試し, 直す所を返す関数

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
    uses, errors = composition.settings["uses"], []
    if not uses:
        return errors
    for name, item in uses.items():
        beside = item.get("beside")
        if beside is not None and not isinstance(beside, (list, tuple)):
            errors.append(
                f"使う値「{name}」の beside には、並べて見せる値の名前を [受け, "
                "正解] のように並べて書いてください。"
            )
            continue
        try:
            Use(item, composition.settings["models"])
        except FormulaError as error:
            errors.append(f"使う値「{name}」の式: {error}")
    if errors:
        return errors

    # 評価に使う分割の始めの何件かで, 使うときと同じ形で計算
    split = next(name for name in ("test", "valid", "train")
                 if name in loaders)
    viewer = Viewer(composition, joint, loaders[split].samples()[0], split)
    errors = [
        f"使う値「{name}」は、式で使っている名前と同じです。図や表で見分けられ"
        "るように、別の名前にしてください。"
        for name, use in viewer.uses.items()
        if normal_name(name) in viewer.taken()
        and use.formula.text.strip() != name
    ]
    if errors:
        return errors
    with untouched(joint):
        joint.eval()
        for name in uses:
            try:
                viewer.found(name, TRIED, alone=True)
            except FormulaError as error:
                errors.append(f"使う値「{name}」: {error}")

    return errors
