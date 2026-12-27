# config の compose に並べた行を読み, 1 歩分の値から式の値を計算する. 学ばせ方
# は選ばせず, 書いた行から決まる (データがあればデータの件を, 無ければ範囲
# から引いた点を渡す)
import ast
import keyword
from typing import Any, Iterable, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.book import STEP, Book
from ml_found.compose.checks import (
    RESERVED, batch_size_of, config_errors, data_names, model_errors,
    part_errors, place_name, range_errors, tensor_errors, untouched,
    value_errors
)
from ml_found.compose.constants import constants_of, settled, starts_of
from ml_found.compose.parts import (
    Batches, Joint, Mixed, Points, Unknowns
)
from ml_found.compose.scope import RowError, Scope
from ml_found.compose.slopes import slope_errors
from ml_found.compose.streams import generator_of
from ml_found.formula import Formula
from ml_found.formula_syntax import (
    CONSTANTS, DRAWS, FUNCTIONS, FormulaError, formula_names, normal_name
)

# compose に書かなかった項目の値. points は範囲から 1 回に引く点の数, steps は
# データが無いときの 1 エポックの更新の回数, check_points は検証とテストの点
# の数, trials は比べる相手を無作為に試す回数の上限, best は最良の時点を選ぶ
# 測る式の名前
DEFAULTS = {
    "places": {}, "unknowns": {}, "constants": {}, "models": {},
    "values": {}, "loops": {}, "terms": {}, "measures": {},
    "points": 512, "steps": 20, "check_points": 2000, "trials": 2000,
    "best": None
}

# それぞれの行に必ず書く項目と, 書いてもよい項目
KEYS = {
    "places": (("low", "high"), ("size",)),
    "unknowns": ((), ("shape", "low", "high", "log", "complex", "start")),
    "models": ((), ("inputs", "outputs", "follows", "rate", "frozen")),
    "loops": (("steps", "state"), ()),
    "terms": (("formula",), ("weight", "moves")),
    "measures": (("formula",), ("better", "known", "final"))
}

# 1 以上の整数を書く項目
COUNTS = ("points", "steps", "check_points", "trials")

# 実験の種を変えても, 毎回同じ点と乱数で比べる分割
CHECKS = ("valid", "test")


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


class Composition:
    def __init__(
        self, definition: Mapping, given: Optional[Mapping] = None
    ):
        # 書かなかった項目を補った定義を保存
        definition = normal_definition(definition)
        self.settings = {
            name: definition.get(name) or default
            for name, default in DEFAULTS.items()
        }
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

        # 途中の量と繰り返しを保存
        self.book = Book(
            models, self.settings["values"], self.settings["loops"],
            [*(term.formula.tree for term in self.terms.values()),
             *(formula.tree for formula in self.measures.values())]
        )

        # 決まっている値と, 件に依らず毎回渡すデータを保存
        self.fixed = constants_of(self.settings["constants"],
                                  normal_keys(given))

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
        names = self.names_in(formula)
        trees = [formula.tree, *(self.book.rows[name] for name in names
                                 if name in self.book.rows)]
        for name in names:
            if name in self.book.owners:
                loop = self.book.owners[name]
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
        満たす式は, 破った量の 2 乗に重みを掛けて小さくするだけになる

        Parameters
        ----------
        data: Iterable[str] = ()
            渡したデータの名前

        Returns
        ----------
        steady: list[str]
            満たす式の名前
        """
        moving = {*self.places, *self.settings["models"], *data, *DRAWS}
        steady = [name for name, term in self.terms.items()
                  if term.formula.relation is not None
                  and not self.uses(term.formula) & moving]

        return steady

    def scope(
        self, joint: Joint, values: Mapping[str, Any],
        generator: Optional[torch.Generator] = None,
        unknowns: Optional[Mapping[str, torch.Tensor]] = None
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
            求める値の代わりに使う, 範囲を -1 から 1 に直した値 (None なら
            joint が持つ値)

        Returns
        ----------
        scope: Scope
            式に渡す Scope
        """
        held = joint.unknowns.actual(unknowns)
        sample = next(joint.parameters(), None)
        scope = Scope(
            {**self.fixed, **values, **held},
            self.book, joint.callables, generator,
            None if sample is None else sample.device
        )

        return scope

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
            loss (合計) と, 式の名前ごとの重みを掛ける前の値
        """
        parts = {name: term.formula.value(scope)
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
            name: multipliers[name](term.formula.gap(scope))
            if name in multipliers else term.weight * parts[name]
            for name, term in self.terms.items()
        }

        return shares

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
            name: term.formula.broken(scope).detach().abs().max()
            for name, term in self.terms.items()
            if term.formula.relation is not None
        }

        return values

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
    for part in ("places", "constants", "unknowns", "models", "values"):
        normal[part] = {normal_name(name): item for name, item in (
            definition.get(part) or {}
        ).items()}
    normal["models"] = {
        name: {
            key: [normal_name(item) for item in value]
            if key in ("inputs", "outputs") and value
            else normal_name(value) if key == "follows" and value else value
            for key, value in (item or {}).items()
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
        分割の名前 (train, valid, test) から, 名前を付けたデータ
    batch_size: int = 64
        データを 1 回に渡す件数

    Returns
    ----------
    loaders: dict
        分割の名前から, 値を順に返すもの
    """
    settings, places = composition.settings, composition.places
    points, checks = int(settings["points"]), int(settings["check_points"])
    if not tensors:
        loaders = {
            "train": Points(places, points, int(settings["steps"])),
            **{split: Points(places, checks, 1, split) for split in CHECKS}
        }
    else:
        loaders = {}
        for split, values in tensors.items():
            batches = Batches(normal_keys(values), batch_size,
                              split == "train")
            loaders[split] = batches if not places else Mixed(batches, Points(
                places, points if split == "train" else checks,
                len(batches), split if split in CHECKS else None
            ))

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
        名前ごとのモデル
    seed: int
        求める値の始めの値を引く種

    Returns
    ----------
    joint: Joint
        まとめたもの
    """
    settings = composition.settings
    starts = starts_of(settings["unknowns"], composition.fixed, seed)
    joint = Joint(
        normal_keys(networks), Unknowns(settings["unknowns"], seed, starts),
        settings["models"]
    )

    return joint


def definition_errors(
    definition: Mapping, networks: Optional[Mapping[str, nn.Module]] = None,
    tensors: Optional[Mapping] = None, given: Optional[Mapping] = None,
    cfg: Any = None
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
    names = [*data_names(tensors), *normal_keys(given)]
    errors = setting_errors(definition, names) or syntax_errors(
        definition
    ) or model_errors(definition["models"], networks, definition["terms"])
    if errors:
        return errors

    # 決まっている値と始めの値を求め, 学習の設定と一緒に使えるかを確認
    try:
        composition = Composition(definition, given)
        composition.known()
        joint = joint_of(composition, networks, 0)
    except FormulaError as error:
        return [str(error)]
    errors = weight_errors(composition) + config_errors(
        composition, tensors, cfg
    )
    if errors:
        return errors

    # 学習と同じ件数の値で, 全ての式を計算
    loaders = loaders_of(composition, tensors, batch_size_of(cfg))
    with untouched(joint):
        errors = trial_errors(composition, joint, loaders)

    return errors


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
    first = loaders["train"].samples()[0]
    joint.train()
    errors = batch_errors(composition, joint, first, "", True)
    if errors:
        return errors + unused_errors(composition, used)
    seen = {batch_shape(first)}
    for split, loader in sorted(loaders.items(),
                                key=lambda pair: pair[0] != "train"):
        joint.train(split == "train")
        for batch in loader.samples():
            missing = [name for name in first
                       if name in used and name not in batch]
            if missing:
                errors.append(
                    f"{place_name(split)}のデータに {'、'.join(missing)} が"
                    "ありません。学習のデータと同じ名前で渡してください。"
                )
                break
            if batch_shape(batch) in seen:
                continue
            seen.add(batch_shape(batch))
            errors += batch_errors(composition, joint, batch, split, False)
    errors += unused_errors(composition, used)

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
    learned: bool
) -> list[str]:
    """
    1 回分の値で全ての式を計算し, 直す所の文を返す関数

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

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors, moved, rows = [], set(), set()
    count = len(next(iter(batch.values()))) if batch else 1
    place = f" ({place_name(split)}の {count:,} 件)" if split else ""
    advice = (
        "学習の始めの回では計算できるので、件数に依る書き方をしていないかを"
        "確認してください。normal(64, 1) のように件数を書く代わりに noise(x) "
        "と書くと、x と同じ件数になります。"
    ) if split else ""
    if split and composition.places:
        advice += ("範囲から引く点の数は、学習が points、検証とテストが "
                   "check_points です。")
    formulas = {name: term.formula for name, term in composition.terms.items()}
    with torch.set_grad_enabled(learned or composition.sloped):
        scope = composition.scope(joint, batch, generator_of("trial"))
        for name, formula in {**formulas, **composition.measures}.items():
            try:
                value = formula.value(scope)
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
                errors.append(
                    f"「{name}」の式の値が、始めの状態で有限の数になりません"
                    f"{place}。0 で割る所や、log と sqrt に 0 以下の値が入る"
                    "所、データの欠損が無いかを確認してください。"
                )
            elif learned and name in formulas:
                found = moved_names(composition, joint, name, value)
                moved |= found
                errors += still_errors(composition, name, found)
    if learned and not errors:
        errors = idle_errors(composition, joint, moved)

    return errors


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
        names = [*composition.settings["models"],
                 *composition.settings["unknowns"]]
    owners = [(target, param) for target in names
              if target not in joint.fixed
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
            *composition.settings["models"], *composition.settings["unknowns"]
        ]
        errors.append(
            f"「{name}」の式の値は、学ぶもの ({'、'.join(learned)}) を動かして"
            "も変わらないので、小さくできません。"
        )

    return errors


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
        *(name for name, item in models.items()
          if name not in joint.fixed and not (item or {}).get("follows")
          and joint.movable([name])), *composition.settings["unknowns"]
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
    models = {name: item or {} for name, item
              in composition.settings["models"].items()}
    leaders = {item.get("follows") for item in models.values()}
    errors = [
        f"モデル「{name}」は、どの式にも出てきません。式の中で使うか、使わ"
        "ないなら消してください。" for name, item in models.items()
        if (item.get("frozen") or item.get("follows"))
        and name not in used and name not in leaders
    ]

    return errors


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
    errors, trees = [], []
    for name, text, callables, mixed in texts:
        try:
            trees.append((name, Formula(str(text), callables, mixed).tree))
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
        errors = errors or slope_errors(trees, book)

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
    if not parts["terms"]:
        errors.append("小さくする式か、満たす式を 1 つ以上書いてください。")
    if not parts["models"] and not parts["unknowns"]:
        errors.append("学習するモデルか、求める値を 1 つ以上書いてください。")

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
    limits = {
        **{name: (item["low"], item["high"]) for name, item in (
            (name, place_of(item)) for name, item in parts["places"].items()
        )},
        **{name: (item.get("low"), item.get("high"))
           for name, item in parts["unknowns"].items()}
    }
    for name, ends in limits.items():
        if None not in ends and not float(ends[0]) < float(ends[1]):
            errors.append(
                f"{name} の範囲は、下限を上限より小さくしてください "
                f"({ends[0]} と {ends[1]})。"
            )

    errors.extend(range_errors(parts["unknowns"]))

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
        elif name in (*CONSTANTS, STEP):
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
