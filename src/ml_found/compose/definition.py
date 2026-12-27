# config の compose に並べた行を読み, 1 歩分の値から式の値を計算する. 学ばせ方
# は選ばせず, 書いた行から決まる (データがあればデータの件を, 無ければ範囲
# から引いた点を渡す)
import keyword
from typing import Any, Iterable, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.book import STEP, Book
from ml_found.compose.constants import constants_of, settled, starts_of
from ml_found.compose.parts import (
    Batches, Joint, Mixed, Points, Unknowns
)
from ml_found.compose.scope import Scope
from ml_found.formula import Formula
from ml_found.formula_syntax import (
    CONSTANTS, FUNCTIONS, FormulaError, normal_name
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

# 検証とテストの点と乱数の種 (実験の種を変えても, 同じ値で比べるため)
CHECK_SEEDS = {"valid": 1, "test": 2}

# 定義を確かめるときに渡す件数と点の数
TRIAL_ROWS = 16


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
    def fixed_problem(self) -> bool:
        """
        毎回同じ値を小さくする課題かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        fixed: bool
            求める値だけの課題で, 乱数も引かなければ True (条件ごとの乗数を
            使える)
        """
        fixed = self.searchable and not self.book.random

        return fixed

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
        multipliers = multipliers or {}
        loss = sum(
            multipliers[name](term.formula.gap(scope))
            if name in multipliers
            else term.weight * parts[name]
            for name, term in self.terms.items()
        )
        losses = {"loss": loss, **parts}

        return losses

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
            **{split: Points(places, checks, 1, seed)
               for split, seed in CHECK_SEEDS.items()}
        }
    else:
        loaders = {}
        for split, values in tensors.items():
            batches = Batches(normal_keys(values), batch_size,
                              split == "train")
            loaders[split] = batches if not places else Mixed(batches, Points(
                places, points if split == "train" else checks,
                len(batches), CHECK_SEEDS.get(split)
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
    tensors: Optional[Mapping] = None, given: Optional[Mapping] = None
) -> list[str]:
    """
    実験の出力先を作る前に, 全ての式を 1 回計算して直す所を返す関数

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

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = row_errors(definition)
    if errors:
        return errors
    definition = normal_definition(definition)
    networks = normal_keys(networks)
    names = [*normal_keys(next(iter((tensors or {}).values()), {})),
             *normal_keys(given)]
    errors = setting_errors(definition, names) or syntax_errors(definition)
    if errors:
        return errors

    # モデルの渡し忘れと, 追いかける相手の間違い
    models = definition.get("models") or {}
    for name in models:
        if name not in (networks or {}):
            errors.append(f"モデル {name} が渡されていません。")
    for name, item in models.items():
        leader = (item or {}).get("follows")
        if leader is not None and (leader == name or leader not in models):
            errors.append(
                f"モデル {name} が追いかける相手 {leader} がありません。"
            )
    if errors:
        return errors

    # 決まっている値と始めの値を求め, 1 回分の値で全ての式を計算
    try:
        composition = Composition(definition, given)
        composition.known()
        joint = joint_of(composition, networks, 0)
    except FormulaError as error:
        return [str(error)]
    batch = next(iter(loaders_of(composition, tensors, TRIAL_ROWS)["train"]))
    scope = composition.scope(
        joint, {name: value[:TRIAL_ROWS] for name, value in batch.items()},
        torch.Generator().manual_seed(0)
    )
    formulas = {name: term.formula for name, term in composition.terms.items()}
    for name, formula in {**formulas, **composition.measures}.items():
        try:
            value = formula.value(scope)
        except FormulaError as error:
            errors.append(f"「{name}」の式: {error}")
            continue
        if not torch.isfinite(value):
            errors.append(
                f"「{name}」の式の値が、始めの状態で有限の数になりません。"
                "0 で割る所や、log と sqrt に 0 以下の値が入る所が無いかを"
                "確認してください。"
            )
        elif name in formulas:
            errors.extend(still_errors(composition, joint, name, value))

    return errors


def still_errors(
    composition: Composition, joint: Joint, name: str, value: torch.Tensor
) -> list[str]:
    """
    小さくする式が, 動かすものを使っていないときの文を返す関数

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
    errors: list[str]
        直す所の文 (使っていれば空)
    """
    moves = composition.terms[name].moves
    params = joint.movable(moves)
    found = torch.autograd.grad(
        value, params, retain_graph=True, allow_unused=True
    ) if params and value.requires_grad else [None]
    errors = []
    if all(item is None for item in found):
        learned = moves or [*composition.settings["models"],
                            *composition.settings["unknowns"]]
        errors.append(
            f"「{name}」の式の値は、学ぶもの ({'、'.join(learned)}) を動かして"
            "も変わらないので、小さくできません。"
        )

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
    ]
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

    for name, item in parts["unknowns"].items():
        if item.get("log") and not float(item.get("low") or 0) > 0:
            errors.append(
                f"{name} を対数の範囲で探すには、下限を 0 より大きくして"
                "ください。"
            )

    # 記録の名前に使えない式の名前
    seen = ["loss"]
    for name in [*parts["terms"], *parts["measures"]]:
        if "/" in str(name) or name in seen:
            errors.append(
                f"式の名前「{name}」は使えません。/ を含まない、ほかの式と"
                "重ならない名前にしてください (loss も使えません)。"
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
