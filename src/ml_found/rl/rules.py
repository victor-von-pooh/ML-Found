# config の environment に並べた式 (状態, 行動, 観測, 報酬, 終わり) の読み取りと,
# 計算をしなくても分かる書き間違いの確認. 計算は dynamics.py
import ast
import math
from typing import Any, Iterable, Mapping

from omegaconf import OmegaConf

from ml_found.compose.definition import (
    key_errors, name_errors, normal_definition, row_errors
)
from ml_modelcontrol.formula.book import STEP, Book
from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, formula_error, formula_names, normal_name,
    parse_formula
)

# environment に書かなかった項目の値. observation は, 書かなければ状態の全て
DEFAULTS = {
    "constants": {}, "state": {}, "action": {}, "values": {}, "loops": {},
    "observation": None, "reward": None, "success": None, "failure": None,
    "violation": None, "steps": None
}

# 必ず書く項目と, 書き忘れたときに伝える中身
NEEDED = {
    "state": "状態の始めの値と、次の値の式",
    "action": "選べる行動の範囲か、通りの数",
    "reward": "1 歩ごとの報酬の式",
    "steps": "1 回のエピソードの歩数の上限"
}

# 進んだ後の状態から計算する式の, 画面での名前
OUTCOMES = {
    "reward": "報酬", "success": "うまくいった終わり",
    "failure": "失敗の終わり", "violation": "安全の違反"
}

# 報酬と終わりの式で, 進む前の値を使うときに名前の前に付ける字
PREVIOUS = "prev_"

# 途中の量が自分自身に戻るときに, 文に添える直し方
STATE_ADVICE = "1 歩前の値を使うときは、状態として書いてください。"

# 範囲のある行動と, 番号で選ぶ行動に書ける項目
RANGE_KEYS = ("low", "high", "shape")
CHOICE_KEY = "choice"


class Rules:
    def __init__(self, definition: Mapping):
        # 書かなかった項目を補った定義を保存
        settings = normal_environment(definition)
        self.settings = settings
        self.steps = settings["steps"]
        self.actions = tuple(settings["action"])

        # 次の値, 報酬と終わり, 観測の式を保存
        self.nexts = {name: read(item["next"])
                      for name, item in settings["state"].items()}
        self.outcomes = {key: read(settings[key]) for key in OUTCOMES
                         if settings[key] is not None}
        self.observed = [read(text) for text in settings["observation"] or []]

        # 途中の量と繰り返しを保存. 始まりでは, 状態の始めの値も途中の量と同じ
        # に扱う (ほかの状態の始めの値や, 同じ乱数を使えるように)
        self.book = Book(rows=settings["values"], loops=settings["loops"],
                         trees=[*self.nexts.values(), *self.observed,
                                *self.outcomes.values()],
                         advice=STATE_ADVICE)
        starts = {name: item["start"]
                  for name, item in settings["state"].items()}
        self.opening = Book(rows={**settings["values"], **starts},
                            loops=settings["loops"], trees=self.observed,
                            advice=STATE_ADVICE)

        # 乱数を引く途中の量と繰り返しの状態の名前を保存
        self.drawn = frozenset([
            *(name for name, tree in self.book.rows.items() if draws(tree)),
            *(name for name, loop in self.book.owners.items() if any(
                draws(tree) for tree in (*loop.starts.values(),
                                         *loop.nexts.values())
            ))
        ])

        # 報酬と終わりの式が使う名前のうち, 進む前の値を指すもの (元の名前へ
        # の対応) と, 1 歩の間に 1 つに決まる量を保存. 行動か乱数を使う途中の
        # 量は, 進んだ後の状態から計算し直すと, その歩で起きたこととは別の値に
        # なるので, 次の状態を決めたときの値をそのまま使う
        names = dict.fromkeys(name for tree in self.outcomes.values()
                              for name in formula_names(tree))
        self.previous = {name: name[len(PREVIOUS):] for name in names
                         if name.startswith(PREVIOUS)}
        self.carried = [name for name in names
                        if name in self.book and self.moving(name)]

        # 次の値を, 繰り返しの値の並びのまま使う状態と, その並びの名前を保存
        self.listed = {name: found[0] for name, found in (
            (name, self.lists(tree)) for name, tree in self.nexts.items()
        ) if found}

    def lists(self, tree: ast.expr) -> list[str]:
        """
        番号で選ばずに使っている, 繰り返しの状態の名前を返す関数 (途中の量の
        先もたどる)

        Parameters
        ----------
        tree: ast.expr
            構文木

        Returns
        ----------
        names: list[str]
            名前 (1 回ごとの値を並べたまま使うもの)

        Raises
        ----------
        FormulaError
            途中の量が自分自身を使う場合
        """
        chosen = {id(node.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Subscript)}
        bare = [node.id for node in ast.walk(tree)
                if isinstance(node, ast.Name) and id(node) not in chosen]
        names = []
        for name in bare:
            if name in self.book.owners:
                names.append(name)
            elif name in self.book.rows:
                # 自分自身に戻る式は, たどる前に止める
                self.book.reach(name)
                names.extend(self.lists(self.book.rows[name]))

        return names

    def moving(self, name: str) -> bool:
        """
        行動か乱数を使って決まる量かを返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        moving: bool
            式をたどった先に, 行動か乱数があれば True
        """
        moving = bool(self.book.reach(name) & {*self.actions, *self.drawn})

        return moving


def read(text: Any) -> ast.expr:
    """
    式の文字か数を構文木にする関数

    Parameters
    ----------
    text: Any
        式

    Returns
    ----------
    tree: ast.expr
        構文木 (条件は, 0 か 1 の値として計算に混ぜられる)
    """
    tree = parse_formula(str(text), mixed=True)

    return tree


def draws(tree: ast.expr) -> bool:
    """
    式の中で, 直に乱数を引くかを返す関数

    Parameters
    ----------
    tree: ast.expr
        構文木

    Returns
    ----------
    found: bool
        引くなら True
    """
    found = any(isinstance(node, ast.Call) and node.func.id in DRAWS
                for node in ast.walk(tree))

    return found


def plain(definition: Any) -> dict:
    """
    config の項目を, 普通の辞書にする関数

    Parameters
    ----------
    definition: Any
        config の environment (OmegaConf のままでもよい)

    Returns
    ----------
    settings: dict
        辞書
    """
    settings = (
        OmegaConf.to_container(definition, resolve=True)
        if OmegaConf.is_config(definition) else dict(definition)
    )

    return settings


def normal_environment(definition: Mapping) -> dict:
    """
    書かなかった項目を補い, 名前の字を式と同じ形にそろえる関数

    Parameters
    ----------
    definition: Mapping
        config の environment

    Returns
    ----------
    settings: dict
        全ての項目を持つ定義 (観測は式の並び)
    """
    definition = plain(definition)
    settings = {name: definition.get(name) if default is None
                else definition.get(name) or default
                for name, default in DEFAULTS.items()}
    shared = normal_definition({
        part: settings[part] for part in ("constants", "values", "loops")
    })
    settings.update({part: shared[part]
                     for part in ("constants", "values", "loops")})
    for part in ("state", "action"):
        settings[part] = {normal_name(name): item
                          for name, item in settings[part].items()}
    if isinstance(settings["observation"], (str, int, float)):
        settings["observation"] = [settings["observation"]]

    return settings


def rule_errors(
    definition: Mapping, given: Iterable[str] = ()
) -> list[str]:
    """
    環境の書き間違いのうち, 計算をしなくても分かるものを返す関数

    Parameters
    ----------
    definition: Mapping
        config の environment
    given: Iterable[str] = ()
        一緒に渡すデータの名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if not (isinstance(definition, Mapping) or OmegaConf.is_dict(definition)):
        return ["environment には、項目の名前と中身を書いてください。"]
    definition = plain(definition)
    errors = item_errors(definition)
    if errors:
        return errors
    settings = normal_environment(definition)
    given = [normal_name(name) for name in given]
    errors = naming_errors(settings, given) or text_errors(settings, given)
    if errors:
        return errors

    # 名前のたどり方と, 使える所 (読むときにも, 報酬の式から名前をたどる)
    try:
        rules = Rules(definition)
        for name in (*rules.book.rows, *rules.book.owners):
            rules.book.reach(name)
    except FormulaError as error:
        return [str(error)]
    errors = timing_errors(rules) or purpose_errors(rules)

    return errors


def item_errors(definition: Mapping) -> list[str]:
    """
    項目の名前の間違い, 書き忘れ, 中身の形の間違いを返す関数

    Parameters
    ----------
    definition: Mapping
        config の environment

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"environment に {name} という項目はありません。使えるもの: "
        f"{'、'.join(DEFAULTS)}。" for name in definition
        if name not in DEFAULTS
    ]
    errors += [f"environment に {name} を書いてください ({text})。"
               for name, text in NEEDED.items()
               if definition.get(name) in (None, {}, "")]
    parts = [name for name, default in DEFAULTS.items() if default == {}]
    errors += [
        f"environment の {name} には、名前と中身を書いてください。"
        for name in parts
        if not isinstance(definition.get(name) or {}, Mapping)
    ]
    if errors:
        return errors
    steps = definition["steps"]
    if type(steps) is not int or steps < 1:
        errors.append(f"steps には、1 以上の整数を書いてください ({steps})。")
    for name, item in definition["state"].items():
        errors.extend(key_errors(name, item, ("start", "next"), ()))
    errors.extend(action_errors(definition["action"]))
    errors.extend(row_errors({"loops": definition.get("loops") or {}}))

    # 式は 1 つの文字か数. 観測だけは, 並べて書ける
    observation = definition.get("observation")
    texts = {
        **{f"{label}の式": definition.get(key)
           for key, label in OUTCOMES.items()},
        **{f"「{name}」の式": text
           for name, text in (definition.get("values") or {}).items()},
        **{f"観測の {number} つ目の式": text for number, text in enumerate(
            observation if isinstance(observation, list) else [observation], 1
        )}
    }
    errors.extend(
        f"{label}は、1 つの式で書いてください ({text})。"
        for label, text in texts.items()
        if text is not None and (
            isinstance(text, bool) or not isinstance(text, (str, int, float))
        )
    )

    return errors


def action_errors(actions: Mapping[str, Any]) -> list[str]:
    """
    行動の書き方の間違いを返す関数

    Parameters
    ----------
    actions: Mapping[str, Any]
        行動の名前から設定

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in actions.items():
        chosen = isinstance(item, Mapping) and CHOICE_KEY in item
        found = key_errors(name, item, *(
            ((CHOICE_KEY,), ()) if chosen else (("low", "high"), ("shape",))
        ))
        if found:
            errors.append(
                f"行動「{name}」には、番号で選ぶなら choice (通りの数) だけを、"
                "範囲のある値なら low と high (と、並びなら shape) を書いて"
                "ください。"
            )
            continue
        if chosen:
            count = item[CHOICE_KEY]
            if type(count) is not int or count < 2:
                errors.append(f"行動「{name}」の choice には、2 以上の整数を"
                              f"書いてください ({count})。")
            if len(actions) > 1:
                errors.append(
                    "番号で選ぶ行動は 1 つだけにしてください。2 つを選ぶとき"
                    "は、組み合わせの数だけの番号にします (3 通りと 4 通りなら "
                    "choice: 12)。"
                )
            continue
        ends = (item["low"], item["high"])
        counted = all(type(end) in (int, float) and math.isfinite(end)
                      for end in ends)
        if not counted:
            errors.append(
                f"行動「{name}」の low と high には、有限の数を、引用符を付けず"
                f"に書いてください ({ends[0]!r} と {ends[1]!r})。"
            )
        elif ends[0] >= ends[1]:
            errors.append(
                f"行動「{name}」の範囲は、low を high より小さくしてください "
                f"({ends[0]} と {ends[1]})。"
            )
        shape = item.get("shape")
        if shape is not None and not (
            isinstance(shape, (list, tuple)) and shape
            and all(type(size) is int and size > 0 for size in shape)
        ):
            errors.append(f"行動「{name}」の shape には、[2] や [3, 2] のように"
                          f"正の整数を並べてください ({shape})。")

    return errors


def naming_errors(settings: Mapping, given: Iterable[str]) -> list[str]:
    """
    使えない名前と, 重なる名前を返す関数

    Parameters
    ----------
    settings: Mapping
        normal_environment の値
    given: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    names = [
        *(name for part in ("constants", "state", "action", "values")
          for name in settings[part]),
        *(name for loop in settings["loops"].values()
          for name in loop["state"]), *given
    ]
    errors = name_errors(names)
    errors += [
        f"「{name}」は名前に使えません。{PREVIOUS} で始まる名前は、報酬と終わり"
        "の式で、進む前の値を指すのに使います。"
        for name in names if str(name).startswith(PREVIOUS)
    ]

    return errors


def text_errors(settings: Mapping, given: Iterable[str]) -> list[str]:
    """
    全ての式の書き方と, 無い名前を確かめる関数

    Parameters
    ----------
    settings: Mapping
        normal_environment の値
    given: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    fixed = [*settings["constants"], *given]
    states, values = list(settings["state"]), list(settings["values"])
    values += [name for loop in settings["loops"].values()
               for name in loop["state"]]
    known = [*states, *settings["action"], *values, *fixed, STEP]
    before = [f"{PREVIOUS}{name}" for name in (*states, *values)]

    # 式の画面での名前, 式, 使える名前
    texts = [
        *((f"「{name}」の式", text, fixed)
          for name, text in settings["constants"].items()
          if isinstance(text, str)),
        *((f"「{name}」の{label}の式", item[key], known)
          for name, item in settings["state"].items()
          for key, label in (("start", "始めの値"), ("next", "次の値"))),
        *((f"「{name}」の式", text, known)
          for name, text in settings["values"].items()),
        *((f"「{name}」の{label}の式", item[key], known)
          for loop in settings["loops"].values()
          for name, item in loop["state"].items()
          for key, label in (("start", "始めの値"), ("next", "次の値"))),
        *(("観測の式", text, known) for text in settings["observation"] or []),
        *((f"{label}の式", settings[key], [*known, *before])
          for key, label in OUTCOMES.items() if settings[key] is not None)
    ]
    errors = []
    for label, text, names in texts:
        message = formula_error(str(text), names, names, mixed=True)
        if message is None:
            continue
        early = names is known and any(
            name.startswith(PREVIOUS) for name in names_of(text)
        )
        errors.append(
            f"{label}: {PREVIOUS} を付けた進む前の値は、報酬と終わりの式だけで"
            "使えます。ほかの式で前の値を使うときは、状態に残してください。"
            if early else f"{label}: {message}"
        )

    return errors


def names_of(text: Any) -> list[str]:
    """
    式が使う名前を返す関数 (読めない式なら空)

    Parameters
    ----------
    text: Any
        式

    Returns
    ----------
    names: list[str]
        名前
    """
    try:
        names = formula_names(read(text))
    except FormulaError:
        names = []

    return names


def timing_errors(rules: Rules) -> list[str]:
    """
    その時点ではまだ決まっていない値を使う式を返す関数

    Parameters
    ----------
    rules: Rules
        読んだ環境

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors, actions = [], set(rules.actions)

    # 始めの値は, 行動の前に決まる
    for name in rules.nexts:
        try:
            used = rules.opening.reach(name) & actions
        except FormulaError:
            return [f"「{name}」の始めの値の式をたどると、{name} 自身に戻り"
                    "ます。数か、ほかの状態の始めの値で書いてください。"]
        if used:
            errors.append(f"「{name}」の始めの値の式では、行動 "
                          f"{'、'.join(sorted(used))} を使えません。")

    # 観測は, 次の行動を選ぶ前の状態から決まる
    shown = names_reached(rules, rules.observed)
    used = sorted(shown & actions)
    if used:
        errors.append(
            f"観測の式では、行動 {used[0]} を使えません。前の行動を見せるときは"
            f"、状態を 1 つ足し、その start を 0、next を {used[0]} にして、観測"
            "にはその状態を書いてください。"
        )
    stepped = names_reached(
        rules, [*rules.nexts.values(), *rules.outcomes.values()]
    )
    for name in sorted(shown & stepped & rules.drawn):
        errors.append(
            f"「{name}」は乱数なので、観測に使うと、その歩で起きたこととは別の値"
            "になります。観測で見せるときは、状態を 1 つ足し、その start を 0 "
            f"など、next を {name} にして、観測にはその状態を書いてください。"
        )

    # 進む前の値を使えるのは, 状態と, 状態から決まる量だけ
    for name, source in rules.previous.items():
        if source in rules.book and rules.moving(source):
            errors.append(
                f"{name} は使えません。{source} は行動か乱数で決まるので、1 歩"
                "前の値を使うときは、状態を 1 つ足してその next を "
                f"{source} にし、その状態の名前に {PREVIOUS} を付けて書いてく"
                "ださい。"
            )

    return errors


def names_reached(rules: Rules, trees: Iterable[ast.expr]) -> frozenset:
    """
    式の値を計算するのに要る名前を, 途中の量の先までたどって返す関数

    Parameters
    ----------
    rules: Rules
        読んだ環境
    trees: Iterable[ast.expr]
        構文木

    Returns
    ----------
    names: frozenset
        名前 (進む前の値は, 元の名前にする)
    """
    previous = rules.previous
    names = frozenset().union(*(
        rules.book.reach(previous.get(name, name))
        for tree in trees for name in formula_names(tree)
    ))

    return names


def purpose_errors(rules: Rules) -> list[str]:
    """
    行動を変えても報酬と終わりが変わらない環境を伝える関数

    Parameters
    ----------
    rules: Rules
        読んだ環境

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    # 報酬と終わりから, 状態の次の値の式を逆にたどる
    aims = [tree for key, tree in rules.outcomes.items() if key != "violation"]
    found: frozenset = frozenset()
    names = names_reached(rules, aims)
    while names != found:
        found = names
        names = found | names_reached(rules, [
            tree for name, tree in rules.nexts.items() if name in found
        ])
    errors = [
        f"行動 {name} をどう選んでも、報酬と終わりが変わらないので、学習できま"
        f"せん。状態の次の値か報酬の式で {name} を使ってください。"
        for name in rules.actions if name not in found
    ]

    return errors


def equal_sides(rules: Rules) -> dict:
    """
    報酬と終わりの式の中で, 同じ値かを比べている所を返す関数

    Parameters
    ----------
    rules: Rules
        読んだ環境

    Returns
    ----------
    sides: dict
        比べている式の文字から, 左と右の式の文字と, 式の画面での名前
    """
    sides = {
        ast.unparse(node): (ast.unparse(node.left),
                            ast.unparse(node.comparators[0]), OUTCOMES[key])
        for key, tree in rules.outcomes.items() for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq)
    }

    return sides
