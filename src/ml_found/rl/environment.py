# config の environment に書いた環境を, 学習を始める前に確かめる部分
from typing import Any, Mapping, Optional

import numpy as np
import torch

from ml_found.rl.dynamics import Dynamics, Group
from ml_found.rl.rules import OUTCOMES, equal_sides, plain, rule_errors
from ml_modelcontrol.formula.syntax import FormulaError

# エピソードが終わる条件の項目
ENDINGS = ("success", "failure")

# 確かめるときに, 無作為な行動で動かすエピソードの数と歩数の上限
TRIAL_EPISODES = 16
TRIAL_STEPS = 300

# 1 つずつしか計算できない環境を確かめるときの, エピソードの数と歩数の上限
SLOW_EPISODES = 2
SLOW_STEPS = 50

# 1 歩目で必ず終わるかを確かめるときの, 試す行動の数 (番号で選ぶ行動は, 通りの
# 数が多ければ上限まで増やす)
FIRST_ACTIONS = 17
MAX_FIRST_ACTIONS = 256

# 同じ値かを比べる式で, 整数とみなすずれの上限
WHOLE_GAP = 1e-4


def environment_errors(
    definition: Mapping, given: Optional[Mapping[str, Any]] = None
) -> list[str]:
    """
    実験の出力先を作る前に, 環境を無作為な行動で動かして直す所を返す関数

    Parameters
    ----------
    definition: Mapping
        config の environment
    given: Optional[Mapping[str, Any]] = None
        一緒に渡すデータ (名前から表)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = rule_errors(definition, given or {})
    if errors:
        return errors
    try:
        dynamics = Dynamics(definition, given)
        try_steps(dynamics)
        errors = ending_errors(dynamics) or equality_errors(
            definition, dynamics, given
        )
    except FormulaError as error:
        errors = [str(error)]

    return errors


def environment_sizes(
    definition: Mapping, given: Optional[Mapping[str, Any]] = None
) -> dict:
    """
    方策のモデルの形を決めるための, 観測の数と行動の形を返す関数

    Parameters
    ----------
    definition: Mapping
        config の environment
    given: Optional[Mapping[str, Any]] = None
        一緒に渡すデータ (名前から表)

    Returns
    ----------
    sizes: dict
        observation (観測の数), kind (番号で選ぶなら discrete, 範囲のある値なら
        box), action (discrete なら通りの数, box なら値の数), names (行動の
        名前の並び), shapes (box なら, 行動の名前から形), action_range (box
        なら, 値ごとの下限 low と上限 high の並び. discrete なら None)

    Raises
    ----------
    FormulaError
        直す所がある場合 (先に environment_errors で確かめる)
    """
    dynamics = Dynamics(definition, given)
    ranged = None if dynamics.kind == "discrete" else {
        "low": dynamics.low.tolist(), "high": dynamics.high.tolist()
    }
    sizes = {
        "observation": dynamics.size, "kind": dynamics.kind,
        "action": dynamics.choices or len(dynamics.low),
        "names": list(dynamics.rules.actions),
        "shapes": {name: list(shape)
                   for name, shape in dynamics.shapes.items()},
        "action_range": ranged
    }

    return sizes


def random_actions(
    dynamics: Dynamics, count: int, rng: np.random.Generator
) -> torch.Tensor:
    """
    無作為な行動を選ぶ関数

    Parameters
    ----------
    dynamics: Dynamics
        環境の式
    count: int
        エピソードの数
    rng: np.random.Generator
        乱数

    Returns
    ----------
    actions: torch.Tensor
        エピソードごとの行動
    """
    if dynamics.kind == "discrete":
        actions = torch.as_tensor(rng.integers(dynamics.choices, size=count))
    else:
        actions = torch.as_tensor(rng.uniform(
            dynamics.low, dynamics.high, (count, len(dynamics.low))
        ).astype(np.float32))

    return actions


def try_steps(dynamics: Dynamics) -> float:
    """
    無作為な行動で, 終わりか歩数の上限まで動かす関数

    Parameters
    ----------
    dynamics: Dynamics
        環境の式

    Returns
    ----------
    most: float
        安全の違反の式の値の最大 (式が無ければ 0)

    Raises
    ----------
    FormulaError
        計算できない式か, 有限の数にならない値がある場合
    """
    count, limit = (
        (TRIAL_EPISODES, TRIAL_STEPS) if dynamics.batched
        else (SLOW_EPISODES, SLOW_STEPS)
    )
    rng, most = np.random.default_rng(0), 0.0
    group = Group(dynamics, count, rng)
    for _ in range(min(limit, dynamics.steps)):
        found = group.advance(random_actions(dynamics, group.count, rng))
        if "violation" in found:
            most = max(most, float(found["violation"].max()))
        ended = sum((found[name] != 0 for name in ENDINGS if name in found),
                    torch.zeros(group.count)) != 0
        if bool(ended.any()):
            group.keep(~ended)
        if not group.count:
            break

    return most


def ending_errors(dynamics: Dynamics) -> list[str]:
    """
    行動をどう選んでも 1 歩目で終わる環境を伝える関数

    始めから成り立つ条件をうまくいった終わりに書くと, 何も学ばないまま成功の
    割合が 100% に見えるため

    Parameters
    ----------
    dynamics: Dynamics
        環境の式

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    # 1 歩で終わると決めた課題は対象外
    if dynamics.steps == 1:
        return []

    # 番号は順に全て, 範囲のある値は下限から上限までを試す. 範囲が広いと, 真ん
    # 中に近い小さな行動だけが続けられることもあるので, 真ん中に寄せて並べる
    count = FIRST_ACTIONS
    if dynamics.kind == "discrete":
        count = min(max(count, dynamics.choices), MAX_FIRST_ACTIONS)
        actions = torch.arange(count) % dynamics.choices
    else:
        low, high = map(torch.from_numpy, (dynamics.low, dynamics.high))
        places = torch.linspace(-1, 1, count)[:, None] ** 3
        actions = (low + high) / 2 + (high - low) / 2 * places
    group = Group(dynamics, count, np.random.default_rng(0))
    found = group.advance(actions)
    ends = {OUTCOMES[name]: found[name] != 0 for name in ENDINGS
            if name in found}
    ended = sum(ends.values(), torch.zeros(count)) != 0
    met = "か".join(f"「{name}」" for name, flags in ends.items()
                    if flags.any())
    errors = [] if not bool(ended.all()) else [
        f"行動を替えながら {count} 回試しましたが、どれも 1 歩目で{met}の条件"
        "が成り立ちました。始めから成り立っていないかを確認してください。1 歩"
        "で終わる課題なら、steps を 1 にしてください。"
    ]

    return errors


def equality_errors(
    definition: Mapping, dynamics: Dynamics,
    given: Optional[Mapping[str, Any]] = None
) -> list[str]:
    """
    小数の値が, 別の値とぴったり同じになるのを待つ式を伝える関数

    Parameters
    ----------
    definition: Mapping
        config の environment
    dynamics: Dynamics
        環境の式
    given: Optional[Mapping[str, Any]] = None
        一緒に渡すデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for text, (left, right, label) in equal_sides(dynamics.rules).items():
        # 比べている値の, 整数からのずれを測る環境に置き換えて動かす
        gap = " + ".join(f"max(abs(({side}) - round({side})))"
                         for side in (left, right))
        trial = Dynamics({**plain(definition), "violation": gap}, given)
        if try_steps(trial) > WHOLE_GAP:
            errors.append(
                f"{label}の式の「{text}」は、小数の値がぴったり同じになるのを"
                "待つので、ほとんど成り立ちません。"
                f"「abs({left} - {right}) < 0.01」のように、近さで書いて"
                "ください。"
            )

    return errors
