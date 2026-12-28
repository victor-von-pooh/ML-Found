# 求める値をどう変えても, 小さくする式と守る条件の値が同じ課題を, 学習の前に見つ
# ける部分. 計算はエラーにならず, でたらめな答えが解として残ってしまうため
import ast
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence
)

import torch

from ml_found.compose.plan import double_numbers, doubled, kind_of
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.compute import Formula, compute
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 比べる回の数と, 1 回に比べる値の数. 後ろの半分の回では, データと決まっている
# 値の大きさもばらばらにする (締切に全て間に合うときのように, 今のデータでたまた
# ま値が変わらない式と, 書き方のせいで変わらない式を見分けるため)
ROUNDS, DRAWS = 6, 4

# 残りの件を調べるときに比べる回. 今のデータのままの回と, 大きさをばらばらにす
# る回を 1 回ずつにして, 件数の多いデータでも時間がかからないようにする
BRIEF = (0, ROUNDS // 2)

# データの大きさを変える倍率の幅 (自然対数で. 7 なら 1,000 分の 1 から 1,000 倍)
SPREAD = 7.0

# 同じ値とみなす差の, 値に対する割合と, 式が使う最も大きい数に対する割合 (足す順
# が違うときの, 倍精度の計算の丸めより大きい数). 引き算で 0 になる式では, 値が丸
# めの分しか残らないので, 使う数の大きさとも比べる
CLOSE, ROUNDED = 1e-9, 1e-12

# これより少ない物の順番は確かめない. 3 つまでの物を回る順は, どの順でも同じ道の
# りになるので, 式の書き方のせいとは言えない
FEWEST = 4

# dim を書かないと最後の軸に働き, 並びの順で値が変わる関数
ALONG = ("roll", "cumsum", "cumprod", "diff", "sort", "argsort")


def stuck_errors(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any],
    rest: Callable[[], Iterable[Mapping[str, Any]]] = tuple
) -> list[str]:
    """
    どう変えても式の値が変わらない求める値を伝える関数

    試しながら探す課題では, 順番の求める値だけを見る. ほかの種類は, 当たりの値が
    めったに出ない式でも, 探すうちに見つかることがあるため. 勾配で解く課題では,
    無作為に選んだ所で値が変わらなければ勾配も 0 で, 始めの値から動けない

    データを小分けに渡す課題では, 一部の件だけで値が変わることがある. 1 回分の
    件で変わらないときだけ, 残りの件も調べ, どの件でも変わらないときに伝える

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    batch: Mapping[str, Any]
        1 回分の値
    rest: Callable[[], Iterable[Mapping[str, Any]]] = tuple
        残りの値を, 分けて順に返す関数

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    unknowns = composition.settings["unknowns"]
    formulas = [term.formula for term in composition.terms.values()]
    used = frozenset().union(*map(composition.names_in, formulas))
    names = [
        name for name, item in unknowns.items() if name in used and (
            not composition.searched
            or kind_of(item) == "order" and item["order"] >= FEWEST
        )
    ]
    errors = []
    for name in names:
        if is_moving(composition, joint, batch, name, formulas) or any(
            is_moving(composition, joint, part, name, formulas, BRIEF)
            for part in rest()
        ):
            continue
        errors.append(
            f"求める値「{name}」を無作為に {ROUNDS * DRAWS} 通りに変えても、小"
            "さくする式と守る条件の値がどれも変わりません。このままでは、良い"
            "答えを選べません。" + advice_of(composition, joint, batch, name)
        )

    return errors


def is_moving(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any],
    name: str, formulas: Sequence[Formula],
    rounds: Iterable[int] = range(ROUNDS)
) -> bool:
    """
    ほかの求める値を決めたまま 1 つだけを変えて, どれかの式の値が変わるかを返す
    関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    batch: Mapping[str, Any]
        毎回渡す値
    name: str
        変える求める値の名前
    formulas: Sequence[Formula]
        値を見る式
    rounds: Iterable[int] = range(ROUNDS)
        比べる回 (後ろの半分の回では, データの大きさもばらばらにする)

    Returns
    ----------
    moving: bool
        変わるか, 計算できなければ True
    """
    used = frozenset().union(*map(composition.names_in, formulas))
    values = doubled({key: value for key, value
                      in {**composition.fixed, **batch}.items()
                      if key in used})
    changed: Optional[list[str]] = None
    with double_numbers():
        for index in rounds:
            draws = samples_of(joint, index)
            if index < ROUNDS // 2:
                given = values
            else:
                if changed is None:
                    changed = [key for key in values if is_usable(
                        composition, joint, formulas, values, key, draws[0]
                    )]
                given = scattered(values, changed, index)
            tried = [amounts_of(composition, joint, formulas, given,
                                {**draws[0], name: draw[name]})
                     for draw in draws]
            if any(item is None for item in tried):
                return True
            room = ROUNDED * largest(given)
            if not all(is_equal(first, second, room) for item in tried[1:]
                       for first, second in zip(tried[0], item)):
                return True

    return False


def is_usable(
    composition: "Composition", joint: "Joint", formulas: Sequence[Formula],
    values: Mapping[str, Any], key: str, draw: Mapping[str, torch.Tensor]
) -> bool:
    """
    データか決まっている値の大きさを変えても, 式を計算できるかを返す関数

    番号に使う整数は, 大きさを変えると当たる値が無くなる

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    formulas: Sequence[Formula]
        値を見る式
    values: Mapping[str, Any]
        名前から, データか決まっている値
    key: str
        大きさを変える値の名前
    draw: Mapping[str, torch.Tensor]
        求める値

    Returns
    ----------
    usable: bool
        計算できるなら True
    """
    usable = all(
        amounts_of(composition, joint, formulas,
                   scattered(values, [key], index), draw) is not None
        for index in range(2)
    )

    return usable


def samples_of(joint: "Joint", index: int) -> list[Mapping]:
    """
    求める値を無作為に引く関数

    Parameters
    ----------
    joint: Joint
        求める値
    index: int
        何回目か

    Returns
    ----------
    samples: list[Mapping]
        組ごとの, 名前から値 (探す部品か学習が渡す値と同じ形)
    """
    unknowns = joint.unknowns
    if hasattr(unknowns, "samples"):
        samples = unknowns.samples(index, DRAWS)
    else:
        generator = generator_of("stuck", index)
        samples = [doubled(unknowns.draw(generator)) for _ in range(DRAWS)]

    return samples


def scattered(
    values: Mapping[str, Any], names: Iterable[str], seed: int
) -> dict:
    """
    選んだ値の大きさを, 要素ごとにばらばらにする関数

    Parameters
    ----------
    values: Mapping[str, Any]
        名前から, データか決まっている値
    names: Iterable[str]
        大きさを変える値の名前
    seed: int
        乱数の種

    Returns
    ----------
    made: dict
        名前から値 (整数は整数のまま. 真偽と複素数は変えない)
    """
    generator = generator_of("scattered", seed)
    made = dict(values)
    for name in names:
        value = values[name]
        if not isinstance(value, torch.Tensor) or value.is_complex() or (
            value.dtype == torch.bool
        ):
            continue
        power = 2 * torch.rand(value.shape, generator=generator) - 1
        scaled = value * (SPREAD * power).exp().to(value.device)
        made[name] = scaled if value.is_floating_point() else (
            scaled.round().to(value.dtype)
        )

    return made


def largest(values: Mapping[str, Any]) -> float:
    """
    最も大きい数の大きさを返す関数

    Parameters
    ----------
    values: Mapping[str, Any]
        名前から, データか決まっている値

    Returns
    ----------
    size: float
        大きさ (1 より小さければ 1)
    """
    sizes = [
        float(value[value.isfinite()].abs().max()) for value in values.values()
        if isinstance(value, torch.Tensor) and bool(value.isfinite().any())
    ]
    size = max(sizes, default=1.0)

    return max(size, 1.0)


def amounts_of(
    composition: "Composition", joint: "Joint", formulas: Iterable[Formula],
    values: Mapping[str, Any], unknowns: Mapping[str, torch.Tensor]
) -> Optional[list[torch.Tensor]]:
    """
    小さくする式の値と, 守る条件の左と右の差を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    formulas: Iterable[Formula]
        式
    values: Mapping[str, Any]
        名前から, データか決まっている値
    unknowns: Mapping[str, torch.Tensor]
        求める値

    Returns
    ----------
    amounts: Optional[list[torch.Tensor]]
        式ごとの値 (計算できない式があれば None). 条件は, 行が並べ替わっただけの
        差を同じとみなせるように, 小さい順に並べる
    """
    scope = composition.scope(joint, values, generator_of("trial"), unknowns)
    amounts = []
    try:
        with torch.set_grad_enabled(composition.sloped):
            for formula in formulas:
                amount = (formula.value(scope) if formula.relation is None
                          else formula.gap(scope)).detach()
                amount = amount.abs() if amount.is_complex() else amount
                amounts.append(amount.flatten().sort().values)
    except FormulaError:
        return None

    return amounts


def is_equal(first: torch.Tensor, second: torch.Tensor, room: float) -> bool:
    """
    2 つの値が, 計算の丸めを除いて同じかを返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        比べる値
    room: float
        いつも許す差

    Returns
    ----------
    equal: bool
        形も値も同じなら True
    """
    if first.shape != second.shape:
        return False
    equal = torch.allclose(first, second, rtol=CLOSE, atol=room,
                           equal_nan=True)

    return equal


def advice_of(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any],
    name: str
) -> str:
    """
    求める値によって値が変わる式にする, 直し方の文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    batch: Mapping[str, Any]
        毎回渡す値
    name: str
        値が変わらない求める値の名前

    Returns
    ----------
    advice: str
        文
    """
    if kind_of(composition.settings["unknowns"][name]) != "order":
        advice = (f"「{name}」によって値が変わる式にするか、使わないなら消してくだ"
                  "さい。範囲を決めているなら、範囲が狭過ぎないかも確認してくだ"
                  "さい。")
        return advice
    found = loose_call(composition, joint, batch, name)
    if found is None:
        advice = (
            f"sum(値[{name}]) のように全てを足すだけの式は、どの順番でも同じ値"
            f"です。値[{name}] - 値[roll({name}, 1)] のように隣どうしを比べる"
            f"か、cumsum(値[{name}]) のように順に足して、並びによって変わる式に"
            "してください。"
        )
    else:
        advice = (
            f"「{found[0]}」の {found[1]} は、dim を書かないと行ではなく最後の"
            f"軸 (横の並び) に働きます。行の並びに働かせるなら、{found[2]} と書"
            "いてください。"
        )

    return advice


def loose_call(
    composition: "Composition", joint: "Joint", batch: Mapping[str, Any],
    name: str
) -> Optional[tuple[str, str, str]]:
    """
    軸が 2 つ以上ある値に, dim を書かずに使った並びの関数を探す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        求める値
    batch: Mapping[str, Any]
        毎回渡す値
    name: str
        渡す値を決める求める値の名前

    Returns
    ----------
    found: Optional[tuple[str, str, str]]
        書いた部分, 関数の名前, 先頭の軸に働く書き方 (無ければ None)
    """
    scope = composition.scope(joint, doubled(batch), generator_of("trial"),
                              samples_of(joint, 0)[0])
    for tree in trees_of(composition):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.func.id not in ALONG or (
                any(item.arg == "dim" for item in node.keywords)
            ) or name not in composition.reached(node.args[0]):
                continue
            try:
                value = compute(node.args[0], scope)
            except FormulaError:
                # 繰り返しの中の値などは, ここだけでは計算できない
                continue
            if isinstance(value, torch.Tensor) and value.ndim > 1:
                fixed = ast.Call(node.func, node.args, [
                    *node.keywords, ast.keyword("dim", ast.Constant(0))
                ])
                return ast.unparse(node), node.func.id, ast.unparse(fixed)

    return None


def trees_of(composition: "Composition") -> Iterable[ast.AST]:
    """
    小さくする式と条件が使う, 全ての構文木を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    trees: Iterable[ast.AST]
        式と, 途中の量の行
    """
    formulas = [term.formula for term in composition.terms.values()]
    used = frozenset().union(*map(composition.uses, formulas))
    trees = [*(formula.tree for formula in formulas),
             *(tree for name, tree in composition.book.rows.items()
               if name in used)]

    return trees
