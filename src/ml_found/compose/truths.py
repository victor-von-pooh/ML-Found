# 学習の後に使う値が, 学習で正解とそのまま比べた値かを見分けて, 定義に残す部分.
# 「mse(予測, target)」を小さくした値なら, 予測と target は同じ単位の同じものなの
# で, 新しいデータに正解があれば, 推論でも誤差を出せる. 温度から求めた流れのよう
# に, 正解と違うものを表す値では, 比べた誤差に意味が無い
#
# 確認の値 (measures) だけで比べている式も含める. 学習では方程式の残差だけを小さく
# し, 測った値との差は確認にだけ使う課題があるため
import ast
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Optional

import torch

from ml_found.compose.flat import ANSWER, GAPS, Finder
from ml_found.compose.photos import dataset_notes, listed
from ml_modelcontrol.formula.compute import Formula

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.uses import Viewer

# データセットの中の, 正解の名前
TRUTHS = ("y", "target")

# 複素数を実部と虚部に分けて比べる式の, 部分を取り出す関数と, つなぐ関数
PARTS, JOIN = ("real", "imag"), "complex"


def add_truth(
    spec: dict, viewer: "Viewer", formula: Formula,
    sources: Mapping[str, Any], lengths: Iterable[tuple[str, str]] = (),
    paired: Iterable[str] = ()
) -> None:
    """
    学習で正解とそのまま比べた値なら, 比べた正解を定義の ui に足す関数

    正解は, データセットの正解の配列か, 1 件に 1 つの数 (表の列など). どちらも無けれ
    ば, 件と組にした数値の配列 (点群の点ごとの値など) を, 別の項目に残す. 前からある項
    目を読む推論の側が, データセットの正解と取り違えないようにするため

    Parameters
    ----------
    spec: dict
        定義 (書き足す)
    viewer: Viewer
        使う値を計算するもの
    formula: Formula
        使う値の式
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前
    lengths: Iterable[tuple[str, str]] = ()
        正解の元の長さのデータと, その正解の, 式の中の名前の組 (read_lengths の結
        果)
    paired: Iterable[str] = ()
        件と組にした数値の配列の, データセットの中の名前 (read_paired の結果)

    Returns
    ----------
    None
    """
    found = compared_data(viewer.composition, formula.tree, viewer.given(),
                          lengths)
    for name, term in found.items():
        source, told = sources.get(name), {"data": name, "compared": term}
        if isinstance(source, str) and is_number(viewer, name):
            # 1 件に 1 つの数は, 正解の配列でなく表の列のことが多い. 推論の側が列を
            # 探せるように, データの中の名前も残す
            told["source"] = source
        elif source not in TRUTHS:
            continue
        spec["ui"] = {**(spec.get("ui") or {}), "truth": told}
        return
    for name, term in found.items():
        source = sources.get(name)
        if isinstance(source, str) and source in paired:
            told = {"data": name, "compared": term, "source": source}
            spec["ui"] = {**(spec.get("ui") or {}), "paired_truth": told}
            return


def read_paired(experiment: Any) -> frozenset[str]:
    """
    件と組にした数値の配列の, データセットの中の名前を返す関数

    Parameters
    ----------
    experiment: Any
        実験

    Returns
    ----------
    names: frozenset[str]
        名前 (説明を読めなければ空)
    """
    info, _ = dataset_notes(experiment)
    names = frozenset(str(item.get("name"))
                      for item in listed(info, "materials")
                      if item.get("kind") == "array")

    return names


def read_lengths(
    experiment: Any, sources: Mapping[str, Any]
) -> frozenset[tuple[str, str]]:
    """
    長さをそろえた正解の, 1 件ごとの元の長さが入ったデータを探す関数

    長さの違う正解は, データの分析の段階が後ろを埋めてそろえ, 元の長さを表の列に
    残す. 列の名前はデータセットの説明に, 式の中の名前は config にある

    Parameters
    ----------
    experiment: Any
        実験
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前

    Returns
    ----------
    lengths: frozenset[tuple[str, str]]
        元の長さのデータと, その正解の, 式の中の名前の組 (長さをそろえていないか,
        説明を読めなければ空)
    """
    info, _ = dataset_notes(experiment)
    side = info
    for key in ("arrays", "target", "fitted"):
        side = side.get(key) if isinstance(side, Mapping) else None
    column = side.get("column") if isinstance(side, Mapping) else None
    places = [f"{item.get('name')}.{column}"
              for item in listed(info, "materials")
              if column and item.get("kind") == "table"]
    truths = [name for name, source in sources.items() if source in TRUTHS]
    lengths = frozenset((name, truth) for name, source in sources.items()
                        if isinstance(source, str) and source in places
                        for truth in truths)

    return lengths


def is_number(viewer: "Viewer", name: str) -> bool:
    """
    1 件に 1 つの数のデータかを返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        渡したデータの名前

    Returns
    ----------
    number: bool
        1 件の形が (1,) なら True
    """
    data = viewer.data
    value = None if data is None else data.tensors.get(name)
    number = isinstance(value, torch.Tensor) and value.shape[1:] == (1,)

    return number


def compared_data(
    composition: "Composition", tree: ast.expr, data: Iterable[str],
    lengths: Iterable[tuple[str, str]] = ()
) -> dict[str, str]:
    """
    式の値と, そのまま比べているデータを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tree: ast.expr
        値の式
    data: Iterable[str]
        渡したデータの名前
    lengths: Iterable[tuple[str, str]] = ()
        正解の元の長さのデータと, その正解の名前の組

    Returns
    ----------
    found: dict[str, str]
        データの名前から, 比べている式の名前 (小さくする式を先に, 確認の値を後に
        調べ, 初めに見つけたもの)
    """
    data = {*data}
    finder = Finder(composition, data)
    whole = finder.written(tree)
    found = {name: term for (name, part), term in sides_of(
        finder, whole, lengths
    ).items() if part is None}

    # 実部と虚部を別々に比べて, つないだ値. 両方を比べていれば, 値の全体を比べた
    # ことになる
    if isinstance(whole, ast.Call) and whole.func.id == JOIN and (
        len(whole.args) == len(PARTS)
    ):
        real, imag = (sides_of(finder, side, lengths) for side in whole.args)
        for (name, part), term in real.items():
            if part == PARTS[0] and (name, PARTS[1]) in imag:
                found.setdefault(name, term)
    found = {name: term for name, term in found.items() if name in data}

    return found


def sides_of(
    finder: Finder, tree: ast.expr, lengths: Iterable[tuple[str, str]] = ()
) -> dict[tuple[str, Optional[str]], str]:
    """
    式の値と差を取っているデータを, 小さくする式と確認の値から探す関数

    Parameters
    ----------
    finder: Finder
        差の式の, 答えの側を見分けるもの
    tree: ast.expr
        値の式
    lengths: Iterable[tuple[str, str]] = ()
        正解の元の長さのデータと, その正解の名前の組

    Returns
    ----------
    found: dict[tuple[str, Optional[str]], str]
        データの名前と, 比べた部分 (real か imag. 全体なら None) から, 比べている
        式の名前
    """
    composition = finder.composition
    wanted, found = ast.dump(finder.written(tree)), {}
    formulas = {**{name: term.formula
                   for name, term in composition.terms.items()},
                **composition.measures}
    for name, formula in formulas.items():
        # 向きを比べる式 (以上, 以下) には, 正解が無い
        flat = None if formula.relation is not None else (
            finder.find(formula.tree)
        )
        if flat is None or ast.dump(finder.written(flat.answer)) != wanted:
            continue
        for target in facing(finder, flat.tree):
            # 印や重みのデータも使う差は除く. 印の無い所の値は決まらないので, 全
            # 体を比べた誤差には意味が無い. 長さをそろえるために埋めた所を除く印
            # は別. 埋めた所は元の正解に無いので, 元の正解の全体と比べている
            used = finder.composition.reached(flat.tree) - {
                ANSWER, target[0], *(name for name, truth in lengths
                                     if truth == target[0])
            }
            if not used & (finder.moving | finder.learned):
                found.setdefault(target, name)

    return found


def facing(
    finder: Finder, tree: ast.expr
) -> Iterator[tuple[str, Optional[str]]]:
    """
    差の片側が答えだけのときの, もう片側のデータを順に返す関数

    Parameters
    ----------
    finder: Finder
        途中の量の名前を, その式に替えるもの
    tree: ast.expr
        答えを ANSWER に替えた式

    Yields
    ----------
    target: tuple[str, Optional[str]]
        データの名前と, 比べた部分 (real か imag. 全体なら None). 計算を足した側
        は, 答えと同じ単位の正解ではないので返さない
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id in GAPS:
            sides = node.args[:2]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            sides = [node.left, node.right]
        else:
            continue
        if ANSWER not in [
            side.id for side in sides if isinstance(side, ast.Name)
        ]:
            continue
        for side in map(finder.written, sides):
            part = None
            if isinstance(side, ast.Call) and side.func.id in PARTS and (
                len(side.args) == 1
            ):
                part, side = side.func.id, finder.written(side.args[0])
            if isinstance(side, ast.Name) and side.id != ANSWER and (
                side.id in finder.moving
            ):
                yield side.id, part
