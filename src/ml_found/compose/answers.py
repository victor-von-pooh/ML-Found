# モデルの値がそのまま正解と比べられている所を探し, モデルが出すべき値を, 正解との差
# を小さくする式から求める部分. 学習の前に, 答えの大きさをそろえるために使う
import ast
import copy
from typing import TYPE_CHECKING, Iterable, NamedTuple, Optional, Union

import torch

from ml_found.compose.flat import ANSWER, Finder, flat_terms
from ml_modelcontrol.formula.compute import Formula, compute, tensor_of
from ml_modelcontrol.formula.scope import Scope

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition

# 値を変えずに, 並べ方だけを変える関数
VIEWS = ("reshape", "transpose")


class AnswerSite(NamedTuple):
    # モデルの値を正解と比べる所. 式の名前, モデルを呼ぶ式, モデルの値を ANSWER に
    # 替えた, 差を 2 乗した式
    term: str
    call: Union[ast.Call, ast.Name]
    square: ast.expr


class Swapped(ast.NodeTransformer):
    def __init__(self, name: str, new: ast.expr):
        # 替える名前と, 替えた後の式を保存
        super(Swapped, self).__init__()
        self.name = name
        self.new = new

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        名前を式に替える関数

        Parameters
        ----------
        node: ast.Name
            式の中の名前

        Returns
        ----------
        tree: ast.expr
            替える名前なら替えた後の式, ほかの名前ならそのまま
        """
        return self.new if node.id == self.name else node


def called_model(
    composition: "Composition", finder: Finder, tree: ast.expr
) -> Optional[tuple[Union[ast.Call, ast.Name], ast.expr]]:
    """
    答えが, モデルの値そのままか, 並べ方だけを変えた値なら, 呼ぶ式を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    finder: Finder
        値が何で変わるかを調べるもの
    tree: ast.expr
        答えの式

    Returns
    ----------
    found: Optional[tuple[Union[ast.Call, ast.Name], ast.expr]]
        モデルを呼ぶ式 (括弧なしで書いたモデルなら名前) と, 答えの式の, 呼ぶ式を
        ANSWER に替えたもの. ほかの計算が入っていれば None
    """
    tree = finder.written(tree)
    models = composition.settings["models"]
    if isinstance(tree, ast.Name):
        return (tree, ast.Name(ANSWER, ast.Load())) if tree.id in models \
            else None
    if isinstance(tree, ast.Call) and tree.func.id in models:
        return tree, ast.Name(ANSWER, ast.Load())
    if isinstance(tree, ast.Subscript):
        inside = "value"
    elif isinstance(tree, ast.Call) and tree.func.id in VIEWS:
        inside = "args"
    else:
        return None
    held = getattr(tree, inside)
    found = called_model(composition, finder,
                         held[0] if inside == "args" else held)
    if found is None:
        return None
    made = copy.copy(tree)
    setattr(made, inside, [found[1], *held[1:]] if inside == "args"
            else found[1])

    return found[0], made


def answers_in(
    composition: "Composition", data: Iterable[str]
) -> dict[str, list[AnswerSite]]:
    """
    モデルの値がそのまま正解と比べられている所を集める関数

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        渡したデータの名前

    Returns
    ----------
    sites: dict[str, list[AnswerSite]]
        モデルの名前から, 正解と比べる所
    """
    data, sites = [*data], {}
    finder = Finder(composition, data)
    for name, term in flat_terms(composition, data).items():
        found = called_model(composition, finder, term.answer)
        if found is None:
            continue
        call, view = found
        square = Swapped(ANSWER, view).visit(copy.deepcopy(term.square))
        owner = call.id if isinstance(call, ast.Name) else call.func.id
        sites.setdefault(owner, []).append(AnswerSite(name, call, square))

    return sites


def wanted(
    formula: Formula, site: AnswerSite, scope: Scope
) -> torch.Tensor:
    """
    1 回分の件で, モデルが出すべき値を計算する関数

    差を 2 乗した式は, モデルの値の 1 つずつについて 2 次式なので, 勾配が 0 になる
    値が正解になる. 正解を並べ替えた式, 一部の列だけを比べる式, 印の付いた所だけを
    比べる式でも, モデルの値と同じ形で求まる

    Parameters
    ----------
    formula: Formula
        正解と比べる式 (値を 1 つの数にする決まりを使う)
    site: AnswerSite
        モデルの値を正解と比べる所
    scope: Scope
        1 回分の値を引く Scope (値は CPU にある)

    Returns
    ----------
    target: torch.Tensor
        モデルの値と同じ形の正解 (倍精度). 正解と比べない所は NaN
    """
    with torch.no_grad():
        answer = tensor_of(compute(site.call, scope))

    # 乱数で作る正解が, 勾配を測る 2 回で違わないように, 同じ所から引く
    drawn = scope.generator
    state = None if drawn is None else drawn.get_state()
    whole, slopes = answer.is_complex(), []
    sizes = [*answer.shape, 2] if whole else [*answer.shape]
    written = copy.copy(formula)
    written.tree = site.square
    try:
        # 300 ほどの正解の, 2 つの勾配の小さい差が消えないように, 倍精度で計算
        for start in (0.0, 1.0):
            held = torch.full(sizes, start, dtype=torch.float64,
                              requires_grad=True)
            with torch.enable_grad():
                scope.values[ANSWER] = torch.view_as_complex(held) if whole \
                    else held
                if state is not None:
                    drawn.set_state(state)
                slope, = torch.autograd.grad(written.value(scope), held)
            slopes.append(slope)
    finally:
        scope.values.pop(ANSWER, None)
    steep = slopes[1] - slopes[0]
    target = torch.where(steep == 0, torch.nan, -slopes[0] / steep)
    if whole:
        target = torch.view_as_complex(target)

    return target
