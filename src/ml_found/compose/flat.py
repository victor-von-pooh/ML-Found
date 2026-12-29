# いつも平均を答えたときの値を計算する部分. 学習する前のモデルの答えは正解の平均
# から離れているので, どの件にも平均を答えるだけのモデルになっても, 学習する前よ
# り良い値になる. 平均を答えたときの値と比べると, 受け取った値から答えを読み取れ
# たかが分かる
#
# 計算するのは, 正解との差を小さくする式だけ. 差の片側を, 学習するモデルか求める
# 値から件ごとに計算し, もう片側 (正解) を, データか乱数だけから計算する式がこれに
# 当たる. 報酬や物理の方程式には正解が無いので, 計算しない
#
# 平均は, 1 件の中の場所ごと (画像なら画素ごと, 波形なら刻みごと) に, 件で取る.
# どの件にも同じ絵を答えるモデルを見分けるため. 全体で 1 つの平均を答えるより, 値
# は小さい
#
# 件ごとの印や重みを掛けた式では, 平均にも同じ印と重みを使う. 式の中の答えを, ど
# の件でも同じ値に替えて, 式を最も小さくする値を求めれば, 印と重みの付いた平均に
# なる. 差の 2 乗の式は場所ごとの 2 次式なので, 2 つの値での勾配から 1 回で決まる.
# 差の絶対値の式も, 平均は 2 乗に替えた式から求める
#
# 正解は一度に全てを持たず, 学習と同じ件数ずつ計算して足す
import ast
import copy
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Mapping, NamedTuple, Optional
)

import torch

from ml_found.compose.parts import batch_count
from ml_found.compose.results import measured_epoch
from ml_found.experiment.results import save_evaluation
from ml_found.utils.batch import move_to_device
from ml_modelcontrol.formula.compute import Formula, compute, tensor_of
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import DRAWS, FormulaError

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 答えの代わりに置く名前 (式の名前には書けない字を使うので, 書いた名前と重ならな
# い)
ANSWER = "<いつも同じ答え>"

# 差を小さくする関数
GAPS = ("mse", "mae", "huber")

# 差の 2 乗の平均が, 正解の 2 乗の平均のこの割合より小さい式は計算しない. 正解が
# どの件もほとんど同じ (散らばりが大きさの 0.1% より小さい) で, 平均を答えたとき
# の値がほぼ 0 になり, 比べると大きく揺れるため
SPREAD = 1e-6


class FlatTerm(NamedTuple):
    # 答えを ANSWER に替えた式と, 平均を求めるための, 差を 2 乗した式と, 替える前
    # の答え
    tree: ast.expr
    square: ast.expr
    answer: ast.expr


class Finder:
    def __init__(self, composition: "Composition", data: Iterable[str]):
        # 並べた行と, 学習で変わる名前, 件ごとに変わる名前を保存. 固定したモデル
        # の出力は, 正解にも使えるので除く. 1 件ごとに求める値は, どちらにも入る
        self.composition = composition
        models = composition.settings["models"]
        self.learned = {
            *composition.settings["unknowns"],
            *(name for name in models if not models[name].get("frozen"))
        }
        self.moving = {*composition.places, *data, *DRAWS}
        self.each = {*composition.each_names}

    def is_learned(self, tree: ast.AST) -> bool:
        """
        学習で変わる値かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の一部

        Returns
        ----------
        learned: bool
            モデルか求める値を使うか
        """
        return bool(self.composition.reached(tree) & self.learned)

    def is_moving(self, tree: ast.AST) -> bool:
        """
        件ごとに変わる値かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の一部

        Returns
        ----------
        moving: bool
            範囲の点, データ, 乱数, 1 件ごとに求める値のどれかを使うか
        """
        used = self.composition.reached(tree)

        return bool(used & (self.moving | self.each))

    def written(self, tree: ast.expr) -> ast.expr:
        """
        途中の量の名前を, その式に替えて返す関数

        Parameters
        ----------
        tree: ast.expr
            式の一部

        Returns
        ----------
        tree: ast.expr
            名前なら, その行の式. 繰り返しの状態と, 乱数をその場で引く行は, 名
            前のまま (式に替えると, ほかの所と違う乱数を引く)
        """
        rows = self.composition.book.rows
        while isinstance(tree, ast.Name) and tree.id in rows:
            row = rows[tree.id]
            if any(isinstance(node, ast.Call) and node.func.id in DRAWS
                   for node in ast.walk(row)):
                break
            tree = row

        return tree

    def find(self, tree: ast.expr) -> Optional[FlatTerm]:
        """
        正解との差を小さくする式の, 答えを替えた式を作る関数

        Parameters
        ----------
        tree: ast.expr
            小さくする式か, その一部. 平均と合計と平方根, 学習で変わらない値を掛
            けるか割る計算, where の内側をたどる

        Returns
        ----------
        found: Optional[FlatTerm]
            答えを替えた式 (正解との差を小さくする式でなければ None)
        """
        tree = self.written(tree)
        if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Pow):
            power = tree.right
            if isinstance(power, ast.Constant) and power.value == 2:
                return self.inner(tree.left, lambda gap: ast.BinOp(
                    gap, ast.Pow(), ast.Constant(2)
                ), None)
            return None
        inside = self.weighed(tree)
        if inside is not None:
            return self.wrapped(self.find(inside), tree, inside)
        if not isinstance(tree, ast.Call) or not tree.args:
            return None
        name, first = tree.func.id, tree.args[0]
        if name in GAPS:
            return self.sided(*tree.args[:2], lambda answer, target, square: (
                called("mse" if square else name, [answer, target])
            ))
        if name in ("mean", "sum"):
            return self.wrapped(self.find(first), tree, first)
        if name == "sqrt":
            found = self.find(first)
            return None if found is None else found._replace(
                tree=replaced(tree, first, found.tree)
            )
        if name in ("abs", "norm"):
            return self.inner(tree, lambda gap: gap, 2)

        return None

    def weighed(self, tree: ast.expr) -> Optional[ast.expr]:
        """
        学習で変わらない値を掛けるか割った式と, where の, 内側を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の一部

        Returns
        ----------
        inside: Optional[ast.expr]
            学習で変わる方 (どちらでもなければ None)
        """
        inside = None
        if isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Mult, ast.Div)
        ):
            if not self.is_learned(tree.right):
                inside = tree.left
            elif isinstance(tree.op, ast.Mult) and (
                not self.is_learned(tree.left)
            ):
                inside = tree.right
        elif isinstance(tree, ast.Call) and tree.func.id == "where":
            changed = [item for item in tree.args if self.is_learned(item)]
            if len(changed) == 1 and changed[0] is not tree.args[0]:
                inside = changed[0]

        return inside

    def wrapped(
        self, found: Optional[FlatTerm], tree: ast.expr, inside: ast.expr
    ) -> Optional[FlatTerm]:
        """
        内側の式を替えた結果を, 外側の計算に戻す関数

        Parameters
        ----------
        found: Optional[FlatTerm]
            内側の結果
        tree: ast.expr
            外側の計算
        inside: ast.expr
            tree の中の, 内側の式

        Returns
        ----------
        found: Optional[FlatTerm]
            外側の計算も付けた結果 (内側が None なら None)
        """
        if found is None:
            return None
        whole = FlatTerm(replaced(tree, inside, found.tree),
                         replaced(tree, inside, found.square), found.answer)

        return whole

    def inner(
        self, tree: ast.expr, close: Callable[[ast.expr], ast.expr],
        power: Optional[int]
    ) -> Optional[FlatTerm]:
        """
        大きさか 2 乗を取る差の, 答えを替えた式を作る関数

        Parameters
        ----------
        tree: ast.expr
            差か, 差の大きさ (abs か norm). 学習で変わらない値を掛けた差と, 差に
            名前を付けた行もたどる
        close: Callable[[ast.expr], ast.expr]
            替えた式に, 外側の計算を付ける関数
        power: Optional[int]
            平均を求める式で, 足りない累乗 (足りていれば None)

        Returns
        ----------
        found: Optional[FlatTerm]
            答えを替えた式 (差でなければ None)
        """
        tree = self.written(tree)
        found, inside = None, self.weighed(tree)
        if isinstance(tree, ast.Call) and tree.func.id in ("abs", "norm"):
            inside = tree.args[0]
        if inside is not None:
            found = self.wrapped(
                self.inner(inside, lambda gap: gap, None), tree, inside
            )
        elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Sub):
            found = self.sided(
                tree.left, tree.right,
                lambda left, right, _: ast.BinOp(left, ast.Sub(), right)
            )
        if found is None:
            return None
        square = close(found.square)
        if power is not None:
            square = ast.BinOp(square, ast.Pow(), ast.Constant(power))
        whole = FlatTerm(close(found.tree), square, found.answer)

        return whole

    def sided(
        self, left: ast.expr, right: ast.expr, join: Callable[..., ast.expr]
    ) -> Optional[FlatTerm]:
        """
        差の両側から, 答えの側を見分けて替える関数

        Parameters
        ----------
        left: ast.expr
            差の左側
        right: ast.expr
            差の右側
        join: Callable[..., ast.expr]
            左側, 右側, 平均を求める式かから, 差の式を作る関数

        Returns
        ----------
        found: Optional[FlatTerm]
            答えを替えた式. 片側だけが学習で変わり, 両側とも件ごとに変わるとき
            だけ. 件ごとに変わらない答え (求める点と, データの点との差など) は,
            初めからいつも同じ値を答えるので除く
        """
        flags = [self.is_learned(side) for side in (left, right)]
        if sum(flags) != 1 or not (
            self.is_moving(left) and self.is_moving(right)
        ):
            return None
        answer, target = (left, right) if flags[0] else (right, left)

        # 正解にも掛けた印は, 替えた後も答えに掛ける. 印の無い所の答えが 0 のまま
        # になる
        marks = self.marks_of(target)
        swapped, held = self.unmarked(answer, marks)
        sides = (swapped, right) if flags[0] else (left, swapped)
        found = FlatTerm(join(*sides, False), join(*sides, True), held)

        return found

    def marks_of(self, tree: ast.expr) -> set[str]:
        """
        正解に掛けた値と, where の条件を返す関数

        Parameters
        ----------
        tree: ast.expr
            正解の式

        Returns
        ----------
        marks: set[str]
            式の書き方 (ast.dump)
        """
        tree = self.written(tree)
        marks, inside = set(), []
        if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
            inside = [tree.left, tree.right]
            marks = {ast.dump(item) for item in inside}
        elif isinstance(tree, ast.Call) and tree.func.id == "where":
            inside = tree.args[1:]
            marks = {ast.dump(tree.args[0])}
        marks = marks.union(*(self.marks_of(item) for item in inside))

        return marks

    def unmarked(
        self, tree: ast.expr, marks: set[str]
    ) -> tuple[ast.expr, ast.expr]:
        """
        正解にも掛けた印を残して, 答えを ANSWER に替える関数

        Parameters
        ----------
        tree: ast.expr
            答えの側の式
        marks: set[str]
            正解に掛けた値と, where の条件

        Returns
        ----------
        swapped: ast.expr
            替えた式
        answer: ast.expr
            替える前の答え
        """
        found = self.written(tree)
        inside = self.weighed(found)
        if inside is not None:
            mark = found.args[0] if isinstance(found, ast.Call) else (
                found.right if inside is found.left else found.left
            )
            if ast.dump(mark) in marks:
                swapped, answer = self.unmarked(inside, marks)
                return replaced(found, inside, swapped), answer

        return ast.Name(ANSWER, ast.Load()), tree


def called(name: str, args: list[ast.expr]) -> ast.Call:
    """
    関数を呼ぶ式を作る関数

    Parameters
    ----------
    name: str
        関数の名前
    args: list[ast.expr]
        引数

    Returns
    ----------
    tree: ast.Call
        式
    """
    return ast.Call(ast.Name(name, ast.Load()), args, [])


def replaced(
    tree: ast.expr, inside: ast.expr, new: ast.expr
) -> ast.expr:
    """
    計算の内側の式だけを替えた, 新しい式を作る関数

    Parameters
    ----------
    tree: ast.expr
        計算 (書き換えない)
    inside: ast.expr
        tree がじかに持つ内側の式
    new: ast.expr
        替える式

    Returns
    ----------
    made: ast.expr
        替えた式
    """
    made = copy.copy(tree)
    if isinstance(made, ast.BinOp):
        side = "left" if made.left is inside else "right"
        setattr(made, side, new)
    else:
        made.args = [new if item is inside else item for item in made.args]

    return made


class Mean:
    def __init__(self, term: FlatTerm, formula: Formula):
        # 答えを替えた式と, 元の式 (値を 1 つの数にする決まりを使う) を保存
        self.term = term
        self.formula = formula

        # 件の軸と, 答えの型と機器を保存 (初めの 1 回分で決める)
        self.axis = 0
        self.dtype = torch.float32
        self.device = torch.device("cpu")

        # 答えの代わりの値を 0 と 1 にしたときの, 勾配の合計を保存. 最後の軸は,
        # 複素数なら実部と虚部, 実数なら大きさ 1. 倍精度を使えない機器があるの
        # で, CPU に置く
        self.slopes: list[torch.Tensor] = []

        # 平均を答えたときの, 式の値と, 差の 2 乗と, 0 を答えたときの差の 2 乗の
        # 合計を保存 (件数を掛けて足す)
        self.value = self.gap = self.whole = 0.0

    def begin(self, answer: torch.Tensor, size: int) -> None:
        """
        答えの形から, 件の軸を決める関数

        Parameters
        ----------
        answer: torch.Tensor
            初めの 1 回分の答え
        size: int
            件数

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            件数と同じ大きさの軸が無いか, 答えが整数の場合
        """
        sizes = [*answer.shape]
        if size not in sizes or not (
            answer.is_floating_point() or answer.is_complex()
        ):
            raise FormulaError("いつも同じ答えを作れません。")
        self.axis = sizes.index(size)
        sizes[self.axis] = 1
        self.dtype, self.device = answer.dtype, answer.device
        parts = 2 if answer.is_complex() else 1
        self.slopes = [torch.zeros([*sizes, parts], dtype=torch.float64)
                       for _ in range(2)]

    def learn(self, scope: Scope, size: int) -> None:
        """
        平均を求めるために, 1 回分の件の勾配を足す関数

        Parameters
        ----------
        scope: Scope
            1 回分の値を引く Scope
        size: int
            件数

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            答えの形に件の軸が無いか, 替えた式を計算できない場合
        """
        if not self.slopes:
            self.begin(tensor_of(compute(self.term.answer, scope)), size)
        for index in range(2):
            held = torch.full(self.slopes[index].shape, float(index),
                              device=self.device, requires_grad=True)
            with torch.enable_grad():
                value = self.measured(self.term.square, scope, held, size)
                slope, = torch.autograd.grad(value, held, retain_graph=True)
            self.slopes[index] += size * slope.cpu().double()

    def add(self, scope: Scope, size: int) -> None:
        """
        平均を答えたときの, 1 回分の件の値を足す関数

        Parameters
        ----------
        scope: Scope
            1 回分の値を引く Scope
        size: int
            件数

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            替えた式を計算できない場合と, 平均が数にならない場合
        """
        # 場所ごとの 2 次式の, 勾配が 0 になる値. どの件にも印の無い場所は, 何を
        # 答えても式の値が変わらないので 0 にする
        first, second = self.slopes
        steep = second - first
        held = torch.where(steep == 0, 0.0, -first / steep)
        if not torch.isfinite(held).all():
            raise FormulaError("正解の平均を計算できません。")
        held = held.float().to(self.device)
        zero = torch.zeros_like(held)
        with torch.no_grad():
            self.value += size * float(
                self.measured(self.term.tree, scope, held, size)
            )
            self.gap += size * float(
                self.measured(self.term.square, scope, held, size)
            )
            self.whole += size * float(
                self.measured(self.term.square, scope, zero, size)
            )

    def measured(
        self, tree: ast.expr, scope: Scope, held: torch.Tensor, size: int
    ) -> torch.Tensor:
        """
        どの件にも同じ値を答えたときの, 式の値を計算する関数

        Parameters
        ----------
        tree: ast.expr
            答えを ANSWER に替えた式
        scope: Scope
            1 回分の値を引く Scope
        held: torch.Tensor
            1 件分の答え (最後の軸は slopes と同じ)
        size: int
            件数

        Returns
        ----------
        value: torch.Tensor
            1 つの数
        """
        answer = held[..., 0]
        if held.shape[-1] == 2:
            answer = torch.view_as_complex(held)
        sizes = [*answer.shape]
        sizes[self.axis] = size

        # 正解をその場の乱数で作る式でも, いつも同じ正解と比べる
        state = None if scope.generator is None else (
            scope.generator.get_state()
        )
        scope.values[ANSWER] = answer.to(self.dtype).expand(sizes)
        written = copy.copy(self.formula)
        written.tree = tree
        try:
            value = written.value(scope)
        finally:
            del scope.values[ANSWER]
            if state is not None:
                scope.generator.set_state(state)

        return value


def flat_terms(
    composition: "Composition", data: Iterable[str]
) -> dict[str, FlatTerm]:
    """
    いつも平均を答えたときの値を計算できる式を選ぶ関数

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        データの名前

    Returns
    ----------
    terms: dict[str, FlatTerm]
        式の名前から, 答えを替えた式
    """
    finder = Finder(composition, data)
    found = {name: finder.find(term.formula.tree)
             for name, term in composition.terms.items()
             if term.formula.relation is None}
    terms = {name: item for name, item in found.items() if item is not None}

    return terms


def flat_values(
    composition: "Composition", joint: "Joint", loader: Iterable, split: str,
    device: torch.device, data: Iterable[str]
) -> tuple[dict[str, float], int]:
    """
    1 つの分割で, いつも平均を答えたときの式の値を計算する関数

    平均は, 測る分割の正解から取る. 式の値と比べられるように, 乱数は学習の後に式
    の値を測ったときと同じものを引く. 学習と同じ件数ずつ計算し, 値は平均する

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習を終えたモデルと求める値. 乱数を引く順番をそろえるときと, 答えの形を
        調べるときだけに使う
    loader: Iterable
        分割の値を順に返すもの
    split: str
        分割の名前
    device: torch.device
        計算する機器
    data: Iterable[str]
        データの名前

    Returns
    ----------
    values: dict[str, float]
        式の名前から値. 正解との差を小さくする式でないもの, 答えの形から件の軸
        が分からないもの, 正解がどの件もほとんど同じものは入れない
    count: int
        件数
    """
    terms = flat_terms(composition, data)
    if not terms:
        return {}, 0
    joint.eval()
    drawn = any(composition.reached(term.formula.tree) & {*DRAWS}
                for term in composition.terms.values())
    means = {name: Mean(term, composition.terms[name].formula)
             for name, term in terms.items()}
    count = 0
    for last in (False, True):
        generator, count = composition.generator(split), 0
        for batch in loader:
            batch = move_to_device(batch, device)
            size = batch_count(batch)
            count += size
            with torch.set_grad_enabled(composition.sloped):
                made = composition.prepared(joint, batch, generator)
                scope = composition.scope(joint, made, generator)
                if drawn:
                    composition.losses(scope)

                for name in [*means]:
                    given = composition.scope_of(name, scope)
                    try:
                        if last:
                            means[name].add(given, size)
                        else:
                            means[name].learn(given, size)
                    except FormulaError:
                        del means[name]
    values = {name: mean.value / count for name, mean in means.items()
              if mean.gap > SPREAD * mean.whole}

    return values, count


def save_flat(
    composer: "Composer", loaders: Mapping[str, Any], split: str,
    after: Mapping[str, float], data: Iterable[str],
    epoch: Optional[int] = None
) -> None:
    """
    いつも平均を答えたときの値を, 学習した後の値と並べて実験に残す関数

    正解との差を小さくする式が無い課題では, 何も残さない

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    loaders: Mapping[str, Any]
        分割の名前から, 値を順に返すもの
    split: str
        学習した後の式の値を測った分割
    after: Mapping[str, float]
        その分割で測った, 式の名前から値
    data: Iterable[str]
        データの名前
    epoch: Optional[int] = None
        測った重みのエポック (None なら最良の時点)

    Returns
    ----------
    None
    """
    # 検証の分割と学習のデータの値は, 重みを残したエポックの記録から取る. 学習の
    # 後に答えを替えたときは, 記録の値と違うので並べない
    best, data = measured_epoch(composer, epoch), [*data]
    record = {} if epoch is not None else next(
        (item for item in composer.history.records if item["epoch"] == best),
        {}
    )
    rows = []
    for part in dict.fromkeys(("valid", split)):
        values = after if part == split else {
            name.removeprefix(f"{part}/"): value
            for name, value in record.items() if name.startswith(f"{part}/")
        }
        if not values or part not in loaders:
            continue
        try:
            flat, count = flat_values(
                composer.composition, composer.model, loaders[part], part,
                composer.device, data
            )
        except Exception as error:
            # 測れなくても, 終わった学習の結果は残す
            composer.logger.warning(
                "いつも平均を答えたときの値を測れませんでした: "
                f"{type(error).__name__}: {error}"
            )
            return
        rows += [
            {"name": name, "split": part, "count": count,
             "value": values[name], "flat": value}
            for name, value in flat.items() if values.get(name) is not None
        ]
    if not rows:
        return
    rows += [
        {"name": name, "split": "train", "count": None,
         "value": record[f"train/{name}"], "flat": None}
        for name in dict.fromkeys(row["name"] for row in rows)
        if record.get(f"train/{name}") is not None
    ]
    save_evaluation(
        composer.experiment, "flat", rows, split, epoch=best,
        title="いつも平均を答えたときとの比べ",
        description="受け取った値を見ずに、いつも平均を答えたときの式の値 "
                    "(flat) と、学習した後の値 (value)。flat は、その分割の正"
                    "解を、1 件の中の場所ごと (画像なら画素ごと、波形なら刻み"
                    "ごと) に件で平均し、どの件にもその平均を答えたときの値。"
                    "件ごとの印や重みを掛けた式では、平均にも同じ印と重みを使"
                    "う。train の value は、学習しながら測った値。count は件数"
    )
