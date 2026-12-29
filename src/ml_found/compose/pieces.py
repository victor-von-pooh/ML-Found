# 測る式の中で, 1 件ごとに決まる部分と, 全件が必要な部分を見分ける. データは
# 何件かずつに分けて計算するので, 全件が必要な部分 (合計, 最大, 相関など) を
# そのまま計算すると, 分けた 1 回分の値になってしまう
import ast
import copy
from typing import Any, Callable, Iterable, Mapping, Optional, Union

from ml_modelcontrol.formula.book import STEP, Loop
from ml_modelcontrol.formula.compute import compute, tensor_of
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import (
    FormulaError, constant_number, formula_names, option_value
)

# 件に依らない値, 全件が必要な値, 1 回に渡した中での位置を指す番号の印. 1 件
# ごとに決まる値は, 件が並ぶ軸の番号で表す. 位置を指す番号 (つなげたグラフの
# 辺の両端など) は, 1 回ごとの値をつなげると別の所を指すので分ける
FIXED, WHOLE, PLACE = "fixed", "whole", "place"

# 位置ごとに計算する関数
EACH = (
    "abs", "sqrt", "exp", "log", "sin", "cos", "tan", "atan2", "sinh", "cosh",
    "tanh", "sigmoid", "relu", "softplus", "cdf", "sign", "round", "floor",
    "ceil", "int", "clip", "where", "real", "imag", "conj", "angle", "complex",
    "polar", "stop", "noise", "uniform_noise"
)

# 1 つの軸をまとめて無くす関数 (軸を書かなければ全ての値をまとめる.
# keepdim=True と書いた軸は, 長さ 1 で残る)
REDUCERS = ("mean", "sum", "prod", "max", "min", "var", "std", "norm",
            "logsumexp", "count", "argmax", "argmin")

# 1 つの軸に沿って計算し, 軸の数は変えない関数 (書かなければ最後の軸. blur だけ
# は, 書かなければ最後の 2 つか 3 つの軸)
ALONG = ("softmax", "log_softmax", "roll", "diff", "cumsum", "cumprod",
         "sort", "argsort", "fft", "ifft", "blur")

# 最後の軸か, 最後の 2 つの軸だけを使う関数と, 使う軸の数
LAST = {"cosine": 1, "cross": 1, "pick": 1, "stft": 1, "istft": 2, "fft2": 2,
        "ifft2": 2, "transpose": 2, "trace": 2, "det": 2, "logdet": 2,
        "inv": 2, "expm": 2}

# 写真の画素を通る光線の関数に渡す画像, カメラの位置, レンズ, 画素の番号の, 1 件
# 分の軸の数 (これより軸が多ければ, 前の軸に件が並ぶ)
RAYS = (3, 2, 1, 1)

# 点の集まりを比べる関数 (最後の 2 つの軸が点の数と座標. これより軸が多ければ, 前
# の軸に件が並ぶ)
CLOUDS = ("dist", "chamfer")

# 番号が同じ値をまとめる関数
GATHERERS = ("sum_at", "min_at", "max_at")

Side = Union[int, str]


class Coupled(Exception):
    # 微分や繰り返しの中に全件をまとめる計算があり, 部分に分けられない式
    pass


class Reader:
    # 式のそれぞれの部分が, 件に依らないか, 1 件ごとに決まるか, 全件が必要か
    # を, 1 回分の値で計算しながら調べる部分. 上に無い関数は, 全件が必要と
    # みなす (つなげる値は増えるが, 間違った値にはならない)
    def __init__(
        self, scope: Scope, rows: Iterable[str],
        sides: Optional[Mapping[str, Side]] = None,
        numbered: Iterable[str] = ()
    ):
        # 名前から値を引く Scope と, 件ごとに値が変わる名前と, そのうちの, 1 回
        # に渡した中での位置を指す番号の名前を保存
        self.scope = scope
        self.rows = frozenset(rows)
        self.numbered = frozenset(numbered)

        # 調べた結果と計算した値を, 式の文字ごとに保存 (始めから結果が
        # 決まっている名前は, その先をたどらない)
        self.sides = dict(sides or {})
        self.values: dict = {}
        self.held = frozenset(self.sides)
        self.moving = self.rows | {name for name, side in self.sides.items()
                                   if side != FIXED}

    def side(self, tree: ast.expr) -> Side:
        """
        式の値が, 件にどう依るかを返す関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        side: Side
            FIXED, WHOLE, PLACE か, 件が並ぶ軸の番号

        Raises
        ----------
        Coupled
            部分に分けられない式の場合
        """
        text = ast.unparse(tree)
        if text not in self.sides:
            self.sides[text] = self.read(tree)

        return self.sides[text]

    def value(self, tree: ast.expr) -> Any:
        """
        式の値を, 計算した部分を使い回して計算する関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        value: Any
            値
        """
        text = ast.unparse(tree)
        if text not in self.values:
            given: dict = {}
            if not is_call(tree, "at"):
                tree = replaced(tree, lambda part: self.kept(part, given))
            self.values[text] = compute(
                tree, self.scope.child(given) if given else self.scope
            )

        return self.values[text]

    def kept(self, part: ast.expr, given: dict) -> ast.expr:
        """
        式の一部を, 計算した値の名前に替える関数

        Parameters
        ----------
        part: ast.expr
            式の一部
        given: dict
            名前から値. 計算した値を書き加える

        Returns
        ----------
        name: ast.expr
            名前 (名前と数はそのまま)
        """
        if isinstance(part, (ast.Name, ast.Constant)):
            return part
        name = named(part)
        given[name.id] = self.value(part)

        return name

    def read(self, tree: ast.expr) -> Side:
        """
        式の種類ごとの決まりで, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        side: Side
            FIXED, WHOLE か, 件が並ぶ軸の番号
        """
        if isinstance(tree, ast.Constant):
            return FIXED
        if isinstance(tree, ast.Name):
            return self.read_name(tree.id)
        if is_call(tree, "at"):
            return self.read_at(tree)
        sides = [self.side(part) for part in parts_of(tree)]
        if is_call(tree, "d"):
            return self.read_slope(sides)
        if all(side == FIXED for side in sides):
            return FIXED
        if not isinstance(tree, ast.Subscript):
            for part, side in zip(parts_of(tree), sides):
                if side not in (FIXED, WHOLE):
                    check_single(ast.unparse(part), self.value(part))
        if WHOLE in sides:
            side = WHOLE
        elif PLACE in sides:
            side = self.read_place(tree, sides)
        elif isinstance(tree, ast.Subscript):
            side = self.read_index(tree)
        elif isinstance(tree, ast.Call):
            side = self.read_call(tree, sides)
        elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.MatMult):
            side = self.read_product(tree)
        else:
            side = self.read_each(tree)
        if side == WHOLE and isinstance(tree, ast.Subscript):
            self.check_numbers(tree)

        return side

    def read_name(self, name: str) -> Side:
        """
        名前の値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        side: Side
            FIXED, WHOLE か, 件が並ぶ軸の番号
        """
        book = self.scope.book
        if name in self.rows:
            side = PLACE if name in self.numbered else 0
        elif name not in book:
            # 無い名前なら, ここで使える名前を伝えて止まる
            self.scope[name]
            side = FIXED
        elif not book.reach(name, self.held) & self.moving:
            side = FIXED
        elif name in book.rows:
            side = self.side(book.rows[name])
        elif name in book.owners:
            side = self.read_loop(book.owners[name])[name]
        else:
            side = model_side([self.side(item)
                               for item in inputs_of(name, self.scope)])

        return side

    def read_loop(self, loop: Loop) -> dict[str, Side]:
        """
        繰り返しの状態が, 件にどう依るかを調べる関数

        数で始めた状態も, 件に依る値を足すと件に依る値になるので, 結果が
        変わらなくなるまで進めて調べる

        Parameters
        ----------
        loop: Loop
            繰り返し

        Returns
        ----------
        sides: dict[str, Side]
            状態の名前から, FIXED か件が並ぶ軸の番号

        Raises
        ----------
        Coupled
            繰り返しの中に, 全件をまとめる計算がある場合
        """
        sides = {name: self.side(tree) for name, tree in loop.starts.items()}
        values = {name: tensor_of(self.value(tree))
                  for name, tree in loop.starts.items()}
        while True:
            inner = Reader(self.scope.child({**values, STEP: 0}), self.rows,
                           {**sides, STEP: FIXED}, self.numbered)
            found = {name: inner.side(tree)
                     for name, tree in loop.nexts.items()}
            kinds = {name: {sides[name], found[name]} - {FIXED}
                     for name in sides}
            if any(kind & {WHOLE, PLACE} or len(kind) > 1
                   for kind in kinds.values()):
                raise Coupled()
            merged = {name: next(iter(kind), FIXED)
                      for name, kind in kinds.items()}
            if merged == sides:
                break
            values = {name: tensor_of(inner.value(tree))
                      for name, tree in loop.nexts.items()}
            sides = merged

        # 時刻の軸が前に付くので, 件の軸は 1 つ後ろになる
        sides = {name: side if side == FIXED else side + 1
                 for name, side in sides.items()}

        return sides

    def read_at(self, tree: ast.Call) -> Side:
        """
        at で場所を替えた値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            at の式

        Returns
        ----------
        side: Side
            FIXED か, 件が並ぶ軸の番号

        Raises
        ----------
        Coupled
            全件が必要な値の場合, 件とは別の点の並びを渡した場合と, 件に依る
            式で繰り返しの状態を替える場合
        """
        book = self.scope.book
        needed = {found for name in formula_names(tree.args[0])
                  for found in book.reach(name, self.held)}
        # 状態を 1 歩分の値に替えると軸の数が変わり, 替える前の値では件の並ぶ
        # 軸を調べられない. 歩の番号は, 替える前の値が無い
        if needed & self.moving and any(
            (item.arg in book.owners or item.arg == STEP)
            and item.arg not in self.scope.values
            for item in tree.keywords
        ):
            raise Coupled()
        side = self.side(tree.args[0])
        places = [item.value for item in tree.keywords]
        single = all(
            self.side(place) == side or self.side(place) == FIXED
            and tensor_of(self.value(place)).numel() == 1 for place in places
        )
        if side == WHOLE or not single:
            raise Coupled()

        return side

    def read_slope(self, sides: list) -> Side:
        """
        d で微分した値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        sides: list
            微分する値と, 微分する名前を調べた結果

        Returns
        ----------
        side: Side
            FIXED か 0

        Raises
        ----------
        Coupled
            全件の値の微分と, どの件でも同じ値による微分の場合
        """
        side, *places = sides
        if set(sides) == {FIXED}:
            return FIXED
        if side not in (FIXED, 0) or set(places) != {0}:
            raise Coupled()

        return 0

    def read_each(self, tree: ast.expr) -> Side:
        """
        位置ごとに計算した値の, 件が並ぶ軸を調べる関数

        形の違う値は後ろの軸からそろえて広げるので, 後ろから数えて比べる

        Parameters
        ----------
        tree: ast.expr
            位置ごとに計算する式

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (そろわなければ WHOLE)
        """
        backs = {self.value(part).ndim - self.side(part)
                 for part in parts_of(tree) if self.side(part) != FIXED}
        side = (
            self.value(tree).ndim - backs.pop() if len(backs) == 1 else WHOLE
        )

        return side

    def read_product(self, tree: ast.BinOp) -> Side:
        """
        行列の積が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.BinOp
            行列の積

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (件どうしを掛け合わせるなら WHOLE)
        """
        left, right = self.side(tree.left), self.side(tree.right)
        first, second = self.value(tree.left), self.value(tree.right)
        ndim = self.value(tree).ndim
        if right == FIXED and left < first.ndim - 1:
            # 件ごとの行に, 決まった行列か並びを掛ける
            back = first.ndim - left - int(second.ndim == 1)
            side = ndim - back
        elif first.ndim > 2 and second.ndim > 2 and (
            right != FIXED and right < second.ndim - 2
        ) and left in (FIXED, first.ndim - second.ndim + right):
            # 件ごとの行列どうしか, 決まった行列と件ごとの行列を掛ける
            side = ndim - second.ndim + right
        else:
            side = WHOLE

        return side

    def read_index(self, tree: ast.Subscript) -> Side:
        """
        添字で選んだ値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Subscript
            添字の式

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (件をまたいで選ぶなら WHOLE)
        """
        side, items = self.side(tree.value), items_of(tree)
        lists = [not isinstance(item, ast.Slice)
                 and tensor_of(self.value(item)).ndim > 0 for item in items]
        if side == FIXED:
            # 件ごとの番号で, 決まった表から選ぶ (表[番号] など)
            simple = lists[0] and self.side(items[0]) == 0 and sum(lists) == 1
            return 0 if simple else WHOLE
        if isinstance(self.value(tree.value), tuple):
            # モデルの 2 つ以上の出力から, 1 つを選ぶ
            return side

        # 件の軸は, 全て残すか番号の並びで選ぶ. 番号は 1 回に渡した中での
        # 位置なので, 件に並ぶ番号で選んだ値も 1 回ごとに決まる
        here = items[side] if side < len(items) else ast.Slice()
        full = isinstance(here, ast.Slice) and ast.unparse(here) == ":"
        gathered = side < len(items) and lists[side] and (
            self.side(here) in (0, PLACE)
        )
        ahead = [not isinstance(item, ast.Slice) for item in items[:side]]
        if sum(lists) > int(gathered) or not (full or gathered) or (
            gathered and side and len(items) > side + 1
        ):
            return WHOLE
        side -= sum(ahead)

        return side

    def check_numbers(self, tree: ast.Subscript) -> None:
        """
        全件をつなげた値から, データの番号で件を選ぶ式を断る関数

        Parameters
        ----------
        tree: ast.Subscript
            全件が必要な添字の式

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            データの番号で件を選ぶ場合. 番号は 1 回に渡した中での位置なので,
            全件をつなげると別の件を指す
        """
        side = self.side(tree.value)
        numbered = [axis for axis, item in enumerate(items_of(tree))
                    if not isinstance(item, ast.Slice)
                    and self.holds_numbers(item)]
        if side == FIXED or not numbered:
            return
        if side == WHOLE:
            # どの軸に件が並ぶかが残っていないので, 長さが件数と同じ軸を探す
            shape = tensor_of(self.value(tree.value)).shape
            counts = {len(self.scope.values[name]) for name in self.rows}
            chosen = any(shape[axis] in counts for axis in numbered)
        else:
            chosen = side in numbered
        if chosen:
            raise number_error(tree)

    def holds_numbers(self, tree: ast.expr) -> bool:
        """
        1 回に渡した中での位置を表す番号が, 式の値に入るかを返す関数

        Parameters
        ----------
        tree: ast.expr
            添字の中の式

        Returns
        ----------
        found: bool
            データから計算した番号なら True. argsort などの番号は, 全件を
            つなげてから数えるので False. つなげた後の位置に取り直せる番号も
            False
        """
        if self.side(tree) == FIXED or any(
            is_call(tree, name) for name in ("argsort", "argmax", "argmin")
        ):
            return False
        if isinstance(tree, ast.Name):
            row = self.scope.book.rows.get(tree.id)
            held = tree.id not in self.numbered if row is None else (
                self.holds_numbers(row)
            )
            return held

        return any(self.holds_numbers(part) for part in parts_of(tree))

    def read_place(self, tree: ast.expr, sides: list) -> Side:
        """
        1 回に渡した中での位置を指す番号を使う値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.expr
            式
        sides: list
            1 段下の式を調べた結果 (どれかが PLACE で, WHOLE は無い)

        Returns
        ----------
        side: Side
            番号で選ぶか, 番号ごとにまとめた値なら, 件が並ぶ軸の番号. 番号の
            ままなら PLACE, ほかは WHOLE
        """
        name = tree.func.id if isinstance(tree, ast.Call) else ""
        others = set(sides) - {FIXED, PLACE}
        if isinstance(tree, ast.Subscript) and sides[0] != PLACE:
            side = self.read_index(tree)
        elif name in self.scope.book.models:
            side = 0 if others == {0} else WHOLE
        elif name in GATHERERS:
            side = self.read_gathered(tree, sides)
        else:
            side = PLACE if not others and self.keeps_place(tree) else WHOLE

        return side

    def read_gathered(self, tree: ast.Call, sides: list) -> Side:
        """
        番号ごとにまとめた値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            sum_at などの式
        sides: list
            値, 番号, 番号の数を調べた結果

        Returns
        ----------
        side: Side
            件ごとの値を, 同じ回の中の位置にまとめるなら, 件が並ぶ軸の番号.
            クラスごとの合計のように, 番号の数が件に依らないなら WHOLE
        """
        side, index, count = sides
        value = tensor_of(self.value(tree.args[0]))
        if index != PLACE or count != 0:
            return WHOLE
        if side == FIXED and not value.ndim:
            return 0
        dim = next((int(constant_number(item.value)) for item in tree.keywords
                    if item.arg == "dim"), 0)
        if side != dim % value.ndim:
            return WHOLE

        return side

    def keeps_place(self, tree: ast.expr) -> bool:
        """
        番号から計算した値も, 行ごとに同じ回の中の位置を指すかを返す関数

        Parameters
        ----------
        tree: ast.expr
            1 回に渡した中での位置を指す番号と, 件に依らない値だけの式

        Returns
        ----------
        kept: bool
            face[:, 1] や src + 1 のように, 前に並べた件の数だけずらせば全件
            の中の位置になるなら True
        """
        if isinstance(tree, ast.Subscript):
            items = items_of(tree)
            lists = [item for item in items if not isinstance(item, ast.Slice)
                     and tensor_of(self.value(item)).ndim > 0]
            kept = ast.unparse(items[0]) == ":" and len(lists) < 2
        elif is_call(tree, "stack"):
            axis = next((int(constant_number(item.value))
                         for item in tree.keywords), 0)
            kept = axis % self.value(tree).ndim > 0 and all(
                self.side(part) == PLACE for part in tree.args
            )
        elif isinstance(tree, ast.BinOp):
            # 番号に, 件に依らない数を足すか引く
            left, right = self.side(tree.left), self.side(tree.right)
            number = tree.right if left == PLACE else tree.left
            kept = left != right and tensor_of(self.value(number)).ndim == 0
            kept &= isinstance(tree.op, ast.Add) or (
                isinstance(tree.op, ast.Sub) and left == PLACE
            )
        else:
            kept = is_call(tree, "int")

        return kept

    def read_call(self, tree: ast.Call, sides: list) -> Side:
        """
        関数の値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        sides: list
            引数を調べた結果 (どれかが件に依る)

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号か WHOLE
        """
        name, side, others = tree.func.id, sides[0], set(sides[1:]) - {FIXED}
        dim = next((int(constant_number(item.value)) for item in tree.keywords
                    if item.arg == "dim"), None)
        if name in self.scope.book.models:
            return model_side(sides)
        if name in EACH or name in ("max", "min") and len(sides) > 1:
            return self.read_each(tree)
        if name in ("cat", "stack"):
            return self.read_join(tree, sides, dim or 0)
        if name == "rays":
            return self.read_rays(tree, sides)
        if name == "conv":
            return self.read_conv(tree, sides)
        if name == "resample":
            return self.read_resample(tree, sides)
        if name == "dist":
            back = self.cloud_back(tree)
            return WHOLE if back is None else (
                self.value(tree).ndim - len(tree.args) - back
            )
        if side == FIXED or not others <= {side}:
            return WHOLE
        ndim = self.value(tree.args[0]).ndim
        if name == "one_hot" and not others:
            return side
        if name == "reshape":
            return self.read_reshape(tree, side)
        if name == "logp":
            return 0 if side == 0 and ndim > 1 else WHOLE
        if name == "istft" and others and self.value(tree.args[3]).ndim < 2:
            # 件に並ぶ 1 列を渡すと, その長さ (件数) が波形の長さになる
            return WHOLE
        if name in LAST:
            return side if side < ndim - LAST[name] else WHOLE
        if name == "blur" and dim is None:
            # ぼかす軸の数は, 広がりが 1 つの数なら 2 つ, 並びならその数
            count = max(2, tensor_of(self.value(tree.args[1])).numel())
            return side if not others and side < ndim - count else WHOLE
        if name not in (*REDUCERS, *ALONG) or others or (
            name in REDUCERS and dim is None
        ):
            return WHOLE

        # 件の軸に沿って計算すれば全件が必要. 前の軸を無くすと番号が動く
        # (keepdim=True なら, 軸が残るので動かない)
        kept = any(item.arg == "keepdim" and option_value(item.value)
                   for item in tree.keywords)
        axis = (-1 if dim is None else dim) % ndim
        if axis == side:
            return WHOLE
        side -= int(name in REDUCERS and not kept and axis < side)

        return side

    def read_rays(self, tree: ast.Call, sides: list) -> Side:
        """
        写真の画素を通る光線 (始点, 向き, 画素の値) が, 件にどう依るかを調べる
        関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        sides: list
            引数を調べた結果 (どれかが件に依る)

        Returns
        ----------
        side: Side
            件に依る引数の全てで, 先頭の軸に件が並ぶなら 0. ほかの並びは WHOLE
        """
        led = all(
            side == FIXED or side == 0 and self.value(part).ndim > own
            for part, side, own in zip(tree.args, sides, RAYS)
        )

        return 0 if led else WHOLE

    def read_conv(self, tree: ast.Call, sides: list) -> Side:
        """
        畳み込んだ値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        sides: list
            値と重みを調べた結果 (どちらかが件に依る)

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (件に依る重みと, 件の並ぶ軸に沿って重みを掛ける式
            は WHOLE)
        """
        if sides[1] != FIXED:
            return WHOLE

        # チャンネルを混ぜる重みなら, 値の先頭の軸だけが件. フィルタなら, 重み
        # を掛ける場所より前の軸は何でもよい (見分け方は ML-ModelControl の
        # conv と同じ)
        ndim, own = (self.value(part).ndim for part in tree.args)
        ahead = 1 if own > 3 or own == 3 and ndim <= 3 else ndim - own

        return sides[0] if sides[0] < ahead else WHOLE

    def read_resample(self, tree: ast.Call, sides: list) -> Side:
        """
        決めた場所で取り出した値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        sides: list
            格子の上の値と, 取り出す場所を調べた結果 (どちらかが件に依る)

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (値と場所で件の並ぶ軸が違う式と, 格子の軸に件が並
            ぶ式は WHOLE)
        """
        grid, spots = map(self.value, tree.args)
        ahead = grid.ndim - spots.shape[-1]
        if sides[0] == FIXED:
            # 件に依らない 1 つの格子から取り出すなら, 場所の軸がそのまま残る
            return sides[1] if not ahead and sides[1] < spots.ndim - 1 else (
                WHOLE
            )
        if sides[0] >= ahead or sides[1] not in (FIXED, sides[0]):
            return WHOLE

        return sides[0]

    def cloud_back(self, tree: ast.Call) -> Optional[int]:
        """
        件ごとの点の集まりを比べる式で, 件が並ぶ軸を調べる関数

        Parameters
        ----------
        tree: ast.Call
            CLOUDS の関数の式 (どれかの引数が件に依る)

        Returns
        ----------
        back: Optional[int]
            件が並ぶ軸が, 点の数の軸のいくつ前か (1 件が 1 つの点の値のように,
            件をまたいで比べる式なら None)
        """
        backs = {self.value(part).ndim - 2 - self.side(part)
                 if self.side(part) not in (WHOLE, PLACE) else 0
                 for part in tree.args if self.side(part) != FIXED}
        back = max(backs) if len(backs) == 1 else 0

        return back if back > 0 else None

    def read_reshape(self, tree: ast.Call, side: Side) -> Side:
        """
        reshape で形を変えた値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        side: Side
            形を変える値の, 件が並ぶ軸の番号

        Returns
        ----------
        side: Side
            reshape(x, -1, 3, 8) のように, 1 件ずつの値の形だけを変えるなら 0.
            件数を数で書いた式と, 1 件を何行かに分ける式は WHOLE
        """
        value, sizes = self.value(tree.args[0]), tree.args[1:]
        counted = constant_number(sizes[0]) == -1
        if side or not counted or len(self.value(tree)) != len(value):
            return WHOLE

        return 0

    def read_join(self, tree: ast.Call, sides: list, dim: int) -> Side:
        """
        cat と stack の値が, 件にどう依るかを調べる関数

        Parameters
        ----------
        tree: ast.Call
            関数の式
        sides: list
            並べる値を調べた結果
        dim: int
            つなぐ軸

        Returns
        ----------
        side: Side
            件が並ぶ軸の番号 (件の軸につなぐか, 件に依らない値が混ざるなら
            WHOLE)
        """
        added = int(tree.func.id == "stack")
        if len(set(sides)) > 1:
            return WHOLE
        axis = dim % (self.value(tree.args[0]).ndim + added)
        if not added and axis == sides[0]:
            return WHOLE
        side = sides[0] + int(added and axis <= sides[0])

        return side


def check_joined(names: Iterable[str], tree: ast.expr, reader: Reader) -> None:
    """
    データをつなげて始めから計算する式に, データの番号で件を選ぶ所が無いことを
    確かめる関数

    Parameters
    ----------
    names: Iterable[str]
        式の計算に要る全ての名前
    tree: ast.expr
        式
    reader: Reader
        式の分け方を調べるもの

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        データの番号で件を選ぶ所がある場合
    """
    book, trees = reader.scope.book, [tree]
    for name in names:
        if name in book.rows:
            trees.append(book.rows[name])
        elif name in book.owners:
            loop = book.owners[name]
            trees += [*loop.starts.values(), *loop.nexts.values()]
    for part in (node for item in trees for node in ast.walk(item)):
        # つなげた後の位置に取り直せる番号なら, 選んでよい
        if isinstance(part, ast.Subscript) and all(
            any(book.reach(name) & names for name in formula_names(item))
            for item, names in (
                (part.value, reader.rows),
                (part.slice, reader.rows - reader.numbered)
            )
        ):
            raise number_error(part)


def number_error(tree: ast.Subscript) -> FormulaError:
    """
    全件をつなげた値から, データの番号で件を選ぶ式のエラーを作る関数

    Parameters
    ----------
    tree: ast.Subscript
        添字の式

    Returns
    ----------
    error: FormulaError
        理由と直し方の文を持つエラー
    """
    error = FormulaError(
        f"「{ast.unparse(tree)}」は、件をデータの番号で選んでいます。データの"
        "番号は 1 回に渡した中での位置なので、全件の中のどの件か決められませ"
        "ん。h[head] - mean(h, dim=0) のように、番号で選ぶのを先に書き、その"
        "後に全件の計算をしてください。"
    )

    return error


def check_single(text: str, value: Any) -> None:
    """
    計算に使う値が, 2 つ以上の値の組でないことを確かめる関数

    Parameters
    ----------
    text: str
        式の文字
    value: Any
        値

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        値の組の場合
    """
    if isinstance(value, tuple):
        raise FormulaError(
            f"「{text}」は 2 つ以上の値の組です。{text}[0] のように、番号で 1 "
            "つを選んでください。"
        )


def items_of(tree: ast.Subscript) -> list[ast.expr]:
    """
    添字を, 軸ごとに並べる関数

    Parameters
    ----------
    tree: ast.Subscript
        添字の式

    Returns
    ----------
    items: list[ast.expr]
        軸ごとの添字
    """
    index = tree.slice
    items = list(index.elts) if isinstance(index, ast.Tuple) else [index]

    return items


def is_call(tree: ast.AST, name: str) -> bool:
    """
    決めた名前の関数を呼ぶ式かを返す関数

    Parameters
    ----------
    tree: ast.AST
        式
    name: str
        関数の名前

    Returns
    ----------
    found: bool
        呼んでいれば True
    """
    found = isinstance(tree, ast.Call) and tree.func.id == name

    return found


def named(tree: ast.expr) -> ast.Name:
    """
    式の文字をそのまま名前にする関数 (エラーの文に, 書いた式が出るように)

    Parameters
    ----------
    tree: ast.expr
        式の一部

    Returns
    ----------
    name: ast.Name
        名前
    """
    name = ast.Name(id=ast.unparse(tree), ctx=ast.Load())

    return name


def replaced(
    tree: ast.expr, change: Callable[[ast.expr], ast.expr]
) -> ast.expr:
    """
    1 段下の式を替えた, 新しい構文木を作る関数

    Parameters
    ----------
    tree: ast.expr
        元の式 (変えない)
    change: Callable[[ast.expr], ast.expr]
        1 段下の式を受け取り, 替える式を返すもの

    Returns
    ----------
    made: ast.expr
        替えた式
    """
    made = copy.copy(tree)
    if isinstance(tree, ast.BinOp):
        made.left, made.right = change(tree.left), change(tree.right)
    elif isinstance(tree, ast.UnaryOp):
        made.operand = change(tree.operand)
    elif isinstance(tree, ast.Compare):
        made.left = change(tree.left)
        made.comparators = [change(tree.comparators[0])]
    elif isinstance(tree, ast.Call):
        made.args = [change(item) for item in tree.args]
    elif isinstance(tree, ast.Subscript):
        made.value = change(tree.value)
        made.slice = replaced_index(tree.slice, change)

    return made


def replaced_index(
    index: ast.expr, change: Callable[[ast.expr], ast.expr]
) -> ast.expr:
    """
    添字の中の式を替えた, 新しい添字を作る関数

    Parameters
    ----------
    index: ast.expr
        元の添字 (変えない)
    change: Callable[[ast.expr], ast.expr]
        式を受け取り, 替える式を返すもの

    Returns
    ----------
    made: ast.expr
        替えた添字
    """
    if isinstance(index, ast.Tuple):
        made = ast.Tuple([replaced_index(item, change)
                          for item in index.elts], ast.Load())
    elif isinstance(index, ast.Slice):
        made = ast.Slice(*(None if end is None else change(end)
                           for end in (index.lower, index.upper, index.step)))
    else:
        made = change(index)

    return made


def parts_of(tree: ast.expr) -> list[ast.expr]:
    """
    1 段下の式を並べる関数

    Parameters
    ----------
    tree: ast.expr
        式

    Returns
    ----------
    parts: list[ast.expr]
        1 段下の式 (添字の中の式も含む)
    """
    parts: list = []
    replaced(tree, lambda part: parts.append(part) or part)

    return parts


def inputs_of(name: str, scope: Scope) -> list[ast.Name]:
    """
    括弧なしで書いたモデルに渡す値の名前を返す関数

    Parameters
    ----------
    name: str
        モデルか, その出力の名前
    scope: Scope
        名前から値を引くもの

    Returns
    ----------
    inputs: list[ast.Name]
        渡す値の名前
    """
    book = scope.book
    inputs = [ast.Name(id=item, ctx=ast.Load())
              for item in book.models[book.outputs.get(name, name)]]

    return inputs


def model_side(sides: list) -> Side:
    """
    モデルの出力が, 件にどう依るかを返す関数

    Parameters
    ----------
    sides: list
        渡す値を調べた結果

    Returns
    ----------
    side: Side
        先頭の軸に件が並ぶ値を渡せば 0 (モデルは 1 回に渡した件ごとに計算
        する. 辺の両端のような, 1 回の中の位置を指す番号も渡せる)
    """
    kinds = set(sides) - {FIXED}
    side = FIXED if not kinds else (
        0 if 0 in kinds and kinds <= {0, PLACE} else WHOLE
    )

    return side
