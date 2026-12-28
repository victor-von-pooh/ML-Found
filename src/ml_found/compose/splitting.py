# 件と 1 つずつ対応する値 (画像 1 枚ごとの潜在変数など) を, 件と一緒に小分けに渡せ
# るかを決める部分. 渡した件の行だけを選んで計算した値の平均が, 全ての件での値と
# 同じになる課題だけで小分けにする
import ast
import math
from itertools import combinations
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence

import torch
from torch import optim

from ml_found.compose.checks import LEVELING
from ml_found.compose.pairing import FULL_TURNS, is_numbers
from ml_found.compose.parts import Batch, Batches, Points
from ml_found.compose.pieces import FIXED, PLACE, WHOLE, Coupled, Reader
from ml_found.compose.streams import generator_of
from ml_found.compose.uses import Draws, is_close
from ml_found.compose.whole import (
    FOLDS, folded, gauge_errors, is_foldable, reader_of, total
)
from ml_found.training.optim import build_optimizer, uses_named_optimizers
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint
    from ml_modelcontrol.formula.scope import Scope

# 小分けにした値を試す件数の上限と, 求める値を引き直して試す回数
TRIED, GUESSES = 16, 2

# 選び方の全てを試す, 件と対応する値の数の上限
PAIRS = 4

# 同じとみなす, 単精度で計算した値の差の割合
NEAR = 1e-4

# 全ての件での計算で, 勾配のために覚えておく値がこのバイト数までなら, 小分けにせず
# 全ての件を一度に渡す. 1 回の更新が 0.1 秒ほどで終わり, 小分けより正確に学べる課
# 題もある
LIGHT = 16 * 2 ** 20

# 勾配の大きさで割って動かす Optimizer. 小分けに渡す値の学習率を上げる
DIVIDING = ("Adam", "AdamW", "NAdam", "RAdam", "Adamax", "RMSprop")

# 小分けに渡す値の学習率を, 1 エポックの更新の回数の何倍にするかと, 大きくした学
# 習率の上限. 300 件から 20,000 件の画像の潜在変数で, 全ての件を一度に渡すのと同じ
# か, それより良くなった値
GAIN, ROW_RATE = 4, 0.3


def is_splittable(composition: "Composition", cfg: Any) -> bool:
    """
    件と対応する値を, 小分けに渡して学べる課題かを返す関数

    1 件ごとの値の勾配は, その件を渡した回にしか計算しないので, 小分けにすると学び
    が遅れる. 学習率を上げて補える設定だけで使う. モデルの無い課題は, 全ての件を一
    度に渡してもデータと同じほどのメモリしか使わず, その方が正確に解ける

    Parameters
    ----------
    composition: Composition
        並べた行
    cfg: Any
        config (無ければ None)

    Returns
    ----------
    splittable: bool
        学べるなら True
    """
    if not composition.settings["models"] or composition.several:
        return False
    if cfg is None:
        return True
    optimizer, scheduler = (cfg.get(name) or {}
                            for name in ("optimizer", "scheduler"))
    splittable = not uses_named_optimizers(cfg) and (
        optimizer.get("name", "Adam") in (*DIVIDING, "SGD")
        and scheduler.get("name") not in LEVELING
    )

    return splittable


def row_optimizer(
    composition: "Composition", joint: "Joint", cfg: Any, batches: int
) -> tuple[Optional[optim.Optimizer], dict]:
    """
    求める値と, 小分けに渡す値の学習率を, モデルと分けた Optimizer を作る関数

    求める値は, 範囲の真ん中が 0, 端が 1 と -1 になる数で持つ. モデルの重みに合う
    学習率では, 学習の間に範囲の端まで動けないことがあるので, compose に
    unknown_lr を書いた課題では, 求める値だけをその学習率で動かす.

    1 エポックに 20 回更新する課題では, 1 件ごとの値の勾配はそのうちの 1 回しか計算
    しない. 学習率が同じだと, 値が動ききらないまま学習が終わる. 勾配を計算しない回
    も, Adam などは前の勢いの分だけ値を動かす (埋め込みの表を学ぶときと同じ). 止め
    ると, 件数が多い課題で誤差が 2 倍から 3 倍になったので, そのまま動かす

    Parameters
    ----------
    composition: Composition
        並べた行 (followed を決めたもの)
    joint: Joint
        学習するモデルと求める値
    cfg: Any
        config
    batches: int
        1 エポックに件を渡す回数

    Returns
    ----------
    result: tuple[Optional[optim.Optimizer], dict]
        Optimizer (学習率を変えない課題では None) と, 途中の状態に残す決め方. SGD
        は, 1 回に渡す件数が少ないほど 1 件の勾配が大きいので, 学習率を変えなくても
        同じだけ動く
    """
    scaled = joint.unknowns.scaled
    names = [name for name in composition.followed if name in scaled]
    updates = math.ceil(batches / cfg.trainer.accumulate_grad_batches)
    plan = {"names": names, "updates": updates}
    raises = bool(names) and updates > 1 and cfg.optimizer.name in DIVIDING
    written = composition.settings["unknown_lr"]
    if not raises and written is None:
        return None, plan

    # モデル, 求める値, 小分けに渡す値に分ける. 小分けに渡す値は, 1 エポックの更新
    # の回数から決めた学習率で動かす
    rows = [scaled[name] for name in names] if raises else []
    chosen = {id(row) for row in rows}
    free = [] if written is None else [
        value for value in scaled.values() if id(value) not in chosen
    ]
    chosen |= {id(value) for value in free}
    others = [param for param in joint.parameters() if id(param) not in chosen]
    groups = [{"params": others}, {"params": rows}]
    if free:
        groups.insert(1, {"params": free, "lr": float(written)})
        plan["unknown_lr"] = float(written)
    optimizer = build_optimizer(cfg.optimizer,
                                [group for group in groups if group["params"]])
    if raises:
        group = optimizer.param_groups[-1]
        rate = group["lr"]
        group["lr"] = max(rate, min(GAIN * updates * rate, ROW_RATE))
        plan.update({"rate": rate, "raised": group["lr"]})

    return optimizer, plan


def way_note(
    composition: "Composition", plan: Mapping[str, Any], count: int
) -> str:
    """
    件と対応する値の渡し方と, 学習率をどう決めたかを伝える文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired と followed を決めたもの)
    plan: Mapping[str, Any]
        row_optimizer が返した決め方
    count: int
        学習用の件数

    Returns
    ----------
    note: str
        文
    """
    note = f"{'、'.join(composition.paired)} は、学習用の件と 1 つずつ対応します。"
    if not composition.followed:
        return note + (
            "行がずれないように、学習用の全ての件を、いつも同じ順で一度に渡します"
            f"。1 エポックの更新は {plan['updates']:,} 回です。"
        )
    note += (
        "全ての件を一度に渡すと重いので、小分けに渡し、渡した件の行だけを選んで計"
        "算します。"
    )
    names = "、".join(plan["names"])
    if not names:
        return note
    rate, raised = plan.get("rate", 0.0), plan.get("raised", 0.0)
    if raised <= rate:
        own = plan.get("unknown_lr")
        kept = "config のまま" if own is None else (
            f"compose の unknown_lr に書いた {own:g} "
        )
        return note + f"{names} の学習率は、{kept}です。"
    times = GAIN * plan["updates"]
    way = (
        f"config の {rate:g} の {times:,} 倍の {raised:g} に上げます (1 エポック"
        f"の更新 {plan['updates']:,} 回の {GAIN} 倍)。"
        if times * rate <= ROW_RATE else
        f"config の {rate:g} から、上限の {raised:g} に上げます。"
    )
    note += (
        f"{names} の 1 件ごとの値は、勾配を 1 エポックに 1 回しか計算しないので、"
        f"{names} の学習率だけを、{way}上げずに学習するには、data.batch_size を "
        f"{math.ceil(count / FULL_TURNS):,} 以上にしてください (全ての件を一度に"
        "渡します)。"
    )

    return note


def raised_note(plan: Mapping[str, Any]) -> str:
    """
    config と違う学習率で学んだことを伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    plan: Mapping[str, Any]
        row_optimizer が返した決め方

    Returns
    ----------
    note: str
        文 (どの学習率も config のままなら空)
    """
    if plan.get("raised", 0.0) <= plan.get("rate", 0.0):
        return ""
    note = (
        f"{'、'.join(plan['names'])} は小分けに渡したので、学習率を config の "
        f"{plan['rate']:g} から {plan['raised']:g} に上げて学習しました。"
    )

    return note


def check_resumed(
    saved: Optional[Mapping[str, Any]], plan: Mapping[str, Any]
) -> str:
    """
    途中の状態を保存した学習と, 値の渡し方が同じかを確かめる関数

    渡し方が違うと, 値の学習率も違う. 途中の状態には学習率も入っているので, その
    まま戻すと, 今回の渡し方に合わない学習率で続けてしまう

    Parameters
    ----------
    saved: Optional[Mapping[str, Any]]
        途中の状態に残っていた決め方 (小分けに渡せなかった頃の状態では None)
    plan: Mapping[str, Any]
        今回の決め方

    Returns
    ----------
    note: str
        config と違う学習率で続けることを伝える文 (同じなら空)

    Raises
    ----------
    ValueError
        渡し方が違う場合
    """
    old = saved or {"names": [], "updates": plan["updates"]}
    if old["names"] != list(plan["names"]):
        ways = [
            f" {'、'.join(item['names'])} を小分けに渡す" if item["names"]
            else "学習用の全ての件を一度に渡す" for item in (old, plan)
        ]
        reason = f"再開元は{ways[0]}学習で、今回は{ways[1]}学習です。"
    elif plan["names"] and old["updates"] != plan["updates"]:
        reason = (
            f"1 エポックの更新の回数が、再開元は {old['updates']:,} 回、今回は "
            f"{plan['updates']:,} 回です。"
        )
    else:
        kept = [old.get(key) for key in ("rate", "raised")]
        if kept == [plan.get(key) for key in ("rate", "raised")]:
            return ""
        return (
            f"config の学習率が再開元と違います。{'、'.join(plan['names'])} は"
            f"再開元の {kept[1]:g}、モデルは再開元の {kept[0]:g} から続けます。"
        )
    ways = "" if saved is None else (
        "data.batch_size と trainer.accumulate_grad_batches を再開元と同じ値にする"
        "か、"
    )
    names = "、".join(old["names"] or plan["names"])
    raise ValueError(
        f"{reason}{names} の学習率が合わないので、続きから学習できません。{ways}"
        "始めから学習してください。"
    )


def check_unknown_rate(
    given: Optional[float], wanted: Optional[float]
) -> str:
    """
    再開元と, 求める値の学習率の決め方が同じかを確かめる関数

    Parameters
    ----------
    given: Optional[float]
        再開元の unknown_lr (書かずに学習していれば None)
    wanted: Optional[float]
        今回の unknown_lr (書いていなければ None)

    Returns
    ----------
    note: str
        config と違う学習率で続けることを伝える文 (同じなら空)

    Raises
    ----------
    ValueError
        片方だけが, 求める値の学習率をモデルと分けている場合
    """
    if given == wanted:
        return ""
    if wanted is None:
        raise ValueError(
            f"再開元は、求める値を学習率 {given:g} で動かした学習です。続きから学"
            f"習するには、compose に unknown_lr: {given:g} を書いてください。"
        )
    if given is None:
        raise ValueError(
            "再開元は、求める値の学習率をモデルと分けていない学習です。続きから学"
            "習するには、compose の unknown_lr を消してください。unknown_lr を使う"
            "には、始めから学習してください。"
        )
    note = (
        f"compose の unknown_lr ({wanted:g}) が再開元と違います。求める値は、再開元"
        f"の {given:g} から続けます。"
    )

    return note


def choose_rows(
    composition: "Composition", joint: "Joint", batches: Batches
) -> None:
    """
    渡した件の行だけを選ぶ値を決め, 並べた行に保存する関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired を決めたもの. followed, apart, divisible を決める)
    joint: Joint
        学習するモデルと求める値
    batches: Batches
        学習用の件を, 学習と同じ件数ずつ返すもの

    Returns
    ----------
    None
    """
    composition.follow()
    values = {**composition.fixed, **joint.unknowns.actual()}

    # 行を選べる値. 件の番号を並べた値は, 小分けにすると別の件を指す
    names = [
        name for name in composition.paired
        if values[name].ndim and len(values[name]) == batches.count
        and not is_numbers(values[name])
    ]
    if batches.count < 2 or len(names) > PAIRS:
        return

    # 行と列の数が同じ表の分解のように, 件と対応するように見えて, いつも全てを使
    # う値もある. 多くの値の行を選ぶ形から順に試す
    trial = Trial(composition, joint, batches)
    for size in range(len(names), 0, -1):
        for chosen in combinations(names, size):
            if trial.splits(chosen):
                heavy = trial.weight() * batches.count > LIGHT
                composition.divisible = heavy
                if not heavy or len(batches) <= FULL_TURNS:
                    composition.follow()
                return
    composition.follow()


class Trial:
    # 渡した件の行だけを選んで, 式を試しに計算する部分
    def __init__(
        self, composition: "Composition", joint: "Joint", batches: Batches
    ):
        # 並べた行と, モデルと求める値, 学習用の件を返すものを保存
        self.composition = composition
        self.joint = joint
        self.batches = batches

        # 範囲から引く点は, 件の選び方で変わらないように 1 回だけ引く
        self.points = Points(
            composition.places, int(composition.settings["points"]), 1
        ).samples()[0] if composition.places else {}

        # 試す件. 番号の順に選ぶと, 件の番号を並べたデータの間違いに気付けない
        # ので, 無作為に選ぶ. 2 つに分ける件数も変える
        count = max(2, min(batches.size, TRIED))
        self.order = torch.randperm(
            batches.count, generator=generator_of("split")
        )[:count]
        self.pieces = self.order.tensor_split([max(count // 3, 1)])

        # 始めの値がどの行も同じ課題では, 件どうしを混ぜるモデルに気付けないの
        # で, 求める値を引き直す
        generator = generator_of("split guess")
        self.guesses = [joint.unknowns.draw(generator)
                        for _ in range(GUESSES)]

    def splits(self, names: Sequence[str]) -> bool:
        """
        値の行を選んで小分けに渡しても, 学ぶことが変わらないかを返す関数

        Parameters
        ----------
        names: Sequence[str]
            渡した件の行だけを選ぶ値

        Returns
        ----------
        splits: bool
            変わらないなら True (並べた行に, 選び方を保存したままにする)
        """
        composition = self.composition
        composition.follow(names)
        self.joint.eval()
        try:
            with torch.set_grad_enabled(composition.sloped):
                found = self.averages()
                if found is None:
                    return False
                folds, apart = found
                if not all(self.is_kept(folds, guess)
                           for guess in self.guesses):
                    return False
        except (FormulaError, Coupled):
            return False
        composition.follow(names, apart)

        # 測る式は, 小分けにした値から全ての件の値を計算する
        errors = gauge_errors(
            composition, self.joint, [self.batch(item.index) for item
                                      in self.batches.samples()],
            len(self.batches), "train"
        ) if composition.measures and len(self.batches) > FULL_TURNS else []
        composition.divisions = {}

        return not errors

    def weight(self) -> float:
        """
        件が 1 つ増えると, 勾配のために覚えておく値がどれだけ増えるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        weight: float
            バイト数
        """
        fewer = self.pieces[1]
        weight = (self.kept_bytes(self.order) - self.kept_bytes(fewer)) / (
            len(self.order) - len(fewer)
        )

        return weight

    def kept_bytes(self, index: torch.Tensor) -> int:
        """
        選んだ件の計算で, 勾配のために覚えておく値の大きさを返す関数

        Parameters
        ----------
        index: torch.Tensor
            件の番号

        Returns
        ----------
        size: int
            バイト数
        """
        # 同じ値を何度も覚えることがあるので, 置き場所ごとに 1 回だけ数える
        held = {}

        def pack(value: torch.Tensor) -> torch.Tensor:
            storage = value.untyped_storage()
            held[storage.data_ptr()] = storage.nbytes()
            return value

        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(
            pack, lambda value: value
        ):
            self.composition.losses(self.scope(index)[1])
        size = sum(held.values())

        return size

    def batch(self, index: torch.Tensor) -> Batch:
        """
        選んだ件と, 範囲から引いた点を返す関数

        Parameters
        ----------
        index: torch.Tensor
            件の番号

        Returns
        ----------
        batch: Batch
            名前から値
        """
        rows = self.batches.picked(index)
        batch = Batch({**rows, **self.points}, rows.index, rows.numbered)

        return batch

    def scope(
        self, index: torch.Tensor, guess: Optional[Mapping] = None
    ) -> tuple[dict, "Scope"]:
        """
        選んだ件で, 式が名前を引く Scope を作る関数

        Parameters
        ----------
        index: torch.Tensor
            件の番号
        guess: Optional[Mapping] = None
            求める値の代わりに使う値 (None なら今の値)

        Returns
        ----------
        found: tuple[dict, Scope]
            作り替えた件の値と, Scope
        """
        composition, generator = self.composition, generator_of("trial")
        made = composition.prepared(self.joint, self.batch(index), generator)
        found = made, composition.scope(self.joint, made, generator, guess)

        return found

    def averages(self) -> Optional[tuple[list, frozenset]]:
        """
        小さくする式と満たす式が, 1 件ずつの値の平均かを調べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        found: Optional[tuple[list, frozenset]]
            平均の式の並びと, 求める値の全てで計算する式の名前. 小分けにする
            と意味の変わる式があれば None
        """
        composition = self.composition
        made, scope = self.scope(self.order)
        followed = {*composition.followed}
        data = {*made} - {*composition.places}
        reader = reader_of(scope, data | followed, made.numbered)

        # 条件ごとの乗数は, 求める値の全ての行に付く
        steady = composition.steady_terms(data)
        folds, apart = [], set()
        for name, term in composition.terms.items():
            used = composition.names_in(term.formula)
            found = None if name in steady and used & followed else (
                average_parts(term.formula, reader)
            )
            if found is not None:
                folds.extend(found)
            elif not used & data:
                apart.add(name)
            else:
                return None

        return folds, frozenset(apart)

    def is_kept(self, folds: Iterable[ast.Call], guess: Mapping) -> bool:
        """
        小分けにして計算した平均が, 一度に計算した平均と同じかを返す関数

        渡した件どうしを混ぜて計算するモデル (注意機構など) は, 式の形からは
        分からないので, 値で確かめる

        Parameters
        ----------
        folds: Iterable[ast.Call]
            平均の式
        guess: Mapping
            求める値の代わりに使う値

        Returns
        ----------
        kept: bool
            全て同じなら True
        """
        folds = list(folds)
        scope = self.scope(self.order, guess)[1]
        with Draws() as many:
            whole = [folded(tree, scope)[0] for tree in folds]

        # 式が引く乱数は, 一度に計算したときのその件の値を使う
        parts, count, start = [], len(self.order), 0
        for piece in self.pieces:
            stop = start + len(piece)
            scope = self.scope(piece, guess)[1]
            with Draws([
                item[start:stop] if item.ndim and len(item) == count else item
                for item in many.values
            ]):
                parts.append([folded(tree, scope) for tree in folds])
            start = stop
        kept = all(
            is_close(value, total(list(pieces), "average"), NEAR)
            for value, pieces in zip(whole, zip(*parts))
        )

        return kept


def average_parts(
    formula: Formula, reader: Reader
) -> Optional[list[ast.Call]]:
    """
    式の値が 1 件ずつの値の平均なら, その平均の式を返す関数

    Parameters
    ----------
    formula: Formula
        小さくする式か満たす式
    reader: Reader
        式の分け方を調べるもの

    Returns
    ----------
    parts: Optional[list[ast.Call]]
        平均の式の並び (件に依らない式なら空). 平均でなければ None
    """
    if formula.relation is None:
        return averages_in(formula.tree, reader)

    # 満たす式は, 破った量の 2 乗の平均. 破っていない所は 0 になって違いが分から
    # ないので, 左と右の差のままで比べる
    tree = ast.BinOp(formula.tree.left, ast.Sub(), formula.tree.comparators[0])
    side = reader.side(tree)
    if side in (WHOLE, PLACE):
        return None
    parts = [] if side == FIXED else [
        ast.Call(ast.Name("mean", ast.Load()), [tree], [])
    ]

    return parts


def averages_in(
    tree: ast.expr, reader: Reader
) -> Optional[list[ast.Call]]:
    """
    平均を足すか, 決まった数を掛けただけの式なら, その平均の式を返す関数

    Parameters
    ----------
    tree: ast.expr
        式か, その一部
    reader: Reader
        式の分け方を調べるもの

    Returns
    ----------
    parts: Optional[list[ast.Call]]
        平均の式の並び. ほかの計算 (合計, 平均どうしの割り算など) があれば None
    """
    side = reader.side(tree)
    if side == FIXED:
        return []
    if side != WHOLE:
        return None
    rows = reader.scope.book.rows
    if isinstance(tree, ast.Name) and tree.id in rows:
        return averages_in(rows[tree.id], reader)
    if isinstance(tree, ast.UnaryOp):
        return averages_in(tree.operand, reader)
    if is_foldable(tree, reader) and FOLDS[tree.func.id] == "average":
        return [tree]
    if not isinstance(tree, ast.BinOp):
        return None
    left, right = (averages_in(part, reader)
                   for part in (tree.left, tree.right))
    if left is None or right is None:
        return None
    joined = isinstance(tree.op, (ast.Add, ast.Sub)) or (
        isinstance(tree.op, ast.Mult) and not (left and right)
    ) or isinstance(tree.op, ast.Div) and not right

    return [*left, *right] if joined else None
