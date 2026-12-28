# 固定したモデルにデータを渡した値は, 学習の間ずっと変わらない. 公開の画像の
# モデルなどは計算の時間のほとんどを占めるので, 更新ごとに計算し直さず, 学習の
# 前に 1 回だけ計算してデータの列として残す
import ast
import math
import os
import shutil
import tempfile
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Union

import torch

from ml_found.compose.checks import batch_size_of
from ml_found.compose.parts import points_inside
from ml_found.compose.pieces import (
    Coupled, Reader, inputs_of, parts_of, replaced
)
from ml_found.compose.sequences import Padded
from ml_found.utils.batch import move_to_device
from ml_modelcontrol.formula.book import PROGRESS, STEP
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError, normal_name

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint
    from ml_found.experiment import Experiment

# 残す値の合計がこの大きさ (バイト) を超えたら, メモリの代わりにディスクに置く
MEMORY_LIMIT = 10 ** 9

# 残す値を置いた後にも空けておく, ディスクの割合
SPARE = 0.1

# 1 回に計算する件数の上限と, 進み具合をログに出す間隔 (秒)
CHUNK, PAUSE = 16, 30.0

# まとめて計算した値と 1 件ずつ計算した値を同じとみなす差の, 最も大きい値に対
# する割合
ROOM = 1e-3


class Picker:
    # 式の中から, 学習の前に 1 回だけ計算すればよい部分を選ぶもの
    def __init__(
        self, composition: "Composition", joint: "Joint",
        values: Mapping[str, Any], device: torch.device
    ):
        # 式の並びと, 固定したモデルの名前, 値を引くときに使うものを保存
        self.composition = composition
        self.book = composition.book
        self.fixed = frozenset(joint.fixed)
        self.networks = {name: network.to(device)
                         for name, network in joint.fixed.items()}
        self.constants = move_to_device(composition.fixed, device)
        self.device = device

        # データの列のうち, 1 件が 1 行になるものの名前を保存. グラフの頂点の
        # 値や長さの違う列は, 渡す件の組によって形が変わるので残さない
        first = torch.arange(min(2, len(next(iter(values.values())))))
        self.rows = frozenset(
            name for name, value in values.items()
            if not isinstance(value, (list, tuple, Padded))
            and not points_inside(value) and len(value[first]) == len(first)
        )

        # 使うと更新ごとに値が変わる名前 (学ぶモデル, 求める値, 範囲の点, 乱数,
        # 進み具合, 繰り返しの状態) と, 式の途中で値を替える名前を保存
        settings = composition.settings
        self.moving = (
            composition.moving(values) - self.rows - self.fixed
            | {*settings["unknowns"], *self.book.owners, PROGRESS, STEP}
            | self.book.slopes | self.placed()
        )

        # 始めの 2 件をまとめた値と, 1 件ずつの値を引くものを用意
        chosen = {name: values[name][first].to(device) for name in self.rows}
        self.reader = self.reader_of(chosen)
        self.singles = [self.reader_of({
            name: value[index:index + 1] for name, value in chosen.items()
        }) for index in range(len(first))]

        # 選んだ部分の名前から, 式の一部を引く辞書を用意
        self.parts: dict[str, ast.expr] = {}
        self.seen: set = set()
        if len(first) > 1:
            for tree in self.trees():
                self.visit(tree)
            self.parts = {name: tree for name, tree in self.parts.items()
                          if self.repeats(tree)}

    def reader_of(self, rows: Mapping[str, torch.Tensor]) -> Reader:
        """
        選んだ件の値で, 式の一部を計算するものを作る関数

        Parameters
        ----------
        rows: Mapping[str, torch.Tensor]
            データの名前から, 選んだ件の値

        Returns
        ----------
        reader: Reader
            計算した部分を使い回すもの
        """
        scope = Scope({**self.constants, **rows}, self.book, self.networks,
                      device=self.device)
        reader = Reader(scope, rows)

        return reader

    def placed(self) -> set:
        """
        at で値を替える名前を集める関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: set
            名前 (残した値は at で替えても計算し直されないので, 使う部分を残さ
            ない)
        """
        trees = [*self.trees(), *self.book.rows.values()]
        names = {
            item.arg for tree in trees for node in ast.walk(tree)
            if isinstance(node, ast.Call) and node.func.id == "at"
            for item in node.keywords
        }

        return names

    def formulas(self) -> list[Formula]:
        """
        小さくする式, 満たす式, 測る式を並べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        formulas: list[Formula]
            式
        """
        formulas = [
            *(term.formula for term in self.composition.terms.values()),
            *self.composition.measures.values()
        ]

        return formulas

    def trees(self) -> list[ast.expr]:
        """
        学習と測る計算で, 始めに計算する式を並べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        trees: list[ast.expr]
            小さくする式と測る式 (満たす式は左右に分ける) と, 繰り返しの式
        """
        trees = [
            tree for formula in self.formulas()
            for tree in ([formula.tree] if formula.relation is None
                         else parts_of(formula.tree))
        ]
        for loop in self.book.loops.values():
            trees += [*loop.starts.values(), *loop.nexts.values()]

        return trees

    def below(self, tree: ast.expr) -> list[ast.expr]:
        """
        値を計算するのに直に使う, 1 段下の式を並べる関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        parts: list[ast.expr]
            1 段下の式 (途中の量の名前ならその式, 括弧なしのモデルなら渡す値)
        """
        name = tree.id if isinstance(tree, ast.Name) else None
        if name is None:
            parts = parts_of(tree)
        elif name in self.book.rows:
            parts = [self.book.rows[name]]
        elif name in self.book.models or name in self.book.outputs:
            parts = inputs_of(name, self.reader.scope)
        else:
            parts = []

        return parts

    def visit(self, tree: ast.expr) -> None:
        """
        式を上からたどり, 残せる部分に着いたら加える関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        None
        """
        text = ast.unparse(tree)
        if text in self.seen:
            return
        self.seen.add(text)
        if self.savable(tree):
            self.parts.update(self.smallest(tree))
        else:
            for part in self.below(tree):
                self.visit(part)

    def savable(self, tree: ast.expr) -> bool:
        """
        学習の前に件ごとの値として残せるかを返す関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        savable: bool
            固定したモデルとデータだけで, 1 件ごとに決まる値なら True
        """
        used = self.composition.reached(tree)
        if used & self.moving or not (used & self.fixed and used & self.rows):
            return False
        try:
            savable = self.reader.side(tree) == 0 and isinstance(
                self.reader.value(tree), torch.Tensor
            )
        except (Coupled, FormulaError):
            savable = False

        return savable

    def smallest(self, tree: ast.expr) -> dict[str, ast.expr]:
        """
        残せる部分の中から, 残す量の一番小さい所を選ぶ関数

        位置ごとの特徴を平均して使う式では, 平均した後の値の方がずっと小さい.
        大きさが同じなら, 内側を残す (外側の簡単な計算だけが違う式どうしで, 同
        じ値を 2 つ残さないように)

        Parameters
        ----------
        tree: ast.expr
            残せる部分

        Returns
        ----------
        parts: dict[str, ast.expr]
            残す値の名前から, 式の一部. 固定したモデルの計算は必ず中に入る
        """
        inner = [part for part in self.below(tree)
                 if self.composition.reached(part) & self.fixed]
        whole = {name_of(tree): tree}
        if self.is_model(tree) or not all(map(self.savable, inner)):
            return whole
        parts: dict = {}
        for part in inner:
            parts.update(self.smallest(part))
        if self.size(tree) < sum(map(self.size, parts.values())):
            parts = whole

        return parts

    def is_model(self, tree: ast.expr) -> bool:
        """
        固定したモデルの計算そのものかを返す関数

        Parameters
        ----------
        tree: ast.expr
            式の一部

        Returns
        ----------
        found: bool
            E(image) か, 渡す値を決めたモデルとその出力の名前なら True
        """
        name = (
            tree.func.id if isinstance(tree, ast.Call)
            else getattr(tree, "id", None)
        )
        found = self.book.outputs.get(name, name) in self.fixed

        return found

    def size(self, tree: ast.expr) -> int:
        """
        1 件分の値の大きさを返す関数

        Parameters
        ----------
        tree: ast.expr
            残せる部分

        Returns
        ----------
        size: int
            バイト数
        """
        value = self.reader.value(tree)
        size = value.numel() * value.element_size() // len(value)

        return size

    def repeats(self, tree: ast.expr) -> bool:
        """
        何度計算しても, 1 件ずつ計算しても, 同じ値になるかを返す関数

        中で乱数を引くモデルや, 一緒に渡した件を混ぜるモデルの値は, 1 回だけ計
        算して残すと学習の中身が変わる. 1 件だけでは計算できないモデルや, 件の
        軸が無くなるモデル (最後に squeeze するものなど) の値は, 件の順に並べら
        れない

        Parameters
        ----------
        tree: ast.expr
            残す部分

        Returns
        ----------
        repeats: bool
            同じなら True
        """
        value = self.reader.value(tree)

        # 1 件だけを渡したモデルがどのエラーで止まるかは, モデルによって違う
        try:
            other = torch.cat([reader.value(tree) for reader in self.singles])
        except Exception:
            return False
        if value.shape != other.shape or value.dtype != other.dtype:
            repeats = False
        elif value.is_floating_point() or value.is_complex():
            gap = (value - other).abs().max() if value.numel() else 0.0
            repeats = bool(gap <= ROOM * value.abs().max())
        else:
            repeats = torch.equal(value, other)

        return repeats

    def rewritten(self, tree: ast.expr) -> ast.expr:
        """
        式の中の残した部分を, その値の名前に替える関数

        Parameters
        ----------
        tree: ast.expr
            式か, その一部

        Returns
        ----------
        made: ast.expr
            替えた式
        """
        name = name_of(tree)
        if name in self.parts:
            made = ast.Name(id=name, ctx=ast.Load())
        else:
            made = replaced(tree, self.rewritten)

        return made

    def rewrite(self) -> None:
        """
        並べた行の全ての式で, 残した部分を値の名前に替える関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        for formula in self.formulas():
            formula.tree = (
                self.rewritten(formula.tree) if formula.relation is None
                else replaced(formula.tree, self.rewritten)
            )
        trees = [self.book.rows, *(
            part for loop in self.book.loops.values()
            for part in (loop.starts, loop.nexts)
        )]
        for part in trees:
            part.update({name: self.rewritten(tree)
                         for name, tree in part.items()})

        # 元の式で調べた結果は使えないので空に戻す
        self.book.found.clear()
        self.composition.divisions.clear()
        self.composition.saved = frozenset(self.parts)

    def needed(self, trees: Iterable[ast.expr]) -> frozenset:
        """
        式の計算に使う全ての名前を返す関数

        Parameters
        ----------
        trees: Iterable[ast.expr]
            式

        Returns
        ----------
        names: frozenset
            値, モデル, 関数の名前
        """
        names = frozenset().union(*map(self.composition.reached, trees))

        return names


def keep_fixed(
    composition: "Composition", joint: "Joint",
    tensors: Optional[Mapping[str, Mapping]], experiment: "Experiment"
) -> Optional[Mapping[str, Mapping]]:
    """
    固定したモデルとデータだけで決まる値を先に計算し, データに加える関数

    学習の結果は, 更新ごとに計算し直したときと同じになる. 乱数, 学ぶモデル,
    LoRA を使う部分は, 値が変わるので毎回計算する

    Parameters
    ----------
    composition: Composition
        並べた行 (残した部分を, 値の名前に替える)
    joint: Joint
        学習するモデルと求める値 (使わなくなった固定のモデルを外す)
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    experiment: Experiment
        実験

    Returns
    ----------
    kept: Optional[Mapping[str, Mapping]]
        残した値を加え, 使わなくなった列を除いたデータ. 残す部分が無ければ, 渡
        したデータのまま
    """
    # 値を作り替える関数があれば, 何が変わるか分からない
    if not (tensors and joint.fixed) or composition.remake is not None:
        return tensors
    named = {
        split: {normal_name(name): value for name, value in values.items()}
        for split, values in tensors.items()
    }
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        picker = Picker(composition, joint, named["train"], experiment.device)
        saved = computed(picker, named, experiment) if picker.parts else {}

    # 学習を始める前の確認は CPU で計算するので, 固定したモデルを戻す
    for network in picker.networks.values():
        network.cpu()
    if not saved:
        return tensors

    # 使わなくなった列と固定のモデルを除く
    before = picker.needed(picker.parts.values())
    picker.rewrite()
    spare = before - picker.needed(picker.trees()) - {
        name for item in composition.settings["sequences"].values()
        for name in item.values()
    }
    uses = composition.settings["uses"]
    if not uses and not composition.places:
        for name in spare & picker.fixed:
            del joint.fixed[name]

    # 学習の後に使う値は, 書いたままの式と元のデータで計算する. 求める値が件と
    # 1 つずつ対応する課題では, どの分割の代わりにも学習用の件を渡すことがある
    last = "test" if "test" in named else "valid"
    whole = {last, *(named if composition.settings["unknowns"] else ())}
    kept = {split: {
        **{name: value for name, value in values.items()
           if name not in spare or uses and split in whole}, **saved[split]
    } for split, values in named.items()}

    return kept


def computed(
    picker: Picker, named: Mapping[str, Mapping], experiment: "Experiment"
) -> dict[str, dict]:
    """
    選んだ部分の値を, 全ての分割の全ての件で計算する関数

    Parameters
    ----------
    picker: Picker
        残す部分を選んだもの
    named: Mapping[str, Mapping]
        分割の名前から, 名前を付けたデータ
    experiment: Experiment
        実験

    Returns
    ----------
    saved: dict[str, dict]
        分割の名前から, 残す値の名前と, 件の順に並べた値. 置く場所が無ければ空
    """
    logger, count = experiment.logger, sum(map(count_of, named.values()))
    names = picker.needed(picker.parts.values()) & picker.rows
    firsts = {split: values_at(picker, values, names, slice(1))
              for split, values in named.items()}
    total = sum(
        count_of(named[split]) * value.numel() * value.element_size()
        for split, found in firsts.items() for value in found.values()
    )
    on_disk = total > MEMORY_LIMIT
    if on_disk and total > (1 - SPARE) * shutil.disk_usage(
        tempfile.gettempdir()
    ).free:
        logger.warning(
            f"固定したモデルの値 ({size_text(total)}) を残すディスクの空きが"
            "ないので、更新のたびに計算し直します。学習の時間が長くなります。"
        )
        return {}
    logger.info(
        f"固定したモデルの値を、学習の前に 1 回だけ計算します ({count:,} 件): "
        f"{'、'.join(picker.parts)}"
    )
    size = min(CHUNK, batch_size_of(experiment.cfg))
    begin = told = time.monotonic()
    saved, done = {}, 0
    for split, values in named.items():
        rows = {
            name: room([count_of(values), *value.shape[1:]], value.dtype,
                       on_disk)
            for name, value in firsts[split].items()
        }
        for index in torch.arange(count_of(values)).split(size):
            found = values_at(picker, values, names, index)
            for name, value in found.items():
                rows[name][index[0]:index[-1] + 1] = value
            done += len(index)
            if time.monotonic() - told > PAUSE:
                told = time.monotonic()
                logger.info(
                    f"固定したモデルの値の計算: {done:,} / {count:,} 件"
                )
        saved[split] = rows
    logger.info(
        f"固定したモデルの値を {time.monotonic() - begin:.1f} 秒で計算し、"
        f"{'ディスク' if on_disk else 'メモリ'}に {size_text(total)} 残しました。"
    )

    return saved


def values_at(
    picker: Picker, values: Mapping[str, Any], names: Iterable[str],
    index: Union[slice, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """
    選んだ部分の値を, 1 つの分割の一部の件で計算する関数

    Parameters
    ----------
    picker: Picker
        残す部分を選んだもの
    values: Mapping[str, Any]
        1 つの分割の, 名前を付けたデータ
    names: Iterable[str]
        計算に使うデータの名前
    index: Union[slice, torch.Tensor]
        件の範囲か番号

    Returns
    ----------
    found: dict[str, torch.Tensor]
        残す値の名前から, 計算した値
    """
    reader = picker.reader_of({
        name: values[name][index].to(picker.device) for name in names
    })
    found = {name: reader.value(tree) for name, tree in picker.parts.items()}

    return found


def name_of(tree: ast.expr) -> str:
    """
    残す値に付ける名前を返す関数 (エラーの文に, 書いた式が出るように)

    Parameters
    ----------
    tree: ast.expr
        式の一部

    Returns
    ----------
    name: str
        式の文字. 前後の計算とつながって読めないように, 演算は括弧で囲む. 括弧
        なしのモデルの名前も, モデルと見分けられるように囲む
    """
    text = ast.unparse(tree)
    name = text if isinstance(tree, (ast.Call, ast.Subscript)) else f"({text})"

    return name


def count_of(values: Mapping[str, Any]) -> int:
    """
    1 つの分割の件数を返す関数

    Parameters
    ----------
    values: Mapping[str, Any]
        名前を付けたデータ

    Returns
    ----------
    count: int
        件数
    """
    count = len(next(iter(values.values())))

    return count


def room(
    shape: list[int], kind: torch.dtype, on_disk: bool
) -> torch.Tensor:
    """
    残す値を入れる場所を用意する関数

    Parameters
    ----------
    shape: list[int]
        形 (先頭の軸が件)
    kind: torch.dtype
        値の種類
    on_disk: bool
        メモリの代わりに一時ファイルに置くか

    Returns
    ----------
    values: torch.Tensor
        中身の決まっていない値. ファイルはすぐに名前を消すので, 学習が途中で止
        まっても残らない
    """
    if not on_disk or not math.prod(shape):
        return torch.empty(shape, dtype=kind)
    handle, path = tempfile.mkstemp(prefix="ml_found_")
    os.close(handle)
    values = torch.from_file(path, shared=True, size=math.prod(shape),
                             dtype=kind).reshape(shape)

    # Windows では使っている間のファイルを消せない
    with suppress(OSError):
        os.remove(path)

    return values


def size_text(size: float) -> str:
    """
    大きさを, 読みやすい単位で書く関数

    Parameters
    ----------
    size: float
        バイト数

    Returns
    ----------
    text: str
        単位を付けた文
    """
    text = (f"{size / 1e9:,.1f} GB" if size >= 1e9
            else f"{size / 1e6:,.1f} MB")

    return text
