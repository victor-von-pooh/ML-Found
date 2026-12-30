# 学習の後に使う値 (compose の uses に書いた式) を計算する部分. 使うときは 1 件
# だけを渡すこともあるので, ほかの件の値に依る式は学習の前に止める
import ast
from contextlib import contextmanager, nullcontext
import copy
from functools import cached_property, partial
from itertools import chain, combinations, product
import math
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, NamedTuple,
    Optional, Sequence
)

import torch
from torch.overrides import TorchFunctionMode

from ml_found.compose.checks import growth_text, unfinished_text, untouched
from ml_found.compose.parts import Batch, Batches, Mixed
from ml_found.compose.pieces import check_single
from ml_found.compose.plan import Plan, double_numbers, kind_of
from ml_found.compose.portions import HELD, Weight, load_of, points_of
from ml_found.compose.sequences import Padded
from ml_found.compose.spread import axes_of, check_axes
from ml_found.compose.streams import generator_of
from ml_found.utils.batch import move_to_device
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.compute import (
    FAILURES, Formula, compute, tensor_of
)
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, formula_names, normal_name, parse_formula
)

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 雑音から作る式で使う, 作る件の数の名前. 例: G(normal(件数, 4))
COUNT = "件数"

# 乱数から作った値と, 長さの違う列の値を表に残す件の数と, 式の形を確かめるときに
# 計算する件の数
LISTED, TRIED = 200, 4

# ほかの件の値も使う式かを確かめるときに, 元の件に並べる件の値が, 元の何倍か
FACTORS = (3.0, 1 / 3)

# 1 つの表に残すマスの数の上限 (CSV で 10 MB ほど) と, 値の横に並ぶ番号と名前の
# 列の数の目安
NUMBERS, HEADS = 1_000_000, 3

# 1 件が何行かになる値 (グラフの頂点ごとの値など) を表に残す件の数の上限. 1 件ず
# つ計算するので, 件の数だけ時間がかかる
GROUPS = 10_000

# 動かすと値が変わる座標かを見る点の数と, ほかの座標を置き直す回数
PROBED, PROBES = 16, 3

# 値の行がデータの件と対応するかを調べるときの, 並び方の候補の数の上限と, 確かめ
# に使う求める値の組の数, それを選ぶために引く組の数
LAYOUTS, GUESSES, DRAWN_GUESSES = 64, 2, 20

# そのときに, 値が同じとみなす差の割合. 緯度や日付の番号のように, 大きさに比べて
# 差の小さい値も見分ける. モデルは単精度で計算するので, 使う式では広げる
CLOSE, ROUNDED = 1e-9, 1e-6

# 順番の求める値が, データの件の番号を並べたものになる並び方の印 (ほかの並び方
# は, 件の順に並ぶ軸で表す)
NUMBERS_OF_ITEMS = "numbers"

# 立体の表面を取り出すときに, 軸 1 つを分ける数の決まった値, 下限, 上限. 上限は,
# 途中の計算に使うメモリが 1 GB ほどに収まる数
CELLS, LEAST_CELLS, MOST_CELLS = 128, 8, 256

# 平面の形の輪郭を取り出すときに, 軸 1 つを分ける数の決まった値と上限
FLAT_CELLS, MOST_FLAT_CELLS = 512, 2048

# 形を取り出せる配列の, 値の数の上限. 途中の計算に使うメモリが 2 GB ほど
# に収まる数
MOST_VALUES = 64_000_000

# 道の形の図にできる列の数 (平面と立体)
WIDTHS = (2, 3)

# データの点から立体の範囲を決めるときに, 最小と最大の外側へ足す幅の割合. 点の外
# では式の値が当てにならないので, 広げすぎない
MARGIN = 0.1

# 音として聞く値に書ける, サンプリング周波数の下限と上限. 下限は, kHz の数をそのまま
# 書いた間違いを見つけられる数. 上限は, ブラウザが鳴らせる数
LEAST_RATE, MOST_RATE = 1_000, 384_000

# 値が何から決まるか. データの件, 範囲の座標, 乱数, どれも使わない (決まって
# いる値と求めた値だけ)
DATA, PLACES, DRAWN, FIXED = "data", "places", "drawn", "fixed"

# 使えない式を学習の前に止める文 (使う値の名前の後に続ける). 1 件だけで計算
# すると値が変わる式, 形が変わる式, 行の数が使う値と違う式, 値が変わるかを確か
# められない式, 求める値と並べたときに行の数が違う式と, 行の意味が違う式, 件
# ごとの値にならない式の順
COUPLED = (
    "ほかの{unit}の値も使って計算しているので、1 {unit}だけで計算すると答えが"
    "変わります。mean(…, dim=0) のように{unit}をまとめる計算や、sort(…, dim=0) "
    "のように{unit}の間で並べ替える計算を外してください。"
)
RESHAPED = (
    "1 {unit}だけで計算すると、値の形が変わります。dist(…, …) のように{unit}の間"
    "で比べる計算、長さが 1 の軸を消す計算 (squeeze)、渡した中で一番長いものに"
    "長さをそろえる計算のどれかが、式かモデルに入っていないかを確認して"
    "ください。"
)
UNPAIRED = (
    "使う値と行の数が違うので、並べられません。頂点ごとの値には頂点ごとの値を、"
    "辺ごとの値には辺ごとの値を並べてください。"
)
DRAWING = (
    "モデルの中で乱数を引いているので、1 件だけで計算しても同じ値になるかを確かめ"
    "られません。乱数は、normal(件数, 4) のように式で引いてモデルに渡してください。"
)
MISCOUNTED = (
    "「{name}」は {size:,} 行、これは {count:,} 行で、行の数が違うので並べられま"
    "せん。行の数が同じ値を並べるか、別の使う値として書いてください。"
)
REORDERED = (
    "データの件の順の値と、順番の求める値 ({orders}) の並びの値は、行の意味が違う"
    "ので並べられません。並べた順の値は {data}[{order}]、件ごとの順位は argsort("
    "{order}) のように書いて、行の意味をそろえてください。"
)
GATHERED = (
    "{unit}ごとの値になりません (全ての{unit}をまとめた値か、決まった{unit}の"
    "値になっています)。1 {unit}ごとに値が決まる式にしてください。まとめた値を"
    "見たいときは、測る式に書いてください。"
)


class Shape(NamedTuple):
    # 式の値から形を取り出す書き方. config の項目の名前, 座標の数, 軸 1 つを分け
    # る数の決まった値と上限, 文に書く言葉 (取り出すもの, 形, 座標, 式の例)
    key: str
    size: int
    cells: int
    most: int
    taken: str
    whole: str
    axes: str
    call: str


SURFACE = Shape("surface", 3, CELLS, MOST_CELLS, "立体の表面", "立体",
                "x, y, z", "f(x, y, z)")
OUTLINE = Shape("outline", 2, FLAT_CELLS, MOST_FLAT_CELLS, "平面の形の輪郭",
                "形", "x, y", "f(x, y)")


class Shown(NamedTuple):
    # 計算した値. value は, 先頭の軸に件か点が並ぶ (FIXED だけは式のまま)
    title: str
    value: torch.Tensor


class Found(NamedTuple):
    # 使う値 1 つと, 並べて見せる値を計算した結果. sources は見出しから何で
    # 決まる値か, rows は渡した座標, axes は動かした座標 (名前と列). sizes は
    # 1 件が何行かになる値の, 件ごとの行の数 (1 件が 1 行なら None). total は
    # 全ての件を一度に渡して計算したときの件の数 (件ごとに計算したなら 0),
    # matched は使う値とその横の値の行が, データの件の順に並ぶか. lined は座標を 1
    # つだけ動かして, 点ごとの図を並べるために計算したか
    name: str
    text: str
    kind: str
    shown: list[Shown]
    sources: dict[str, str]
    rows: dict[str, torch.Tensor]
    axes: list[tuple[str, int]]
    sizes: Optional[list[int]] = None
    total: int = 0
    matched: bool = False
    lined: bool = False


class Part(NamedTuple):
    # 計算する式 1 つ. title は見出し, kind は値が何から決まるか
    title: str
    formula: Formula
    kind: str


class Draws(TorchFunctionMode):
    # 式が引く乱数の値を順に覚え, 決めた値に替えて渡す部分
    def __init__(self, given: Sequence[torch.Tensor] = ()):
        super(Draws, self).__init__()

        # 引く順に, 替えて渡す値を保存
        self.given = given

        # 引いた値と, 同じ引き方で別の形の値を引く関数の入れ物を用意
        self.values: list[torch.Tensor] = []
        self.makers: list[Callable] = []

    def __torch_function__(
        self, func: Any, types: Any, args: tuple = (),
        kwargs: Optional[dict] = None
    ) -> Any:
        """
        PyTorch の関数を呼び, 式の乱数を引いたときだけ値を替える関数

        Parameters
        ----------
        func: Any
            呼ぶ関数
        types: Any
            渡した値の型 (使わない)
        args: tuple = ()
            引数
        kwargs: Optional[dict] = None
            名前を付けた引数

        Returns
        ----------
        value: Any
            関数の値
        """
        kwargs = kwargs or {}
        value = func(*args, **kwargs)
        if func not in (torch.randn, torch.rand, torch.randint) or (
            kwargs.get("generator") is None
        ):
            return value
        order = len(self.values)
        self.values.append(value)
        self.makers.append(partial(
            func, *(args[:1] if func is torch.randint else ()),
            dtype=value.dtype
        ))
        if order < len(self.given) and self.given[order].shape == value.shape:
            value = self.given[order]

        return value


class Weighed(NamedTuple):
    # 何件かだけで式を計算した結果. 途中の値の大きさ, 式ごとの値, 引いた乱数
    weight: Weight
    values: list[torch.Tensor]
    drawn: Draws


class Span(NamedTuple):
    # 取り出す形の軸 1 つ. 座標かデータの名前, 列の番号, 範囲の下限と上限
    name: str
    column: int
    low: float
    high: float


class Use:
    def __init__(self, item: Mapping, models: Iterable[str]):
        # 使う値の式と, 並べて見せる値の式を保存 (書いていなければ None)
        models = tuple(models)
        self.formula = read_used(item, models)

        # 説明に, 計算する式と違う式を出すかと, 1 件の値が範囲全体の図になるとき
        # の図の軸 (ならなければ空) を保存
        self.reworded = item.get("written") is not None
        self.axes = axes_of(item)

        # 立体の表面か平面の形の輪郭を取り出すなら, 書き方と, 軸 1 つを分ける数
        # を保存 (取り出さなければ None と 0). 式は, 条件を満たす側で負になる差
        # に替える
        self.shape = shape_of(item)
        self.cells = cells_of(item, self.shape)
        if self.shape:
            self.formula.tree = gap_of(self.formula, self.shape)

        # 分ける数を書いたかと, 配列の 1 マスの大きさを保存 (書いていなければ
        # None)
        self.counted = bool(self.shape) and item[self.shape.key] is not True
        self.widths = widths_of(item, self.shape)

        # 音として聞く値の, サンプリング周波数を保存 (書いていなければ None)
        self.rate = rate_of(item, self.shape)

        # 点の並びを道の形の図にもするかと, 列の名前 (書いていなければ None) を
        # 保存
        self.path = is_path(item, self.shape)
        self.columns = column_names(item, self.shape)

        # 使うときに, 計算する代わりに測った値を渡す名前と, 読み方を借りるデータ
        # の名前を保存 (配列か表で渡すなら None)
        self.takes = takes_of(item, self.shape)

        # 1 件が表の何行かになるデータで, 値が何の表の 1 行ごとか (書いていなけれ
        # ば None) を保存
        self.table = item.get("table")
        beside = item.get("beside")
        self.beside = None if beside is None else [
            read_used(given, models) for given in beside
        ]


class Viewer:
    # 使う値を, 学習の式とは別に計算する部分
    def __init__(
        self, composition: "Composition", joint: "Joint", loader: Any,
        split: str
    ):
        # 使う値の式を保存
        settings = composition.settings
        self.uses = {name: Use(item, settings["models"])
                     for name, item in settings["uses"].items()}

        # 使う値の式だけに微分があることもあるので, 途中の量を読み直した
        # コピーで計算 (学習の計算は変えない)
        self.composition = copy.copy(composition)
        self.composition.book = Book(
            settings["models"], settings["values"], settings["loops"],
            [*(formula.tree for use in self.uses.values()
               for formula in (use.formula, *(use.beside or []))),
             *(term.formula.tree for term in composition.terms.values())]
        )

        # モデルと求める値, 分割の名前を保存
        self.joint = joint
        self.split = split

        # 分割のデータ (無ければ None) と, 表に残せる件数を保存. 長さの違う列
        # は, 何件ずつ渡しても形が変わらないように, 残す件の中で先にそろえるの
        # で, 始めの何件かだけにする. 分割に分けずに毎回渡す表も, 1 行を 1 件と
        # みなす
        loaded = data_of(loader)
        if loaded is not None and composition.saved:
            # 書いたままの式で計算するので, 学習の前に計算した値の列は除く
            loaded = copy.copy(loaded)
            loaded.tensors = {name: value for name, value
                              in loaded.tensors.items()
                              if name not in composition.saved}
        self.handed = handed_rows(composition) if loaded is None else None
        self.data = self.full = self.handed if loaded is None else loaded
        self.count = 0
        if self.data is not None:
            uneven = any(isinstance(value, Padded)
                         for value in self.data.tensors.values())
            self.count = min(self.data.count, LISTED) if uneven else (
                self.data.count
            )
            order = torch.arange(self.count)
            self.data = copy.copy(self.data)
            self.data.tensors = {
                name: value[order] if isinstance(value, Padded) else value
                for name, value in self.data.tensors.items()
            }

        # 測った件の, 行の名前を保存 (検証やテストの代わりに学習用の件で測った
        # ときは, 学習用の名前)
        measured = "train" if split in composition.replaced else split
        self.row_names = composition.row_names if loaded is None else (
            composition.row_names.get(measured) or {}
        )

    @cached_property
    def spare(self) -> dict:
        """
        データの始めの 1 件と, 座標 1 点を返す関数

        書き間違えた名前を伝える文に全ての名前が並ぶように, 式が使わない名前に
        も渡す. 1 歩分の値を作り替える課題では, そこで足した名前も入る

        Parameters
        ----------
        None

        Returns
        ----------
        spare: dict
            名前から値
        """
        composition = self.composition
        places = {name: torch.full((1, item["size"]), float(item["low"]))
                  for name, item in composition.places.items()}
        # 毎回渡す表は, 決まっている値として全ての行が入っている
        made = {} if self.data is None or self.handed is not None else (
            self.prepared(self.data.picked(torch.arange(1)),
                          composition.generator(self.split))
        )
        spare = {**made, **places}

        return spare

    @cached_property
    def loose(self) -> bool:
        """
        1 件が何行かになるデータがあるかを返す関数

        1 枚のグラフを 1 件とするデータでは, 頂点や辺の値を何件か選ぶと, 選んだ
        グラフの全ての行がつながって返る

        Parameters
        ----------
        None

        Returns
        ----------
        loose: bool
            選んだ件の数と行の数が違うデータがあれば True
        """
        count = min(self.count, LISTED)
        loose = self.data is not None and any(
            len(value) != count for value
            in self.data.picked(torch.arange(count)).values()
        )

        return loose

    @cached_property
    def whole(self) -> bool:
        """
        いつも全ての件を一度に渡して計算する課題かを返す関数

        求める値の行とデータの件が 1 対 1 で対応することがある (入れる物を選ぶ
        課題の, 物ごとの値段など)

        Parameters
        ----------
        None

        Returns
        ----------
        whole: bool
            データのある, 試しながら探す課題と, 毎回渡す表のある課題と, 学習用の
            件と対応する値のある課題なら True (1 件が何行かになるデータは除く)
        """
        whole = self.data is not None and not self.loose and bool(
            self.composition.searched or self.composition.paired
            or self.handed is not None
        )

        return whole

    def prepared(
        self, rows: Mapping[str, torch.Tensor], generator: torch.Generator
    ) -> dict:
        """
        渡す件を計算するデバイスに移し, 学習と同じ関数で作り替える関数

        Parameters
        ----------
        rows: Mapping[str, torch.Tensor]
            データの件か座標
        generator: torch.Generator
            乱数生成器

        Returns
        ----------
        made: dict
            名前から値 (データが無ければ作り替えない)
        """
        made = move_to_device(rows, self.device())
        if self.data is not None and self.data.tensors.keys() & rows.keys():
            made = self.composition.prepared(self.joint, made, generator)

        return made

    def given(self) -> frozenset:
        """
        データの件から決まる値の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: frozenset
            渡したデータと, 作り替えるときに足した値の名前
        """
        names = frozenset(self.spare) - frozenset(self.composition.places)
        if self.handed is not None:
            names |= frozenset(map(normal_name, self.handed.tensors))

        return names

    def taken(self) -> frozenset:
        """
        課題の式で使っている名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: frozenset
            データ, 座標, 決まっている値, 求める値, モデル, 途中の量の名前
        """
        composition = self.composition
        book = composition.book
        names = frozenset([
            *self.spare, *composition.places, *composition.fixed,
            *composition.settings["unknowns"], *book.models, *book.outputs,
            *book.rows, *book.owners
        ])

        return names

    def kind(self, formula: Formula) -> str:
        """
        式の値が, 何から決まるかを返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        kind: str
            DATA, PLACES, DRAWN, FIXED のどれか

        Raises
        ----------
        FormulaError
            データと範囲の座標の両方を使う場合
        """
        composition = self.composition
        used = composition.uses(formula)
        places = [name for name in composition.places if name in used]
        # 件と一緒に行を選ぶ値も, 件から決まる (座標の図では, 値の全てを使う)
        followed = frozenset() if places else {*composition.followed}
        if places and used & self.given():
            raise FormulaError(
                f"データと、範囲から引く座標 ({'、'.join(places)}) の両方は使え"
                "ません。どちらか一方だけの式にしてください。"
            )
        kind = (
            DATA if used & (self.given() | followed) else PLACES if places
            else DRAWN if used & {*DRAWS} else FIXED
        )
        if self.handed is not None and used & {*DRAWS}:
            # 雑音から作る式に混ぜる並びは, 件ごとの値ではない
            kind = DRAWN

        return kind

    def scope(
        self, rows: Mapping[str, torch.Tensor], count: int,
        generator: Optional[torch.Generator] = None,
        unknowns: Optional[Mapping[str, torch.Tensor]] = None
    ) -> Scope:
        """
        渡した件か点で, 名前の値を引くものを作る関数

        Parameters
        ----------
        rows: Mapping[str, torch.Tensor]
            データの件か座標
        count: int
            件の数
        generator: Optional[torch.Generator] = None
            乱数生成器 (None なら, いつも同じ乱数を始めから引く)
        unknowns: Optional[Mapping[str, torch.Tensor]] = None
            求める値の代わりに使う, 探す部品が渡す値 (None なら今の値)

        Returns
        ----------
        scope: Scope
            式に渡す Scope. 1 つの Scope で計算した式は, 途中の量に使った乱数も
            同じになる
        """
        composition = self.composition
        if generator is None:
            generator = composition.generator(self.split)

        # 件数という名前を課題の中で使っていれば, その値を優先
        named = {COUNT: count}
        if COUNT in {*composition.fixed, *composition.settings["unknowns"]}:
            named = {}
        made = self.prepared(rows, generator)
        values = {**named, **self.spare, **made}
        if isinstance(made, Batch):
            # 件と対応する値の行を選べるように, 選んだ件の番号を残す
            values = Batch(values, made.index, made.numbered)
        with double_numbers(composition.searched):
            scope = composition.scope(self.joint, values, generator, unknowns)

        return scope

    def value(self, formula: Formula, scope: Scope) -> torch.Tensor:
        """
        式の値を計算する関数

        Parameters
        ----------
        formula: Formula
            式
        scope: Scope
            名前から値を引くもの

        Returns
        ----------
        value: torch.Tensor
            値
        """
        composition = self.composition
        with double_numbers(composition.searched), torch.set_grad_enabled(
            composition.sloped
        ):
            value = compute(formula.tree, scope)
            check_single(formula.text, value)
            value = tensor_of(value).detach()

        return value

    def picked(
        self, rows: Optional[Mapping[str, torch.Tensor]], index: torch.Tensor
    ) -> Mapping[str, torch.Tensor]:
        """
        番号で選んだ件か点を返す関数

        Parameters
        ----------
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None. どちらも使わなければ空)
        index: torch.Tensor
            件か点の番号

        Returns
        ----------
        chosen: Mapping[str, torch.Tensor]
            名前から値
        """
        chosen = self.data.picked(index) if rows is None else {
            name: value[index] for name, value in rows.items()
        }

        return chosen

    def item_axis(
        self, part: Part, rows: Optional[Mapping[str, torch.Tensor]],
        size: int, alone: bool
    ) -> Optional[int]:
        """
        式の値の, 件か点が並ぶ軸を返す関数

        始めの何件かと 1 件だけで計算し, 長さが変わった軸に件が並ぶとみなす

        Parameters
        ----------
        part: Part
            式
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        size: int
            件か点の数
        alone: bool
            1 件だけで計算したときと同じ値になるかも確かめるか (PyTorch の乱数の
            種を決めるので, untouched の中で使う)

        Returns
        ----------
        axis: Optional[int]
            軸 (件の無い値なら None)

        Raises
        ----------
        FormulaError
            件ごとに値が決まらない場合
        """
        if part.kind == FIXED:
            return None
        if part.kind == DATA and self.loose:
            return self.row_axis(part, size, alone)
        unit = "点" if part.kind == PLACES else "件"
        count = min(size, TRIED)
        with Draws() as few:
            single = self.value(part.formula, self.scope(
                self.picked(rows, torch.arange(1)), 1
            ))
        if alone:
            # モデルの中で引く乱数も, 計算し直すときと同じにする
            torch.default_generator.manual_seed(0)
        with Draws() as many:
            value = self.value(part.formula, self.scope(
                self.picked(rows, torch.arange(count)), count
            ))
        axes = changed_axes(value.shape, single.shape, count)
        drawn = [changed_axes(after.shape, before.shape, count)
                 for after, before in zip(many.values, few.values)]
        fixed = count == 1 or part.kind == DRAWN and not any(drawn)
        if value.ndim and axes == [] and fixed:
            # 1 件しか無いときと, 作る数を式に書いたときは, 先頭の軸とみなす
            return 0
        if axes == []:
            raise FormulaError(GATHERED.format(unit=unit))
        if axes is None or len(axes) != 1:
            raise FormulaError(RESHAPED.format(unit=unit))

        # ほかの件を, データも乱数も同じ件に替えて計算し, 値が変わらないかを
        # 確認 (件の数は変えないので, 引く乱数の並びは同じになる)
        for index in (0, count - 1) if alone else ():
            chosen = torch.full((count,), index)
            other = self.redone(part.formula, self.picked(rows, chosen),
                                many.values, drawn, chosen)
            if not is_same(value.select(axes[0], index),
                           other.select(axes[0], index)):
                raise FormulaError(COUPLED.format(unit=unit))

        # sort(t) と argsort(t) は, 始めから小さい順のデータでは同じ件だけを渡し
        # ても値が変わらないので, 件を 1 つずつずらした値も同じだけずれるかを確認
        if alone and count > 1 and self.is_ordered(part, rows, many.values,
                                                   drawn, value, axes[0]):
            raise FormulaError(COUPLED.format(unit=unit))
        if alone and count > 1 and self.is_mixed(part, rows, many.values,
                                                 drawn, value, axes[0]):
            raise FormulaError(COUPLED.format(unit=unit))

        return axes[0]

    def redone(
        self, formula: Formula, given: Mapping[str, torch.Tensor],
        draws: Sequence[torch.Tensor], places: Sequence[Optional[list[int]]],
        chosen: torch.Tensor, stream: Optional[str] = None
    ) -> torch.Tensor:
        """
        乱数もデータと同じ件の値に替えて, 式の値を計算し直す関数

        Parameters
        ----------
        formula: Formula
            式
        given: Mapping[str, torch.Tensor]
            選んだ件か点の値
        draws: Sequence[torch.Tensor]
            元の並びで式が引いた乱数の値 (引いた順)
        places: Sequence[Optional[list[int]]]
            乱数の値ごとの, 件か点が並ぶ軸
        chosen: torch.Tensor
            選んだ件か点の, 元の並びでの番号
        stream: Optional[str] = None
            元の並びで使った乱数の名前 (generator_of に渡す名前)

        Returns
        ----------
        value: torch.Tensor
            値 (モデルの中で引く乱数は, いつも同じ種から引く)
        """
        torch.default_generator.manual_seed(0)
        with Draws([item.index_select(place[0], chosen)
                    if place and len(place) == 1 else item
                    for item, place in zip(draws, places)]):
            value = self.value(formula, self.scope(
                given, len(chosen), stream and generator_of(stream)
            ))

        return value

    def is_mixed(
        self, part: Part, rows: Optional[Mapping[str, torch.Tensor]],
        draws: Sequence[torch.Tensor], places: Sequence[Optional[list[int]]],
        value: torch.Tensor, axis: int
    ) -> bool:
        """
        一番近い相手を選ぶ計算のように, 件か点によってはほかの件の値も使う式かを
        返す関数

        選ばれた相手が自分自身の件では, ほかの件を替えても値が変わらない. 自分自身
        が選ばれないように組み替えた件 (rearranged) で, 1 件だけの値と比べる

        Parameters
        ----------
        part: Part
            式
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        draws: Sequence[torch.Tensor]
            式が引いた乱数の値 (引いた順)
        places: Sequence[Optional[list[int]]]
            乱数の値ごとの, 件か点が並ぶ軸
        value: torch.Tensor
            元の並びで計算した値
        axis: int
            値の, 件か点が並ぶ軸

        Returns
        ----------
        mixed: bool
            ほかの件の値も使うなら True
        """
        count, formula = value.shape[axis], part.formula
        indexes, stream = range(count), "use rearranged"
        given = self.rearranged(part, rows, count)
        size = count + len(FACTORS)
        torch.default_generator.manual_seed(0)
        try:
            with Draws() as drawn:
                whole = self.value(formula, self.scope(
                    given, size, generator_of(stream)
                ))
            counted = changed_axes(whole.shape, value.shape, size) == [axis]
        except FAILURES:
            counted = False
        if counted:
            draws, value = drawn.values, whole
        else:
            # 組み替えた件を計算できないモデルでは, 元の件のうち, まだ確かめてい
            # ない件で確認
            indexes, stream = range(1, count - 1), None
            given = self.picked(rows, torch.arange(count))

        return any(self.changes_alone(formula, given, draws, places, value,
                                      axis, index, stream)
                   for index in indexes)

    def changes_alone(
        self, formula: Formula, given: Mapping[str, torch.Tensor],
        draws: Sequence[torch.Tensor], places: Sequence[Optional[list[int]]],
        value: torch.Tensor, axis: int, index: int, stream: Optional[str]
    ) -> bool:
        """
        1 件の値が, ほかの件を替えると変わるかを返す関数

        1 件だけの計算は軽いので先に比べ, 違うときだけ, 全てを同じ件にして件の数
        をそろえて比べる (件の数を使う式と, モデルの中で乱数を引く式は, 1 件だけ
        にすると値が変わる)

        Parameters
        ----------
        formula: Formula
            式
        given: Mapping[str, torch.Tensor]
            元の並びの値
        draws: Sequence[torch.Tensor]
            元の並びで式が引いた乱数の値 (引いた順)
        places: Sequence[Optional[list[int]]]
            乱数の値ごとの, 件か点が並ぶ軸
        value: torch.Tensor
            元の並びで計算した値
        axis: int
            値の, 件か点が並ぶ軸
        index: int
            件か点の番号
        stream: Optional[str]
            元の並びで使った乱数の名前 (None なら, いつもの乱数)

        Returns
        ----------
        changes: bool
            変わるなら True
        """
        for count in (1, value.shape[axis]):
            chosen = torch.full((count,), index)
            again = self.redone(formula, rows_of(given, chosen), draws, places,
                                chosen, stream)
            if again.shape[axis] == count and is_same(
                value.select(axis, index), again.select(axis, index % count)
            ):
                return False

        return True

    def rearranged(
        self, part: Part, rows: Optional[Mapping[str, torch.Tensor]],
        count: int
    ) -> Mapping[str, torch.Tensor]:
        """
        次の何件かの値を, 式で使う名前ごとに 1 件ずつずらし, 始めの件を大きくした
        件と小さくした件を後ろに足して返す関数

        公開のモデルや学習した後のモデルでは, 組になる 2 つの値 (画像と説明など)
        は, どの件でも自分の組が一番近い. 組をずらすと, ほかの件の方が近くなる. 同
        じ値どうしを比べる式では, 大きくした件が一番大きく, 小さくした件が一番小
        さくなる

        Parameters
        ----------
        part: Part
            式
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        count: int
            件か点の数

        Returns
        ----------
        given: Mapping[str, torch.Tensor]
            名前から値 (件か点の数は, count に FACTORS の数を足したもの)
        """
        size = self.count if rows is None else min(
            map(len, rows.values()), default=count
        )
        given = self.picked(rows, (torch.arange(count) + count) % size)
        used, step, moved = self.composition.uses(part.formula), 0, {}
        for name, value in given.items():
            if normal_name(name) in used:
                value, step = value.roll(step, 0), step + 1
            moved[name] = torch.cat([value, *(
                resized(value[:1], factor) for factor in FACTORS
            )])
        if isinstance(given, Batch):
            index = torch.cat([given.index, given.index[:1].repeat(
                len(FACTORS)
            )])
            moved = Batch(moved, index, given.numbered)

        return moved

    def is_ordered(
        self, part: Part, rows: Optional[Mapping[str, torch.Tensor]],
        draws: Sequence[torch.Tensor], places: Sequence[Optional[list[int]]],
        value: torch.Tensor, axis: int
    ) -> bool:
        """
        件か点を 1 つずつずらして並べると, 1 件ずつの値が変わる式かを返す関数

        逆の順に並べると, argsort の番号がたまたま合うことがあるので, ずらす

        Parameters
        ----------
        part: Part
            式
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        draws: Sequence[torch.Tensor]
            式が引いた乱数の値 (引いた順)
        places: Sequence[Optional[list[int]]]
            乱数の値ごとの, 件か点が並ぶ軸
        value: torch.Tensor
            元の並びで計算した値
        axis: int
            値の, 件か点が並ぶ軸

        Returns
        ----------
        ordered: bool
            変わるなら True (モデルの中や pick で乱数を引くと, ずらした値と比べ
            られないので False)
        """
        count = value.shape[axis]
        order = torch.arange(count)
        torch.default_generator.manual_seed(0)
        with Draws([
            item.roll(1, place[0]) if place and len(place) == 1 else item
            for item, place in zip(draws, places)
        ]):
            other = self.value(part.formula, self.scope(
                self.picked(rows, order.roll(1)), count
            ))
        if is_same(value.roll(1, axis), other):
            return False
        torch.default_generator.manual_seed(1)
        with Draws(draws):
            again = self.value(part.formula, self.scope(
                self.picked(rows, order), count, generator_of("use order")
            ))
        ordered = is_same(value, again)

        return ordered

    def row_axis(self, part: Part, size: int, alone: bool) -> int:
        """
        1 件が何行かになるデータの式の値の, 行が並ぶ軸を返す関数

        件を 1 つずつ計算した値をつなげると, 何件かを一度に計算した値と同じに
        なる軸を探す

        Parameters
        ----------
        part: Part
            データから決まる式
        size: int
            件の数
        alone: bool
            1 件だけで計算したときと同じ値になるかも確かめるか

        Returns
        ----------
        axis: int
            軸

        Raises
        ----------
        FormulaError
            件ごとに値が決まらない場合
        """
        count = min(size, TRIED)
        with Draws() as many:
            value = self.value(part.formula, self.scope(
                self.data.picked(torch.arange(count)), count
            ))
        singles, draws = zip(*(self.lone(part.formula, index)
                               for index in range(count)))
        axis = joined_axis(value.shape, [item.shape for item in singles])
        if axis is None:
            same = all(item.shape == value.shape for item in singles)
            raise FormulaError((GATHERED if same else RESHAPED).format(
                unit="件"
            ))

        # データの名前だけの式は, その件のデータそのもの. 辺の両端の番号は, 何
        # 件かをつなげると後の件の分がずれるが, 1 件だけで渡せば元の番号になる
        if not alone or count == 1 or part.formula.text in self.data.tensors:
            return axis

        # 乱数も, 一度に計算したときのその件の値に替えて計算し, 値が変わらない
        # かを確認
        places = [joined_axis(item.shape, shapes) for item, *shapes in zip(
            many.values, *([item.shape for item in drawn] for drawn in draws)
        )]
        pieces = value.split([item.shape[axis] for item in singles], axis)
        for index in range(count):
            # 乱数を引かない式の間の件は, 軸を探すときに計算した値と比べて済ませる
            if 0 < index < count - 1 and not many.values and is_same(
                pieces[index], singles[index]
            ):
                continue
            given = [item if place is None else item.split(
                [drawn[order].shape[place] for drawn in draws], place
            )[index] for order, (item, place)
                in enumerate(zip(many.values, places))]
            other = self.lone(part.formula, index, given, seed=0)[0]
            if not is_same(pieces[index], other):
                again = self.lone(part.formula, index, given, seed=1)[0]
                raise FormulaError(
                    COUPLED.format(unit="件") if is_same(other, again)
                    else DRAWING
                )

        return axis

    def lone(
        self, formula: Formula, index: int,
        given: Sequence[torch.Tensor] = (), seed: Optional[int] = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        データの 1 件だけを渡して, 式の値を計算する関数

        Parameters
        ----------
        formula: Formula
            式
        index: int
            件の番号
        given: Sequence[torch.Tensor] = ()
            式が引く乱数の代わりに渡す値 (引く順)
        seed: Optional[int] = None
            モデルの中で引く乱数の種 (None なら決めない)

        Returns
        ----------
        found: tuple[torch.Tensor, list[torch.Tensor]]
            値と, 式が引いた乱数の値
        """
        if seed is not None:
            torch.default_generator.manual_seed(seed)
        with Draws(given) as draws:
            value = self.value(formula, self.scope(
                self.data.picked(torch.tensor([index])), 1
            ))
        found = value, draws.values

        return found

    def beside(self, name: str, kind: str) -> list[Part]:
        """
        使う値と並べて見せる式を返す関数

        Parameters
        ----------
        name: str
            使う値の名前
        kind: str
            使う値が何から決まるか

        Returns
        ----------
        parts: list[Part]
            式. 書いていなければ, 使う値の式に直に書いたデータ

        Raises
        ----------
        FormulaError
            件や点がそろわない場合
        """
        use = self.uses[name]
        if use.beside is None:
            parts = [Part(formula.text, formula, self.kind(formula))
                     for formula in self.passed(use.formula)]
            return [part for part in parts if self.is_beside(kind, part.kind)]
        parts = []
        for formula in use.beside:
            with labeled(formula.text):
                source = self.kind(formula)
                if source == FIXED:
                    # 名前の書き間違いなら, ここで無い名前を伝える
                    self.value(formula, self.scope({}, 1))
                paired = self.is_beside(kind, source) or (
                    self.whole and {kind, source} == {DATA, FIXED}
                )
                if not paired or formula.text == name:
                    raise FormulaError(
                        f"「{name}」と件や点がそろわないので、並べられません。"
                    )
            parts.append(Part(formula.text, formula, source))

        return parts

    def is_beside(self, kind: str, other: str) -> bool:
        """
        2 つの値の件か点がそろうかを, 値が何から決まるかだけで返す関数

        Parameters
        ----------
        kind: str
            使う値が何から決まるか
        other: str
            並べて見せる値が何から決まるか

        Returns
        ----------
        beside: bool
            そろうなら True (毎回渡す表の行は, 雑音から作った値の件とは別)
        """
        apart = self.handed is not None and {kind, other} == {DATA, DRAWN}
        beside = is_paired(kind, other) and not apart

        return beside

    def found(
        self, name: str, count: int, alone: bool = False, lined: bool = False
    ) -> Found:
        """
        使う値 1 つと, 並べて見せる値を計算する関数

        Parameters
        ----------
        name: str
            使う値の名前
        count: int
            件の数か, 座標の軸 1 つの点の数
        alone: bool = False
            1 件だけで計算したときと同じ値になるかも確かめるか
        lined: bool = False
            座標から決まる値で, 動かす座標を 1 つにするか

        Returns
        ----------
        found: Found
            計算した結果

        Raises
        ----------
        FormulaError
            計算できない場合と, 件ごとに値が決まらない場合
        """
        use = self.uses[name]
        kind = self.kind(use.formula)
        beside = self.beside(name, kind)
        main = Part(name, use.formula, kind)
        if self.whole and DATA in (kind, *(part.kind for part in beside)):
            # 毎回渡す表から取り出す形は, 表の全体で 1 つになる
            shaped = self.handed is not None and use.shape
            if shaped or not self.is_separate(main, beside):
                return self.whole_found(main, beside)
        rows, axes, size = {}, [], count
        if kind == PLACES:
            moving = self.moving(use.formula)
            rows, axes = self.grid(moving[:1] if lined else moving, count)
            size = len(next(iter(rows.values())))
        elif DATA in (kind, *(part.kind for part in beside)):
            rows, size = None, min(count, self.count)

        # 件が並ぶ軸. 省いた beside のうち, 並べられないデータは見せない
        lines = {name: self.item_axis(main, rows, size, alone)}
        for part in beside:
            try:
                with labeled(part.title):
                    axis = self.item_axis(part, rows, size, alone)
                    if self.loose and part.kind == DATA != kind and any(
                        self.lone(part.formula, index)[0].shape[axis] != 1
                        for index in range(size)
                    ):
                        raise FormulaError(UNPAIRED)
                    lines[part.title] = axis
            except FormulaError:
                if use.beside is not None:
                    raise
        parts = [part for part in (main, *beside) if part.title in lines]

        # 使う値と並べる値を計算
        if kind == DATA and self.loose:
            shown, sizes = self.item_rows(parts, lines, size)
        else:
            shown, sizes = self.batched(parts, lines, rows, size), None

        # 使う値を最後に並べる. 省いた beside は, 使う値と同じ形のものだけ
        first, *others = shown
        if use.beside is None:
            others = [item for item in others
                      if item.value.shape[1:] == first.value.shape[1:]]
        found = Found(name, use.formula.text, kind, [*others, first],
                      {part.title: part.kind for part in parts}, rows or {},
                      axes, sizes, lined=lined and kind == PLACES)

        return found

    def listed(self, found: Found) -> int:
        """
        使う値を 1 行が 1 件の表にするときの, 行の数の上限を返す関数

        Parameters
        ----------
        found: Found
            始めの何件かで計算した結果

        Returns
        ----------
        listed: int
            件の数. データから決まる値は, 1 つの表に残す数の上限を超えない限り,
            全ての件. 乱数から作る値は, 何件でも作れるので決まった数
        """
        if DATA not in found.sources.values():
            return LISTED
        listed = min(self.count, most_rows(item.value for item in found.shown),
                     *((GROUPS,) if self.loose else ()))

        return listed

    def is_separate(self, main: Part, beside: Iterable[Part]) -> bool:
        """
        使う値と並べる値が, 1 件ずつ計算しても同じ値になるかを返す関数

        Parameters
        ----------
        main: Part
            使う値の式
        beside: Iterable[Part]
            並べて見せる式

        Returns
        ----------
        separate: bool
            どれも 1 件ずつ計算できるなら True
        """
        parts = [main, *beside]
        if any(part.kind == FIXED for part in parts):
            return False
        try:
            with untouched(self.joint):
                for part in parts:
                    self.item_axis(part, None, self.count, True)
        except FormulaError:
            return False

        return True

    def whole_found(self, main: Part, beside: list[Part]) -> Found:
        """
        全ての件を一度に渡して, 使う値と並べて見せる値を計算する関数

        Parameters
        ----------
        main: Part
            使う値の式
        beside: list[Part]
            並べて見せる式

        Returns
        ----------
        found: Found
            計算した結果

        Raises
        ----------
        FormulaError
            計算できない場合と, 並べる値と行が合わない場合
        """
        total = self.full.count
        rows = self.full.picked(torch.arange(total))
        scope = self.scope(rows, total,
                           self.composition.generator(self.split))
        value = self.value(main.formula, scope).cpu()
        size = len(value) if value.ndim else 1
        shown, orders, plain, aligned = [], [], [], []
        written = self.uses[main.title].beside is not None
        if not written and not (
            value.ndim and size == total and self.is_aligned(main.formula)
        ):
            # 値段[順番] のような, 件の順に並ばない値の横に, 件ごとの値を黙って
            # 並べない
            beside = []
        for part in (*beside, main):
            with labeled(part.title) if part is not main else nullcontext():
                item = value if part is main else (
                    self.value(part.formula, scope).cpu()
                )
                count = len(item) if item.ndim else 1
                if not written and item.shape != value.shape:
                    continue
                if count != size and 1 not in (count, size) and (
                    DATA in (part.kind, main.kind)
                ):
                    raise FormulaError(MISCOUNTED.format(
                        name=main.title, size=size, count=count
                    ))
            shown.append(Shown(part.title, item))
            if item.ndim and count == size == total:
                aligned.append(self.is_aligned(part.formula))
                if aligned[-1] is False:
                    orders.extend(self.orders(part.formula))
                elif aligned[-1] and part.kind == DATA:
                    plain.append(part.formula.text)

        # 件の順の値と, 順番の求める値の並びの値は, 同じ行に並べない
        if orders and plain:
            names = list(dict.fromkeys(orders))
            data = plain[0] if plain[0].isidentifier() else f"({plain[0]})"
            raise FormulaError(REORDERED.format(
                orders="、".join(names), order=names[0], data=data
            ))
        matched = bool(plain) and len(aligned) > 1 and all(aligned)
        found = Found(main.title, main.formula.text, FIXED, shown,
                      {part.title: part.kind for part in (*beside, main)}, {},
                      [], None, total, matched)

        return found

    def orders(self, formula: Formula) -> list[str]:
        """
        式が使う, 順番の求める値の名前を返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        names: list[str]
            名前 (使わなければ空)
        """
        used = self.composition.uses(formula)
        names = [
            name for name, item
            in self.composition.settings["unknowns"].items()
            if normal_name(name) in used and kind_of(item) == "order"
        ]

        return names

    def is_aligned(self, formula: Formula) -> Optional[bool]:
        """
        値の行が, データの件と 1 対 1 で対応するかを返す関数

        データの件と求める値を 1 つずつずらして計算すると, 対応する値だけが同じ
        だけずれる. 今の答えは, 何も選ばないときのように全ての行が同じ値になり,
        見分けられないことがあるので, 無作為に引いた求める値で確かめる

        Parameters
        ----------
        formula: Formula
            式 (値の行の数は, データの件の数)

        Returns
        ----------
        aligned: Optional[bool]
            あり得る並び方の全てで対応するなら True. 順番の求める値が件の番号の
            並びで, どの並び方でも対応しないなら False. どちらとも言い切れなけれ
            ば None (全ての行が同じ値のときや, 料金を順に足した値など)
        """
        names = [normal_name(name) for name in self.full.tensors]
        if self.full.count == 1 or normal_name(formula.text.strip()) in names:
            return True
        near = self.near(formula)
        layouts = self.squared(self.expanded(self.layouts, formula))
        if not layouts:
            return None
        moves = []
        try:
            values = [self.value(formula, self.shifted(None, guess))
                      for guess in self.guesses]
            if all(is_close(value.roll(1, 0), value, near)
                   for value in values):
                return None
            for layout in layouts:
                moves.append(all(is_close(
                    value.roll(1, 0),
                    self.value(formula, self.shifted(layout, guess)), near
                ) for value, guess in zip(values, self.guesses)))
        except (FormulaError, *FAILURES):
            return None
        orders = self.orders(formula)
        numbers = bool(orders) and all(
            layout.get(name) == NUMBERS_OF_ITEMS
            for layout in layouts for name in orders
        )
        aligned = True if all(moves) else (
            False if numbers and not any(moves) else None
        )

        return aligned

    def near(self, formula: Formula) -> float:
        """
        式の値が同じとみなす, 差の割合を返す関数

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        near: float
            割合. 試しながら探す課題は倍精度で計算するので狭く, 勾配で解く課題と
            モデルを使う式は単精度なので広く取る
        """
        composition = self.composition
        precise = composition.searched and not (
            composition.uses(formula) & {*composition.book.models}
        )

        return CLOSE if precise else ROUNDED

    @cached_property
    def guesses(self) -> list[dict]:
        """
        無作為に引いた求める値の組を返す関数

        [2, 1, 0] のような順番では, 番号に 1 を足した値と行を 1 つずらした値が同
        じになり, 並び方を見分けられないので, ほかにあれば使わない

        Parameters
        ----------
        None

        Returns
        ----------
        guesses: list[dict]
            組ごとの, 名前から値 (探す部品か学習が渡す値と同じ形)
        """
        unknowns, count = self.joint.unknowns, self.full.count
        orders = [name for name, item in unknowns.settings.items()
                  if item.get("order") == count]
        generator = generator_of("use guess")
        drawn = [move_to_device(item, self.device()) for item in (
            unknowns.samples(0, DRAWN_GUESSES) if isinstance(unknowns, Plan)
            else [unknowns.draw(generator) for _ in range(GUESSES)]
        )]
        clear = [item for item in drawn if not any(torch.equal(
            item[name].roll(1), (item[name] + 1) % count
        ) for name in orders)]
        guesses = (clear or drawn)[:GUESSES]

        return guesses

    @cached_property
    def layouts(self) -> list[dict]:
        """
        データの件の数と同じ長さの軸を持つ値の, あり得る並び方を返す関数

        同じ長さでも, 件の順に並ぶとは限らない (荷物と車が 6 つずつの課題の, 車ご
        との上限など). 件をどの順に並べても同じ課題なので, データの件を 1 つずつ
        ずらしても, 小さくする式と条件の値が変わらない並び方だけを残す

        Parameters
        ----------
        None

        Returns
        ----------
        layouts: list[dict]
            並び方ごとの, 名前から件の順に並ぶ軸 (順番の求める値が件の番号の並び
            なら NUMBERS_OF_ITEMS). 式から絞れなかった名前は書かない
        """
        given, rest = [], []
        for term in self.composition.terms.values():
            used = self.composition.uses(term.formula) & self.given()
            (given if used else rest).append(term.formula)

        # データを使う式どうしで残る並び方が食い違えば, 何も言い切らない
        layouts: list[dict] = [{}]
        for formula in given:
            layouts = self.narrowed(layouts, formula)
            if not layouts:
                return [{}]

        # データを使わない式 (開く[担当] >= 1 など) は, さらに絞れるときだけ使う
        for formula in rest:
            layouts = self.narrowed(layouts, formula) or layouts

        return self.squared(layouts)

    @cached_property
    def choices(self) -> dict:
        """
        データの件の数と同じ長さの軸を持つ値の, 並び方の候補を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        choices: dict
            名前から, 件の順に並ぶ軸の候補 (最後は, 同じ長さの軸の全て). データの
            先頭の軸はいつも件の順なので, 残りの軸だけを書く
        """
        composition, count = self.composition, self.full.count
        settings = composition.settings["unknowns"]
        choices = {}
        for name, value in {
            **composition.fixed, **self.joint.unknowns.actual(),
            **self.full.tensors
        }.items():
            if not isinstance(value, torch.Tensor):
                continue
            data = name in self.full.tensors
            axes = [axis for axis, size in enumerate(value.shape)
                    if size == count and not (data and axis == 0)]
            if settings.get(name, {}).get("order") == count:
                choices[name] = [NUMBERS_OF_ITEMS, (0,)]
            elif axes:
                choices[name] = [picks for size in range(len(axes) + 1)
                                 for picks in combinations(axes, size)]

        return choices

    def narrowed(
        self, layouts: Iterable[dict], formula: Formula
    ) -> list[dict]:
        """
        並び方のうち, 1 つの式の値が変わらないものだけを残す関数

        Parameters
        ----------
        layouts: Iterable[dict]
            これまでに残った並び方
        formula: Formula
            小さくする式か条件

        Returns
        ----------
        kept: list[dict]
            残った並び方 (この式で決まる名前を足す. 食い違うときと, 多過ぎるとき
            は空)
        """
        kept = [
            {**layout, **fit} for layout, fit
            in product(layouts, self.unchanged(formula))
            if all(layout.get(name, pick) == pick
                   for name, pick in fit.items())
        ]

        return kept if len(kept) <= LAYOUTS else []

    def unchanged(self, formula: Formula) -> list[dict]:
        """
        データの件を 1 つずつずらしても, 式の値が変わらない並び方を返す関数

        Parameters
        ----------
        formula: Formula
            小さくする式か条件

        Returns
        ----------
        fits: list[dict]
            式が使う名前の並び方. 前の時刻までの合計のように, 件の順番に意味があ
            る式はどの並び方でも値が変わり, 手がかりにならないので, 何も決めない
            並び方 1 つだけ. 候補が多過ぎる式も同じ
        """
        layouts = self.expanded([{}], formula)
        before = [self.amounts(formula, None, guess) for guess in self.guesses]
        fits = []
        for layout in layouts:
            pairs = zip(before, (self.amounts(formula, layout, guess)
                                 for guess in self.guesses))
            if all(first is not None and second is not None
                   and is_close(first, second, self.near(formula))
                   for first, second in pairs):
                fits.append(layout)

        return fits or [{}]

    def expanded(
        self, layouts: Iterable[dict], formula: Formula
    ) -> list[dict]:
        """
        式が使う名前だけの並び方にし, 決まっていない名前は候補の全てを試す形に
        する関数

        Parameters
        ----------
        layouts: Iterable[dict]
            並び方
        formula: Formula
            式

        Returns
        ----------
        expanded: list[dict]
            式が使う名前の全てを決めた並び方 (多過ぎれば空)
        """
        used = self.composition.uses(formula)
        options = {name: picks for name, picks in self.choices.items()
                   if normal_name(name) in used}
        found: dict = {}
        for layout in layouts:
            free = [[layout[name]] if name in layout else picks
                    for name, picks in options.items()]
            if math.prod(map(len, free)) > LAYOUTS:
                return []
            found.update(dict.fromkeys(product(*free)))
        expanded = [dict(zip(options, picks)) for picks in found]

        return expanded if len(expanded) <= LAYOUTS else []

    def squared(self, layouts: list[dict]) -> list[dict]:
        """
        行と列を入れ替えても同じ距離の表は, 列も件の順に並ぶとみなす関数

        Parameters
        ----------
        layouts: list[dict]
            並び方

        Returns
        ----------
        kept: list[dict]
            列も件の順に並ぶ並び方 (無ければ渡したまま)
        """
        square = [
            name for name, value in self.full.tensors.items()
            if name in self.choices and value.ndim == 2
            and is_close(value, value.transpose(0, 1), CLOSE)
        ]
        kept = [layout for layout in layouts if all(
            layout.get(name, self.choices[name][-1]) == self.choices[name][-1]
            for name in square
        )]

        return kept or layouts

    def amounts(
        self, formula: Formula, layout: Optional[Mapping],
        guess: Mapping[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """
        小さくする式か条件の値を, 行の並ぶ順に依らない形で返す関数

        Parameters
        ----------
        formula: Formula
            小さくする式か条件
        layout: Optional[Mapping]
            件を 1 つずつずらすときの並び方 (None ならずらさない)
        guess: Mapping[str, torch.Tensor]
            求める値

        Returns
        ----------
        amounts: Optional[torch.Tensor]
            小さい順に並べた値 (条件なら左と右の差. 計算できなければ None)
        """
        composition = self.composition
        scope = self.shifted(layout, guess)
        with double_numbers(composition.searched), torch.set_grad_enabled(
            composition.sloped
        ):
            try:
                value = (formula.value if formula.relation is None
                         else formula.gap)(scope).detach()
            except (FormulaError, *FAILURES):
                return None
        value = value.abs() if value.is_complex() else value

        return value.flatten().sort().values

    def shifted(
        self, layout: Optional[Mapping], guess: Mapping[str, torch.Tensor]
    ) -> Scope:
        """
        データの件を 1 つずつずらして, 名前の値を引くものを作る関数

        Parameters
        ----------
        layout: Optional[Mapping]
            名前から, 件の順に並ぶ軸 (None ならずらさない)
        guess: Mapping[str, torch.Tensor]
            求める値

        Returns
        ----------
        scope: Scope
            式に渡す Scope
        """
        count = self.full.count
        order, moves = torch.arange(count), layout or {}
        rows = self.full.picked(order if layout is None else order.roll(1))
        rows = {name: rolled(value, moves.get(name, ()))
                for name, value in rows.items()}
        scope = self.scope(rows, count, self.composition.generator(self.split),
                           guess)
        for name in moves.keys() - rows.keys():
            key = normal_name(name)
            scope.values[key] = rolled(scope.values[key], moves[name])

        return scope

    def batched(
        self, parts: list[Part], lines: Mapping[str, Optional[int]],
        rows: Optional[Mapping[str, torch.Tensor]], size: int
    ) -> list[Shown]:
        """
        1 件が 1 行の値を, 何件かずつ計算する関数

        Parameters
        ----------
        parts: list[Part]
            計算する式 (先頭が使う値)
        lines: Mapping[str, Optional[int]]
            見出しから, 件か点が並ぶ軸 (件の無い値なら None)
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        size: int
            件か点の数

        Returns
        ----------
        shown: list[Shown]
            計算した値
        """
        # データの件は, 学習と同じ件数ずつ計算 (1 回に渡せる件数はモデルの
        # 大きさで決まるため). 座標の点と乱数から作る件は, 途中で画像などを作
        # る式のときだけ分ける. 並べる値は使う値と同じ Scope で計算し, 途中の
        # 量に使った乱数をそろえる
        step, draws = (self.data.size, []) if parts[0].kind == DATA else (
            self.portion(parts, lines, rows, size)
        )
        generator = self.composition.generator(self.split)
        values: dict = {part.title: [] for part in parts}
        for start in range(0, size, step):
            length = min(step, size - start)
            with Draws([
                value if axis is None else value.narrow(axis, start, length)
                for value, axis in draws
            ]):
                scope = self.scope(
                    self.picked(rows, torch.arange(start, start + length)),
                    length, generator
                )
                for part in parts:
                    value = self.value(part.formula, scope)
                    axis = lines[part.title]
                    values[part.title].append(
                        value.cpu() if axis is None
                        else value.movedim(axis, 0)[:length].cpu()
                    )
        shown = [Shown(title, torch.cat(pieces) if len(pieces) > 1
                       else pieces[0]) for title, pieces in values.items()]

        return shown

    def portion(
        self, parts: list[Part], lines: Mapping[str, Optional[int]],
        rows: Optional[Mapping[str, torch.Tensor]], size: int
    ) -> tuple[int, list[tuple[torch.Tensor, Optional[int]]]]:
        """
        座標の点や乱数から作る件を, 1 回にいくつ計算するかを決める関数

        分けるときは, 一度に計算したときと同じ値になるように, 全ての件の乱数を先に
        引いておく

        Parameters
        ----------
        parts: list[Part]
            計算する式
        lines: Mapping[str, Optional[int]]
            見出しから, 件か点が並ぶ軸 (件の無い値なら None)
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        size: int
            件か点の数

        Returns
        ----------
        step: int
            1 回に計算する数 (途中の値が大きくなければ size)
        draws: list[tuple[torch.Tensor, Optional[int]]]
            引く順に, 全ての件の乱数と, 件が並ぶ軸 (どの件にも同じ値を使うなら
            None). 分けないなら空
        """
        if size <= TRIED or parts[0].kind == FIXED:
            return size, []
        # 大きな途中の値の無い式は, 1 点で計算した大きさだけで, 分けないと決まる
        one = self.weighed(parts, rows, 1)
        if one.weight.load().room * size <= HELD:
            return size, []
        two = self.weighed(parts, rows, 2)
        step = max(HELD // load_of(one.weight, two.weight).room, 1)
        if step >= size or one.weight.picked:
            return size, []

        # 1 つから 2 つに増やしても, 値か乱数が件の数どおりに増えない式は分けない.
        # normal(16, 4) のように, 作る数を式に書いた値など
        axes = [changed_axes(after.shape, before.shape, 2)
                for before, after in zip(one.drawn.values, two.drawn.values)]
        if any(changed_axes(after.shape, before.shape, 2) != [
            lines[part.title]
        ] for part, before, after in zip(parts, one.values, two.values)
        ) or any(changed is None or len(changed) > 1 for changed in axes):
            return size, []
        generator, draws = self.composition.generator(self.split), []
        for value, maker, changed in zip(one.drawn.values, one.drawn.makers,
                                         axes):
            shape = [size if axis in changed else length
                     for axis, length in enumerate(value.shape)]
            draws.append((maker(shape, generator=generator),
                          changed[0] if changed else None))

        return step, draws

    def weighed(
        self, parts: list[Part], rows: Optional[Mapping[str, torch.Tensor]],
        count: int
    ) -> Weighed:
        """
        始めの何件かで式を計算して, 途中の値の大きさを測る関数

        Parameters
        ----------
        parts: list[Part]
            計算する式
        rows: Optional[Mapping[str, torch.Tensor]]
            座標 (データの件を使うなら None)
        count: int
            計算する件か点の数

        Returns
        ----------
        weighed: Weighed
            計算した結果
        """
        with Draws() as drawn, Weight() as weight:
            scope = self.scope(self.picked(rows, torch.arange(count)), count)
            values = [self.value(part.formula, scope) for part in parts]

        weighed = Weighed(weight, values, drawn)

        return weighed

    def fitting(self, name: str, moving: list, count: int) -> int:
        """
        座標から決まる値の図の, 軸 1 つの点の数を決める関数

        Parameters
        ----------
        name: str
            使う値の名前
        moving: list
            動かすと値が変わる座標の, 名前と列の番号
        count: int
            計算が軽いときの, 軸 1 つの点の数

        Returns
        ----------
        count: int
            軸 1 つの点の数
        """
        parts = [Part(name, self.uses[name].formula, PLACES)]
        rows, axes = self.grid(moving, 2)[0], min(len(moving), 2)
        one = self.weighed(parts, rows, 1).weight
        if points_of(one.load(), count, axes) < count:
            two = self.weighed(parts, rows, 2).weight
            count = points_of(load_of(one, two), count, axes)

        return count

    def item_rows(
        self, parts: list[Part], lines: Mapping[str, Optional[int]], size: int
    ) -> tuple[list[Shown], Optional[list[int]]]:
        """
        1 件が何行かになるデータの値を, 使うときと同じく 1 件ずつ計算する関数

        Parameters
        ----------
        parts: list[Part]
            計算する式 (先頭が使う値)
        lines: Mapping[str, Optional[int]]
            見出しから, 行が並ぶ軸
        size: int
            件の数の上限

        Returns
        ----------
        found: tuple[list[Shown], Optional[list[int]]]
            計算した値と, 件ごとの行の数 (どの件も 1 行なら None). 行の数が使う
            値と違う値は除く. 残す数の上限を超える件は残さず, 始めの 1 件だけ
            で超えるときは途中の行まで残す

        Raises
        ----------
        FormulaError
            beside に書いた値の行の数が, 使う値と違う場合
        """
        name = parts[0].title
        written = self.uses[name].beside is not None
        generator = self.composition.generator(self.split)
        values: dict = {part.title: [] for part in parts}
        sizes: list[int] = []
        limit = NUMBERS
        for index in range(size):
            scope = self.scope(self.data.picked(torch.tensor([index])), 1,
                               generator)
            pieces = {part.title: self.value(part.formula, scope).movedim(
                lines[part.title], 0
            ).cpu() for part in parts}
            count = len(pieces[name])
            for part in parts:
                if written and len(pieces[part.title]) != count:
                    with labeled(part.title):
                        raise FormulaError(UNPAIRED)
            parts = [part for part in parts
                     if len(pieces[part.title]) == count]
            limit = most_rows(pieces[part.title] for part in parts)
            if sizes and sum(sizes) + count > limit:
                break
            sizes.append(count)
            for part in parts:
                values[part.title].append(pieces[part.title])
        shown = [Shown(part.title, torch.cat(values[part.title])[:limit])
                 for part in parts]
        found = shown, sizes if any(count != 1 for count in sizes) else None

        return found

    def passed(self, formula: Formula) -> list[Formula]:
        """
        式に直に書いた名前のうち, データから決まる値を返す関数

        Parameters
        ----------
        formula: Formula
            使う値の式

        Returns
        ----------
        passed: list[Formula]
            名前だけの式 (式が名前 1 つだけなら空)
        """
        book = self.composition.book
        names = [name for name in formula_names(formula.tree)
                 if name != formula.text and name not in book.models
                 and name not in book.outputs]
        passed = [item for item in map(Formula, names)
                  if self.composition.uses(item) & self.given()]

        return passed

    def moving(self, formula: Formula) -> list[tuple[str, int]]:
        """
        動かすと式の値が変わる座標を返す関数

        at(u, x=0) のように場所を決めた座標は, 動かしても値が変わらない

        Parameters
        ----------
        formula: Formula
            式

        Returns
        ----------
        moving: list[tuple[str, int]]
            座標の名前と列の番号 (どれを動かしても変わらなければ, 式が使う
            全ての座標)
        """
        used = self.composition.uses(formula)
        axes = [(name, column)
                for name, item in self.composition.places.items()
                if name in used for column in range(item["size"])]
        # 真ん中や等間隔の点だけで見ると, x * (1 - x) のようにそこで 0 になる式
        # を見落とすので, 範囲の中の無作為な点で見る
        generator = generator_of("use places")
        moving = [axis for axis in axes if any(
            self.is_moved(formula, axis, generator) for _ in range(PROBES)
        )] or axes

        return moving

    def is_moved(
        self, formula: Formula, axis: tuple[str, int],
        generator: torch.Generator
    ) -> bool:
        """
        座標を 1 つだけ動かすと, 式の値が変わるかを返す関数

        Parameters
        ----------
        formula: Formula
            式
        axis: tuple[str, int]
            動かす座標の名前と列の番号
        generator: torch.Generator
            ほかの座標を置く点と, 動かす点を引く乱数生成器

        Returns
        ----------
        moved: bool
            変わるなら True
        """
        rows = {}
        for name, item in self.composition.places.items():
            place = torch.rand(1, item["size"], generator=generator)
            place = place.repeat(PROBED, 1)
            if name == axis[0]:
                place[:, axis[1]] = torch.rand(PROBED, generator=generator)
            rows[name] = item["low"] + (item["high"] - item["low"]) * place
        value = self.value(formula, self.scope(rows, PROBED))
        moved = value.ndim == 0 or not is_same(value, value[:1])

        return moved

    def grid(
        self, moving: Iterable[tuple[str, int]], count: int
    ) -> tuple[dict, list]:
        """
        使う値が受け取る座標の格子を作る関数

        動かす座標は 2 つまでで, ほかは範囲の真ん中にする

        Parameters
        ----------
        moving: Iterable[tuple[str, int]]
            動かすと値が変わる座標の, 名前と列の番号
        count: int
            軸 1 つの点の数

        Returns
        ----------
        rows: dict
            座標の名前から (点の数, 列の数) の値
        axes: list
            動かした座標の, 名前と列の番号
        """
        axes, places = list(moving)[:2], self.composition.places
        lines = [
            torch.linspace(places[name]["low"], places[name]["high"], count)
            for name, _ in axes
        ]
        parts = dict(zip(axes, (
            part.flatten() for part in torch.meshgrid(*lines, indexing="ij")
        )))
        rows = {}
        for name, item in places.items():
            middle = torch.full((count ** len(axes),),
                                (item["low"] + item["high"]) / 2)
            rows[name] = torch.stack([
                parts.get((name, column), middle)
                for column in range(item["size"])
            ], dim=1)

        return rows, axes

    def spans(self, name: str) -> list[Span]:
        """
        形を取り出す式の, 3 つ (平面の形では 2 つ) の軸を返す関数

        Parameters
        ----------
        name: str
            使う値の名前

        Returns
        ----------
        spans: list[Span]
            軸 (書いた順に x, y, z とみなす)

        Raises
        ----------
        FormulaError
            座標の数が合わない場合
        """
        formula, shape = self.uses[name].formula, self.uses[name].shape
        used, kind = self.composition.uses(formula), self.kind(formula)
        spans = self.data_spans(used, shape) if kind == DATA else []
        if kind == PLACES:
            spans = [Span(place, column, item["low"], item["high"])
                     for place, item in self.composition.places.items()
                     for column in range(item["size"])]
            # x^2 + y^2 <= 0.25 のように座標を 1 つ省いた式は, 省いた向きに長い
            # 柱とみなす. 時刻などもあって多過ぎるなら, 式の値を変えるものだけ
            if len(spans) != shape.size:
                spans = [span for span in spans if span.name in used]
            if len(spans) > shape.size:
                moving = self.moving(formula)
                spans = [span for span in spans if span[:2] in moving]
        if len(spans) != shape.size:
            advice = (
                "座標の 1 つに f(x, y, 0.5) のように数を入れると、その断面の輪郭"
                "になります。" if shape is OUTLINE and kind == PLACES
                and len(spans) > shape.size
                else f"{shape.axes} の範囲を決めて、{shape.call} のような式にし"
                "てください。"
            )
            raise FormulaError(
                f"{shape.taken}を取り出すには、座標が {shape.size} つ必要です "
                f"(この式の座標は {len(spans)} つ)。{advice}"
            )

        return spans

    def is_voxels(self, found: Found) -> bool:
        """
        形を取り出す値が, 座標の式でなく, 1 件が 1 つの形の配列かを返す関数

        Parameters
        ----------
        found: Found
            始めの何件かで計算した結果

        Returns
        ----------
        voxels: bool
            配列なら True. 座標がデータの列の式は, 1 件が 1 つの値になる
        """
        use, value = self.uses[found.name], found.shown[-1].value
        kind = self.kind(use.formula)

        # 毎回渡す縦と横の表は, 表の全体で 1 つの平面の形になる
        table = use.shape is OUTLINE and found.kind == FIXED and (
            value.ndim == 2 and value.shape[1] > 1
        )
        voxels = kind in (DRAWN, FIXED) or kind == DATA and (
            use.widths is not None or value.ndim > 2 or table
        )

        return voxels

    def data_spans(self, used: frozenset, shape: Shape) -> list[Span]:
        """
        座標がデータの列の式の, 列ごとの軸を返す関数

        Parameters
        ----------
        used: frozenset
            式が使う名前
        shape: Shape
            取り出す形の書き方 (文に使う)

        Returns
        ----------
        spans: list[Span]
            軸. 範囲は, データの最小から最大に両側の余裕を足したもの

        Raises
        ----------
        FormulaError
            1 件が 1 点の座標でないデータの場合
        """
        spans = []
        for name in used & self.given():
            value = self.full.tensors.get(name)
            if not isinstance(value, torch.Tensor) or value.ndim > 2 or (
                self.loose or value.is_complex()
            ):
                raise FormulaError(
                    f"{name} は 1 件が 1 点の座標ではないので、{shape.whole}の"
                    f"範囲を決められません。範囲を決めた座標 {shape.axes} を足し"
                    "て、その名前で式を書いてください。"
                )
            rows = value.reshape(len(value), -1).double()
            for column, (low, high) in enumerate(zip(
                rows.amin(0).tolist(), rows.amax(0).tolist()
            )):
                room = (high - low) * MARGIN
                spans.append(Span(name, column, low - room, high + room))
        order = [*self.full.tensors]
        spans.sort(key=lambda span: (order.index(span.name), span.column))
        flat = [span.name for span in spans if not span.low < span.high]
        if flat:
            raise FormulaError(
                f"{flat[0]} の値がどの件でも同じなので、{shape.whole}の範囲を決"
                "められません。"
            )

        return spans

    def device(self) -> torch.device:
        """
        モデルと求めた値があるデバイスを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        device: torch.device
            デバイス
        """
        sample = next(chain(self.joint.parameters(), self.joint.buffers()),
                      torch.empty(0))

        return sample.device


def most_rows(values: Iterable[torch.Tensor]) -> int:
    """
    1 つの表に残す行の数の上限を返す関数

    Parameters
    ----------
    values: Iterable[torch.Tensor]
        表に並べる値 (先頭の軸が行)

    Returns
    ----------
    rows: int
        行の数. 列が多い表ほど少なくし, ファイルの大きさをそろえる
    """
    width = sum(math.prod(value.shape[1:]) for value in values)
    rows = max(1, NUMBERS // (width + HEADS))

    return rows


def data_of(loader: Any) -> Optional[Batches]:
    """
    点とデータを順に返すものから, データの方を取り出す関数

    Parameters
    ----------
    loader: Any
        Points, Batches, Mixed のどれか

    Returns
    ----------
    data: Optional[Batches]
        データを順に返すもの (範囲から引く点だけなら None)
    """
    data = loader.batches if isinstance(loader, Mixed) else loader
    if not isinstance(data, Batches):
        data = None

    return data


def handed_rows(composition: "Composition") -> Optional[Batches]:
    """
    件に依らず毎回渡す表の, 1 行を 1 件とみなしたデータを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    data: Optional[Batches]
        データ. 行の数がそろわない (距離の表と定数など) か, 範囲の座標や値を作り
        替える関数もある課題では, 件とみなせないので None
    """
    if composition.places or composition.remake is not None:
        return None
    values = {name: composition.fixed[name] for name in composition.handed}
    if not values or not all(isinstance(value, torch.Tensor) and value.ndim
                             for value in values.values()):
        return None
    counts = {len(value) for value in values.values()}
    data = Batches(values, *counts, False) if (
        len(counts) == 1 and counts != {0}
    ) else None

    return data


def read_formula(text: Any, models: Iterable[str]) -> Formula:
    """
    使う値の式を読む関数

    Parameters
    ----------
    text: Any
        式
    models: Iterable[str]
        モデルの名前

    Returns
    ----------
    formula: Formula
        読んだ式. 条件を書けば, 1 つずつの 0 か 1 になる
    """
    formula = Formula(str(text), models, mixed=True)

    # 重みを掛けた条件も, 学習の式と違って書いたままの値で計算
    formula.tree = parse_formula(str(text), models, mixed=True)

    return formula


def read_used(item: Any, models: Iterable[str]) -> Formula:
    """
    使う値か, 並べて見せる値の式を, 図や表の説明に出す文と一緒に読む関数

    Parameters
    ----------
    item: Any
        式か, formula (式) と written (説明に出す式) を書いた辞書
    models: Iterable[str]
        モデルの名前

    Returns
    ----------
    formula: Formula
        読んだ式. 範囲を分けた点を並べる長い式に書き換えて渡されても, 説明には書き
        換える前の式を出せるように, text は written にする

    Raises
    ----------
    FormulaError
        式が無いか読めないか, written が文字でない場合
    """
    given = item if isinstance(item, Mapping) else {"formula": item}
    if given.get("formula") is None:
        raise FormulaError("並べる値の辞書に formula (式) を書いてください。")
    formula, written = read_formula(given["formula"], models), (
        given.get("written")
    )
    if written is not None:
        if not isinstance(written, str) or not written.strip():
            raise FormulaError(
                "written には、図や表の説明に出す式を 1 つ書いてください。"
            )
        formula.text = written.strip()

    return formula


@contextmanager
def labeled(title: str) -> Iterator[None]:
    """
    中で起きたエラーの文に, 並べて見せる式を付ける関数

    Parameters
    ----------
    title: str
        並べて見せる式

    Returns
    ----------
    context: Iterator[None]
        with で使う文脈
    """
    try:
        yield
    except FormulaError as error:
        raise FormulaError(f"beside の「{title}」: {error}") from error


def changed_axes(
    size: Sequence[int], single: Sequence[int], count: int
) -> Optional[list[int]]:
    """
    件の数を 1 から増やすと長さが変わる軸を返す関数

    Parameters
    ----------
    size: Sequence[int]
        count 件で計算した値の形
    single: Sequence[int]
        1 件だけで計算した値の形
    count: int
        件の数

    Returns
    ----------
    axes: Optional[list[int]]
        軸 (形が変わらなければ空, 件の数どおりに変わらない軸があれば None)
    """
    if len(size) != len(single):
        return None
    axes = [axis for axis, length in enumerate(size) if length != single[axis]]
    if any(size[axis] != count for axis in axes):
        axes = None

    return axes


def joined_axis(
    whole: Sequence[int], sizes: Sequence[Sequence[int]]
) -> Optional[int]:
    """
    1 件ずつの値をつなげると, 一度に計算した値の形になる軸を返す関数

    Parameters
    ----------
    whole: Sequence[int]
        何件かを一度に計算した値の形
    sizes: Sequence[Sequence[int]]
        1 件ずつ計算した値の形

    Returns
    ----------
    axis: Optional[int]
        軸 (つなげても同じ形にならなければ None)
    """
    axis = next((
        axis for axis in range(len(whole)) if all(
            len(size) == len(whole)
            and [*size[:axis], *size[axis + 1:]]
            == [*whole[:axis], *whole[axis + 1:]] for size in sizes
        ) and sum(size[axis] for size in sizes) == whole[axis]
    ), None)

    return axis


def rolled(value: Any, move: Any) -> Any:
    """
    件の順に並ぶ軸を, 1 つずつずらした値を返す関数

    Parameters
    ----------
    value: Any
        値
    move: Any
        件の順に並ぶ軸 (値が件の番号の並びなら NUMBERS_OF_ITEMS)

    Returns
    ----------
    moved: Any
        ずらした値 (軸が無ければそのまま)
    """
    if move == NUMBERS_OF_ITEMS:
        moved = (value + 1) % len(value)
    else:
        moved = value.roll([1] * len(move), move) if move else value

    return moved


def is_paired(kind: str, other: str) -> bool:
    """
    2 つの値を並べて見せられるかを返す関数

    Parameters
    ----------
    kind: str
        使う値が何から決まるか
    other: str
        並べる値が何から決まるか

    Returns
    ----------
    paired: bool
        同じものから決まるか, 作った値とデータの組なら True
    """
    paired = kind == other or {kind, other} == {DATA, DRAWN}

    return paired


def is_close(
    first: torch.Tensor, second: torch.Tensor, near: float
) -> bool:
    """
    差が, 一番大きい値の決まった割合までに収まるかを返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        もう一方の値
    near: float
        同じとみなす差の割合

    Returns
    ----------
    close: bool
        形も値も同じなら True (どちらも値にならない所は同じとみなす)
    """
    if first.shape != second.shape or not first.numel():
        return first.shape == second.shape
    kind = torch.complex128 if first.is_complex() else torch.float64
    # Mac の GPU では倍精度の値を作れないので, CPU で比べる
    first, second = first.cpu().to(kind), second.cpu().to(kind)
    size = float(first.abs().nan_to_num(0.0, 0.0, 0.0).max())
    close = bool(torch.isclose(
        first, second, rtol=near, atol=near * size, equal_nan=True
    ).all())

    return close


def resized(value: torch.Tensor, factor: float) -> torch.Tensor:
    """
    件の値を何倍かにする関数

    Parameters
    ----------
    value: torch.Tensor
        値
    factor: float
        何倍にするか

    Returns
    ----------
    made: torch.Tensor
        何倍かにした値 (種類や行を選ぶ番号と, 真偽の値は, 計算できなくなるのでそ
        のまま)
    """
    numeric = value.is_complex() or value.is_floating_point() and not bool(
        (value == value.round()).all()
    )
    made = value * factor if numeric else value

    return made


def rows_of(
    given: Mapping[str, torch.Tensor], chosen: torch.Tensor
) -> Mapping[str, torch.Tensor]:
    """
    選んだ何件かの値から, さらに番号で選んだ件の値を返す関数

    Parameters
    ----------
    given: Mapping[str, torch.Tensor]
        名前から, 先頭に件か点が並ぶ値
    chosen: torch.Tensor
        件か点の番号

    Returns
    ----------
    rows: Mapping[str, torch.Tensor]
        名前から, 選んだ件の値
    """
    rows = {name: value[chosen] for name, value in given.items()}
    if isinstance(given, Batch):
        rows = Batch(rows, given.index[chosen], given.numbered)

    return rows


def is_same(first: torch.Tensor, second: torch.Tensor) -> bool:
    """
    計算の丸めを除いて, 2 つの値が同じかを返す関数

    Parameters
    ----------
    first: torch.Tensor
        値
    second: torch.Tensor
        もう一方の値

    Returns
    ----------
    same: bool
        同じなら True (どちらも値にならない所は同じとみなす)
    """
    size = first.abs().nan_to_num(0.0, 0.0, 0.0).max() if (
        first.numel()
    ) else 0.0
    same = bool(torch.isclose(
        first, second, rtol=1e-3, atol=1e-3 * float(size), equal_nan=True
    ).all())

    return same


def use_formulas(composition: "Composition") -> list[tuple[str, Formula]]:
    """
    使う値の名前と, 読んだ式を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    formulas: list[tuple[str, Formula]]
        名前と式 (読めない式は, 後で直す所を伝えるので除く)
    """
    formulas = []
    for name, item in composition.settings["uses"].items():
        try:
            formula = read_formula(item["formula"],
                                   composition.settings["models"])
        except FormulaError:
            continue
        formulas.append((name, formula))

    return formulas


def shape_of(item: Mapping) -> Optional[Shape]:
    """
    式の値から取り出す形の書き方を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定

    Returns
    ----------
    shape: Optional[Shape]
        立体の表面か, 平面の形の輪郭の書き方 (形を取り出さなければ None)

    Raises
    ----------
    FormulaError
        2 つとも書いている場合
    """
    shapes = [shape for shape in (SURFACE, OUTLINE) if item.get(shape.key)]
    if len(shapes) > 1:
        raise FormulaError(
            "surface (立体の表面) と outline (平面の形の輪郭) は、どちらか 1 つだ"
            "けを書いてください。"
        )
    shape = shapes[0] if shapes else None

    return shape


def cells_of(item: Mapping, shape: Optional[Shape]) -> int:
    """
    形を取り出すときに, 軸 1 つを分ける数を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    cells: int
        分ける数 (取り出さなければ 0)

    Raises
    ----------
    FormulaError
        使えない数か, ほかの値と並べている場合
    """
    if shape is None:
        return 0
    cells = shape.cells if item[shape.key] is True else item[shape.key]
    if not isinstance(cells, int) or not LEAST_CELLS <= cells <= shape.most:
        raise FormulaError(
            f"{shape.key} には、true か、軸 1 つを分ける数 ({LEAST_CELLS} から "
            f"{shape.most} の整数) を書いてください。"
        )
    if item.get("beside") is not None:
        raise FormulaError(f"{shape.taken}には、ほかの値を並べられません。beside"
                           " を消してください。")

    return cells


def widths_of(
    item: Mapping, shape: Optional[Shape]
) -> Optional[tuple[float, ...]]:
    """
    配列から形を取り出すときの, 1 マスの大きさを読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    widths: Optional[tuple[float, ...]]
        軸ごとの大きさ (書いていなければ None)

    Raises
    ----------
    FormulaError
        使えない大きさか, 形を取り出さない値に書いた場合
    """
    cell = item.get("cell")
    if cell is None:
        return None
    if shape is None:
        raise FormulaError(
            "cell は、形を取り出す値の 1 マスの大きさです。立体なら surface: true"
            "、平面の形の輪郭なら outline: true も書いてください。"
        )
    widths = tuple(cell) if isinstance(cell, (list, tuple)) else (
        (cell,) * shape.size
    )
    if len(widths) != shape.size or not all(
        isinstance(width, (int, float)) and not isinstance(width, bool)
        and 0 < width < math.inf for width in widths
    ):
        raise FormulaError(
            "cell には、1 マスの大きさを 0 より大きい数で書いてください。軸ごとに"
            f"違うなら {[1, 1, 2.5][-shape.size:]} のように {shape.axes} の順に"
            "並べます。"
        )

    return widths


def rate_of(item: Mapping, shape: Optional[Shape]) -> Optional[int]:
    """
    音として聞く値の, サンプリング周波数を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    rate: Optional[int]
        サンプリング周波数 (書いていなければ None)

    Raises
    ----------
    FormulaError
        使えない数か, 形も取り出す場合
    """
    rate = item.get("sound")
    if rate is None:
        return None
    if not isinstance(rate, int) or isinstance(rate, bool) or not (
        LEAST_RATE <= rate <= MOST_RATE
    ):
        raise FormulaError(
            "sound には、音のサンプリング周波数 (1 秒のサンプル数) を "
            f"{LEAST_RATE:,} から {MOST_RATE:,} の整数で書いてください。16 kHz "
            "なら 16000 です。"
        )
    if shape is not None:
        raise FormulaError(
            f"sound (音) と {shape.key} ({shape.taken}) は、どちらか 1 つだけを書"
            "いてください。"
        )

    return rate


def is_path(item: Mapping, shape: Optional[Shape]) -> bool:
    """
    値を道の点の並びとみなして, 道の形の図にもするかを読む関数

    形だけでは, 順番の無い点 (装置の配置など) や, 位置でない 2 つの値と見分けられ
    ないので, 書いた値だけを道とみなす

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    path: bool
        図にするなら True

    Raises
    ----------
    FormulaError
        true と false でないか, 形を取り出す値に書いた場合
    """
    path = item.get("path")
    if path is not None and not isinstance(path, bool):
        raise FormulaError(
            f"path には、true か false を書いてください (今は {path})。点の並びを"
            "道の形の図でも残すときに true にします。"
        )
    if path and shape:
        raise FormulaError(
            f"path (道の形の図) と {shape.key} ({shape.taken}) は、どちらか 1 つだ"
            "けを書いてください。"
        )

    return bool(path)


def column_names(
    item: Mapping, shape: Optional[Shape]
) -> Optional[list[str]]:
    """
    使う値の列に付ける名前を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    names: Optional[list[str]]
        名前 (書いていなければ None)

    Raises
    ----------
    FormulaError
        名前の並びでないか, 同じ名前があるか, 形を取り出す値に書いた場合
    """
    names = item.get("columns")
    if names is None:
        return None
    if shape is not None:
        raise FormulaError(f"{shape.taken}には、列の名前を付けられません。columns "
                           "を消してください。")
    if not isinstance(names, (list, tuple)) or not names or any(
        isinstance(name, (list, tuple, Mapping)) or name is None
        for name in names
    ):
        raise FormulaError(
            "columns には、列の名前を [横, 縦] のように並べて書いてください (今は "
            f"{names})。"
        )
    names = list(map(str, names))
    same = sorted({name for name in names if names.count(name) > 1})
    if same:
        raise FormulaError(
            f"columns に、同じ名前が 2 つ以上あります ({'、'.join(same)})。見分け"
            "られる名前にしてください。"
        )

    return names


def check_columns(names: Optional[list[str]], value: torch.Tensor) -> None:
    """
    列に付けた名前の数が, 値の列の数に合うかを確かめる関数

    Parameters
    ----------
    names: Optional[list[str]]
        列の名前 (付けていなければ None)
    value: torch.Tensor
        使う値 (先頭の軸に行が並ぶ)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        数が違う場合
    """
    count = value.shape[-1] if value.ndim > 1 else 1
    if names is not None and len(names) != count:
        raise FormulaError(
            f"columns に書いた名前は {len(names):,} 個ですが、値の列は "
            f"{count:,} 個です。同じ数にしてください。"
        )


def takes_of(item: Mapping, shape: Optional[Shape]) -> dict:
    """
    使うときに測った値を渡す名前を読む関数

    Parameters
    ----------
    item: Mapping
        使う値の設定
    shape: Optional[Shape]
        取り出す形の書き方 (取り出さなければ None)

    Returns
    ----------
    takes: dict
        名前から, 読み方を借りるデータの名前 (配列か表で渡すなら None. 書いていな
        ければ空)

    Raises
    ----------
    FormulaError
        書き方が違う場合, 形も取り出す場合, ファイルと配列を混ぜた場合
    """
    takes = item.get("takes")
    if takes is None:
        return {}
    if not isinstance(takes, Mapping) or not takes or not all(
        isinstance(name, str) and (source is None or isinstance(source, str))
        for name, source in takes.items()
    ):
        raise FormulaError(
            "takes には、測った値を渡す名前を {波: null} のように書いてください。写"
            "真や音のファイルで渡すなら、null の代わりに、同じ読み方をするデータの"
            "名前を書いてください。"
        )
    if shape is not None:
        raise FormulaError(
            f"takes (測った値を渡す名前) と {shape.key} ({shape.taken}) は、どちら"
            "か 1 つだけを書いてください。"
        )
    takes = {normal_name(name): source and normal_name(source)
             for name, source in takes.items()}
    sources = [source for source in takes.values() if source]
    if sources and len({*sources}) != len(takes):
        raise FormulaError(
            "takes では、ファイルで渡す名前と配列で渡す名前を混ぜられません。同じ"
            "データの読み方を 2 つの名前に使うこともできません。全てを null にして"
            "配列で渡すか、渡す名前を 1 つにしてください。"
        )

    return takes


def voxels_of(found: Found, shape: Shape) -> torch.Tensor:
    """
    1 件が 1 つの形の配列の値を, 先頭の軸に件を並べた形にそろえる関数

    Parameters
    ----------
    found: Found
        計算した結果
    shape: Shape
        取り出す形の書き方

    Returns
    ----------
    values: torch.Tensor
        (形の数, 3 つか 2 つの軸) の値

    Raises
    ----------
    FormulaError
        1 件の軸の数が合わない場合と, 大きすぎる場合
    """
    values, count = found.shown[-1].value, shape.size
    fixed = found.kind == FIXED
    shown = " x ".join(map(str, values.shape[0 if fixed else 1:])) or "1"
    if fixed and values.ndim == count:
        values = values[None]
    size = values.shape[1:]
    if len(size) == count + 1 and size[0] == 1:
        values = values[:, 0]
    if len(size) == count + 1 and size[0] > 1:
        raise FormulaError(
            f"1 件に {count} つの軸の配列が {size[0]} 個あるので ({shown})、"
            f"{shape.whole}を決められません。G(z)[:, 0] のように、1 つを選んでく"
            "ださい。"
        )
    if values.ndim != count + 1 or found.sizes is not None:
        raise FormulaError(
            f"{shape.taken}を取り出すには、座標が {count} つ必要です (この式の座"
            f"標は 0 つ)。{shape.axes} の範囲を決めて {shape.call} のような式にす"
            f"るか、1 件が {count} つの軸を持つ配列の式にしてください (この式の"
            f"{'値' if fixed else ' 1 件'}の形は {shown})。"
        )
    if min(values.shape[1:]) < 2:
        raise FormulaError(
            f"長さが 1 の軸があるので ({shown})、{shape.whole}にできません。"
            f"{count} つの軸のどれも、長さが 2 以上の配列にしてください。"
        )
    if values[0].numel() > MOST_VALUES:
        # 件とチャンネルの軸は残し, 形の軸だけを間引く書き方
        kept = found.shown[-1].value.ndim - count
        thinned = ", ".join([":"] * kept + ["::2"] * count)
        raise FormulaError(
            f"配列が大きすぎるので ({shown})、{shape.whole}を取り出すとメモリが足"
            f"りなくなることがあります。配列の後ろに [{thinned}] を付けて 1 つお"
            "きに間引き、1 マスの大きさ cell を 2 倍にしてください。"
        )

    return values


def gap_of(formula: Formula, shape: Shape) -> ast.expr:
    """
    比べる式を, 条件を満たす側で負になる差の式に替える関数

    Parameters
    ----------
    formula: Formula
        読んだ式
    shape: Shape
        取り出す形の書き方

    Returns
    ----------
    tree: ast.expr
        差の構文木

    Raises
    ----------
    FormulaError
        比べる式でない場合
    """
    if formula.relation is None:
        only, full = ("表面だけ", "中の詰まった立体") if (
            shape is SURFACE
        ) else ("線だけ", "中を塗った形")
        raise FormulaError(
            f"{shape.taken}を取り出す式は、{shape.call} == 0 ({only}) か "
            f"{shape.call} <= 0 ({full}) のように、比べる形で書いてください。"
        )
    left, right = formula.tree.left, formula.tree.comparators[0]
    if formula.relation == ">=":
        left, right = right, left
    tree = ast.BinOp(left=left, op=ast.Sub(), right=right)

    return tree


def check_shape(viewer: Viewer, found: Found) -> None:
    """
    立体の表面か平面の形の輪郭を取り出せる値かを確かめる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    found: Found
        始めの何件かで計算した結果

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        取り出せない場合
    """
    use, value = viewer.uses[found.name], found.shown[-1].value
    shape, voxels = use.shape, viewer.is_voxels(found)
    if voxels:
        voxels_of(found, shape)
        if use.counted:
            raise FormulaError(
                f"配列から取り出す{shape.whole}の細かさは、配列の大きさで決まりま"
                f"す。{shape.key} には true を書いてください。"
            )
    else:
        viewer.spans(found.name)
        if use.widths is not None:
            raise FormulaError(
                f"cell は、{shape.size} つの軸を持つ配列の 1 マスの大きさです。こ"
                f"の式の{shape.whole}の大きさは、座標の範囲で決まるので、cell を消"
                "してください。"
            )
    size = 1 if voxels else math.prod(value.shape[1:])
    if size != 1 or value.is_complex():
        raise FormulaError(
            ("値が複素数なので、" if value.is_complex()
             else f"1 点の値が {size} 個あるので、")
            + f"{shape.taken}を決められません。abs(…) や {shape.call}[:, 0] の"
            "ように、1 点に 1 つの実数にしてください。"
        )


def pieces_of(found: Found, value: torch.Tensor) -> Sequence[torch.Tensor]:
    """
    計算した値を, 道 1 本ずつに分ける関数

    Parameters
    ----------
    found: Found
        計算した結果
    value: torch.Tensor
        使う値か, その横に並べる値

    Returns
    ----------
    pieces: Sequence[torch.Tensor]
        1 本ずつの値 (形が道になるかは確かめない)
    """
    if found.sizes is not None:
        pieces = value.split(found.sizes) if (
            len(value) == sum(found.sizes)
        ) else []
    elif found.kind in (DATA, DRAWN) or value.ndim > 2:
        pieces = list(value)
    else:
        pieces = [value]

    return pieces


def check_route(found: Found) -> None:
    """
    道の形の図にできる値かを確かめる関数

    Parameters
    ----------
    found: Found
        始めの何件かで計算した結果

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        図にできない場合
    """
    value = found.shown[-1].value
    if value.is_complex():
        raise FormulaError(
            "値が複素数なので、道の図にできません。stack(real(z), imag(z), "
            "dim=-1) のように、実数の 2 列にしてください。"
        )
    if found.kind == PLACES:
        size = value[0].numel()
        if len(found.axes) != 1:
            raise FormulaError(
                "点の順が決まらないので、道の図にできません。範囲から引く座標は、"
                "時刻などの 1 つだけを使ってください。"
            )
        if value.ndim != 2 or size not in WIDTHS:
            raise FormulaError(
                "道の図にするには、座標 1 点の値が 2 個か 3 個の式にしてください "
                f"(今は {size} 個)。{stacked_text()}"
            )
        return
    piece = next(iter(pieces_of(found, value)), value)
    single = found.sizes is None and len(piece) < 2 if piece.ndim else True
    if piece.ndim != 2 or piece.shape[-1] not in WIDTHS or single:
        whose = "値" if piece is value else "1 件の値"
        shape = " × ".join(map(str, piece.shape)) or "1 個の数"
        raise FormulaError(
            f"道の図にするには、{whose}が「点の数 × 2」か「点の数 × 3」の並びに"
            f"なる式にしてください (今は {shape})。{stacked_text()}"
        )


def stacked_text() -> str:
    """
    別々の値を並べて, 道の図にできる形にする書き方の文を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    text: str
        文
    """
    text = ("横と縦の値が別々なら、stack(横, 縦, dim=-1) のように並べます。道で"
            "ない値なら、path を消してください。")

    return text


def use_errors(
    composition: "Composition", joint: "Joint", loaders: Mapping
) -> list[str]:
    """
    学習の後に使う値の式を, 学習の前のモデルで試し, 直す所を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loaders: Mapping
        分割の名前から, 値を順に返すもの

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    uses, errors = composition.settings["uses"], []
    if not uses:
        return errors
    for name, item in uses.items():
        beside = item.get("beside")
        if beside is not None and not isinstance(beside, (list, tuple)):
            errors.append(
                f"使う値「{name}」の beside には、並べて見せる値の名前か式を [受け, "
                "正解] のように並べて書いてください。"
            )
            continue
        if not isinstance(item.get("rows") or "", str):
            errors.append(
                f"使う値「{name}」の rows には、行の名前の種類を 1 つだけ書いてく"
                "ださい。名前の並びは、学習のスクリプトから渡します。"
            )
            continue
        if not isinstance(item.get("table") or "", str):
            errors.append(
                f"使う値「{name}」の table には、値が何の表の 1 行ごとかを、表の"
                "名前 1 つで書いてください。"
            )
            continue
        try:
            Use(item, composition.settings["models"])
        except FormulaError as error:
            errors.append(f"使う値「{name}」の式: {error}")
    if errors:
        return errors

    # 評価に使う分割の始めの何件かで, 使うときと同じ形で計算 (1 件しか無い分割
    # では, ほかの件の値に依るかを確かめられないので, 件の多い分割を使う)
    viewers = [Viewer(composition, joint, loaders[name], name)
               for name in ("test", "valid", "train") if name in loaders]
    viewer = max(viewers, key=lambda item: min(item.count, TRIED))
    errors = [
        f"使う値の名前「{name}」は、課題の式で使っている名前と同じです。図や表で"
        "見分けられるように、別の名前にしてください。"
        for name, use in viewer.uses.items()
        if normal_name(name) in viewer.taken()
        and use.formula.text.strip() != name
    ]
    if errors:
        return errors
    # 音にする部品と, 測った値を渡す部品は, この部品を使う側なので使うときに読む
    from ml_found.compose.sounds import check_sound
    from ml_found.compose.takes import check_takes

    with untouched(joint):
        joint.eval()
        for name in uses:
            try:
                use = viewer.uses[name]
                if use.shape and viewer.kind(use.formula) == PLACES:
                    viewer.spans(name)
                found = viewer.found(name, TRIED, alone=True)
                if use.shape:
                    check_shape(viewer, found)
                if use.rate:
                    check_sound(viewer, found)
                if use.path:
                    check_route(found)
                check_columns(use.columns, found.shown[-1].value)
                check_axes(use.axes, found.shown[-1].value.shape[1:])
                if use.takes:
                    check_takes(viewer, name)
                lost = composition.calculated and lost_text(viewer, found)
                if lost:
                    errors.append(lost)
            except FormulaError as error:
                errors.append(f"使う値「{name}」: {error}")

    return errors


def lost_text(viewer: Viewer, found: Found) -> str:
    """
    計算だけの課題の使う値が, 有限の数にならないときの, 直す所の文を返す関数.
    学習する課題と違い, 後から値が変わらないので, 計算の前に伝える

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    found: Found
        計算した使う値

    Returns
    ----------
    text: str
        直す所の文. 直す所が無ければ空. 0 で割る点がある場のように, 一部だけが
        値にならないものは, 図や表で分かるので止めない (繰り返しで値が大きくな
        りすぎたときだけは, 残りの値も正しくないので止める)
    """
    fine = found.shown[-1].value.isfinite()
    if bool(fine.all()):
        return ""

    # 繰り返しの何回目で壊れたかを見るために, 同じ件か座標で計算し直す
    rows, count = found.rows, TRIED
    if found.total:
        count = found.total
        rows = viewer.full.picked(torch.arange(count))
    elif found.kind == DATA:
        count = min(TRIED, viewer.count)
        rows = viewer.data.picked(torch.arange(count))
    elif rows:
        count = len(next(iter(rows.values())))
    formula, scope = viewer.uses[found.name].formula, viewer.scope(rows, count)
    viewer.value(formula, scope)
    text = growth_text(viewer.composition, found.name, formula, scope, "")
    if not text and not bool(fine.any()):
        text = unfinished_text(found.name, "", learned=False)

    return text
