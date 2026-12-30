# 学習の後に使う値で, 式の途中の名前に測った値を渡す部分 (uses の takes). 向きか
# ら受ける電波を式で作って学習し, 使うときは本当に受けた電波を渡す, など. 途中の
# 名前の値をデータとみなした計算を作り, ふつうのデータと同じ確かめと書き出しを使
# う. 渡した値が学習で見た範囲の外かを使う側が伝えられるように, 範囲も測る
import copy
from typing import Any, Iterator, Mapping, NamedTuple, Optional

import torch

from ml_found.compose.parts import Batches
from ml_found.compose.sequences import Padded
from ml_found.compose.uses import (
    COUNT, DATA, DRAWN, FIXED, PLACES, Part, Viewer, read_formula
)
from ml_modelcontrol import measure_seen
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import DRAWS, FormulaError, normal_name

# 範囲を測る件の数 (座標と乱数から作る値) と, 学習用のデータから作る値での上限,
# 座標から作る値を 1 回に計算する件の数
MADE, LEARNED, CHUNK = 1024, 4096, 64

# 確かめに使い, 見本としても残す件の数
SHOWN = 8

# 範囲を測るときの乱数の種. 学習の乱数の順番を変えないように, 別の生成器で引く
SEEN_SEED = 1

# 渡した値で計算した答えを, 学習のときの答えと同じとみなす差の割合
CLOSE = 1e-5

# ファイルで渡せる件の軸の数. 音 (チャンネル, 長さ) と画像 (チャンネル, 縦, 横)
SOUND, IMAGE = 2, 3


class Handed(NamedTuple):
    # 渡す名前の値をデータとみなした計算と, 名前ごとの学習で見た値の範囲と, 見本
    # (データから作った値なら, 元のデータが分かるので残さず None)
    viewer: Viewer
    seen: dict
    samples: Optional[dict]


def cut_book(book: Book, names: frozenset) -> Book:
    """
    渡す名前を, 計算して求める名前から除いた途中の量の表を返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し (変えない)
    names: frozenset
        測った値を渡す名前

    Returns
    ----------
    cut: Book
        渡す名前の先をたどらない表
    """
    cut = copy.copy(book)
    cut.rows, cut.owners, cut.outputs = (
        {name: item for name, item in part.items() if name not in names}
        for part in (book.rows, book.owners, book.outputs)
    )
    cut.found = {}

    return cut


def swapped(
    viewer: Viewer, names: frozenset, values: Mapping[str, torch.Tensor]
) -> Viewer:
    """
    途中の名前の値を, データの件とみなした計算を返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの (変えない)
    names: frozenset
        測った値を渡す名前
    values: Mapping[str, torch.Tensor]
        渡す名前と, 一緒に使うデータの, 何件かの値

    Returns
    ----------
    made: Viewer
        値をデータとして渡す計算
    """
    made = copy.copy(viewer)
    for kept in ("spare", "loose", "whole"):
        made.__dict__.pop(kept, None)
    made.composition = composition = copy.copy(viewer.composition)
    composition.book = cut_book(composition.book, names)
    composition.places, composition.remake = {}, None
    settings = composition.settings
    composition.settings = {
        **settings,
        "values": {name: text for name, text in settings["values"].items()
                   if normal_name(name) not in names},
        "loops": {name: item for name, item in settings["loops"].items()
                  if not names & {*map(normal_name, item["state"])}}
    }
    count = len(next(iter(values.values())))
    made.data = made.full = Batches(
        {name: value.cpu() for name, value in values.items()}, count, False
    )
    made.handed, made.count, made.row_names = None, count, {}

    return made


def needed_data(viewer: Viewer, name: str) -> list[str]:
    """
    渡す名前のほかに, 使う値の計算に要る座標とデータの名前を返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前

    Returns
    ----------
    names: list[str]
        名前 (要らなければ空)
    """
    use, composition = viewer.uses[name], copy.copy(viewer.composition)
    taken = frozenset(use.takes)
    composition.book = cut_book(composition.book, taken)
    used = composition.uses(use.formula)
    names = [key for key in (*composition.places, *sorted(viewer.given()))
             if key in used and key not in taken]

    return names


def rows_of(
    viewer: Viewer, kind: str, count: int
) -> tuple[Optional[dict], torch.Tensor]:
    """
    計算に使う座標か件を選ぶ関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    kind: str
        使う値が何から決まるか
    count: int
        件の数 (データの件なら上限)

    Returns
    ----------
    rows: Optional[dict]
        座標の名前から値 (データの件なら None, どちらも使わなければ空)
    index: torch.Tensor
        件か点の番号. データの件は, 値の順に並んでいても全体を見られるように,
        同じ間隔で選ぶ
    """
    if kind == DATA:
        count = min(count, viewer.count)
        index = torch.linspace(0, viewer.count - 1, count,
                               dtype=torch.float64)
        return None, index.round().long()
    generator = torch.Generator().manual_seed(SEEN_SEED)
    rows = {} if kind != PLACES else {
        name: item["low"] + (item["high"] - item["low"]) * torch.rand(
            count, item["size"], generator=generator
        ) for name, item in viewer.composition.places.items()
    }

    return rows, torch.arange(count)


def values_at(
    viewer: Viewer, formulas: Mapping[str, Formula],
    rows: Optional[Mapping[str, torch.Tensor]], index: torch.Tensor,
    generator: torch.Generator
) -> dict:
    """
    選んだ件で, 式の値を同じ乱数で計算する関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formulas: Mapping[str, Formula]
        名前から式
    rows: Optional[Mapping[str, torch.Tensor]]
        座標 (データの件なら None)
    index: torch.Tensor
        件か点の番号
    generator: torch.Generator
        乱数生成器

    Returns
    ----------
    values: dict
        名前から値
    """
    scope = viewer.scope(viewer.picked(rows, index), len(index), generator)
    values = {name: viewer.value(formula, scope)
              for name, formula in formulas.items()}

    return values


def named_formulas(viewer: Viewer, names: Any) -> dict[str, Formula]:
    """
    名前の値をそのまま返す式を作る関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    names: Any
        名前の並び

    Returns
    ----------
    formulas: dict[str, Formula]
        名前から式
    """
    models = viewer.composition.settings["models"]
    formulas = {name: read_formula(name, models) for name in names}

    return formulas


def uneven_text(
    viewer: Viewer, formulas: Mapping[str, Formula],
    values: Mapping[str, torch.Tensor]
) -> str:
    """
    一緒に渡す値の件の数が違うことを伝える文を作る関数

    渡す値は, 使うときに 1 件ずつ組にして読むので, 件の数が違うと組にできない

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formulas: Mapping[str, Formula]
        渡す名前と, 一緒に使うデータの名前から, 値を返す式
    values: Mapping[str, torch.Tensor]
        何件か計算した値

    Returns
    ----------
    text: str
        文 (件の数が同じなら空)
    """
    if len({len(value) for value in values.values()}) < 2:
        return ""

    # データか座標から作る値と, 作る数を「件数」で書いた値は, 渡した数だけ並ぶ
    counts = [
        f"{name} は学習で 1 回に使う件数" if (
            viewer.kind(formulas[name]) in (DATA, PLACES)
            or COUNT in viewer.composition.uses(formulas[name])
        ) else f"{name} は {len(value):,} 件"
        for name, value in values.items()
    ]
    text = (
        f"takes で一緒に渡す値は、件数をそろえてください。{'、'.join(counts)}なの"
        "で、使うときに 1 件ずつ組にして渡せません。どの件にも同じ値を使うなら、その"
        "値を values から constants に移し、takes から外してください。"
    )

    return text


def handed_values(viewer: Viewer, name: str) -> tuple[Viewer, dict]:
    """
    渡す値を何件か作り, 渡しても学習のときと同じ答えになることを確かめる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前

    Returns
    ----------
    made: tuple[Viewer, dict]
        値をデータとして渡す計算と, 渡す名前の値

    Raises
    ----------
    FormulaError
        渡す値の件の数が違う場合か, 答えが変わる場合
    """
    use = viewer.uses[name]
    rows, index = rows_of(viewer, viewer.kind(use.formula), SHOWN)
    formulas = named_formulas(viewer, [*use.takes, *needed_data(viewer, name)])
    values = values_at(viewer, {**formulas, "": use.formula}, rows, index,
                       torch.Generator().manual_seed(SEEN_SEED))
    before = values.pop("")

    # 1 件だけ作る値は, 学習のときと同じように, ほかの値のどの件にも同じ値を使う
    count = max(map(len, values.values()))
    values = {key: value.expand(count, *value.shape[1:])
              if len(value) == 1 < count else value
              for key, value in values.items()}
    uneven = uneven_text(viewer, formulas, values)
    if uneven:
        raise FormulaError(uneven)
    made = swapped(viewer, frozenset(use.takes), values)

    # 渡した後にも乱数を引く式は, 引く順番が変わるので比べられない
    if not made.composition.uses(use.formula) & {*DRAWS}:
        after = values_at(made, {"": use.formula}, None,
                          torch.arange(made.count), torch.Generator())[""]
        size = before.abs().nan_to_num(0.0, 0.0, 0.0).max()
        if before.shape != after.shape or not torch.isclose(
            after, before, rtol=CLOSE, atol=CLOSE * float(size),
            equal_nan=True
        ).all():
            raise FormulaError(
                f"{'、'.join(use.takes)} の値を渡して計算すると、学習のときと答え"
                "が変わります。途中の値を渡さない式にしてください。"
            )

    return made, {key: values[key] for key in use.takes}


def check_takes(viewer: Viewer, name: str) -> None:
    """
    途中の名前に測った値を渡して計算できるかを, 学習の前に確かめる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        渡せない名前の場合, ほかの値も要る場合, 件ごとに値が決まらない場合,
        ファイルで渡せない形の場合
    """
    use, composition = viewer.uses[name], viewer.composition
    book, given = composition.book, viewer.given()
    usable = [*composition.places, *sorted(given), *book.rows, *book.owners,
              *book.outputs]
    wrong = [key for key in use.takes if key not in usable]
    if wrong:
        raise FormulaError(
            f"takes の {'、'.join(wrong)} は、測った値を渡せる名前ではありませ"
            f"ん。渡せる名前: {'、'.join(usable)}。"
        )

    # 渡す名前を使わない式と, 渡した値だけでは計算できない式
    cut = copy.copy(composition)
    cut.book = cut_book(book, frozenset(use.takes))
    used = cut.uses(use.formula)
    unused = [key for key in use.takes if key not in used]
    if unused:
        raise FormulaError(
            f"takes の {'、'.join(unused)} は、この式の計算に使いません。takes か"
            "ら外してください。"
        )
    # 同じ繰り返しの値や, 同じモデルのほかの出力は, 片方だけを渡しても計算し直せ
    # ない
    tied = [
        (key, other) for key in use.takes for part in (book.owners,
                                                       book.outputs)
        if key in part for other in part
        if part[other] == part[key] and other in used - {*use.takes}
    ]
    if tied:
        key, other = tied[0]
        raise FormulaError(
            f"{key} と同じ所で計算する {other} も使うので、{key} だけは渡せませ"
            f"ん。takes に {other}: null も足してください。"
        )
    others = needed_data(viewer, name)
    files = {key: source for key, source in use.takes.items() if source}
    left = [key for key in others
            if not files or key in composition.places or key in files.values()]
    if left:
        wanted = ", ".join(f"{key}: null" for key in [*use.takes, *left])
        raise FormulaError(
            f"{'、'.join(use.takes)} を渡しても、計算には {'、'.join(left)} も要"
            f"ります。測った値を一緒に渡すなら、takes を {{{wanted}}} としてくださ"
            f"い。渡さないなら、{'、'.join(left)} を使わない式にしてください。"
        )
    if others and composition.remake is not None:
        raise FormulaError(
            f"計算に使う {'、'.join(others)} は、学習のスクリプトが式に渡す前に作"
            "り替えているので、新しいデータでは計算できません。"
        )
    kind = viewer.kind(use.formula)
    uneven = kind == DATA and (viewer.loose or any(
        isinstance(value, Padded) for key, value in viewer.data.tensors.items()
        if key in composition.uses(use.formula)
    ))
    if uneven:
        raise FormulaError(
            "1 件ごとに行の数が違うデータを使う式には、まだ測った値を渡せませ"
            "ん。takes を外してください。"
        )

    # 件ごとに値が決まり, 先頭に件が並ぶか
    rows, index = rows_of(viewer, kind, SHOWN)
    for key, formula in named_formulas(viewer, use.takes).items():
        part = Part(key, formula, viewer.kind(formula))
        if part.kind == FIXED:
            raise FormulaError(
                f"takes の {key} は、件ごとに変わる値ではありません。takes から外"
                "してください。"
            )
        try:
            axis = viewer.item_axis(part, rows, len(index), True)
        except FormulaError as error:
            raise FormulaError(f"takes の {key}: {error}") from error
        if axis:
            value = values_at(viewer, {key: formula}, rows, index,
                              torch.Generator())[key]
            axes = "abcdefghijklm"[:value.ndim]
            turned = axes[axis] + axes.replace(axes[axis], "")
            raise FormulaError(
                f"takes の {key} は、{axis + 1} 番目の軸に件が並んでいます。"
                f"einsum('{axes}->{turned}', {key}) を途中の量にして、件を先頭に"
                "並べた値を渡してください。"
            )
    made, values = handed_values(viewer, name)
    for key, source in files.items():
        check_file(viewer, key, values[key], source)
    # 渡した値だけでも件ごとに値が決まるか (件が先頭に並ばない値は, 残すときに先
    # 頭に移す)
    made.item_axis(Part(name, use.formula, made.kind(use.formula)), None,
                   made.count, True)


def check_file(
    viewer: Viewer, key: str, value: torch.Tensor, source: str
) -> None:
    """
    途中の名前の値を, 元のデータと同じ読み方のファイルで渡せるかを確かめる関数

    チャンネルの数は, 元のデータと同じか, 1 つにまとめた数にそろえられる. 画像の
    縦と横もそろえられる. 音の長さが違うと, 前だけを切ったのか間引いたのかが形か
    らは分からず, 違う読み方をしても気付けない

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    key: str
        渡す名前
    value: torch.Tensor
        何件かの値
    source: str
        読み方を借りるデータの名前

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        無いデータの名前の場合と, 形が合わない場合
    """
    given = sorted(viewer.given())
    if source not in given:
        raise FormulaError(
            f"takes の {key} の {source} は、データの名前ではありません。写真や音の"
            f"データの名前 ({'、'.join(given)}) を書くか、配列で渡すなら null と書"
            "いてください。"
        )
    whole, size = viewer.spare[source].shape[1:], value.shape[1:]
    fits = len(size) == len(whole) and len(size) in (SOUND, IMAGE) and (
        size[0] in (1, whole[0]) and (
            len(size) == IMAGE or size[1] == whole[1]
        )
    ) and not value.is_complex()
    if not fits:
        raise FormulaError(
            f"{key} の 1 件の形 {tuple(size)} は、{source} の形 {tuple(whole)} と"
            "同じ読み方のファイルでは渡せません。渡せるのは、チャンネルの数が 1 か "
            f"{source} と同じで、音なら長さも {source} と同じ値です。配列で渡すと"
            f"きは、takes を {{{key}: null}} としてください。"
        )


def seen_batches(viewer: Viewer, name: str, key: str) -> Iterator:
    """
    学習で見た値の範囲を測るために, 渡す名前の値を何件かずつ返す関数

    Parameters
    ----------
    viewer: Viewer
        学習用のデータで, 使う値を計算するもの
    name: str
        使う値の名前
    key: str
        渡す名前

    Returns
    ----------
    batches: Iterator
        先頭に件を並べた値
    """
    kind = viewer.kind(viewer.uses[name].formula)
    rows, index = rows_of(viewer, kind, LEARNED if kind == DATA else MADE)
    generator = torch.Generator().manual_seed(SEEN_SEED)
    formulas = named_formulas(viewer, [key])
    for part in index.split(viewer.data.size if kind == DATA else CHUNK):
        yield values_at(viewer, formulas, rows, part, generator)[key]


def handed_over(viewer: Viewer, name: str) -> Handed:
    """
    測った値を渡す使う値を, 書き出すときに要るものを返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの (学習を終えたもの)
    name: str
        使う値の名前

    Returns
    ----------
    handed: Handed
        値をデータとして渡す計算, 学習で見た値の範囲, 見本

    Raises
    ----------
    FormulaError
        渡して計算できない場合と, 範囲を測れない場合
    """
    composition, use = viewer.composition, viewer.uses[name]
    if composition.learned is not None:
        viewer = Viewer(composition, viewer.joint, composition.learned,
                        "train")
    check_takes(viewer, name)
    made, values = handed_values(viewer, name)
    try:
        seen = {key: measure_seen(seen_batches(viewer, name, key))
                for key in use.takes}
    except ValueError as error:
        raise FormulaError(
            f"{'、'.join(use.takes)} の、学習で見た値の範囲を測れませんでした: "
            f"{error}"
        ) from error

    # 座標か乱数だけから作った値だけを残す. 毎回渡す表も元のデータに含める
    used = composition.uses(use.formula)
    public = viewer.kind(use.formula) in (PLACES, DRAWN) and not (
        used & {*map(normal_name, composition.handed)}
    )
    samples = {key: value.cpu().numpy() for key, value in values.items()
               } if public else None

    return Handed(made, seen, samples)
