# データの件と 1 つずつ対応する値 (銘柄ごとの割合, 画像 1 枚ごとの潜在変数など) を
# 見つける部分. 件を並べ替えたり小分けにしたりすると, 値とデータの行がずれるため
from contextlib import contextmanager
import re
from typing import (
    TYPE_CHECKING, Any, Iterator, Mapping, Optional, Sequence
)

import torch

from ml_found.compose.checks import place_name
from ml_found.compose.parts import Batch, Batches, Points
from ml_found.compose.streams import generator_of
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint

# 1 エポックの更新がこの回数までなら, 全ての件を一度に渡す. 計算は増えるが, 1 件
# ごとの値が毎回動くので正確に学べる
FULL_TURNS = 4

# メモリが足りないときの, PyTorch と式の計算のエラーの文
CROWDED = re.compile("out of memory|can't allocate|メモリが足りません")


def paired_names(
    composition: "Composition", joint: "Joint", batches: Batches
) -> list[str]:
    """
    学習用の件と 1 つずつ対応する値の名前を返す関数

    件数を変えて式を計算し, 変えたときだけ計算できなくなる値を選ぶ. 件数と同じ長
    さでも, たまたま同じだけの値 (層の幅など) は, 件数を変えても計算できる

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    batches: Batches
        学習用の件を, 学習と同じ件数ずつ返すもの

    Returns
    ----------
    names: list[str]
        求める値か, 決まっている値の名前 (無ければ空)
    """
    values = {**composition.fixed, **joint.unknowns.actual()}
    formulas = [*(term.formula for term in composition.terms.values()),
                *composition.measures.values()]
    names = []
    for name, value in values.items():
        if name in composition.each_names:
            # 件と 1 つずつ対応すると書いた値は, 調べなくてよい
            names.append(name)
            continue
        used = [formula for formula in formulas
                if name in composition.names_in(formula)]
        if used and isinstance(value, torch.Tensor) and (
            is_row(composition, joint, batches, values, name, used)
            or is_paired(composition, joint, batches, value, used)
        ):
            names.append(name)

    return names


def is_row(
    composition: "Composition", joint: "Joint", batches: Batches,
    values: Mapping[str, Any], name: str, formulas: Sequence[Formula]
) -> bool:
    """
    値の行が件と 1 つずつ対応することを, 何件かだけで見つけられるかを返す関数

    件数の多い課題で, 全ての行をモデルに渡して調べると, 学習よりも多くのメモリを使
    う. 渡した件と同じ数の行では計算できて, 1 行多いと計算できなければ, 対応する

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    batches: Batches
        学習用の件を返すもの
    values: Mapping[str, Any]
        求める値と決まっている値
    name: str
        調べる値の名前
    formulas: Sequence[Formula]
        値を使う式

    Returns
    ----------
    row: bool
        見つけられれば True (False なら, 対応するかはまだ分からない)
    """
    count = batches.count
    lined = {key: value for key, value in values.items()
             if isinstance(value, torch.Tensor) and value.ndim
             and len(value) == count and not is_numbers(value)}
    size = min(max(batches.size, 3), count)
    if name not in lined or count <= batches.size or size < 3:
        return False
    index = torch.arange(size - 1)
    cut = {key: value[index] for key, value in lined.items()}
    longer = {**cut, name: lined[name][:size]}
    row = is_computed(
        composition, joint, batches, formulas, index, cut
    ) and not is_computed(
        composition, joint, batches, formulas, index, longer
    )

    return row


def is_paired(
    composition: "Composition", joint: "Joint", batches: Batches,
    value: torch.Tensor, formulas: Sequence[Formula]
) -> bool:
    """
    値が, 学習用の件と 1 つずつ対応するかを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    batches: Batches
        学習用の件を返すもの
    value: torch.Tensor
        求める値か, 決まっている値
    formulas: Sequence[Formula]
        その値を使う式

    Returns
    ----------
    paired: bool
        対応するなら True
    """
    count, order = batches.count, torch.arange(batches.count)
    size = max(batches.size, 2)

    def works(index: torch.Tensor) -> bool:
        return is_computed(composition, joint, batches, formulas, index)

    # 件の番号を並べた値 (辺の両端など) は, 最後に指す件を外すと計算できない. 種
    # 類の番号などのこともあるので, 1 回に渡す件数より多くは試さない
    if is_numbers(value) and 0 < int(value.max()) < count:
        last = int(value.max())
        if not works(order[:min(last, size)]) and (
            last >= size or works(order[:last + 1])
        ):
            return True
    if count < 2 or count not in value.shape:
        return False

    # 1 回では渡し切れない件数なら, 小分けにしたときに計算できるか. 渡し切れる
    # なら, 1 件減らしたときと, 同じ件を 2 回ずつ渡したとき
    if count > size:
        paired = not works(order[:size])
    else:
        paired = works(order) and not (
            works(order[:-1]) and works(order.repeat(2))
        )

    return paired


def is_numbers(value: torch.Tensor) -> bool:
    """
    件の番号を並べた値かもしれないかを返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    numbers: bool
        0 以上の整数だけなら True
    """
    whole = not (value.is_floating_point() or value.is_complex()
                 or value.dtype == torch.bool)
    numbers = whole and value.numel() > 0 and int(value.min()) >= 0

    return numbers


def is_computed(
    composition: "Composition", joint: "Joint", batches: Batches,
    formulas: Sequence[Formula], index: torch.Tensor,
    replaced: Optional[Mapping[str, torch.Tensor]] = None
) -> bool:
    """
    選んだ件だけを渡して, 式を計算できるかを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値 (評価の状態にする)
    batches: Batches
        学習用の件を返すもの
    formulas: Sequence[Formula]
        式
    index: torch.Tensor
        件の番号
    replaced: Optional[Mapping[str, torch.Tensor]] = None
        求める値や決まっている値の代わりに使う値

    Returns
    ----------
    computed: bool
        全ての式を計算できるなら True
    """
    joint.eval()
    batch = batches.picked(index)
    if composition.places:
        points = Points(composition.places,
                        int(composition.settings["points"]), 1)
        batch = Batch({**batch, **points.samples()[0]}, batch.index,
                      batch.numbered)
    generator = generator_of("trial")
    with torch.set_grad_enabled(composition.sloped):
        made = composition.prepared(joint, batch, generator)
        scope = composition.scope(joint, made, generator)
        scope.values.update({name: scope.marked(name, value) for name, value
                             in (replaced or {}).items()})
        try:
            for formula in formulas:
                formula.value(scope)
        except FormulaError:
            return False

    return True


def is_same(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """
    2 つの分割が, 同じ件を同じ順に並べたものかを返す関数

    Parameters
    ----------
    first: Mapping[str, Any]
        名前から, 件ごとの値
    second: Mapping[str, Any]
        比べる分割

    Returns
    ----------
    same: bool
        同じなら True (tensor でない入れ物は, 同じ物を渡したときだけ)
    """
    same = first.keys() == second.keys() and all(
        value is second[name] or (
            isinstance(value, torch.Tensor)
            and isinstance(second[name], torch.Tensor)
            and torch.equal(value, second[name])
        ) for name, value in first.items()
    )

    return same


@contextmanager
def crowd_told(
    composition: "Composition", tensors: Optional[Mapping[str, Mapping]]
) -> Iterator[None]:
    """
    全ての件を一度に渡してメモリが足りなくなったときに, 直し方を伝える関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired を決めたもの)
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    None

    Raises
    ----------
    MemoryError
        件と 1 つずつ対応する値のある課題で, メモリが足りない場合
    """
    try:
        yield
    except (RuntimeError, ValueError) as error:
        if not composition.paired or composition.followed or (
            not CROWDED.search(str(error))
        ):
            raise
        raise MemoryError(
            "メモリが足りません。" + crowd_advice(composition, tensors)
        ) from error


def crowd_advice(
    composition: "Composition", tensors: Mapping[str, Mapping]
) -> str:
    """
    全ての件を一度に渡してメモリが足りないときの, 直し方の文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired を決めたもの)
    tensors: Mapping[str, Mapping]
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    advice: str
        文
    """
    count = len(next(iter(tensors["train"].values())))
    size = (count - 1) // FULL_TURNS
    way = (
        f"data.batch_size を {size:,} 以下にすると、小分けに渡して学習します。"
        if composition.divisible and size else
        "データの件数を減らすか、1 件の大きさかモデルを小さくしてください。"
    )
    advice = (
        f"{'、'.join(composition.paired)} が学習用の件と 1 つずつ対応するので、"
        f"{count:,} 件を一度に渡しました。{way}"
    )

    return advice


def paired_note(composition: "Composition") -> str:
    """
    学習用の件で代わりに測ったことを伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行 (paired と replaced を決めたもの)

    Returns
    ----------
    note: str
        文 (代わりに測った分割が無ければ空)
    """
    if not composition.replaced:
        return ""
    names = "、".join(composition.paired)
    places = "と".join(map(place_name, composition.replaced))
    note = (
        f"{names} は、学習用の件と 1 つずつ対応します。ほかの件に対応する値は無い"
        f"ので、{places}も学習用の件で測りました。初めて見る件での良さではありま"
        "せん。"
    )

    return note
