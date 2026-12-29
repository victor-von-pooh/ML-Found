# 乱数から作った値が, 学習のデータの写しになっていないかを測る部分. 少ない件数で
# 長く学習すると, 新しい絵のように見えて, 学習した絵をそのまま出すだけのモデルに
# なる. 損失にも出来上がった絵にも表れないので, 一番近い学習のデータとの差を, 学
# 習に使っていない件の差と並べて残す
import math
from typing import TYPE_CHECKING, Any, Iterable, Mapping, NamedTuple, Optional

import torch

from ml_found.compose.figures import IMAGE_SIDE, PICTURED, way_of
from ml_found.compose.results import measured_epoch
from ml_found.compose.uses import Viewer
from ml_found.experiment.results import save_evaluation
from ml_modelcontrol.formula.syntax import DRAWS, FormulaError

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 乱数から作って比べる件の数と, 学習に使っていない件の数の上限
MADE, HELD = 32, 64

# 一度に作る値の数の目安 (64 x 64 の色の付いた絵なら 32 枚まで). 大きい絵では,
# メモリが足りなくならないように, 作る件の数を見本の図と同じ数まで減らす
SIZE = 2_000_000

# 読む学習のデータの, 値の数の上限 (64 x 64 の色の付いた絵なら 4 万枚). 多けれ
# ば, 全体から同じ間隔で選んだ件だけと比べ, 学習の後に待つ時間を延ばさない
NUMBERS = 500_000_000

# 学習のデータを 1 回に読む件の数
CHUNK = 64


class Near(NamedTuple):
    # 一番近い学習のデータとの差の中央値. made は乱数から作った値, held は学習に
    # 使っていない件. column は比べたデータの名前, form は picture (絵) か array
    # (絵にできない配列), count は比べた学習のデータの数
    column: str
    form: str
    made: float
    held: float
    count: int


def save_copies(
    composer: "Composer", loader: Any, split: str,
    tensors: Optional[Mapping[str, Mapping[str, Any]]],
    epoch: Optional[int] = None
) -> None:
    """
    乱数から作った値と学習のデータの近さを, 実験に残す関数

    縦と横がどちらも IMAGE_SIDE 以上の値 (絵, 縮めた潜在表現, 格子など) だけを比
    べる. 音は始まりが少しずれるだけで差が大きくなり, 点の集まりは並ぶ順で差が変
    わるので, 近さを測れない. 比べられる値が無ければ何も残さない

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    loader: Any
        測った分割の, 点とデータを順に返すもの
    split: str
        測った分割
    tensors: Optional[Mapping[str, Mapping[str, Any]]]
        分割の名前から, 名前を付けたデータ. 学習の前に計算した値に替えて除いた列
        とも比べられるように, 渡されたままのもの (データの無い課題では None)
    epoch: Optional[int] = None
        測った重みのエポック (None なら最良の時点)

    Returns
    ----------
    None
    """
    composition = composer.composition
    if not composition.settings["uses"] or not tensors or (
        split == "train" or split in composition.replaced
    ):
        return
    viewer = Viewer(composition, composer.model, loader, split)
    rows = []
    for name, use in viewer.uses.items():
        if use.shape or use.rate or not (
            viewer.composition.uses(use.formula) & {*DRAWS}
        ):
            continue
        try:
            near = nearest(made_values(viewer, name), tensors["train"],
                           tensors[split])
        except FormulaError:
            # 計算できない理由は, 見本を残すときに伝えている
            continue
        except Exception as error:
            # 測れなくても, 終わった学習の結果は残す
            composer.logger.warning(
                f"使う値「{name}」と学習のデータの近さを測れませんでした: "
                f"{type(error).__name__}: {error}"
            )
            continue
        if near is not None:
            rows.append({"name": name, **near._asdict()})
    if not rows:
        return
    save_evaluation(
        composer.experiment, "copies", rows, split,
        epoch=measured_epoch(composer, epoch),
        title="作った値と学習のデータの近さ",
        description="一番近い学習のデータとの差 (値の差の 2 乗の平均の平方根) "
                    "の中央値。made が乱数から作った値、held が学習に使っていな"
                    "い件の差。made が held よりずっと小さければ、学習のデータ"
                    "の写しを作っている"
    )


def made_values(viewer: Viewer, name: str) -> torch.Tensor:
    """
    比べる値を乱数から作る関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前

    Returns
    ----------
    made: torch.Tensor
        作った値 (先頭の軸に件が並ぶ)
    """
    made = viewer.found(name, PICTURED).shown[-1].value
    count = min(MADE, SIZE // max(math.prod(made.shape[1:]), 1))
    if count > PICTURED and is_wide(made):
        made = viewer.found(name, count).shown[-1].value

    return made


def is_wide(values: torch.Tensor) -> bool:
    """
    差を比べられる形の値かを返す関数

    Parameters
    ----------
    values: torch.Tensor
        値 (先頭の軸に件が並ぶ)

    Returns
    ----------
    wide: bool
        縦と横がどちらも IMAGE_SIDE 以上の, 実数の値なら True
    """
    shape = values.shape[1:]
    wide = len(shape) >= 2 and min(shape[-2:]) >= IMAGE_SIDE and (
        is_number(values)
    )

    return wide


def nearest(
    made: torch.Tensor, train: Mapping[str, Any], held: Mapping[str, Any]
) -> Optional[Near]:
    """
    作った値と, 学習に使っていない件の, 学習のデータまでの近さを返す関数

    同じ形のデータがいくつもあれば, 作った値が一番近いものを選ぶ

    Parameters
    ----------
    made: torch.Tensor
        作った値 (先頭の軸に件が並ぶ)
    train: Mapping[str, Any]
        名前から, 学習のデータ (件の番号の Tensor で選べるもの)
    held: Mapping[str, Any]
        名前から, 学習に使っていないデータ

    Returns
    ----------
    near: Optional[Near]
        近さ. 比べられる形でないか, 同じ形のデータが無ければ None
    """
    if not is_wide(made) or not made.isfinite().all():
        return None
    shape = made.shape[1:]
    form = "picture" if way_of(made[0])[0] == "image" else "array"
    count, found = max(NUMBERS // math.prod(shape), 1), []
    for name in [name for name in train if name in held]:
        others = held[name][spaced(len(held[name]), HELD)]
        first = train[name][torch.arange(1)]
        if not all(is_number(value) and value.shape[1:] == shape
                   for value in (first, others)):
            continue
        index = spaced(len(train[name]), count)
        own, other = gaps(
            torch.cat([made, others.cpu()]).float(),
            (train[name][part].cpu().float() for part in index.split(CHUNK))
        ).split([len(made), len(others)])
        # 学習と同じ件が混ざっているデータでは, 比べる差が決まらない
        if float(other.median()) > 0:
            found.append(Near(name, form, float(own.median()),
                              float(other.median()), len(index)))
    near = min(found, key=lambda item: item.made / item.held, default=None)

    return near


def is_number(value: Any) -> bool:
    """
    差を測れる実数の値かを返す関数

    Parameters
    ----------
    value: Any
        選んだ件の値

    Returns
    ----------
    number: bool
        小数の Tensor なら True
    """
    number = torch.is_tensor(value) and value.is_floating_point()

    return number


def spaced(total: int, count: int) -> torch.Tensor:
    """
    全体から同じ間隔で選んだ件の番号を返す関数

    Parameters
    ----------
    total: int
        全体の件の数
    count: int
        選ぶ件の数の上限

    Returns
    ----------
    index: torch.Tensor
        番号
    """
    index = torch.linspace(0, total - 1, min(count, total),
                           dtype=torch.float64).round().long()

    return index


def gaps(
    values: torch.Tensor, others: Iterable[torch.Tensor]
) -> torch.Tensor:
    """
    1 件ごとに, 一番近い相手との差を返す関数

    Parameters
    ----------
    values: torch.Tensor
        測る値
    others: Iterable[torch.Tensor]
        相手の値 (何件かずつ)

    Returns
    ----------
    found: torch.Tensor
        一番近い相手との, 値の差の 2 乗の平均の平方根
    """
    flat = values.flatten(1)
    found = torch.full((len(flat),), math.inf, dtype=flat.dtype)
    for other in others:
        found = torch.minimum(found, torch.cdist(flat, other.flatten(1)).amin(
            dim=1
        ))
    found = found / math.sqrt(flat.shape[1])

    return found
