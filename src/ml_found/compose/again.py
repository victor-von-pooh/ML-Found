# 学習で求めた値を, 新しい測定や条件から求め直すのに要るものを, 実験に残す部分.
# 壁の温度から求めた係数や, 部品ごとの形を表す値は, 測る物が替わると答えも替わ
# る. 使う値の定義 (portable.py) は求めた値を固定して計算するので, 新しい物の答
# えは出せない. 同じ式で学習し直せば求まるので, 何を固定して何を求め直すかを決
# め, 設定と重みを 1 か所にまとめる
#
# モデルのある課題では, モデルの重みを固定し, 測る物ごとの値だけを求め直す. た
# だし, 温度の分布をモデルで学びながら係数を求める課題では, モデルを固定すると,
# どの壁を測っても元の係数が返る. 測定との差の式が求め直す値を使わないことで見
# 分けて, 求め直せない理由を残す
import ast
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
import shutil
from typing import (
    TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, NamedTuple,
    Optional, Union
)

import torch
from torch import nn
import yaml

from ml_found.compose.checks import batch_size_of, untouched
from ml_found.compose.definition import Composition, normal_keys, plain
from ml_found.compose.parts import Batch, Batches
from ml_found.compose.pieces import items_of
from ml_found.compose.portable import (
    INDEX, WEIGHTS, input_of, left_network, sources_of, tables_of, weights_of
)
from ml_found.compose.uses import use_formulas
from ml_found.experiment.results import load_evaluations, write_json_file
from ml_found.utils.batch import move_to_device
from ml_modelcontrol import dump_spec, save_hub_settings
from ml_modelcontrol.formula.book import Book
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 実験の中の置き場所と, 解くときに使う設定のファイルの名前
PLACE, SETTINGS = "again", "settings.yaml"

# 一覧の形のバージョン
AGAIN_FORMAT_VERSION = 1

# 番号を付け替えても式の値が同じとみなす差の割合
CLOSE = 1e-4

# 渡し直せる決まった値の, 数の個数の上限. 長い並びは, 画面で書き直すものではない
MOST_NUMBERS = 100

# 解くときに使う設定の部分. ほかの部分は, 学習のスクリプトがデータを読むときな
# どに使うもの
PARTS = ("experiment", "optimizer", "optimizers", "scheduler", "trainer")

# 求め直せない理由 (画面に出る文)
REASONS = {
    "remade": (
        "学習のスクリプトが、式に渡す前にデータを作り替えています。その計算は"
        "式に書いていないので、新しい測定で同じ計算ができません。"
    ),
    "rows": (
        "1 件ごとに行の数が違うデータ (グラフの頂点や、長さの違う列など) を使"
        "う課題は、まだ求め直せません。"
    ),
    "part": (
        "求めた値 {name} は、モデルと一緒に働くように決めた値なので、新しい測"
        "定から決め直すものではありません。学習した結果は、使う値の推論パッケ"
        "ージで使えます。値を求め直したいときは、学習の後に使う値に {name} を"
        "書いてください。"
    ),
    "numbered": (
        "番号のデータ {data} は、求める値 {name} の行を選ぶほかにも使われてい"
        "ます。学習に無い番号の物では、そのほかの値が分からないので、求め直せ"
        "ません。"
    ),
    "field": (
        "式「{term}」は、測ったデータにモデル {name} を合わせる式で、求める値"
        "を使いません。モデルを固定すると、新しい測定を渡しても元の答えがその"
        "まま返るので、まだ求め直せません。新しい測定で学習し直してください。"
    ),
    "nothing": (
        "渡し直せる測定も、決まった数もありません。始まりの位置や目標の数を変"
        "えて求め直したいときは、式に直に書いた数に名前を付けて、式で使う決ま"
        "った値にしてください。"
    )
}


class Unsolvable(FormulaError):
    # 求め直せない理由
    pass


class Source(NamedTuple):
    # 学習に渡したままの, 並べた行 (件ごとの値の形に件数を足したもの), モデル,
    # 分割ごとのデータ, 毎回渡すデータ, 値を作り替える関数
    definition: Mapping[str, Any]
    networks: Optional[Mapping[str, nn.Module]]
    tensors: Optional[Mapping[str, Mapping]]
    given: Optional[Mapping]
    remake: Optional[Callable]


class Code(NamedTuple):
    # 番号のデータの, 始めの番号と, その番号で行を選ぶ求める値の名前から軸
    first: int
    axes: dict[str, int]


class Rule(NamedTuple):
    """
    求め直すときの決まり

    solved は求め直す値, held は固定する値, inputs は渡す測定, numbers は渡し直
    せる決まった値の名前. codes は番号のデータの名前から Code, grows はデータの
    1 件ごとに求める値. terms, measures, uses は使う式の名前, used はその式に関
    わる全ての名前
    """

    solved: tuple[str, ...]
    held: tuple[str, ...]
    inputs: tuple[str, ...]
    numbers: tuple[str, ...]
    codes: dict[str, Code]
    grows: tuple[str, ...]
    terms: tuple[str, ...]
    measures: tuple[str, ...]
    uses: tuple[str, ...]
    used: frozenset


def save_again(composer: "Composer", source: Source) -> None:
    """
    値を求め直すのに要るものか, 求め直せない理由を, 実験に残す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer (式の値を実験に書いた後)
    source: Source
        学習に渡したもの

    Returns
    ----------
    None
    """
    if not source.definition.get("unknowns"):
        return
    place = Path(composer.experiment.run_dir) / PLACE
    if place.exists():
        shutil.rmtree(place)
    try:
        place.mkdir()
        try:
            with untouched(composer.model), completed(composer.model, source):
                index = write_again(composer, source, place)
        except Unsolvable as error:
            index = {"reason": str(error)}
        # 読む側が書きかけを読まないように, 一覧は最後に書く
        write_json_file(place / INDEX, {
            "format_version": AGAIN_FORMAT_VERSION, "reason": None, **index
        })
    except Exception as error:
        # ディスクの空きが足りないときなども, 終わった学習の結果は残す. 途中ま
        # で書いたものは, 読む側が間違えないように消す
        shutil.rmtree(place, ignore_errors=True)
        composer.logger.warning(
            "値を新しい測定で求め直せる形に残せませんでした: "
            f"{type(error).__name__}: {error}", exc_info=True
        )


@contextmanager
def completed(joint: Any, source: Source) -> Iterator[None]:
    """
    学習の前に値を計算して外した固定のモデルを, 中でだけ戻す関数

    Parameters
    ----------
    joint: Any
        学習したモデルと求めた値
    source: Source
        学習に渡したもの

    Returns
    ----------
    None
    """
    fixed = dict(joint.fixed)
    known = joint.callables
    device = next(chain(joint.parameters(), joint.buffers())).device
    joint.fixed.update({
        name: network.to(device) for name, network
        in normal_keys(source.networks).items() if name not in known
    })
    try:
        yield
    finally:
        joint.fixed = fixed


def write_again(composer: "Composer", source: Source, place: Path) -> dict:
    """
    求め直すときの設定, モデルの定義, 重みを書き, 一覧の中身を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    source: Source
        学習に渡したもの
    place: Path
        書くディレクトリ

    Returns
    ----------
    index: dict
        一覧の中身

    Raises
    ----------
    Unsolvable
        求め直せない場合
    """
    composition = Composition(source.definition, source.given, source.remake)
    composition.fixed = move_to_device(composition.fixed, composer.device)
    composition.paired = composer.composition.paired
    composition.follow(composer.composition.followed,
                       composer.composition.apart)
    joint, sources = composer.model, sources_of(composer.experiment)
    if tables_of(composer.experiment) or composition.settings["sequences"]:
        raise Unsolvable(REASONS["rows"])
    batch = move_to_device(first_rows(
        composition, source.tensors, batch_size_of(composer.experiment.cfg)
    ), composer.device)
    data = data_of(composition, batch, sources)
    rule = rule_of(composition, joint, batch, data)

    # モデルの定義と重み. 重みは全て固定する
    models = {}
    networks = networks_of(composition, joint, rule.used)
    for index, (name, network) in enumerate(networks.items(), 1):
        models[name] = f"model_{index}.yaml"
        dump_spec(network.spec, place / models[name])
    if networks:
        save_hub_settings({"models": {
            name: {"spec": network.spec} for name, network in networks.items()
        }}, place)

    # 求めた値と, 小分けに渡す課題で件に依らず毎回渡すデータ
    values = joint.unknowns.actual()
    state = {f"solved.{name}": values[name] for name in rule.solved}
    state.update({f"held.{name}": values[name] for name in rule.held})
    state.update({
        f"held.{name}": composition.fixed[name] for name in composition.handed
        if name in rule.used and name not in rule.inputs
    })
    torch.save({**weights_of(networks), **{
        key: torch.as_tensor(value).detach().cpu().clone()
        for key, value in state.items()
    }}, place / WEIGHTS)

    # 測定を小分けに渡して学んだ課題でも, 測定を使う式を残さなければ, 渡すものが
    # 無い
    whole = not batch or not rule.inputs
    settings = settings_of(composer, rule)
    (place / SETTINGS).write_text(yaml.safe_dump(
        settings, allow_unicode=True, sort_keys=False
    ), encoding="utf-8")
    index = {
        "settings": SETTINGS, "weights": WEIGHTS, "models": models,
        "solved": [solved_of(composition, rule, name, values[name])
                   for name in rule.solved],
        "inputs": {
            name: input_of(name, data[name], {}, sources)
            for name in rule.inputs
        },
        "numbers": {name: composition.settings["constants"][name]
                    for name in rule.numbers},
        # 1 件ごとに求める値がある課題と, 試しながら探す課題では, 測定の一部を
        # 除けておけない
        "whole": whole, "parted": not whole and not (
            composition.searched or composition.paired
        ),
        "updates": updates_of(composer),
        "terms": levels_of(composition, rule, composer.experiment.run_dir)
    }

    return index


def updates_of(composer: "Composer") -> int:
    """
    学習を最後まで進めたときに, 値を更新する回数を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    updates: int
        回数. 学習が早めに終わっていても, 予定の回数 (新しい測定では, 終わる時点
        が違うため). 試しながら探す課題では 0
    """
    updates = 0 if composer.composition.searched else (
        composer.per_epoch * int(composer.experiment.cfg.trainer.epochs)
    )

    return updates


def first_rows(
    composition: Composition, tensors: Optional[Mapping[str, Mapping]],
    size: int
) -> Mapping[str, Any]:
    """
    学習用のデータの, 始めの 1 回分を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ
    size: int
        1 回に渡す件数

    Returns
    ----------
    batch: Mapping[str, Any]
        名前から値 (データが無いか, 一度に渡す課題では空). 学習でも全ての件を一
        度に渡した課題では, 全ての件
    """
    if not tensors:
        return {}
    batches = Batches(normal_keys(tensors["train"]), size, False)
    # 小分けに学んだ課題で全ての件を渡すと, 学習より多くのメモリを使う. ここで落
    # ちると, 推論パッケージを書き出す前に学習のスクリプトが止まる
    if composition.searched or (
        composition.paired and not composition.followed
    ):
        size = batches.count
    batch = batches.picked(torch.arange(min(size, batches.count)))

    return batch


def data_of(
    composition: Composition, batch: Mapping[str, Any],
    sources: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    """
    測ったデータの, 名前から値を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    batch: Mapping[str, Any]
        学習用の 1 回分の値 (データを一度に渡す課題では空)
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前

    Returns
    ----------
    data: dict[str, torch.Tensor]
        名前から値. 一度に渡す課題では, 件に依らず毎回渡す値のうち, データセッ
        トから読んだもの (どれがそうか分からなければ全て)
    """
    if batch:
        data = {name: value for name, value in batch.items()
                if name not in composition.places}
    else:
        known = {name for name in composition.handed if name in sources}
        data = {name: composition.fixed[name] for name in composition.handed
                if name in known or not known}

    return data


def rule_of(
    composition: Composition, joint: Any, batch: Mapping[str, Any],
    data: Mapping[str, torch.Tensor]
) -> Rule:
    """
    固定するものと求め直すものを決める関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Any
        学習したモデルと求めた値
    batch: Mapping[str, Any]
        学習用の 1 回分の値
    data: Mapping[str, torch.Tensor]
        測ったデータの, 名前から値

    Returns
    ----------
    rule: Rule
        決まり

    Raises
    ----------
    Unsolvable
        求め直せない場合
    """
    settings = composition.settings
    if composition.remake is not None:
        raise Unsolvable(REASONS["remade"])
    codes = codes_of(composition, joint, batch, data)
    lined = {*composition.each_names, *composition.paired}
    unknowns = [*settings["unknowns"]]
    if settings["models"]:
        # モデルと一緒に働く値 (記号の表など) は, 固定するモデルに合わせて決ま
        # ったものなので, 測る物ごとの値, 学んだモデルに渡して選ぶ値, 使うと書
        # いた値だけを求め直す
        designed = designed_values(composition, data)
        wanted = lined | designed | told_values(composition, data) | {
            name for code in codes.values() for name in code.axes
        }
        chosen = [name for name in unknowns if name in wanted]
        # 使う値に書いても求め直せない課題では, 書くことを勧めない
        reason = None if chosen and designed.issuperset(chosen) else (
            fitted_reason(composition, chosen or unknowns, data)
        )
        if reason is not None or not chosen:
            raise Unsolvable(reason or REASONS["part"].format(
                name="、".join(unknowns)
            ))
        unknowns = chosen
    solved = frozenset(unknowns)

    # 求め直す値を使う式だけを残す. 固定するモデルだけを動かす式は使わない
    reached = {name: composition.uses(term.formula)
               for name, term in composition.terms.items()}
    terms = [name for name, term in composition.terms.items()
             if reached[name] & solved
             and (term.moves is None or solved & {*term.moves})]
    used = frozenset().union(*(reached[name] for name in terms))
    used |= written_in(composition, starts_of(settings["unknowns"], solved))

    # 測る式と使う値は, 渡す測定だけで計算できるものを残す. 正解の形と比べる式
    # などのために, 新しい物では分からないものを渡させない
    inputs = [name for name in data if name in used]
    missing = {*data} - {*inputs}
    measures = {name: composition.uses(formula)
                for name, formula in composition.measures.items()}
    uses = {name: composition.uses(formula)
            for name, formula in use_formulas(composition)}
    measures, uses = ({name: names for name, names in part.items()
                       if not names & missing} for part in (measures, uses))
    used = used.union(*measures.values(), *uses.values())
    used |= frozenset(constants_in(composition, used))
    numbers = [name for name in plain_numbers(settings["constants"])
               if name in used]
    if not inputs and not numbers:
        raise Unsolvable(REASONS["nothing"])
    rule = Rule(
        tuple(unknowns), tuple(name for name in settings["unknowns"]
                               if name not in solved and name in used),
        tuple(inputs), tuple(numbers),
        {name: code for name, code in codes.items()
         if name in inputs and {*code.axes} <= solved},
        tuple(name for name in unknowns if name in lined), tuple(terms),
        tuple(measures), tuple(uses), used
    )

    return rule


def designed_values(
    composition: Composition, data: Iterable[str]
) -> frozenset:
    """
    測定で学んだモデルに渡して, 条件に合うように選ぶ値を返す関数

    測った表で寸法からたわみを当てるモデルを学び, たわみが上限を超えない寸法を選
    ぶ課題など. モデルは寸法とたわみの関係そのものなので, 固定したまま上限だけを
    変えて選び直せる. 方程式だけから学ぶモデルは, 選んだ値の近くでしか合ってい
    ないことがあるので, 測定で学んだモデルと, 学習でも固定したモデルに限る

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        測ったデータの名前

    Returns
    ----------
    designed: frozenset
        求める値の名前
    """
    models = composition.settings["models"]
    reached = [composition.uses(term.formula)
               for term in composition.terms.values()]
    calls: dict[str, set] = {}
    for tree in trees_of(composition):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Name
            ) and node.func.id in models:
                items = [*node.args, *(word.value for word in node.keywords)]
                for name in frozenset().union(*(
                    composition.reached(item) for item in items
                )):
                    calls.setdefault(name, set()).add(node.func.id)
    designed = []
    for name in composition.settings["unknowns"]:
        apart = [names for names in reached if name not in names]
        measured = {*data} & frozenset().union(*(
            names for names in reached if name in names
        ))
        known = {key for key, item in models.items() if item.get("frozen")}
        known |= {key for key in models for names in apart
                  if key in names and names & {*data}}
        if not measured and name in calls and calls[name] <= known:
            designed.append(name)

    return frozenset(designed)


def fitted_reason(
    composition: Composition, solved: Iterable[str], data: Iterable[str]
) -> Optional[str]:
    """
    測定に合わせる式が, 求め直す値を使わずにモデルだけを使う課題の, 求め直せな
    い理由を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    solved: Iterable[str]
        求め直す値の名前
    data: Iterable[str]
        測ったデータの名前

    Returns
    ----------
    reason: Optional[str]
        理由 (そのような式が無ければ None)
    """
    models = composition.settings["models"]
    for name, term in composition.terms.items():
        reached = composition.uses(term.formula)
        if reached & {*data} and reached & {*models} and not (
            reached & {*solved}
        ):
            return REASONS["field"].format(term=name, name="、".join(
                key for key in models if key in reached
            ))

    return None


def codes_of(
    composition: Composition, joint: Any, batch: Mapping[str, Any],
    data: Mapping[str, torch.Tensor]
) -> dict[str, Code]:
    """
    求める値の行を選ぶだけに使う番号のデータを見つける関数

    部品の番号などは, 新しい物では学習に無い番号になる. 値の行を選ぶだけの番号
    なら, 付け直しても答えは変わらない. 番号を逆の順に付け替え, 値の行も逆に並
    べて, 式の値が変わらないかで確かめる (決まった重さの表なども同じ番号で選ぶ
    なら変わる)

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Any
        学習したモデルと求めた値
    batch: Mapping[str, Any]
        学習用の 1 回分の値
    data: Mapping[str, torch.Tensor]
        測ったデータの, 名前から値

    Returns
    ----------
    codes: dict[str, Code]
        番号のデータの名前から Code. モデルの無い課題では, 値の行を選ぶだけでな
        い番号は入れない (学習にあった番号の物だけを測り直せる)

    Raises
    ----------
    Unsolvable
        モデルのある課題で, 番号をほかにも使っている場合
    """
    spots: dict[str, dict[str, int]] = {}
    learned = {*composition.settings["models"], *composition.places,
               *composition.settings["unknowns"]}
    for tree in trees_of(composition):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript) or not isinstance(
                node.value, ast.Name
            ) or node.value.id not in composition.settings["unknowns"]:
                continue
            for axis, item in enumerate(items_of(node)):
                # モデルの答えから選ぶ番号は, 測る物の番号ではない
                used = composition.reached(item)
                found = used & {*data}
                if len(found) == 1 and not used & learned:
                    spots.setdefault(next(iter(found)), {}).setdefault(
                        node.value.id, axis
                    )
    # 順番や番号を求める値は, 範囲を直した値を持たない
    codes: dict[str, Code] = {}
    if composition.searched:
        return codes
    for name, axes in spots.items():
        for first in (0, 1):
            code = Code(first, axes)
            if is_renamable(composition, joint, batch, name, data[name],
                            code):
                codes[name] = code
                break
        if name not in codes and composition.settings["models"]:
            raise Unsolvable(REASONS["numbered"].format(
                data=name, name="、".join(axes)
            ))

    return codes


def is_renamable(
    composition: Composition, joint: Any, batch: Mapping[str, Any],
    name: str, value: torch.Tensor, code: Code
) -> bool:
    """
    番号を付け替えても, 式の値が変わらないかを返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Any
        学習したモデルと求めた値
    batch: Mapping[str, Any]
        学習用の 1 回分の値
    name: str
        番号のデータの名前
    value: torch.Tensor
        番号
    code: Code
        始めの番号と, 番号で選ぶ値の軸

    Returns
    ----------
    renamable: bool
        変わらなければ True
    """
    scaled = scaled_of(joint.unknowns)
    sizes = {scaled[key].shape[axis] if axis < scaled[key].ndim else 0
             for key, axis in code.axes.items()}
    count, last = max(sizes), code.first + max(sizes) - 1
    if len(sizes) > 1 or not value.numel() or value.is_complex() or bool(
        (value != value.round()).any()
    ) or int(value.min()) < code.first or int(value.max()) > last or (
        count < 2
    ):
        return False
    swapped = {name: code.first + last - value}
    turned = {**scaled, **{key: scaled[key].flip(axis)
                           for key, axis in code.axes.items()}}
    try:
        before = parts_of(composition, joint, batch, {}, scaled)
        after = parts_of(composition, joint, batch, swapped, turned)
    except (FormulaError, IndexError, RuntimeError):
        return False
    renamable = all(
        abs(after[key] - item) <= CLOSE * max(abs(item), abs(after[key]))
        for key, item in before.items()
    )

    return renamable


def scaled_of(unknowns: Any) -> dict[str, torch.Tensor]:
    """
    答えにした組の, 範囲を直した値を返す関数

    Parameters
    ----------
    unknowns: Any
        求めた値 (組を並べた Team でもよい)

    Returns
    ----------
    scaled: dict[str, torch.Tensor]
        名前から値
    """
    leader = getattr(unknowns, "leader", None)
    scaled = {
        name: value.detach() if leader is None
        else value.detach()[int(leader)]
        for name, value in unknowns.scaled.items()
    }

    return scaled


def parts_of(
    composition: Composition, joint: Any, batch: Mapping[str, Any],
    swapped: Mapping[str, torch.Tensor], scaled: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """
    データと求める値を替えて, 式ごとの値を計算する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Any
        学習したモデルと求めた値
    batch: Mapping[str, Any]
        学習用の 1 回分の値
    swapped: Mapping[str, torch.Tensor]
        替えるデータ
    scaled: Mapping[str, torch.Tensor]
        範囲を直した求める値

    Returns
    ----------
    parts: dict[str, float]
        式の名前から値
    """
    values = {**batch, **swapped}
    if isinstance(batch, Batch):
        values = batch.renewed(values)
    joint.eval()
    with torch.set_grad_enabled(composition.sloped):
        scope = composition.scope(joint, values,
                                  composition.generator("valid"), scaled)
        parts = {name: float(value.detach())
                 for name, value in composition.losses(scope).items()}

    return parts


def trees_of(composition: Composition) -> Iterator[ast.AST]:
    """
    学習で使う全ての式の構文木を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行

    Returns
    ----------
    trees: Iterator[ast.AST]
        小さくする式と満たす式, 途中の量, 繰り返しの式
    """
    for term in composition.terms.values():
        yield term.formula.tree
    yield from composition.book.rows.values()
    for loop in composition.book.loops.values():
        yield from (*loop.starts.values(), *loop.nexts.values())


def told_values(
    composition: Composition, data: Iterable[str]
) -> frozenset:
    """
    学習の後に使う値に, そのまま書いた求める値を返す関数

    モデルやデータと一緒に使う値は, 新しいデータで計算する式の一部なので除く

    Parameters
    ----------
    composition: Composition
        並べた行
    data: Iterable[str]
        測ったデータの名前

    Returns
    ----------
    told: frozenset
        求める値の名前
    """
    others = {*data, *composition.places, *composition.settings["models"]}
    reached = [composition.uses(formula)
               for _, formula in use_formulas(composition)]
    told = frozenset().union(*(
        names for names in reached if not names & others
    )) & {*composition.settings["unknowns"]}

    return told


def starts_of(
    unknowns: Mapping[str, Mapping], solved: Iterable[str]
) -> list[str]:
    """
    求め直す値の始めの値に書いた式を返す関数

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        求める値の設定
    solved: Iterable[str]
        求め直す値の名前

    Returns
    ----------
    texts: list[str]
        式
    """
    texts = [unknowns[name]["start"] for name in solved
             if isinstance(unknowns[name].get("start"), str)]

    return texts


def written_in(
    composition: Composition, texts: Iterable[str]
) -> frozenset:
    """
    文字で書いた式に関わる名前を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    texts: Iterable[str]
        式

    Returns
    ----------
    names: frozenset
        名前
    """
    rows = Book(rows={str(index): text for index, text in enumerate(texts)})
    names = frozenset().union(*(
        composition.reached(tree) for tree in rows.rows.values()
    ))

    return names


def constants_in(
    composition: Composition, used: Iterable[str]
) -> frozenset:
    """
    決まった値の式が使う, ほかの決まった値の名前を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    used: Iterable[str]
        使う名前

    Returns
    ----------
    names: frozenset
        名前
    """
    texts = Book(rows={
        name: item for name, item
        in composition.settings["constants"].items() if isinstance(item, str)
    })
    names = frozenset().union(*(
        texts.reach(name) for name in used if name in texts.rows
    ))

    return names


def plain_numbers(constants: Mapping[str, Any]) -> list[str]:
    """
    数か, 短い数の並びで書いた決まった値の名前を返す関数

    Parameters
    ----------
    constants: Mapping[str, Any]
        決まった値の設定

    Returns
    ----------
    names: list[str]
        画面で書き直せる値の名前 (式で書いた値は, 元の数の方を書き直す)
    """
    names = [name for name, item in constants.items()
             if 0 < count_numbers(item) <= MOST_NUMBERS]

    return names


def count_numbers(item: Any) -> int:
    """
    数か数の並びに入っている数の個数を返す関数

    Parameters
    ----------
    item: Any
        決まった値の設定

    Returns
    ----------
    count: int
        個数. 数でないものが入っていれば, 決めた上限より大きい数
    """
    if isinstance(item, (list, tuple)):
        count = sum(count_numbers(part) for part in item)
    elif isinstance(item, (int, float)) and not isinstance(item, bool):
        count = 1
    else:
        count = MOST_NUMBERS + 1

    return count


def networks_of(
    composition: Composition, joint: Any, used: Iterable[str]
) -> dict[str, nn.Module]:
    """
    固定するモデルを, 定義と重みで残せる形にして返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Any
        学習したモデルと求めた値
    used: Iterable[str]
        使う名前

    Returns
    ----------
    networks: dict[str, nn.Module]
        名前から, 定義を持つモデル

    Raises
    ----------
    Unsolvable
        残せないモデルがある場合
    """
    networks = {}
    for name, item in composition.settings["models"].items():
        if name not in used:
            continue
        try:
            networks[name] = left_network(name, joint.callables[name], item)
        except FormulaError as error:
            raise Unsolvable(str(error)) from error

    return networks


def solved_of(
    composition: Composition, rule: Rule, name: str, value: torch.Tensor
) -> dict:
    """
    求め直す値 1 つの, 一覧に書く中身を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    rule: Rule
        決まり
    name: str
        値の名前
    value: torch.Tensor
        学習で求めた値

    Returns
    ----------
    item: dict
        name, shape (渡す測定で長さが決まる軸は null), codes (その軸の番号から,
        番号のデータの名前と始めの番号), each (データの 1 件ごとに求めるか)
    """
    shape: list[Optional[int]] = [*value.shape]
    codes = {}
    for source, code in rule.codes.items():
        if name in code.axes:
            axis = code.axes[name]
            shape[axis] = None
            codes[str(axis)] = {"input": source, "first": code.first}
    each = name in rule.grows
    if each:
        shape[0] = None
    item = {"name": name, "shape": shape, "codes": codes, "each": each}

    return item


def levels_of(
    composition: Composition, rule: Rule, run_dir: Union[str, Path]
) -> list[dict]:
    """
    求め直した結果と比べる, 学習の後の式の値を並べる関数

    Parameters
    ----------
    composition: Composition
        並べた行
    rule: Rule
        決まり
    run_dir: Union[str, Path]
        実験のディレクトリ (評価の表 terms に, 式の値が書いてある)

    Returns
    ----------
    levels: list[dict]
        式ごとの name, value, measured (測定を使って小さくする式か), worst (最
        も大きく破った量), worst_share (その割合)
    """
    found = {row["name"]: row for row in next(
        item for item in load_evaluations(run_dir) if item["name"] == "terms"
    )["rows"]}
    levels = [{
        "name": name,
        "measured": composition.terms[name].formula.relation is None and bool(
            composition.uses(composition.terms[name].formula)
            & {*rule.inputs}
        ),
        **{key: found[name][key] for key in ("value", "worst", "worst_share")}
    } for name in rule.terms]

    return levels


def settings_of(composer: "Composer", rule: Rule) -> dict:
    """
    求め直すときの config を作る関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    rule: Rule
        決まり

    Returns
    ----------
    settings: dict
        学習の設定と, モデルを固定し, 求め直す値と使う式だけを残した compose
    """
    cfg = composer.experiment.cfg
    written = plain(cfg["compose"])
    settings = {key: plain(cfg[key]) for key in PARTS if cfg.get(key)}
    # 続きから始める設定は, 別の学習のファイルを指す
    trainer = settings["trainer"]
    trainer["resume_from"] = None
    trainer["init_weights"] = {**(trainer.get("init_weights") or {}),
                               "path": None}
    size = (cfg.get("data") or {}).get("batch_size")
    settings["data"] = {} if size is None else {"batch_size": int(size)}

    compose = {key: value for key, value in written.items()
               if key not in ("unknowns", "models", "terms", "measures",
                              "uses", "best")}
    for key in ("places", "constants", "values"):
        compose[key] = {name: item for name, item
                        in (written.get(key) or {}).items()
                        if name in rule.used}
    compose["loops"] = {
        name: item for name, item in (written.get("loops") or {}).items()
        if rule.used & {*item["state"]}
    }
    compose["unknowns"] = {name: written["unknowns"][name] or {}
                           for name in rule.solved}
    compose["models"] = {
        name: {**{key: item for key, item in (row or {}).items()
                  if key in ("inputs", "outputs")}, "frozen": True}
        for name, row in (written.get("models") or {}).items()
        if name in rule.used
    }
    compose["terms"] = {name: dict(written["terms"][name])
                        for name in rule.terms}
    for item in compose["terms"].values():
        if item.get("moves") is not None:
            item["moves"] = [name for name in item["moves"]
                             if name in rule.solved]
    for key, names in (("measures", rule.measures), ("uses", rule.uses)):
        compose[key] = {name: written[key][name] for name in names}
    best = written.get("best")
    if best is not None and (best in rule.measures or best in rule.terms):
        compose["best"] = best
    # 残さない式の値では, 最良の時点を選べない
    kept = {"loss", *rule.terms, *rule.measures}
    for key in ("monitor", "monitor_tiebreak"):
        name = trainer.get(key)
        if name is not None and name.partition("/")[2] not in kept:
            trainer[key] = None
            if key == "monitor":
                trainer["mode"] = "min"
    settings["compose"] = {key: value for key, value in compose.items()
                           if value not in ({}, None)}

    return settings
