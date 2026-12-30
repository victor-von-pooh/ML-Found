# 学習の後に使う値 (compose.uses) を, 学習のコードが無くても計算できる形で実験
# に残す部分. 使う値ごとの定義 (ML-ModelControl の定義のバージョン 4) と, 全体
# で 1 つの重みを書く. 書けない値は, 後で画面が伝えられるように理由を残す
import ast
from functools import partial
from logging import Logger
from pathlib import Path
import shutil
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence
import zipfile

import numpy as np
import torch
from torch import nn

from ml_found.compose.checks import untouched
from ml_found.compose.laws import Law
from ml_found.compose.pieces import replaced
from ml_found.compose.sequences import Padded
from ml_found.compose.shape_only import without_shapes, written_of
from ml_found.compose.sounds import sound_form
from ml_found.compose.takes import handed_over
from ml_found.compose.tuning import (
    WithoutLora, lora_given, merged_lora, untuned
)
from ml_found.compose.uses import (
    COUNT, COUPLED, DATA, DRAWN, FACTORS, FIXED, GATHERED, RESHAPED, TRIED,
    Draws, Part, Use, Viewer, changed_axes, is_same, resized
)
from ml_found.experiment.results import write_json_file
from ml_modelcontrol import (
    build_model, dump_spec, save_hub_settings, validate
)
from ml_modelcontrol.formula.compute import Formula
from ml_modelcontrol.formula.syntax import (
    DRAWS, FormulaError, normal_name, parse_formula
)

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer

# 実験の中の置き場所と, 使う値の一覧, 重みのファイルの名前
PLACE, INDEX, WEIGHTS = "formulas", "index.json", "weights.pt"

# 一覧の形のバージョン
INDEX_FORMAT_VERSION = 1

# 確かめるときに引く乱数の種と, 同じとみなす差の割合. 同じ機器で同じ計算をする
# ので, 丸めの分だけを許す
CHECK_SEED, CLOSE = 0, 1e-5

# 書き出さない理由 (画面に出る文)
REASONS = {
    "fixed": (
        "新しいデータや座標から計算する値ではありません。答えは、"
        "学習の結果で見られます。"
    ),
    "remade": (
        "学習のスクリプトが、式に渡す前にデータを作り替えています。"
        "その計算は式に書いていないので、"
        "新しいデータでは計算できません。"
    ),
    "rows": (
        "1 件ごとに行の数が違うデータ (グラフの頂点や、"
        "長さの違う列など) を使う式は、"
        "まだ新しいデータで計算できません。"
    ),
    "paired": (
        "求める値 {name} は、学習用の件と 1 つずつ対応しているので、"
        "新しいデータでは計算できません。"
    ),
    "whole": (
        "全ての件を一度に渡して計算する値なので、"
        "新しいデータでは計算できません。"
    ),
    "model": (
        "モデル {name} は、"
        "部品をつないだ定義から組み立てたものではないので、"
        "定義を残せません。"
    ),
    "unnamed": (
        "データ {name} の、データセットの中の名前が分からないので、"
        "ファイルで渡せる形に残せません。"
    ),
    "changed": (
        "残した定義で計算した値が、学習のときの値と違いました。"
        "間違った答えを出さないように、定義を残していません。"
    )
}


class Unportable(FormulaError):
    # 使う値を書き出せない理由
    pass


def save_formulas(viewer: Viewer, composer: "Composer") -> None:
    """
    使う値ごとの定義と, 重みと, 書けなかった理由を実験に残す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    None
    """
    place = Path(composer.experiment.run_dir) / PLACE
    if place.exists():
        shutil.rmtree(place)
    try:
        write_formulas(viewer, composer, place)
    except Exception as error:
        # ディスクの空きが足りないときなども, 終わった学習の結果は残す. 途中ま
        # で書いたものは, 読む側が間違えないように消す
        shutil.rmtree(place, ignore_errors=True)
        composer.logger.warning(
            "使う値を、新しいデータで計算できる形に残せませんでした: "
            f"{type(error).__name__}: {error}", exc_info=True
        )


def write_formulas(viewer: Viewer, composer: "Composer", place: Path) -> None:
    """
    使う値ごとの定義と, 重みと, 書けなかった理由を書く関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    composer: Composer
        学習を終えた Composer
    place: Path
        書くディレクトリ (無いもの)

    Returns
    ----------
    None
    """
    # 正解と比べた値を見分ける部分は, 見本の図を描く部分を通してこのファイルを読む
    # ので, 使うときに読む
    from ml_found.compose.truths import (
        add_truth, read_lengths, read_paired
    )

    place.mkdir()
    save_settings(viewer, place, composer.logger)
    sources = sources_of(composer.experiment)
    tables = tables_of(composer.experiment)
    lengths = read_lengths(composer.experiment, sources)
    paired = read_paired(composer.experiment)
    items, state = [], {}
    for index, (name, use) in enumerate(viewer.uses.items(), 1):
        item = {"name": name, "formula": use.formula.text, "spec": None,
                "reason": None, "sound": None, "rates": None}
        try:
            with untouched(viewer.joint):
                handed = handed_over(viewer, name) if use.takes else None
                spec, weights = portable(
                    viewer, name, sources, place, tables=tables
                ) if handed is None else portable(
                    handed.viewer, name, borrowed(use.takes, sources), place,
                    handed.seen
                )
        except Exception as error:
            # 書けなくても, 終わった学習の結果は残す. 理由の分からないエラー
            # は, 起きた場所もログに書く
            known = isinstance(error, FormulaError)
            item["reason"] = str(error) if known else (
                f"{type(error).__name__}: {error}"
            )
            if item["reason"] == REASONS["fixed"]:
                # 1 つに決まった答えは, 残せなくても困らないので注意にしない
                composer.logger.info(f"使う値「{name}」は、{item['reason']}")
            else:
                composer.logger.warning(
                    f"使う値「{name}」は、新しいデータで計算できる形に残せま"
                    f"せんでした: {item['reason']}", exc_info=not known
                )
        else:
            item["spec"] = f"{index}.yaml"
            add_columns(spec, use.takes or {}, sources)
            if handed is None:
                # 途中の値を直に渡す値は, 正解のあるデータの件を受け取らない
                add_truth(spec, viewer, use.formula, sources, lengths, paired)
            dump_spec(spec, place / item["spec"])
            state.update(weights)
            if handed is not None and handed.samples:
                write_samples(place / f"{index}_takes.npz", handed.samples)

            # 答えを音として書き, 周波数の違う音を渡されたら気付けるように残す.
            # 途中の値に渡す音のファイルは, 読み方を借りるデータの周波数で読む
            value, known = spec["outputs"]["value"], (
                viewer.composition.sample_rates
            )
            item["sound"] = sound_form(viewer, name, value["shape"][1:],
                                       value["dtype"])
            read = {key: use.takes.get(key, key) for key in spec["inputs"]}
            item["rates"] = {key: known[data] for key, data in read.items()
                             if data in known} or None
        items.append(item)
    if state:
        torch.save(state, place / WEIGHTS)
    # 読む側が書きかけを読まないように, 一覧は最後に書く
    write_json_file(place / INDEX, {
        "format_version": INDEX_FORMAT_VERSION,
        "weights": WEIGHTS if state else None, "formulas": items
    })


def sources_of(experiment: Any) -> dict:
    """
    式の名前から, データセットの中の名前を返す関数

    Parameters
    ----------
    experiment: Any
        実験 (config の data.names に, 式の名前からデータの中の名前がある)

    Returns
    ----------
    sources: dict
        名前の組 (書いていなければ空). 前後の何行かの値を並べた名前のように, 列
        が何本もあれば, 列の名前の並び. 写真などの前後の行の値なら, of (元の値の,
        データセットの中の名前) と rows (並べる行がどの件かの列の並び) の辞書
    """
    sources = data_settings(experiment, "names")

    return sources


def tables_of(experiment: Any) -> dict[str, dict]:
    """
    式の名前から, 何の表の 1 行ごとの値かを返す関数

    1 件が表の何行かになるデータ (グラフの頂点と辺など) では, どの表の行を選んで
    渡すかと, 番号がどの表の行を指すかが, 値だけからは分からない

    Parameters
    ----------
    experiment: Any
        実験 (config の data.tables に, 式の名前から table と points_to がある)

    Returns
    ----------
    tables: dict[str, dict]
        名前から, table (表の名前) と, 番号なら points_to (指す表の名前). 書いて
        いなければ空
    """
    tables = data_settings(experiment, "tables")

    return tables


def data_settings(experiment: Any, key: str) -> dict:
    """
    config の data に書いた, 式の名前ごとの設定を返す関数

    Parameters
    ----------
    experiment: Any
        実験
    key: str
        data の中の項目の名前

    Returns
    ----------
    settings: dict
        式の名前から, 書いてある値 (書いていなければ空)
    """
    data = (getattr(experiment, "cfg", None) or {}).get("data") or {}
    written = data.get(key) if isinstance(data, Mapping) or hasattr(
        data, "get"
    ) else None
    settings = {str(name): plain_source(item)
                for name, item in (written or {}).items()}

    return settings


def plain_source(source: Any) -> Any:
    """
    データセットの中の名前を, 定義に書ける文字と並びと辞書にする関数

    Parameters
    ----------
    source: Any
        config に書いた名前か, 名前の並びか, それを値に持つ辞書

    Returns
    ----------
    plain: Any
        同じ形の, 文字とリストと辞書
    """
    if isinstance(source, Mapping):
        plain: Any = {str(key): plain_source(value)
                      for key, value in source.items()}
    elif isinstance(source, Sequence) and not isinstance(source, str):
        plain = [str(column) for column in source]
    else:
        plain = str(source)

    return plain


def borrowed(takes: Mapping, sources: Mapping[str, Any]) -> dict:
    """
    測った値を渡す値の, 式の名前からデータセットの中の名前を返す関数

    Parameters
    ----------
    takes: Mapping
        渡す名前から, 読み方を借りるデータの名前 (配列か表で渡すなら None)
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前

    Returns
    ----------
    found: dict
        名前の組. 配列か表で渡すなら, データセットを使わないので空

    Raises
    ----------
    Unportable
        読み方を借りるデータの, データセットの中の名前が分からない場合
    """
    files = {name: source for name, source in takes.items() if source}
    if not files:
        return {}
    unknown = [source for source in files.values() if source not in sources]
    if unknown:
        raise Unportable(REASONS["unnamed"].format(name="、".join(unknown)))
    found = {**sources, **{name: sources[source]
                           for name, source in files.items()}}

    return found


def add_columns(
    spec: dict, takes: Mapping, sources: Mapping[str, Any]
) -> None:
    """
    配列か表で渡す名前のうち, データの値をそのまま使うものの, データセットの中の名
    前を定義の ui に足す関数

    文字の列は, 種類に付けた番号で学習する. 推論パッケージを作る側が, 列の種類の名
    前を探して, 番号の代わりに名前でも渡せるようにするために使う

    Parameters
    ----------
    spec: dict
        定義 (書き足す)
    takes: Mapping
        渡す名前から, 読み方を借りるデータの名前 (配列か表で渡すなら None)
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前

    Returns
    ----------
    None
    """
    columns = {name: sources[name] for name in spec["inputs"]
               if name in takes and takes[name] is None
               and isinstance(sources.get(name), str)}
    if columns:
        spec["ui"] = {**(spec.get("ui") or {}), "columns": columns}


def write_samples(path: Path, samples: Mapping[str, np.ndarray]) -> None:
    """
    渡す値の見本を, 名前ごとの配列として書く関数

    Parameters
    ----------
    path: Path
        書くファイル (.npz)
    samples: Mapping[str, np.ndarray]
        名前から, 先頭に件を並べた配列

    Returns
    ----------
    None
    """
    # np.savez は引数の名前で配列を受け取り, file などの名前とぶつかるので, 同じ
    # 形のファイルを自分で書く
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as file:
        for name, value in samples.items():
            with file.open(f"{name}.npy", "w") as target:
                np.lib.format.write_array(target, value, allow_pickle=False)


def save_settings(viewer: Viewer, place: Path, logger: Logger) -> None:
    """
    公開のモデルの設定のファイルを, 定義の隣に写す関数

    配布元に届かない PC でも, 残した定義からモデルを組み立てられるようにする

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    place: Path
        定義を書くディレクトリ
    logger: Logger
        ログを書くもの

    Returns
    ----------
    None
    """
    specs = {name: getattr(network, "spec", None)
             for name, network in viewer.joint.callables.items()}
    missing = save_hub_settings({"models": {
        name: {"spec": spec} for name, spec in specs.items()
        if isinstance(spec, dict)
    }}, place)
    if missing:
        logger.warning(
            f"公開のモデル {'、'.join(missing)} の設定のファイルがこの PC に"
            "見つからず、実験に写せませんでした。学習した結果を新しいデータで使"
            "うときは、配布元に接続できる PC で使ってください。"
        )


def portable(
    viewer: Viewer, name: str, sources: Mapping[str, Any], place: Path,
    seen: Mapping[str, Mapping] = MappingProxyType({}),
    tables: Mapping[str, Mapping] = MappingProxyType({})
) -> tuple[dict, dict]:
    """
    使う値 1 つの定義と重みを作り, 学習のときと同じ値になるかを確かめる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前 (sources_of の結果)
    place: Path
        定義を書くディレクトリ (公開のモデルの設定が写してある)
    seen: Mapping[str, Mapping] = MappingProxyType({})
        測った値を渡す名前から, 学習で見た値の範囲
    tables: Mapping[str, Mapping] = MappingProxyType({})
        式の名前から, 何の表の 1 行ごとの値か (tables_of の結果)

    Returns
    ----------
    spec: dict
        定義
    weights: dict
        定義に要る重み (名前から tensor)

    Raises
    ----------
    FormulaError
        書き出せない場合 (文は, 画面に出す理由)
    """
    formula, table = viewer.uses[name].formula, viewer.uses[name].table
    composition = viewer.composition
    kind = viewer.kind(formula)
    if kind == FIXED:
        raise Unportable(REASONS["fixed"])
    if composition.remake is not None and kind == DATA:
        raise Unportable(REASONS["remade"])

    # 学習用の件ごとに決めた値は, 新しいデータの件には対応しない
    used = composition.uses(formula)
    paired = [name for name in composition.paired if name in used]
    if paired and kind == DATA:
        raise Unportable(REASONS["paired"].format(name="、".join(paired)))

    # 確かめに使う何件か (座標は範囲の中の無作為な点) と, 名前の値
    rows, count = rows_of(viewer, kind)
    tables = tables if kind == DATA and table is not None else {}
    if kind == DATA and has_lines(viewer, used, tables):
        raise Unportable(REASONS["rows"])
    try:
        axis = viewer.item_axis(Part(name, formula, kind), rows, count, True)
    except FormulaError:
        # 件ごとに決まる値かは学習の前に確認してあるので, ここで止まるのは,
        # 全ての件を一度に渡す課題だけ
        if kind == DATA and viewer.whole:
            raise Unportable(REASONS["whole"])
        raise
    if kind == DATA and count == 1 and not viewer.loose:
        axis = lone_row_axis(viewer, formula)
    scope = viewer.scope(viewer.picked(rows, torch.arange(count)), count,
                         torch.Generator().manual_seed(CHECK_SEED))
    # 乱数の形だけに使うデータは, 受け取らない式に書き換える. 測った値を渡すと書
    # いた名前は, 書いたとおりに受け取る
    written = without_shapes(viewer, formula, viewer.given()) if (
        kind == DATA and not tables and not seen
    ) else written_of(viewer, formula)
    used = written.used

    # 件に依らず毎回渡す表は, 1 行を 1 件とみなす式でだけ, 新しいデータにする. 入
    # 力はデータの並びの順に書く
    names = sorted(viewer.given(), key=[
        *map(normal_name, viewer.data.tensors)
    ].index) if kind == DATA else composition.places
    given = {key: scope.values[key] for key in names if key in used}
    fixed = {key: scope.values[key] for key in (
        *composition.fixed, *composition.settings["unknowns"]
    ) if key in used and key not in given}

    # 定義と重み. 式で使うものだけを入れる
    laws = {key: network for key, network in viewer.joint.callables.items()
            if key in used and isinstance(network, Law)}
    spec: dict = {"format_version": 4, "name": name,
                  "formula": written.formula.text}
    use, notes = viewer.uses[name], []
    shape = use.shape
    if shape or laws or use.reworded:
        spec["formula"] = ast.unparse(spelled(written.formula.tree, laws))

    # 推論の結果に出す式. 計算の都合で書き換えただけなら, 書いた式を出す
    shown = formula.text if use.reworded or (
        written.left_out and not shape and not laws
    ) else spec["formula"]
    if shape:
        # 立体の表面や平面の形の輪郭は, 満たすかどうかの 0 か 1 でなく, 左右の
        # 差で残す
        notes.append((
            f"{formula.text} の左右の差. 条件を満たす側 ({shape.whole}の中) で"
            "負になる",
            "答えは、条件の左右の差です。負の所が、条件を満たす側 "
            f"({shape.whole}の中) です。"
        ))
    if written.left_out:
        notes.append((
            f"{', '.join(written.left_out)} は, 乱数の形を決めるためだけに使う"
            "ので, 受け取らない",
            f"{'、'.join(written.left_out)} は、乱数の形を決めるためだけに式に"
            "あるので、値は使いません。"
        ))
    value = viewer.value(formula, scope)
    if axis:
        # 繰り返しの全ての回の値などは, 件が先頭に並ばない. 推論の段階は先頭を件
        # とみなすので, 件の軸を先頭に移した式にして残す
        value = value.movedim(axis, 0)
        spec["formula"] = rows_first(spec["formula"], axis, value.ndim)
        sizes = " x ".join(map(str, value.shape[1:]))
        notes.append((
            f"{formula.text} の {axis + 1} 番目の軸に件が並ぶので, 件を先頭に"
            f"移した値. 1 件の形は {sizes} で, ほかの軸の順は変わらない",
            f"式の値は {axis + 1} 番目の軸に件が並ぶので、件を先頭に移していま"
            f"す。1 件の答えの形は {sizes} で、ほかの軸の順は変わりません。"
        ))
    if notes:
        spec["description"] = ". ".join(text for text, _ in notes)
    spec["inputs"] = {
        key: {**input_of(key, value, composition.places, sources),
              **({"seen": seen[key]} if key in seen else {}),
              **tables.get(key, {})}
        for key, value in given.items()
    }
    networks, spec["models"] = models_of(viewer, used - {*laws})
    spec["fixed"] = {key: fixed_of(value) for key, value in fixed.items()}
    models = composition.settings["models"]
    spec["values"] = {
        key: text if not laws else ast.unparse(spelled(
            parse_formula(text, models, mixed=True), laws
        )) for key, text in written.values.items() if key in used
    }
    spec["loops"] = {key: item for key, item in written.loops.items()
                     if used & {*item["state"]}}
    spec["needs"] = [need for need, needed in (
        ("generator", bool(used & {*DRAWS})),
        ("count", COUNT in used and COUNT not in fixed)
    ) if needed]
    weights = weights_of(networks)
    weights.update({f"fixed.{key}": value.detach().cpu().clone()
                    for key, value in fixed.items()
                    if isinstance(value, torch.Tensor)})

    # 書いた定義だけで計算し直し, 学習のコードで計算した値と比較
    spec["outputs"] = {"value": {"shape": [2, *value.shape[1:]],
                                 "dtype": type_text(value)}}
    if tables:
        spec["outputs"]["value"]["table"] = table

    # 推論の結果の文と図に出す, 書いた式と図の軸と値の説明と, 1 件の答えから形の
    # ファイルを作るときの書き方 (計算には使わない)
    hint = shape_hint(use, value.shape[1:])
    spec["ui"] = {**({"formula": shown} if shown != spec["formula"] else {}),
                  **({"axes": [axis._asdict() for axis in use.axes]}
                     if use.axes else {}),
                  **({"shape": hint} if hint else {}),
                  **({"notes": [text for _, text in notes]}
                     if notes else {})}
    spec = {key: item for key, item in spec.items()
            if item not in ({}, []) or key == "inputs"}
    check_same(spec, weights, given, count, value, place)

    return spec, weights


def weights_of(networks: Mapping[str, nn.Module]) -> dict[str, torch.Tensor]:
    """
    ファイルに書くモデルの重みを, 名前を付けて写す関数

    Parameters
    ----------
    networks: Mapping[str, nn.Module]
        名前からモデル

    Returns
    ----------
    weights: dict[str, torch.Tensor]
        「models.<モデルの名前>.<重みの名前>」から重み (CPU). 入口と出口で同じ重
        みを使う言語モデルのように, 1 つの重みに名前が 2 つあるモデルでは, 2 つ
        の名前が同じテンソルを指す (torch.save は, 同じテンソルを 1 回だけ書く)
    """
    weights = {}
    for name, network in networks.items():
        # keep_vars が無いと, 同じ重みでも名前ごとに別のテンソルになる
        state, copies = network.state_dict(keep_vars=True), {}
        for part, value in state.items():
            if id(value) not in copies:
                copies[id(value)] = value.detach().cpu().clone()
            weights[f"models.{name}.{part}"] = copies[id(value)]

    return weights


def shape_hint(use: Use, size: Sequence[int]) -> dict:
    """
    1 件の答えの配列から, 立体や平面の形のファイルを作るときの書き方を返す関数

    答えは左右の差なので, 値だけからは, 立体か平面の形か, 等しい所を面にするのか中
    の詰まった形にするのかが分からない

    Parameters
    ----------
    use: Use
        使う値
    size: Sequence[int]
        1 件の答えの形

    Returns
    ----------
    hint: dict
        form (surface か outline), relation (比べる記号), cell (x, y, z の順の 1 マ
        スの大きさ). 1 件の答えが座標の範囲全体の図になる式では, cell の代わりに
        axes (x, y, z の順の, 座標の名前と範囲). 形を取り出さない式と, 1 件の答え
        が 1 つの形の配列でない式 (座標の式など) では空
    """
    if use.shape is None:
        return {}
    count = use.shape.size
    size = size[1:] if len(size) == count + 1 and size[0] == 1 else size
    if len(size) != count or min(size) < 2:
        return {}
    placed = {"axes": [
        {"name": axis.name, "low": axis.low, "high": axis.high}
        for axis in use.axes
    ]} if use.axes else {"cell": [*(use.widths or (1,) * count)]}
    hint = {"form": use.shape.key, "relation": use.formula.relation, **placed}

    return hint


def lone_row_axis(viewer: Viewer, formula: Formula) -> int:
    """
    1 件しか無いデータの式の値の, 件が並ぶ軸を返す関数

    繰り返しの全ての回の値は回が先頭に並ぶので, 先頭を件とみなすと, 何件も渡し
    たときに回を件と取り違える. 後ろに, 全て 0 の件と, 元の件を大きくした件と小
    さくした件を足して計算し, 長さが変わる軸を探して, その軸の先頭の値が 1 件だ
    けのときと同じかを確かめる

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    formula: Formula
        データから決まる式

    Returns
    ----------
    axis: int
        軸

    Raises
    ----------
    FormulaError
        何件かを一度に渡すと, 件ごとの値にならない場合
    """

    def value_of(count: int) -> torch.Tensor:
        # 学習の 1 件の後ろに, 足した件を並べて, 始めの count 件で計算した値
        picked = viewer.picked(None, torch.zeros(1, dtype=torch.long))
        return viewer.value(formula, viewer.scope({
            key: torch.cat([value, torch.zeros_like(value), *(
                resized(value, factor) for factor in FACTORS
            )])[:count] for key, value in picked.items()
        }, count, torch.Generator().manual_seed(CHECK_SEED)))

    size = 2 + len(FACTORS)
    with Draws() as few:
        single = value_of(1)
    with Draws() as many:
        value = value_of(size)
    axes = changed_axes(value.shape, single.shape, size)
    if axes is None or len(axes) != 1:
        raise FormulaError((RESHAPED if axes != [] else GATHERED).format(
            unit="件"
        ))

    # 1 件だけのときにも, 何件かのときに先頭の件に使った乱数を渡して比較
    drawn = [(after, changed_axes(after.shape, before.shape, size))
             for after, before in zip(many.values, few.values)]
    with Draws([item.narrow(place[0], 0, 1) if place and len(place) == 1
                else item for item, place in drawn]):
        single = value_of(1)
    if not is_same(value.select(axes[0], 0), single.select(axes[0], 0)):
        raise FormulaError(COUPLED.format(unit="件"))

    return axes[0]


def rows_first(text: str, axis: int, axes: int) -> str:
    """
    値の件の軸を, 先頭に移す式を書く関数

    Parameters
    ----------
    text: str
        式
    axis: int
        件が並ぶ軸
    axes: int
        値の軸の数

    Returns
    ----------
    moved: str
        例: einsum('abc->bac', pos)
    """
    letters = "abcdefghijklmnopqrstuvwxyz"[:axes]
    rest = letters[:axis] + letters[axis + 1:]
    moved = f"einsum('{letters}->{letters[axis]}{rest}', {text})"

    return moved


def spelled(tree: ast.expr, laws: Mapping[str, Law]) -> ast.expr:
    """
    学習で見つけた式の呼び出しを, 見つけた式に書き換える関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (変えない)
    laws: Mapping[str, Law]
        名前から, 見つけた式

    Returns
    ----------
    made: ast.expr
        書き換えた構文木
    """
    made = replaced(tree, partial(spelled, laws=laws))
    called = isinstance(tree, ast.Call)
    name = tree.func if called else tree
    law = laws.get(name.id) if isinstance(name, ast.Name) else None
    if law is not None:
        # 括弧なしで書いた式には, 同じ名前の値が渡る
        rows = dict(zip(law.input_names, made.args)) if called else {}
        made = placed(law.formula.tree, rows)

    return made


def placed(tree: ast.expr, rows: Mapping[str, ast.expr]) -> ast.expr:
    """
    式の中の名前を, 渡した式に書き換える関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (変えない)
    rows: Mapping[str, ast.expr]
        名前から, 替わりに入れる式

    Returns
    ----------
    made: ast.expr
        書き換えた構文木
    """
    made = rows.get(tree.id, tree) if isinstance(tree, ast.Name) else (
        replaced(tree, partial(placed, rows=rows))
    )

    return made


def has_lines(
    viewer: Viewer, used: frozenset, tables: Mapping[str, Mapping]
) -> bool:
    """
    1 件が何行かになり, どの行を渡すかを定義に書けないデータを使うかを返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    used: frozenset
        式の値に関わる名前
    tables: Mapping[str, Mapping]
        式の名前から, 何の表の 1 行ごとの値か (答えの表を書いていなければ空)

    Returns
    ----------
    lines: bool
        長さの違う列を使うなら True. グラフの頂点や辺のように行の数が違うデータ
        では, 使うデータか答えが何の表の行かを書いていなければ True
    """
    given = {key: value for key, value in viewer.data.tensors.items()
             if key in used}
    padded = any(isinstance(value, Padded) for value in given.values())
    written = bool(tables) and all(key in tables for key in given)
    lines = padded or viewer.loose and not written

    return lines


def rows_of(viewer: Viewer, kind: str) -> tuple[Optional[dict], int]:
    """
    確かめに使う座標か件を選ぶ関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    kind: str
        使う値が何から決まるか

    Returns
    ----------
    rows: Optional[dict]
        座標の名前から値 (データの件を使うなら None. どちらも使わなければ空)
    count: int
        件か点の数
    """
    if kind == DATA:
        return None, min(viewer.count, TRIED)
    if kind == DRAWN:
        return {}, TRIED
    generator = torch.Generator().manual_seed(CHECK_SEED)
    rows = {
        name: item["low"] + (item["high"] - item["low"]) * torch.rand(
            TRIED, item["size"], generator=generator
        ) for name, item in viewer.composition.places.items()
    }

    return rows, TRIED


def input_of(
    name: str, value: torch.Tensor, places: Mapping[str, Mapping],
    sources: Mapping[str, Any]
) -> dict:
    """
    定義の入力 1 つを作る関数

    Parameters
    ----------
    name: str
        名前
    value: torch.Tensor
        何件かの値
    places: Mapping[str, Mapping]
        範囲から引く座標
    sources: Mapping[str, Any]
        式の名前から, データセットの中の名前 (sources_of の結果)

    Returns
    ----------
    item: dict
        形 (件の数は 2 とする) と型と, 座標なら学習した範囲, データならデータ
        セットの中の名前
    """
    item = {"shape": [2, *value.shape[1:]], "dtype": type_text(value)}
    if name in places:
        item.update({key: places[name][key] for key in ("low", "high")})
    elif name in sources:
        item["source"] = sources[name]

    return item


def fixed_of(value: Any) -> dict:
    """
    定義の決まった値 1 つを作る関数

    Parameters
    ----------
    value: Any
        数か tensor

    Returns
    ----------
    item: dict
        1 つの数ならそのまま, tensor なら形と型 (中身は重みに入れる)
    """
    if isinstance(value, torch.Tensor):
        item = {"shape": list(value.shape), "dtype": type_text(value)}
    else:
        item = {"value": value}

    return item


def type_text(value: torch.Tensor) -> str:
    """
    型の名前を返す関数

    Parameters
    ----------
    value: torch.Tensor
        値

    Returns
    ----------
    text: str
        float32 のような名前
    """
    text = str(value.dtype).removeprefix("torch.")

    return text


def models_of(
    viewer: Viewer, used: frozenset
) -> tuple[dict[str, nn.Module], dict]:
    """
    式で使うモデルと, その定義を返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    used: frozenset
        式の値に関わる名前

    Returns
    ----------
    networks: dict[str, nn.Module]
        名前からモデル
    items: dict
        名前から, 定義 (spec) と, 渡す名前 (inputs), 出力の名前 (outputs)

    Raises
    ----------
    FormulaError
        定義の無いモデルか, 足した重みを元の重みに足し込めないモデルの場合
    """
    settings = viewer.composition.settings["models"]
    networks, items = {}, {}
    for name, network in viewer.joint.callables.items():
        if name not in used:
            continue
        item = settings.get(name) or {}
        networks[name] = left_network(name, network, item)
        items[name] = {"spec": networks[name].spec, **{
            key: dict(item[key]) if isinstance(item[key], Mapping)
            else list(item[key]) for key in ("inputs", "outputs")
            if item.get(key)
        }}

    return networks, items


def left_network(
    name: str, network: nn.Module, item: Optional[Mapping]
) -> nn.Module:
    """
    学習したモデルを, 定義と重みで残せる形にして返す関数

    Parameters
    ----------
    name: str
        モデルの名前
    network: nn.Module
        学習したモデル
    item: Optional[Mapping]
        models の行

    Returns
    ----------
    network: nn.Module
        定義 (spec) を持つモデル. LoRA で調整したモデルは, 足した重みを元の重み
        に足し込んだ写しで, LoRA を切って呼ぶモデルは, LoRA を付ける前の写し

    Raises
    ----------
    FormulaError
        定義の無いモデルか, 足した重みを元の重みに足し込めないモデルの場合
    """
    if isinstance(network, WithoutLora):
        network = untuned(network)
    spec = getattr(network, "spec", None)
    if not isinstance(spec, dict) or "nodes" not in spec:
        raise Unportable(REASONS["model"].format(name=name))
    if lora_given(item):
        # 定義には LoRA を書けないので, 足した重みを元の重みに足し込む
        try:
            network = merged_lora(name, network)
        except FormulaError as error:
            raise Unportable(str(error)) from error

    return network


def check_same(
    spec: dict, weights: Mapping[str, torch.Tensor],
    given: Mapping[str, torch.Tensor], count: int, expected: torch.Tensor,
    place: Path
) -> None:
    """
    書いた定義と重みだけで計算した値が, 学習のときの値と同じかを確かめる関数

    Parameters
    ----------
    spec: dict
        定義
    weights: Mapping[str, torch.Tensor]
        重み
    given: Mapping[str, torch.Tensor]
        何件かの値
    count: int
        件の数
    expected: torch.Tensor
        学習のコードで計算した値
    place: Path
        定義を書くディレクトリ (公開のモデルの設定が写してある)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        定義を組み立てられないか, 値が違う場合
    """
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]
    if errors:
        raise Unportable("定義を書けませんでした: " + "".join(errors))
    # 重みは全て残したものを使い, 配布元からは読まない. 半分の精度で配られたモ
    # デルでも値が変わらないように, 残した重みの型のまま使う
    model = build_model(spec, load_weights=False, base_dir=place,
                        pretrained=False)
    model.load_state_dict(weights, assign=True)
    model = model.to(expected.device).eval()
    needed = {
        "generator": torch.Generator().manual_seed(CHECK_SEED), "count": count
    }
    with torch.no_grad():
        value = model(**given, **{
            key: needed[key] for key in model.needs
        })
    size = expected.abs().nan_to_num(0.0, 0.0, 0.0).max()
    if value.shape != expected.shape or value.dtype != expected.dtype or (
        not torch.isclose(value, expected, rtol=CLOSE,
                          atol=CLOSE * float(size), equal_nan=True).all()
    ):
        raise Unportable(REASONS["changed"])
