# 学習の結果を実験に残す部分. 式ごとの値, 満たす式を破った量, 求めた値, 学んだ
# モデルの出力の図を書く
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import tempfile
from typing import (
    TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence, Union
)

import torch

from ml_found.compose.definition import Composition
from ml_found.compose.figures import (
    heat_map, numbered, save_uses, write_csv
)
from ml_found.compose.labels import (
    NAMES, NUMBERED, first_number, is_labeled, labeled_columns
)
from ml_found.compose.parts import Unknowns
from ml_found.compose.plan import kind_of
from ml_found.compose.portions import HELD, Weight, load_of
from ml_found.experiment.results import (
    NAME_PATTERN, save_evaluation, save_sample
)
from ml_found.utils.batch import move_to_device
from ml_modelcontrol.formula.book import STEP
from ml_modelcontrol.formula.scope import Outputs, Scope

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer
    from ml_found.experiment import Experiment

# 解の表に書く行の数の上限 (全ての値は solution.json に書く)
SOLUTION_ROWS = 200

# 図にする, モデルの出力の列と繰り返しの状態の列の数の上限
FIELD_COLUMNS = 4
PATH_COLUMNS = 6

# 重みのある課題で, 式ごとの値の表の説明に足す文
WEIGHED = ("。weight は、式に書いたか、自動で決めた重み。value と "
           "value_baseline と worst は、重みを掛ける前の値")


def noted(text: str, note: str) -> str:
    """
    評価の説明に, 結果の読み方の文を足す関数

    Parameters
    ----------
    text: str
        説明
    note: str
        足す文 (無ければ空)

    Returns
    ----------
    joined: str
        1 つにした説明
    """
    joined = f"{text}。{note}" if note else text

    return joined


def save_results(
    composer: "Composer", loader: Any, split: str, after: dict, before: dict,
    rival: str, note: str = "", rates: str = "", epoch: Optional[int] = None
) -> None:
    """
    式の値, 満たす式を破った量, 求めた値を実験に書く関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    loader: Any
        測った分割の, 点とデータを順に返すもの
    split: str
        測った分割
    after: dict
        学習した後の値
    before: dict
        比べる相手の値
    rival: str
        比べる相手の名前
    note: str = ""
        説明に足す, 結果の読み方の文
    rates: str = ""
        評価の説明だけに足す, 学習率の文
    epoch: Optional[int] = None
        測った重みのエポック (None なら最良の時点. 学習を始めた解を答えにした課
        題では 0)

    Returns
    ----------
    None
    """
    composition, experiment = composer.composition, composer.experiment
    epoch = measured_epoch(composer, epoch)

    # 式ごとの値. scale は, 学習の前に測った条件の値の散らばり
    scales = {name: float(multiplier.spread) for name, multiplier
              in getattr(composer.model, "pressures", {}).items()}
    rows = [
        {"name": name, "formula": term.formula.text,
         "kind": "小さくする" if term.formula.relation is None else "満たす",
         "value": after["values"][name],
         "value_baseline": before["values"][name],
         "worst": after["breaches"].get(name),
         "worst_share": after["breach_shares"].get(name),
         "scale": scales.get(name)}
        for name, term in composition.terms.items()
    ]
    # 値は重みを掛ける前のものなので, 重みのある課題では, 重みも並べる
    weights = {name: term.weight for name, term in composition.terms.items()}
    weighed = any(weight != 1 for weight in weights.values())
    if weighed:
        rows = [{**row, "weight": weights[row["name"]]} for row in rows]
    save_evaluation(
        experiment, "terms", rows, split, baseline=rival, epoch=epoch,
        description=noted("式ごとの値。満たす式は、破った量の 2 乗の平均と、"
                          "最も大きく破った量 (worst) と、破った量を比べる値の"
                          "大きさで割った割合の最大 (worst_share)。scale は、"
                          "守らせる強さを決めるために学習の前に測った、条件の"
                          "値の散らばり" + (WEIGHED if weighed else ""),
                          note + rates),
        better={"value": "lower"}
    )

    # 測る式の値と, 既知の値
    if composition.measures:
        save_measures(composition, experiment, split, after["values"], epoch,
                      note + rates, before["values"], rival)

    # 求めた値と, 学んだモデルの出力の図
    if composition.settings["unknowns"]:
        save_solution(composer.model.unknowns, experiment, split, note)
    save_fields(composition, composer, split)
    save_paths(composition, composer, next(iter(loader)), split)
    save_uses(composition, composer, loader, split, epoch, note)
    for row in rows:
        weight = weights[row["name"]]
        mark = "" if weight == 1 else f"。重み {weight:.6g} を掛ける前の値"
        composer.logger.info(
            f"{row['name']}: {row['value']:.6g} (比べる相手 "
            f"{row['value_baseline']:.6g}: {rival}{mark})"
        )


def measured_epoch(composer: "Composer", epoch: Optional[int] = None) -> int:
    """
    測った重みのエポックを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    epoch: Optional[int] = None
        答えにした重みのエポック (None なら最良の時点)

    Returns
    ----------
    epoch: int
        エポック. 最良の時点を選ばない課題では, 最後のエポック
    """
    if epoch is None:
        epoch = composer.checkpoint.best_epoch or len(composer.history.records)

    return epoch


def save_measures(
    composition: Composition, experiment: "Experiment", split: str,
    values: Mapping, epoch: int, note: str = "",
    before: Optional[Mapping] = None, rival: Optional[str] = None
) -> None:
    """
    測る式の値と, 比べる相手の値と, 既知の値を実験に書く関数

    Parameters
    ----------
    composition: Composition
        並べた行 (測る式のあるもの)
    experiment: Experiment
        実験
    split: str
        測った分割
    values: Mapping
        測る式の名前から値
    epoch: int
        測った重みのエポック
    note: str = ""
        説明に足す, 結果の読み方の文
    before: Optional[Mapping] = None
        測る式の名前から, 比べる相手の値 (比べる相手が無ければ None)
    rival: Optional[str] = None
        比べる相手の名前

    Returns
    ----------
    None
    """
    row, better, known = {}, {}, composition.known()
    for name, item in composition.settings["measures"].items():
        row[name] = values[name]
        if before is not None:
            row[f"{name}_baseline"] = before[name]
        if name in known:
            row[f"{name}_known"] = known[name]
        # 向きの無い値 (使ったお金など) は, 読む側が良し悪しを決めないように,
        # 向きは残さない
        if item.get("better"):
            better[name] = item["better"]
    save_evaluation(experiment, "measures", row, split, baseline=rival,
                    epoch=epoch, better=better,
                    description=noted("確認に使う値", note))


def save_moving(
    composer: "Composer", rows: Sequence[dict[str, Any]]
) -> None:
    """
    動いているか, 良くなり続けている途中で学習が終わった値を, 評価の表に書く関
    数

    説明の文と同じ中身を, 結果を読む側が文を読まずに使えるようにする. 途中でな
    ければ, 表を書かない

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    rows: Sequence[dict[str, Any]]
        値の行 (moving_ending, unsettled_ending, drifting_ending,
        growing_ending のどれかの結果)

    Returns
    ----------
    None
    """
    if not rows:
        return
    columns = ("name", "kind", "since", "until", "before", "after")
    save_evaluation(
        composer.experiment, "moving",
        [{name: row.get(name) for name in columns} for row in rows], "valid",
        epoch=composer.history.records[-1]["epoch"],
        description="動いているか、良くなり続けている途中で学習が終わった値。"
                    "before が since のエポックの値、after が最後のエポック "
                    "(until) の値。モデルを学習する課題では、どちらも、前のい"
                    "くつかのエポックの記録とならした値",
        title="学習の終わりまで動いていた値"
    )


def save_another(
    composer: "Composer", rows: Sequence[dict[str, Any]]
) -> None:
    """
    データから 1 つに決まらない値の, 別の答えの例を評価の表に書く関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    rows: Sequence[dict[str, Any]]
        値の行 (another_answer の結果)

    Returns
    ----------
    None
    """
    save_evaluation(
        composer.experiment, "another", rows, "valid",
        epoch=composer.history.records[-1]["epoch"],
        description="渡したデータだけでは 1 つに決まらない値。value が結果の値"
                    "、another がデータに同じくらい合う別の答えの値。kind が「決"
                    "まっている値」の行は、求める値ではなく、データから決まって"
                    "いる比や和など。この表に無い求める値は、どちらの答えでもほ"
                    "とんど同じ。usable が true なら、学習の後に使う値もほとんど"
                    "同じ",
        title="同じくらい合う別の答え"
    )


def save_unmoved(
    composer: "Composer", rows: Sequence[dict[str, Any]]
) -> None:
    """
    学習の間に 1 度も動かなかった値と理由を, 評価の表に書く関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    rows: Sequence[dict[str, Any]]
        値の行 (unmoved_values の結果. 無ければ, 表を書かない)

    Returns
    ----------
    None
    """
    if not rows:
        return
    save_evaluation(
        composer.experiment, "unmoved", rows, "valid",
        epoch=composer.history.records[-1]["epoch"],
        description="学習の間に 1 度も動かず、始めの値のままの値。part が動かなか"
                    "った要素 (空なら全て)、reason が動かなかった理由、start が書"
                    "いた始めの値。works は、その値から始めれば動き出すことを確か"
                    "めた値。led が true の値は、ほかの動かなかった値を直すと動く",
        title="学習の間に動かなかった値"
    )


def save_starts(
    composer: "Composer", found: Mapping[str, Any],
    epoch: Optional[int] = None
) -> None:
    """
    始めの値の違う組ごとの値を, 評価の表に書く関数

    どの組も同じ答えに届いたか, ばらついたかを見られるようにする

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    found: Mapping[str, Any]
        組ごとの値 (Composer.choose_start の結果)
    epoch: Optional[int] = None
        測った重みのエポック (None なら最良の時点)

    Returns
    ----------
    None
    """
    leader, count = found["leader"], len(found["total"])
    columns = {
        "start": range(count),
        "chosen": [index == leader for index in range(count)],
        "total": found["total"], "worst": found["worst"]
    }
    # 測る式の名前が表の列と同じなら, 見分けられるように言葉を足す
    for name in composer.composition.measures:
        values = found.get(f"measure/{name}")
        if values is not None:
            columns[f"{name} (測る式)" if name in columns else name] = values
    rows = [{name: values[index] for name, values in columns.items()}
            for index in range(count)]
    save_evaluation(
        composer.experiment, "starts", rows, "valid",
        epoch=measured_epoch(composer, epoch),
        description="始めの値の違う組ごとの値。chosen が結果に使った組、total "
                    "が小さくする式の合計、worst が満たす式を最も大きく破った"
                    "量",
        better={"total": "lower", "worst": "lower"}
    )

    # 組ごとの答えがそろったかを, 学習のログにも書く
    terms = [term.formula.relation for term
             in composer.composition.terms.values()]
    best = composer.composition.settings["best"]
    text = f"始めの値の違う {count:,} 組から、{leader} 番の組を選びました。"
    kept = [index for index in range(count) if found["broken"][index] == 0]
    if found["lost"]:
        text += f"{found['lost']:,} 組は、式の値を計算できないので除きました。"
    if any(terms):
        text += f"満たす式を守った組は {len(kept):,} 組です。"
    goals = [found["goal"][index] for index in kept
             if math.isfinite(found["goal"][index])]
    if goals and (best is not None or None in terms):
        text += (
            f"{'小さくする式の合計' if best is None else f'「{best}」の値'}は、"
            f"{min(goals):.6g} から {max(goals):.6g} (中央値 "
            f"{median(goals):.6g}) です。"
        )
    composer.logger.info(text)


def save_solution(
    unknowns: Unknowns, experiment: "Experiment", split: str, note: str = ""
) -> None:
    """
    求めた変数の値を, 実験の solution.json と評価の表に書く関数

    Parameters
    ----------
    unknowns: Unknowns
        求めた変数
    experiment: Experiment
        実験
    split: str
        評価の表に書く分割の名前
    note: str = ""
        説明に足す, 結果の読み方の文

    Returns
    ----------
    None
    """
    solution, tables = {}, {}
    first = first_number(unknowns.settings)
    for name, value in unknowns.actual().items():
        value = value.detach().cpu()
        # 整数と, するかしないかは, 式では小数で計算するので整数に直す
        if kind_of(unknowns.settings[name]) in ("integer", "binary"):
            value = value.long()
        parts = (
            {f"{name}_real": value.real, f"{name}_imag": value.imag}
            if value.is_complex() else {name: value}
        )
        solution[name] = (
            {key.rsplit("_", 1)[1]: part.tolist()
             for key, part in parts.items()} if value.is_complex()
            else value.tolist()
        )
        # 行か列か, 番号が指すものに名前を付けた値は, その名前の表にする
        if is_labeled(unknowns.settings[name]):
            tables[name] = labeled_columns(name, unknowns.settings[name],
                                           value, first)
            continue

        # 1 行が 1 つ目の軸, 残りの軸は列に並べる
        tables[name] = {}
        for key, part in parts.items():
            table = part.reshape(len(part), -1) if part.ndim else (
                part.reshape(1, 1)
            )
            for index in range(table.shape[1]):
                label = key if table.shape[1] == 1 else f"{key}_{index}"
                tables[name][label] = table[:, index]
    path = Path(experiment.run_dir) / "solution.json"
    path.write_text(json.dumps(solution, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    save_labeled(unknowns, experiment, split, tables, note)

    # 1 つの表に並べる. ほかの値と同じ見出しには, 求める値の名前を足す
    counts = Counter(title for table in tables.values() for title in table)
    columns = {
        title if counts[title] == 1 and title != "index"
        else f"{name} {title}": plain_list(values[:SOLUTION_ROWS])
        for name, table in tables.items() for title, values in table.items()
    }

    # 長さの違う変数は, 足りない行を空にする
    length = max(len(values) for values in columns.values())
    rows = [
        {"index": index, **{key: values[index] if index < len(values)
                            else None for key, values in columns.items()}}
        for index in range(length)
    ]
    save_evaluation(
        experiment, "solution", rows, split,
        description=noted(f"求めた変数の値 ({SOLUTION_ROWS} 行まで。全ての値"
                          "は solution.json)", note)
    )


def plain_list(values: Union[torch.Tensor, list]) -> list:
    """
    1 列の値を, JSON に書ける並びにする関数

    Parameters
    ----------
    values: Union[torch.Tensor, list]
        1 列の値か, 行の名前

    Returns
    ----------
    plain: list
        並び
    """
    plain = values.tolist() if isinstance(values, torch.Tensor) else values

    return plain


def save_labeled(
    unknowns: Unknowns, experiment: "Experiment", split: str,
    tables: Mapping[str, Mapping], note: str = ""
) -> None:
    """
    行か列か, 番号が指すものに名前を付けた求める値を, 画面から受け取れる CSV に
    残す関数

    Parameters
    ----------
    unknowns: Unknowns
        求めた変数
    experiment: Experiment
        実験
    split: str
        見本に書く分割の名前
    tables: Mapping[str, Mapping]
        求める値の名前から, 見出しと 1 列の値
    note: str = ""
        説明に足す, 結果の読み方の文

    Returns
    ----------
    None
    """
    labels = file_labels(tables)
    first = first_number(unknowns.settings)
    for name, table in tables.items():
        item = unknowns.settings[name]
        if not is_labeled(item):
            continue
        # 行の名前が無ければ, 番号を付ける
        if item.get("rows") is None:
            table = numbered("番号", len(next(iter(table.values()))), table,
                             first)
        text = f"求めた値 {name}。"
        if kind_of(item) in NUMBERED:
            text += "値は、0 から数えた番号です。"
        if item.get(NAMES) is not None:
            text += "その番号が指すものの名前を、すぐ右の列に書いています。"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "values.csv"
            write_csv(path, table)
            save_sample(experiment, f"solution_{labels[name]}", path,
                        kind="file", split=split, caption=f"{text}{note}",
                        title=name)


def file_labels(names: Iterable[str]) -> dict[str, str]:
    """
    モデルと状態の名前を, 結果のファイルの名前に使える字にする関数

    ファイルの名前は英数字と記号だけで, 日本語などの名前は使えない. 大文字と
    小文字だけが違う名前は, Mac と Windows では同じファイルになる. 元の名前
    は, 評価と見本の説明に書く

    Parameters
    ----------
    names: Iterable[str]
        config に書いた順の名前

    Returns
    ----------
    labels: dict[str, str]
        名前から, ファイルの名前に使う字. 英数字だけで, 小文字にそろえても
        重ならない名前はそのまま, ほかは 1 から数えた順番 (名前は数字で始まら
        ないので, 重ならない)
    """
    names = list(names)
    counts = Counter(name.lower() for name in names)
    labels = {
        name: name if NAME_PATTERN.fullmatch(name)
        and counts[name.lower()] == 1 else str(index)
        for index, name in enumerate(names, 1)
    }

    return labels


def save_fields(
    composition: Composition, composer: "Composer", split: str
) -> None:
    """
    座標だけを受け取るモデルの出力を, 座標の範囲で図か曲線にして書く関数

    座標が 1 つなら曲線, 2 つ以上なら始めの 2 つを軸にした画像 (残りの座標は
    範囲の真ん中). 1 点の値が画像や立体になるモデルは図にしない. 計算の途中の
    値だけでメモリが足りなくなるので, 格子の点を渡す前に 1 点で見る

    Parameters
    ----------
    composition: Composition
        並べた行
    composer: Composer
        学習を終えた Composer
    split: str
        評価と見本に書く分割の名前

    Returns
    ----------
    None
    """
    places = {name: item for name, item in composition.places.items()
              if item["size"] == 1}
    labels = file_labels(composition.book.models)
    for name, inputs in composition.book.models.items():
        if not inputs or any(item not in places for item in inputs):
            continue
        counts = [200] if len(inputs) == 1 else [128, 128]
        axes = [torch.linspace(places[item]["low"], places[item]["high"],
                               count) for item, count in zip(inputs, counts)]
        grid = torch.meshgrid(*axes, indexing="ij")
        points = {item: part.reshape(-1, 1)
                  for item, part in zip(inputs, grid)}
        for item in inputs[2:]:
            middle = (places[item]["low"] + places[item]["high"]) / 2
            points[item] = torch.full_like(points[inputs[0]], middle)
        count = step = len(points[inputs[0]])
        with Weight() as one:
            columns = columns_at(composition, composer, name, points, 0, 1)
        if not columns:
            continue

        # 答えが数でも, 途中で画像などを作るモデルでは, 点を分けて計算する. 1 点で
        # 計算した大きさだけで分けないと決まるモデルは, 2 点では試さない
        if one.load().room * count > HELD:
            with Weight() as two:
                columns_at(composition, composer, name, points, 0, 2)
            step = max(HELD // load_of(one, two).room, 1)
        pieces = [
            columns_at(composition, composer, name, points, start, step)
            for start in range(0, count, step)
        ]
        columns = [
            (parts[0][0], torch.cat([value for _, value in parts]))
            for parts in zip(*pieces)
        ]
        for index, (title, column) in enumerate(columns):
            save_field(composer.experiment, f"field_{labels[name]}_{index}",
                       split, list(inputs), axes, column, title)


def columns_at(
    composition: Composition, composer: "Composer", name: str,
    points: Mapping[str, torch.Tensor], start: int, count: int
) -> list[tuple[str, torch.Tensor]]:
    """
    決まった番号からの何点かで, 図にするモデルの出力の列を計算する関数

    Parameters
    ----------
    composition: Composition
        並べた行
    composer: Composer
        学習を終えた Composer
    name: str
        モデルの名前
    points: Mapping[str, torch.Tensor]
        座標の名前から, 全ての点の値
    start: int
        始めの点の番号
    count: int
        点の数

    Returns
    ----------
    columns: list[tuple[str, torch.Tensor]]
        題と, 点ごとの 1 つの値
    """
    rows = {item: part[start:start + count] for item, part in points.items()}
    scope = composition.scope(
        composer.model, move_to_device(rows, composer.device)
    )
    with torch.no_grad():
        columns = field_columns(named_outputs(composition, name, scope))

    return columns


def named_outputs(
    composition: Composition, name: str, scope: Scope
) -> dict[str, torch.Tensor]:
    """
    モデルの出力に, 式の中で呼ぶときの名前を付ける関数

    Parameters
    ----------
    composition: Composition
        並べた行
    name: str
        モデルの名前
    scope: Scope
        モデルの出力を計算する Scope

    Returns
    ----------
    outputs: dict[str, torch.Tensor]
        名前から出力. 式の側で付けた名前が無い出力は, モデルの定義の名前か, 番
        号で呼ぶ形 (u[1] など)
    """
    value = scope[name]
    if not isinstance(value, Outputs):
        return {name: value}
    written = {id(scope[output]): output for output, owner
               in composition.book.outputs.items() if owner == name}
    names = value.names or [f"{name}[{index}]" for index in range(len(value))]
    outputs = {written.get(id(part), names[index]): part
               for index, part in enumerate(value)}

    return outputs


def field_columns(
    outputs: Mapping[str, torch.Tensor]
) -> list[tuple[str, torch.Tensor]]:
    """
    図にするモデルの出力の列を, 題と一緒に並べる関数

    Parameters
    ----------
    outputs: Mapping[str, torch.Tensor]
        名前から出力

    Returns
    ----------
    columns: list[tuple[str, torch.Tensor]]
        題と, 点ごとの 1 つの値 (1 つの出力につき FIELD_COLUMNS 列まで. 点
        ごとの値が並びでない出力は除く)
    """
    columns = []
    for name, value in outputs.items():
        value, label = value.detach().cpu(), f"学んだ {name} の値"
        if value.is_complex():
            value, label = value.abs(), f"学んだ {name} の値の大きさ"
        if value.ndim != 2:
            continue
        columns += [
            (label if value.shape[1] == 1 else f"{label} ({column} 列目)",
             value[:, column])
            for column in range(min(value.shape[1], FIELD_COLUMNS))
        ]

    return columns


def save_field(
    experiment: "Experiment", key: str, split: str, inputs: list, axes: list,
    value: torch.Tensor, title: str
) -> None:
    """
    座標の格子で計算した 1 列の値を, 曲線か画像にして書く関数

    Parameters
    ----------
    experiment: Experiment
        実験
    key: str
        評価か見本の名前
    split: str
        分割の名前
    inputs: list
        座標の名前
    axes: list
        軸ごとの座標の値
    value: torch.Tensor
        格子の順に並べた値
    title: str
        説明

    Returns
    ----------
    None
    """
    if len(axes) == 1:
        save_evaluation(
            experiment, key, {inputs[0]: axes[0].tolist(),
                              "value": value.tolist()},
            split, kind="curve", x=inputs[0], description=title
        )
    else:
        save_sample(
            experiment, key,
            heat_map(value.reshape([len(axis) for axis in axes])),
            kind="image", split=split,
            caption=f"{title}。縦が {inputs[0]}、横が {inputs[1]}、明るいほど"
                    f"大きい ({float(value.min()):.3g} から "
                    f"{float(value.max()):.3g})"
        )


def save_paths(
    composition: Composition, composer: "Composer", batch: dict, split: str
) -> None:
    """
    繰り返しの状態を, 時刻ごとの曲線にして書く関数

    Parameters
    ----------
    composition: Composition
        並べた行
    composer: Composer
        学習を終えた Composer
    batch: dict
        1 回分の点とデータ
    split: str
        評価に書く分割の名前

    Returns
    ----------
    None
    """
    if not composition.book.loops:
        return
    generator = composition.generator(split)
    scope = composition.scope(composer.model, composition.prepared(
        composer.model, move_to_device(batch, composer.device), generator
    ), generator)
    for name, label in file_labels(composition.book.owners).items():
        with torch.set_grad_enabled(composition.sloped):
            value = scope[name].detach().cpu()
        if value.is_complex():
            value = torch.view_as_real(value)
        table = value.reshape(len(value), -1)[:, :PATH_COLUMNS]
        columns = {
            f"{name}_{index}" if table.shape[1] > 1 else name: part.tolist()
            for index, part in enumerate(table.unbind(1))
        }
        save_evaluation(
            composer.experiment, f"path_{label}",
            {STEP: list(range(len(table))), **columns}, split, kind="curve",
            x=STEP, description=f"繰り返しの {name} の値 (始めの "
                                f"{table.shape[1]} 列)"
        )
