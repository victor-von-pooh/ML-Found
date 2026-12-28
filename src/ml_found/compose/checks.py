# 学習の前に, 値の書き間違い, データの食い違い, 学習の設定との食い違いを見つけ
# る部分. 返す文は画面にそのまま出すので, 直し方が分かるように書く
from contextlib import contextmanager
import math
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.parts import batch_count
from ml_found.compose.ranges import shown
from ml_found.training.optim import uses_named_optimizers
from ml_modelcontrol.formula.book import PROGRESS, STEP
from ml_modelcontrol.formula.syntax import normal_name

if TYPE_CHECKING:
    from ml_found.compose.definition import Composition
    from ml_found.compose.parts import Joint
    from ml_modelcontrol.formula.compute import Formula
    from ml_modelcontrol.formula.scope import Scope

# 数, 名前の並び, true か false を書く項目 (行の種類ごと)
NUMBERS = {"places": ("low", "high"), "unknowns": ("low", "high"),
           "models": ("rate",), "terms": ("weight",)}
LISTS = {"models": ("inputs", "outputs"), "terms": ("moves",)}
FLAGS = {"unknowns": ("log", "complex", "each"),
         "models": ("frozen", "checkpointing"),
         "measures": ("final",)}

# 学習の記録で使っているので, 式には付けられない名前
RESERVED = ("loss", "batch_size", "extra")

# 同時に解く組の数の上限と, 組ごとに分けて動かせない Optimizer
MAX_STARTS = 1000
JOINED = ("LBFGS", "Adafactor", "Muon")

# 繰り返しの途中で値が大きくなりすぎたとみなす, 直前の回の値の大きさの下限. 0 で
# 割る所や log で止まった繰り返しとは, 直し方が違う
RUNAWAY = 1e6

# どの値の学習率も同じにする Scheduler
LEVELING = ("OneCycleLR", "CyclicLR")

# 分割の名前と, 文の中での呼び方
SPLITS = {"train": "学習", "valid": "検証", "test": "テスト"}


def number_of(value: Any) -> Optional[float]:
    """
    書いた値を数として読む関数

    Parameters
    ----------
    value: Any
        config に書いた値 (1e-3 のように, 文字として読まれた数も含む)

    Returns
    ----------
    number: Optional[float]
        数 (数でないか, 無限大なら None)
    """
    try:
        number = None if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        number = None
    if number is not None and not math.isfinite(number):
        number = None

    return number


def leaves(value: Any) -> list:
    """
    入れ子の並びの中の値を, 1 列に並べて返す関数

    Parameters
    ----------
    value: Any
        config に書いた値

    Returns
    ----------
    found: list
        並びの中の値 (並びでなければ, その値だけ. 空の並びは, その並びだけ)
    """
    if not isinstance(value, (list, tuple)) or not value:
        return [value]
    found = [leaf for part in value for leaf in leaves(part)]

    return found


def whole(value: Any) -> bool:
    """
    1 以上の整数かを返す関数

    Parameters
    ----------
    value: Any
        config に書いた値

    Returns
    ----------
    whole: bool
        1 以上の整数なら True
    """
    whole = type(value) is int and value >= 1

    return whole


def part_errors(definition: Mapping, parts: Mapping) -> list[str]:
    """
    名前と中身の組で書く項目を, 別の形で書いたときの文を返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose
    parts: Mapping
        項目の名前から, 書かなかったときの値

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"{part} には、名前と中身を組にして書いてください。例: {part}: "
        "{名前: 中身}。" for part, default in parts.items()
        if isinstance(default, dict) and definition.get(part) and (
            not isinstance(definition[part], Mapping)
        )
    ]

    return errors


def value_errors(definition: Mapping) -> list[str]:
    """
    行の中の値の, 種類の間違いを返す関数

    Parameters
    ----------
    definition: Mapping
        config の compose (項目の名前は確かめたもの)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    parts = {part: definition.get(part) or {} for part in (
        "places", "unknowns", "models", "terms", "measures"
    )}
    for part, rows in parts.items():
        for name, item in rows.items():
            if not isinstance(item, Mapping):
                item = dict(zip(("low", "high"), item or ()))
            for key in NUMBERS.get(part, ()):
                # 求める値の範囲だけは, 書かないことも, 要素ごとの数の並びも
                # 選べる
                wrong = [value for value in (
                    leaves(item[key]) if part == "unknowns" else [item[key]]
                ) if number_of(value) is None] if key in item else []
                if wrong and not (part == "unknowns" and item[key] is None):
                    errors.append(number_text(name, key, wrong[0]))
            errors += [
                f"「{name}」の {key} には、名前を並べて書いてください "
                f"({item[key]})。例: [x, t]。" for key in LISTS.get(part, ())
                if item.get(key) is not None and not named_list(
                    list(item[key].values()) if key == "inputs"
                    and isinstance(item[key], Mapping) else item[key]
                )
            ]
            errors += [
                f"「{name}」の {key} には、true か false を書いてください "
                f"({item[key]})。" for key in FLAGS.get(part, ())
                if item.get(key) is not None and type(item[key]) is not bool
            ]
    errors += shape_errors(parts["places"], parts["unknowns"])
    errors += [
        f"式の名前「{name}」が文字になっていません。「式 1」のように、言葉の"
        "名前を付けてください。" for part in ("terms", "measures")
        for name in parts[part] if not isinstance(name, str)
    ]

    return errors


def number_text(name: str, key: str, value: Any) -> str:
    """
    数を書く項目に, 数でない値を書いたときの文を作る関数

    Parameters
    ----------
    name: str
        行の名前
    key: str
        項目の名前
    value: Any
        書いた値

    Returns
    ----------
    text: str
        直す所の文
    """
    text = f"「{name}」の {key} には、数を書いてください ({shown(value)})。"
    if isinstance(value, str):
        text += ("式は使えないので、計算した値にしてください。例: 2*pi の"
                 "代わりに 6.2832。")

    return text


def named_list(value: Any) -> bool:
    """
    名前の並びかを返す関数

    Parameters
    ----------
    value: Any
        config に書いた値

    Returns
    ----------
    listed: bool
        文字だけの並びなら True
    """
    listed = isinstance(value, (list, tuple)) and all(
        isinstance(item, str) for item in value
    )

    return listed


def shape_errors(places: Mapping, unknowns: Mapping) -> list[str]:
    """
    形と列の数の間違いを返す関数

    Parameters
    ----------
    places: Mapping
        範囲の行
    unknowns: Mapping
        求める値の行

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = [
        f"「{name}」の size には、1 以上の整数を書いてください "
        f"({item['size']})。" for name, item in places.items()
        if isinstance(item, Mapping) and item.get("size") is not None
        and not whole(item["size"])
    ]
    for name, item in unknowns.items():
        shape = item.get("shape")
        if shape is not None and not (
            isinstance(shape, (list, tuple)) and all(map(whole, shape))
        ):
            errors.append(
                f"「{name}」の shape には、1 以上の整数を並べて書いてください "
                f"({shape})。例: [3] か [8, 2]。1 つの数なら [] です。"
            )

    return errors


def model_errors(
    models: Mapping, networks: Mapping, terms: Mapping
) -> list[str]:
    """
    モデルの渡し忘れと, 固定したモデルや追いかけるモデルの書き方の間違いを返す
    関数

    Parameters
    ----------
    models: Mapping
        モデルの行
    networks: Mapping
        名前ごとのモデル
    terms: Mapping
        小さくする式と満たす式の行

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    models = {name: item or {} for name, item in models.items()}
    errors = [f"モデル {name} が渡されていません。"
              for name, item in models.items()
              if name not in networks and item.get("of") is None
              and item.get("formula") in (None, False)]
    errors += [f"{name} は、formula を書いた求める式です。式はデータから探すの"
               "で、モデルは渡さないでください。"
               for name, item in models.items()
               if name in networks
               and item.get("formula") not in (None, False)]
    for name, item in models.items():
        leader, rate = item.get("follows"), number_of(item.get("rate", 0.01))
        if leader is None:
            continue
        if leader == name or leader not in models:
            errors.append(
                f"モデル {name} が追いかける相手 {leader} がありません。"
            )
        elif item.get("frozen") or models[leader].get("frozen"):
            still = name if item.get("frozen") else leader
            errors.append(
                f"モデル {name} は {leader} を追いかけますが、{still} は固定した"
                "モデルなので重みが変わりません。follows と frozen のどちらかを"
                "消してください。"
            )
        elif not errors and shapes_of(networks[name]) != (
            shapes_of(networks[leader])
        ):
            errors.append(
                f"モデル {name} と、追いかける相手 {leader} の作りが違います。"
                "層の数と幅を同じにしてください。"
            )
        if not 0 < rate <= 1:
            errors.append(
                f"モデル {name} の rate は、0 より大きく 1 以下の数にして"
                f"ください ({item['rate']})。"
            )
    for name, item in terms.items():
        for target in item.get("moves") or []:
            row = models.get(target, {})
            if row.get("frozen") or row.get("follows") or row.get("of"):
                errors.append(
                    f"「{name}」で動かすもの {target} は、固定したモデルか、"
                    "ほかのモデルを追いかけるモデルか、調整の前のモデルなので、"
                    "式では動かせません。moves から消してください。"
                )

    return errors


def shapes_of(network: nn.Module) -> dict:
    """
    モデルの重みの名前と形を返す関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    shapes: dict
        名前から形
    """
    shapes = {name: value.shape for name, value
              in network.state_dict().items()
              if isinstance(value, torch.Tensor)}

    return shapes


def tensor_errors(tensors: Optional[Mapping[str, Mapping]]) -> list[str]:
    """
    渡したデータの, 分割の不足と件数の違いを返す関数

    Parameters
    ----------
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ (無ければ None)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if not tensors:
        return []
    errors = []
    if "train" not in tensors or not {"valid", "test"} & set(tensors):
        errors.append(
            "データは、train と、valid か test に分けて渡してください "
            f"(今は {'、'.join(map(str, tensors))})。"
        )
    for split, values in tensors.items():
        counts = {name: rows_of(value) for name, value in values.items()}
        listed = "、".join(f"{name} は {count} 件"
                          for name, count in counts.items())
        if not counts or 0 in counts.values():
            errors.append(f"{place_name(split)}のデータが 0 件です。分ける割合"
                          "を見直してください。")
        elif len(set(counts.values())) > 1:
            errors.append(
                f"{place_name(split)}のデータの件数がそろっていません "
                f"({listed})。1 枚のグラフの頂点と辺のように、分けずに毎回全て"
                "使う値は、分割のデータから外して、毎回渡すデータ (given) に"
                "してください。"
            )

    return errors


def rows_of(value: Any) -> int:
    """
    データの件数を返す関数

    Parameters
    ----------
    value: Any
        件ごとに並べた値

    Returns
    ----------
    count: int
        件数 (並んでいない値では 0)
    """
    try:
        count = len(value)
    except TypeError:
        count = 0

    return count


def unfinished_text(name: str, place: str, learned: bool = True) -> str:
    """
    値が有限の数にならない式の, 直す所の文を返す関数

    Parameters
    ----------
    name: str
        式の名前
    place: str
        計算した件の説明 (学習の始めの回では空)
    learned: bool = True
        学習で値が変わる課題か (計算だけの課題には, 始めの状態が無い)

    Returns
    ----------
    text: str
        直す所の文
    """
    text = (
        f"「{name}」の式の値が、{'始めの状態で' if learned else ''}有限の数に"
        f"なりません{place}。0 で割る所や、log と sqrt に 0 以下の値が入る所、"
        "データの欠損が無いかを確認してください。"
    )

    return text


def growth_text(
    composition: "Composition", name: str, formula: "Formula", scope: "Scope",
    place: str
) -> str:
    """
    繰り返しの途中で値が大きくなりすぎて, 有限の数にならない式の, 直す所の文を
    返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    name: str
        式の名前
    formula: Formula
        式
    scope: Scope
        名前ごとの値 (式を計算した後のもの)
    place: str
        計算した件の説明 (学習の始めの回では空)

    Returns
    ----------
    text: str
        直す所の文 (繰り返しが原因でなければ空)
    """
    states = composition.uses(formula) & {*composition.book.owners}
    for state in sorted(states):
        path = scope[state]
        if not isinstance(path, torch.Tensor):
            continue

        # 先頭の軸は, 始めの値と, 1 回ごとの値
        path = path.detach().abs().reshape(len(path), -1)
        broken = (~torch.isfinite(path)).any(1).nonzero()
        first = int(broken[0]) if len(broken) else 0
        if first and float(path[first - 1].max()) > RUNAWAY:
            # 計算だけの課題には, 始めの状態も, 求める値も無い
            learned = not composition.calculated
            text = (
                f"「{name}」の式の値が、{'始めの状態で' if learned else ''}"
                f"有限の数になりません{place}。"
                f"繰り返しの {state} が回を重ねるたびに大きくなり、"
                f"{len(path) - 1:,} 回のうち {first:,} 回目で、計算できる大きさ"
                f"を超えました。「次 {state} + 0.1 * (…)」のように 1 回に足す量"
                "を小さく" + (
                    "するか、「求める 3 x 3, -0.1..0.1」のように、式で使う求め"
                    "る値の範囲を 0 の近くに狭く" if learned else ""
                ) + "してください。時刻を進める計算なら、時刻の刻みを小さくし、"
                "その分だけ回数を増やしてください。"
            )
            return text

    return ""


def place_name(split: str) -> str:
    """
    分割の名前を, 文の中での呼び方にする関数

    Parameters
    ----------
    split: str
        分割の名前

    Returns
    ----------
    name: str
        学習, 検証, テスト. ほかの名前はそのまま
    """
    name = SPLITS.get(split, str(split))

    return name


def count_texts(batch: Mapping, split: str, placed: bool) -> tuple[str, str]:
    """
    件数を変えると計算できない式の文に足す, 場所と直し方を返す関数

    Parameters
    ----------
    batch: Mapping
        引いた点とデータ
    split: str
        分割の名前 (学習の始めの回では空)
    placed: bool
        範囲から点を引く課題か

    Returns
    ----------
    texts: tuple[str, str]
        「 (検証の 12 件)」のような場所と, 直し方 (学習の始めの回では空)
    """
    if not split:
        return "", ""
    count = batch_count(batch)
    advice = (
        "学習の始めの回では計算できるので、件数に依る書き方をしていないかを"
        "確認してください。normal(64, 1) のように件数を書く代わりに noise(x) "
        "と書くと、x と同じ件数になります。"
    )
    if placed:
        advice += ("範囲から引く点の数は、学習が points、検証とテストが "
                   "check_points です。")
    texts = f" ({place_name(split)}の {count:,} 件)", advice

    return texts


def data_names(tensors: Optional[Mapping[str, Mapping]]) -> list[str]:
    """
    渡したデータの名前を, 分割をまたいで重なり無く返す関数

    Parameters
    ----------
    tensors: Optional[Mapping[str, Mapping]]
        分割の名前から, 名前を付けたデータ (無ければ None)

    Returns
    ----------
    names: list[str]
        式で使う形にそろえた名前
    """
    names = list(dict.fromkeys(
        normal_name(name) for values in (tensors or {}).values()
        for name in values
    ))

    return names


def batch_size_of(cfg: Any) -> int:
    """
    データを 1 回に渡す件数を config から読む関数

    Parameters
    ----------
    cfg: Any
        config (無ければ None)

    Returns
    ----------
    size: int
        data.batch_size (書いていなければ 64)
    """
    data = {} if cfg is None else cfg.get("data") or {}
    size = data.get("batch_size", 64)

    return size


def config_errors(
    composition: "Composition", tensors: Optional[Mapping], cfg: Any
) -> list[str]:
    """
    書いた式と一緒には使えない, 学習の設定を伝える関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ
    cfg: Any
        config (無ければ None. 式の側だけを確認)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    # 試しながら探す課題では, 探す側が最も良い解を持ち続け, 早期終了も外す
    errors = start_errors(composition, tensors, cfg)
    pressed = [] if composition.searched else composition.steady_terms(
        data_names(tensors)
    )
    listed, best = "、".join(pressed), composition.settings["best"]
    if pressed and best is not None:
        errors.append(
            f"満たす式 ({listed}) がある課題では、best を使えません。途中には"
            "条件を破ったまま値が良くなる時点があるので、いつも最後の時点を"
            "使います。best を消してください。"
        )
    elif best is not None and not composition.settings["measures"][best].get(
        "better"
    ):
        errors.append(
            f"best に書いた「{best}」は、大きいほど良いか小さいほど良いかが決ま"
            f"っていません。「{best}」の better に、lower (小さいほど良い) か "
            "higher (大きいほど良い) を書いてください。どちらが良いと決められな"
            "い値なら、best を消すか、別の測る値を書いてください。"
        )
    if cfg is None:
        return errors
    if pressed and cfg.trainer.early_stopping.use:
        errors.append(
            f"満たす式 ({listed}) がある課題では、早期終了を使えません。条件を"
            "満たす前に止まることがあるので、trainer.early_stopping.use を "
            "false にしてください。"
        )
    # 試しながら探す課題では, 学習の設定を使わず, 進み具合もいつも 1
    staged = [] if composition.searched else composition.staged
    listed = "、".join(staged)
    if staged and not pressed and cfg.trainer.early_stopping.use:
        errors.append(
            f"progress で変わる式 ({listed}) がある課題では、早期終了を使えま"
            "せん。検証では progress が 1 の式で計算するので、始めのうちは値が"
            "良くならず、途中で止まってしまいます。trainer.early_stopping.use "
            "を false にしてください。"
        )
    if staged and cfg.optimizer.name == "LBFGS":
        errors.append(
            f"progress で変わる式 ({listed}) がある課題では、optimizer に "
            "LBFGS を使えません。LBFGS は、前の歩との勾配の差から次に動かす向"
            "きを決めるので、途中で式が変わると正しく動きません。Adam などにし"
            "てください。"
        )
    if composition.grouped and cfg.optimizer.name == "LBFGS":
        errors.append(
            "moves を書いた課題では、optimizer に LBFGS を使えません。LBFGS は"
            "1 つの合計だけを小さくする方法なので、式ごとに動かすものを分けられ"
            "ません。Adam などにしてください。"
        )
    if composition.settings["unknown_lr"] is not None and (
        not composition.searched
    ):
        errors += rate_errors(cfg)
    if not whole(batch_size_of(cfg)):
        errors.append(f"data.batch_size には、1 以上の整数を書いてください "
                      f"({shown(batch_size_of(cfg))})。")

    return errors


def rate_errors(cfg: Any) -> list[str]:
    """
    求める値だけの学習率 (unknown_lr) と一緒には使えない, 学習の設定を伝える関数

    Parameters
    ----------
    cfg: Any
        config

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if uses_named_optimizers(cfg):
        return [
            "optimizers に名前付きで書いた学習では、unknown_lr を使えません。求め"
            "る値の学習率は、optimizers に unknowns を動かす行を足して、そこに書い"
            "てください。unknown_lr は消してください。"
        ]
    errors, scheduler = [], cfg.scheduler.name
    if cfg.optimizer.name == "LBFGS":
        errors.append(
            "optimizer が LBFGS の学習では、unknown_lr を使えません。LBFGS は、全て"
            "の値を 1 つの学習率で動かします。Adam などにするか、unknown_lr を消し"
            "てください。"
        )
    if scheduler in LEVELING:
        errors.append(
            f"scheduler が {scheduler} の学習では、unknown_lr を使えません。"
            f"{scheduler} は、どの値の学習率も同じにします。CosineAnnealingLR など"
            "にするか、unknown_lr を消してください。"
        )

    return errors


def start_errors(
    composition: "Composition", tensors: Optional[Mapping], cfg: Any
) -> list[str]:
    """
    始めの値の違う組を同時に解けない課題と, その学習の設定を伝える関数

    Parameters
    ----------
    composition: Composition
        並べた行
    tensors: Optional[Mapping]
        分割の名前から, 名前を付けたデータ
    cfg: Any
        config (無ければ None)

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if not composition.several:
        return []
    if composition.settings["models"] or tensors:
        return [
            "starts は、求める値だけで決まる課題で使えます。モデルやデータの"
            "ある課題では starts を消し、実験の種 (experiment.seed) を変えて"
            "学習し直して比べてください。"
        ]
    errors = []
    if composition.grouped and composition.steady_terms():
        errors.append(
            "moves と満たす式の両方がある課題では、starts を使えません。どの組"
            "が良いかを 1 つの値で比べられないためです。starts を消してくだ"
            "さい。"
        )
    elif composition.grouped and composition.settings["best"] is None:
        errors.append(
            "moves を書いた課題で starts を使うときは、一番良い組を選ぶ測る式の"
            "名前を best に書いてください。式ごとに動かすものが違うと、合計では"
            "良さを比べられません。"
        )
    if cfg is not None and cfg.optimizer.name in JOINED:
        errors.append(
            f"starts を書いた課題では、optimizer に {cfg.optimizer.name} を"
            "使えません。組ごとに分けて動かせない方法だからです。Adam などに"
            "してください。"
        )

    return errors


def nonfinite_text(
    composition: "Composition", outputs: Mapping[str, Any]
) -> str:
    """
    式の値が nan か無限大になったときの, よくある原因と直し方を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    outputs: Mapping[str, Any]
        小さくする式と満たす式の名前から, その値 (ほかの項目を含んでよい)

    Returns
    ----------
    text: str
        エラーの文に添える文. データの欠損は, 値を計算できなくなった式がデー
        タを使うときだけ疑う
    """
    lost = [name for name in composition.terms if name in outputs
            and not math.isfinite(float(outputs[name]))]
    terms = [composition.terms[name] for name in lost or composition.terms]
    used = {name for term in terms
            for name in composition.names_in(term.formula)}

    # 式が使う名前から, 点, 求める値, モデル, 途中の量, 定数を除いた残りがデータ
    book = composition.book
    known = {*composition.places, *composition.settings["unknowns"],
             *composition.settings["models"], *book.outputs, *book.rows,
             *book.owners, *composition.fixed, PROGRESS, STEP}
    data = used & {*composition.handed} | used - known
    unknown = used & {*composition.settings["unknowns"]}

    place = f"「{'」「'.join(lost)}」の式" if lost else "式の合計"
    text = (
        f"{place}の値を計算できません。よくある原因は、0 で割る所、0 以下の値"
        "が入る log と sqrt、大きい数が入る exp と、学習率が大きすぎることで"
        "す。"
    )
    if data:
        text += (
            f"データの {'、'.join(sorted(data))} に欠損 (nan) か無限大が残って"
            "いるときも起きるので、先に確認してください。"
        )
    text += (
        "割る数や log の中に小さい数を足すか、"
        f"{'求める値の範囲を狭めるか、' if unknown else ''}"
        "学習率を下げて、学習し直してください。"
    )

    return text


@contextmanager
def untouched(joint: "Joint") -> Iterator[None]:
    """
    中でモデルを計算しても, モデルの状態と乱数を元のままにする関数

    学習の形で計算すると, BatchNorm の平均と分散が学習の前に変わってしまう

    Parameters
    ----------
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    None
    """
    modules = list(joint.networks.modules())
    modes = [module.training for module in modules]
    kept = [(module, name, value, value.clone()) for module in modules
            for name, value in module.named_buffers(recurse=False)]
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            with torch.no_grad():
                for module, name, value, before in kept:
                    module._buffers[name] = value.copy_(before)
            for module, mode in zip(modules, modes):
                module.training = mode
