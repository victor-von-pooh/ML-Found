# 絵にする値が, 写真か, 数値の配列から求めた場 (板が動いた量, 温度など) かを, 学習
# に使ったデータセットの説明から見分ける部分. 値の範囲だけでは, 0.6 まで動いた量と
# 1 色の写真を見分けられず, 少ししか動かない所の絵が真っ黒になる
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Optional

from ml_found.compose.portable import sources_of
from ml_found.experiment.task import read_dataset_yaml, resolve_from

# 前処理の手順を書いたファイルの名前と, 画素の値を元の数 (深度の距離など) のまま使
# う手順の名前 (ML-EDA が書く)
RECIPE_FILE, RAW_STEP = "recipe.yaml", "raw_values"

# 1 件の中身の名前と, 組にした正解の配列の名前 (ML-EDA が付ける)
MAIN, TARGETS = "x", ("target", "y")


class Photos(NamedTuple):
    # known は, 式で使う名前から, 写真なら True, 数値の配列なら False. rest は, ほか
    # の値 (モデルの答えなど) が数値と分かれば False, 値の範囲から決めるなら None
    known: dict[str, bool]
    rest: Optional[bool]

    def is_photo(self, name: str) -> Optional[bool]:
        """
        式の値が写真かを返す関数

        Parameters
        ----------
        name: str
            式の文 (データの名前だけなら, その種類から決まる)

        Returns
        ----------
        photo: Optional[bool]
            写真なら True, 数値なら False, 分からなければ None
        """
        photo = self.known.get(name, self.rest)

        return photo


def is_field(looks: Iterable[Optional[bool]]) -> bool:
    """
    同じ明るさの決め方で並べる値が, 写真でなく数値の場かを返す関数

    Parameters
    ----------
    looks: Iterable[Optional[bool]]
        値ごとの, 写真か (Photos の is_photo)

    Returns
    ----------
    field: bool
        数値と分かる値があり, 写真と分かる値が無ければ True
    """
    found = set(looks)
    field = False in found and True not in found

    return field


def read_photos(experiment: Any) -> Photos:
    """
    学習に使ったデータセットの説明から, 値が写真かの見分け方を決める関数

    Parameters
    ----------
    experiment: Any
        実験 (config の data に, データセットの場所と, 式の名前からデータの中の名
        前がある)

    Returns
    ----------
    photos: Photos
        見分け方 (データセットを使わない課題や, 説明を読めないときは, 全て値の範
        囲から決める)
    """
    info, place = dataset_notes(experiment)
    if not info:
        return Photos({}, None)

    parts = part_looks(info, place)
    sources = {
        name: source.get("of") if isinstance(source, Mapping) else source
        for name, source in sources_of(experiment).items()
    }
    known = {name: parts[source] for name, source in sources.items()
             if isinstance(source, str) and source in parts}

    # 文だけを渡して絵を作る課題もあるので, 文があれば値の範囲から決める
    kinds = [info.get("kind"), *(item.get("kind") for item
                                 in listed(info, "materials"))]
    rest = None if True in parts.values() or "text" in kinds else False
    photos = Photos(known, rest)

    return photos


def dataset_notes(experiment: Any) -> tuple[dict, Optional[Path]]:
    """
    学習に使ったデータセットの説明と, 場所を返す関数

    Parameters
    ----------
    experiment: Any
        実験 (config の data.dataset に, データセットの場所がある)

    Returns
    ----------
    notes: tuple[dict, Optional[Path]]
        説明 (dataset.yaml の中身) とディレクトリ. データセットを使わない課題では,
        空の辞書と None. 説明を読めなければ, 空の辞書とディレクトリ
    """
    data = (getattr(experiment, "cfg", None) or {}).get("data") or {}
    written = data.get("dataset") if hasattr(data, "get") else None
    if not isinstance(written, str) or not written.strip():
        return {}, None
    place = resolve_from(written, Path(experiment.project_dir))
    notes = read_notes(place), place

    return notes


def part_looks(info: Mapping, place: Path) -> dict[str, bool]:
    """
    データセットの中の配列ごとに, 写真か数値かを決める関数

    Parameters
    ----------
    info: Mapping
        データセットの説明 (dataset.yaml の中身)
    place: Path
        データセットのディレクトリ

    Returns
    ----------
    parts: dict[str, bool]
        データセットの中の名前から, 写真なら True, 数値の配列なら False (表の列,
        文, 音などは入れない)
    """
    kinds = {item.get("name"): item.get("kind")
             for item in listed(info, "materials")} or {
        MAIN: info.get("kind")
    }
    parts = {name: kind == "image" for name, kind in kinds.items()
             if kind in ("image", "array")}

    # 深度のように, 画素を元の数のまま使う画像は数値とみなす
    if True in parts.values():
        recipe = read_notes(place / RECIPE_FILE)
        steps = {MAIN: recipe, **{item.get("name"): item for item
                                  in listed(recipe, "materials")}}
        parts = {name: photo and RAW_STEP not in [
            step.get("op") for step
            in listed(steps.get(name, {}), "item_steps")
        ] for name, photo in parts.items()}

    # 組にした正解の配列は, 入力データとは別に書かれている
    if info.get("kind") == "array":
        parts = {**dict.fromkeys(TARGETS, False), **parts}

    return parts


def read_notes(path: Path) -> dict:
    """
    データセットに付いた説明のファイルを読む関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリか, ファイル

    Returns
    ----------
    notes: dict
        中身 (無いか, 読めなければ空. 絵を残すことは止めない)
    """
    try:
        notes = read_dataset_yaml(path)
    except (OSError, ValueError):
        notes = {}

    return notes


def listed(notes: Mapping, key: str) -> list[dict]:
    """
    説明の中の, 辞書の並びを返す関数

    Parameters
    ----------
    notes: Mapping
        説明の中身
    key: str
        項目の名前

    Returns
    ----------
    items: list[dict]
        並び (書いていないか, 形が違えば空)
    """
    given = notes.get(key)
    items = [item for item in given if isinstance(item, dict)] if (
        isinstance(given, list)
    ) else []

    return items
