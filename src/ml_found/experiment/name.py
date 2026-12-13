import os
from pathlib import Path
from typing import Optional, Union

import yaml

from ml_found.experiment.results import new_temp
from ml_found.utils.files import read_plain_file

# 実験の名前を入れるファイル (学習・評価の段階が付けた名前)
NAME_FILE = "name.yaml"

# name.yaml の形式のバージョン (項目の意味を変えるか消す場合に上げる.
# docs/FORMAT.md)
NAME_FORMAT_VERSION = 1

# 名前の長さの上限 (文字の数. 一覧と見出しに出す短い名前には十分な長さ)
MAX_TITLE_LENGTH = 200

# 読む name.yaml の大きさの上限 (200 文字の名前を UTF-8 で書いても収まる大きさ)
MAX_NAME_BYTES = 64 * 1024


def read_experiment_name(
    run_dir: Union[str, os.PathLike]
) -> Optional[str]:
    """
    実験のディレクトリの name.yaml から実験の名前を読む関数

    Parameters
    ----------
    run_dir: Union[str, os.PathLike]
        実験のディレクトリ

    Returns
    ----------
    title: Optional[str]
        実験の名前 (前後の空白を除いたもの). 次の場合は名前が無いものとして
        None

        - name.yaml が無い
        - name.yaml が通常のファイルでない
        - name.yaml が MAX_NAME_BYTES を超える
        - 壊れた YAML (入れ子が深すぎるものを含む)
        - format_version が 1 以上の整数でない, または
          NAME_FORMAT_VERSION より新しい
        - title が文字列でない, または空, または MAX_TITLE_LENGTH
          (200 文字) を超える
    """
    # 無い場合, 通常のファイルでない場合, 壊れた場合は名前が無いものとして
    # None (画面が落ちず, 実験の外を読まず, FIFO で止まらないため)
    path = Path(run_dir) / NAME_FILE
    content = read_plain_file(path.parent, NAME_FILE, MAX_NAME_BYTES)
    if content is None:
        return None
    try:
        data = yaml.safe_load(content.decode("utf-8"))
    except (ValueError, RecursionError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None

    # 新しいバージョンは title の意味が変わったかもしれないので, 名前が無い
    # ものとして扱う (名前は 1 つの値なので, 読める項目だけで名前を作ることはできない)
    version = data.get("format_version")
    if (
        not isinstance(version, int) or isinstance(version, bool)
        or not 1 <= version <= NAME_FORMAT_VERSION
    ):
        return None

    # 名前は空でなく, 上限の長さまでの文字列だけ (ML-Found を使わずに書く
    # 側もあるので, 長い名前で一覧と見出しが崩れないように読む側でも確認)
    title = data.get("title")
    if not isinstance(title, str):
        return None
    text = title.strip()
    if not text or len(text) > MAX_TITLE_LENGTH:
        return None

    return text


def write_experiment_name(
    run_dir: Union[str, os.PathLike], title: Optional[str]
) -> None:
    """
    実験の名前を実験のディレクトリの name.yaml に書く関数

    Parameters
    ----------
    run_dir: Union[str, os.PathLike]
        実験のディレクトリ (既にあるディレクトリ)
    title: Optional[str]
        実験の名前. 前後の空白を除いて書く. None か空白だけの場合は
        name.yaml を消す (名前を外す)

    Returns
    ----------
    None
    """
    # 実験のディレクトリが無い場所には書かない (name.yaml だけのディレクトリを
    # 作らないため)
    folder = Path(run_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"実験のディレクトリがありません: {folder}")
    path = folder / NAME_FILE

    # 名前を外す場合は消す (無いファイルは「名前が無い」)
    if title is not None and not isinstance(title, str):
        raise TypeError(
            f"実験の名前は文字か None にしてください: {type(title).__name__}"
        )
    text = (title or "").strip()
    if not text:
        path.unlink(missing_ok=True)
        return
    if len(text) > MAX_TITLE_LENGTH:
        raise ValueError(
            f"実験の名前は {MAX_TITLE_LENGTH} 文字までにしてください "
            f"(今は {len(text)} 文字)"
        )

    # 読む側が書きかけを読まないように, 一時ファイルに書いてから置き換える
    # 失敗したら一時ファイルを消す
    data = {"format_version": NAME_FORMAT_VERSION, "title": text}
    temp = new_temp(path)
    try:
        content = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
