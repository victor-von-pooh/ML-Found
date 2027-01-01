import os
from pathlib import Path
from typing import Optional, Union

import yaml

from ml_found.utils.files import new_temp, read_plain_file

# 実験の名前を入れるファイル (学習・評価の段階が付けた名前)
NAME_FILE = "name.yaml"

# name.yaml の形式のバージョン (項目の意味を変える場合に上げる)
NAME_FORMAT_VERSION = 1

# 名前の長さの上限 (文字の数)
MAX_TITLE_LENGTH = 200

# 読む name.yaml の大きさの上限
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
        実験の名前 (前後の空白を除いたもの).
        name.yaml を読めない場合と, title が決まりに合わない場合は None
    """
    # 読めないファイルと壊れたファイルは名前が無いものとして None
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

    # 新しいバージョンは title の意味が変わったかもしれないので None
    version = data.get("format_version")
    if (
        not isinstance(version, int) or isinstance(version, bool)
        or not 1 <= version <= NAME_FORMAT_VERSION
    ):
        return None

    # 長い名前で一覧と見出しが崩れないように, 読む側でも長さを確認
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
        実験の名前 (前後の空白を除いて書く). None なら name.yaml を消す

    Returns
    ----------
    None
    """
    # name.yaml だけのディレクトリを作らないよう, 無い場所には書かない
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

    # 読む側が書きかけを読まないように, 一時ファイルから置き換える
    data = {"format_version": NAME_FORMAT_VERSION, "title": text}
    temp = new_temp(path)
    try:
        content = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
