import os
from pathlib import Path

import pytest
import yaml

from ml_found import read_experiment_name, write_experiment_name
from ml_found.experiment.name import (
    MAX_NAME_BYTES, MAX_TITLE_LENGTH, NAME_FILE, NAME_FORMAT_VERSION
)


def test_write_and_read(tmp_path: Path) -> None:
    """
    書いた名前を読めることと, ファイルの形が文書のとおりであることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前後の空白は除いて書き, 付け直すと置き換わる
    write_experiment_name(tmp_path, "  rain の列を足した  ")
    data = yaml.safe_load((tmp_path / NAME_FILE).read_text(encoding="utf-8"))
    assert data == {
        "format_version": NAME_FORMAT_VERSION, "title": "rain の列を足した"
    }
    assert read_experiment_name(tmp_path) == "rain の列を足した"
    write_experiment_name(str(tmp_path), "湿度も足した")
    assert read_experiment_name(str(tmp_path)) == "湿度も足した"

    # 一時ファイルは残らない
    assert sorted(path.name for path in tmp_path.iterdir()) == [NAME_FILE]


def test_remove_name(tmp_path: Path) -> None:
    """
    None か空白だけの名前でファイルを消し, 名前が無いものになることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 名前の無い実験は None
    assert read_experiment_name(tmp_path) is None

    # 外すとファイルが消え, 無いファイルを外してもエラーにならない
    write_experiment_name(tmp_path, "名前")
    write_experiment_name(tmp_path, "   ")
    assert not (tmp_path / NAME_FILE).exists()
    write_experiment_name(tmp_path, "名前")
    write_experiment_name(tmp_path, None)
    assert read_experiment_name(tmp_path) is None
    write_experiment_name(tmp_path, None)


def test_write_rejects(tmp_path: Path) -> None:
    """
    書けない名前と場所をエラーにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 長すぎる名前と文字でない名前
    with pytest.raises(ValueError, match="文字までにしてください"):
        write_experiment_name(tmp_path, "あ" * (MAX_TITLE_LENGTH + 1))
    with pytest.raises(TypeError, match="文字か None"):
        write_experiment_name(tmp_path, 3)  # type: ignore[arg-type]
    write_experiment_name(tmp_path, "あ" * MAX_TITLE_LENGTH)
    assert read_experiment_name(tmp_path) == "あ" * MAX_TITLE_LENGTH

    # 無いディレクトリには作らない
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="実験のディレクトリがありません"):
        write_experiment_name(missing, "名前")
    assert not missing.exists()


@pytest.mark.parametrize("content", [
    "format_version: 1\ntitle: [壊れた",
    "- 名前\n",
    "title: 名前\n",
    "format_version: '1'\ntitle: 名前\n",
    "format_version: true\ntitle: 名前\n",
    "format_version: 0\ntitle: 名前\n",
    f"format_version: {NAME_FORMAT_VERSION + 1}\ntitle: 名前\n",
    "format_version: 1\ntitle: 3\n",
    "format_version: 1\ntitle: '  '\n",
    "format_version: 1\n",
    "",
    # 入れ子が深すぎる YAML (読むと RecursionError になる)
    "format_version: 1\ntitle: " + "[" * 30000,
    # 上限より長い名前 (ML-Found を使わずに書いた場合)
    "format_version: 1\ntitle: " + "名" * (MAX_TITLE_LENGTH + 1) + "\n",
])
def test_broken_files_have_no_name(tmp_path: Path, content: str) -> None:
    """
    壊れたファイル, 新しいバージョンのファイル, 長すぎる名前のファイルを,
    名前が無いものとして読むことを確認する関数 (画面が止まらないように)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    content: str
        name.yaml の中身

    Returns
    ----------
    None
    """
    (tmp_path / NAME_FILE).write_text(content, encoding="utf-8")
    assert read_experiment_name(tmp_path) is None


def test_unreadable_files_have_no_name(tmp_path: Path) -> None:
    """
    大きすぎるファイル, 読めないバイト列, リンク, ディレクトリを, 名前が無い
    ものとして読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 上限を超える大きさ
    path = tmp_path / NAME_FILE
    path.write_text(
        "format_version: 1\ntitle: 名前\n" + "#" * MAX_NAME_BYTES,
        encoding="utf-8"
    )
    assert read_experiment_name(tmp_path) is None

    # UTF-8 でないバイト列
    path.write_bytes(b"format_version: 1\ntitle: \xff\xfe\n")
    assert read_experiment_name(tmp_path) is None

    # 実験の外を指すリンク
    path.unlink()
    outside = tmp_path / "outside.yaml"
    outside.write_text("format_version: 1\ntitle: 外\n", encoding="utf-8")
    os.symlink(outside, path)
    assert read_experiment_name(tmp_path) is None

    # ディレクトリ
    path.unlink()
    path.mkdir()
    assert read_experiment_name(tmp_path) is None


def test_read_title_at_limit(tmp_path: Path) -> None:
    """
    上限ちょうどの長さの名前は読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    title = "名" * MAX_TITLE_LENGTH
    (tmp_path / NAME_FILE).write_text(
        f"format_version: 1\ntitle: {title}\n", encoding="utf-8"
    )
    assert read_experiment_name(tmp_path) == title
