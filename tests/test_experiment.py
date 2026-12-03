from datetime import datetime
from pathlib import Path
import subprocess

import pytest
import torch

from ml_found.config.loader import load_config
from ml_found.experiment.env_info import get_ml_found_info
from ml_found.experiment.setup import (
    Experiment, make_run_dir, start_experiment
)
from ml_found.utils.requirements import (
    MissingRequirementError, register_requirement, unregister_requirement
)
from test_requirements import hide_modules


def run_experiment(
    project_dir: Path, default_text: str, experiment_text: str = ""
) -> Experiment:
    """
    テスト用の config を書き出して実験を開始する関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    default_text: str
        default の YAML の内容
    experiment_text: str = ""
        experiment の YAML の内容

    Returns
    ----------
    experiment: Experiment
        開始した実験
    """
    # default と experiment を書き出して読み込み
    default_path = project_dir / "default.yaml"
    default_path.write_text(default_text, encoding="utf-8")
    experiment_path = project_dir / "experiment.yaml"
    experiment_path.write_text(experiment_text, encoding="utf-8")
    cfg, diff = load_config(str(default_path), str(experiment_path))

    # 実験を開始
    experiment = start_experiment(cfg, diff, str(project_dir))

    return experiment


def git(args: list, repo_dir: Path) -> None:
    """
    テスト用のリポジトリで git コマンドを実行する関数

    Parameters
    ----------
    args: list
        git に渡す引数
    repo_dir: Path
        リポジトリのディレクトリ

    Returns
    ----------
    None
    """
    # 環境に依存しないようにユーザー名とメールアドレスを指定して実行
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         *args],
        cwd=repo_dir, check=True, capture_output=True
    )


def test_make_run_dir_no_overwrite(tmp_path: Path) -> None:
    """
    同じ日時で作っても別のディレクトリになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ日時で 3 回作成
    now = datetime(2026, 11, 8, 12, 34, 56)
    dirs = [make_run_dir(tmp_path, "outputs", "exp", now) for _ in range(3)]

    assert dirs[0] == tmp_path / "outputs/exp/2026-11-08/12-34-56"
    assert dirs[1].name == "12-34-56_1"
    assert dirs[2].name == "12-34-56_2"


@pytest.mark.parametrize("name", ["", "..", "a/b", "../escape"])
def test_make_run_dir_invalid_name(tmp_path: Path, name: str) -> None:
    """
    ディレクトリ名として使えない実験の名前でエラーになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        正しくない実験の名前

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="experiment.name"):
        make_run_dir(tmp_path, "outputs", name, datetime.now())


def test_start_experiment(tmp_path: Path) -> None:
    """
    実験の開始で保存先とログと config が用意されることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 実験を開始
    experiment = run_experiment(
        tmp_path, "experiment:\n  name: sample\n  device: cpu\n",
        "trainer:\n  epochs: 3\n"
    )
    log_text = (experiment.run_dir / "train.log").read_text(encoding="utf-8")

    assert experiment.run_dir.parent.parent == tmp_path / "outputs/sample"
    assert (experiment.run_dir / "config.yaml").exists()
    assert (experiment.run_dir / "diff.yaml").exists()
    assert experiment.device.type == "cpu"
    assert "trainer.epochs: 100 -> 3" in log_text
    assert "パッケージ一覧" in log_text


def test_git_info_before_run_dir(tmp_path: Path) -> None:
    """
    出力先を作る前に git の情報を集め, 変更がある場合は差分を保存することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # outputs を無視しないリポジトリを作り, config を commit
    default_text = "experiment:\n  device: cpu\n"
    (tmp_path / "default.yaml").write_text(default_text, encoding="utf-8")
    (tmp_path / "experiment.yaml").write_text("", encoding="utf-8")
    git(["init"], tmp_path)
    git(["add", "."], tmp_path)
    git(["commit", "-m", "init"], tmp_path)

    # 変更が無い状態で実験を開始
    experiment = run_experiment(tmp_path, default_text)
    log_text = (experiment.run_dir / "train.log").read_text(encoding="utf-8")

    assert "未コミットの変更: 0 ファイル" in log_text
    assert not (experiment.run_dir / "git_diff.patch").exists()

    # commit 済みのファイルを変更して実験を開始
    experiment = run_experiment(tmp_path, default_text + "# changed\n")
    patch = (experiment.run_dir / "git_diff.patch").read_text(
        encoding="utf-8"
    )

    assert "+# changed" in patch


def test_git_diff_patch(tmp_path: Path) -> None:
    """
    未追跡のファイルや UTF-8 でないファイルを含む差分を, 適用できる形で保存することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 末尾が空行のファイルを commit
    default_text = "experiment:\n  device: cpu\n"
    (tmp_path / "default.yaml").write_text(default_text, encoding="utf-8")
    (tmp_path / "experiment.yaml").write_text("", encoding="utf-8")
    (tmp_path / "f.txt").write_text("a\nb\n\nc\n\n", encoding="utf-8")
    git(["init"], tmp_path)
    git(["add", "."], tmp_path)
    git(["commit", "-m", "init"], tmp_path)

    # commit 済みのファイルを変え, 未追跡のファイルと UTF-8 でないファイルの追加
    (tmp_path / "f.txt").write_text("a\nB\n\nc\n\n", encoding="utf-8")
    (tmp_path / "new.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("café\n".encode("latin-1"))

    # 実験を開始
    experiment = run_experiment(tmp_path, default_text)
    patch_path = experiment.run_dir / "git_diff.patch"
    patch = patch_path.read_bytes()

    # 差分を逆向きに適用できるかの確認
    result = subprocess.run(
        ["git", "apply", "--check", "-R", str(patch_path)],
        cwd=tmp_path, capture_output=True
    )

    assert b"+++ b/new.py" in patch
    assert b"+++ b/latin1.txt" in patch
    assert result.returncode == 0, result.stderr


def test_invalid_device(tmp_path: Path) -> None:
    """
    使えないデバイスを指定すると出力先を作らずにエラーになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # この環境で使えないデバイスの選択
    device = "cpuu" if torch.cuda.is_available() else "cuda"

    with pytest.raises(ValueError):
        run_experiment(tmp_path, f"experiment:\n  device: {device}\n")
    assert not (tmp_path / "outputs").exists()


def test_ml_found_info() -> None:
    """
    git 管理された ML-Found の場合に commit id が取得できることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ML-Found のバージョンの情報を取得
    info = get_ml_found_info()

    assert "commit id:" in info


def always_found() -> bool:
    """
    いつも入っているとする確認の方法の関数

    Parameters
    ----------
    None

    Returns
    ----------
    found: bool
        いつも True
    """
    # 確かめずに入っている扱い
    found = True

    return found


def test_requires_missing_stops_before_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    config の requires の機能が足りなければ, 入れ方を示して出力先を作らずに
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        Gymnasium が入っていないように見せるのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"gymnasium"})
    with pytest.raises(MissingRequirementError) as info:
        run_experiment(
            tmp_path, "experiment:\n  device: cpu\nrequires: [rl]\n"
        )
    assert info.value.feature == "rl"
    assert 'pip install -e "./ML-Found[rl]"' in str(info.value)
    assert not (tmp_path / "outputs").exists()


def test_requires_experiment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    experiment の requires が default の requires を置き換え (足し合わず),
    書いた機能だけを確かめることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        Gymnasium が入っていないように見せるのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"gymnasium"})
    register_requirement(
        "test_found", "いつも入っている機能",
        [{"kind": "function", "name": "always", "function": always_found}],
        {"kind": "pip", "packages": ["nothing"]}
    )
    try:
        # default の [rl] を空のリストと入っている機能で置き換え
        default = "experiment:\n  device: cpu\nrequires: [rl]\n"
        experiment = run_experiment(tmp_path, default, "requires: []\n")
        assert experiment.cfg.requires == []
        experiment = run_experiment(
            tmp_path, default, "requires: [test_found]\n"
        )
        assert list(experiment.cfg.requires) == ["test_found"]

        # null は何も確かめず, 値の参照は解決して確かめる
        run_experiment(tmp_path, default, "requires: null\n")
        with pytest.raises(MissingRequirementError):
            run_experiment(
                tmp_path,
                "experiment:\n  device: cpu\nfeature: rl\n"
                "requires: ['${feature}']\n"
            )
    finally:
        unregister_requirement("test_found")


def test_requires_only_in_default(tmp_path: Path) -> None:
    """
    default に無い requires を experiment で書くとエラーになることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="requires"):
        run_experiment(
            tmp_path, "experiment:\n  device: cpu\n", "requires: []\n"
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("rl", "リストで書いて"),
        ("[rl, rl]", "2 回以上"),
        ("[1]", "リストで書いて"),
        ("['']", "リストで書いて"),
        ("{rl: true}", "リストで書いて"),
        ("[nothing_like_this]", "登録簿にありません. 登録済み: .*rl"),
        ("['${missing}']", "解決できません")
    ]
)
def test_requires_invalid(tmp_path: Path, value: str, message: str) -> None:
    """
    requires の書き方のエラーと登録簿に無い名前が, 出力先を作る前に分かり
    やすいエラーになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    value: str
        requires に書く YAML の値
    message: str
        エラーの文に含まれるべき文字

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message):
        run_experiment(
            tmp_path, f"experiment:\n  device: cpu\nrequires: {value}\n"
        )
    assert not (tmp_path / "outputs").exists()
