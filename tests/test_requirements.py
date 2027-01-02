import json
import pickle
import re
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from ml_found import describe_requirements, environment_packages, require
from ml_found.utils import requirements
from ml_found.utils.requirements import (
    MissingRequirementError, register_requirement, unregister_requirement
)


def hide_modules(
    monkeypatch: pytest.MonkeyPatch, hidden: set[str]
) -> None:
    """
    決めたモジュールが入っていないように見せる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う
    hidden: set[str]
        入っていないように見せるモジュールの名前

    Returns
    ----------
    None
    """
    # 元の確認の方法を残し, 隠す名前だけ見つからない扱い
    original = requirements.module_found
    monkeypatch.setattr(
        requirements, "module_found",
        HiddenModules(original, hidden)
    )


class HiddenModules:
    def __init__(self, original: Callable[[str], bool], hidden: set[str]):
        # 元の関数と隠す名前を保存
        self.original = original
        self.hidden = hidden

    def __call__(self, name: str) -> bool:
        """
        隠す名前なら見つからないとし, それ以外は元の関数で確かめる関数

        Parameters
        ----------
        name: str
            モジュールの名前

        Returns
        ----------
        found: bool
            見つかった場合は True
        """
        # 隠す名前の判定
        if name in self.hidden:
            found = False
            return found
        found = self.original(name)

        return found


def test_describe_lists_seeded_features() -> None:
    """
    登録簿に rl, mujoco, ros2, cuda があり, JSON にできることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    entries = {entry["name"]: entry for entry in describe_requirements()}

    # 4 つの機能と, pip か公式の手順の入れ方
    assert {"rl", "mujoco", "ros2", "cuda"} <= set(entries)
    assert entries["rl"]["install"]["kind"] == "pip"
    assert entries["rl"]["install"]["extra"] == "rl"
    command = entries["rl"]["install"]["command"]
    assert command == 'pip install "gymnasium>=1.0"'
    assert entries["mujoco"]["install"]["extra"] == "mujoco"
    assert entries["mujoco"]["note"]
    assert entries["ros2"]["install"]["kind"] == "guide"
    assert entries["ros2"]["install"]["url"].startswith("https://")
    assert entries["ros2"]["match"] == "any"
    assert entries["cuda"]["install"]["kind"] == "guide"
    assert entries["cuda"]["checks"][0]["kind"] == "function"

    # 確かめた結果は真偽値で, 関数そのものは含まず JSON にできる
    assert all(
        isinstance(entry["available"], bool) for entry in entries.values()
    )
    json.dumps(describe_requirements())


def test_describe_without_check() -> None:
    """
    確かめない場合は結果が None になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    entries = describe_requirements(["rl"], check=False)

    # 指定した機能だけで, 確かめた結果は無い
    assert [entry["name"] for entry in entries] == ["rl"]
    assert entries[0]["available"] is None
    assert entries[0]["checks"][0]["ok"] is None


def test_unknown_feature() -> None:
    """
    知らない機能の名前は登録済みの名前を添えてエラーになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="登録済み"):
        require("unknown")
    with pytest.raises(ValueError, match="unknown"):
        describe_requirements(["unknown"])


def test_require_missing_pip_package(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    pip で入るものが無い場合に, コマンドを添えて止まることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        gymnasium を隠すのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"gymnasium"})

    # 足りないものと, pip と追加の依存のコマンドをメッセージに含む
    with pytest.raises(MissingRequirementError) as info:
        require("rl")
    message = str(info.value)
    assert "gymnasium" in message
    assert 'pip install "gymnasium>=1.0"' in message
    assert 'pip install -e "./ML-Found[rl]"' in message
    assert info.value.feature == "rl"
    assert info.value.missing == ["gymnasium"]
    assert isinstance(info.value, ImportError)

    # 一覧でも入っていない判定
    entry = describe_requirements(["rl"])[0]
    assert entry["available"] is False


def test_require_missing_guide(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    pip で入らないものが無い場合に, 公式の手順へ案内することを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        rclpy と ros2 のコマンドを隠すのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"rclpy"})
    monkeypatch.setattr(requirements.shutil, "which", NoCommand())

    # pip のコマンドではなく URL と補足
    with pytest.raises(MissingRequirementError) as info:
        require("ros2")
    message = str(info.value)
    assert "https://docs.ros.org/" in message
    assert "pip install" not in message
    assert "補足" in message


def test_ros2_any_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    ros2 はコマンドか rclpy のどちらかがあれば入っているとすることを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        rclpy を隠し, コマンドがあることにするのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"rclpy"})
    monkeypatch.setattr(requirements.shutil, "which", SomeCommand())

    # コマンドだけでも入っている判定
    require("ros2")
    entry = describe_requirements(["ros2"])[0]
    assert entry["available"] is True
    assert [item["ok"] for item in entry["checks"]] == [False, True]


class NoCommand:
    def __call__(self, name: str) -> None:
        """
        どのコマンドも無いことにする関数

        Parameters
        ----------
        name: str
            コマンドの名前

        Returns
        ----------
        path: None
            無いことを表す None
        """
        # コマンドが無い目印
        path = None

        return path


class SomeCommand:
    def __call__(self, name: str) -> str:
        """
        どのコマンドもあることにする関数

        Parameters
        ----------
        name: str
            コマンドの名前

        Returns
        ----------
        path: str
            仮のパス
        """
        # コマンドがある目印の仮のパス
        path = f"/bin/{name}"

        return path


def test_cuda_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    cuda の確認の方法が torch.cuda.is_available に従うことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        torch.cuda.is_available を差し替えるのに使う

    Returns
    ----------
    None
    """
    # 使えない場合は公式の手順を添えたエラー
    monkeypatch.setattr(requirements.torch.cuda, "is_available", NoCuda())
    with pytest.raises(MissingRequirementError, match="pytorch.org"):
        require("cuda")

    # 確かめる関数のエラーは使えないとして記録
    monkeypatch.setattr(requirements.torch.cuda, "is_available", Broken())
    entry = describe_requirements(["cuda"])[0]
    assert entry["available"] is False
    assert "RuntimeError" in entry["checks"][0]["error"]


class NoCuda:
    def __call__(self) -> bool:
        """
        CUDA を使えないことにする関数

        Parameters
        ----------
        None

        Returns
        ----------
        available: bool
            いつも False
        """
        # 使えない目印
        available = False

        return available


class Broken:
    def __call__(self) -> bool:
        """
        いつもエラーを出す関数

        Parameters
        ----------
        None

        Returns
        ----------
        result: bool
            返らない
        """
        # 確認の方法のエラーの再現
        raise RuntimeError("壊れた確認の方法")


def test_register_requirement() -> None:
    """
    プロジェクトの機能を登録して一覧と require に使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    register_requirement(
        "fake", "入っていないもの",
        [{"kind": "module", "name": "no_such_module_for_ml_found"}],
        {"kind": "pip", "packages": ["no-such-package"]}
    )
    try:
        entry = describe_requirements(["fake"])[0]
        assert entry["available"] is False
        with pytest.raises(MissingRequirementError, match="no-such-package"):
            require("fake")
    finally:
        unregister_requirement("fake")
    assert "fake" not in {entry["name"] for entry in describe_requirements()}


def test_register_requirement_errors() -> None:
    """
    登録の書き方のエラーと, ML-Found の機能の上書きを止めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    module = [{"kind": "module", "name": "x"}]
    with pytest.raises(ValueError, match="上書き"):
        register_requirement("rl", "", module, {"kind": "pip",
                                                 "packages": ["x"]})
    with pytest.raises(ValueError, match="1 つ以上"):
        register_requirement("a", "", [], {"kind": "pip", "packages": ["x"]})
    with pytest.raises(ValueError, match="packages"):
        register_requirement("a", "", module, {"kind": "pip"})
    with pytest.raises(ValueError, match="url"):
        register_requirement("a", "", module, {"kind": "guide"})
    with pytest.raises(ValueError, match="function"):
        register_requirement(
            "a", "", [{"kind": "function", "name": "f"}],
            {"kind": "guide", "url": "https://example.com/"}
        )
    with pytest.raises(ValueError, match="除けません"):
        unregister_requirement("cuda")


def test_missing_requirement_error_pickles() -> None:
    """
    MissingRequirementError が pickle で送れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    error = MissingRequirementError(
        "rl", ["gymnasium"],
        {"kind": "pip", "extra": "rl", "packages": ["gymnasium>=1.0"],
         "url": None},
        "補足", ["mujoco (2.0. 3.0 以上が必要)"]
    )

    # 作り直しても属性とメッセージが同じ
    copied = pickle.loads(pickle.dumps(error))
    assert str(copied) == str(error)
    assert copied.feature == "rl"
    assert copied.missing == ["gymnasium"]
    assert copied.note == "補足"
    assert copied.outdated == ["mujoco (2.0. 3.0 以上が必要)"]


@pytest.mark.parametrize(
    "feature, modules, packages",
    [
        ("eda", ["ml_eda", "pyarrow"], ["ml-eda[parquet] @ git+https://"
         "github.com/victor-von-pooh/ML-EDA.git"]),
        ("modelcontrol", ["ml_modelcontrol"], ["ml-modelcontrol @ git+"
         "https://github.com/victor-von-pooh/ML-ModelControl.git"]),
        ("formula", ["ml_modelcontrol.formula"], ["ml-modelcontrol @ git+"
         "https://github.com/victor-von-pooh/ML-ModelControl.git"]),
        ("inference", ["ml_inference", "pyarrow"], [
            "ml-inference @ git+"
            "https://github.com/victor-von-pooh/ML-Inference.git",
            "ml-eda[parquet] @ git+https://"
            "github.com/victor-von-pooh/ML-EDA.git",
            "ml-modelcontrol @ git+"
            "https://github.com/victor-von-pooh/ML-ModelControl.git"
        ])
    ]
)
def test_ml_library_features(
    monkeypatch: pytest.MonkeyPatch, feature: str, modules: list[str],
    packages: list[str]
) -> None:
    """
    段階ごとのライブラリの機能が, import の名前で確かめ, git から pip で
    入れる案内になることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        モジュールを隠すのに使う
    feature: str
        機能の名前
    modules: list[str]
        確かめる import の名前 (ML-EDA は parquet を読む pyarrow も)
    packages: list[str]
        pip に渡す指定 (ML-Inference は求めるライブラリも並べる)

    Returns
    ----------
    None
    """
    entry = describe_requirements([feature], check=False)[0]
    command = "pip install " + " ".join(f'"{item}"' for item in packages)

    # import の名前の確認の方法と, git の URL の pip の入れ方
    assert entry["checks"] == [
        {"kind": "module", "name": module, "ok": None, "error": None,
         "version": None, "min_version": None}
        for module in modules
    ]
    assert entry["install"]["kind"] == "pip"
    assert entry["install"]["packages"] == packages
    assert entry["install"]["command"] == command
    assert entry["install"]["extra"] is None
    assert entry["install"]["extra_command"] is None

    # 無ければ pip のコマンドを添えて止まる
    hide_modules(monkeypatch, set(modules))
    with pytest.raises(MissingRequirementError) as error:
        require(feature)
    assert error.value.missing == modules
    assert command in str(error.value)


def test_environment_packages() -> None:
    """
    環境に入れる pip の指定が, ML-Found 自身と pip で入る機能の順になる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    packages = environment_packages(["eda", "rl", "cuda", "mujoco"])

    # ML-Found が先頭, 同じ指定は 1 回, pip で入らない cuda は含めない
    assert packages == [
        "ml-found @ git+https://github.com/victor-von-pooh/ML-Found.git",
        "ml-eda[parquet] @ git+https://github.com/victor-von-pooh/ML-EDA.git",
        "gymnasium>=1.0", "mujoco"
    ]

    # ML-Found 自身を除く場合と, 何も要らない場合
    # ML-Inference は, 求める ML-EDA と ML-ModelControl も git の URL で並べる
    assert environment_packages(["inference"], include_found=False) == [
        "ml-inference @ git+https://github.com/victor-von-pooh/"
        "ML-Inference.git",
        "ml-eda[parquet] @ git+https://github.com/victor-von-pooh/ML-EDA.git",
        "ml-modelcontrol @ git+https://github.com/victor-von-pooh/"
        "ML-ModelControl.git"
    ]
    assert environment_packages([], include_found=False) == []

    # 登録簿に無い名前はエラー
    with pytest.raises(ValueError, match="登録済み"):
        environment_packages(["eda", "unknown"])


def test_environment_packages_pinned() -> None:
    """
    revisions を渡すと, git の URL で入れるものだけが決めたコミットに
    固定されることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = "78be9ea1e836d258e578d8882f142313092e6cba"
    eda = "a703f7008d4da49eed2ead2de7fae8ad5040b8bb"
    packages = environment_packages(
        ["eda", "inference", "rl"],
        revisions={"ml-found": found, "ML_EDA": eda, "ml-inference": "8593e1b"}
    )

    # 名前は大文字と _ をそろえて引き, 対応に無い ML-ModelControl は main,
    # git の URL でない gymnasium はそのまま. 同じ ML-EDA は 1 回だけ
    github = "https://github.com/victor-von-pooh"
    assert packages == [
        f"ml-found @ git+{github}/ML-Found.git@{found}",
        f"ml-eda[parquet] @ git+{github}/ML-EDA.git@{eda}",
        f"ml-inference @ git+{github}/ML-Inference.git@8593e1b",
        f"ml-modelcontrol @ git+{github}/ML-ModelControl.git",
        "gymnasium>=1.0"
    ]

    # 空の対応は固定しない
    assert environment_packages(["eda"], revisions={}) == (
        environment_packages(["eda"])
    )


@pytest.mark.parametrize(
    "revisions, message",
    [
        ({"ml-eda": "main"}, "16 進"),
        ({"ml-eda": "a703f7"}, "16 進"),
        ({"ml-eda": "A703F70"}, "16 進"),
        ({"ml-eda": "a703f70\n"}, "16 進"),
        ({"ml-eda": 1234567}, "16 進"),
        ({"ml-eda[parquet]": "a703f70"}, "パッケージの名前"),
        ({"ml-eda\n": "a703f70"}, "パッケージの名前"),
        ({"ml-infernce": "a703f70"}, "git の URL で入れるパッケージに"),
        ({"torch": "a703f70"}, "git の URL で入れるパッケージに"),
    ]
)
def test_environment_packages_bad_revisions(
    revisions: dict[str, Any], message: str
) -> None:
    """
    コミットでない値と, パッケージの名前でない名前を渡すとエラーになる
    ことを確かめる関数

    Parameters
    ----------
    revisions: dict[str, Any]
        間違った対応
    message: str
        エラーの文に含まれる言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message):
        environment_packages(["eda"], revisions=revisions)


def test_pin_package_keeps_others() -> None:
    """
    既にコミットを付けた指定と, git の URL でない指定は替えないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    revisions = {"ml-eda": "a703f70", "torch": "a703f70"}
    pinned = "ml-eda @ git+https://example.com/ML-EDA.git@v1"
    assert requirements.pin_package(
        "ml-eda @ git+https://example.com/ML-EDA.git\n", revisions
    ) == "ml-eda @ git+https://example.com/ML-EDA.git\n"
    assert requirements.pin_package(pinned, revisions) == pinned
    assert requirements.pin_package("torch>=2.2", revisions) == "torch>=2.2"


class FixedVersion:
    def __init__(self, version: Optional[str]):
        # 返すバージョンの文字を保存
        self.version = version

    def __call__(self, distribution: str) -> Optional[str]:
        """
        どのパッケージにも決めたバージョンを返す関数

        Parameters
        ----------
        distribution: str
            パッケージの名前

        Returns
        ----------
        version: Optional[str]
            決めたバージョンの文字
        """
        # 決めたバージョン
        version = self.version

        return version


@pytest.mark.parametrize(
    "version, minimum, expected",
    [
        ("1.0", "1.0", True),
        ("1.0.0", "1.0", True),
        ("1.2.3", "1.0", True),
        ("10.0", "9.9", True),
        ("0.29.1", "1.0", False),
        ("2.11.0+cpu", "2.2", True),
        ("2.1.0+cu121", "2.2", False),
        ("1.0.0rc1", "1.0", False),
        ("1.0.0a1", "1.0.0.dev1", True),
        ("1.0b2", "1.0rc1", False),
        ("1.0.dev3", "1.0", False),
        ("1.1.dev0", "1.0", True),
        ("1.0.post1", "1.0", True),
        ("1.0.post1.dev2", "1.0.post1", False),
        ("v1.0", "1.0", True),
        ("1!0.1", "1.0", False),
        ("abc", "1.0", None)
    ]
)
def test_version_at_least(
    version: str, minimum: str, expected: Optional[bool]
) -> None:
    """
    バージョンの比べ方が PEP 440 の順に従い, ローカルのバージョンを比べないことを
    確かめる関数

    Parameters
    ----------
    version: str
        入っているバージョンの文字
    minimum: str
        バージョンの下限
    expected: Optional[bool]
        期待する結果 (読めないバージョンは None)

    Returns
    ----------
    None
    """
    assert requirements.version_at_least(version, minimum) is expected


def test_require_outdated_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    バージョンが下限より古い場合に, 入れ方を添えて止まることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        gymnasium があり, バージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.29.1")
    )

    # バージョンが足りないことと, 入っていない時と同じ入れ方の案内
    with pytest.raises(MissingRequirementError) as info:
        require("rl")
    message = str(info.value)
    assert "バージョンが足りません: gymnasium (今は 0.29.1、1.0 以上が必要)" in message
    assert "インストールされていません" not in message
    assert 'pip install "gymnasium>=1.0"' in message
    assert 'pip install -e "./ML-Found[rl]"' in message
    assert info.value.missing == []
    assert info.value.outdated == ["gymnasium (今は 0.29.1、1.0 以上が必要)"]

    # 一覧では入っていない判定で, 入っているバージョンと下限と説明を返す
    entry = describe_requirements(["rl"])[0]
    assert entry["available"] is False
    check = entry["checks"][0]
    assert check["ok"] is False
    assert check["version"] == "0.29.1"
    assert check["min_version"] == "1.0"
    assert "1.0 以上が必要" in check["error"]


def test_require_missing_and_outdated(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    無いものとバージョンが足りないものが両方ある場合に, 分けて案内することを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        mujoco を隠し, gymnasium のバージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr(
        requirements, "module_found", HiddenModules(FoundAll(), {"mujoco"})
    )
    monkeypatch.setattr(requirements, "module_version", FixedVersion("0.28"))

    # 2 つの行で, 入れ方は 1 回
    with pytest.raises(MissingRequirementError) as info:
        require("mujoco")
    message = str(info.value)
    assert "インストールされていません: mujoco" in message
    assert "バージョンが足りません: gymnasium (今は 0.28、1.0 以上が必要)" in message
    assert message.count("次にすること") == 1


@pytest.mark.parametrize("version", [None, "unknown-version"])
def test_unreadable_version_is_available(
    monkeypatch: pytest.MonkeyPatch, version: Optional[str]
) -> None:
    """
    バージョンを読めない場合は止めず, 確かめていないことを残すことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        gymnasium があり, バージョンを読めないことにするのに使う
    version: Optional[str]
        読めたバージョンの文字 (パッケージの情報が無い場合は None)

    Returns
    ----------
    None
    """
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(requirements, "module_version", FixedVersion(version))

    # 使えるものとして扱い, 説明だけ残す
    require("rl")
    check = describe_requirements(["rl"])[0]["checks"][0]
    assert check["ok"] is True
    assert "確認していない" in check["error"]


def test_register_requirement_min_version(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    プロジェクトの機能にもバージョンの下限とバージョンを読むパッケージの名前を書け,
    誤った書き方は止めることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        バージョンを決めるのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    calls = []
    monkeypatch.setattr(requirements, "module_version", RecordVersion(calls))
    register_requirement(
        "fake", "バージョンの要るもの",
        [{"kind": "module", "name": "fake_module", "min_version": "2.0",
          "distribution": "fake-package"}],
        {"kind": "pip", "packages": ["fake-package>=2.0"]}
    )
    try:
        with pytest.raises(MissingRequirementError, match="バージョンが足りません"):
            require("fake")
        assert calls == ["fake-package"]
    finally:
        unregister_requirement("fake")

    # module 以外のバージョンの下限と, 読めないバージョンの文字はエラー
    pip = {"kind": "pip", "packages": ["x"]}
    with pytest.raises(ValueError, match="kind が module の場合だけ"):
        register_requirement(
            "a", "", [{"kind": "command", "name": "x", "min_version": "1"}],
            pip
        )
    with pytest.raises(ValueError, match="バージョンの文字"):
        register_requirement(
            "a", "", [{"kind": "module", "name": "x", "min_version": "new"}],
            pip
        )

    # バージョンの指定, 追加の依存, 空白を含むパッケージの名前はエラー
    for distribution in ["x[extra]", "x>=1.0", "x y", " x", ""]:
        with pytest.raises(ValueError, match="distribution"):
            register_requirement(
                "a", "",
                [{"kind": "module", "name": "x", "min_version": "1.0",
                  "distribution": distribution}],
                pip
            )
    assert "a" not in requirements.REQUIREMENTS


class FoundAll:
    def __call__(self, name: str) -> bool:
        """
        どのモジュールもあることにする関数

        Parameters
        ----------
        name: str
            モジュールの名前

        Returns
        ----------
        found: bool
            いつも True
        """
        # ある目印
        found = True

        return found


class RecordVersion:
    def __init__(self, calls: list[str]):
        # 呼ばれたパッケージの名前を貯めるリストを保存
        self.calls = calls

    def __call__(self, distribution: str) -> str:
        """
        呼ばれたパッケージの名前を残し, 古いバージョンを返す関数

        Parameters
        ----------
        distribution: str
            パッケージの名前

        Returns
        ----------
        version: str
            古いバージョンの文字
        """
        # 名前の記録と古いバージョン
        self.calls.append(distribution)
        version = "1.5"

        return version


def pyproject_minimums() -> dict[str, str]:
    """
    pyproject.toml の任意の依存から, パッケージごとのバージョンの下限を読む関数

    Python 3.10 には tomllib が無いので, 引用符で囲んだ指定を正規表現で
    読む

    Parameters
    ----------
    None

    Returns
    ----------
    minimums: dict[str, str]
        パッケージの名前と下限 (>= の後のバージョン)
    """
    # optional-dependencies の節だけを読む
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = path.read_text(encoding="utf-8")
    section = text.split("[project.optional-dependencies]", 1)[1]
    section = section.split("\n[", 1)[0]
    minimums = {}
    for name, version in re.findall(
        r'"([A-Za-z0-9._-]+)\s*>=\s*([^",;\s]+)"', section
    ):
        minimums[name.lower()] = version

    return minimums


# 入れるだけで確認しないパッケージ (機能の名前, パッケージの名前)
INSTALL_ONLY = {("huggingface", "sentencepiece")}


def test_min_versions_match_pyproject() -> None:
    """
    登録簿のバージョンの下限と pip の指定の下限が, pyproject.toml の任意の依存の
    下限と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    minimums = pyproject_minimums()
    assert minimums.get("gymnasium") == "1.0"
    assert minimums.get("transformers") == "4.40"
    assert minimums.get("sentencepiece") == "0.2"

    # ML-Found が持つ機能の確認の方法と pip の指定ごとの比較
    compared = 0
    for name in requirements.BUILTIN_NAMES:
        spec = requirements.REQUIREMENTS[name]
        for item in spec["checks"]:
            if item.get("min_version") is None:
                continue
            distribution = item.get("distribution") or item["name"]
            assert minimums.get(distribution.lower()) == item["min_version"]
            compared += 1
        for package in spec["install"]["packages"]:
            found = re.fullmatch(r"([A-Za-z0-9._-]+)>=(\S+)", package)
            if found is None or found[1].lower() not in minimums:
                continue
            assert minimums[found[1].lower()] == found[2]

            # pip の指定の下限は確認の方法の下限とも同じ. 入れるだけで確認
            # しないパッケージは, 名指ししたものだけ確認が無くてよい
            checks = [
                item for item in spec["checks"]
                if (item.get("distribution") or item["name"]).lower()
                == found[1].lower()
            ]
            if (name, found[1].lower()) in INSTALL_ONLY:
                assert checks == []
                continue
            assert [item.get("min_version") for item in checks] == [found[2]]
    assert compared >= 3


def test_huggingface_registry_entry() -> None:
    """
    登録簿の huggingface が pip の追加の依存 huggingface で transformers を
    入れ, 環境の指定に入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確認の方法と入れ方 (名前と下限は ML-EDA などの extra とそろえる)
    entry = describe_requirements(["huggingface"], check=False)[0]
    check = entry["checks"][0]
    assert check["kind"] == "module"
    assert check["name"] == "transformers"
    assert check["min_version"] == "4.40"
    assert entry["install"]["kind"] == "pip"
    assert entry["install"]["extra"] == "huggingface"
    assert entry["install"]["command"] == (
        'pip install "transformers>=4.40" "sentencepiece>=0.2"'
    )
    assert entry["install"]["extra_command"] == (
        'pip install -e "./ML-Found[huggingface]"'
    )
    assert entry["install"]["url"].startswith("https://")
    assert "重み" in entry["note"]

    # 環境を作るときの指定 (段階ごとのライブラリと並べても 1 回の pip で入る)
    assert environment_packages(
        ["eda", "huggingface"], include_found=False
    ) == [
        "ml-eda[parquet] @ git+https://github.com/victor-von-pooh/ML-EDA.git",
        "transformers>=4.40",
        "sentencepiece>=0.2"
    ]


def test_require_huggingface(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    transformers が無いか古い場合に, huggingface の入れ方を添えて止まることを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        transformers を隠すのと, バージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    # 入っていない場合
    hide_modules(monkeypatch, {"transformers"})
    with pytest.raises(MissingRequirementError) as info:
        require("huggingface")
    message = str(info.value)
    assert "インストールされていません: transformers" in message
    assert (
        'pip install "transformers>=4.40" "sentencepiece>=0.2"' in message
    )
    assert 'pip install -e "./ML-Found[huggingface]"' in message
    assert info.value.feature == "huggingface"
    assert info.value.missing == ["transformers"]

    # 入っているがバージョンが古い場合
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("4.39.3")
    )
    with pytest.raises(MissingRequirementError) as info:
        require("huggingface")
    assert info.value.missing == []
    assert info.value.outdated == [
        "transformers (今は 4.39.3、4.40 以上が必要)"
    ]

    # 下限以上なら止まらない
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("4.40.0")
    )
    require("huggingface")


def test_require_peft(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    peft が無いか古い場合に, 入れ方を添えて止まることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        peft を隠すのと, バージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    # 環境を作るときは pip の指定 1 つで入る
    assert environment_packages(["peft"], include_found=False) == [
        "peft>=0.14"
    ]

    # 入っていない場合
    hide_modules(monkeypatch, {"peft"})
    with pytest.raises(MissingRequirementError) as info:
        require("peft")
    message = str(info.value)
    assert "インストールされていません: peft" in message
    assert 'pip install "peft>=0.14"' in message
    assert 'pip install -e "./ML-Found[peft]"' in message
    assert info.value.missing == ["peft"]

    # 層を除く指定 (exclude_modules) が無い古いバージョンの場合
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.13.2")
    )
    with pytest.raises(MissingRequirementError) as info:
        require("peft")
    assert info.value.outdated == ["peft (今は 0.13.2、0.14 以上が必要)"]

    # 下限以上なら止まらない
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.14.0")
    )
    require("peft")


def test_require_diffusers(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    diffusers が無いか古い場合に, 入れ方を添えて止まることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        diffusers を隠すのと, バージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    # 環境を作るときは pip の指定 1 つで入る
    assert environment_packages(["diffusers"], include_found=False) == [
        "diffusers>=0.30"
    ]

    # 入っていない場合
    hide_modules(monkeypatch, {"diffusers"})
    with pytest.raises(MissingRequirementError) as info:
        require("diffusers")
    message = str(info.value)
    assert "インストールされていません: diffusers" in message
    assert 'pip install -e "./ML-Found[diffusers]"' in message

    # 潜在表現の大きさをそろえる値が VAE の設定にそろっていない, 古いバージョン
    # の場合
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.27.0")
    )
    with pytest.raises(MissingRequirementError) as info:
        require("diffusers")
    assert info.value.outdated == [
        "diffusers (今は 0.27.0、0.30 以上が必要)"
    ]

    # 下限以上なら止まらない
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.30.0")
    )
    require("diffusers")


def test_require_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    音声を読む依存が無いか古い場合に, 入れ方を添えて止まることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        音声を読むライブラリを隠すのと, バージョンが古いことにするのに使う

    Returns
    ----------
    None
    """
    # 環境を作るときは, m4a を読む av も一緒に入る
    packages = environment_packages(["eda", "audio"], include_found=False)
    assert packages[1:] == ["soundfile>=0.12", "av>=14"]

    hide_modules(monkeypatch, {"soundfile", "av"})
    with pytest.raises(MissingRequirementError) as info:
        require("audio")
    assert info.value.missing == ["soundfile", "av"]
    assert 'pip install -e "./ML-Found[audio]"' in str(info.value)

    # 古いバージョンの場合と, どちらの下限も満たす場合
    monkeypatch.setattr(requirements, "module_found", FoundAll())
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("0.1")
    )
    with pytest.raises(MissingRequirementError) as info:
        require("audio")
    assert "soundfile" in str(info.value) and "av" in str(info.value)
    monkeypatch.setattr(
        requirements, "module_version", FixedVersion("14")
    )
    require("audio")
