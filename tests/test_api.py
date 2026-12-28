import importlib
import subprocess
import sys

import pytest

import ml_found


@pytest.mark.parametrize(
    "module",
    [
        "ml_found", "ml_found.config", "ml_found.experiment",
        "ml_found.training", "ml_found.utils", "ml_found.utils.plotting",
        "ml_found.rl", "ml_found.search", "ml_found.search.runner",
        "ml_found.training.trainer", "ml_found.experiment.setup"
    ]
)
def test_import_in_fresh_process(module: str) -> None:
    """
    どのモジュールから import しても循環 import にならないことを確かめる関数

    Parameters
    ----------
    module: str
        import するモジュールの名前

    Returns
    ----------
    None
    """
    # import の順番で結果が変わらないように新しいプロセスで import
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("hide_torch", [False, True])
def test_names_without_torch(hide_torch: bool) -> None:
    """
    パッケージと名前の表 (SKIP_REASONS, OPTIMIZER_PARAM_NAMES など) を
    読むだけでは PyTorch を読み込まず, PyTorch が無い環境でも読めることを
    確かめる関数

    Parameters
    ----------
    hide_torch: bool
        真なら, torch を読めない環境にしてから読む

    Returns
    ----------
    None
    """
    # 名前の表だけを使う画面 (ML-Dashboard) の読み方を新しいプロセスで試す.
    # sys.modules に None を置くと, その名前の import は ImportError になる
    hide = "sys.modules['torch'] = None; " if hide_torch else ""
    code = (
        f"import sys; {hide}"
        "import ml_found, ml_found.config, ml_found.utils.files; "
        "from ml_found.experiment import RUN_STATUS_NAMES, SKIP_REASONS; "
        "import ml_found.experiment.model_spec; "
        "from ml_found.training import ("
        "OPTIMIZER_PARAM_NAMES, SCHEDULER_PARAM_NAMES); "
        "import ml_found.training.notes; "
        "print(sys.modules.get('torch') is not None, bool(SKIP_REASONS), "
        "bool(OPTIMIZER_PARAM_NAMES and SCHEDULER_PARAM_NAMES), "
        "bool(RUN_STATUS_NAMES))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True", "True", "True"]


@pytest.mark.parametrize("used", [
    "from ml_found.compose import train_composition",
    "from ml_found.compose import definition_errors",
    "from ml_found.rl import environment_errors"
])
@pytest.mark.parametrize("hidden", [
    "ml_modelcontrol", "ml_modelcontrol.formula"
])
def test_formulas_tell_what_to_install(hidden: str, used: str) -> None:
    """
    式の計算に使う ML-ModelControl が無いか古い環境でも, パッケージとほかの
    強化学習は読めて, 式を使う所では入れ方を伝えて止まることを確かめる関数

    Parameters
    ----------
    hidden: str
        無いことにするもの (formula だけなら, 式の計算が入る前の古いもの)
    used: str
        式を使う名前の import

    Returns
    ----------
    None
    """
    code = (
        f"import sys; sys.modules['{hidden}'] = None; "
        "import ml_found.compose; "
        f"from ml_found.rl import ReinforceStep, make_env; {used}"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "MissingRequirementError" in result.stderr
    assert 'pip install "ml-modelcontrol @ git+' in result.stderr


def test_unknown_name_is_attribute_error() -> None:
    """
    公開していない名前は AttributeError になり, サブモジュールは from と
    属性で読めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(AttributeError):
        getattr(ml_found, "no_such_name")

    # 公開の名前の一覧に無いサブモジュールの読み込み (from と属性の両方)
    from ml_found.experiment import results

    code = (
        "import ml_found; "
        "print(ml_found.training.__name__, ml_found.experiment.setup.__name__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [
        "ml_found.training", "ml_found.experiment.setup"
    ]

    assert "SKIP_REASONS" in dir(ml_found.experiment)
    assert results.MAX_EVALUATION_BYTES > 0


def test_public_api() -> None:
    """
    学習に必要なものがトップレベルから使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 公開している名前が全て取得可能
    for name in ml_found.__all__:
        assert hasattr(ml_found, name)

    assert {"Trainer", "load_config", "start_experiment"} <= set(
        ml_found.__all__
    )


# 画面 (ML-Dashboard) が使う確認と読み込みの名前と, 公開する場所
SCREEN_NAMES = {
    "ml_found.config": ["load_config", "params_sections", "parse_overrides"],
    "ml_found.experiment": [
        "MAX_EVALUATION_BYTES", "check_experiment_name", "check_init_weights",
        "check_precision", "check_resume_path", "check_trainer_config",
        "describe_origin", "load_evaluations",
        "load_samples", "load_task", "original_coordinates",
        "read_samples_index"
    ],
    "ml_found.training": [
        "check_optim_config", "check_optim_params", "check_param_values",
        "describe_optimizers", "describe_schedulers",
        "missing_data_size_params", "named_views", "resolve_optimizer_class",
        "resolve_scheduler_class", "try_build_optim", "uses_named_optimizers"
    ],
    "ml_found.rl": [
        "MAX_TRAJECTORY_INFO_BYTES", "TRAJECTORY_FORMAT_VERSION",
        "estimate_policy_value", "file_sha256", "read_policy_spec"
    ],
    "ml_found.utils": ["describe_requirements", "environment_packages",
                       "get_device"]
}


@pytest.mark.parametrize("module", sorted(SCREEN_NAMES))
def test_screen_names_are_public(module: str) -> None:
    """
    画面が使う確認と読み込みの名前が, 公開の __all__ にあることを確かめる関数

    Parameters
    ----------
    module: str
        公開する場所のモジュールの名前

    Returns
    ----------
    None
    """
    # __all__ にあり, 取り出せること
    package = importlib.import_module(module)
    for name in SCREEN_NAMES[module]:
        assert name in package.__all__, name
        assert hasattr(package, name), name

    # 各 __all__ の名前は全て取り出せること
    for name in package.__all__:
        assert hasattr(package, name), name


def test_max_evaluation_bytes_matches_reading() -> None:
    """
    公開した評価の大きさの上限が, load_evaluations の使う値と同じことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_found.experiment import MAX_EVALUATION_BYTES, results

    assert MAX_EVALUATION_BYTES == results.MAX_EVALUATION_BYTES
    assert MAX_EVALUATION_BYTES == 20 * 1024 * 1024
