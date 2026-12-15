from typing import TYPE_CHECKING

from ml_found.lazy import lazy_attributes

# 型の検査と IDE が定義に飛べるように, 公開の名前を読む (動かすときは
# 読まない)
if TYPE_CHECKING:
    from ml_found.experiment.model_spec import SKIP_REASONS
    from ml_found.experiment.run_names import (
        RUN_STATUS_NAMES, UNKNOWN_RUN_STATUS_NAME
    )
    from ml_found.experiment.name import (
        NAME_FORMAT_VERSION, read_experiment_name, write_experiment_name
    )
    from ml_found.experiment.results import (
        MAX_EVALUATION_BYTES, SAMPLES_FORMAT_VERSION, load_evaluations,
        load_samples, original_coordinates, read_samples_index,
        save_evaluation, save_sample
    )
    from ml_found.experiment.seed import register_rng, unregister_rng
    from ml_found.experiment.setup import (
        Experiment, check_experiment_name, check_init_weights, check_precision,
        check_resume_path, check_trainer_config, start_experiment
    )
    from ml_found.experiment.task import (
        describe_origin, load_task, task_from_dataset, write_task
    )

# パッケージの公開の名前と, その名前を持つモジュール. 読むのは初めて使う
# とき (SKIP_REASONS, RUN_STATUS_NAMES のような名前だけを使う画面が, PyTorch を読まずに
# 使えるように)
SOURCES = {
    "SKIP_REASONS": "ml_found.experiment.model_spec",
    "RUN_STATUS_NAMES": "ml_found.experiment.run_names",
    "UNKNOWN_RUN_STATUS_NAME": "ml_found.experiment.run_names",
    "NAME_FORMAT_VERSION": "ml_found.experiment.name",
    "read_experiment_name": "ml_found.experiment.name",
    "write_experiment_name": "ml_found.experiment.name",
    "MAX_EVALUATION_BYTES": "ml_found.experiment.results",
    "SAMPLES_FORMAT_VERSION": "ml_found.experiment.results",
    "load_evaluations": "ml_found.experiment.results",
    "load_samples": "ml_found.experiment.results",
    "original_coordinates": "ml_found.experiment.results",
    "read_samples_index": "ml_found.experiment.results",
    "save_evaluation": "ml_found.experiment.results",
    "save_sample": "ml_found.experiment.results",
    "register_rng": "ml_found.experiment.seed",
    "unregister_rng": "ml_found.experiment.seed",
    "Experiment": "ml_found.experiment.setup",
    "check_experiment_name": "ml_found.experiment.setup",
    "check_init_weights": "ml_found.experiment.setup",
    "check_precision": "ml_found.experiment.setup",
    "check_resume_path": "ml_found.experiment.setup",
    "check_trainer_config": "ml_found.experiment.setup",
    "start_experiment": "ml_found.experiment.setup",
    "describe_origin": "ml_found.experiment.task",
    "load_task": "ml_found.experiment.task",
    "task_from_dataset": "ml_found.experiment.task",
    "write_task": "ml_found.experiment.task"
}

__all__ = [
    "MAX_EVALUATION_BYTES", "NAME_FORMAT_VERSION", "SAMPLES_FORMAT_VERSION",
    "RUN_STATUS_NAMES", "SKIP_REASONS", "UNKNOWN_RUN_STATUS_NAME",
    "Experiment", "check_experiment_name", "check_init_weights",
    "check_precision", "check_resume_path", "check_trainer_config",
    "describe_origin", "load_evaluations", "load_samples", "load_task",
    "original_coordinates", "read_experiment_name", "read_samples_index",
    "register_rng", "save_evaluation", "save_sample", "start_experiment",
    "task_from_dataset", "unregister_rng", "write_experiment_name",
    "write_task"
]

__getattr__, __dir__ = lazy_attributes("ml_found.experiment", SOURCES)
