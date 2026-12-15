from ml_found.lazy import lazy_attributes

# パッケージの公開の名前と, その名前を持つモジュール. 読むのは初めて使う
# とき (SKIP_REASONS のような名前だけを使う画面が, PyTorch を読まずに
# 使えるように)
SOURCES = {
    "SKIP_REASONS": "ml_found.experiment.model_spec",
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
    "SKIP_REASONS",
    "Experiment", "check_experiment_name", "check_init_weights",
    "check_precision", "check_resume_path", "check_trainer_config",
    "describe_origin", "load_evaluations", "load_samples", "load_task",
    "original_coordinates", "read_experiment_name", "read_samples_index",
    "register_rng", "save_evaluation", "save_sample", "start_experiment",
    "task_from_dataset", "unregister_rng", "write_experiment_name",
    "write_task"
]

__getattr__, __dir__ = lazy_attributes("ml_found.experiment", SOURCES)
