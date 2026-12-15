from importlib import metadata

from ml_found.lazy import lazy_attributes

# パッケージの公開の名前と, その名前を持つモジュール. 読むのは初めて使う
# とき (import ml_found だけでは PyTorch を読み込まないため)
SOURCES = {
    "load_config": "ml_found.config",
    "load_project_config": "ml_found.config",
    "Experiment": "ml_found.experiment",
    "describe_origin": "ml_found.experiment",
    "load_evaluations": "ml_found.experiment",
    "load_samples": "ml_found.experiment",
    "load_task": "ml_found.experiment",
    "original_coordinates": "ml_found.experiment",
    "read_experiment_name": "ml_found.experiment",
    "register_rng": "ml_found.experiment",
    "save_evaluation": "ml_found.experiment",
    "save_sample": "ml_found.experiment",
    "start_experiment": "ml_found.experiment",
    "task_from_dataset": "ml_found.experiment",
    "unregister_rng": "ml_found.experiment",
    "write_experiment_name": "ml_found.experiment",
    "write_task": "ml_found.experiment",
    "FrechetInceptionDistance": "ml_found.training",
    "History": "ml_found.training",
    "PinballLoss": "ml_found.training",
    "Trainer": "ml_found.training",
    "average_precision": "ml_found.training",
    "frechet_distance": "ml_found.training",
    "ndcg_at_k": "ml_found.training",
    "order_cost": "ml_found.training",
    "pinball_loss": "ml_found.training",
    "precision_at_k": "ml_found.training",
    "price_elasticity": "ml_found.training",
    "profit_lift": "ml_found.training",
    "qini_coefficient": "ml_found.training",
    "qini_curve": "ml_found.training",
    "recall_at_k": "ml_found.training",
    "uplift_at_k": "ml_found.training",
    "MissingRequirementError": "ml_found.utils.requirements",
    "describe_requirements": "ml_found.utils.requirements",
    "environment_packages": "ml_found.utils.requirements",
    "require": "ml_found.utils.requirements"
}

# バージョンは pyproject.toml の値を使用
try:
    __version__ = metadata.version("ml-found")
except metadata.PackageNotFoundError:
    __version__ = "不明"

__all__ = [
    "Experiment", "FrechetInceptionDistance", "History",
    "MissingRequirementError", "PinballLoss", "Trainer", "average_precision",
    "describe_origin", "describe_requirements", "environment_packages",
    "frechet_distance", "load_config", "load_evaluations",
    "load_project_config", "load_samples", "load_task", "ndcg_at_k",
    "order_cost", "original_coordinates", "pinball_loss", "precision_at_k",
    "price_elasticity", "profit_lift", "qini_coefficient", "qini_curve",
    "read_experiment_name", "recall_at_k", "register_rng", "require",
    "save_evaluation", "save_sample", "start_experiment", "task_from_dataset",
    "unregister_rng", "uplift_at_k", "write_experiment_name", "write_task"
]

__getattr__, __dir__ = lazy_attributes("ml_found", SOURCES)
