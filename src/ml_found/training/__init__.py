from typing import TYPE_CHECKING

from ml_found.lazy import lazy_attributes

# 型の検査と IDE のために公開の名前を読む (動かすときは読まない)
if TYPE_CHECKING:
    from ml_found.training.anomaly import average_precision, precision_at_k
    from ml_found.training.callbacks import (
        Checkpoint, EarlyStopping, load_checkpoint
    )
    from ml_found.training.demand import PinballLoss, order_cost, pinball_loss
    from ml_found.training.fid import (
        FrechetInceptionDistance, frechet_distance
    )
    from ml_found.training.finetune import load_trained_weights
    from ml_found.training.history import History, MetricTracker
    from ml_found.training.notes import (
        OPTIMIZER_PARAM_NAMES, SCHEDULER_PARAM_NAMES
    )
    from ml_found.training.optim import (
        build_optimizer, build_scheduler, check_optim_config,
        missing_data_size_params, named_views, resolve_optimizer_class,
        resolve_scheduler_class, try_build_optim, uses_named_optimizers
    )
    from ml_found.training.price import price_elasticity, profit_lift
    from ml_found.training.ranking import ndcg_at_k, recall_at_k
    from ml_found.training.registry import (
        check_optim_params, check_param_values, describe_optimizers,
        describe_schedulers, register_optimizer, unregister_optimizer
    )
    from ml_found.training.status import (
        RUN_STATUS_NAMES, UNKNOWN_RUN_STATUS_NAME
    )
    from ml_found.training.tracked import track_run
    from ml_found.training.trainer import Trainer
    from ml_found.training.uplift import (
        qini_coefficient, qini_curve, uplift_at_k
    )

# パッケージの公開の名前と, その名前を持つモジュール (初めて使うときに読む)
SOURCES = {
    "average_precision": "ml_found.training.anomaly",
    "precision_at_k": "ml_found.training.anomaly",
    "Checkpoint": "ml_found.training.callbacks",
    "EarlyStopping": "ml_found.training.callbacks",
    "load_checkpoint": "ml_found.training.callbacks",
    "PinballLoss": "ml_found.training.demand",
    "order_cost": "ml_found.training.demand",
    "pinball_loss": "ml_found.training.demand",
    "FrechetInceptionDistance": "ml_found.training.fid",
    "frechet_distance": "ml_found.training.fid",
    "load_trained_weights": "ml_found.training.finetune",
    "History": "ml_found.training.history",
    "MetricTracker": "ml_found.training.history",
    "OPTIMIZER_PARAM_NAMES": "ml_found.training.notes",
    "SCHEDULER_PARAM_NAMES": "ml_found.training.notes",
    "build_optimizer": "ml_found.training.optim",
    "build_scheduler": "ml_found.training.optim",
    "check_optim_config": "ml_found.training.optim",
    "missing_data_size_params": "ml_found.training.optim",
    "named_views": "ml_found.training.optim",
    "resolve_optimizer_class": "ml_found.training.optim",
    "resolve_scheduler_class": "ml_found.training.optim",
    "try_build_optim": "ml_found.training.optim",
    "uses_named_optimizers": "ml_found.training.optim",
    "price_elasticity": "ml_found.training.price",
    "profit_lift": "ml_found.training.price",
    "ndcg_at_k": "ml_found.training.ranking",
    "recall_at_k": "ml_found.training.ranking",
    "check_optim_params": "ml_found.training.registry",
    "check_param_values": "ml_found.training.registry",
    "describe_optimizers": "ml_found.training.registry",
    "describe_schedulers": "ml_found.training.registry",
    "register_optimizer": "ml_found.training.registry",
    "unregister_optimizer": "ml_found.training.registry",
    "RUN_STATUS_NAMES": "ml_found.training.status",
    "UNKNOWN_RUN_STATUS_NAME": "ml_found.training.status",
    "track_run": "ml_found.training.tracked",
    "Trainer": "ml_found.training.trainer",
    "qini_coefficient": "ml_found.training.uplift",
    "qini_curve": "ml_found.training.uplift",
    "uplift_at_k": "ml_found.training.uplift"
}

__all__ = [
    "Checkpoint", "EarlyStopping", "FrechetInceptionDistance", "History",
    "MetricTracker", "OPTIMIZER_PARAM_NAMES", "PinballLoss",
    "RUN_STATUS_NAMES", "SCHEDULER_PARAM_NAMES", "Trainer",
    "UNKNOWN_RUN_STATUS_NAME", "average_precision", "build_optimizer",
    "build_scheduler", "check_optim_config", "check_optim_params",
    "check_param_values", "describe_optimizers", "describe_schedulers",
    "frechet_distance", "load_checkpoint", "load_trained_weights",
    "missing_data_size_params", "named_views", "ndcg_at_k", "order_cost",
    "pinball_loss", "precision_at_k", "price_elasticity", "profit_lift",
    "qini_coefficient", "qini_curve", "recall_at_k", "register_optimizer",
    "resolve_optimizer_class", "resolve_scheduler_class", "try_build_optim",
    "track_run", "unregister_optimizer", "uplift_at_k",
    "uses_named_optimizers"
]

__getattr__, __dir__ = lazy_attributes("ml_found.training", SOURCES)
