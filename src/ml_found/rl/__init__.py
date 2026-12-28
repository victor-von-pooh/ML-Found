from typing import TYPE_CHECKING

from ml_found.lazy import lazy_attributes
from ml_found.rl.actor_critic import ActorCriticStep
from ml_found.rl.buffer import ExperienceBuffer
from ml_found.rl.bundle import (
    POLICY_FORMAT_VERSION, GuardedPolicy, apply_guards, export_policy,
    file_sha256, load_policy, make_guards, read_policy_spec, space_to_dict
)
from ml_found.rl.env import make_env, make_formula_env
from ml_found.rl.evaluate import evaluate_policy
from ml_found.rl.off_policy import estimate_policy_value
from ml_found.rl.reinforce import ReinforceStep
from ml_found.rl.rollout import EvaluationLoader, Exploration, RolloutLoader
from ml_found.rl.trajectory import (
    MAX_TRAJECTORY_BYTES, MAX_TRAJECTORY_INFO_BYTES,
    TRAJECTORY_FORMAT_VERSION, Trajectory, save_trajectory
)

if TYPE_CHECKING:
    from ml_found.rl.environment import environment_errors, environment_sizes

# 式で書いた環境の確認だけは, 初めて使うときに読む (式の計算に使う
# ML-ModelControl が無くても, ほかの強化学習を動かせるように)
SOURCES = {
    "environment_errors": "ml_found.rl.environment",
    "environment_sizes": "ml_found.rl.environment"
}

__all__ = [
    "MAX_TRAJECTORY_BYTES", "MAX_TRAJECTORY_INFO_BYTES",
    "POLICY_FORMAT_VERSION",
    "TRAJECTORY_FORMAT_VERSION", "ActorCriticStep", "EvaluationLoader",
    "ExperienceBuffer", "Exploration", "GuardedPolicy", "ReinforceStep",
    "RolloutLoader", "Trajectory", "apply_guards", "environment_errors",
    "environment_sizes", "estimate_policy_value", "evaluate_policy",
    "export_policy", "file_sha256", "load_policy", "make_env",
    "make_formula_env", "make_guards", "read_policy_spec", "save_trajectory",
    "space_to_dict"
]

__getattr__, __dir__ = lazy_attributes("ml_found.rl", SOURCES, "formula")
