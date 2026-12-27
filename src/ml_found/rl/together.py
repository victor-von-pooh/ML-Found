# 式で書いた環境の複数のエピソードを同時に進めて, 経験を貯める部分
from typing import Any, Optional

import numpy as np
import torch
from torch import nn

from ml_found.rl.buffer import ExperienceBuffer
from ml_found.rl.dynamics import Group
from ml_found.rl.rollout import (
    Exploration, behavior_probs, gaussian_std, model_device
)
from ml_found.rl.trajectory import Trajectory


def pick(
    output: torch.Tensor, exploration: Exploration, greedy: bool,
    std: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    エピソードごとのモデルの出力から, 行動を 1 つずつ選ぶ関数

    Parameters
    ----------
    output: torch.Tensor
        (エピソードの数, 行動の数) の, 行動ごとのスコアか行動の平均
    exploration: Exploration
        探索の設定 (greedy の場合は使わない)
    greedy: bool
        最もスコアの高い行動か, 平均の行動を選ぶ場合は True
    std: Optional[torch.Tensor] = None
        範囲のある行動の標準偏差 (番号で選ぶ行動なら None)

    Returns
    ----------
    actions: torch.Tensor
        選んだ行動 (範囲のある行動は, 範囲に収める前の値)
    """
    if std is None:
        actions = output.argmax(dim=1) if greedy else torch.multinomial(
            behavior_probs(output, exploration), 1
        ).squeeze(1)
    else:
        actions = output if greedy else torch.normal(
            output, (std * exploration.temperature).expand_as(output)
        )

    return actions


def log_probs_of(
    output: torch.Tensor, actions: torch.Tensor, exploration: Exploration,
    greedy: bool, std: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    選んだ行動の, 確率か確率密度の対数を求める関数

    Parameters
    ----------
    output: torch.Tensor
        (歩数, 行動の数) のモデルの出力
    actions: torch.Tensor
        選んだ行動
    exploration: Exploration
        探索の設定
    greedy: bool
        最もスコアの高い行動か, 平均の行動を選んだ場合は True
    std: Optional[torch.Tensor] = None
        範囲のある行動の標準偏差 (番号で選ぶ行動なら None)

    Returns
    ----------
    log_probs: torch.Tensor
        1 歩ごとの対数 (greedy の場合は 0)
    """
    if greedy:
        log_probs = torch.zeros(len(output))
    elif std is None:
        log_probs = behavior_probs(output, exploration).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1).log()
    else:
        log_probs = torch.distributions.Normal(
            output, std * exploration.temperature
        ).log_prob(actions).sum(dim=1)

    return log_probs


def run_together(
    group: Group, model: nn.Module, buffer: ExperienceBuffer,
    exploration: Exploration, greedy: bool, max_steps: Optional[int],
    count_violations: bool, count_success: bool,
    trajectory: Optional[Trajectory], seeds: list[Optional[int]]
) -> list[dict[str, Any]]:
    """
    全てのエピソードが終わるまで進めて, エピソードごとに経験を貯める関数

    Parameters
    ----------
    group: Group
        始めの状態にしたエピソードの集まり
    model: nn.Module
        方策のモデル
    buffer: ExperienceBuffer
        経験を貯める入れ物
    exploration: Exploration
        探索の設定
    greedy: bool
        最もスコアの高い行動か, 平均の行動を選ぶ場合は True
    max_steps: Optional[int]
        歩数の上限 (None なら環境の上限)
    count_violations: bool
        安全の違反を数えるか
    count_success: bool
        うまくいった終わりを, 成功として記録するか
    trajectory: Optional[Trajectory]
        1 歩ごとの観測と行動を記録する軌跡
    seeds: list[Optional[int]]
        エピソードごとの乱数の種 (軌跡に書く)

    Returns
    ----------
    stats: list[dict[str, Any]]
        エピソードごとの報酬の和, 歩数, 安全の違反の数, 成功
    """
    # モデルは推論モードにして, 勾配を記録せずに計算 (1 つずつ進めるときと同じ)
    training = model.training
    model.eval()
    std = None
    try:
        with torch.no_grad():
            if group.dynamics.kind == "box":
                std = gaussian_std(
                    model, len(group.dynamics.low)
                ).cpu().float() if not greedy else torch.zeros(1)
            steps, ends = collect(group, model, exploration, greedy,
                                  max_steps, std)
    finally:
        model.train(training)

    # 歩ごとに並んだ値を, エピソードごとに並べ替え
    values = {name: torch.cat(items) for name, items in steps.items()}
    owner = values.pop("owner")
    values["log_probs"] = log_probs_of(
        values.pop("outputs"), values["actions"], exploration, greedy, std
    )
    order = torch.argsort(owner, stable=True)
    lengths = torch.bincount(owner, minlength=len(seeds)).tolist()
    rows = {name: value[order].numpy() for name, value in values.items()}
    stats, start = [], 0
    for index, length in enumerate(lengths):
        part = {name: values[start:start + length]
                for name, values in rows.items()}
        start += length
        buffer.add_steps(
            part["observations"], part["actions"], part["rewards"],
            part["log_probs"],
            int(part["violations"].sum()) if count_violations else 0
        )
        ended, success, final = ends[index]
        stats.append(buffer.end_episode(
            success if count_success else None, ended, final
        ))
        if trajectory is not None:
            record(trajectory, part, index, seeds[index], ended)

    return stats


def collect(
    group: Group, model: nn.Module, exploration: Exploration, greedy: bool,
    max_steps: Optional[int], std: Optional[torch.Tensor] = None
) -> tuple[dict, dict]:
    """
    全てのエピソードが終わるまで進めて, 歩ごとの値を集める関数

    Parameters
    ----------
    group: Group
        始めの状態にしたエピソードの集まり
    model: nn.Module
        方策のモデル
    exploration: Exploration
        探索の設定
    greedy: bool
        最もスコアの高い行動か, 平均の行動を選ぶ場合は True
    max_steps: Optional[int]
        歩数の上限 (None なら環境の上限)
    std: Optional[torch.Tensor] = None
        範囲のある行動の標準偏差 (番号で選ぶ行動なら None)

    Returns
    ----------
    steps: dict
        owner (エピソードの番号), observations, outputs (モデルの出力),
        actions, applied (環境に渡した行動), rewards, violations の, 歩ごとの
        値の並び
    ends: dict
        エピソードの番号から, 終わったか (歩数の上限なら False), うまくいった
        か (success の式が無ければ None), 最後の観測
    """
    dynamics, device = group.dynamics, model_device(model)
    size = dynamics.choices or len(dynamics.low)
    low, high = (None, None) if dynamics.kind == "discrete" else map(
        torch.from_numpy, (dynamics.low, dynamics.high)
    )
    limit = min(dynamics.steps, max_steps or dynamics.steps)
    owner = torch.arange(group.count)
    steps: dict[str, list] = {name: [] for name in (
        "owner", "observations", "outputs", "actions", "applied", "rewards",
        "violations"
    )}
    ends = {}
    while group.count:
        output = model(group.observation.to(device)).float().cpu()
        if output.shape != (group.count, size):
            raise ValueError(
                f"モデルの出力の形 {tuple(output.shape)} が、(エピソードの数, "
                f"行動の数) の {(group.count, size)} と違います。"
            )
        actions = pick(output, exploration, greedy, std)
        applied = actions if low is None else actions.clamp(low, high)
        before = group.observation
        found = group.advance(applied)
        nothing = torch.zeros(group.count)
        values = (owner, before, output, actions, applied, found["reward"],
                  found.get("violation", nothing) > 0)
        for name, value in zip(steps, values):
            steps[name].append(value)

        # 終わったエピソードの記録を取り, 残りだけを続ける
        success = found.get("success", nothing) != 0
        ended = success | (found.get("failure", nothing) != 0)
        done = ended | (group.step >= limit)
        if bool(done.any()):
            for place in done.nonzero().flatten().tolist():
                ends[int(owner[place])] = (
                    bool(ended[place]),
                    bool(success[place]) if "success" in found else None,
                    group.observation[place].numpy()
                )
            owner = owner[~done]
            group.keep(~done)

    return steps, ends


def record(
    trajectory: Trajectory, part: dict[str, np.ndarray], episode: int,
    seed: Optional[int], ended: bool
) -> None:
    """
    1 つのエピソードの歩を, 軌跡に記録する関数

    Parameters
    ----------
    trajectory: Trajectory
        軌跡
    part: dict[str, np.ndarray]
        歩ごとの observations, applied, rewards
    episode: int
        エピソードの番号
    seed: Optional[int]
        乱数の種
    ended: bool
        終わったか (歩数の上限で切ったなら False)

    Returns
    ----------
    None
    """
    trajectory.start_episode(episode, seed)
    last = len(part["rewards"]) - 1
    for index, (observation, action, reward) in enumerate(zip(
        part["observations"], part["applied"], part["rewards"]
    )):
        trajectory.add(
            observation, action, float(reward), ended and index == last,
            not ended and index == last
        )
    trajectory.end_episode()
