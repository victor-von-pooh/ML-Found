# config の environment に書いた式から作る, Gymnasium の形の環境. Gymnasium が
# 要るので, make_formula_env から読み込む
from typing import Any, Mapping, Optional, Union

import gymnasium
import numpy as np
import torch
from gymnasium import spaces
from gymnasium.utils import seeding
from torch import nn

from ml_found.rl.buffer import ExperienceBuffer
from ml_found.rl.dynamics import Dynamics, Group, pull
from ml_found.rl.rollout import Exploration
from ml_found.rl.together import run_together
from ml_found.rl.trajectory import Trajectory
from ml_modelcontrol.formula.syntax import FormulaError


class FormulaEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, definition: Mapping, given: Optional[Mapping[str, Any]] = None,
        safety_key: str = "cost", success_key: str = "is_success"
    ):
        # 親クラスのコンストラクタを呼び出す
        super(FormulaEnv, self).__init__()

        # 環境の式と, 安全の違反と成功を知らせる info の名前を保存
        self.dynamics = Dynamics(definition, given)
        self.safety_key = safety_key
        self.success_key = success_key

        # 観測と行動の空間
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (self.dynamics.size,), np.float32
        )
        self.action_space = (
            spaces.Discrete(self.dynamics.choices)
            if self.dynamics.kind == "discrete"
            else spaces.Box(self.dynamics.low, self.dynamics.high,
                            dtype=np.float32)
        )

        # 今の状態と, 終えた歩の数 (reset の前は状態なし)
        self.state: Optional[dict] = None
        self.steps = 0

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        """
        エピソードの始めの観測を返す関数

        Parameters
        ----------
        seed: Optional[int] = None
            環境の乱数の種 (None なら乱数の続き)
        options: Optional[dict] = None
            使わない (Gymnasium の決まり)

        Returns
        ----------
        observation: np.ndarray
            始めの観測
        info: dict
            空の辞書
        """
        super(FormulaEnv, self).reset(seed=seed)
        self.steps = 0
        with torch.set_grad_enabled(self.dynamics.sloped):
            state, found = self.dynamics.begin(
                pull(self.dynamics.opening, self.np_random)
            )
        observation = self.accept(state, found)
        info: dict = {}

        return observation, info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        行動を 1 つ実行し, 環境を 1 歩進める関数

        Parameters
        ----------
        action: Any
            行動の番号か, 範囲のある値の並び (範囲の外の値は, 範囲に収める)

        Returns
        ----------
        observation: np.ndarray
            進んだ後の観測
        reward: float
            報酬
        terminated: bool
            うまくいった終わりか, 失敗の終わりか
        truncated: bool
            終わらないまま, 歩数の上限に達したか
        info: dict
            安全の違反 (violation を書いた場合) と, うまくいったか (success を
            書いた場合)
        """
        if self.state is None:
            raise ValueError("step の前に reset を呼んでください。")
        if self.dynamics.kind == "discrete":
            if not self.action_space.contains(action):
                raise ValueError(
                    f"行動の番号は 0 から {self.dynamics.choices - 1} にして"
                    f"ください: {action!r}"
                )
            given = torch.tensor(int(action))
        else:
            given = torch.from_numpy(np.clip(
                np.asarray(action, dtype=np.float32).reshape(-1),
                self.dynamics.low, self.dynamics.high
            ))
        with torch.set_grad_enabled(self.dynamics.sloped):
            state, found = self.dynamics.advance(
                self.state, given, self.steps,
                pull(self.dynamics.moving, self.np_random)
            )
        self.steps += 1
        found = {name: value.detach() for name, value in found.items()}
        observation = self.accept(state, found)

        # 報酬と終わりと, 式を書いた信号
        reward = float(found["reward"])
        success = "success" in found and bool(found["success"] != 0)
        failed = "failure" in found and bool(found["failure"] != 0)
        terminated = success or failed
        truncated = self.steps >= self.dynamics.steps and not terminated
        info = {}
        if "violation" in found:
            info[self.safety_key] = float(found["violation"])
        if "success" in found:
            info[self.success_key] = success

        return observation, reward, terminated, truncated, info

    def accept(self, state: dict, found: dict) -> np.ndarray:
        """
        計算した状態を, 有限の数かを確かめて保存する関数

        Parameters
        ----------
        state: dict
            状態
        found: dict
            報酬, 終わり, 観測など

        Returns
        ----------
        observation: np.ndarray
            観測

        Raises
        ----------
        FormulaError
            有限の数にならない値がある場合
        """
        message = self.dynamics.broken(state, found, self.steps)
        if message is not None:
            raise FormulaError(message)
        self.state = {name: value.detach() for name, value in state.items()}
        observation = found["observation"].detach().numpy().copy()

        return observation

    def run_episodes(
        self, model: nn.Module, buffer: ExperienceBuffer,
        exploration: Exploration, greedy: bool, count: int,
        seed: Union[None, int, list[int]] = None,
        max_steps: Optional[int] = None, safety_key: Optional[str] = None,
        success_key: Optional[str] = None,
        trajectory: Optional[Trajectory] = None
    ) -> list[dict[str, Any]]:
        """
        複数のエピソードを同時に進めて, 経験を貯める関数

        RolloutLoader と EvaluationLoader は, この関数を持つ環境では 1 つずつ
        進める代わりにこれを使う. 式を 1 歩ごとに計算する時間が, エピソードの
        数によらずほぼ同じなので, まとめるほど速い. RolloutLoader の steps で
        集める量を決めたときは, まとめた全てのエピソードを終わりまで進めるので,
        1 つずつ進めるときより多めに集まる

        Parameters
        ----------
        model: nn.Module
            方策のモデル
        buffer: ExperienceBuffer
            経験を貯める入れ物
        exploration: Exploration
            探索の設定
        greedy: bool
            最もスコアの高い行動か, 平均の行動を選ぶ場合は True
        count: int
            エピソードの数
        seed: Union[None, int, list[int]] = None
            None なら環境の乱数の続き, 数なら環境の乱数の種, 並びならエピソード
            ごとの種 (reset に同じ種を渡したときと, 同じ始まりになる)
        max_steps: Optional[int] = None
            歩数の上限 (None なら環境の上限)
        safety_key: Optional[str] = None
            安全の違反を数える info の名前
        success_key: Optional[str] = None
            成功を数える info の名前
        trajectory: Optional[Trajectory] = None
            1 歩ごとの観測と行動を記録する軌跡

        Returns
        ----------
        stats: list[dict[str, Any]]
            エピソードごとの報酬の和, 歩数, 安全の違反の数, 成功
        """
        if isinstance(seed, list):
            source = [seeding.np_random(item)[0] for item in seed]
        else:
            if seed is not None:
                super(FormulaEnv, self).reset(seed=seed)
            source = self.np_random
        stats = run_together(
            Group(self.dynamics, count, source), model, buffer, exploration,
            greedy, max_steps, safety_key == self.safety_key,
            success_key == self.success_key, trajectory,
            seed if isinstance(seed, list) else [None] * count
        )

        return stats
