"""
config に並べた式だけで作る環境のテスト. Python で書いた同じ環境と, 決まった
答えのある小さな課題 (値反復で解ける移動, 動的計画法で解ける在庫, 式で解ける
制御) と比べる
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from ml_found import Trainer
from ml_found.rl import (
    ActorCriticStep, EvaluationLoader, ExperienceBuffer, Exploration,
    RolloutLoader, Trajectory, environment_errors, environment_sizes,
    evaluate_policy, export_policy, load_policy, make_formula_env
)
from ml_found.rl.dynamics import SOURCES
from ml_found.rl.rollout import runs_together
from ml_modelcontrol.formula.syntax import DRAWS, FormulaError
from test_trainer import make_experiment

gymnasium = pytest.importorskip("gymnasium")

# 棒の振り上げ. 角度 0 が真上
PENDULUM = {
    "constants": {"g": 9.8, "dt": 0.05},
    "state": {
        "angle": {"start": "pi * (2 * uniform(1) - 1)",
                  "next": "angle + dt * faster"},
        "speed": {"start": "2 * uniform(1) - 1", "next": "faster"}
    },
    "action": {"force": {"low": -2, "high": 2}},
    "values": {
        "faster": "clip(speed + dt * (3 * g / 2 * sin(angle) + 3 * force),"
                  " -8, 8)"
    },
    "observation": ["cos(angle)", "sin(angle)", "speed / 8"],
    "reward": "-(atan2(sin(prev_angle), cos(prev_angle))^2"
              " + 0.1 * prev_speed^2 + 0.001 * force^2)",
    "steps": 40
}

# 在庫. 注文は次の日を待たずに届き, 入りきらない分は捨てる
STOCK = {
    "constants": {"room": 6},
    "state": {"stock": {"start": "randint(7, 1)", "next": "ready - sold"}},
    "action": {"order": {"choice": 4}},
    "values": {
        "demand": "randint(5, 1)", "ready": "min(stock + order, room)",
        "sold": "min(ready, demand)"
    },
    "observation": ["eye(7)[stock]"],
    "reward": "3 * sold - order - 0.2 * stock", "steps": 12
}

# 壁のある 5 × 5 のマスの移動. 上下左右のどれかに 1 マス進む
WALL = [[0, 0, 0, 1, 0], [0, 1, 0, 1, 0], [0, 1, 0, 0, 0], [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]]
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
GOAL = (2, 4)
FREE = [(row, col) for row in range(5) for col in range(5)
        if not WALL[row][col] and (row, col) != GOAL]
MAZE = {
    "constants": {"wall": WALL, "way": [list(move) for move in MOVES],
                  "free": [list(place) for place in FREE]},
    "values": {
        "first": f"randint({len(FREE)}, 1)[0]",
        "down": "clip(row + way[move, 0], 0, 4)",
        "right": "clip(col + way[move, 1], 0, 4)",
        "blocked": "wall[down, right] == 1"
    },
    "state": {
        "row": {"start": "free[first, 0]",
                "next": "where(blocked, row, down)"},
        "col": {"start": "free[first, 1]",
                "next": "where(blocked, col, right)"}
    },
    "action": {"move": {"choice": 4}},
    "observation": ["eye(25)[5 * row + col]"],
    "reward": "-1", "success": f"(row == {GOAL[0]}) * (col == {GOAL[1]})",
    "steps": 60
}

# 位置と速さを 0 に近づける制御 (線形の動きと 2 次の費用)
CONTROL = {
    "constants": {"A": [[1, 0.2], [0, 1]], "B": [[0.02], [0.2]],
                  "Q": [[1, 0], [0, 0.1]]},
    "state": {"x": {"start": "2 * uniform(2) - 1", "next": "A @ x + B @ u"}},
    "action": {"u": {"low": -10, "high": 10, "shape": [1]}},
    "reward": "-(prev_x @ (Q @ prev_x) + 0.1 * sum(u^2))", "steps": 20
}

# ばねにつないだ重り. 1 歩の中を, 5 回に分けて細かく進める
SPRING = {
    "state": {"x": {"start": "2 * uniform(1) - 1", "next": "place[-1]"},
              "v": {"start": "0", "next": "quick[-1]"}},
    "action": {"force": {"low": -1, "high": 1}},
    "loops": {"細かい動き": {"steps": 5, "state": {
        "place": {"start": "x", "next": "place + 0.02 * quick"},
        "quick": {"start": "v",
                  "next": "quick + 0.02 * (3 * force - 4 * place)"}
    }}},
    "reward": "-abs(x - 0.5)", "steps": 20
}

# 次の日の天気を当てる. 天気は, 今日の天気ごとに決まった確率で移る
CHANCES = [[0.7, 0.3, 0.0], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]]
WEATHER = {
    "constants": {"chances": CHANCES},
    "state": {"sky": {"start": "0", "next": "pick(log(chances[sky]))"}},
    "action": {"guess": {"choice": 3}},
    "observation": "eye(3)[sky]", "reward": "guess == sky", "steps": 15
}


class Policy(nn.Module):
    def __init__(self, definition: dict, hidden: int = 64):
        # 親クラスのコンストラクタを呼び出す
        super(Policy, self).__init__()

        # 環境の式から決まる, 観測と行動の数を保存
        sizes = environment_sizes(definition)
        self.obs_dim = sizes["observation"]
        self.action_dim = sizes["action"]

        # 行動の層 (hidden が 0 なら, 観測に掛けるゲインだけ) と価値の層
        self.actor = nn.Linear(self.obs_dim, self.action_dim, bias=False) if (
            hidden == 0
        ) else nn.Sequential(
            nn.Linear(self.obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, self.action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(self.obs_dim, 64), nn.Tanh(), nn.Linear(64, 64),
            nn.Tanh(), nn.Linear(64, 1)
        )
        if sizes["kind"] == "box":
            self.log_std = nn.Parameter(torch.zeros(self.action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        行動ごとのスコアか, 行動の平均を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        outputs: torch.Tensor
            スコアか平均
        """
        outputs = self.actor(x)

        return outputs

    def value(self, x: torch.Tensor) -> torch.Tensor:
        """
        状態の価値を計算する関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        values: torch.Tensor
            価値
        """
        values = self.critic(x)

        return values


class RangedPolicy(Policy):
    def __init__(self, definition: dict):
        # 親クラスのコンストラクタを呼び出す
        super(RangedPolicy, self).__init__(definition)

        # 行動の範囲の真ん中と, 半分の幅を保存 (幅は標準偏差にも掛かる. 違う範
        # 囲で学習した重みと見分けられるように, 重みのファイルにも残す)
        ends = environment_sizes(definition)["action_range"]
        low, high = torch.tensor(ends["low"]), torch.tensor(ends["high"])
        self.register_buffer("action_center", (low + high) / 2)
        self.register_buffer("action_scale", (high - low) / 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        行動の平均を, 式と同じ単位で計算する関数

        Parameters
        ----------
        x: torch.Tensor
            観測

        Returns
        ----------
        mean: torch.Tensor
            平均
        """
        mean = self.action_center + self.action_scale * self.actor(x)

        return mean


class PythonPendulum(gymnasium.Env):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(PythonPendulum, self).__init__()

        # PENDULUM と同じ空間と, 角度と速さ, 歩数を用意
        self.observation_space = gymnasium.spaces.Box(-9.0, 9.0, (3,))
        self.action_space = gymnasium.spaces.Box(-2.0, 2.0, (1,))
        self.angle, self.speed, self.count = 0.0, 0.0, 0

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        """
        PENDULUM と同じ範囲から始める関数

        Parameters
        ----------
        seed: Optional[int] = None
            乱数の種
        options: Optional[dict] = None
            使わない

        Returns
        ----------
        result: tuple[np.ndarray, dict]
            観測と空の辞書
        """
        super(PythonPendulum, self).reset(seed=seed)
        self.angle = math.pi * (2 * self.np_random.random() - 1)
        self.speed = 2 * self.np_random.random() - 1
        self.count = 0
        result = self.watch(), {}

        return result

    def watch(self) -> np.ndarray:
        """
        今の観測を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        observation: np.ndarray
            角度の cos と sin, 速さ
        """
        observation = np.array([
            math.cos(self.angle), math.sin(self.angle), self.speed / 8
        ], dtype=np.float32)

        return observation

    def step(self, action: np.ndarray) -> tuple:
        """
        PENDULUM と同じ動きで 1 歩進める関数

        Parameters
        ----------
        action: np.ndarray
            力

        Returns
        ----------
        result: tuple
            観測, 報酬, 終了, 打ち切り, info
        """
        force = float(action[0])
        angle = math.atan2(math.sin(self.angle), math.cos(self.angle))
        reward = -(angle**2 + 0.1 * self.speed**2 + 0.001 * force**2)
        pull = 3 * 9.8 / 2 * math.sin(self.angle) + 3 * force
        self.speed = min(max(self.speed + 0.05 * pull, -8), 8)
        self.angle += 0.05 * self.speed
        self.count += 1
        result = self.watch(), reward, False, self.count >= 40, {}

        return result


def reward_of(
    definition: dict, model: nn.Module, episodes: int = 64
) -> float:
    """
    最も良いと思う行動で動かした, 報酬の和の平均を返す関数

    Parameters
    ----------
    definition: dict
        config の environment
    model: nn.Module
        方策
    episodes: int = 64
        エピソードの数

    Returns
    ----------
    reward: float
        平均
    """
    loader = EvaluationLoader(make_formula_env(definition), model,
                              episodes=episodes, seed=10000)
    reward = float(next(iter(loader))["episode_rewards"].mean())

    return reward


def learn(
    folder: Path, definition: dict, model: nn.Module, epochs: int,
    rate: float, episodes: int = 320, resume: Optional[Path] = None,
    **step: float
) -> tuple[Trainer, Path]:
    """
    今の強化学習の部品だけで, 式で書いた環境の方策を学習する関数

    Parameters
    ----------
    folder: Path
        実験のディレクトリ
    definition: dict
        config の environment
    model: nn.Module
        方策
    epochs: int
        エポック数
    rate: float
        始めの学習率 (20 エポックで 0 まで下げる)
    episodes: int = 320
        1 エポックのエピソードの数
    resume: Optional[Path] = None
        再開するチェックポイント
    step: float
        ActorCriticStep に渡す設定

    Returns
    ----------
    result: tuple[Trainer, Path]
        学習を終えた Trainer と, 実験のディレクトリ
    """
    assert environment_errors(definition) == []
    text = (
        f"optimizer:\n  name: Adam\n  params: {{lr: {rate}}}\n"
        "scheduler:\n  name: CosineAnnealingLR\n  params: {T_max: 20}\n"
        f"trainer:\n  epochs: {epochs}\n  monitor: valid/reward\n"
        "  mode: max\n  grad_clip_norm: 1.0\n"
    ) + (f"  resume_from: {resume}\n" if resume else "")
    experiment = make_experiment(folder, text)
    trainer = Trainer(model, experiment, ActorCriticStep(**step))
    trainer.fit(
        RolloutLoader(make_formula_env(definition), model, episodes=episodes,
                      batch_episodes=32, gamma=0.99, seed=0),
        EvaluationLoader(make_formula_env(definition), model, episodes=32,
                         seed=10000, success_key="is_success")
    )

    return trainer, experiment.run_dir


def test_formulas_move_like_python() -> None:
    """
    式だけの振り子が, Python で書いた振り子と同じ行動の列で, 同じ観測と報酬に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env, same = make_formula_env(PENDULUM), PythonPendulum()
    rng = np.random.default_rng(0)
    for seed in range(5):
        env.reset(seed=seed)
        same.reset(seed=seed)
        same.angle, same.speed = (
            float(env.state[name]) for name in ("angle", "speed")
        )
        ended = False
        while not ended:
            action = rng.uniform(-2, 2, 1).astype(np.float32)
            found, wanted = env.step(action), same.step(action)
            np.testing.assert_allclose(found[0], wanted[0], atol=2e-4)
            assert [float(env.state[name]) for name in ("angle", "speed")] == (
                pytest.approx([same.angle, same.speed], abs=1e-3)
            )
            assert found[1] == pytest.approx(wanted[1], abs=2e-3)
            assert found[2:] == wanted[2:]
            ended = found[3]
        assert env.steps == 40


@pytest.mark.parametrize("definition", [
    PENDULUM, STOCK, MAZE, CONTROL, SPRING, WEATHER
])
def test_episodes_together_match_one_by_one(definition: dict) -> None:
    """
    まとめて進めた結果が, Wrapper で包んで 1 つずつ進めた結果と同じになること
    を確かめる関数

    Parameters
    ----------
    definition: dict
        config の environment

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    model = Policy(definition)
    env = make_formula_env(definition)
    alone = gymnasium.Wrapper(make_formula_env(definition))
    assert runs_together(env) and not runs_together(alone)
    batches, paths = [], []
    for item in (env, alone):
        loader = EvaluationLoader(item, model, episodes=6, seed=3,
                                  success_key="is_success",
                                  record_trajectory=True)
        batches.append(next(iter(loader)))
        paths.append(loader.trajectory.episodes)
    assert batches[0].keys() == batches[1].keys()
    for name, value in batches[0].items():
        if isinstance(value, torch.Tensor):
            assert torch.allclose(value.double(), batches[1][name].double(),
                                  atol=1e-3), name
    assert batches[0]["episode_lengths"].sum() > 6

    # 軌跡も同じ歩数で, 同じ終わり方
    assert [len(rows) for rows in paths[0]] == [len(rows) for rows in paths[1]]
    assert paths[0][0][0].keys() == paths[1][0][0].keys()


def test_drawn_values_stay_the_same_in_one_step() -> None:
    """
    その歩で引いた需要と売れた数が, 次の状態と報酬で同じ値になることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = make_formula_env({
        **STOCK, "observation": ["stock"], "steps": 200,
        "violation": "prev_stock + order > room"
    })
    before = int(env.reset(seed=0)[0][0])
    rng, demands = np.random.default_rng(0), set()
    for _ in range(200):
        order = int(rng.integers(4))
        found = env.step(order)
        after = int(found[0][0])
        ready = min(before + order, 6)
        assert found[1] == pytest.approx(3 * (ready - after) - order
                                         - 0.2 * after, abs=1e-5)
        assert found[4]["cost"] == (before + order > 6)
        demands.add(ready - after)
        before = after
    assert demands == {0, 1, 2, 3, 4}


def test_stock_plan_earns_the_known_amount() -> None:
    """
    動的計画法で求めた注文の仕方を式の環境で動かすと, 計算どおりの利益になる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 残りの日数によらず同じ注文をするとき, 期待する利益が最も大きい仕方
    gain, follow = np.zeros((7, 4)), np.zeros((7, 4, 7))
    for stock in range(7):
        for order in range(4):
            for demand in range(5):
                ready = min(stock + order, 6)
                sold = min(ready, demand)
                gain[stock, order] += (
                    3 * sold - order - 0.2 * (ready - sold)
                ) / 5
                follow[stock, order, ready - sold] += 1 / 5
    value = np.zeros(7)
    for _ in range(100):
        value = (gain + 0.95 * follow @ value).max(1)
    chosen = (gain + 0.95 * follow @ value).argmax(1)
    total, rows = np.zeros(7), np.arange(7)
    for _ in range(12):
        total = gain[rows, chosen] + follow[rows, chosen] @ total

    # 注文の仕方を, 在庫の数ごとのスコアにして動かす
    model = Policy(STOCK, 0)
    with torch.no_grad():
        model.actor.weight.copy_(torch.eye(4)[torch.as_tensor(chosen)].T)
    found = reward_of(STOCK, model, 4000)
    assert found == pytest.approx(total.mean(), abs=0.6)


def test_numbered_moves_reach_the_shortest_way(tmp_path: Path) -> None:
    """
    番号で選ぶ行動の方策を式だけで学習し, 値反復で求めた最短の歩数に届くこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 値反復で, マスごとの最短の歩数を計算
    far = {place: 99 for place in FREE} | {GOAL: 0}
    for _ in range(30):
        for row, col in FREE:
            nexts = [(row + down, col + right) for down, right in MOVES]
            far[row, col] = 1 + min(far.get(place, 99) for place in nexts)
    assert max(far.values()) < 60
    env = make_formula_env(MAZE)
    starts = [divmod(int(env.reset(seed=10000 + index)[0].argmax()), 5)
              for index in range(64)]
    best = -np.mean([far[place] for place in starts])

    torch.manual_seed(0)
    model = Policy(MAZE)
    before = reward_of(MAZE, model)
    trainer, _ = learn(tmp_path, MAZE, model, 10, 1e-2, entropy_coef=0.01)
    assert before < 3 * best
    assert reward_of(MAZE, model) == pytest.approx(best, abs=0.35)
    assert trainer.history.records[-1]["valid/success"] == 1


def test_ranged_action_reaches_the_known_control(tmp_path: Path) -> None:
    """
    範囲のある行動の方策を式だけで学習し, 式で解いた最良の制御に近づくことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # リカッチ方程式を最後の歩から解いた, 歩ごとの最良のゲインと費用
    constants = CONTROL["constants"]
    move, push, weight = (np.array(constants[name]) for name in "ABQ")
    cost = np.zeros((2, 2))
    gains = []
    for _ in range(CONTROL["steps"]):
        gain = np.linalg.solve(0.1 + push.T @ cost @ push,
                               push.T @ cost @ move)
        cost = weight + move.T @ cost @ (move - push @ gain)
        gains.insert(0, gain)

    # 最良のゲインを式の環境で動かすと, 計算した費用になる
    env, best = make_formula_env(CONTROL), 0.0
    for index in range(64):
        x, _ = env.reset(seed=10000 + index)
        ideal, total = -float(x @ cost @ x), 0.0
        for gain in gains:
            x, reward, *_ = env.step(-gain @ x)
            total += reward
        assert total == pytest.approx(ideal, rel=1e-4)
        best += ideal / 64

    # 行動が 0 の方策から始めて, 最良に近づくまで学習
    torch.manual_seed(0)
    model = Policy(CONTROL, 0)
    with torch.no_grad():
        model.actor.weight.zero_()
    before = reward_of(CONTROL, model)
    learn(tmp_path, CONTROL, model, 20, 3e-2, 640, entropy_coef=0.03)
    assert before < 2 * best
    assert reward_of(CONTROL, model) > 1.1 * best


@pytest.mark.parametrize("width", [0.01, 100])
def test_any_range_is_learned_alike(width: float, tmp_path: Path) -> None:
    """
    行動の範囲をどの単位で書いても, 同じように学習できることを確かめる関数

    Parameters
    ----------
    width: float
        暖房の強さの上限
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 部屋の温度を 20 度に保つ. 式の中では, 強さを上限で割った割合だけを使う
    definition = {
        "state": {"temp": {
            "start": "10 + 10 * uniform(1)",
            "next": f"temp + 0.2 * (5 - temp) + 8 * power / {width}"
                    " + 0.3 * normal(1)"
        }},
        "action": {"power": {"low": 0, "high": width}},
        "observation": "(temp - 15) / 5", "reward": "-abs(temp - 20)",
        "steps": 30
    }
    assert environment_errors(definition) == []
    torch.manual_seed(0)
    model = RangedPolicy(definition)
    learn(tmp_path, definition, model, 20, 1e-2, 640)
    # 毎歩ちょうど 20 度を狙う最良は, 約 -7.6
    assert reward_of(definition, model) > -9


def test_resume_gives_the_same_policy(tmp_path: Path) -> None:
    """
    途中から再開した学習が, 通しの学習と同じ方策になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    weights = []
    for name, stops in (("whole", (4,)), ("again", (2, 4))):
        path = None
        for epochs in stops:
            torch.manual_seed(0)
            model = Policy(PENDULUM)
            trainer, run_dir = learn(
                tmp_path / f"{name}{epochs}", PENDULUM, model, epochs, 1e-2,
                64, path
            )
            path = run_dir / "last.pt"
        weights.append(model.state_dict())
    assert len(trainer.history.records) == 4
    for name, value in weights[0].items():
        assert torch.equal(value, weights[1][name]), name


def test_policy_is_exported_and_evaluated(tmp_path: Path) -> None:
    """
    式の環境の方策を書き出し, 読み込んだ方策を同じ環境で動かせることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for index, definition in enumerate((PENDULUM, MAZE)):
        env, model = make_formula_env(definition), Policy(definition)
        folder = export_policy(tmp_path / str(index), model,
                               env.observation_space, env.action_space)
        policy = load_policy(folder, Policy(definition))
        trajectory = Trajectory()
        rows = evaluate_policy(policy, env, 3, 10000, trajectory=trajectory)
        wanted = EvaluationLoader(env, model, episodes=3, seed=10000)
        rewards = next(iter(wanted))["episode_rewards"]
        assert [row["reward"] for row in rows] == pytest.approx(
            rewards.tolist(), abs=1e-2
        )


def test_previous_values_and_step_numbers() -> None:
    """
    報酬の中の状態は進んだ後の値, prev_ を付けると進む前の値になり, step は
    0 から数えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = make_formula_env({
        "state": {"n": {"start": "10", "next": "n + add + 1"},
                  "half": {"start": "n / 2", "next": "n"}},
        "action": {"add": {"choice": 3}},
        "values": {"double": "2 * n"},
        "reward": "1000 * n + prev_n + 0.1 * step + 0 * prev_double",
        "failure": "double > 30", "steps": 9
    })
    assert env.reset()[0].tolist() == [10, 5]
    assert env.step(2)[:2] == (pytest.approx([13, 10]), 13010)
    found = env.step(0)
    assert found[:4] == (pytest.approx([14, 13]), pytest.approx(14013.1),
                         False, False)
    assert env.step(2)[2:] == (True, False, {})


@pytest.mark.filterwarnings("error")
def test_slopes_run_one_by_one() -> None:
    """
    式の中に微分のある環境は, まとめずに 1 つずつ進めて同じ結果になることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "state": {"x": {"start": "2 * uniform(2) - 1",
                        "next": "x - 0.1 * d(sum(x^4), x) + 0.1 * u"}},
        "action": {"u": {"low": -1, "high": 1, "shape": [2]}},
        "reward": "-sum(x^2)", "steps": 5
    }
    assert environment_errors(definition) == []
    env = make_formula_env(definition)
    assert not env.dynamics.batched
    before = env.reset(seed=0)[0]
    after = env.step(np.array([1.0, -1.0]))[0]
    np.testing.assert_allclose(
        after, before - 0.4 * before**3 + np.array([0.1, -0.1]), atol=1e-6
    )
    stats = env.run_episodes(Policy(definition), ExperienceBuffer(),
                             Exploration(), False, 3)
    assert [item["length"] for item in stats] == [5, 5, 5]


def test_sizes_and_given_data() -> None:
    """
    方策の形を決める数と, 渡したデータを式で使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = OmegaConf.create({
        "state": {"day": {"start": "0", "next": "day + 1"}},
        "action": {"up": {"low": 0, "high": 1}, "side": {
            "low": [0, 1][0], "high": 2, "shape": [2, 3]}},
        "observation": "price[day]", "steps": 3,
        "reward": "price[prev_day] * (up + sum(side))"
    })
    given = {"price": torch.tensor([5.0, 7.0, 11.0, 0.0])}
    assert environment_errors(definition, given) == []
    assert environment_sizes(definition, given) == {
        "observation": 1, "kind": "box", "action": 7, "names": ["up", "side"],
        "shapes": {"up": [], "side": [2, 3]},
        "action_range": {"low": [0] * 7, "high": [1] + [2] * 6}
    }
    assert environment_sizes(MAZE)["action_range"] is None
    env = make_formula_env(definition, given)
    env.reset()
    rewards = [env.step(np.ones(7))[1] for _ in range(3)]
    assert rewards == [35, 49, 77]


def test_loops_move_in_small_steps() -> None:
    """
    1 歩の中を細かく進める繰り返しの値が, Python で書いた同じ動きと合うことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert environment_errors(SPRING) == []
    env = make_formula_env(SPRING)
    x, v = env.reset(seed=4)[0]
    for force in (0.7, -1.0, 0.2):
        for _ in range(5):
            x, v = x + 0.02 * v, v + 0.02 * (3 * force - 4 * x)
        observation, reward = env.step(np.array([force]))[:2]
        assert observation == pytest.approx([x, v], abs=1e-5)
        assert reward == pytest.approx(-abs(x - 0.5), abs=1e-5)


def test_picked_numbers_follow_the_chances() -> None:
    """
    pick で選ぶ番号が, 状態で変わる確率のとおりに出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert environment_errors(WEATHER) == []
    env = make_formula_env({**WEATHER, "steps": 4000})
    env.reset(seed=0)
    path = [0, *(int(env.step(0)[0].argmax()) for _ in range(4000))]
    counts = np.zeros((3, 3))
    np.add.at(counts, (path[:-1], path[1:]), 1)
    shares = counts / counts.sum(axis=1, keepdims=True)
    assert shares == pytest.approx(np.array(CHANCES), abs=0.04)
    assert counts[0, 2] == 0


def test_complex_noise_moves_both_parts() -> None:
    """
    複素数の状態に足す乱数が, 実部にも虚部にも同じ大きさで入ることを確かめる
    関数 (大きさの 2 乗の平均は 1)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = make_formula_env({
        "state": {"z": {"start": "complex(zeros(4000), 0)",
                        "next": "z + noise(z)"}},
        "action": {"u": {"low": -1, "high": 1}},
        "observation": ["real(z)", "imag(z)"], "reward": "-u**2", "steps": 1
    })
    env.reset(seed=0)
    parts = env.step(np.zeros(1))[0].reshape(2, 4000)
    assert (parts**2).mean(axis=1) == pytest.approx([0.5, 0.5], abs=0.05)
    assert abs((parts[0] * parts[1]).mean()) < 0.05


def test_uniform_noise_matches_formulas(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    環境の uniform_noise も, 複素数なら実部と虚部の両方に入り, 0 を引いても log
    が無限大にならないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        0 を引いたことにするのに使う

    Returns
    ----------
    None
    """
    env = make_formula_env({
        "state": {"z": {"start": "complex(zeros(4000), 0)",
                        "next": "uniform_noise(z)"},
                  "x": {"start": "zeros(3)",
                        "next": "-log(-log(uniform_noise(x)))"}},
        "action": {"u": {"low": -1, "high": 1}},
        "observation": ["real(z)", "imag(z)", "x"], "reward": "-u**2",
        "steps": 1
    })
    env.reset(seed=0)
    parts = env.step(np.zeros(1))[0][:8000].reshape(2, 4000)
    assert parts.min() >= 0 and parts.max() < 1
    assert parts.mean(axis=1) == pytest.approx([0.5, 0.5], abs=0.03)
    assert abs(np.corrcoef(parts)[0, 1]) < 0.05

    env.reset(seed=0)
    monkeypatch.setattr("ml_found.rl.formula_env.pull", lambda plan, _: [
        torch.zeros(shape, dtype=kind) for *_, shape, kind in plan
    ])
    assert np.isfinite(env.step(np.zeros(1))[0]).all()


def test_every_draw_has_a_source() -> None:
    """
    式で書ける全ての乱数に, 環境の乱数からの引き方があることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(SOURCES) == set(DRAWS)


def test_reaching_the_goal_broken_is_a_failure() -> None:
    """
    目標に着くのと同時に失敗した歩を, 1 つずつ進めても, まとめて進めても, 成功
    に数えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    definition = {
        "state": {"x": {"start": "randint(2, 1)", "next": "x + 2"}},
        "action": {"u": {"choice": 2}}, "reward": "-u",
        "success": "x > 3", "failure": "x > 4", "steps": 9
    }
    env = make_formula_env(definition)
    policy, buffer = Policy(definition), ExperienceBuffer()
    ends = {}
    for seed in range(8):
        start = int(env.reset(seed=seed)[0][0])
        env.step(0)
        _, _, terminated, _, info = env.step(0)
        ends[start] = (terminated, info["is_success"])
        stats = env.run_episodes(policy, buffer, Exploration(), True, 1,
                                 [seed], success_key="is_success")
        assert stats[0]["success"] is info["is_success"]
    assert ends == {0: (True, True), 1: (True, False)}


def test_lost_state_stops_the_episode() -> None:
    """
    観測にも報酬にも使わない状態が NaN になったら伝えることを確かめる関数

    NaN との大小は常に偽なので, 伝えないと失敗の終わりが成り立たないまま進む

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = make_formula_env({
        "state": {"x": {"start": "4", "next": "sqrt(x - 3 * u) - 1"}},
        "action": {"u": {"low": -1, "high": 1}}, "observation": "1",
        "reward": "1", "failure": "abs(x) > 5", "steps": 9
    })
    env.reset()
    env.step(np.ones(1))
    with pytest.raises(FormulaError, match="「x」の値が、2 歩目で"):
        env.step(np.ones(1))


def test_wrong_calls_stop() -> None:
    """
    始める前の step, 範囲の外の番号, 途中で有限でなくなる値を伝えることを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    env = make_formula_env(MAZE)
    with pytest.raises(ValueError, match="step の前に reset"):
        env.step(0)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="0 から 3"):
        env.step(4)

    # 無作為な行動の確認では起きず, 同じ行動を続けたときだけ溢れる動き
    env = make_formula_env({
        "state": {"x": {"start": "1", "next": "x * exp(20 * u)"}},
        "action": {"u": {"low": -1, "high": 1}}, "reward": "-x", "steps": 99
    })
    env.reset()
    with pytest.raises(FormulaError, match=r"5 歩目で有限の数になりません"):
        for _ in range(9):
            env.step(np.ones(1))


@pytest.mark.parametrize(("change", "part"), [
    ({"rewards": "1"}, "rewards という項目はありません"),
    ({"reward": None}, "reward を書いてください"),
    ({"steps": 0}, "steps には、1 以上の整数"),
    ({"steps": 2.5}, "steps には、1 以上の整数"),
    ({"state": {"angle": {"start": "0"}}}, "next"),
    ({"action": {"force": {"low": 2, "high": -2}}},
     "low を high より小さくしてください (2 と -2)"),
    ({"action": {"force": {"low": -2, "high": float("inf")}}},
     "有限の数を、引用符を付けずに書いてください (-2 と inf)"),
    ({"action": {"force": {"low": "-2", "high": 2}}},
     "有限の数を、引用符を付けずに書いてください ('-2' と 2)"),
    ({"action": {"force": {"choice": 1}}}, "2 以上の整数"),
    ({"action": {"force": {"choice": 3, "low": 0}}}, "choice (通りの数) だけ"),
    ({"action": {"force": {"choice": 3}, "b": {"choice": 2}}},
     "1 つだけにしてください"),
    ({"action": {"force": {"low": -2, "high": 2},
                 "idle": {"low": 0, "high": 1}}},
     "行動 idle をどう選んでも"),
    ({"reward": "-angel^2 - force"}, "angel"),
    ({"reward": "-prev_force"}, "prev_force"),
    ({"observation": ["prev_angle"]}, "報酬と終わりの式だけで"),
    ({"observation": ["angle", "force"]}, "観測の式では、行動 force"),
    ({"observation": "sqrt(-1 - speed^2)"}, "有限の数になりません"),
    ({"reward": "-angle * eye(3)[0] - force"}, "1 つの実数になりません"),
    ({"success": "angle == 0"}, "近さで書いて"),
    ({"values": {"faster": "faster + force"}},
     "faster 自身に戻ります。1 歩前の値を使うときは、状態として"),
    ({"values": {"faster": "speed + force", "total": "total + speed"},
      "reward": "-total"},
     "total 自身に戻ります。1 歩前の値を使うときは、状態として"),
    ({"values": {"faster": "log(-1 - speed^2) + force"}},
     "有限の数になりません"),
    ({"values": {"prev_x": "1", "faster": "speed + force"}},
     "prev_ で始まる名前"),
    ({"values": {"faster": "speed + force * eye(3)[0]"}, "state": {
        "angle": {"start": "eye(2)[0]", "next": "angle + faster[0]"},
        "speed": {"start": "eye(2)[0]", "next": "faster"}
    }}, "形"),

    # 1 つの数で始めた状態が, 書き間違いで並びになる
    ({"state": {**PENDULUM["state"],
                "speed": {"start": "0", "next": "faster + zeros(2)"}},
      "reward": "-speed^2 - force^2"},
     "始めの値が 1 つの数なのに、次の値が並び (形は 2) になっています。"),

    # どの行動でも 1 歩目で終わる条件
    ({"success": "speed > -9"},
     "どれも 1 歩目で「うまくいった終わり」の条件が成り立ちました。"),
    ({"success": "force > 0", "failure": "force <= 0"},
     "1 歩目で「うまくいった終わり」か「失敗の終わり」の条件が"),
    ({"action": {"force": {"choice": 40}}, "failure": "speed < 9"},
     "行動を替えながら 40 回試しました"),

    # 決まった整数ではない上限
    ({"values": {"faster": "speed + force + randint(step + 1, 1)"}},
     "round(n * uniform(1)[0] - 0.5)"),
    ({"values": {"faster": "speed + force + sum(normal(step + 1))"}},
     "正の整数を書いてください")
])
def test_mistakes_are_told_before_learning(change: dict, part: str) -> None:
    """
    環境の書き間違いを, 学習の前に直し方の分かる文で伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        PENDULUM から変える項目
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    assert environment_errors(PENDULUM) == []
    errors = environment_errors({**PENDULUM, **change})
    assert errors and any(part in message for message in errors), errors


@pytest.mark.parametrize("change", [
    {"state": {**SPRING["state"], "x": {"start": "0", "next": "place"}}},
    {"state": {**SPRING["state"], "x": {"start": "0", "next": "place"}},
     "reward": "-sum(abs(x))"},
    {"state": {**SPRING["state"], "x": {"start": "0", "next": "1 * place"}}},
    {"state": {**SPRING["state"], "x": {"start": "0", "next": "near"}},
     "values": {"near": "place"}},
    {"reward": "-abs(place - 0.5)"}, {"failure": "place > 9"}
])
def test_list_of_repeated_values_is_told(change: dict) -> None:
    """
    繰り返しの最後の値を [-1] なしで書いた所と, その直し方を伝えることを確か
    める関数

    Parameters
    ----------
    change: dict
        SPRING から変える項目

    Returns
    ----------
    None
    """
    errors = environment_errors({**SPRING, **change})
    assert len(errors) == 1
    assert "最後の値は place[-1] と書いてください。" in errors[0]


@pytest.mark.parametrize(("change", "part", "added", "fixed"), [
    ({"observation": ["stock", "order"]},
     "その start を 0、next を order にして、観測にはその状態を書いて",
     {"start": "0", "next": "order"}, {"observation": ["stock", "seen"]}),
    ({"observation": ["stock", "demand"]},
     "next を demand にして、観測にはその状態を書いて",
     {"start": "0", "next": "demand"}, {"observation": ["stock", "seen"]}),
    ({"reward": "sold - prev_sold"},
     "next を sold にし、その状態の名前に prev_ を付けて書いて",
     {"start": "0", "next": "sold"}, {"reward": "sold - prev_seen"})
])
def test_told_ways_to_fix_work(
    change: dict, part: str, added: dict, fixed: dict
) -> None:
    """
    状態を足す直し方のとおりに書くと, エラーが無くなることを確かめる関数

    Parameters
    ----------
    change: dict
        STOCK から変える項目 (書き間違い)
    part: str
        文に含む直し方
    added: dict
        直し方のとおりに足す状態
    fixed: dict
        足した状態を使って直した項目

    Returns
    ----------
    None
    """
    errors = environment_errors({**STOCK, **change})
    assert len(errors) == 1 and part in errors[0], errors
    state = {**STOCK["state"], "seen": added}
    assert environment_errors({**STOCK, "state": state, **fixed}) == []


@pytest.mark.parametrize("change", [
    # 繰り返しの値の並びを, 状態に残して方策に見せる
    {"state": {**SPRING["state"],
               "trail": {"start": "zeros(6)", "next": "place"}}},
    # 繰り返しの値を 1 つにまとめてから, 1 つの数で始めた状態を並びにする
    {"state": {**SPRING["state"],
               "trail": {"start": "0", "next": "sum(place) * eye(3)[0]"}}},
    # 1 歩で終わると決めた課題
    {"success": "x < 9", "steps": 1},
    # 範囲の端の行動では必ず終わり, 小さな行動でだけ続けられる
    {"action": {"force": {"low": -25000, "high": 25000}},
     "failure": "abs(v) > 9"},
    # 条件に使う, 有限ではない値
    {"state": {**SPRING["state"],
               "best": {"start": "-log(0)", "next": "min(best, abs(x))"}},
     "observation": ["x", "v"]}
])
def test_correct_environments_are_not_stopped(change: dict) -> None:
    """
    間違いに似ていても正しい書き方は止めないことを確かめる関数

    Parameters
    ----------
    change: dict
        SPRING から変える項目

    Returns
    ----------
    None
    """
    assert environment_errors({**SPRING, **change}) == []
