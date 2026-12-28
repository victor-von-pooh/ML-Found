# 式で書いた環境の始まりと 1 歩を計算する部分. 式は 1 つのエピソードの値で書き,
# 多くのエピソードは torch.vmap でまとめて進める (1 歩ごとに式を木から計算する
# ので, 1 つずつ進めると学習が終わらないため)
import math
from typing import Any, Callable, Iterable, Mapping, Optional, Union

import numpy as np
import torch

from ml_found.compose.constants import constants_of
from ml_found.compose.definition import normal_keys
from ml_found.rl.rules import CHOICE_KEY, OUTCOMES, Rules
from ml_modelcontrol.formula.book import STEP, Book
from ml_modelcontrol.formula.compute import compute, shape_text, tensor_of
from ml_modelcontrol.formula.scope import RowError, Scope, chances_of
from ml_modelcontrol.formula.syntax import FormulaError

# 状態の値の型 (整数か小数か) が決まるまで, 試しに進める回数の上限
SETTLE_STEPS = 4

# 式の乱数ごとの, 環境の乱数からの引き方. pick は 0 から 1 の値を引き, 確率を
# 順に足した幅のどこに入るかで番号を選ぶ
SOURCES = {
    "normal": "normal", "noise": "normal", "uniform": "uniform",
    "uniform_noise": "uniform", "pick": "uniform", "randint": "randint"
}


class Draws:
    def __init__(self, values: Optional[Iterable[torch.Tensor]] = None):
        # 先に引いた乱数 (None なら, 何を引くかを書き留めるだけ) を保存
        self.values = None if values is None else list(values)
        self.used = 0

        # 何を引くかの記録と, 書き留めるときに使う仮の乱数を用意
        self.plan: list[tuple] = []
        self.spare = torch.Generator().manual_seed(0)

    def take(self, name: str, inputs: list) -> torch.Tensor:
        """
        次に使う乱数を渡す関数

        Parameters
        ----------
        name: str
            SOURCES のキーのどれか
        inputs: list
            式の括弧の中の値

        Returns
        ----------
        value: torch.Tensor
            乱数 (pick なら, 選んだ番号)

        Raises
        ----------
        FormulaError
            乱数を引けない値を書いた場合
        """
        if self.values is None:
            if name == "randint" and isinstance(inputs[0], torch.Tensor):
                raise FormulaError(
                    "randint の上限には、決まった整数を書いてください。状態や"
                    "行動で変わる数 n から選ぶときは、round(n * uniform(1)[0] "
                    "- 0.5) と書きます (0 から n - 1 までの番号)。"
                )
            value = Scope({}, generator=self.spare).draw(name, inputs)
            limit = int(inputs[0]) if name == "randint" else None
            kind = torch.float32 if name == "pick" else value.dtype
            self.plan.append((SOURCES[name], limit, tuple(value.shape), kind))
            return value
        value = self.values[self.used]
        self.used += 1

        # 番号を選ぶ確率は状態で変わるので, 番号は引いた後で決める
        if name == "pick":
            ends = chances_of(tensor_of(inputs[0])).cumsum(-1)
            value = (ends <= value.unsqueeze(-1)).sum(-1).clamp(
                max=ends.shape[-1] - 1
            )

        # log を取っても無限大にならないように, 0 だけを除外
        if name == "uniform_noise" and not value.is_complex():
            value = value.clamp(min=torch.finfo(value.dtype).tiny)

        return value


class DrawnScope(Scope):
    # 先に引いた乱数を使う Scope. まとめて進めても, エピソードごとの乱数の列が
    # 1 つずつ進めたときと同じになる
    generator: Draws

    def draw(self, name: str, inputs: list) -> torch.Tensor:
        """
        乱数を引く代わりに, 先に引いた値を渡す関数

        Parameters
        ----------
        name: str
            SOURCES のキーのどれか
        inputs: list
            式の括弧の中の値

        Returns
        ----------
        value: torch.Tensor
            乱数
        """
        value = self.generator.take(name, inputs)

        return value


class Dynamics:
    def __init__(
        self, definition: Mapping, given: Optional[Mapping[str, Any]] = None
    ):
        # 読んだ式と, 学習の間は変わらない値を保存
        self.rules = Rules(definition)
        self.steps = int(self.rules.steps)
        self.fixed = constants_of(self.rules.settings["constants"],
                                  normal_keys(given))

        # 行動の種類と, 名前ごとの形と値の数, 範囲を保存
        actions = self.rules.settings["action"]
        choices = [item[CHOICE_KEY] for item in actions.values()
                   if CHOICE_KEY in item]
        self.choices = int(choices[0]) if choices else None
        self.shapes = {} if choices else {
            name: tuple(item.get("shape") or ())
            for name, item in actions.items()
        }
        self.widths = [math.prod(shape) for shape in self.shapes.values()]
        self.low, self.high = (
            np.repeat([float(item[key]) for item in actions.values()],
                      self.widths).astype(np.float32)
            if self.shapes else None for key in ("low", "high")
        )

        # 状態の形と型, 始まりと 1 歩で引く乱数, 観測の数を, 試しに計算して
        # 保存
        self.forms: dict = {}
        self.opening, self.moving, self.size = self.settle()

        # まとめて計算できる式だけかを保存
        self.batched = True
        self.batched = self.batches()

    @property
    def kind(self) -> str:
        """
        行動の種類を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        kind: str
            discrete (番号で選ぶ) か box (範囲のある値)
        """
        kind = "box" if self.choices is None else "discrete"

        return kind

    @property
    def sloped(self) -> bool:
        """
        式の中に微分があるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        sloped: bool
            あれば True (環境を進めるときも, 勾配の計算が必要)
        """
        sloped = bool(self.rules.book.slopes or self.rules.opening.slopes)

        return sloped

    def scope(
        self, book: Book, values: Mapping[str, Any], draws: Draws
    ) -> DrawnScope:
        """
        式が名前を引く Scope を作る関数

        Parameters
        ----------
        book: Book
            途中の量と繰り返し
        values: Mapping[str, Any]
            状態, 行動, 歩の番号
        draws: Draws
            式の中の乱数

        Returns
        ----------
        scope: DrawnScope
            式に渡す Scope
        """
        # 歩の番号は, 状態と同じように歩ごとに変わる値として渡す. ただの整数だと,
        # 乱数の上限と数が, 試しに進めた始めの歩の番号で決まったままになる
        values = {**self.fixed, **values, STEP: torch.tensor(values[STEP])}
        scope = DrawnScope(values, book, generator=draws,
                           device=torch.device("cpu"))

        return scope

    def begin(
        self, drawn: Union[Draws, list[torch.Tensor]]
    ) -> tuple[dict, dict]:
        """
        1 つのエピソードの始めの状態と観測を計算する関数

        Parameters
        ----------
        drawn: Union[Draws, list[torch.Tensor]]
            先に引いた乱数

        Returns
        ----------
        state: dict
            状態の名前から値
        found: dict
            observation (始めの観測)
        """
        draws = drawn if isinstance(drawn, Draws) else Draws(drawn)
        scope = self.scope(self.rules.opening, {STEP: 0}, draws)
        state = {
            name: self.fitted(name, valued(
                f"「{name}」の始めの値の式", scope.__getitem__, name
            )) for name in self.rules.nexts
        }
        found = {"observation": self.observe(state, 0, draws)}

        return state, found

    def advance(
        self, state: Mapping[str, torch.Tensor], action: torch.Tensor,
        step: int, drawn: Union[Draws, list[torch.Tensor]]
    ) -> tuple[dict, dict]:
        """
        1 つのエピソードを 1 歩進める関数

        Parameters
        ----------
        state: Mapping[str, torch.Tensor]
            今の状態
        action: torch.Tensor
            行動 (番号か, 範囲のある値を 1 列に並べたもの)
        step: int
            今の歩の番号 (0 から)
        drawn: Union[Draws, list[torch.Tensor]]
            先に引いた乱数

        Returns
        ----------
        following: dict
            進んだ後の状態
        found: dict
            reward, success, failure, violation のうち式を書いたものと,
            observation (進んだ後の観測)
        """
        draws = drawn if isinstance(drawn, Draws) else Draws(drawn)
        scope = self.scope(
            self.rules.book, {**state, **self.split(action), STEP: step}, draws
        )
        following = {
            name: self.fitted(name, valued(
                f"「{name}」の次の値の式", compute, tree, scope
            )) for name, tree in self.rules.nexts.items()
        }
        self.check_last(state, following)

        # 報酬と終わりは, 進んだ後の状態から計算. 行動か乱数で決まる量は,
        # この歩で起きたことの値をそのまま渡す
        after = scope.child({
            **following,
            **{name: scope[source]
               for name, source in self.rules.previous.items()},
            **{name: scope[name] for name in self.rules.carried}
        })
        found = {}
        for key, tree in self.rules.outcomes.items():
            label = f"{OUTCOMES[key]}の式"
            value = tensor_of(valued(label, compute, tree, after))
            if value.numel() != 1 or value.is_complex():
                raise FormulaError(
                    f"{label}の値が 1 つの実数になりません (形は "
                    f"{shape_text(value)})。sum( ) や max( ) で 1 つにまとめる"
                    "か、[0] のように 1 つを選んでください。"
                    + "".join(map(last_advice, self.rules.lists(tree)[:1]))
                    + "".join(
                        f"「{name}」は、始めの値が 1 つの数なのに、次の値が並"
                        f"び (形は {shape_text(item)}) になっています。"
                        for name, item in following.items()
                        if item.ndim and not state[name].ndim
                    )
                )
            found[key] = value.reshape(()).to(torch.get_default_dtype())

        # 目標に着くのと同時に失敗した歩は, 成功に数えない
        if "success" in found and "failure" in found:
            found["success"] = found["success"] * (found["failure"] == 0)
        found["observation"] = self.observe(following, step + 1, draws)

        return following, found

    def check_last(
        self, state: Mapping[str, torch.Tensor],
        following: Mapping[str, torch.Tensor]
    ) -> None:
        """
        繰り返しの最後の値のつもりで, 値の並びを次の値にした状態を伝える関数

        Parameters
        ----------
        state: Mapping[str, torch.Tensor]
            今の状態
        following: Mapping[str, torch.Tensor]
            進んだ後の状態

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            次の値で, 繰り返しの回数の分だけ軸が増える場合
        """
        for name, listed in self.rules.listed.items():
            shape = tuple(following[name].shape)
            count = self.rules.book.owners[listed].steps + 1
            if len(shape) > state[name].ndim and shape[0] == count:
                sizes = ", ".join(map(str, shape))
                raise FormulaError(
                    f"「{name}」の次の値の式: {last_advice(listed)}並びのまま"
                    f"残すときは、始めの値を zeros({sizes}) のように同じ形に"
                    "してください。"
                )

    def observe(
        self, state: Mapping[str, torch.Tensor], step: int, draws: Draws
    ) -> torch.Tensor:
        """
        状態から, 方策に渡す観測を計算する関数

        Parameters
        ----------
        state: Mapping[str, torch.Tensor]
            状態
        step: int
            終えた歩の数
        draws: Draws
            式の中の乱数

        Returns
        ----------
        observation: torch.Tensor
            1 列に並べた観測
        """
        if self.rules.observed:
            scope = self.scope(self.rules.book, {**state, STEP: step}, draws)
            parts = [tensor_of(valued("観測の式", compute, tree, scope))
                     for tree in self.rules.observed]
        else:
            parts = list(state.values())
        if any(part.is_complex() for part in parts):
            raise FormulaError(
                "観測に複素数が入っています。real( ) と imag( ) で、実部と虚部に"
                "分けてください。"
            )
        observation = torch.cat([
            part.reshape(-1).to(torch.float32) for part in parts
        ])

        return observation

    def split(self, action: torch.Tensor) -> dict:
        """
        方策が出した行動を, 式で使う名前ごとの値に分ける関数

        Parameters
        ----------
        action: torch.Tensor
            番号か, 範囲のある値を 1 列に並べたもの

        Returns
        ----------
        values: dict
            行動の名前から値
        """
        if self.kind == "discrete":
            values = {self.rules.actions[0]: action}
            return values
        values = {
            name: part.reshape(shape) for (name, shape), part
            in zip(self.shapes.items(), action.split(self.widths))
        }

        return values

    def fitted(self, name: str, value: Any) -> torch.Tensor:
        """
        状態の値を, 決めた形と型にする関数

        Parameters
        ----------
        name: str
            状態の名前
        value: Any
            計算した値

        Returns
        ----------
        fitted: torch.Tensor
            形と型をそろえた値 (決める前なら, 計算したままの形と型. 1 つの数は,
            表の番号にそのまま使えるように軸を無くす)

        Raises
        ----------
        FormulaError
            始めの値と次の値の形が合わない場合
        """
        fitted = tensor_of(value)
        if fitted.numel() == 1 and fitted.ndim == 1:
            fitted = fitted.reshape(())
        if name in self.forms:
            shape, kind = self.forms[name]
            if fitted.shape != shape:
                try:
                    fitted = fitted.expand(shape)
                except RuntimeError as error:
                    raise FormulaError(
                        f"「{name}」の形が、進める前と後で変わります (始めは "
                        f"{' × '.join(map(str, shape)) or '1 つの数'}、次は "
                        f"{shape_text(fitted)})。"
                    ) from error
            fitted = fitted.to(kind)

        return fitted

    def settle(self) -> tuple[list, list, int]:
        """
        試しに進めて, 状態の形と型, 引く乱数, 観測の数を決める関数

        Parameters
        ----------
        None

        Returns
        ----------
        opening: list
            始まりで引く乱数
        moving: list
            1 歩で引く乱数
        size: int
            観測の数

        Raises
        ----------
        FormulaError
            計算できない式がある場合
        """
        action = torch.zeros((), dtype=torch.long) if self.kind == (
            "discrete"
        ) else torch.from_numpy((self.low + self.high) / 2)
        with torch.set_grad_enabled(self.sloped):
            for _ in range(SETTLE_STEPS):
                first, moves = Draws(), Draws()
                state, found = self.begin(first)
                following, _ = self.advance(state, action, 0, moves)

                # 0 で始めて小数を足す状態は小数に, 1 つの数で始めて並びになる
                # 状態は並びにして, 変わらなくなるまで試す
                forms = {
                    name: (following[name].shape
                           if value.numel() == 1 else value.shape,
                           torch.promote_types(value.dtype,
                                               following[name].dtype))
                    for name, value in state.items()
                }
                if forms == self.forms:
                    break
                self.forms = forms
        size = found["observation"].numel()

        return first.plan, moves.plan, size

    def batches(self) -> bool:
        """
        複数のエピソードをまとめて計算できるかを, 試して返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        batched: bool
            できれば True. 微分 (d) と at を使う式は, まとめて計算できないので
            1 つずつ計算する
        """
        actions = torch.zeros(2, dtype=torch.long) if self.kind == (
            "discrete"
        ) else torch.from_numpy(np.stack([self.low, self.high]))
        rng = np.random.default_rng(0)
        try:
            state, _ = self.begin_many(pull(self.opening, rng, 2), 2)
            self.advance_many(state, actions, 0, pull(self.moving, rng, 2))
            batched = True
        except (FormulaError, RuntimeError):
            batched = False

        return batched

    def begin_many(
        self, drawn: list[torch.Tensor], count: int
    ) -> tuple[dict, dict]:
        """
        複数のエピソードの始めの状態と観測を計算する関数

        Parameters
        ----------
        drawn: list[torch.Tensor]
            エピソードごとに引いた乱数 (先頭の軸がエピソード)
        count: int
            エピソードの数

        Returns
        ----------
        state: dict
            状態の名前から, 先頭の軸がエピソードの値
        found: dict
            observation
        """
        with torch.set_grad_enabled(self.sloped):
            if drawn and self.batched:
                state, found = torch.vmap(self.begin)(drawn)
            elif drawn:
                state, found = stacked([
                    self.begin([value[index] for value in drawn])
                    for index in range(count)
                ])
            else:
                # 乱数の無い始まりは, どのエピソードも同じ
                state, found = stacked([self.begin([])] * count)

        return state, found

    def advance_many(
        self, state: Mapping[str, torch.Tensor], actions: torch.Tensor,
        step: int, drawn: list[torch.Tensor]
    ) -> tuple[dict, dict]:
        """
        複数のエピソードを 1 歩ずつ進める関数

        Parameters
        ----------
        state: Mapping[str, torch.Tensor]
            今の状態 (先頭の軸がエピソード)
        actions: torch.Tensor
            エピソードごとの行動
        step: int
            今の歩の番号
        drawn: list[torch.Tensor]
            エピソードごとに引いた乱数

        Returns
        ----------
        following: dict
            進んだ後の状態
        found: dict
            報酬, 終わり, 観測など (advance と同じ名前)
        """
        with torch.set_grad_enabled(self.sloped):
            if self.batched:
                following, found = torch.vmap(
                    self.advance, in_dims=(0, 0, None, 0)
                )(dict(state), actions, step, drawn)
            else:
                following, found = stacked([
                    self.advance(
                        {name: value[index] for name, value in state.items()},
                        actions[index], step,
                        [value[index] for value in drawn]
                    ) for index in range(len(actions))
                ])

        return following, found

    def broken(
        self, state: Mapping[str, torch.Tensor],
        found: Mapping[str, torch.Tensor], step: int
    ) -> Optional[str]:
        """
        有限の数にならなかった値を伝える文を返す関数

        Parameters
        ----------
        state: Mapping[str, torch.Tensor]
            進んだ後の状態
        found: Mapping[str, torch.Tensor]
            報酬, 終わり, 観測など
        step: int
            終えた歩の数

        Returns
        ----------
        message: Optional[str]
            画面に出す文 (全て有限の数なら None)
        """
        # 毎歩確かめるので, 初めに合計だけを見る. 観測にも報酬にも使わない
        # 状態は, NaN だけを見る (NaN との大小は常に偽で, 終わりの条件が成り
        # 立たないまま進むため)
        total = sum(value.sum() for value in found.values())
        lost = any(bool(value.isnan().any()) for value in state.values())
        if bool(torch.isfinite(total)) and not lost:
            return None
        names = {
            **{f"「{name}」": value for name, value in state.items()},
            "観測": found["observation"],
            **{label: found[name] for name, label in OUTCOMES.items()
               if name in found}
        }
        broken = [name for name, value in names.items()
                  if not bool(torch.isfinite(value).all())]
        if not broken:
            return None
        message = (
            f"{broken[0]}の値が、{step} 歩目で有限の数になりません。0 で割る所"
            "や、log と sqrt に 0 以下の値が入る所が無いかを確認してください。"
            "値が際限なく大きくなるときは、clip(値, 下限, 上限) で範囲に収める"
            "か、時間の刻みを小さくしてください。"
        )

        return message


class Group:
    def __init__(
        self, dynamics: Dynamics, count: int,
        source: Union[np.random.Generator, list[np.random.Generator]]
    ):
        # 環境の式と, 乱数の元 (1 つなら全てのエピソードで使い, 並びならエピ
        # ソードごとに使う) と, エピソードの数を保存
        self.dynamics = dynamics
        self.source = source
        self.count = count

        # 同じ歩まで進んだエピソードの状態と観測を保存
        self.step = 0
        self.state, found = dynamics.begin_many(
            pull(dynamics.opening, source, count), count
        )
        self.keep_found(self.state, found)

    def keep_found(self, state: dict, found: dict) -> None:
        """
        計算した状態と観測を, 有限の数かを確かめて保存する関数

        Parameters
        ----------
        state: dict
            状態
        found: dict
            観測など

        Returns
        ----------
        None

        Raises
        ----------
        FormulaError
            有限の数にならない値がある場合
        """
        message = self.dynamics.broken(state, found, self.step)
        if message is not None:
            raise FormulaError(message)
        self.state = {name: value.detach() for name, value in state.items()}
        self.observation = found["observation"].detach()

    def advance(self, actions: torch.Tensor) -> dict:
        """
        全てのエピソードを 1 歩進める関数

        Parameters
        ----------
        actions: torch.Tensor
            エピソードごとの行動

        Returns
        ----------
        found: dict
            reward, success, failure, violation (書いた式だけ) と, observation
        """
        drawn = pull(self.dynamics.moving, self.source, self.count)
        state, found = self.dynamics.advance_many(
            self.state, actions, self.step, drawn
        )
        self.step += 1
        self.keep_found(state, found)
        found = {name: value.detach() for name, value in found.items()}

        return found

    def keep(self, rest: torch.Tensor) -> None:
        """
        終わったエピソードを外す関数

        Parameters
        ----------
        rest: torch.Tensor
            残すエピソードなら True の並び

        Returns
        ----------
        None
        """
        self.state = {name: value[rest] for name, value in self.state.items()}
        self.observation = self.observation[rest]
        if isinstance(self.source, list):
            self.source = [rng for rng, stays in zip(self.source,
                                                     rest.tolist()) if stays]
        self.count = int(rest.sum())


def valued(label: str, function: Callable, *inputs: Any) -> Any:
    """
    式を計算し, エラーの文に, どの式かを添える関数 (途中の量で起きたエラー
    は, その行の名前が付いているのでそのまま)

    Parameters
    ----------
    label: str
        式の画面での名前
    function: Callable
        計算する関数
    *inputs: Any
        渡す値

    Returns
    ----------
    value: Any
        計算した値

    Raises
    ----------
    FormulaError
        計算できない場合
    """
    try:
        value = function(*inputs)
    except RowError:
        raise
    except FormulaError as error:
        raise FormulaError(f"{label}: {error}") from error

    return value


def last_advice(name: str) -> str:
    """
    繰り返しの最後の値の書き方を伝える文を返す関数

    Parameters
    ----------
    name: str
        繰り返しの状態の名前

    Returns
    ----------
    advice: str
        画面に出す文
    """
    advice = (
        f"{name} は、始めの値と、繰り返しの 1 回ごとの値を並べたものです。"
        f"最後の値は {name}[-1] と書いてください。"
    )

    return advice


def stacked(rows: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    """
    1 つずつ計算した結果を, 先頭の軸がエピソードの値にまとめる関数

    Parameters
    ----------
    rows: list[tuple[dict, dict]]
        エピソードごとの結果

    Returns
    ----------
    state: dict
        まとめた状態
    found: dict
        まとめた観測など
    """
    state, found = (
        {name: torch.stack([row[place][name] for row in rows])
         for name in rows[0][place]}
        for place in range(2)
    )

    return state, found


def pull(
    plan: list[tuple],
    source: Union[np.random.Generator, list[np.random.Generator]],
    count: Optional[int] = None
) -> list[torch.Tensor]:
    """
    式が使う乱数を, 使う順に先に引く関数

    環境の乱数 (Gymnasium の np_random) から引くので, 学習の再開で乱数を戻せる

    Parameters
    ----------
    plan: list[tuple]
        引く乱数の種類, 整数の上限, 形, 型
    source: Union[np.random.Generator, list[np.random.Generator]]
        乱数の元. 並びなら, エピソードごとに 1 つ
    count: Optional[int] = None
        エピソードの数 (None なら 1 つ分で, エピソードの軸を付けない)

    Returns
    ----------
    values: list[torch.Tensor]
        引いた値
    """
    # エピソードごとの乱数では, 1 つずつ進めたときと同じ順に引く
    if isinstance(source, list):
        rows = [pull(plan, rng) for rng in source]
        values = [torch.stack(items) for items in zip(*rows)]
        return values
    values = []
    for name, limit, shape, kind in plan:
        shape = shape if count is None else (count, *shape)
        if name == "randint":
            value = source.integers(limit, size=shape)
        else:
            draw = source.random if name == "uniform" else (
                source.standard_normal
            )
            value = draw((*shape, 2) if kind.is_complex else shape,
                         dtype=np.float32)
        if kind.is_complex:
            # 正規分布は, 大きさの 2 乗の平均が 1 になるように分ける
            size = math.sqrt(2) if name == "normal" else 1
            value = (value[..., 0] + 1j * value[..., 1]) / size
        values.append(torch.as_tensor(np.asarray(value)).to(kind))

    return values
