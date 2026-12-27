# 式が名前を引く所. 渡した値, モデル, 途中の量, 繰り返しを 1 つの名前の表で
# 扱う. 途中の量は使うときに 1 回だけ計算し, at と繰り返しで値を替えたとき
# は, 替えた名前に依る量だけを計算し直す
import math
from typing import Any, Iterable, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.book import STEP, Book, Loop
from ml_found.formula import (
    check_count, check_order, compute, shape_text, tensor_of
)
from ml_found.formula_syntax import FormulaError, normal_name


class Outputs(tuple):
    # モデルの 2 つ以上の出力 (番号でも, モデルが付けた名前でも選べる)
    names: tuple

    def __new__(
        cls, values: Iterable[Any], names: Iterable[str] = ()
    ) -> "Outputs":
        """
        出力を並べた組を作る関数

        Parameters
        ----------
        values: Iterable[Any]
            出力
        names: Iterable[str] = ()
            モデルが付けた出力の名前

        Returns
        ----------
        outputs: Outputs
            組
        """
        outputs = super().__new__(cls, values)
        outputs.names = tuple(names)

        return outputs


class Scope:
    def __init__(
        self, values: Mapping[str, Any], book: Optional[Book] = None,
        networks: Optional[Mapping[str, nn.Module]] = None,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        parent: Optional["Scope"] = None, changed: Iterable[str] = ()
    ):
        # 途中の量などの定義と, 名前ごとのモデルを保存
        self.book = Book() if book is None else book
        self.networks = dict(networks or {})

        # 乱数生成器 (None なら学習の乱数) と, 作る値を置くデバイスを保存
        self.generator = generator
        self.device = device_of(values.values()) if device is None else device

        # 渡した値 (座標, 変数, データ, 決まっている値) を保存
        # (名前の字は, 式を読んだときと同じ形にそろえる)
        self.values = {}
        for name, value in values.items():
            name = normal_name(name)
            self.values[name] = self.marked(name, value)

        # 値を替える前の Scope と, 替えた名前を保存
        self.parent = parent
        self.changed = frozenset(changed)

        # 計算した途中の量の入れ物と, 計算できないときに添える案内 (at が点の
        # 数を替えたときだけ) を用意
        self.kept: dict = {}
        self.note = ""

        # 途中の量を計算したときに, 勾配を計算する状態だったかを保存
        self.tracked: dict = {}

    def marked(self, name: str, value: Any) -> Any:
        """
        d で微分する名前の値を, 微分できるようにする関数

        Parameters
        ----------
        name: str
            名前
        value: Any
            値

        Returns
        ----------
        value: Any
            勾配を求められる値 (微分しない名前なら元の値)
        """
        if name in self.book.slopes and isinstance(value, torch.Tensor) and (
            value.is_floating_point() and not value.requires_grad
        ):
            value = value.detach().requires_grad_()

        return value

    def __getitem__(self, name: str) -> Any:
        """
        名前の値を返す関数 (途中の量は, 初めて使うときに計算)

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        value: Any
            値

        Raises
        ----------
        FormulaError
            無い名前の場合
        """
        if name in self.values:
            return self.values[name]
        if name not in self.book:
            if name == "pi":
                return math.pi
            known = "、".join([
                *self.values, *self.book.models, *self.book.outputs,
                *self.book.rows, *self.book.owners
            ])
            raise FormulaError(
                f"{name} という名前がありません。使える名前: {known}。"
            )

        # 替えた名前に依らない量は, 替える前の値をそのまま使う
        if self.parent is not None and not (
            self.book.reach(name, self.changed) & self.changed
        ):
            return self.parent[name]
        # 勾配を計算しない状態で求めた値は, 微分できないので使い回さない
        tracked = torch.is_grad_enabled()
        if name not in self.kept or (tracked and not self.tracked[name]):
            self.book.reach(name)
            self.tracked[name] = tracked
            if name in self.book.owners:
                states = self.repeated(self.book.owners[name])
                self.kept.update(states)
                self.tracked.update(dict.fromkeys(states, tracked))
            elif name in self.book.rows:
                self.kept[name] = self.marked(
                    name, compute(self.book.rows[name], self)
                )
            elif name in self.book.outputs:
                self.kept[name] = self.named(name)
            else:
                self.kept[name] = self.output(name)

        return self.kept[name]

    def output(self, name: str) -> Any:
        """
        括弧なしで書いたモデルの出力を計算する関数

        Parameters
        ----------
        name: str
            モデルの名前

        Returns
        ----------
        value: Any
            決めた入力を渡した出力

        Raises
        ----------
        FormulaError
            渡す値を決めていないモデルの場合
        """
        inputs = self.book.models[name]
        if not inputs:
            raise FormulaError(
                f"{name} はモデルです。{name}(…) のように、渡す値を括弧の中に"
                "書いてください。"
            )
        value = self.called(name, [self[item] for item in inputs])

        return value

    def named(self, name: str) -> Any:
        """
        名前を付けたモデルの出力を取り出す関数

        Parameters
        ----------
        name: str
            出力の名前

        Returns
        ----------
        value: Any
            出力

        Raises
        ----------
        FormulaError
            モデルにその出力が無い場合
        """
        model = self.book.outputs[name]
        order = [output for output, owner in self.book.outputs.items()
                 if owner == model].index(name)
        value = self[model]
        if isinstance(value, Outputs) and value.names:
            if name not in value.names:
                raise FormulaError(
                    f"モデル {model} に {name} という出力がありません。使える"
                    f"名前: {'、'.join(value.names)}。"
                )
            order = value.names.index(name)
        elif not isinstance(value, Outputs):
            value = (value,)
        if order >= len(value):
            raise FormulaError(
                f"モデル {model} の出力は {len(value)} つなので、{name} に"
                "当たるものがありません。"
            )

        return value[order]

    def called(self, name: str, inputs: list) -> Any:
        """
        モデルに値を渡して計算する関数

        Parameters
        ----------
        name: str
            モデルの名前
        inputs: list
            渡す値 (数は, ほかの値と同じ件数に広げる)

        Returns
        ----------
        value: Any
            出力 (2 つ以上なら, 添字で選べる組)

        Raises
        ----------
        FormulaError
            モデルが無いか, 渡す値の数が合わない場合
        """
        if name not in self.networks:
            raise FormulaError(f"{name} というモデルが渡されていません。")
        network = self.networks[name]
        sample = next((item for item in inputs
                       if isinstance(item, torch.Tensor) and item.ndim), None)
        inputs = [
            spread(item, sample) if sample is not None and (
                not isinstance(item, torch.Tensor) or not item.ndim
            ) else tensor_of(item)
            if not isinstance(item, torch.Tensor) else item
            for item in inputs
        ]

        # ML-ModelControl のモデルは, 定義の入力の名前で受け取る
        names = getattr(network, "input_names", None)
        if isinstance(names, (Mapping, list, tuple)):
            names = list(names)
            if len(names) != len(inputs):
                raise FormulaError(
                    f"モデル {name} に渡す値の数が合いません ({len(inputs)} "
                    f"つ)。{len(names)} つ ({'、'.join(names)}) にしてください。"
                )
            value = network(**dict(zip(names, inputs)))
        else:
            value = network(*inputs)
        if isinstance(value, Mapping):
            value = Outputs(value.values(), value)
        elif isinstance(value, (tuple, list)):
            value = Outputs(value)
        if isinstance(value, Outputs) and len(value) == 1:
            value = value[0]

        return value

    def draw(self, name: str, inputs: list) -> torch.Tensor:
        """
        乱数を引く関数

        どの機器でも同じ値になるように, CPU で引いてから移す

        Parameters
        ----------
        name: str
            normal, uniform, randint, noise, pick のどれか
        inputs: list
            noise なら形をまねる値, pick なら logits, ほかは並べる数 (randint
            は始めに上限)

        Returns
        ----------
        value: torch.Tensor
            引いた値

        Raises
        ----------
        FormulaError
            並べる数が正の整数でないか, 多すぎる場合と, pick の logits から
            確率を計算できない場合
        """
        if name == "pick":
            return self.picked(tensor_of(inputs[0]))
        if name == "noise":
            like = tensor_of(inputs[0])
            value = torch.randn(like.shape, generator=self.generator,
                                dtype=like.dtype).to(like.device)
            return value
        sizes = [
            int(item) if isinstance(item, (int, float)) and (
                float(item).is_integer() and item > 0
            ) else None for item in inputs
        ]
        if None in sizes:
            raise FormulaError(
                f"{name} の括弧の中には、正の整数を書いてください。例: "
                f"{name}(256, 2)。"
            )
        # randint の 1 つ目は値の上限なので, 作る数に数えない
        check_count(name, *sizes[name == "randint":])
        if name == "randint":
            value = torch.randint(sizes[0], sizes[1:] or [1],
                                  generator=self.generator)
        elif name == "normal":
            value = torch.randn(sizes, generator=self.generator)
        else:
            value = torch.rand(sizes, generator=self.generator)
        value = value.to(self.device)

        return value

    def picked(self, logits: torch.Tensor) -> torch.Tensor:
        """
        最後の軸の確率に従って, 番号を 1 つずつ引く関数

        Parameters
        ----------
        logits: torch.Tensor
            softmax に通す前の値 (確率の log でもよい)

        Returns
        ----------
        value: torch.Tensor
            引いた番号 (最後の軸を除いた形の整数. 勾配は流れない)

        Raises
        ----------
        FormulaError
            軸が無いか, 複素数か, NaN か無限大がある場合
        """
        check_order(logits)
        if not logits.ndim:
            raise FormulaError(
                "pick には、最後の軸が選ぶ番号の値を渡してください。"
            )
        chances = logits.detach().cpu().double().softmax(-1)
        if not bool(chances.isfinite().all()):
            raise FormulaError(
                "pick に渡した値に NaN か無限大があり、確率を計算できません。"
            )
        value = torch.multinomial(
            chances.reshape(-1, chances.shape[-1]), 1,
            generator=self.generator
        )
        value = value.reshape(logits.shape[:-1]).to(logits.device)

        return value

    def moved(self, places: Mapping[str, Any]) -> "Scope":
        """
        座標などの値を替えた, 新しい Scope を返す関数

        Parameters
        ----------
        places: Mapping[str, Any]
            名前から, 替える値

        Returns
        ----------
        scope: Scope
            替えた名前に依る量を計算し直す Scope

        Raises
        ----------
        FormulaError
            モデルの名前の場合
        """
        changed = {}
        for name, value in places.items():
            if name in self.book.models:
                raise FormulaError(
                    f"at でモデル {name} は替えられません。渡す値を替えるときは"
                    f" {name}(…) と書いてください。"
                )
            old = self[name]
            if isinstance(old, torch.Tensor):
                value = placed(name, value, old)
                if not value.requires_grad:
                    value.requires_grad_(old.requires_grad)
            changed[name] = value

        # ほかの値から計算した場所を渡したときは, 動かす値を全てつなぎ直す.
        # at(d(u, x), t=x) が, t を通さない x だけの微分になるように
        if any(isinstance(value, torch.Tensor) and value.grad_fn is not None
               for value in changed.values()):
            for name, value in {**self.kept, **self.values}.items():
                moving = isinstance(value, torch.Tensor) and (
                    value.requires_grad
                    and (name in self.values or name in self.book.slopes)
                )
                if moving and name not in changed:
                    changed[name] = value.clone()
        scope = self.child(changed)
        if any(isinstance(changed[name], torch.Tensor) and changed[name].ndim
               and len(changed[name]) != len(self[name]) for name in places):
            scope.note = (
                "at で点の並びを渡すときは、他の座標にも同じ数の点を渡して"
                "ください。"
            )

        return scope

    def child(self, changed: Mapping[str, Any]) -> "Scope":
        """
        一部の値だけを替えた Scope を作る関数

        Parameters
        ----------
        changed: Mapping[str, Any]
            替える名前と値

        Returns
        ----------
        scope: Scope
            残りの値は今の Scope から引くもの
        """
        scope = Scope(
            {**self.values, **changed}, self.book, self.networks,
            self.generator, self.device, self, changed
        )

        return scope

    def repeated(self, loop: Loop) -> dict:
        """
        繰り返しを決めた回数だけ進め, 全ての時刻の状態を並べる関数

        Parameters
        ----------
        loop: Loop
            繰り返し

        Returns
        ----------
        history: dict
            状態の名前から (回数 + 1, …) の値

        Raises
        ----------
        FormulaError
            状態の形が途中で変わる場合
        """
        # 数だけの式の値は CPU にできるので, 計算する機器に統一
        current = {name: tensor_of(compute(tree, self)).to(self.device)
                   for name, tree in loop.starts.items()}
        history = {name: [value] for name, value in current.items()}
        for index in range(loop.steps):
            inner = self.child({**current, STEP: index})
            following = {
                name: tensor_of(compute(tree, inner)).to(self.device)
                for name, tree in loop.nexts.items()
            }
            for name, value in following.items():
                before = history[name][-1]
                # 1 つの数で始めた状態は, 1 回進めた後の形に広げる
                if index == 0 and before.numel() == 1:
                    history[name][0] = before.reshape(
                        (1,) * value.ndim
                    ).expand_as(value)
                elif value.shape != before.shape:
                    raise FormulaError(
                        f"繰り返しの {name} の形が、進める前と後で変わります "
                        f"({shape_text(before)} から {shape_text(value)})。"
                    )
                history[name].append(value)
            current = following
        stacked = {}
        for name, values in history.items():
            kind = values[-1].dtype
            stacked[name] = self.marked(
                name, torch.stack([value.to(kind) for value in values])
            )

        return stacked


def device_of(values: Iterable[Any]) -> torch.device:
    """
    値があるデバイスを返す関数

    Parameters
    ----------
    values: Iterable[Any]
        値

    Returns
    ----------
    device: torch.device
        GPU の値があればそのデバイス, 無ければ CPU
    """
    devices = [value.device for value in values
               if isinstance(value, torch.Tensor)
               and value.device.type != "cpu"]
    device = devices[0] if devices else torch.device("cpu")

    return device


def spread(value: Any, sample: torch.Tensor) -> torch.Tensor:
    """
    1 つの数を, ほかの入力と同じ件数の列に広げる関数

    Parameters
    ----------
    value: Any
        数か, 軸の無い tensor
    sample: torch.Tensor
        ほかの入力

    Returns
    ----------
    column: torch.Tensor
        (件数, 1) の値 (件数の前に軸があれば, その軸も同じにする)
    """
    kind = sample.dtype if sample.is_floating_point() else (
        torch.get_default_dtype()
    )
    column = torch.as_tensor(value, device=sample.device)
    if not column.is_complex():
        column = column.to(kind)
    column = column.expand(*sample.shape[:-1], 1) if sample.ndim > 1 else (
        column.expand(sample.shape)
    )

    return column


def placed(name: str, value: Any, old: torch.Tensor) -> torch.Tensor:
    """
    at で渡した値を, 座標の形にする関数

    Parameters
    ----------
    name: str
        座標の名前
    value: Any
        渡した値. 1 つの数か 1 点の位置なら, 全ての点に使う. 点の並びなら,
        元の座標と点の数が違ってもよい (観測した場所での値を求めるため)
    old: torch.Tensor
        元の座標

    Returns
    ----------
    place: torch.Tensor
        座標の新しい値

    Raises
    ----------
    FormulaError
        形が合わない場合と, 実数の座標に複素数を渡した場合
    """
    given = tensor_of(value)
    if given.is_complex() and not old.is_complex():
        raise FormulaError(f"at の {name}= には実数を渡してください。")
    place = torch.as_tensor(value, dtype=old.dtype, device=old.device)
    row = old.shape[1:]
    if place.numel() == 1:
        place = place.reshape((1,) * old.ndim).expand_as(old)
    elif place.shape in (row, (1, *row)):
        place = place.reshape(1, *row).expand_as(old)
    elif place.ndim != old.ndim or place.shape[1:] != row:
        wanted = " × ".join(["点の数", *map(str, row)])
        raise FormulaError(
            f"at の {name}= に渡した値の形 ({shape_text(place)}) が合いません。"
            f"1 つの数か、{wanted} の形の値を渡してください。"
        )
    place = place.clone()

    return place
