# 学習の前に, 学習済みのモデルを加工する部分. 少しの重みだけを足す LoRA を付け,
# 途中の計算の結果を捨ててメモリを減らし, 加工する前のモデルとしても呼べるよう
# にする. 学習の後には, 足した重みを元の重みに足し込んだモデルを作る
import contextlib
import copy
import inspect
import re
from typing import Any, Iterator, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.streams import generator_of
from ml_found.utils.requirements import require
from ml_modelcontrol.formula.scope import HALVES
from ml_modelcontrol.formula.syntax import FormulaError

# lora に書ける項目
LORA_KEYS = ("rank", "alpha", "dropout", "targets")

# 途中の結果を計算し直す設定の, transformers での名前 (新しい順)
RECOMPUTES = ("activation_checkpointing", "gradient_checkpointing")


class WithoutLora:
    # 同じモデルを, LoRA を切って (調整の前のモデルとして) 呼ぶもの. 重みは
    # 1 つしか持たない
    def __init__(self, network: nn.Module):
        # LoRA を付けたモデルを保存
        self.network = network

    @property
    def input_names(self) -> Any:
        """
        モデルが受け取る値の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: Any
            名前 (決めていないモデルなら None)
        """
        names = getattr(self.network, "input_names", None)

        return names

    def __call__(self, *values: Any, **named: Any) -> Any:
        """
        LoRA を切って計算する関数

        勾配は計算しない. 途中の結果を捨てて計算し直す設定では, 計算し直すのが
        LoRA を戻した後になり, 違う値の勾配になるため

        Parameters
        ----------
        values: Any
            並べて渡す値
        named: Any
            名前を付けて渡す値

        Returns
        ----------
        outputs: Any
            LoRA を付ける前のモデルの出力 (dropout も切る)
        """
        with torch.no_grad(), quiet(self.network), lora_off(self.network):
            outputs = self.network(*values, **named)

        return outputs


@contextlib.contextmanager
def quiet(network: nn.Module) -> Iterator[None]:
    """
    中にいる間だけ, モデルを評価の状態 (dropout を切るなど) にする関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    context: Iterator[None]
        出るときに, 層ごとの元の状態に戻す範囲
    """
    modes = [(module, module.training) for module in network.modules()]
    network.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


@contextlib.contextmanager
def lora_off(network: nn.Module) -> Iterator[None]:
    """
    中にいる間だけ, モデルの LoRA を切る関数

    Parameters
    ----------
    network: nn.Module
        LoRA を付けたモデル

    Returns
    ----------
    context: Iterator[None]
        出るときに, LoRA と学習する重みの印を元に戻す範囲
    """
    layers = [layer for layer in lora_layers(network)
              if not layer.disable_adapters]

    # 切り替えると peft が学習する重みの印も変えるので, 元の印を覚える
    flags = [(param, param.requires_grad) for layer in layers
             for param in layer.parameters()]
    for layer in layers:
        layer.enable_adapters(False)
    try:
        yield
    finally:
        for layer in layers:
            layer.enable_adapters(True)
        for param, flag in flags:
            param.requires_grad_(flag)


def lora_layers(network: nn.Module) -> list:
    """
    LoRA を付けた層を集める関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    layers: list
        LoRA を付けた層
    """
    require("peft")
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = [module for module in network.modules()
              if isinstance(module, BaseTunerLayer)]

    return layers


def lora_given(item: Optional[Mapping]) -> bool:
    """
    models の行に, LoRA を付けると書いてあるかを返す関数

    Parameters
    ----------
    item: Optional[Mapping]
        models の 1 つの行

    Returns
    ----------
    given: bool
        付けるなら True (YAML の off は False として読まれる)
    """
    value = (item or {}).get("lora")
    given = value is not None and not turned_off(value)

    return given


def turned_off(value: Any) -> bool:
    """
    LoRA を付けないと書いた値かを返す関数

    Parameters
    ----------
    value: Any
        lora に書いた値

    Returns
    ----------
    off: bool
        off なら True (Python では 0 も False と等しいので, 型も見る)
    """
    off = value is False or value == "off"

    return off


def lora_of(item: Optional[Mapping]) -> Optional[dict]:
    """
    models の行から, 付ける LoRA の設定を読む関数

    Parameters
    ----------
    item: Optional[Mapping]
        models の 1 つの行

    Returns
    ----------
    settings: Optional[dict]
        rank, alpha, dropout, targets (LoRA を付けない行なら None)
    """
    if not lora_given(item):
        return None
    given = item["lora"]
    given = dict(given) if isinstance(given, Mapping) else {"rank": given}
    settings = {
        "rank": given["rank"],
        "alpha": given.get("alpha") or 2 * given["rank"],
        "dropout": given.get("dropout") or 0.0,
        "targets": given.get("targets")
    }

    return settings


def add_lora(
    name: str, network: nn.Module, settings: Mapping, seed: int
) -> None:
    """
    モデルの層に LoRA を付け, 足した重みだけを学習する状態にする関数

    Parameters
    ----------
    name: str
        モデルの名前 (エラーの文に使う)
    network: nn.Module
        LoRA を付けるモデル (このモデル自身を書き換える)
    settings: Mapping
        lora_of の結果
    seed: int
        足す重みの始めの値を引く種

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        すでに LoRA が付いているか, 付ける層が無い場合
    """
    if lora_layers(network):
        raise FormulaError(
            f"モデル {name} には、すでに LoRA が付いています。付いている LoRA の"
            "続きを学習するときは、models の行から lora を消してください。"
        )
    from peft import LoraConfig, inject_adapter_in_model

    targets, turned = settings["targets"], False
    if targets is None:
        targets, turned = linear_layers(network)
        if not targets:
            raise FormulaError(
                f"モデル {name} に、LoRA を付けられる全結合の層がありません。"
                "lora の targets に、付ける層の名前を並べてください。"
            )
    config = LoraConfig(
        r=settings["rank"], lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"], fan_in_fan_out=turned,
        target_modules=targets if isinstance(targets, str) else list(targets)
    )

    # 足す重みの始めの値をモデルの名前と種だけで決め, 学習の乱数は進めない
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(
            generator_of(f"lora {name}", seed).initial_seed()
        )
        try:
            inject_adapter_in_model(config, network)
        except ValueError as error:
            raise FormulaError(
                f"モデル {name} に LoRA を付けられません。lora の targets "
                f"({'、'.join(settings['targets'] or [])}) が、モデルにある層の"
                "名前か、その末尾と合っているかを確認してください。"
            ) from error

    # 半精度のモデルに付けた LoRA は半精度で作られるので, 足した重みだけを
    # float32 に直す
    for layer in lora_layers(network):
        for param in layer.parameters():
            if param.requires_grad and param.dtype in HALVES:
                param.data = param.data.float()


def linear_layers(network: nn.Module) -> tuple[str, bool]:
    """
    LoRA を付ける全結合の層を選ぶ関数

    語彙ごとの点を出す最後の層は除く. 語彙の数だけ重みがあって大きく, 入力の
    埋め込みと同じ重みを使うモデルでは, 埋め込みまで変わってしまうため

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    pattern: str
        選んだ層の名前だけに合う正規表現 (無ければ空)
    turned: bool
        重みの縦と横が逆の層 (GPT-2 の Conv1D) だけか
    """
    heads = {
        id(module.get_output_embeddings()) for module in network.modules()
        if callable(getattr(module, "get_output_embeddings", None))
    }

    # Attention の中で重みだけを直接使う層は, LoRA を付けても効かないので除く
    found = {
        name: type(module).__name__ == "Conv1D"
        for name, module in network.named_modules()
        if name and id(module) not in heads and (
            isinstance(module, nn.Linear)
            or type(module).__name__ == "Conv1D"
        ) and not isinstance(
            module, nn.modules.linear.NonDynamicallyQuantizableLinear
        )
    }
    pattern = "|".join(map(re.escape, found))
    turned = bool(found) and all(found.values())

    return pattern, turned


def remove_lora(network: nn.Module) -> None:
    """
    付けた LoRA を外し, 元の層に戻す関数

    Parameters
    ----------
    network: nn.Module
        LoRA を付けたモデル (このモデル自身を書き換える)

    Returns
    ----------
    None
    """
    layers = {id(layer) for layer in lora_layers(network)}
    names = [name for name, module in network.named_modules()
             if id(module) in layers]
    for name in names:
        parent, _, child = name.rpartition(".")
        setattr(network.get_submodule(parent), child,
                network.get_submodule(name).get_base_layer())
    if hasattr(network, "peft_config"):
        del network.peft_config


def untuned(before: WithoutLora) -> nn.Module:
    """
    LoRA を切って呼ぶモデルを, LoRA の無いモデルにした写しを作る関数

    元の重みは学習で変わらないので, 足した分を外せば調整の前のモデルになる

    Parameters
    ----------
    before: WithoutLora
        LoRA を切って呼ぶモデル

    Returns
    ----------
    network: nn.Module
        LoRA を付ける前と同じ層と重みを持つ写し
    """
    network = copy.deepcopy(before.network)
    remove_lora(network)

    return network


def merged_lora(name: str, network: nn.Module) -> nn.Module:
    """
    足した重みを元の層の重みに足し込んだ, LoRA の無いモデルを作る関数

    学習したモデルは書き換えない. 計算の順が変わるので, 出力には丸めの分の差が
    出る (float32 の 24 層のモデルで, 出力の大きさの 100 万分の 3 ほど)

    Parameters
    ----------
    name: str
        モデルの名前 (エラーの文に使う)
    network: nn.Module
        LoRA を付けて学習したモデル

    Returns
    ----------
    merged: nn.Module
        LoRA を付ける前と同じ層を持つ, 重みを足し込んだ写し

    Raises
    ----------
    FormulaError
        足し込めない種類の層があるか, 元の重みが半分の精度の場合 (足し込むと, 足
        した分が丸めで変わる)
    """
    if any(param.dtype in HALVES for layer in lora_layers(network)
           for param in layer.get_base_layer().parameters()):
        raise FormulaError(
            f"モデル {name} の重みは、半分の精度 (float16 か bfloat16) で配られて"
            "います。LoRA で学習した分を元の重みに足し込むと、丸めで値が変わるの"
            "で、新しいデータでは計算できません。"
        )
    merged = copy.deepcopy(network)
    for layer in lora_layers(merged):
        try:
            layer.merge(safe_merge=True)
        except (NotImplementedError, RuntimeError, TypeError,
                ValueError) as error:
            raise FormulaError(
                f"モデル {name} には、LoRA で学習した分を元の重みに足し込めない種"
                "類の層があるので、新しいデータでは計算できません。"
            ) from error
    remove_lora(merged)

    return merged


@contextlib.contextmanager
def restored(
    networks: Mapping[str, nn.Module], models: Mapping[str, Optional[Mapping]]
) -> Iterator[None]:
    """
    出るときに, lora を書いたモデルを入る前の状態に戻す関数

    Parameters
    ----------
    networks: Mapping[str, nn.Module]
        名前ごとのモデル
    models: Mapping[str, Optional[Mapping]]
        config の compose の models

    Returns
    ----------
    context: Iterator[None]
        中で付けた LoRA を, 出るときに外す範囲 (入る前から付いていたものは
        残す)
    """
    chosen = [networks[name] for name, item in models.items() if lora_of(item)]
    plain = [network for network in chosen if not lora_layers(network)]
    flags = [(param, param.requires_grad) for network in chosen
             for param in network.parameters()]
    try:
        yield
    finally:
        for network in plain:
            remove_lora(network)
        for param, flag in flags:
            param.requires_grad_(flag)


def save_memory(name: str, network: nn.Module) -> None:
    """
    途中の計算の結果を捨てて計算し直し, 学習に使うメモリを減らす関数

    Parameters
    ----------
    name: str
        モデルの名前 (エラーの文に使う)
    network: nn.Module
        モデル (transformers のモデルを中に持つものでもよい)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        計算し直す仕組みが無いモデルの場合
    """
    # 1 つ目に見つかるのが一番外側で, 中の層もまとめて切り替わる
    found = next(
        ((module, key) for module in network.modules() for key in RECOMPUTES
         if callable(getattr(module, f"{key}_enable", None))), None
    )
    try:
        if found is None:
            raise ValueError
        module, key = found
        getattr(module, f"{key}_enable")(
            **{f"{key}_kwargs": {"use_reentrant": False}}
        )
    except ValueError as error:
        raise FormulaError(
            f"モデル {name} は、gradient checkpointing に対応していません。"
            "models の行から checkpointing を消してください。"
        ) from error

    # 生成のために前の計算を残す設定とは, 一緒に使えない
    if getattr(getattr(module, "config", None), "use_cache", False):
        module.config.use_cache = False


def length_limit(network: nn.Module) -> Optional[int]:
    """
    学習済みのモデルが受け取れる, 列の長さの上限を返す関数

    Parameters
    ----------
    network: nn.Module
        モデル (transformers のモデル 1 つだけを中に持つものでもよい)

    Returns
    ----------
    limit: Optional[int]
        位置の数の上限. 書いていないモデルと, 相対の位置を使うので上限の無い
        モデル (T5 など) では None
    """
    # ほかの部品も持つモデルでは, どの部品に渡る列かが分からないので調べない
    while getattr(network, "config", None) is None:
        parts = list(network.children())
        if len(parts) != 1:
            return None
        network = parts[0]
    config = network.config

    # 画像なども受け取るモデルでは, 文を読む部分の設定
    if callable(getattr(config, "get_text_config", None)):
        config = config.get_text_config()
    if getattr(config, "relative_attention_num_buckets", None):
        return None
    limits = [getattr(config, key, None)
              for key in ("max_position_embeddings", "n_positions")]
    limit = next((value for value in limits
                  if type(value) is int and value > 0), None)

    return limit


def misplaced_mask(network: nn.Module) -> Optional[str]:
    """
    値を並べて渡すと, 見てよい位置の印が別の引数に入るモデルかを調べる関数

    Parameters
    ----------
    network: nn.Module
        モデル

    Returns
    ----------
    second: Optional[str]
        印の代わりに 2 つ目に受け取る引数の名前 (GPT-2 の past_key_values な
        ど). 印を 2 つ目に受け取るモデルと, 印を受け取らないモデルでは None
    """
    names = list(inspect.signature(network.forward).parameters)
    second = names[1] if "attention_mask" in names[2:] else None

    return second


def tuning_errors(models: Mapping[str, Optional[Mapping]]) -> list[str]:
    """
    LoRA と, 加工する前のモデルとして呼ぶ行の, 書き方の間違いを返す関数

    Parameters
    ----------
    models: Mapping[str, Optional[Mapping]]
        config の compose の models

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in models.items():
        item = item or {}
        errors.extend(lora_errors(name, item.get("lora")))
        if type(item.get("checkpointing", False)) is not bool:
            errors.append(
                f"モデル {name} の checkpointing には、true か false を書いて"
                "ください。"
            )
        leader = models.get(item.get("follows")) or {}
        if lora_given(leader):
            errors.append(
                f"モデル {name} が追いかける {item['follows']} には、lora を"
                "書けません。追いかけるモデルは、全ての重みの形が同じでないと"
                "いけないためです。"
            )
        clash = [key for key in ("frozen", "follows") if item.get(key)]
        owner = item.get("of")
        if owner is None:
            if clash and lora_given(item):
                errors.append(
                    f"モデル {name} には、{clash[0]} と lora を一緒に書けませ"
                    "ん。どちらかを消してください。"
                )
            continue
        extra = [*clash, *(key for key in ("rate", "checkpointing")
                           if item.get(key))]
        if owner == name or owner not in models or (
            (models[owner] or {}).get("of") is not None
        ):
            tuned = [key for key, value in models.items()
                     if key != name and lora_given(value)]
            reason = "自分の名前です" if owner == name else (
                "LoRA を切って呼ぶ行です" if owner in models
                else "models にありません"
            )
            errors.append(
                f"モデル {name} の of に書いた {owner} は、{reason}。LoRA を付け"
                "て学習するモデルの名前を書いてください"
                + (f" (使える名前: {'、'.join(tuned)})。" if tuned else "。")
            )
        elif not turned_off(item.get("lora")) or extra:
            errors.append(
                f"モデル {name} は、{owner} を調整の前の状態で呼ぶものです。"
                f"{{of: {owner}, lora: off}} と書いてください (ほかに書けるのは "
                "inputs と outputs です)。"
            )

    return errors


def lora_errors(name: str, given: Any) -> list[str]:
    """
    lora に書いた値の間違いを返す関数

    Parameters
    ----------
    name: str
        モデルの名前
    given: Any
        書いた値

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if given is None or turned_off(given):
        return []
    settings = given if isinstance(given, Mapping) else {"rank": given}
    unknown = [str(key) for key in settings if key not in LORA_KEYS]
    if unknown:
        return [f"モデル {name} の lora に {'、'.join(unknown)} という項目は"
                f"ありません。使えるもの: {'、'.join(LORA_KEYS)}。"]
    errors = []
    if type(settings.get("rank")) is not int or settings["rank"] < 1:
        errors.append(
            f"モデル {name} の lora には、足す行列の大きさ (rank) を 1 以上の"
            "整数で書いてください。例: lora: 8。付けないときは off です。"
        )
    alpha, dropout = settings.get("alpha"), settings.get("dropout")
    if alpha is not None and not (
        type(alpha) in (int, float) and alpha > 0
    ):
        errors.append(f"モデル {name} の lora の alpha には、正の数を書いて"
                      "ください。")
    if dropout is not None and not (
        type(dropout) in (int, float) and 0 <= dropout < 1
    ):
        errors.append(f"モデル {name} の lora の dropout には、0 以上 1 未満の"
                      "数を書いてください。")
    targets = settings.get("targets")
    if targets is not None and not (
        isinstance(targets, (list, tuple)) and targets
        and all(isinstance(target, str) for target in targets)
    ):
        errors.append(f"モデル {name} の lora の targets には、層の名前を並べて"
                      "ください。例: [q_proj, v_proj]。")

    return errors
