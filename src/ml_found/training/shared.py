from typing import Any, Optional

import torch
from torch import nn

from ml_found.training.callbacks import copy_state_dict
from ml_found.training.finetune import frozen_parameters, weight_record


def is_plain(value: Any) -> bool:
    """
    値の並びをそのまま読めるテンソルかを判定する関数

    Parameters
    ----------
    value: Any
        state_dict の値

    Returns
    ----------
    plain: bool
        疎なテンソル, 量子化したテンソル, 独自の型なら False
    """
    plain = (
        type(value) is torch.Tensor and value.layout == torch.strided
        and not value.is_quantized
    )

    return plain


def same_weight(left: torch.Tensor, right: torch.Tensor) -> bool:
    """
    2 つの重みの形, 型, 値が同じかを判定する関数

    値の並びをそのまま読めない重みは, 比べずに違うとみなす

    Parameters
    ----------
    left: torch.Tensor
        重み
    right: torch.Tensor
        比べる重み

    Returns
    ----------
    same: bool
        全て同じなら True (NaN を含む場合は False)
    """
    # 形か型が違うと値を比べられないので先に確認し, デバイスは right に統一
    same = (
        is_plain(left) and is_plain(right)
        and left.shape == right.shape and left.dtype == right.dtype
        and torch.equal(left.to(right.device), right)
    )

    return same


class SharedWeights:
    def __init__(self):
        """
        学習の途中の重みを, 学習で変わるものだけ複製して持つクラス

        学習しない重みはモデルの重みをそのまま指す. その重みが変わる場合は
        次の 2 つで扱う

        - 途中で学習する設定に変えた場合は release_trainable で複製する
        - step などで書き換えた場合は changed で気付く

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 複製せずに済ませられる重みごとの, パラメータと中身の記録
        self.model: Optional[nn.Module] = None
        self.parameters: dict[str, nn.Parameter] = {}
        self.records: dict[str, dict] = {}

        # 持っている重みと, モデルの重みを指すキーごとの名前と記録
        self.held: dict[str, dict] = {}
        self.shared: dict[str, dict[str, tuple[str, dict]]] = {}

    def start(self, model: nn.Module, enabled: bool = True) -> None:
        """
        今のモデルの学習しない重みを, 複製せずに済ませる対象にする関数

        モデルの重みを読み込んだ後で呼ぶ

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        enabled: bool = True
            False の場合は対象を無しにして, 全ての重みを複製する

        Returns
        ----------
        None
        """
        # 対象の名前だけを集め, 記録は前の学習のものを使わずに計算し直す
        self.model = model
        self.records = {}
        frozen = frozen_parameters(model) if enabled else {}
        self.parameters = {
            name: parameter for name, parameter
            in model.named_parameters(remove_duplicate=False)
            if name in frozen
        }

    def hold(
        self, slot: str, weights: dict, prefix: str = ""
    ) -> dict:
        """
        重みを, 学習で書き換わらないように持つ関数

        Parameters
        ----------
        slot: str
            使い道の名前, 同じ名前で前に持っていた重みとは置き換え
        weights: dict
            持つ重み (state_dict), 別のモデルの重みも可
        prefix: str = ""
            重みの辞書のキーの前置き (EMA の module. など)

        Returns
        ----------
        held: dict
            weights と同じキーの辞書 (複製しない重みはモデルの重みを指す)
        """
        # 学習しない重みのうち, 学習を始めてから変わっていないものを選択
        current = {} if self.model is None else self.model.state_dict()
        live = {} if self.model is None else dict(
            self.model.named_parameters(remove_duplicate=False)
        )
        shared = {}
        for key, value in weights.items():
            name = key[len(prefix):]
            if (
                key.startswith(prefix) and self.is_steady(name, current, live)
                and same_weight(value, current[name])
            ):
                shared[key] = (name, self.records[name])

        # それ以外を複製し, 元と同じキーの順でまとめて保持
        copied = copy_state_dict({
            key: value for key, value in weights.items() if key not in shared
        })
        held = {
            key: current[shared[key][0]] if key in shared else copied[key]
            for key in weights
        }
        self.held[slot] = held
        self.shared[slot] = shared

        return held

    def is_steady(self, name: str, current: dict, live: dict) -> bool:
        """
        学習しない重みが, 学習を始めてから変わっていないかを判定する関数

        変わった重みは対象から外すので, 次からは常に複製する

        Parameters
        ----------
        name: str
            重みの名前
        current: dict
            今のモデルの state_dict
        live: dict
            今のモデルのパラメータ (名前ごと)

        Returns
        ----------
        steady: bool
            変わっていなければ True
        """
        if name not in self.parameters or name not in live:
            return False

        # 途中で学習する設定に変えた重みは複製する (見る先を今のものに更新)
        self.parameters[name] = live[name]
        if live[name].requires_grad:
            return False

        # 中身の記録が変わっていたら, 学習の途中で書き換わる重みとして除外
        value = current.get(name)
        steady = is_plain(value)
        if steady:
            record = weight_record(value)
            steady = self.records.setdefault(name, record) == record
        if not steady:
            del self.parameters[name]

        return steady

    def release_trainable(self) -> None:
        """
        途中で学習する設定に変えた重みを, 更新する前に複製する関数

        更新のたびに呼ぶので, 設定が変わっていなければ何もしない

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        names = {
            name for name, parameter in self.parameters.items()
            if parameter.requires_grad
        }
        if not names:
            return

        # まだ更新していないので, 今の値を持っていたときの値として複製
        # (書き換わっていた重みは残し, changed で気付けるようにする)
        for slot, shared in self.shared.items():
            self.replace(slot, {
                key: self.held[slot][key]
                for key, (name, record) in shared.items()
                if name in names
                and weight_record(self.held[slot][key]) == record
            })
        for name in names:
            del self.parameters[name]

    def changed(self, slot: str) -> list[str]:
        """
        持った後に値が書き換わった, 学習しない重みを探す関数

        Parameters
        ----------
        slot: str
            使い道の名前

        Returns
        ----------
        keys: list[str]
            持ったときと値が違う重みのキー
        """
        keys = [
            key for key, (_, record) in self.shared.get(slot, {}).items()
            if weight_record(self.held[slot][key]) != record
        ]

        return keys

    def replace(self, slot: str, values: dict) -> None:
        """
        モデルの重みを指しているキーを, 指定した値の複製に置き換える関数

        Parameters
        ----------
        slot: str
            使い道の名前
        values: dict
            キーごとの値

        Returns
        ----------
        None
        """
        self.held[slot].update(copy_state_dict(values))
        for key in values:
            del self.shared[slot][key]

    def drop(self, slot: str) -> None:
        """
        持っている重みを手放す関数

        Parameters
        ----------
        slot: str
            使い道の名前

        Returns
        ----------
        None
        """
        self.held.pop(slot, None)
        self.shared.pop(slot, None)
