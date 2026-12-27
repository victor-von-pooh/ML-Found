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

    値の並びをそのまま読めない重み (疎な重みや独自の型) は, 比べずに違うと
    みなす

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

        大きなモデルの一部だけを学習するときに, 学習しない重みまで cpu の
        メモリに複製しないようにする. 学習しない重みは, モデルの重みを
        そのまま指す. 学習しない重みは次の 2 つの場合に変わるので, 持って
        いる重みが今の値に置き換わらないように扱う

        - 途中で学習する設定に変えた場合は, 最初に更新する前に複製する
          (release_trainable)
        - 学習しない設定のまま step などで書き換えた場合は, 中身の sha256 が
          変わったことで気付く (changed)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # 複製せずに済ませられる重みの名前ごとの, パラメータと中身の記録
        # (記録は最初に使うときに計算)
        self.model: Optional[nn.Module] = None
        self.parameters: dict[str, nn.Parameter] = {}
        self.records: dict[str, dict] = {}

        # 持っている重みの辞書と, その中のモデルの重みを指すキーごとの名前と
        # 中身の記録 (使い道の名前ごと)
        self.held: dict[str, dict] = {}
        self.shared: dict[str, dict[str, tuple[str, dict]]] = {}

    def start(self, model: nn.Module, enabled: bool = True) -> None:
        """
        今のモデルの学習しない重みを, 複製せずに済ませる対象にする関数

        学習を始めるときに, モデルの重みを読み込んだ後で呼ぶ. 前の学習から
        持っている重みはそのまま残る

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
            持つ重み (state_dict). 学習するモデルと別のモデル (EMA など) の
            重みも可
        prefix: str = ""
            重みの辞書のキーの前置き (EMA の module. など)

        Returns
        ----------
        held: dict
            weights と同じキーの辞書. 変わらない重みはモデルの重みを指し,
            それ以外は cpu に複製したもの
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

        # 途中で学習する設定に変えた重みは複製する (前に持った重みの扱いは
        # release_trainable に任せるので, 対象には残す. パラメータを別のものに
        # 置き換えた場合もあるので, 見る先を今のものに更新)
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

        # まだ更新していないので, 今の値を持っていたときの値として複製.
        # 学習する前に step などで書き換えた重みは, 違う値になっているので
        # 複製せずに残し, changed で気付けるようにする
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
