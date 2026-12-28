import copy
import math
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch import nn


def check_mode(mode: str) -> None:
    """
    指標の良し悪しの向きが正しいことを確かめる関数

    Parameters
    ----------
    mode: str
        小さい方が良い場合は min, 大きい方が良い場合は max

    Returns
    ----------
    None
    """
    # min と max 以外はエラー
    if mode not in ("min", "max"):
        raise ValueError(f"mode は min か max にしてください: {mode}")


def is_improved(
    value: float, best: Optional[float], mode: str, min_delta: float = 0.0
) -> bool:
    """
    指標がこれまでの最良値より改善したかどうかを判定する関数

    Parameters
    ----------
    value: float
        今回の指標の値
    best: Optional[float]
        これまでの最良値, まだ無い場合は None
    mode: str
        小さい方が良い場合は min, 大きい方が良い場合は max
    min_delta: float = 0.0
        これより小さい変化は改善とみなさない

    Returns
    ----------
    improved: bool
        改善したかどうか
    """
    # 最良値がまだ無い場合は改善と判断
    if best is None:
        improved = True
        return improved

    # 向きに応じて min_delta 以上良くなったかを判定
    if mode == "min":
        improved = value < best - min_delta
    else:
        improved = value > best + min_delta

    return improved


def is_improved_with_tiebreak(
    value: float, best: Optional[float], mode: str, min_delta: float,
    tiebreak: Optional[float], best_tiebreak: Optional[float],
    tiebreak_mode: str
) -> bool:
    """
    監視する指標と, 同じ値の場合に比べる指標で改善を判定する関数

    Parameters
    ----------
    value: float
        今回の監視する指標の値
    best: Optional[float]
        これまでの最良値, まだ無い場合は None
    mode: str
        監視する指標の良し悪しの向き
    min_delta: float
        これより小さい変化は改善とみなさない
    tiebreak: Optional[float]
        今回の同じ値の場合に比べる指標の値, 使わない場合は None
    best_tiebreak: Optional[float]
        最良値のときの同じ値の場合に比べる指標の値
    tiebreak_mode: str
        同じ値の場合に比べる指標の良し悪しの向き

    Returns
    ----------
    improved: bool
        監視する指標が改善したか, 同じ値で比べる指標が改善したかどうか
    """
    use_tiebreak = tiebreak is not None and best_tiebreak is not None

    # 同じ値の場合は比べる指標だけで判定
    # バッチごとの平均の丸め誤差で同じ値がずれることがあるので, 差が小さい値も同じ値に設定
    if use_tiebreak and best is not None and math.isclose(
        value, best, rel_tol=1e-6, abs_tol=1e-12
    ):
        improved = is_improved(tiebreak, best_tiebreak, tiebreak_mode)
        return improved

    # 監視する指標が min_delta 以上改善した場合
    if is_improved(value, best, mode, min_delta):
        improved = True
        return improved

    # 比べる指標を使わない場合は改善なし
    if not use_tiebreak:
        improved = False
        return improved

    # 最良値より悪くないが改善が min_delta 未満の場合は比べる指標で判定
    not_worse = value >= best if mode == "max" else value <= best
    improved = not_worse and is_improved(
        tiebreak, best_tiebreak, tiebreak_mode
    )

    return improved


def copy_state_dict(state_dict: dict) -> dict:
    """
    モデルの重みを学習で書き換わらないように複製する関数

    Parameters
    ----------
    state_dict: dict
        model.state_dict() で取得した重み

    Returns
    ----------
    copied: dict
        CPU 上に複製した重み
    """
    # state_dict().copy() は辞書だけの複製で中身のテンソルは学習で書き換わるので,
    # テンソルごと CPU 上に複製
    copied = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            copied[key] = value.detach().to("cpu", copy=True)
        else:
            copied[key] = copy.deepcopy(value)

    return copied


def save_checkpoint(state: dict, path: Path) -> None:
    """
    チェックポイントを保存する関数

    Parameters
    ----------
    state: dict
        保存する内容
    path: Path
        保存先のパス

    Returns
    ----------
    None
    """
    # 書き込み中に止まっても壊れたファイルが残らないように一時ファイルを経由
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def move_tensors(value: Any, device: torch.device) -> Any:
    """
    入れ子の辞書やリストの中のテンソルを, 移せるものだけデバイスに移す関数

    Parameters
    ----------
    value: Any
        テンソル, またはテンソルを含む辞書, リスト, タプル
    device: torch.device
        移す先のデバイス

    Returns
    ----------
    moved: Any
        移した結果, 移せないテンソル (mps の float64 など) は cpu のまま
    """
    if isinstance(value, torch.Tensor):
        try:
            moved = value.to(device)
        except (TypeError, RuntimeError):
            moved = value
        return moved
    if isinstance(value, dict):
        moved = {
            key: move_tensors(item, device) for key, item in value.items()
        }
        return moved
    if isinstance(value, (list, tuple)):
        moved = type(value)(move_tensors(item, device) for item in value)
        return moved
    moved = value

    return moved


def load_checkpoint(path: str, device: torch.device) -> dict:
    """
    チェックポイントを読み込む関数

    Parameters
    ----------
    path: str
        チェックポイントのパス
    device: torch.device
        テンソルを配置するデバイス

    Returns
    ----------
    state: dict
        保存されていた内容, テンソルはデバイスの上 (デバイスが扱えない型の
        テンソルは cpu の上)
    """
    # 任意のコードが実行されないようにテンソルと基本的な型だけを cpu に読み込み
    # mps は float64 を扱えないので, 直接デバイスに読み込むと失敗する
    # (更新ごとの学習率の記録など), 移せるものだけを移動
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = move_tensors(state, device)

    return state


class EarlyStopping:
    def __init__(
        self, patience: int, min_delta: float = 0.0, mode: str = "min",
        tiebreak_mode: str = "min"
    ):
        # 指標の良し悪しの向きの確認
        check_mode(mode)
        check_mode(tiebreak_mode)

        # 待つ回数, 改善とみなす最小の変化, 良し悪しの向きを保存
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        # これまでの最良値, 改善しなかった回数, 既に止めたかどうかを保存
        self.best: Optional[float] = None
        self.counter = 0
        self.stopped = False

        # 同じ値の場合に比べる指標の向きと, 最良値のときのその値を保存
        self.tiebreak_mode = tiebreak_mode
        self.best_tiebreak: Optional[float] = None

        # 指標が 0 のままの間も学習が進んでいるかを見るため, 最も低い loss を保存
        self.lowest_loss: Optional[float] = None

    def step(
        self, value: float, tiebreak: Optional[float] = None,
        loss: Optional[float] = None
    ) -> bool:
        """
        指標の値を受け取って学習を止めるかどうかを判定する関数

        Parameters
        ----------
        value: float
            今回の指標の値
        tiebreak: Optional[float] = None
            同じ値の場合に比べる指標の値, 使わない場合は None
        loss: Optional[float] = None
            今回の検証の loss, 無い場合は None

        Returns
        ----------
        should_stop: bool
            学習を止めるかどうか
        """
        # 改善した場合は最良値を更新し, しなかった場合は回数のカウント
        improved = is_improved_with_tiebreak(
            value, self.best, self.mode, self.min_delta, tiebreak,
            self.best_tiebreak, self.tiebreak_mode
        )
        if improved:
            self.best = value
            self.best_tiebreak = tiebreak
            self.counter = 0
        elif self.is_starting(value, loss):
            self.counter = 0
        else:
            self.counter += 1

        # 最も低い loss の更新 (nan を残すと, 後の値と比べられなくなるので除外)
        measured = loss is not None and math.isfinite(loss)
        if measured and is_improved(loss, self.lowest_loss, "min"):
            self.lowest_loss = loss

        # patience 回続けて改善しなかったら停止
        should_stop = self.counter >= self.patience
        self.stopped = should_stop

        return should_stop

    def is_starting(self, value: float, loss: Optional[float]) -> bool:
        """
        指標は 0 のままだが, 学習は進んでいる途中かどうかを判定する関数

        小さな領域の塗り分けの IoU や, 件数の少ないクラスの F1 は, 学び始めに 0
        が続いてから上がることがある. その間も loss は下がるので, 改善しなかっ
        た回数に数えると, 指標が上がる前に止まる

        Parameters
        ----------
        value: float
            今回の指標の値
        loss: Optional[float]
            今回の検証の loss, 無い場合は None

        Returns
        ----------
        starting: bool
            大きいほど良い指標が 0 で, loss が最も低い値を更新したかどうか
        """
        # 小さいほど良い指標の 0 は最も良い値なので, 対象外
        starting = (
            self.mode == "max" and value == 0 and loss is not None
            and is_improved(loss, self.lowest_loss, "min")
        )

        return starting

    def state_dict(self) -> dict:
        """
        チェックポイントに保存するための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            最良値, 改善しなかった回数, 既に止めたかどうか, 最も低い loss
        """
        # 最良値, 回数, 止めたかどうか, 最も低い loss を集約
        state = {
            "best": self.best, "counter": self.counter,
            "stopped": self.stopped, "best_tiebreak": self.best_tiebreak,
            "lowest_loss": self.lowest_loss
        }

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        チェックポイントから状態を戻す関数

        Parameters
        ----------
        state: dict
            state_dict で取得した状態

        Returns
        ----------
        None
        """
        # 最良値, 回数, 止めたかどうかの復元
        self.best = state["best"]
        self.counter = state["counter"]
        self.stopped = state["stopped"]
        self.best_tiebreak = state.get("best_tiebreak")

        # 前の版のチェックポイントには無いので, 無ければ次の値から記録
        self.lowest_loss = state.get("lowest_loss")


def without_best_model(state: dict) -> dict:
    """
    チェックポイントの内容から, ベストモデルの重みを除いたコピーを作る関数

    Parameters
    ----------
    state: dict
        チェックポイントとして保存する内容

    Returns
    ----------
    light: dict
        checkpoint.best_model を None にしたコピー (他の値は共有)
    """
    # ベストモデルの状態を持たない内容 (継承して作ったものなど) はそのまま
    light = dict(state)
    if isinstance(state.get("checkpoint"), dict):
        light["checkpoint"] = {**state["checkpoint"], "best_model": None}

    return light


class Checkpoint:
    def __init__(
        self, run_dir: Path, mode: str = "min", save_best: bool = True,
        save_last: bool = True, tiebreak_mode: str = "min",
        best_weights_only: bool = False, last_with_best: bool = True
    ):
        # 指標の良し悪しの向きの確認
        check_mode(mode)
        check_mode(tiebreak_mode)

        # 保存先, 良し悪しの向き, 何を保存するかを保存
        self.run_dir = Path(run_dir)
        self.mode = mode
        self.save_best = save_best
        self.save_last = save_last

        # ファイルを軽くする設定 (best.pt は重みだけ, last.pt にベストの重みなし)
        self.best_weights_only = best_weights_only
        self.last_with_best = last_with_best

        # ベストモデルの重みを, 保存する今のモデルと別のモデル (EMA など)
        # から取るかどうか, Trainer が eval_model に合わせて設定
        self.separate_best_model = False

        # ベストモデルの重みを学習で書き換わらないように持つ関数, Trainer が
        # 学習しない重みを複製しないものに設定
        self.hold_weights: Callable[[dict], dict] = copy_state_dict

        # これまでの最良値, そのエポック, その時の重みを保存
        self.best_value: Optional[float] = None
        self.best_epoch = 0
        self.best_model_state: Optional[dict] = None

        # 同じ値の場合に比べる指標の向きと, 最良値のときのその値を保存
        self.tiebreak_mode = tiebreak_mode
        self.best_tiebreak: Optional[float] = None

    def update(
        self, value: float, epoch: int, model: nn.Module,
        tiebreak: Optional[float] = None
    ) -> bool:
        """
        指標の値を受け取ってベストモデルを更新する関数

        Parameters
        ----------
        value: float
            今回の指標の値
        epoch: int
            今回のエポック
        model: nn.Module
            学習中のモデル
        tiebreak: Optional[float] = None
            同じ値の場合に比べる指標の値, 使わない場合は None

        Returns
        ----------
        improved: bool
            ベストモデルが更新されたかどうか
        """
        # 改善した場合は最良値とエポックと重みを更新
        improved = is_improved_with_tiebreak(
            value, self.best_value, self.mode, 0.0, tiebreak,
            self.best_tiebreak, self.tiebreak_mode
        )
        if improved:
            self.best_value = value
            self.best_tiebreak = tiebreak
            self.best_epoch = epoch
            self.best_model_state = self.hold_weights(model.state_dict())

        return improved

    def needs_save(self, improved: bool, write_last: bool = True) -> bool:
        """
        今回ファイルに保存するものがあるかを判定する関数

        Parameters
        ----------
        improved: bool
            今回ベストモデルが更新されたかどうか
        write_last: bool = True
            今回 last.pt を書く順番かどうか

        Returns
        ----------
        needed: bool
            best.pt か last.pt のどちらかを書く場合は True
        """
        # 保存の設定と今回の状況から判定
        needed = (improved and self.save_best) or (
            write_last and self.save_last
        )

        return needed

    def save(
        self, state: dict, improved: bool, write_last: bool = True
    ) -> None:
        """
        ベストモデルと最後のモデルをファイルに保存する関数

        Parameters
        ----------
        state: dict
            チェックポイントとして保存する内容, update の後に作ったもの
        improved: bool
            今回ベストモデルが更新されたかどうか
        write_last: bool = True
            今回 last.pt を書く順番かどうか, 保存の間隔を空ける場合に使用

        Returns
        ----------
        None
        """
        # ベストモデルが更新された場合は保存
        # 今のモデルがベストモデルなので, 同じ重みを 2 つ持たないように省略
        # (再開時は今のモデルの重みからの復元)
        # ベストモデルの重みを別のモデルから取る場合は, その重みを残す
        if improved and self.save_best:
            if self.best_weights_only:
                # 学習しないパラメータを省いた内容では, 省いた重みを使用
                stored = (state.get("checkpoint") or {}).get(
                    "best_model", self.best_model_state
                )
                weights = (
                    stored if self.separate_best_model else state["model"]
                )
                best_state = {
                    "weights_only": True, "epoch": state["epoch"],
                    "monitor": state["monitor"],
                    "best_value": self.best_value, "model": weights
                }
                if "trainable_only" in state:
                    best_state["trainable_only"] = state["trainable_only"]
            elif self.separate_best_model:
                best_state = state
            else:
                best_state = without_best_model(state)
            save_checkpoint(best_state, self.run_dir / "best.pt")

        # 学習を再開できるように最後のモデルを上書きで保存
        if write_last and self.save_last:
            last_state = state if self.last_with_best else without_best_model(
                state
            )
            save_checkpoint(last_state, self.run_dir / "last.pt")

    def restore_best(self, model: nn.Module) -> None:
        """
        ベストモデルの重みをモデルに戻す関数

        Parameters
        ----------
        model: nn.Module
            重みを戻すモデル

        Returns
        ----------
        None
        """
        # ベストモデルがある場合は保存しておいた重みの復元
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

    def state_dict(self) -> dict:
        """
        チェックポイントに保存するための状態を取得する関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            最良値, そのエポック, ベストモデルの重み
        """
        # best.pt を残さない設定や, 再開元の best.pt が無い場合でも
        # ベストモデルに戻せるように重みも格納
        state = {
            "best_value": self.best_value, "best_epoch": self.best_epoch,
            "best_model": self.best_model_state,
            "best_tiebreak": self.best_tiebreak
        }

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        チェックポイントから状態を戻す関数

        Parameters
        ----------
        state: dict
            state_dict で取得した状態

        Returns
        ----------
        None
        """
        # 最良値とエポックの復元
        self.best_value = state["best_value"]
        self.best_epoch = state["best_epoch"]
        self.best_tiebreak = state.get("best_tiebreak")

        # ベストモデルの重みがある場合は復元
        if state["best_model"] is not None:
            self.best_model_state = self.hold_weights(state["best_model"])
