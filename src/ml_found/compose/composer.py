# config の compose に並べた式を小さくする学習. モデルの組み立ては受け持たず,
# 名前を付けた nn.Module を受け取る
import math
import statistics
import warnings
from time import perf_counter
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

from omegaconf import OmegaConf
import torch
from torch import nn

from ml_found.compose.again import Source, save_again
from ml_found.compose.another import another_answer
from ml_found.compose.balance import balanced_terms, even_speeds
from ml_found.compose.checks import (
    batch_size_of, config_errors, data_names, nonfinite_text
)
from ml_found.compose.copies import save_copies
from ml_found.compose.definition import (
    STAGES, Composition, Remake, joint_of, lead_usable, loaders_of,
    normal_keys, pair_rows, plain, tested_splits, zero_slopes
)
from ml_found.compose.each import fill_rows
from ml_found.compose.endings import (
    Ending, Midway, Trail, drifting_ending, growing_ending, is_shaken,
    is_steady, midway_of, moving_ending, telling_names
)
from ml_found.compose.finishing import finish_values
from ml_found.compose.flat import save_flat
from ml_found.compose.holding import hold_terms
from ml_found.compose.once import keep_fixed
from ml_found.compose.pairing import crowd_told, paired_note
from ml_found.compose.parts import (
    Joint, Multiplier, Unknowns, batch_count
)
from ml_found.compose.results import (
    save_another, save_moving, save_results, save_starts, save_unmoved
)
from ml_found.compose.retry import retry_stuck
from ml_found.compose.scales import (
    Scales, fit_sizes, scales_of, unsettled_names
)
from ml_found.compose.splitting import (
    check_resumed, check_unknown_rate, raised_note, row_optimizer, way_note
)
from ml_found.compose.standards import (
    Decided, standard_rows, standardize
)
from ml_found.compose.starts import Starts, clip_groups
from ml_found.compose.streams import generator_of
from ml_found.compose.unmoved import beginning_of, unmoved_values
from ml_found.compose.whole import Gauge, gauge_of
from ml_found.training.history import History
from ml_found.training.trainer import Trainer
from ml_found.utils.batch import move_to_device
from ml_found.utils.device import release_memory
from ml_modelcontrol.formula.syntax import DRAWS

if TYPE_CHECKING:
    from ml_found.experiment import Experiment

# 守る条件の重みがこれ以上なら, 重みを上げなくてよいことを伝える
HEAVY = 10.0

# 比べる相手を無作為に試すのにかける秒数の目安と, 1 回にかかる時間を測る回数
TRIAL_SECONDS = 60.0
TIMED_TRIALS = 20

# 学習の終わりの学習率が, 始めのこの割合以下なら, 値が落ち着いたとみなす
SETTLED_RATE = 0.01


class Composer(Trainer):
    def __init__(
        self, composition: Composition, joint: Joint,
        experiment: "Experiment", batches: int = 1,
        balanced: Iterable[str] = (),
        settled: Optional[Mapping[str, Any]] = None
    ):
        # 重みが変わらない固定したモデルは, EMA に複製しないよう外しておく
        fixed, joint.fixed = joint.fixed, {}

        # 求める値と, 件と一緒に小分けに渡す値の学習率を分けた Optimizer を用意
        optimizer, self.plan = row_optimizer(composition, joint,
                                             experiment.cfg, batches)

        # 親クラスのコンストラクタを呼び出す
        super(Composer, self).__init__(joint, experiment, optimizer=optimizer,
                                       settled=settled)

        # 固定したモデルを学習の機器に移し, EMA のモデルと共有
        joint.fixed = {name: network.to(self.device)
                       for name, network in fixed.items()}
        if self.ema_model is not None:
            self.ema_model.module.fixed = joint.fixed

        # 並べた行を保存し, 毎回渡すデータを学習の機器に移す
        self.composition = composition
        composition.fixed = move_to_device(composition.fixed, self.device)

        # 検証で使う乱数生成器と, 測る式を全件で計算するものの入れ物を用意
        self.generator: Optional[torch.Generator] = None
        self.gauge: Optional[Gauge] = None

        # 重みを学習の前に自動で決めた式の名前 (途中の状態と一緒に保存する)
        self.balanced = list(balanced)

        # フェーズごとの, データを分けて渡す回数 (分からなければ分けるとみなす)
        self.rounds: dict = {}

        # 勾配を割る大きさ. 記録する loss は変えない (limit_gradients が決める)
        self.unit = 1.0

        # 始めの値の違う組を同時に解く部分を用意 (1 組だけなら None)
        self.starts: Optional[Starts] = None
        if composition.several:
            self.check_batch = move_to_device(
                loaders_of(composition)["valid"].samples()[0], self.device
            )
            self.starts = Starts(composition, self.model, composition.prepared(
                self.model, self.check_batch, composition.generator("valid")
            ))
            if not self.starts.together:
                self.logger.info(
                    "まとめて計算できない式があるので、始めの値の違う組を 1 組"
                    "ずつ計算します。かかる時間は組の数に比例します。"
                )

        # 1 エポックの更新の回数 (学習を始めるときに数える)
        self.per_epoch = 0

        # 求める値の始めの値を保存 (守る条件が直らない所で止まったときに戻す)
        self.begin = {name: value.detach().clone() for name, value
                      in joint.unknowns.scaled.items()} if joint.conditions \
            else {}

        # 学習の途中で 1 回だけ写す求める値 (動いている途中で終わったかを調べる)
        self.midway: Optional[Midway] = None

        # モデルやデータと一緒に求める数の動き (調べる数が無ければ None)
        self.trail: Optional[Trail] = None

        # 大きさをそろえるかを学習の前に決めたもの
        self.decided: Optional[list[Decided]] = None

        # 値が落ち着いていれば, 最後の時点を答えにするか (prefers_last が決める)
        self.prefers_last = False

    def extra_state_dict(self) -> dict:
        """
        途中の状態に, 件と対応する値の渡し方, 求める値の学習率, 自動で決めた重みを
        加える関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: dict
            加える状態
        """
        state = super(Composer, self).extra_state_dict()
        if self.composition.paired:
            state["rows"] = self.plan
        if "unknown_lr" in self.plan:
            state["unknown_lr"] = self.plan["unknown_lr"]
        if self.balanced:
            state["weights"] = {name: self.composition.terms[name].weight
                                for name in self.balanced}

        return state

    def load_extra_state_dict(self, state: dict) -> None:
        """
        自動で決めた条件ごとの重みを, 再開元の値に戻す関数

        Parameters
        ----------
        state: dict
            extra_state_dict で取得した状態

        Returns
        ----------
        None
        """
        super(Composer, self).load_extra_state_dict(state)
        if not self.balanced:
            return
        now = {name: self.composition.terms[name].weight
               for name in self.balanced}
        weights = state.get("weights") or dict.fromkeys(now, 1.0)
        for name in self.balanced:
            self.composition.terms[name].weight = weights.get(name, 1.0)
        if "weights" not in state:
            self.logger.info("再開元は条件ごとの重みを自動で決めていないので、"
                             "重み 1 のまま続けます。")
        elif weights != now:
            self.logger.info("条件ごとの重みは測り直さずに再開元の値を使いま"
                             f"す: {weights_text(weights)}")

    def resume_model(self, weights: dict) -> None:
        """
        再開元の重みをモデルに戻す関数

        Parameters
        ----------
        weights: dict
            再開元のモデルの重み

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            条件を守らせる強さの記録が前の形の場合と, 決め方が再開元と違う場合
        """
        # 乗数はあるのに, 始めの強さの記録が無ければ, 前の形で保存したもの
        if any(key.startswith("multipliers.") and key.endswith(".value")
               and key.removesuffix("value") + "base" not in weights
               for key in weights):
            raise ValueError(
                "再開元は守る条件の強さの決め方が今と違う、前の ML-Found で"
                "保存したものなので、続きから学習できません。"
                "trainer.resume_from を外して、始めから学習してください。"
            )
        held = any(key.startswith("holds.") for key in weights)
        if held != (self.model.holds is not None):
            raise ValueError(
                "再開元と今の学習では、守る条件の強さの決め方が違うので、続きか"
                "ら学習できません。続きから学習するときは、terms の守る条件に" + (
                    "書いた weight を消してください。" if held else
                    "、前の学習で使った weight (書いていなければ 1。学習のログ"
                    "に自動で決めた重みが出ていれば、その値) を書いてください。"
                ) + "始めから学習するときは、trainer.resume_from を外してくださ"
                "い。"
            )
        super().resume_model(weights)

    def resume_single(self, state: dict) -> None:
        """
        値の渡し方と, 求める値の学習率の決め方が再開元と同じことを確かめてから,
        Optimizer の状態を戻す関数

        Parameters
        ----------
        state: dict
            途中の状態

        Returns
        ----------
        None
        """
        extra = state.get("extra") or {}
        notes = [check_unknown_rate(extra.get("unknown_lr"),
                                    self.plan.get("unknown_lr"))]
        if self.composition.paired:
            notes.append(check_resumed(extra.get("rows"), self.plan))
        for note in filter(None, notes):
            self.logger.warning(note)
            warnings.warn(note, stacklevel=2)
        super(Composer, self).resume_single(state)

    @property
    def progress(self) -> float:
        """
        学習の進み具合を返す関数

        更新の回数だけから決めるので, 途中から再開しても同じ値になる

        Parameters
        ----------
        None

        Returns
        ----------
        progress: float
            最初の更新で 0, 最後の更新を終えると 1
        """
        total = self.end_epoch * self.per_epoch
        progress = min(self.global_step / total, 1.0) if total else 0.0

        return progress

    def fit(
        self, train_loader: Iterable, valid_loader: Optional[Iterable] = None
    ) -> History:
        """
        データを分けて渡す回数と, 更新の回数を保存してから, 学習する関数

        Parameters
        ----------
        train_loader: Iterable
            学習用の値を順に返すもの
        valid_loader: Optional[Iterable] = None
            検証用の値を順に返すもの

        Returns
        ----------
        history: History
            エポックごとの記録
        """
        self.rounds = {
            phase: len(loader) for phase, loader
            in (("train_eval", train_loader), ("valid", valid_loader))
            if loader is not None
        }
        self.per_epoch = self.updates_per_epoch(len(train_loader))
        history = super(Composer, self).fit(train_loader, valid_loader)

        return history

    def finish(self, elapsed_time: float) -> None:
        """
        最良の時点と最後の時点のどちらを答えにするかを決めてから, 結果を保存する
        関数

        Parameters
        ----------
        elapsed_time: float
            学習にかかった秒数

        Returns
        ----------
        None
        """
        if self.prefers_last and self.has_settled():
            self.forget_best()
            self.trainer_cfg = OmegaConf.merge(self.trainer_cfg,
                                               {"select_best": False})
            self.run_status.update(force=True, select_best=False)
            self.logger.info(
                "更新のたびに乱数を引き直す課題なので、検証の値がたまたま良かった"
                "途中の時点ではなく、最後の時点を答えにします。途中の時点を使うと"
                "きは config の trainer.monitor に valid/loss と書いてください。"
            )
        super(Composer, self).finish(elapsed_time)

    def has_settled(self) -> bool:
        """
        予定の最後まで学習し, 値が落ち着いた所で終わったかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        settled: bool
            学習率を終わりまで下げ, 最後の時点の loss と重みが全て有限なら True
        """
        if self.stopped_by_request or self.partial_weights:
            return False
        lowered = all(
            group["lr"] <= SETTLED_RATE * group.get("initial_lr", 0.0)
            for group in self.optimizer.param_groups
        )
        record = self.history.records[-1]
        finite = math.isfinite(record.get("valid/loss", record["train/loss"]))
        settled = lowered and finite and all(
            bool(torch.isfinite(weight).all())
            for weight in self.eval_model().parameters()
        )

        return settled

    def on_epoch_start(self, phase: str) -> None:
        """
        検証の乱数を毎回同じ値から始め, 測る式を計算する準備をする関数

        求める値と, 受け取る値と答えの大きさをそろえたかを run.json に残す

        Parameters
        ----------
        phase: str
            train か valid

        Returns
        ----------
        None
        """
        super(Composer, self).on_epoch_start(phase)
        units = units_of(self.model.unknowns)
        if units and not self.run_status.data.get("units"):
            self.run_status.update(force=True, units=units)
        if self.decided is not None:
            self.run_status.update(
                force=True,
                standardized=standard_rows(self.model, self.decided)
            )
            self.decided = None
        self.generator, self.gauge = None, None
        if phase != "train":
            self.generator = self.composition.generator(phase)
            self.gauge = gauge_of(
                self.composition, self.eval_model(),
                self.composition.generator(phase), self.rounds.get(phase, 2),
                final=False
            )

    def step(self, batch: Any, phase: str) -> dict:
        """
        式の値の合計を計算する関数

        Parameters
        ----------
        batch: Any
            引いた点とデータ (どちらも無い課題では空の辞書)
        phase: str
            train か valid

        Returns
        ----------
        outputs: dict
            loss, 式ごとの値, 検証では測る式の値
        """
        # 式の中に微分があれば, 検証でも勾配を計算できるようにする
        joint = self.model if phase == "train" else self.eval_model()
        if self.starts is not None and phase == "valid":
            self.choose_start(joint)
        with torch.set_grad_enabled(
            phase == "train" or self.composition.sloped
        ):
            progress = self.progress if phase == "train" else 1.0
            made = self.composition.prepared(joint, batch, self.generator)
            if self.starts is not None and phase == "train":
                loss, losses, shares = self.starts.losses(joint, made,
                                                          progress)
            else:
                scope = self.composition.scope(joint, made, self.generator,
                                               progress=progress)
                multipliers = None
                if phase == "train":
                    multipliers = joint.pressures if joint.holds is None else {
                        **joint.pressures, **joint.holds.pressures(made)
                    }
                losses = self.composition.losses(scope, multipliers)
                loss = losses.pop("loss")
                if phase == "train" and joint.holds is not None:
                    joint.holds.record(torch.stack([
                        self.composition.goal(losses, apart).detach()
                        for apart in joint.holds.apart
                    ]))
                shares = self.composition.shares(
                    scope, losses, multipliers
                ) if phase == "train" and self.composition.grouped else {}
            if phase != "train":
                loss = loss.detach()
                if self.gauge is None:
                    losses.update(
                        self.composition.measured(scope, final=False)
                    )
                else:
                    self.gauge.add(made, scope)
            elif self.composition.grouped:
                loss = grouped_loss(self.composition, joint, shares, loss)
            if phase == "train" and self.unit != 1:
                loss = loss.detach() + (loss - loss.detach()) / self.unit
        outputs = {
            "loss": loss,
            **{name: value.detach() for name, value in losses.items()},
            "batch_size": batch_count(batch)
        }

        return outputs

    def lost_hint(self, outputs: dict) -> str:
        """
        loss が nan か無限大になったときの, よくある原因と確かめることを返す
        関数

        Parameters
        ----------
        outputs: dict
            step の結果

        Returns
        ----------
        hint: str
            エラーの文に添える文
        """
        hint = nonfinite_text(self.composition, outputs)

        return hint

    def choose_start(self, joint: Joint) -> dict:
        """
        検証の値で, 始めの値の違う組の中から一番良い組を選ぶ関数

        Parameters
        ----------
        joint: Joint
            測る求める値 (EMA を使うときは EMA の値)

        Returns
        ----------
        found: dict
            組ごとの値 (Starts.judge と同じ形)
        """
        generator = self.composition.generator("valid")
        found = self.starts.judge(joint, self.composition.prepared(
            joint, self.check_batch, generator
        ), generator)
        for unknowns in (joint.unknowns, self.model.unknowns):
            unknowns.leader.fill_(found["leader"])

        return found

    def clip_gradients(
        self, params: Optional[list[nn.Parameter]] = None
    ) -> Optional[float]:
        """
        勾配のノルムを求め, 上限があればクリップする関数

        始めの値の違う組を同時に解くときは, 組ごとにクリップする

        Parameters
        ----------
        params: Optional[list[nn.Parameter]] = None
            対象のパラメータ, None の場合は Optimizer が更新する全てのもの

        Returns
        ----------
        grad_norm: Optional[float]
            クリップ前の勾配のノルム (組を並べたときは, 一番良い組のもの)
        """
        limit = self.max_grad_norm
        if self.starts is None or (
            limit is None and not self.trainer_cfg.log_grad_norm
        ):
            grad_norm = super(Composer, self).clip_gradients(params)
        else:
            norms = clip_groups([
                param.grad for param in params or self.model.movable()
                if param.grad is not None
            ], limit)
            grad_norm = float(norms[int(self.model.unknowns.leader)])

        return grad_norm

    def on_epoch_end(self, phase: str) -> dict:
        """
        データを分けて計算した検証の後に, 測る式の全件での値を返す関数

        学習の途中の決まったエポックでは, 求める値も写す

        Parameters
        ----------
        phase: str
            train か valid

        Returns
        ----------
        metrics: dict
            測る式の名前から値 (分けていなければ空)
        """
        metrics = super(Composer, self).on_epoch_end(phase)
        if phase == "train" and self.midway is None:
            self.midway = midway_of(self)
        if phase == "train" and self.trail is not None:
            self.trail.mark(self.epoch)
        if self.gauge is not None:
            with torch.set_grad_enabled(self.composition.sloped):
                metrics = {**metrics, **self.gauge.values()}
            self.gauge = None

        return metrics

    def after_update(self) -> None:
        """
        更新の後に, 範囲の外に出た求める値を戻し, 追いかけるモデルと満たす式
        の乗数を直す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        self.model.unknowns.settle()
        if self.trail is not None:
            self.trail.count(self.optimizer)
        self.model.follow()
        self.press()
        if self.model.holds is not None:
            self.model.holds.update(self.global_step + 1,
                                    self.end_epoch * self.per_epoch)
        super(Composer, self).after_update()

    def press(self) -> None:
        """
        更新を決めた回数だけ重ねるごとに, 満たす式の乗数を直す関数

        エポックごとに直すと, 1 エポックの更新が少ない課題では求める値が追い
        つかない

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        due = {name: multiplier for name, multiplier
               in self.model.pressures.items() if multiplier.due()}
        if not due:
            return
        with torch.set_grad_enabled(self.composition.sloped):
            if self.starts is None:
                scope = self.composition.scope(self.model, {},
                                               progress=self.progress)
                gaps = {name: self.composition.terms[name].formula.gap(scope)
                        for name in due}
            else:
                gaps = self.starts.gaps(self.model, due, self.progress)
        for name, gap in gaps.items():
            due[name].update(gap.detach())
        retry_stuck(self, due)


def add_multipliers(
    composition: Composition, joint: Joint, scales: Scales
) -> None:
    """
    満たす式ごとに, 0 から始める乗数を用意する関数

    学習の進み具合で条件の数が変わる式は, 条件ごとに乗数を持てないので除く

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    scales: Scales
        測った大きさ. 乗数を使う満たす式ごとの散らばりを持つ

    Returns
    ----------
    None
    """
    scopes = [composition.scope(joint, {}, progress=stage)
              for stage in STAGES]
    groups = composition.settings["starts"] if composition.several else None
    staged = composition.staged
    for name, spread in scales.gaps.items():
        term = composition.terms[name]
        gaps = [term.formula.gap(scope).detach()
                for scope in (scopes if name in staged else scopes[-1:])]
        if len({gap.shape for gap in gaps}) > 1:
            continue
        joint.conditions.append(name)
        joint.multipliers.append(Multiplier(
            gaps[0], term.formula.relation, term.weight, groups, spread,
            scales.rests[name], composition.written(name, scopes[-1])
        ))


def grouped_loss(
    composition: Composition, joint: Joint, shares: Mapping,
    total: torch.Tensor
) -> torch.Tensor:
    """
    式ごとに決めたものだけを動かす勾配になる loss を作る関数

    動かすものごとに勾配を先に求め, 逆伝播するとその勾配になる 1 次式を返す

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    shares: Mapping
        式の名前から, 合計に足す値
    total: torch.Tensor
        合計 (記録に使う値)

    Returns
    ----------
    loss: torch.Tensor
        値は合計と同じで, 勾配だけが動かすものごとに決まる loss
    """
    loss = total.detach()
    for moves, names in composition.groups().items():
        part = sum(shares[name] for name in names)
        params = joint.movable(moves)
        slopes = torch.autograd.grad(part, params, retain_graph=True,
                                     allow_unused=True)
        for param, slope in zip(params, slopes):
            if slope is not None:
                gap = (slope.conj() * (param - param.detach())).sum()
                loss = loss + (gap.real if gap.is_complex() else gap)

    return loss


def totals_of(
    composition: Composition, joint: Joint, loader: Iterable, split: str,
    device: torch.device
) -> dict:
    """
    1 つの分割で, 式の値と, 破った量の最大を計算する関数

    小さくする式と満たす式の値は学習と同じ件数ずつの平均, 測る式は全件の値

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        測るモデルと求める値
    loader: Iterable
        分割の値を順に返すもの
    split: str
        分割の名前
    device: torch.device
        計算する機器

    Returns
    ----------
    totals: dict
        次のキーを持つ辞書

        - values: 式と測る式の名前から値
        - breaches: 満たす式の名前から, 破った量の最大
        - breach_shares: 破った量が比べる値に占める割合 (決められなければ None)
    """
    sums, count, breaches, breach_shares = {}, 0, {}, {}
    generator = composition.generator(split)
    joint.eval()
    gauge = gauge_of(composition, joint, composition.generator(split),
                     len(loader), final=True)
    for batch in loader:
        batch = move_to_device(batch, device)
        size = batch_count(batch)
        with torch.set_grad_enabled(composition.sloped):
            made = composition.prepared(joint, batch, generator)
            scope = composition.scope(joint, made, generator)
            found = composition.losses(scope)
            if gauge is None:
                found.update(composition.measured(scope))
            else:
                gauge.add(made, scope)
            worst = composition.breaches(scope)
            shares = composition.breach_shares(scope)
        for name, value in found.items():
            sums[name] = sums.get(name, 0.0) + size * float(value.detach())
        for name, value in worst.items():
            breaches[name] = max(breaches.get(name, 0.0), float(value))
        for name, value in shares.items():
            known = [item for item in (breach_shares.get(name), value)
                     if item is not None]
            breach_shares[name] = max(known, default=None)
        count += size
    values = {name: value / count for name, value in sums.items()}
    if gauge is not None:
        with torch.set_grad_enabled(composition.sloped):
            values.update({name: float(value)
                           for name, value in gauge.values().items()})
    totals = {"values": values, "breaches": breaches,
              "breach_shares": breach_shares}

    return totals


def best_trial(
    composition: Composition, loader: Iterable, split: str, count: int,
    seed: int, device: torch.device, trained: Optional[Unknowns] = None,
    seconds: Optional[float] = None
) -> tuple[dict, dict, int]:
    """
    範囲の中から無作為に引いた解のうち, 最も良いものを返す関数

    破った量の合計が小さいものを選び, 同じなら小さくする式の合計で選ぶ

    Parameters
    ----------
    composition: Composition
        並べた行
    loader: Iterable
        分割の値を順に返すもの
    split: str
        分割の名前
    count: int
        引く回数
    seed: int
        乱数の種
    device: torch.device
        計算する機器
    trained: Optional[Unknowns] = None
        学習する求める値 (None なら 1)
    seconds: Optional[float] = None
        かける秒数の目安 (None なら減らさない)

    Returns
    ----------
    totals: dict
        選んだ解の値 (totals_of と同じ形)
    chosen: dict
        求める値の名前から, 選んだ解の, 範囲を -1 から 1 に直した値 (計算できな
        ければ空)
    count: int
        引いた回数
    """
    unknowns = Unknowns(composition.settings["unknowns"], seed)
    if trained is not None:
        unknowns.assign({name: trained.size_of(name)
                         for name in unknowns.loose()})
    joint = Joint({}, unknowns).to(device)
    generator = generator_of("rival", seed)
    batch = composition.prepared(
        joint, move_to_device(next(iter(loader)), device),
        composition.generator(split)
    )
    best, chosen = None, None
    spans: list[float] = []
    while len(spans) < count:
        begun = perf_counter()
        values = move_to_device(unknowns.draw(generator), device)
        found = composition.losses(composition.scope(
            joint, batch, composition.generator(split), values
        ))
        broken, cost = 0.0, 0.0
        for name, term in composition.terms.items():
            if term.formula.relation is None:
                cost += term.weight * float(found[name].detach())
            else:
                broken += float(found[name].detach())
        # 計算できない値はどの解よりも悪いとみなす
        if math.isnan(broken) or math.isnan(cost):
            broken, cost = math.inf, math.inf
        if best is None or (broken, cost) < best:
            best, chosen = (broken, cost), values
        spans.append(perf_counter() - begun)
        if seconds is not None and len(spans) <= TIMED_TRIALS:
            count = trial_count(spans, count, seconds)
    with torch.no_grad():
        for name, value in chosen.items():
            unknowns.scaled[name].copy_(value)
    totals = totals_of(composition, joint, loader, split, device)
    chosen = chosen if math.isfinite(best[0] + best[1]) else {}

    return totals, chosen, count


def trial_count(spans: list[float], count: int, seconds: float) -> int:
    """
    始めの何回かにかかった時間から, 全部で何回試すかを決める関数

    PC の速さで比べる相手が変わらないように, 時間を超える見込みのときだけ減らす

    Parameters
    ----------
    spans: list[float]
        試した回ごとの秒数 (始めの TIMED_TRIALS 回まで)
    count: int
        試す予定の回数
    seconds: float
        かける秒数の目安

    Returns
    ----------
    count: int
        試す回数
    """
    if sum(spans) >= seconds:
        return len(spans)
    if len(spans) < TIMED_TRIALS:
        return count

    # 1 回目は計算の準備も入って長いので, 平均でなく中央値で見込む
    span = statistics.median(spans)
    if span * count > seconds:
        count = max(len(spans), int(seconds / span))

    return count


def begin_from(
    composition: Composition, joint: Joint, chosen: Mapping
) -> bool:
    """
    無作為に試した中で最も良い解を, 学習の始めの値にする関数

    1 組だけ引いた値から始めると, 近くの谷で止まることがある

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習する求める値
    chosen: Mapping
        best_trial が選んだ値

    Returns
    ----------
    begun: bool
        始めの値を替えたか. 次の課題では替えない.

        - 始めの値を書いた課題
        - 動かすものを式ごとに分けた課題と stop を使う課題
        - 条件ごとの乗数を使う課題と, 条件の強さを学習しながら決める課題
    """
    unknowns = joint.unknowns
    begun = bool(chosen) and joint.holds is None and not (
        unknowns.begun or joint.conditions or composition.grouped
        or composition.stopped(composition.terms)
    )
    if not begun:
        return False
    with torch.no_grad():
        for name, value in chosen.items():
            held = unknowns.scaled[name]

            # starts を書いた課題では, 最後の組だけを替える
            held = held[-1] if composition.several else held
            held.copy_(value)

    return True


def begin_text(composition: Composition, count: int) -> str:
    """
    無作為に試した中で最も良い解を, どの組の始めの値にしたかの文を作る関数

    Parameters
    ----------
    composition: Composition
        並べた行
    count: int
        無作為に試した回数

    Returns
    ----------
    text: str
        「から」までの文. 後ろに, 始める時点に合わせた言葉を足す
    """
    starts = int(composition.settings["starts"])
    whose = f"{starts:,} 組のうち 1 組" if composition.several else "学習"
    text = f"{whose}は無作為に {count:,} 回試した中で最も良い解から"

    return text


def is_worse(
    composer: Composer, data: Iterable[str], after: Mapping, begin: Mapping
) -> bool:
    """
    学習した後の値が, 学習を始めた解の値より悪いかを返す関数

    1 回の更新で動く幅が谷より大きいと, どの時点も始めの解より悪くなる

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前
    after: Mapping
        学習した後の値 (totals_of の結果)
    begin: Mapping
        学習を始めた解の値 (totals_of の結果)

    Returns
    ----------
    worse: bool
        悪ければ True (比べない課題では False)
    """
    trainer = composer.trainer_cfg
    name = (trainer.monitor or "valid/loss").removeprefix("valid/")
    if composer.final_weights != "best" or name not in begin["values"] \
            or not is_steady(composer, data):
        return False
    now, first = after["values"][name], begin["values"][name]
    kept = now >= first if trainer.mode == "max" else now <= first
    worse = math.isfinite(first) and not kept

    return worse


def train_composition(
    cfg: Any, experiment: "Experiment",
    networks: Optional[Mapping[str, nn.Module]] = None,
    tensors: Optional[Mapping[str, Mapping]] = None,
    given: Optional[Mapping] = None, remake: Optional[Remake] = None,
    row_names: Optional[Mapping[str, Mapping]] = None,
    sample_rates: Optional[Mapping[str, int]] = None
) -> Composer:
    """
    config の compose に並べた式で学習し, 結果を実験に残す関数

    順番や整数を求める課題などでは, 勾配の学習の代わりに値や式を試して探す

    Parameters
    ----------
    cfg: Any
        config (compose と, 任意で data.batch_size)
    experiment: Experiment
        start_experiment で始めた実験
    networks: Optional[Mapping[str, nn.Module]] = None
        名前ごとのモデル (求める値だけの課題では無し)
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前から, 名前を付けたデータ
    given: Optional[Mapping] = None
        件に依らず毎回渡すデータ
    remake: Optional[Remake] = None
        1 歩分の値を式の計算の前に作り替える関数
    row_names: Optional[Mapping[str, Mapping]] = None
        使う値の表に並べる行の名前. uses の rows の種類から名前の並び
    sample_rates: Optional[Mapping[str, int]] = None
        音のデータの名前から, サンプリング周波数

    Returns
    ----------
    composer: Composer
        学習を終えた Composer

    Raises
    ----------
    ValueError
        config の学習の設定が, 書いた式に合わない場合
    """
    seed = int(cfg.experiment.seed)
    definition, errors = fill_rows(plain(cfg.compose), tensors, given)
    if errors:
        raise ValueError("\n".join(errors))
    composition = Composition(definition, given, remake)
    composition.row_names = row_names or {}
    composition.sample_rates = normal_keys(sample_rates)
    errors = config_errors(composition, tensors, cfg)
    if errors:
        raise ValueError("\n".join(errors))

    # 学ぶものの無い課題は書いた計算をそのまま行う
    if composition.calculated:
        from ml_found.compose.calculator import calculate_composition

        composer = calculate_composition(
            definition, experiment, tensors, given, remake, row_names,
            sample_rates
        )
        return composer

    # 式とデータが書き換わるので, 求め直す決まりは渡されたままのものから決める
    source = Source(definition, networks, tensors, given, remake)

    # 0 として進める微分は学習の記録と結果の説明に残す
    notes = zero_slopes(composition, data_names(tensors))[1]
    for note in notes:
        experiment.logger.warning(note)
        warnings.warn(note, stacklevel=2)

    # 式, 順番, 整数を求める課題と search を書いた課題は勾配を使わずに探す
    if composition.law is not None:
        from ml_found.compose.finder import find_composition

        composer = find_composition(composition, experiment, networks, tensors)
        return composer
    if composition.searched:
        from ml_found.compose.searcher import search_composition

        composer = search_composition(composition, experiment, tensors)
        save_again(composer, source)
        return composer
    joint = joint_of(composition, networks, seed)

    # テストの正解が全て数えない所なら, テストのデータを除き, 検証の値を結果に出す
    tensors, untested = tested_splits(composition, joint, tensors,
                                      batch_size_of(cfg))
    # 作った値が学習のデータの写しでないかは, 渡されたままのデータと比べる
    handed = tensors
    tensors = keep_fixed(composition, joint, tensors, experiment)
    pair_rows(composition, joint, tensors, batch_size_of(cfg), cfg)
    loaders = loaders_of(composition, tensors, batch_size_of(cfg))
    for note in (untested, paired_note(composition)):
        if note:
            notes = [*notes, note]
            experiment.logger.warning(note)
            warnings.warn(note, stacklevel=2)
    # 受け取る値と答えの大きさをそろえる. 写しを作る前, even_scales より先に行う
    decided = standardize(composition, joint, loaders["train"],
                          data_names(tensors), seed)
    if composition.several:
        # 学習の点を引くと乱数が進むので, 毎回同じ検証の点で確かめる
        lead_usable(composition, joint, loaders["valid"].samples()[0])
    scales = even_scales(composition, joint, loaders["train"],
                         data_names(tensors), experiment)
    for note in (heavy_note(composition, joint),
                 "" if scales is None else stopped_note(composition, joint)):
        if note:
            notes = [*notes, note]
            experiment.logger.warning(note)
            warnings.warn(note, stacklevel=2)
    updates = int(cfg.trainer.epochs) * math.ceil(
        len(loaders["train"]) / int(cfg.trainer.accumulate_grad_batches)
    )
    for text in hold_terms(composition, joint, loaders["train"],
                           data_names(tensors), seed, updates):
        experiment.logger.info(text)
    settled = choose_best(composition, joint, cfg.trainer)
    balanced = balanced_terms(composition, joint)
    if balanced and not cfg.trainer.get("resume_from"):
        weights = even_speeds(composition, joint, balanced, loaders["train"],
                              seed)
        experiment.logger.info(
            "条件ごとの重みを、学習の前に測った縮む速さがそろうように決めまし"
            f"た: {weights_text(weights)}。学習の記録の loss はこの重みを掛"
            "けた合計です。自分で決めるときは、terms の weight に書いてくださ"
            "い。"
        )

    # 求める値だけの課題は無作為に試し, 最も良い解を比べる相手にする
    split = "test" if "test" in loaders else "valid"
    tried, begun = None, False
    loaded = cfg.trainer.resume_from or cfg.trainer.init_weights.path
    if composition.searchable and not tensors:
        planned = min(int(composition.settings["trials"]),
                      int(cfg.trainer.epochs) * len(loaders["train"])
                      * int(composition.settings["starts"]))
        composition.fixed = move_to_device(composition.fixed,
                                           experiment.device)
        tried, chosen, count = best_trial(
            composition, loaders[split], split, planned, seed,
            experiment.device, joint.unknowns,
            TRIAL_SECONDS if definition.get("trials") is None else None
        )
        if count < planned:
            note = (
                "1 回の計算に時間がかかるので、比べる相手を無作為に試す回数を、"
                f"1 分ほどで終わるように {planned:,} 回から {count:,} 回に減ら"
                "しました。別の PC でも同じ回数にするときは、compose の trials "
                "に回数を書いてください。"
            )
            experiment.logger.info(note)
            notes = [*notes, note]
        begun = not loaded and begin_from(composition, joint, chosen)
        if begun:
            text = begin_text(composition, count)
            experiment.logger.info(
                f"{text}始めます。始めの値を自分で決めるときは、unknowns の "
                "start に書いてください。"
            )
            notes = [*notes, f"{text}始めました。"]
    composer = Composer(composition, joint, experiment, len(loaders["train"]),
                        balanced, settled)
    composer.prefers_last = not settled and prefers_last(
        composition, cfg.trainer,
        held_out=bool(tensors) and not composition.paired
    )
    note = "" if composer.starts is None else lost_note(composer)
    if note:
        notes = [*notes, note]
        experiment.logger.warning(note)
    if composition.paired:
        count = len(next(iter(tensors["train"].values())))
        experiment.logger.info(way_note(composition, composer.plan, count))
    limit_gradients(composer, scales)
    composer.decided = decided

    # 比べる相手. 求める値だけの課題は無作為に試した解. ほかは学習する前のモデル
    if tried is None:
        rival = "学習する前の状態"
        before = totals_of(composition, composer.model, loaders[split], split,
                           composer.device)
    else:
        rival = f"無作為に {count:,} 回試した中で最も良い解"
        before = tried
        notes = [*notes, rival_note(composition, joint)]

    began = beginning_of(composer.model.unknowns)
    names, found = data_names(tensors), None
    if composer.starts is None and is_shaken(composition, names):
        watched = telling_names(composition, joint.unknowns)
        if watched:
            composer.trail = Trail(composer.model.unknowns, watched)
    with crowd_told(composition, tensors):
        composer.fit(loaders["train"], loaders.get("valid"))
    if composer.starts is not None:
        found = composer.choose_start(composer.model)
    after = totals_of(composition, composer.model, loaders[split], split,
                      composer.device)

    # 学習で始めの解より悪くなったら, 始めの解を答えに戻す
    returned = begun and is_worse(composer, names, after, before)
    if returned:
        begin_from(composition, composer.model, chosen)
        if composer.starts is not None:
            composer.choose_start(composer.model)

    # 値を直接求める課題は LBFGS で仕上げ, 良くなったときだけ答えにする
    finish = finish_values(composer, names)
    if returned or finish.kept:
        if composer.starts is not None:
            found = composer.choose_start(composer.model)
        composer.save_final_weights(experiment.run_dir)
        composer.final_weights = "finished" if finish.kept else "begin"
        composer.run_status.update(force=True,
                                   final_weights=composer.final_weights)
        after = totals_of(composition, composer.model, loaders[split], split,
                          composer.device)
    if returned:
        note = returned_note(composition, finish.note)
        experiment.logger.warning(note)
    elif finish.kept:
        note = finish.note
        experiment.logger.info(note)
    else:
        note = ""
    # 1 つに決まらない値は, 途中で終わったことを伝えない
    another = None if returned else another_answer(composer, names, began)
    if another is not None:
        note += another.note
        save_another(composer, another.rows)
    elif not (returned or finish.settled):
        ending = unsettled_ending(composer, names, scales)
        if not ending.rows:
            ending = moving_ending(composer, names)
        if not ending.rows:
            ending = drifting_ending(composer)
        if not ending.rows:
            ending = growing_ending(composer)
        note += ending.note
        save_moving(composer, ending.rows)
    unmoved = unmoved_values(composer, began, loaders["train"])
    note += unmoved.note
    save_unmoved(composer, unmoved.rows)
    epoch = answer_epoch(composer)
    if found is not None:
        save_starts(composer, found, epoch)
    save_results(composer, loaders[split], split, after, before,
                 rival, "".join([*notes, note]),
                 raised_note(composer.plan) + weights_note(composer)
                 + held_note(composer), epoch)
    # 推論パッケージの書き出しは CPU で計算するので, 使う値の計算で確保した分を返却
    release_memory(composer.device)
    save_copies(composer, loaders[split], split, handed, epoch)
    save_flat(composer, loaders, split, after["values"], names, epoch)
    save_again(composer, source)

    return composer


def lost_note(composer: Composer) -> str:
    """
    始めの値で式を計算できず, 学習でも動かない組があることを伝える文を返す関数

    Parameters
    ----------
    composer: Composer
        学習を始める前の Composer

    Returns
    ----------
    note: str
        組の数を伝える文 (全ての組を計算できれば空)
    """
    composition = composer.composition
    count = int(composition.settings["starts"])
    generator = composition.generator("valid")
    lost = composer.starts.judge(composer.model, composition.prepared(
        composer.model, composer.check_batch, generator
    ), generator)["lost"]
    note = (
        f"始めの値の違う {count:,} 組のうち {lost:,} 組は、始めの値で式を計算でき"
        f"ないので飛ばし、残りの {count - lost:,} 組で学習しました。"
    ) if lost else ""

    return note


def returned_note(composition: Composition, finished: str) -> str:
    """
    学習で良くならず, 始めの解に戻したことを伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    finished: str
        始めの解から仕上げたことを伝える文 (仕上げた値を答えにしていなければ空)

    Returns
    ----------
    note: str
        文
    """
    note = (
        "学習しても、無作為に試した中で最も良い解より良くならなかったので、その"
        f"解{'に戻しました。' + finished if finished else 'を答えにしました。'}"
        "学習率を下げるか、starts を"
        f"{'増やして' if composition.several else '書いて'}ください。"
    )

    return note


def answer_epoch(composer: Composer) -> Optional[int]:
    """
    答えにした重みのエポックを返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    epoch: Optional[int]
        始めた解なら 0, 仕上げた値なら最後のエポック, ほかは None
    """
    epoch = None
    if composer.final_weights == "begin":
        epoch = 0
    elif composer.final_weights == "finished":
        epoch = composer.history.records[-1]["epoch"]

    return epoch


def choose_best(
    composition: Composition, joint: Joint, trainer: Any
) -> dict[str, Any]:
    """
    最良の時点の選び方を, 書いた行に合わせて決める関数

    次の課題では, 式の合計が良し悪しを表さないので最後の時点を使う.

    - 動かすものを式ごとに分けた課題と, stop で分けて書いた課題
    - 条件ごとの乗数を使う課題と, 条件の強さを学習しながら上げる課題

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    trainer: Any
        使う人が書いた trainer の設定 (変えない)

    Returns
    ----------
    settled: dict[str, Any]
        自動で決めた trainer の値
    """
    best, written = composition.settings["best"], trainer.monitor is not None
    settled: dict[str, Any] = {}
    if len(joint.multipliers) or joint.holds is not None:
        settled = {"select_best": False}
    elif best is not None and not written:
        item = composition.settings["measures"][best]
        settled = {
            "monitor": f"valid/{best}",
            "mode": "max" if item["better"] == "higher" else "min"
        }
    elif not (written or trainer.early_stopping.use) and (
        composition.grouped or not composition.settings["models"]
        and composition.stopped(composition.terms)
    ):
        # モデルを学習する課題では, 今までどおり最良の時点を選ぶ
        settled = {"select_best": False}

    return settled


def prefers_last(
    composition: Composition, trainer: Any, held_out: bool
) -> bool:
    """
    値が落ち着いていれば, 最後の時点を答えにする課題かを返す関数

    乱数を引き直す課題では, 乱数にたまたま合った途中の時点が最良に見える

    Parameters
    ----------
    composition: Composition
        並べた行
    trainer: Any
        使う人が書いた trainer の設定
    held_out: bool
        学習に使わない検証用のデータがあるか

    Returns
    ----------
    prefers: bool
        乱数を使う式があり, 検証用のデータも選び方も無ければ True
    """
    written = composition.settings["best"] is not None \
        or trainer.monitor is not None or trainer.early_stopping.use \
        or not (trainer.select_best and trainer.restore_best)
    drawn = any(composition.uses(term.formula) & {*DRAWS}
                for term in composition.terms.values())
    prefers = drawn and not (written or held_out)

    return prefers


def even_scales(
    composition: Composition, joint: Joint, loader: Any,
    data: Iterable[str], experiment: "Experiment"
) -> Optional[Scales]:
    """
    求める値と条件の大きさを測ってそろえ, 決めた大きさをログに残す関数

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値
    loader: Any
        学習用の値を順に返すもの
    data: Iterable[str]
        渡したデータの名前
    experiment: Experiment
        実験

    Returns
    ----------
    scales: Optional[Scales]
        測った大きさ (測らない課題では None)
    """
    names = composition.steady_terms(data)
    seed = int(experiment.cfg.experiment.seed)
    if composition.remake is not None or not names and (
        composition.settings["models"] or not joint.unknowns.loose()
    ):
        return None

    # 点を引くと, その後の学習で引く乱数が変わる. 測らない課題では引かない
    batch = loader.even()
    sizes = fit_sizes(composition, joint, names, batch, seed)
    scales = scales_of(composition, joint, names, batch, seed)
    add_multipliers(composition, joint, scales)
    if any(size != 1 for size in sizes.values()):
        experiment.logger.info(
            "範囲の無い求める値を、次の大きさを 1 として動かします: "
            f"{listed(sizes)}"
        )
    if joint.conditions:
        spreads = {name: scales.gaps[name] for name in joint.conditions}
        experiment.logger.info(
            "条件を守らせる強さを、次の値の散らばりに合わせて決めました: "
            f"{listed({**spreads, '残りの式の合計': scales.rest})}"
        )

    return scales


def units_of(unknowns: Unknowns) -> dict[str, float]:
    """
    1 から変えた, 求める値の大きさを返す関数

    Parameters
    ----------
    unknowns: Unknowns
        求める値

    Returns
    ----------
    units: dict[str, float]
        求める値の名前から, 1 として動かす大きさ (持たない値では空)
    """
    units = {name: float(f"{size:.6g}") for name, size
             in zip(unknowns.settings, unknowns.sizes.tolist()) if size != 1}

    return units


def weights_note(composer: Composer) -> str:
    """
    自動で決めた条件ごとの重みを伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    note: str
        文 (自動で決めていなければ空)
    """
    if not composer.balanced:
        return ""
    weights = {name: composer.composition.terms[name].weight
               for name in composer.balanced}
    note = (f"条件ごとの重みは自動で決めました ({weights_text(weights)})。"
            "学習の記録の loss はこの重みを掛けた合計です。")

    return note


def held_note(composer: Composer) -> str:
    """
    学習しながら強さを決めた条件を伝える, 結果の読み方の文を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer

    Returns
    ----------
    note: str
        文 (そのような条件が無ければ空)
    """
    holds = composer.model.holds
    if holds is None:
        return ""
    note = (f"守る条件の {'、'.join(holds.names)} は学習しながら強さを決めま"
            "した。守れたかは破った量を見てください。途中の時点では条件を守れ"
            "ていないので、最後の時点を残しています。学習の記録の loss は条件"
            "を守らせるために足した値を含む合計です。")

    return note


def weights_text(weights: Mapping[str, float]) -> str:
    """
    式ごとの重みを, 1 行の文に並べる関数

    Parameters
    ----------
    weights: Mapping[str, float]
        式の名前から重み

    Returns
    ----------
    text: str
        並べた文. 数は 3 桁ごとに区切らない
    """
    text = "、".join(f"{name} {weight:.10g}"
                    for name, weight in weights.items())

    return text


def listed(sizes: Mapping[str, float]) -> str:
    """
    名前と大きさを, 1 行の文に並べる関数

    Parameters
    ----------
    sizes: Mapping[str, float]
        名前から大きさ

    Returns
    ----------
    text: str
        並べた文
    """
    text = "、".join(f"{name} {size_text(size)}"
                    for name, size in sizes.items())

    return text


def size_text(size: float) -> str:
    """
    大きさを, 上から 3 桁の数で書く関数

    Parameters
    ----------
    size: float
        大きさ

    Returns
    ----------
    text: str
        3 桁ごとに区切った数 (1,000 や 0.00012)
    """
    text = f"{float(f'{size:.3g}'):,.10g}"

    return text


def limit_gradients(composer: Composer, scales: Optional[Scales]) -> None:
    """
    条件ごとの乗数を使う課題で, 勾配の大きさをそろえ, 上限を付ける関数

    条件を大きく破っている間の勾配は, 残りの式の何千倍にもなる. 上限は, 残りの
    式だけの勾配のノルムの中央値にする. 値は範囲の中から無作為に選んで測る

    Parameters
    ----------
    composer: Composer
        学習を始める前の Composer
    scales: Optional[Scales]
        測った大きさ

    Returns
    ----------
    None
    """
    if not len(composer.model.multipliers) or (
        composer.max_grad_norm is not None
    ):
        return
    # LBFGS は勾配の変わり方から曲がり具合を見積もるので, 上限を付けない
    if composer.use_closure or not composer.use_gradients:
        return

    # 小さい式では勾配が Adam の eps に埋もれるので, 残りの式の散らばりで割る
    composer.unit = scales.rest
    composer.max_grad_norm = scales.slope / scales.rest or 1.0
    composer.logger.info(
        f"勾配を残りの式の散らばり ({size_text(composer.unit)}) で割り、ノル"
        f"ムの上限を {size_text(composer.max_grad_norm)} にしました。守る条件"
        "を大きく破っている間の大きな勾配で、学習が進まなくなるのを防ぎます。"
        "上限を自分で決めるときは trainer.grad_clip_norm を書いてください。"
    )


def heavy_note(composition: Composition, joint: Joint) -> str:
    """
    守る条件に大きな重みを書いた課題で, 重みが要らないことを伝える文を返す関数

    書いた重みは, 学習の前にそろえた強さにさらに掛かる

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    note: str
        結果の読み方の文 (無ければ空)
    """
    names = [name for name in joint.conditions
             if composition.terms[name].weight >= HEAVY]
    if not names:
        return ""
    note = (
        f"守る条件の {'、'.join(names)} に、{HEAVY:g} 以上の重みを書いていま"
        "す。条件を守らせる強さは学習の前に自動で決めるので、ふつうは重みを上"
        "げる必要がありません。大きな重みを書くと、残りの式の答えが悪くなるこ"
        "とがあります。重みを消した結果とも比べてください。"
    )

    return note


def stopped_note(composition: Composition, joint: Joint) -> str:
    """
    stop を使う課題で, 範囲を書くとよいことを伝える文を返す関数

    stop を使う式の合計は良し悪しを表さないので, 範囲の無い値を選べない

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    note: str
        結果の読み方の文 (無ければ空)
    """
    unknowns = joint.unknowns
    terms = [name for name in composition.terms
             if name not in joint.conditions]
    names = [name for name in unknowns.loose() if unknowns.size_of(name) == 1]
    if not names or not composition.stopped(terms):
        return ""
    note = (
        "stop(…) を使う式は足した値で良し悪しを比べられません。そのため、low "
        f"と high の両方を書いていない {'、'.join(names)} は、大きさを自動で選"
        "ばず、1 くらいの値として動かします。答えの入りそうな範囲を low と high"
        " に書くと、答えに届きやすくなります。"
    )

    return note


def rival_note(composition: Composition, joint: Joint) -> str:
    """
    無作為に試した解と比べても, 良し悪しが分からないことを伝える文を返す関数

    比べる相手は小さくする式の合計で選ぶ

    Parameters
    ----------
    composition: Composition
        並べた行
    joint: Joint
        学習するモデルと求める値

    Returns
    ----------
    note: str
        結果の読み方の文 (合計で選んでよい課題では空)
    """
    terms = [name for name in composition.terms
             if name not in joint.conditions]
    if not composition.stopped(terms):
        return ""
    note = (
        "比べる相手は小さくする式の値の合計で選んだ解です。stop(…) を使う式の"
        "合計は良し悪しを表さないので、良し悪しの目安にはなりません。"
    )

    return note


def unsettled_ending(
    composer: Composer, data: Iterable[str], scales: Optional[Scales]
) -> Ending:
    """
    範囲の無い求める値が, 動いている途中で学習が終わったかの読み方を返す関数

    Parameters
    ----------
    composer: Composer
        学習を終えた Composer
    data: Iterable[str]
        渡したデータの名前
    scales: Optional[Scales]
        測った大きさ

    Returns
    ----------
    ending: Ending
        読み方 (途中でなければ空)
    """
    names = [] if scales is None else unsettled_names(composer, data,
                                                      scales.rest)
    if not names:
        return Ending()
    ending = Ending(
        f"求める値の {'、'.join(names)} は動いている途中で学習が終わったの"
        "で、答えに届いていないかもしれません。範囲を書かない値の大きさが互い"
        "に大きく違うと、届かないことがあります。答えの入りそうな範囲を low "
        "と high に書いてください。",
        [{"name": name, "kind": "範囲の無い求める値"} for name in names]
    )
    composer.logger.warning(ending.note)

    return ending
