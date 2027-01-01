from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ExperimentConfig:
    # 出力先は <output_dir>/<name>/<日付>/<時刻>/
    name: str = "experiment"
    output_dir: str = "outputs"

    # 乱数シードと, 速度より再現性を優先するかどうか
    seed: int = 42
    deterministic: bool = True

    # 学習に使うデバイス, auto の場合は cuda, mps, cpu の順に選択
    device: str = "auto"

    # ログの書式
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class OptimizerConfig:
    # torch.optim のクラス名と, そのクラスに渡す引数
    name: str = "Adam"
    params: dict[str, Any] = field(default_factory=lambda: {"lr": 1e-3})


@dataclass
class SchedulerConfig:
    # torch.optim.lr_scheduler のクラス名, null の場合は不使用
    name: Optional[str] = None

    # Scheduler の引数. ステップ数を取る引数には auto と書ける
    params: dict[str, Any] = field(default_factory=dict)

    # 学習率を更新する間隔, epoch か step
    interval: str = "epoch"

    # 学習の始めに学習率を線形に上げる回数 (interval の単位), null なら無し.
    # warmup_ratio は全体への割合, warmup_start_factor は上げ始めの倍率
    warmup_steps: Optional[int] = None
    warmup_ratio: Optional[float] = None
    warmup_start_factor: float = 0.01


@dataclass
class NamedOptimizerConfig:
    # optimizers に名前付きで書く Optimizer の 1 つ分.
    # クラス名と引数, 担当するモデルの部分 (model の属性の名前), Scheduler
    name: str = "Adam"
    params: dict[str, Any] = field(default_factory=lambda: {"lr": 1e-3})
    modules: list[str] = field(default_factory=list)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class EarlyStoppingConfig:
    # 監視する指標が patience 回続けて改善しなければ学習の停止
    use: bool = False
    patience: int = 10

    # 改善とみなす最小の変化
    min_delta: float = 0.0


@dataclass
class CheckpointConfig:
    # 監視する指標が最も良いモデルと, 最後のモデルを保存するかどうか
    save_best: bool = True
    save_last: bool = True

    # last.pt を保存するエポックの間隔 (最後のエポックは必ず保存)
    every_n_epochs: int = 1

    # best.pt にモデルの重みだけを保存するか (軽くなるが, 再開には使えない)
    best_weights_only: bool = False

    # last.pt にベストモデルの重みも入れるか (false にすると軽くなる)
    last_with_best: bool = True

    # last.pt と best.pt を学習するパラメータとバッファだけにするか
    trainable_only: bool = False

    # final_model.pt の代わりに, 変わった重みだけの trained_weights.pt を
    # 保存するか (読むのは load_trained_weights)
    final_trainable_only: bool = False


@dataclass
class EmaConfig:
    # 重みの指数移動平均 (EMA) の減衰率, null の場合は不使用
    decay: Optional[float] = None

    # バッファ (BatchNorm の統計量など) も平均するか
    use_buffers: bool = False


@dataclass
class InitWeightsConfig:
    # 学習を始める前にモデルに読む重みのファイル, null の場合は不使用
    path: Optional[str] = None

    # ファイルのキーのうち, 前置きを外して読むものの前置き
    source_prefix: str = ""

    # 外した後のキーの頭に足す前置き (モデルの一部に読む場合)
    target_prefix: str = ""

    # true の場合はモデルの全てのキーがそろい, 使わないキーも無いことが必要
    strict: bool = False


@dataclass
class TrainerConfig:
    # エポック数
    epochs: int = 100

    # ベストモデルの判定に使う指標と, 小さい方と大きい方のどちらが良いか
    monitor: Optional[str] = None
    mode: str = "min"

    # 監視する指標が最良値と同じ値の場合に比べる指標と, その向き
    monitor_tiebreak: Optional[str] = None
    monitor_tiebreak_mode: str = "min"

    # 勾配のノルムの上限, null の場合はクリッピングなし
    grad_clip_norm: Optional[float] = None

    # クリップ前の勾配のノルムを train/grad_norm として記録するかどうか
    log_grad_norm: bool = False

    # 学習後にベストモデルの重みに戻すかどうか, false の場合は最後の重みのまま
    restore_best: bool = True

    # 監視する指標でベストモデルを選ぶかどうか (GAN などでは false)
    select_best: bool = True

    # 検証時にも勾配を計算するかどうか (入力に対する微分を loss に使う場合など)
    valid_grad: bool = False

    # 検証の前に乱数を固定するシード, null の場合は固定なし
    valid_seed: Optional[int] = None

    # 検証するエポックの間隔 (検証したときだけベストモデルなどを判定)
    valid_every_n_epochs: int = 1

    # 学習の後に学習用データを推論モードで評価し直し, train_eval/ で記録するか
    eval_train: bool = False

    # true の場合は逆伝播とパラメータの更新を ML-Found ではなく step の中で実行
    manual_optimization: bool = False

    # 何バッチ分の勾配を貯めてから 1 回更新するか (1 の場合は毎バッチ更新)
    accumulate_grad_batches: int = 1

    # 計算の精度, fp32 か bf16 (bf16 は順伝播と loss を自動の混合精度で計算)
    precision: str = "fp32"

    # 学習を再開するチェックポイントのパス, null の場合は最初から学習
    resume_from: Optional[str] = None

    # 再開時に Scheduler の引数が config と違う場合に, どちらを使うか.
    # checkpoint は再開元の状態のまま, config は config の引数で作り直す
    resume_scheduler: str = "checkpoint"

    # 進捗バーを表示するかどうかと, エポックの中のバッチ単位の進捗バーも出すかどうか
    progress_bar: bool = True
    progress_bar_batches: bool = False

    # Early Stopping とチェックポイントの設定
    early_stopping: EarlyStoppingConfig = field(
        default_factory=EarlyStoppingConfig
    )
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    # 重みの指数移動平均 (EMA) の設定
    ema: EmaConfig = field(default_factory=EmaConfig)

    # 学習を始める前に読む重み (学習済みのモデルの一部など) の設定
    init_weights: InitWeightsConfig = field(
        default_factory=InitWeightsConfig
    )


@dataclass
class Config:
    # ML-Found が使う設定 (プロジェクト固有の設定は default に自由に追加)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    # 複数の Optimizer を名前付きで使う場合 (GAN など) の, 名前ごとの設定.
    # 空でない場合は optimizer と scheduler の代わり
    optimizers: dict[str, Any] = field(default_factory=dict)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
