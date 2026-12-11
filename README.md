# ML-Found

「機械学習を全て GUI 上で行う」うちの「モデルの学習・評価」の段階のライブラリ. PyTorch のモデルを config に従って学習させ, 実験ごとに記録を残す. 画面のアプリは [ML-Dashboard](https://github.com/victor-von-pooh/ML-Dashboard).

## できること

プロジェクト側で書くのは **データ**, **モデル**, **1 ステップの計算** の 3 つだけで, 実験管理と学習ループは ML-Found が担当する. ML-Found の対象は学習までで, 推論は ML-Inference が担当する.

- **default と experiment の 2 段の config**: default を基準とし, experiment には差分だけを書く. default に無い項目を experiment に書くとエラーになるので, default を壊さずに実験できる
- **実験の記録**: 実行ごとに `outputs/<名前>/<日付>/<時刻>/` を作り, 次のものを残す: config 全体, default との差分, git の commit id, 未コミットの変更の差分, 環境の情報 (OS, PyTorch, パッケージ)
- **ミニバッチ学習とフルバッチ学習の両対応**: DataLoader でも, グラフ全体のような 1 つのデータでも, 同じ書き方で学習できる
- **torch の Optimizer と Scheduler をそのまま使える**: クラス名と引数を config に書くだけで, `torch.optim` にあるものを使える. closure が必要な LBFGS も自動で見分ける. Scheduler には, 学習の始めの warmup (`scheduler.warmup_steps`, `warmup_ratio`) も書ける. 学習全体のステップ数に合わせて引数を自動で補うこと (`auto`) もできる. 自分で作って渡した Scheduler は `run.json` に記録する. GAN や Actor-Critic のように, モデルの部分ごとに別の loss と Optimizer で更新する場合は, 複数の Optimizer を書ける
- **ベストモデルと再開**: 監視する指標が最も良いモデルを保存し, 学習の最後にその重みに戻す. Early Stopping, 勾配クリッピング, チェックポイントからの再開にも対応する
- **重みの指数移動平均 (EMA)**: `trainer.ema.decay` に減衰率を書くだけで, EMA の重みで検証する. ベストモデルと `final_model.pt` も EMA の重みになる. EMA の状態はチェックポイントに含めるので, 再開しても途中で止めずに学習した場合と結果が一致する
- **大きな学習済みモデルの微調整**: 次の機能を config に書くだけで使える. 同じ設定で再開すれば, 途中で止めずに学習した場合と結果が一致する
    - 勾配の蓄積 (`trainer.accumulate_grad_batches`)
    - bf16 の混合精度 (`trainer.precision: bf16`)
    - 学習を始める前に, 重みの一部を名前の接頭辞を付け替えて読み込む (`trainer.init_weights`)
    - 凍結した重みを省いたチェックポイント (`trainer.checkpoint.trainable_only`)
- **パラメータが無いモデルも同じ形で実験できる**: パラメータを 1 つも持たないモデル (中心と精度行列をバッファに持ち, 距離で異常スコアを求めるモデルなど) では, Optimizer と Scheduler を作らずに検証の指標だけを計算する. `run.json`, `history.csv`, `final_model.pt` は他の実験と同じ形で残す (docs/DESIGN.md の「更新の手順」)
- **Lightning などに依存しない**: 素の PyTorch だけで書いている
- **強化学習と方策の書き出し (任意)**: Gymnasium の形の環境とのやり取りを loader として扱い, 同じ `Trainer` で方策を学習する. 学習した方策は, 安全上の制約 (行動の範囲, 止める条件, 範囲を外れたときの動き) と一緒に書き出せる
    - 評価で走らせた軌跡は, 1 ステップを 1 行とする表として `trajectories/` に書き出せる (`save_trajectory`. 既定では書かない). 表の列は, エピソードの番号, ステップ数, 観測, 行動, 報酬, 終了か打ち切りかの区別, 安全上の制約を確認した結果 (表の形は docs/FORMAT.md の「trajectories」)
    - 確率で行動を選ぶ方策で記録した軌跡 (行動を選んだ確率の列 `action_prob` がある表) から, 別の方策の良さを見積もれる (`estimate_policy_value`). 重点サンプリングを使うので, 環境を動かす必要はない
    - 再開すると環境の乱数と状態も戻るので, 途中で止めずに学習した場合と結果が一致する
- **実験の内容, 評価, 見本**: 次のものを実験の記録に書き, 後から読める
    - 何の実験かを表す `task.yaml` (`write_task`, `task_from_dataset`)
    - 学習の後に計算した, データ全体での評価 (`save_evaluation`, `load_evaluations`)
    - 入力, 予測, 正解を並べた見本 (`save_sample`, `load_samples`)
- **課題の型ごとの指標**: 次の指標は docs/DESIGN.md の決まりに従って計算する. 推論の段階 (ML-Inference) は, 同じ見本で同じ値になることを確認する
    - 異常の検知: 上位 K 件の precision, PR-AUC (`precision_at_k`, `average_precision`)
    - 効果の見積もり: Qini 曲線, Qini 係数, 上位 K 割での効果の差 (`qini_curve`, `qini_coefficient`, `uplift_at_k`)
    - 価格の最適化: 価格弾力性, 利益の比較 (`price_elasticity`, `profit_lift`)
    - 推薦: Recall@K, NDCG (`recall_at_k`, `ndcg_at_k`)
    - 需要の予測と発注: pinball loss, 発注の数から見込む損 (`pinball_loss`, `order_cost`). pinball loss には, 学習の loss に使う `PinballLoss` もある
- **追加の依存の案内**: 任意の機能ごとに, 必要なもの, 入っているかの確認の方法 (バージョンの下限があればバージョンも), 入れ方の一覧がある. 足りないものがあれば, 次にすることを案内して止まる. 対象の機能は, 強化学習, MuJoCo, ROS 2, CUDA, 生成した画像の FID, 他の段階のライブラリ (ML-EDA, ML-ModelControl, ML-Inference)

## どのアプリから使われるか

| 相手 | 使うもの |
| --- | --- |
| ML-Dashboard (学習・評価) | 実験のディレクトリ (config, 履歴, 進捗, 評価, 見本) の読み取り, config の確認, 学習の起動. 追加の依存の案内 (`describe_requirements`). Optimizer と Scheduler の登録簿 (`describe_optimizers`, `describe_schedulers`) |
| ML-Quest (問題の設定) | プロジェクトの形 (問題の設定から書き出す雛形は, この形で動く). 追加の依存の案内. Optimizer と Scheduler の登録簿 |
| ML-Inference (推論) | 実験のディレクトリにある, 学習した重みと config. 強化学習の方策パッケージ `policy/` (`policy.json`, `policy.pt`, 安全上の制約) |
| ML-ModelControl, ML-EDA | モデルの定義を実験の出力先にコピーする (`Experiment.model_spec_path`). データセットの説明を `task_from_dataset` で読む |

## 導入

ML-Found を使うプロジェクト (git のリポジトリ) に submodule として追加し, プロジェクトの仮想環境にインストールする.

```bash
cd NewProject
git init                      # まだ git のリポジトリでない場合
python -m venv .venv
source .venv/bin/activate
git submodule add https://github.com/victor-von-pooh/ML-Found.git ML-Found
pip install -e ./ML-Found
```

- Python 3.10 以上が必要
- PyTorch は, 先に [PyTorch の手順](https://pytorch.org/get-started/locally/) に従って環境 (CPU, CUDA) に合うバージョンを入れておくと, 大きなバージョンを入れ直さずに済む. 入れていない場合は `pip` が既定のバージョンを入れる (Linux では CUDA 付きの大きなバージョン)
- submodule にしない場合は `pip install "ml-found @ git+https://github.com/victor-von-pooh/ML-Found.git"` でも入る (PyPI には公開していない)
- 依存ライブラリは `torch`, `omegaconf`, `numpy`, `tqdm`, `matplotlib` で, インストール時に一緒に入る
- `-e` を付けてインストールすると, 実験ごとに ML-Found の commit id も記録される. 付けない場合はバージョン番号だけが記録される
- `examples/minibatch/` を動かす場合は scikit-learn も必要なので, `pip install -e "./ML-Found[examples]"` でインストールする. 例は `python ML-Found/examples/minibatch/train.py` (または `fullbatch`) で動く. 出力は例のディレクトリの `outputs/` にできる (ML-Found の `.gitignore` で除外している)
- `examples/cartpole/` と `examples/pendulum/` (強化学習) を動かす場合は Gymnasium も必要なので, `pip install -e "./ML-Found[rl]"` でインストールする (docs/DESIGN.md の「追加の依存」)

プロジェクトの `.gitignore` には `outputs/` を加えておく.
加えないと, 2 回目以降の実験で前回の出力が未コミットの変更として記録される.

開発する場合は, リポジトリをクローンしてインストールし, `pytest` でテストする (rl を入れない場合, CartPole と Pendulum のテストは飛ばす).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,examples,rl]"
pytest
python examples/minibatch/train.py   # fullbatch, anomaly, demand, cartpole, pendulum も同じ
python examples/minibatch/train.py --experiment configs/experiment/examples/ema.yaml   # EMA の重みで検証する例
```

任意の機能 (強化学習, MuJoCo, ROS 2, CUDA, 生成した画像の FID, 他の段階のライブラリ) に必要な追加の依存と, その入れ方は [docs/DESIGN.md](docs/DESIGN.md) の「追加の依存」にある.

## 使い方

### プロジェクトの構成

```
NewProject/
├── .gitignore                  # outputs/ を加える
├── ML-Found/                   # git submodule
├── configs/
│   ├── default/train.yaml      # 基準の config
│   └── experiment/train.yaml   # default からの差分. 差分が無くてもファイルは置く
├── outputs/                    # ML-Found が実験ごとに作る
└── train.py
```

`examples/` の例をコピーすると, そのまま動く状態から始められる.

| 例 | 中身 |
| --- | --- |
| `examples/minibatch/` | DataLoader でのミニバッチ学習 (wine の分類). `ema.yaml` は EMA の重みで検証する差分の config |
| `examples/anomaly/` | 異常の検知. 正常の行が多い合成の表を使い, 正常の行だけでオートエンコーダーを学習する. 検証データでの上位 K 件の precision と PR-AUC (`precision_at_k`, `average_precision`) を監視する. `save_evaluation` で, 指標の表, 異常スコアの分布の曲線, 異常スコアが上位の行の要約の表を書く |
| `examples/demand/` | 需要の予測と発注. 商品ごと, 日ごとの販売数 (合成) から, 予測期間の販売数の合計の分位点を学習し (`PinballLoss`), 検証データでの pinball loss を監視する. 品切れの損と売れ残りの損の比で決まる水準の分位点を, 発注の数とする. `order_cost` で, 決めた発注の数と, 前の期間と同じ数を発注した場合とで見込まれる損を比べ, 指標の表, 水準ごとの表, 行ごとの表を書く |
| `examples/fullbatch/` | グラフ全体を 1 つのデータとして学習するフルバッチ学習 |
| `examples/cartpole/` | CartPole を REINFORCE で学習し, 安全上の制約と一緒に方策を書き出す (`rl` が必要) |
| `examples/pendulum/` | Pendulum の連続値の行動を選ぶ方策を `ActorCriticStep` で学習し, 安全上の制約と一緒に書き出す (`rl` が必要) |

### config

default には ML-Found の項目とプロジェクト固有の項目を書く.
ML-Found の項目は, 書かなかったものが既定値になる.

```yaml
# configs/default/train.yaml
experiment:
  name: wine

optimizer:
  name: Adam
  params:
    lr: 0.001

trainer:
  epochs: 100

# プロジェクト固有の項目は自由に追加できる
model:
  hidden_dim: 32
```

データセットの場所を config の `data.dataset` に書くと, `start_experiment` が場所と中身の sha256 を `source.yaml` の `dataset` に記録する. sha256 は, ディレクトリなら中の `dataset.yaml` から, ファイル 1 つならそのファイルから求める. 後続の段階は, データセットを書き出し直した後に, この記録と比べて実験が古いかを判断できる (docs/DESIGN.md の「データセットの記録」).

モデルの定義 (ML-ModelControl の定義の YAML) を使う場合は, `model.spec` に定義の場所 (プロジェクトからの相対パス) を書く. 場所がプロジェクトの中の通常のファイルなら, `start_experiment` が実験のディレクトリに `model_spec.yaml` としてコピーし, 場所と中身の sha256 を `source.yaml` に記録する. プロジェクトの外のファイルとリンクはコピーせず, 外の場所は絶対パスで記録する (docs/DESIGN.md の「モデルの定義のコピー」).

モデルは, `model.spec` の場所ではなく, `start_experiment` が返す `experiment.model_spec_path` から組み立てることを勧める. これはコピーした `model_spec.yaml` の場所で, コピーしなかった場合は `None` になる. コピーから組み立てると, 記録した sha256 と学習に使った定義が一致する. 定義の中の相対パスの参照 (外部の重みなど) は元の定義の場所を起点に辿るので, 組み立てる関数には起点として `experiment.model_spec_source.parent` (元の定義のディレクトリ) を渡す.

```python
# 例: ML-ModelControl の build_model でコピーから組み立てる (コピーした場合.
# コピーしなかった場合は model_spec_path と model_spec_source が None)
model = build_model(
    experiment.model_spec_path, base_dir=experiment.model_spec_source.parent
)
```

experiment には default から変えたい項目だけを書く.

```yaml
# configs/experiment/train.yaml
optimizer:
  params:
    lr: 0.01
```

### 学習スクリプト

```python
from pathlib import Path

from torch import nn

from ml_found import Trainer, load_project_config, start_experiment


def step(model: nn.Module, batch: tuple, phase: str) -> dict:
    """
    1 バッチ分の loss と accuracy を求める関数 (引数と戻り値の説明は省略)
    """
    # 予測して loss を求める
    x, y = batch
    logits = model(x)
    ce = nn.CrossEntropyLoss()
    loss = ce(logits, y)

    # accuracy を求めて loss とまとめる
    acc = (logits.argmax(dim=1) == y).float().mean()
    outputs = {"loss": loss, "acc": acc}

    return outputs


# コマンドライン引数から config を読み込んで実験を開始する
project_dir = Path(__file__).resolve().parent
cfg, diff = load_project_config(str(project_dir))
experiment = start_experiment(cfg, diff, str(project_dir))

# model, train_loader, valid_loader はプロジェクト側で用意して学習する
# (データからモデルまで揃った形は examples/minibatch/train.py)
trainer = Trainer(model, experiment, step)
history = trainer.fit(train_loader, valid_loader)
```

`load_project_config(project_dir)` はコマンドライン引数を読む. `--experiment` で experiment の config を指定し, 「項目=値」で値を上書きする (順番は自由). experiment の相対パスはプロジェクトのディレクトリを起点に探し, 見つからない場合は実行した場所を起点に探す. `--experiment` を省くと `configs/experiment/train.yaml` を使う. ノートブックの中では `sys.argv` を読まず, 引数が無いものとして扱う (引数を渡す場合は `load_project_config(project_dir, ["trainer.epochs=10"])`).

```bash
# configs/experiment/examples/my.yaml は自分で作る差分の config の例
python train.py --experiment configs/experiment/examples/my.yaml trainer.epochs=10 optimizer.params.lr=0.05
```

次の説明は [docs/DESIGN.md](docs/DESIGN.md) にある: フルバッチ学習, 継承して細かく変える書き方, 複数の Optimizer, 検証の間隔, 再開, 大きな学習済みモデルの微調整, 実験の内容と評価と見本の書き方, 強化学習, 評価の軌跡の表, 記録した軌跡からの方策の価値の推定, config の項目の一覧, 出力のファイル.

## 文書

- [docs/DESIGN.md](docs/DESIGN.md): 今の設計と決まり. 他のリポジトリとの約束 (プロジェクトと実験のディレクトリ)
- [docs/FORMAT.md](docs/FORMAT.md): 他のリポジトリと受け渡すディレクトリ (プロジェクト, 実験) の形とバージョン
- [TODO.md](TODO.md): まだやっていないこと (優先度の順)
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
