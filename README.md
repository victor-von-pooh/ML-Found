# ML-Found

「機械学習を全て GUI 上で行う」うちの「学習・評価」の段階のライブラリ. PyTorch のモデルを config に従って学習させ, 実験ごとに記録を残す. 画面のアプリは [ML-Dashboard](https://github.com/victor-von-pooh/ML-Dashboard).

## できること

プロジェクト側で書くのは **データ**, **モデル**, **1 ステップの計算** の 3 つだけで, 実験の管理と学習ループは ML-Found が受け持つ. 推論は ML-Inference が受け持つ.

- **2 段の config**: default を基準にし, experiment には差分だけを書く. default に無い項目を experiment に書くとエラーになるので, default を壊さずに実験できる
- **実験の記録**: 実行ごとに `outputs/<名前>/<日付>/<時刻>/` を作り, config, default との差分, git の commit id と未コミットの差分, 環境の情報を残す
- **学習ループ**: ミニバッチ学習もフルバッチ学習も, 同じ書き方で学習できる. `torch.optim` の Optimizer と Scheduler は, config に名前と引数を書けば使える. ベストモデルの保存, Early Stopping, 再開, 重みの指数移動平均 (EMA), 勾配の蓄積, bf16 の混合精度にも対応する
- **評価と見本**: 学習の後に測った評価を実験に書き, 後から読める. 入力, 予測, 正解を並べた見本も同じように残せる. 異常の検知, 推薦, 需要の予測など, 課題の型ごとの指標も計算する
- **式で書く loss**: 小さくするもの, 満たす方程式, 守る条件を 1 行の式で書ける. 微分, 決めた場所での値, 複素数も使える. 式は構文を読んで計算し, Python のコードとしては実行しない
- **式の並びで書く学習**: 動かすもの (モデル, 求める値), 範囲, 途中の量, 繰り返し, 小さくする式, 測る式を config の `compose` に並べると, `ml_found.compose` の `train_composition` だけで学習できる. 方程式を解く, 計画や設計を求める, 2 つのモデルを競わせる, 学習済みの言語モデルを調整するなど, テンプレートの無い課題に使う. 学ぶものが無く, 書いた計算の答えを見る課題 (一番短い道を求める計算, 乱数を使う値段の計算など) も, 測る式 (`measures`) か学習の後に使う値 (`uses`) だけを並べれば, 学習を飛ばして 1 回計算し, 同じ形の実験に残す. 乱数を使う計算では, 乱数を変えて 5 回計算し, 値の幅も残す. 式で学習の進み具合 (`progress`, 0 から 1) を使うと, 難しさを順に上げたり, 途中で目標を切り替えたりできる. 求める値を順番 (`order`), 番号 (`choice`), するかしないか (`binary`), 整数 (`integer`) にするか, `search: true` と書くと, 勾配を使わずに試しながら探し, 同じ回数だけ無作為に試した結果と並べて残す. データの件と 1 つずつ対応する値 (画像 1 枚ごとの潜在変数など) も求められる. `each: true` と書けば, 行の数は学習用の件数から決まるので, `shape` には 1 件分の形だけを書く. 全ての件を一度に計算すると重い課題では, 件と一緒に小分けに渡し, その値の学習率だけを `config` より上げて学ぶ (何倍にしたかは学習の始めと結果に書く). 測った値の間の法則を知りたいときは, `models` の行に `formula: true` と書いて「f(x, z) = y」の形の式を並べると, データに合う式を形ごと探し, 長さごとに一番良かった式と誤差を並べて残す. 道の網や網の目のように頂点と辺でできたデータも, 番号ごとの合計や最小 (`sum_at`, `min_at`, `max_at`) で書け, 大きさの違うグラフを何枚かずつ渡せる. `uses` に学習の後に使う値の式 (戻した信号, 作った波形など) を書くと, テスト用のデータで計算した見本を図と表にして残す. 同じ値を新しいデータでも計算できるように, 定義と重みも残す (実験の `formulas/`). 式で作った値から元の量を当てる課題 (受けた電波から向きを当てるなど) では, `takes` に途中の名前を書くと, 使うときに, 計算する代わりに本当に測った値を渡せる形で残す. グラフの頂点ごとの値のように 1 件が何行かになる値は, 件と番号を付けた表にする. 表には, 測った分割の全ての件が並ぶ (図は始めの 4 件. 表も, 100 万マスを超えるときは始めの件だけ). `uses` の行に `rows` で名前の種類 (頂点, 辺など) を書き, `train_composition` の `row_names` にその名前を渡すと, どの行がどの頂点や辺の値かが名前で分かる. 試しながら探す課題では, 求めた値 (入れる物など) の横に, 件ごとのデータ (値段など) を並べた表にできる. 音の値は, 波の図のほかに WAV でも残す. もとの音, 求めた音, 比べる音を, 同じ件で聞ける. サンプリング周波数は, `train_composition` の `sample_rates` に音のデータの名前と一緒に渡す. 音のデータと長さの違う値や, 時刻の座標から音を作る式では, `uses` の行に `sound: 16000` のように書く. 台車が通った場所のような 2 列か 3 列の点の並びに `path: true` を付けると, 番号順の線の図のほかに, 縦横の比をそろえた道の形の図でも残す. 並べる値は同じ図に重ねる. 形だけでは順番の無い点の並びと見分けられないので, 書いた値だけを道とみなす. `chamfer` で比べる点の集まり (作った点群など) は順番が無いので, 線の図の代わりに, 点の位置を描いた図で残す. 比べる相手も, 点の数が違っても同じ図に重ねる. `columns: [横, 縦]` と書くと, 表と図の列にその名前が付く. 座標が 3 つの比べる式に `surface: true` を付けると, 式が決める立体の表面を, 影を付けた図と STL のファイルにして残す. 求めた密度の表やモデルの出力のように 3 つの軸を持つ配列でも同じように書け, 1 マスの大きさは `cell` で決める. 座標が 2 つの式や, 縦と横の 2 つの軸を持つ配列には `outline: true` を付けると, 平面の形の輪郭を, 中を塗った図と DXF (図面) のファイルにして残す. 図面では座標の 1 を 1 mm とみなすので, 単位が mm でない値は, 座標か `cell` を mm に直してから書く. 求める値に `rows` と `columns` で行と列の名前を付けると, 求めた値をその見出しの CSV で受け取れる. 順番 (`order`) と番号 (`choice`) の求める値に `names` で番号が指すものの名前を付けると, 答えの番号の横にその名前が並ぶ
- **計画や設計の探索**: 勾配の取れない費用の式でも, 順番, 整数, するかしないか, 番号, 連続の値の良い組を探す. 守る条件を付けられ, 同じ回数だけ無作為に試した結果と比べる
- **強化学習 (任意)**: Gymnasium の形の環境で方策を学習し, 安全上の制約と一緒に書き出す. 状態の動き, 行動, 報酬, 終わりの条件を config の `environment` に式で並べると, 環境のコードを書かずに学習できる. 学習の前に `ml_found.rl` の `environment_errors` で直す所を確認し, `make_formula_env` で環境を作る. 行動の範囲が -1 から 1 でないときは, 方策のモデルが平均を範囲に広げて返し, 範囲の半分の幅を `action_scale` に持つようにする
- **追加の依存の案内**: 任意の機能に足りないものがあれば, 入れ方を案内して止まる
- 素の PyTorch だけで書いていて, Lightning などには依存しない

## どのアプリから使われるか

| 相手 | 使うもの |
| --- | --- |
| ML-Dashboard (学習・評価) | 実験のディレクトリの読み取り, config の確認, 学習の起動 |
| ML-Quest (問題の設定) | プロジェクトの形. 問題の設定から書き出すテンプレートは, この形で動く |
| ML-Inference (推論) | 実験のディレクトリにある学習した重みと config, 強化学習の方策 |
| ML-ModelControl, ML-EDA | モデルの定義とデータセットの説明を実験に記録する. config に書いた式は, ML-ModelControl で計算する |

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
- config に書いた式で学習する場合 (`compose`) と, 式で環境を書く強化学習では ML-ModelControl も必要なので, `pip install "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git"` でインストールする
- `examples/cartpole/` と `examples/pendulum/` (強化学習) を動かす場合は Gymnasium も必要なので, `pip install -e "./ML-Found[rl]"` でインストールする

プロジェクトの `.gitignore` には `outputs/` を加えておく.
加えないと, 2 回目以降の実験で前回の出力が未コミットの変更として記録される.

開発する場合は, リポジトリをクローンしてインストールし, `pytest` でテストする (rl を入れない場合, CartPole と Pendulum のテストは飛ばす).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,examples,rl]"
pip install "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git"
pytest
python examples/minibatch/train.py   # fullbatch, anomaly, demand, cartpole, pendulum も同じ
python examples/minibatch/train.py --experiment configs/experiment/examples/ema.yaml   # EMA の重みで検証する例
```

任意の機能 (強化学習, MuJoCo, ROS 2, CUDA, 生成した画像の FID, 学習済みのモデル (transformers), 音声の読み込み, 他の段階のライブラリ) には, 追加の依存が要る. 機能ごとの入れ方は `describe_requirements()` が返す.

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
| `examples/fullbatch/` | グラフ全体を 1 つのデータとして学習するフルバッチ学習 |
| `examples/anomaly/` | 異常の検知 (正常の行だけでオートエンコーダーを学習する) |
| `examples/demand/` | 需要の予測と発注 (分位点を学習し, 発注の数から見込む損を比べる) |
| `examples/cartpole/`, `examples/pendulum/` | 強化学習の方策を学習し, 安全上の制約と一緒に書き出す (`rl` が必要) |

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

データセットの場所は `data.dataset` に, モデルの定義 (ML-ModelControl の定義の YAML) の場所は `model.spec` に書く. `start_experiment` は, データセットの場所と中身の sha256 を実験に記録する. モデルの定義は場所を記録し, プロジェクトの中のファイルなら実験のディレクトリにコピーして sha256 も記録する. モデルは, コピーした定義 `experiment.model_spec_path` から組み立てる.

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

`load_project_config(project_dir)` はコマンドライン引数を読む. `--experiment` で experiment の config を選び, 「項目=値」で値を上書きする.

```bash
# configs/experiment/examples/my.yaml は自分で作る差分の config の例
python train.py --experiment configs/experiment/examples/my.yaml trainer.epochs=10 optimizer.params.lr=0.05
```

## 文書

- [docs/FORMAT.md](docs/FORMAT.md): 他のリポジトリと受け渡すディレクトリ (プロジェクト, 実験) の形とバージョン
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
