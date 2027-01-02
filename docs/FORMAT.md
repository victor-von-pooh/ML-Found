# プロジェクトと実験のディレクトリの形

ML-Found が他のシステムと受け渡すファイルの形を定める.
他のシステムとは, 実験の結果を見る画面 (ML-Dashboard) や, 問題の設定と推論の段階を指す.
この形は ML-Found が守る約束で, ML-Found のコードを使わずに読み書きする側は, この文書に従う.

## バージョンの決まり

バージョンは整数で, `run.json`, `source.yaml`, `task.yaml`, `name.yaml`, `samples/index.json`, `trajectories/<名前>.json`, `trained_weights.pt`, `formulas/index.json`, `again/index.json` の `format_version` に書く.

- **`run.json` のバージョン**: 実験のディレクトリ全体のバージョンを兼ねる. バージョンが無いファイル (`history.csv`, `diff.yaml`, `progress.json`, `model_summary.csv` など) の形を変える場合は, `run.json` のバージョンを上げる
- **`source.yaml` のバージョン**: `source.yaml` の形だけのバージョン
- **`task.yaml` のバージョン**: `task.yaml` の形だけのバージョン. 後続の段階 (推論など) が, 実験のディレクトリの他のファイルとは別に読むので, 独自のバージョンがある. `evaluations/` はバージョンが無く, `run.json` のバージョンに従う. 新しいバージョンの読み方は, 下の「読む側」と違う (「task.yaml」の節)
- **`name.yaml` のバージョン**: 実験の名前のファイルの形だけのバージョン (今は 1). 名前は学習の後に外のシステムが何度でも付け直す. `run.json` のバージョンに従う形にすると, 名前を付け直すたびに `run.json` の形とそろえる必要が出るので, 独自のバージョンを持つ. 新しいバージョンの読み方は, 下の「読む側」と違う (「name.yaml」の節)
- **`samples/index.json` のバージョン**: 見本の一覧の形だけのバージョン (今は 2). 新しいバージョンの読み方は, 下の「読む側」と違う (「samples」の節)
- **`trajectories/<名前>.json` のバージョン**: 評価の軌跡の表 (`<名前>.csv`) と, その説明の形のバージョン (今は 1). 表は他の段階 (ML-EDA) が実験のディレクトリの他のファイルとは別に読むので, 独自のバージョンがある
- **`trained_weights.pt` のバージョン**: 学習で変わった重みだけのファイルの形のバージョン (今は 1). 重みだけを取り出して他の段階 (推論など) に渡すので, 独自のバージョンがある. 新しいバージョンは, 下の「読む側」と違い, 読まずにエラーにする (欠けた重みに気付かずに動かさないため)
- **`formulas/index.json` のバージョン**: 書いた式で学習した実験の, 新しいデータで計算できる値の一覧の形のバージョン (今は 1). 推論の段階が実験のディレクトリの他のファイルとは別に読むので, 独自のバージョンがある. 定義 (`formulas/<番号>.yaml`) の形は ML-ModelControl の定義のバージョンに従う. 新しいバージョンは, 下の「読む側」と違い, 読まずにエラーにする (違う値を答えとして出さないため)
- **`again/index.json` のバージョン**: 書いた式で学習した実験の, 値を求め直すのに要るものの一覧の形のバージョン (今は 1). `formulas/index.json` と同じ扱いにする. 解くときの設定 (`again/settings.yaml`) の形は, config の `compose` に従う
- **バージョンを変えない変更**: ファイル, 項目, 列を足す. 選択肢の値 (`task.yaml` の `output` や `target.origin.type`, 見本の `kind` など) を足す. 読む側は, 知らないファイル, 項目, 列を無視する. 知らない選択肢の値は分からないもの (`unknown` や `file` の扱い) として読み, それを根拠に断定しない
- **バージョンを変えない変更の例**: パラメータが無いモデルの実験では, `history.csv` に `train/` と `lr` の列が無く, `run.json` の `optimizers` は空のリストになる. `compose` に書いた計算を行うだけの実験では, 小さくする値が無いので `valid/loss` の列も無く, 測る式の値の列だけになる (`run.json` の `monitor` は始めの測る式の列で, 評価の表 `measures` に比べる相手の列は無い). `history.csv` の列はもともと実験ごとに違い (検証の無い実験には `valid/` が無いなど), 読む側は列の名前で読む. そのため, 一部の列が無い種類の実験を足しても, `run.json` のバージョンは 1 のままにする. `final_model.pt` が無くなるのも, 後から足した設定 (`trainer.checkpoint.final_trainable_only`) を true にした実験だけで, それ以外の実験の形は変わらないので, 同じく 1 のままにする
- **バージョンを上げる変更**: ファイル, 項目, 列を消す. 名前, 意味, 値の型を変える
- **読む側**: 知っているバージョンより新しいファイルは, 読める項目だけを使い, 新しいバージョンの ML-Found の出力であることを利用者に知らせる (読むのを止めない)
- `format_version` の無い `source.yaml` はバージョン 1 として読む (中身はバージョン 1 と同じ形). `format_version` の無い `samples/index.json` もバージョン 1 として読む

## プロジェクトの形 (バージョン 1)

プロジェクトは, ML-Found を使って学習するディレクトリ.

```
<プロジェクト>/
├── configs/
│   ├── default/
│   │   ├── train.yaml          # 必須. 基準の config
│   │   └── <名前>.yaml         # 任意. スクリプトごとの基準の config
│   └── experiment/
│       ├── train.yaml          # 必須. 既定の experiment の config (差分が無くても置く. `--experiment` を省くと使う)
│       └── ...                 # 任意. 差分の config (下の階層にも置ける)
├── train.py                    # 学習のスクリプト (複数あってよい)
└── outputs/                    # 実験のディレクトリ (experiment.output_dir)
```

- **見分け方**: `configs/default/train.yaml` があるディレクトリをプロジェクトとする
- **config の重ね方**: default に experiment を重ね, その上に「項目=値」の上書きを重ねる. experiment と上書きには, default にある項目だけを書ける. ただし Optimizer と Scheduler の引数 (`optimizer.params`, `scheduler.params`, `optimizers.<名前>.params`, `optimizers.<名前>.scheduler.params`) は, クラスを変えると必要な引数も変わるので, 自由に足せる
- **スクリプトの引数**: 学習のスクリプトは `load_project_config` で config を作り, `start_experiment` に渡す. そのため, どのスクリプトも次の形で起動できる (起動する場所はどこでもよい)

  ```bash
  python <スクリプト> [--experiment <experiment の config>] [項目=値 ...]
  ```

  `--experiment` の相対パスは, プロジェクトのディレクトリを起点に探し, 見つからない場合は実行した場所を起点に探す

- **スクリプトが複数ある場合**: 別の default を使うスクリプトの名付けは, 次の形を推奨する. スクリプト `train_<名前>.py` が `configs/default/<名前>.yaml` と `configs/experiment/<名前>.yaml` を使う (`load_project_config` の `default` と `experiment` に渡す). スクリプトの外からスクリプトの default を選ぶ側 (ML-Dashboard) は, 次の順に選ぶ
    1. スクリプトの本文に `configs/default/<名前>.yaml` が 1 種類だけ書かれていれば, そのファイル (本文は文字列を探すだけで, 実行しない)
    2. `configs/default/<名前>.yaml`, 次に `configs/default/train_<名前>.yaml`
    3. どれも無ければ `configs/default/train.yaml`

  experiment の既定も同じく, `configs/experiment/<名前>.yaml`, `train_<名前>.yaml`, `train.yaml` の順に選ぶ. 前の実験と同じ設定で起動し直す場合は, その実験の `source.yaml` の `default` を使う
- **ML-Found が書くもの**: ML-Found は実験のディレクトリの中だけに書く. 学習を外から止める `STOP` のファイルは, 外のシステムが実験のディレクトリに置く (下の「外から書くもの」)

## 実験のディレクトリの形 (バージョン 1)

1 回の学習で, `<output_dir>/<experiment.name>/<日付>/<時刻>/` を作る.
`experiment.output_dir` が相対パスならプロジェクトのディレクトリを起点にし, 絶対パスならプロジェクトの外も指せる.
`<日付>` は `YYYY-MM-DD`, `<時刻>` は `HH-MM-SS` で, どちらも学習したホストの地方時. 同じ秒に始めた実験には `HH-MM-SS_1` のように番号を付ける.

### ファイル

「fit を終えたとき」は, `fit` が `completed` か `stopped` (`STOP`, Early Stopping, `add_callback` の関数による停止) で終えたときを指す. エラー (`failed`) かキーボードの割り込み (`stopped`) で止まった実験には, このときに書くファイルが無い.

| ファイル | いつあるか | 中身 |
| --- | --- | --- |
| `config.yaml` | `start_experiment` の後 | 学習に使った config 全体. Scheduler の引数の `auto` などは, 学習を始めるときに補った値で 1 回書き換える |
| `diff.yaml` | `start_experiment` の後 | default から変えた項目. `trainer.epochs` のように `.` でつないだ名前ごとに, default の値 (`default`) と変えた後の値 (`experiment`. 上書きも含む). 片方にしか無い項目 (足した Optimizer の引数など) では, 無い側の値を `<未定義>` という文字列で表す |
| `source.yaml` | `start_experiment` の後 | 起動のしかた (下の「source.yaml」) |
| `train.log` | `start_experiment` の後 | 人が読むログ. 形は決めない. 学習中と失敗した実験の指標は, ここからしか分からない |
| `run.json` | `fit` を始めたとき. `Trainer` の作成や `fit` の外のエラーで止まった場合も書く | 実験の状態 (下の「run.json」). ノートブックの中のエラー, `sys.exit()`, メインでないスレッドのエラーで止まった場合は無いことがある |
| `progress.json` | 学習中だけ | 進捗 (下の「progress.json」). 学習を終えると消す |
| `heartbeat.json` | fit を終えたときから (学習後の処理の間) | 学習後の処理のハートビート (下の「heartbeat.json」). 学習後の処理を終えても残す. 同じ `Trainer` で `fit` を呼び直すと消す |
| `model_summary.csv` | エポックのループに入る直前 (設定の確認と, 再開のための復元の後) | パラメータとバッファの一覧 (下の「model_summary.csv」). それより前に止まった実験には無い |
| `history.csv` | fit を終えたとき (記録が 0 件でも見出しは書く) | エポックごとの記録 (下の「history.csv」) |
| `final_model.pt` | fit を終えたとき. `trainer.checkpoint.final_trainable_only` が true の実験では書かず, 代わりに `trained_weights.pt` を書く | 最終の重み (`state_dict`, cpu のテンソル). `config.yaml` の `trainer.ema.decay` が null でない実験では, 重みの指数移動平均 (EMA) の重み (名前と形は学習したモデルと同じ). `trainer.precision` と `trainer.checkpoint.trainable_only` に関わらず, 全ての重みを含む (型はモデルの重みのままで, bf16 の混合精度でも変わらない) |
| `trained_weights.pt` | fit を終えたとき. `config.yaml` の `trainer.checkpoint.final_trainable_only` が true の実験だけ | 最終の重みのうち, 元のモデルから変わったもの (下の「trained_weights.pt」) |
| `<指標>_curve.png`, `lr_curve.png`, `lr_<名前>_curve.png` | fit を終えたとき (記録が 1 件以上) | 学習曲線 |
| `lr_steps.csv`, `lr_steps.png` | fit を終えたとき (`scheduler.interval: step` で, 更新が 1 回以上の場合) | 更新ごとの学習率. 列は `step`, `epoch`, `lr` (名前付きの Optimizer では `lr_<名前>`) |
| `best.pt`, `last.pt` | 設定による | チェックポイント. 中の形は決めない (ML-Found で読む). `config.yaml` の `trainer.checkpoint.trainable_only` が true の実験では, 学習しないパラメータの重みを含まない |
| `git_diff.patch` | 未コミットの変更がある場合 | commit id からの差分 |
| `model_spec.yaml` | `start_experiment` の後. config の `model.spec` の場所にプロジェクトの中の通常のファイル (16 MiB まで) があり, コピーできた場合 (再開した学習でもコピーする) | 学習に使ったモデルの定義 (ML-ModelControl の定義の YAML) のコピー. 中身は変えない. コピーしたかどうかと中身の sha256 は `source.yaml` の `model_spec` に書く |
| `task.yaml` | 任意. config の `task` か `write_task` で書いた場合 | 何の実験か (下の「task.yaml」). 役割, 出力の意味, 正解の出どころ, 作り方 |
| `evaluations/<名前>.json` | 任意. `save_evaluation` で書いた場合 | データ全体の評価の表 (下の「evaluations」) |
| `samples/` | 任意. `save_sample` で書いた場合 | 見本の出力と一覧 `samples/index.json` (下の「samples」) |
| `policy/` | 任意. 強化学習の方策を `export_policy` で書き出した場合 | 方策パッケージ (下の「方策パッケージ」). 独自のバージョンがある |
| `name.yaml` | 任意. 外のシステムが実験に名前を付けた場合 | 実験の名前 (下の「name.yaml」). 独自のバージョンがある. 学習のスクリプトと ML-Found の学習は書かない |
| `trajectories/<名前>.csv`, `trajectories/<名前>.json` | 任意. 強化学習の評価の軌跡を `save_trajectory` で書いた場合 | 1 ステップを 1 行とする軌跡の表と, その説明 (下の「trajectories」). 独自のバージョンがある |
| `formulas/` | 任意. 書いた式で学習した実験 (config の `compose`) で, 学習の後に使う値 (`compose.uses`) がある場合 | 使う値ごとの, 新しいデータで計算するための定義と重み (下の「formulas」). 独自のバージョンがある |
| `again/` | 任意. 書いた式で学習した実験で, 求める値 (`compose.unknowns`) がある場合 | 求めた値を, 新しい測定や条件から求め直すのに要るもの (下の「again」). 独自のバージョンがある |

- `task.yaml`, `name.yaml`, `evaluations/`, `samples/`, `trajectories/`, `formulas/`, `again/` は任意のファイル. 書かなかった実験には無い. 読む側は, 無い場合を「分からない」として扱う (`name.yaml` は「名前が無い」)
- プロジェクトは, 実験のディレクトリに自分のファイル (生成した画像, 問題の設定のコピーなど) を足してよい. 読む側は, 知らないファイルを無視する. 学習曲線とプロジェクトの画像は, 上の名前で見分ける
- プロジェクトは, 学習の後に `model_spec.yaml` を同じ名前で作るか, 書き直してもよい (学習のスクリプトが自分で定義をコピーする場合). そのときの中身は `source.yaml` の `sha256` と合わないことがある. そのため読む側は, 学習を始めたときの定義かどうかを, ファイルがあるかではなく `source.yaml` の `model_spec` の `status` と `sha256` で見分ける
- 読む側が書きかけのファイルを読まないように, ML-Found は一時ファイル (`*.tmp`, `.run.json.*.tmp` など) に書いてから置き換える. 一時ファイルが一瞬見えることがあるが, 読む側は無視する

### trained_weights.pt

学習済みの大きなモデルの一部だけを学習したときに, 学習で変わった重みだけを残すファイル. `torch.load` で読む辞書で, 使うときは学習したときと同じ元のモデルに重ねる.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形のバージョン (1) |
| `model` | 辞書 | 残した重み. 名前と値は `final_model.pt` の `state_dict` と同じで, 省いたものだけが無い |
| `omitted` | 辞書 | 省いた重みの名前ごとの記録. `shape` (形のリスト), `dtype` (`torch.bfloat16` などの文字), `sha256` (値を行優先で並べたバイトの sha256) |

- 省くのは, 学習を始める前に凍結していて (`requires_grad` が偽), 値が最後まで変わらなかったパラメータだけ. バッファ, `trainer.init_weights` で読んだ重み, 途中で学習した重みは残す
- 読む側は, `model` と `omitted` を合わせた名前が, 重ねるモデルの重みの名前と同じことを確かめる. 足りない名前を無視して読むと, 初期値のままの重みで動く
- 元のモデルが違っても名前と形は同じことがある. 読む側は `omitted` の `sha256` で, 学習したときと同じ重みかを確かめる
- LoRA の強さ (`lora_alpha`) のように重みに入らない設定は, 学習したときと違っていてもこのファイルからは分からない

### source.yaml

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形式のバージョン (1) |
| `script` | 文字か null | 実行したスクリプト |
| `default` | 文字か null | default の config |
| `experiment` | 文字か null | experiment の config |
| `overrides` | 文字のリストか null | 「項目=値」の上書き (書いた文字のまま) |
| `model_spec` | 辞書か null | モデルの定義 (config の `model.spec`) のコピーの記録 (下). config に `model.spec` が無い, 空, 文字でない, 参照を解決できない場合は null |
| `dataset` | 辞書か null | データセット (config の `data.dataset`) の記録 (下). config に `data.dataset` が無い, 空, 文字でない, 参照を解決できない場合は null |
| `job` | 文字か null | 実験を作ったジョブの識別子 (下). 環境変数 `ML_FOUND_JOB_ID` の値で, 無い場合は null |

- パスは, プロジェクトの中ならプロジェクトからの相対パス (区切りは `/`), 外なら絶対パス. 外のパス (画面で書き換えた config を置いた場所など) は, 後で消えていることがある
- null は分からないことを表す (ノートブックの中, `load_config` などを通らずに作った config など)
- `model_spec` の欄は次の 3 つ
    - `path` (文字): config の `model.spec` の場所. 書いた相対パスはプロジェクトを起点に解決する (`~` はホームに展開). 記録する形は他のパスと同じく, プロジェクトの中ならプロジェクトからの相対パス (区切りは `/`), 外なら絶対パス. リンクは辿らずに書き, `..` と `.` は消して正規化する. ただしリンクの後の `..` で `link` にした場合 (`extlink/../m.yaml`) と `invalid` の場合は書いた文字のまま. プロジェクトの中の絶対パスと, リンクを通したプロジェクトの場所 (macOS の `/tmp` など) から書いた絶対パスは, プロジェクトからの相対パスにする
    - `status` (文字): `copied` (`model_spec.yaml` にコピーした), `missing` (ファイルが無い. `..` の直前が無いかディレクトリでない場合 (`nosuch/../m.yaml`) も), `outside` (プロジェクトの外を指す), `link` (場所か途中のディレクトリがシンボリックリンク), `not_file` (ディレクトリ, FIFO など通常のファイルでない. 末尾が区切りの `m.yaml/` と `m.yaml/.` も), `unreadable` (権限などで読めない), `too_large` (16 MiB を超える), `invalid` (場所として読めない書き方. `path` は書いた文字のまま), `write_failed` (読めたが実験のディレクトリに書けなかった). 読む側は知らない値を, コピーしていないものとして読む. 再開した学習 (`config.yaml` の `trainer.resume_from`) でもコピーする
    - `sha256` (文字か null): コピーした中身の SHA-256 (16 進の小文字). `copied` の他は null
- `model_spec` が無い `source.yaml` (この欄が無かったバージョンの ML-Found が書いたもの) は, コピーしたかどうか分からないものとして読む
- `dataset` の欄は `model_spec` と同じ 3 つ. 学習に使った時点のデータセットの記録で, 後続の段階は, データセットを書き出し直した後に実験が古いかを判断するために使う
    - `path` (文字): config の `data.dataset` の場所. 書き方は `model_spec` の `path` と同じ (プロジェクトの中なら相対パス, 外なら絶対パス)
    - `status` (文字): `hashed` (sha256 を求めた), `missing` (場所が無い. または場所がディレクトリで, 中に `dataset.yaml` が無い), `not_file` (`dataset.yaml` かファイル 1 つの場所が通常のファイルでない. 末尾が区切りの `table.csv/` も), `unreadable` (権限などで読めない), `invalid` (場所として読めない書き方, プロジェクトの場所を解決できない場合, リンクの後の `..` (`link/../d`). リンクの後の `..` のときだけ `path` は正規化せずに書いた文字のまま. `..` の直前が無いかディレクトリでない場合は `missing`). 読む側は知らない値を, 記録が無いものとして読む
    - `sha256` (文字か null): 場所がディレクトリなら中の `dataset.yaml`, ファイルならそのファイル (`dataset.yaml` が無いファイル 1 つのデータセット) の中身の SHA-256 (16 進の小文字). `hashed` の他は null
- `dataset` が無い `source.yaml` (この欄が無かったバージョンの ML-Found が書いたもの) は, データセットが分からないものとして読む. 欄を足しただけなので `format_version` は 1 のまま (「バージョンを変えない変更」)
- `job` は, 実験を作ったジョブの識別子. 学習・評価の段階 (ML-Dashboard) が, 環境変数 `ML_FOUND_JOB_ID` で渡す. 推論の段階が, 推論の結果から元のジョブをたどるために使う
    - 同じプロセスで最初に呼ばれた `start_experiment` のときだけ書く. `source.yaml` を書けた後に環境変数から消すので, 2 つ目以降の実験と, 消した後に起動するプロセスには渡らない (1 つのジョブが実験を 2 つ以上作るとき, 別の実験に同じ識別子を書かないため). 2 つ目以降の実験は null. 消す前に学習のスクリプトが起動したプロセスには渡る
    - `start_experiment` が読んだ後に環境変数から消すので, 後で値が必要なときは `source.yaml` の `job` を読む (config の `${oc.env:ML_FOUND_JOB_ID}` や, スクリプトが後で環境変数を読む場合は値が無い)
    - 環境変数の値が無いか, 識別子の形 (`0`〜`9` と `a`〜`f` を使った 12 桁の 16 進数. 学習・評価の段階がジョブに付ける識別子と同じ形) に合わない場合は null. 形に合わない値も環境変数からは消す
    - 学習・評価の段階を通さずに学習を動かした場合は, シェルに環境変数が無ければ null
- `job` が無い `source.yaml` (この欄が無かったバージョンの ML-Found が書いたもの) は, null と同じに扱う. 欄を足しただけなので `format_version` は 1 のまま (「バージョンを変えない変更」)
- `trainer.resume_from` で前の実験を再開すると, `start_experiment` は新しい実験のディレクトリを作る. そのため, 新しい実験の `job` には再開したジョブの識別子が入り, 再開元の実験の `job` は変わらない

### run.json

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形式のバージョン (1) |
| `status` | 文字 | `running`, `completed`, `stopped`, `failed` のどれか |
| `pid`, `hostname` | 整数, 文字 | 学習のプロセスと, 動かしたホスト |
| `started_at`, `updated_at`, `finished_at` | 文字か null | タイムゾーン付きの ISO 8601 の時刻 |
| `duration_sec` | 数か null | 所要時間 (秒) |
| `progress_unit` | 文字 | 進み具合を数える単位. `epochs` か `items` (件数). 無い場合は `epochs` |
| `planned_epochs`, `completed_epochs`, `start_epoch` | 整数 | 予定のエポック数, 終えたエポック数, 始めたエポック |
| `monitor` | 文字か null | 監視する指標. `fit` を始める前に止まった実験では, config に書いた値 (書かなければ null) |
| `mode` | 文字 | 監視する指標の向き (`min` か `max`) |
| `select_best` | 真偽値 | ベストモデルを選ぶか |
| `best_epoch`, `best_value` | 整数と数か null | ベストのエポックと値. まだ無い場合と, ベストモデルを選ばない場合は null |
| `early_stopped_epoch` | 整数か null | Early Stopping で止めたエポック |
| `final_weights` | 文字か null | `final_model.pt` か `trained_weights.pt` の重み. `best` (ベストモデル), `last` (最後のエポック), `partial` (途中で止めたエポックの途中まで), `begin` (値を直接求める課題で, 学習しても良くならず, 学習を始めた解に戻したもの), `finished` (値を直接求める課題で, 学習の後に LBFGS で仕上げた値) |
| `seed` | 整数か null | 乱数のシード |
| `device` | 文字 | 学習したデバイス |
| `optimizers` | リストか null | Optimizer ごとの辞書. `name` (名前付きの Optimizer の名前, 1 つの場合は null), `optimizer` (クラスの名前), `modules` (その Optimizer が更新する部分の名前のリスト, 1 つの場合は null), `scheduler` (クラスの名前, 使わない場合は null), `scheduler_params` (Scheduler の主な引数の辞書, 使わない場合は null. 下の「Scheduler の引数」). `Trainer` を作れなかった場合は null. パラメータが無いモデルでは空のリスト |
| `units` | 辞書か null | 値を直接求める課題で, 範囲の無い求める値の名前から, 1 として動かした大きさ. 1 回の更新で動く幅は, 学習率にこの大きさを掛けたもの. 大きさを 1 から変えた値だけを並べ, 1 つも無ければ null |
| `standardized` | リストか null | 式を config に書いて学習した課題 (`compose`) で, モデルの入口と出口で大きさをそろえる値ごとの辞書. `model` (モデルの名前), `place` (渡す値は input, 答えは output), `value` (渡す値か, 答えを出すモデルを呼ぶ式), `used` (そろえたか), `mean` と `scale` (平均と, 割る数. 渡す値は平均を引いてから割り, 答えは掛けてから平均を足す. 答えは割った後の幅が 1/2 になるようにするので, `scale` は幅の 2 倍. 列ごとに違うので, 一番小さい数と大きい数の 2 つ. 大きさが 1 ほどの列は 0 と 1. 測れなければ null), `reason` (そろえない理由の文. そろえたら null). 大きさが 1 ほどの値は並べない. ほかの学習では null |
| `error` | 文字か null | 止まった原因のエラー |

- `monitor`, `mode`, `select_best` は, 学習で使った値. 式を config に書いた課題 (`compose`) では, 書いていなければ ML-Found が課題を見て決めることがあり, 決めた値は `config.yaml` には書かない. 選び方を知りたいときは `run.json` を読む
    - 更新のたびに乱数を引き直し, 検証用のデータを分けない課題では, 学習の間は `select_best` が true で, 最後の時点を答えにすると決めた学習の終わりに false に変わる (`best_epoch` と `best_value` も null に戻る)
- 学習のループを使わない処理 (`track_run`) は 1 エポックの学習と同じ形で書く. `progress_unit` は `items`, `planned_epochs` は 1, `select_best` は false で, ベストモデルと Optimizer の項目は null. `progress.json` の `batch` と `total_batches` は, 終えた件数と全体の件数
- **Scheduler の引数** (`scheduler_params`): config から作った Scheduler も, 自分で作って `Trainer` に渡した Scheduler も, 同じ形で書く. 値は学習を始めるときのもの
    - **元にする値**: Scheduler の状態 (`state_dict()`) を, 状態の名前のまま書く. 学習の進捗で変わる値 (`last_epoch`, `CyclicLR` 以外の `base_lrs`, ReduceLROnPlateau の `best` など), 内部の値, 他の引数から決まる値 (ReduceLROnPlateau の `mode_worse`, `default_min_lr`) は除く
    - **名前を変えて持つ引数**: 状態での名前で書く (`OneCycleLR` の `epochs` と `steps_per_epoch` は `total_steps`, `pct_start` は `_schedule_phases` の区切りのステップ, `anneal_strategy` は `_anneal_func_type`, `CyclicLR` の `max_lr` は `max_lrs`, `base_lr` は `base_lrs`)
    - **Optimizer に書き込む値**: `OneCycleLR` の `max_lr`, `min_lr`, `base_momentum`, `max_momentum` を, パラメータグループごとのリスト `groups` に書く
    - **渡した関数**: `LambdaLR` と `MultiplicativeLR` の関数はリスト `lr_lambdas` に, `CyclicLR` の自分の `scale_fn` は `scale_fn` に書く. 関数は名前の文字列で書く (無名の関数は `<lambda>`, 名前が無いオブジェクトはクラスの名前). `functools.partial` は `{"function": 元の関数, "args": 固定した位置の引数のリスト, "keywords": 固定した名前付きの引数の辞書}` (transformers の `get_linear_schedule_with_warmup` の `num_warmup_steps` と `num_training_steps` は `keywords` に入る)
    - **中に Scheduler があるもの** (`SequentialLR`, `ChainedScheduler`): `schedulers` に, 中の Scheduler ごとに `{"scheduler": クラスの名前, "params": 同じ形の辞書}` を並べる. `SequentialLR` は区切り `milestones` も書く
    - **JSON に書けない値**: 回数の辞書 (`MultiStepLR` の `milestones`) は小さい順の並び (同じ値は回数だけ並べる). 無限大と非数は `"inf"`, `"-inf"`, `"nan"` と書く. 数でも文字列でもない値は, その文字列表現で書く
- `running` のまま残った実験の多くは, プロセスが強制終了されたもの (`fit` も `track_run` も使わずに学習した場合も `running` のまま残る). 同じホストなら `pid` で, 別のホストからは `progress.json` の `updated_at` で見分ける

### progress.json

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `phase` | 文字 | 今のフェーズ (`train`, `train_eval`, `valid`) |
| `epoch`, `total_epochs` | 整数 | 今のエポックと予定のエポック数 |
| `batch`, `total_batches` | 整数, 整数か null | エポックの中で終えたバッチの数と総数 (分からない場合は null) |
| `stage` | 文字 | フェーズの中の段階. `batches` (バッチを回している) か `epoch_end` (エポックの終わりの処理 `on_epoch_end` を継承した場合だけ, その間. FID など高価な評価が入りうる). 処理を終えると `batches` に戻す. 無ければ `batches` と読む (バージョン 1 のファイルにも無い場合がある). `add_callback` の関数の処理の間は `epoch_end` にならない |
| `elapsed_sec` | 数 | 経過時間 (秒) |
| `updated_at` | 文字 | 更新した時刻 (タイムゾーン付きの ISO 8601). 1 秒以上の間隔で上書きする |

### heartbeat.json

学習のスクリプトは, `fit` を終えた後も同じプロセスで, 評価や推論パッケージの書き出しなどの処理 (学習後の処理) を続ける. その間に書き直す約束のファイルが他に無いので, 動いていることを示すハートビートをこのファイルに書く.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `state` | 文字 | `running` (学習後の処理の間) か `ended` (学習後の処理を終えた) |
| `pid`, `hostname` | 整数, 文字 | 書いているプロセスと, 動かしたホスト (`run.json` と同じもの) |
| `beat` | 整数 | 書くたびに 1 ずつ増える連番 (最初は 1) |
| `interval_sec` | 数 | ハートビートを書く間隔 (秒. 今は 10) |
| `started_at`, `updated_at` | 文字 | 学習後の処理を始めた時刻と, 最後に書いた時刻 (タイムゾーン付きの ISO 8601) |
| `ended_at` | 文字か null | 学習後の処理を終えた時刻. `running` の間は null |

- **書く場所**: `progress.json` とは別のファイルにする. `progress.json` は学習中の進捗で, 学習を終えると消す約束のため
- **始まり**: `fit` が `completed` か `stopped` で終えたとき (`run.json` を書いた後) に, `running` として書く. エラーかキーボードの割り込みで `fit` が止まった場合は書かない
- **間隔**: 学習後の処理の長さに関わらず, 学習のプロセスの中の別のスレッドが `interval_sec` ごとに書き直す. 毎回一時ファイルに書いてから置き換えるので, `beat`, `updated_at`, ファイルの更新時刻が変わる. i-node は前の番号が再利用されることがあるので, 変化の手がかりにしない. Python のスレッドで書くので, GIL を離さない重い処理が 1 つ続く間は遅れることがある
- **終わり**: 次のどれかで `ended` を書き, 書き直しを止める. ファイルは消さずに残す (ハートビートを書かない ML-Found の実験と, 学習後の処理を終えた実験を見分けるため)
    - プロセスが普通に終わったとき (スクリプトの終わり, `sys.exit()`, 処理されなかったエラー, キーボードの割り込み)
    - スクリプトが `trainer.end_post()` を呼んだとき
    - 同じプロセスで次の `start_experiment` か `fit` を始めたとき. 同じ `Trainer` で `fit` を呼び直した場合は, その実験の `heartbeat.json` を消す (学習中は `progress.json` が進捗を表すため)
- **止まった場合**: 次の場合は, `ended` を書かないまま `running` で書き直しが止まる. 読む側からは止まったように見える
    - プロセスが強制終了された場合 (SIGKILL, 既定の扱いの SIGTERM など)
    - `multiprocessing.Process` の子のように `os._exit` で終わるプロセスの中で `fit` を呼んだ場合 (`atexit` を通らないため)
- **止まったとみなす目安**: `state` が `running` のまま, `beat` が `interval_sec` の 6 倍 (今は 60 秒) 以上変わらなければ, 学習後の処理が止まったとみなす. 6 倍にするのは, GIL を離さない重い処理やディスクの遅れで書き直しが遅れても, 止まったと誤らないための余裕
- **`ended` の意味**: 学習後の処理を終えてハートビートを止めたことだけを表し, 学習後の処理の成否を表さない (処理されなかったエラーで終わった場合も `ended`). 成否はプロセスの終了コードで見る
- **並行の Trainer**: 同じプロセスで Trainer を並行に動かすと (スレッドで 2 つの `fit` を動かすなど), 一方の `start_experiment` か `fit` を始めた時点で, もう一方のハートビートが `ended` になる. ハートビートは, 1 つのプロセスにつき 1 つの学習後の処理を表すため
- 無い場合: `fit` を終えていない, `fit` を使わずに学習した, またはハートビートを書かない ML-Found の実験. 読む側は, 学習後の処理の状態を分からないものとして扱う

### model_summary.csv

| 列 | 中身 |
| --- | --- |
| `name` | パラメータかバッファの名前 (`state_dict` のキー) |
| `kind` | `parameter` か `buffer` |
| `module` | 持っている層のクラスの名前 |
| `shape` | 形. 次元を `x` でつなぐ (`16x4`. 0 次元は空) |
| `dtype` | 型 (`float32` など. `torch.` を除いたもの) |
| `numel` | 要素数 |
| `requires_grad` | 学習するか (`True` か `False`) |
| `same_as` | 同じ重みを共有している場合は最初の名前. 共有していなければ空 |

### history.csv

1 行が 1 エポック. 列は `epoch` (1 から) と, 次のもの.

- `train/<指標>`, `valid/<指標>`, `train_eval/<指標>` (学習用データを推論モードで評価し直した値). `train/grad_norm` と `train/grad_norm_<名前>` は勾配のノルムに使う名前
- `lr` (エポックを始めた時点の学習率. 名前付きの Optimizer では `lr_<名前>`). パラメータが無いモデルでは, `train/` と `lr` の列は無い
- `step` が `extra` で返した値 (名前に `/` を含まない)

指標の名前と数はプロジェクトによって違う. 値の無いところは空. 検証の間隔 (`trainer.valid_every_n_epochs`) が 2 以上の場合, 検証しないエポックの `valid/` と `train_eval/` の値は空 (列は最初に現れた順なので, それらの列が `lr` などの後に来ることもある. 読む側は列の名前で読む).

### task.yaml

何の実験かを書く. 指標が何との一致を測っているかを, 実験のディレクトリだけから読めるようにするため. たとえば正解が今ある処理の出力なら, 測れるのはその処理との一致で, モデルはその処理を超えられない. 値の名前は, 問題の設定 (ML-Quest) とデータの書き出し (ML-EDA の `dataset.yaml` のバージョン 2 と 3) の名前をそのまま使う. 全ての項目を書き, 分からない値は null にする.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形式のバージョン (1) |
| `role` | 文字か null | 役割. `predict` (予測), `generate` (生成), `rank` (ランキング), `group` (クラスタリング), `effect` (効果の見積もり) |
| `output` | 文字か null | 出力の形. `class`, `value`, `distribution`, `position`, `region`, `boxes`, `shape`, `text`, `structured`, `segments`, `image`, `table`, `audio`, `array`, `ranking`, `cluster`, `effect` (ML-Quest の出力の形), `action` (続けて選ぶ行動. 強化学習の方策) |
| `what` | 文字か null | 出力の意味 (何を出すか. 人が読む文) |
| `target` | 辞書 | 正解. `kind` (正解の種類. `mask`, `point_cloud`, `column` など. 方策は `reward` (環境の報酬) を推奨. 文字か null), `origin` (正解の出どころ. 下) |
| `method` | 文字か null | 作り方. `rule` (規則), `pretrained` (学習済みのモデルをそのまま), `head` (学習済みの特徴の上に頭だけ学習), `partial` (一部を微調整), `finetune` (全体を微調整), `scratch` (一から学習) |
| `base` | 辞書 | 元にしたもの. `experiment` (元にした実験のディレクトリ), `weights` (元にした重みの名前か場所. Hugging Face のモデルの名前など, 書いた文字列のまま). どちらも文字か null. `scratch` では両方 null |
| `dataset` | 辞書 | 学習に使ったデータセット. `path` (ML-EDA が書き出したディレクトリ), `name`, `format_version` (その `dataset.yaml` のバージョンで, 1 以上の整数. バージョン 1 (正解が列), 2, 3 がある). どれも null のことがある |

`target.origin` の欄 (ML-EDA の `dataset.yaml` のバージョン 2 と 3 の `target.origin` と同じ).

| 欄 | 型 | 中身 |
| --- | --- | --- |
| `type` | 文字 | `process` (今ある処理の出力), `annotation` (人が付けた), `measurement` (測った), `synthetic` (作った正確な正解), `environment` (環境の報酬. シミュレータなど. ML-EDA の `dataset.yaml` には無い値), `self` (学んだデータそのものが正解. 生成や入力の再構成など. ML-EDA の `dataset.yaml` には無い値), `none` (正解が無い. クラスタリングなど, 正解を使わずに学ぶ実験で使う. ML-EDA の `dataset.yaml` には無い値), `unknown` (分からない. 既定) |
| `name` | 文字か null | 正解を作った処理 (かツール) の名前 |
| `settings` | 任意か null | その処理の設定 |

- パス (`base.experiment`, `dataset.path`) は, `source.yaml` と同じく, プロジェクトの中ならプロジェクトからの相対パス (区切りは `/`), 外なら絶対パス
- 読む側は, `target.origin.type` が `process` なら「指標はその処理との一致を測り, その処理を超えられない」, `annotation` なら「付けた人との一致」, `environment` なら「環境の報酬で測る. 実機での結果は別に確認する」, `self` なら「学んだデータそのものが正解. 指標は学んだデータとの近さを測る」, `none` なら「正解は無い (クラスタリングなど)。指標は正解との一致ではなく、グループがどれだけまとまっているかなどを測る。」と指標の横に書く (ML-Found の `describe_origin` が文を返す). 知らない値は `unknown` として説明する
- **方策の実験の例**: `role: effect`, `output: action`, `target.kind: reward`, `target.origin.type: environment`, `target.origin.name` に環境の名前 (`CartPole-v1` など), `method: scratch`. 方策は問題の設定 (ML-Quest) で効果の見積もりとして扱うので, `role` は `effect` にする
- **`format_version` は 1 以上の整数**. 文字列 (`'2'`), 小数 (`2.0`), 真偽値の場合と, 無い場合はエラーとして止まる (バージョン 1 と読み違えないため)
- **新しいバージョンの読み方 (`task.yaml` だけの決まり)**: 知っているバージョンより新しい `task.yaml` は, 他の項目は読める項目だけを使うが, `target.origin` は分からないもの (`unknown`) として扱い, 新しいバージョンであることを画面で知らせる (`load_task` は `target.origin` を `unknown` に置き換え, 返す辞書に `newer_version: true` を足す. `describe_origin` にバージョンを渡すと, 断定しない文を返す). `task.yaml` は「この処理を超えられない」のような断定の根拠になる. 意味が変わったかもしれない欄から断定すると, 誤った説明になるため (他のファイルでは, 表示が欠けるだけで誤った説明にはならない)
- `task.yaml` を書くのは `start_experiment` (config の `task` がある場合) と `write_task`. 後から書いた方で置き換える
- 読む側は, シンボリックリンク, 通常のファイル以外 (FIFO など), 1 MiB を超える `task.yaml` を読まず, 無いものとして扱う (ML-Found の `load_task`)
- `dataset.yaml` から埋めた `target.origin` には, 上の 3 つの欄だけをコピーする (ML-EDA が足した知らない欄はコピーしない)
- `dataset.yaml` から埋められるのはバージョン 2 と 3 だけ. バージョン 1 の `dataset.yaml` (正解が列) は役割と正解の出どころが無いので, `role` と `target` を直接書き, `dataset` は辞書 (`path`, `name`, `format_version: 1`) で書く. `dataset.format_version` を書くだけなら `dataset.yaml` は読まないので, 1 以上の整数ならバージョンを問わない. 整数でない値 (文字列, 小数, 真偽値) と 1 未満の整数はエラー. `dataset.format_version` は `dataset.yaml` のバージョンをそのまま書く整数の項目で, どのバージョンを書いても, 項目の意味, 型, `task.yaml` のバージョン (1) は変わらない
- ML-EDA が書き出すデータセットのディレクトリの構成と, `dataset.yaml` の形は, [ML-EDA の docs/FORMAT.md](https://github.com/victor-von-pooh/ML-EDA/blob/main/docs/FORMAT.md) にある

### evaluations

学習の後に計算した, データ全体での評価. 1 つの評価を 1 つのファイル `evaluations/<名前>.json` (JSON の辞書) に書く. グループごとの表, 曲線, 比べる相手 (今の処理, 前の実験) との差, ガードレール指標を, どれも表として書く.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 評価の名前 (ファイルの名前と同じ. 英数字と `_`, `.`, `@`, `-` だけ. 先頭は `.` 以外) |
| `split` | 文字 | 評価に使った分割 (`test`, `valid` など) |
| `kind` | 文字 | `table` (表) か `curve` (曲線. `x` の列を横軸に, 他の数の列を縦軸に描く) |
| `x` | 文字か null | 曲線の横軸の列 (`curve` だけ) |
| `draw` | 文字 (任意) | 曲線の描き方 (`curve` だけ). 横軸の隣どうしにつながりが無いとき (グラフの頂点ごとの値など) は `points` と書き, 読む側は点を線で結ばずに描く. 無いか知らない値なら線で結ぶ |
| `columns` | 文字のリスト | 列の名前 (並びは表示の順) |
| `rows` | 辞書のリスト | 1 行が 1 つの辞書 (列の名前から値). 値は数, 文字, 真偽値, null (nan と無限大は null) |
| `description` | 文字か null | 何の評価か (人が読む文) |
| `title` | 文字 (任意) | 画面の見出しに使う名前. 日本語も使える (`name` は英数字だけ). 無ければ `name` を使う |
| `baseline` | 文字か null | 比べる相手の名前 (差の列がある場合. 列の中身はプロジェクトが決める) |
| `guard` | 真偽値 | ガードレール指標 (問題の設定で決めた, 悪化させてはならない指標) の表か |
| `better` | 辞書 (無いファイルは空として読む) | 列ごとの指標の向き. 列の名前から `lower` (小さいほど良い) か `higher` (大きいほど良い). 書いていない列は向きが分からない (下の「指標の向き」) |
| `epoch` | 整数か null | 評価した重みのエポック (分からなければ null) |
| `created_at` | 文字 | 書いた時刻 (タイムゾーン付きの ISO 8601) |

- 同じ名前で書き直すと置き換える
- 読む側は `evaluations/*.json` を全て読む (一時ファイル `.<名前>.json.*.tmp` は無視する). シンボリックリンク, 通常のファイル以外 (FIFO など), 20 MiB を超えるファイルは読まない. `evaluations/` 自体がリンクなら, 評価が無いものとして扱う (ML-Found の `load_evaluations` と ML-Dashboard の画面で同じ扱い)
- **指標の向き** (`better`): 書いた側が, 列ごとに指標の向きを決める. 名前だけでは向きが決まらない指標 (`neg_log_loss`, 独自の指標など) を, 読む側が取り違えないため
    - 比べる相手との表の形の 3 つの列 `<指標>`, `<指標>_baseline`, `<指標>_diff` は同じ向きがある. 差は「この実験 - 比べる相手」なので, `lower` の指標では負の差が良い
    - ML-Found は書くときに, この 3 つの列へ向きを広げて書く. 読む側も, `better` に無い列には, 同じ指標の列に書いた向きを使う. 書いていない 1 つの列に違う向きが届くファイルでは, その列は埋めない (書いた列は書いた向きのまま使う)
    - 広げ方: 末尾 (`_baseline`, `_diff`) を 1 段ずつ外した名前を指標とみなし, 広げた列からさらに, 変化が無くなるまで広げる. たとえば `acc_baseline_diff` の向きは `acc_baseline` に届き, そこから `acc` と `acc_diff` に届く. 広げるのは末尾を外す向きだけで, `<指標>` の向きは `<指標>_baseline_diff` には届かない
    - 広げる先は表 (`columns`) にある列だけで, 間の列が表に無いと, その先には届かない. たとえば `acc_baseline` が無い表では, `acc_baseline_diff` の向きは `acc` と `acc_diff` に届かない. ML-Found が書いた `better` は, それ以上広げる所の無い形になっている
    - 読む側は, 名前からの推測よりも `better` の向きを優先する. `better` に無い列 (`better` が無いファイルの列も) は, 名前から向きを決めるか, 分からないものとする. 値が `lower` でも `higher` でもない欄と, `columns` に無い列の欄は無視する. `better` が無いファイルは, 空の辞書として読む
- **比べる相手との表の形 (推奨)**: 1 行を 1 つのグループ (全体なら 1 行) にする. 指標ごとに `<指標>` (この実験), `<指標>_baseline` (比べる相手), `<指標>_diff` (この実験 - 比べる相手) の 3 列を並べ, `baseline` に相手の名前を書く. 差の符号は値の差のままにし, 良し悪しの向きは `better` に書く (書かなければ, 読む側が指標の名前から決める. 小さいほど良い指標では負が良い). 画面は `_diff` の列を差として色分けできる
- **別の形 (許容)**: 1 行を (グループ, 答えた側) の組にし, 答えた側の列 `answer` に `model` か比べる相手の名前を書く (差の列は持たない). 相手が 2 つ以上ある場合や, 相手ごとに指標の列が違う場合に使う. このときも `baseline` に相手の名前 (複数なら `, ` でつなぐ) を書く
- **1 つに決まらない値の表** (`another`): `compose` の実験で, 渡したデータだけでは求める値が 1 つに決まらないときにだけ, ML-Found が書く. 決まらない値ごとの行と, 比や和などが決まっていればその行を並べる
    - `name`: 値の名前. 形のある値は, 要素ごとに `名前[0, 1]` のように書く. 決まっている値の行では, `a / b` のような式で, 求める値の名前ではない
    - `kind`: `決まらない値` か `決まっている値`
    - `value`, `another`: 結果の値と, データに同じくらい合う別の答えの値 (複素数は文字)
    - `usable`: 学習の後に使う値が, 渡したデータではどちらの答えでもほとんど同じか (全ての行で同じ値)
- **動かなかった値の表** (`unmoved`): `compose` の実験で, 求める値が学習の間に 1 度も動かず, 始めの値のままのときにだけ, ML-Found が書く. 1 つの値の中で理由が違えば, 理由ごとの行を並べる. 範囲の端か, ちょうど守っている条件 (始めの道が通っている `道[0] = 0` など) が正しい所で止めている要素は書かない
    - `name`: 値の名前
    - `part`: 動かなかった要素を表す文字 (`鉄、銅`, `番号 3`, `6 個の値のうち 4 個` など. 空なら全ての要素)
    - `reason`: 動かなかった理由. `unused` (学習に使う件に出てこないか, 式で使わない), `idle` (式で使っているのに, どの値でも式の値が同じ), `met` (もう守れている条件か, relu などで書いた罰がもう 0 の式にしか使っていないので, 始めの値のままで良い), `best` (始めの値が, 近くでは一番良い), `point` (ちょうど始めの値の所だけ勾配が 0), `cut` (始めの値のまわりで勾配が 0), `free` (`cut` と同じだが, 試したほかの値では良くならず, 小さくする値が変わらない値もあったので, 式からは 1 つに決まらない), `least` (`cut` と同じだが, 試したほかの値では悪くなるだけだった), `flat` (式の値は変わるのに, どこでも勾配が 0), `pulled` (勾配があるのに動かなかった), `unknown` (分からない)
    - `led`: ほかの動かなかった値を直すと動く値か. 先に直すのは, `reason` が `point` か `cut` で `led` が false の値
    - `begun`: 始めの値を書いた値か. `start`: 書いた始めの値 (数を 1 つだけ書いたとき. ほかは null)
    - `works`: 書いた条件を今より破らず, その値から始めれば小さくする値が今より下がることを確かめた値 (1 つの実数の値だけ. 無ければ null). `led` が false の値がいくつもあれば, 全てを一緒に変える

### samples

見本の出力 (画像, 文, 音, 点群). 学習の途中 (エポックごと) と学習の後に書く.

```
samples/
├── index.json            # 一覧 (ML-Found が持つ名前)
├── recon/                # 見本の名前ごとのディレクトリ
│   ├── epoch_0005.png    # エポック 5 の見本 (4 桁の 0 埋め. 1 万以上はそのまま)
│   ├── epoch_0010.png
│   └── final.png         # 学習の後の見本 (エポックを渡さない場合)
├── caption/
│   └── epoch_0005.txt
└── epoch_010.png         # 直下の番号付きの画像 (プロジェクトが置いたもの)
```

- **ML-Found が持つもの**: `samples/index.json` と, `samples/<名前>/` の中の `epoch_<番号>.<拡張子>` と `final.<拡張子>`. ML-Found は `samples/` の直下に `index.json` の他のファイルを書かない
- **直下の番号付きの画像**: プロジェクトが `samples/` の直下に置いた番号付きの画像 (`samples/epoch_010.png`. GAN や拡散モデルの生成画像など) も正しい形. 読む側は, 一覧の項目に加えて, 直下の画像 (名前が `<前の部分><番号>.<png, jpg, jpeg, gif, webp>`) も見本として読む. 見本の名前は, 番号の前の部分から末尾の `_`, `.`, `-` を除いたもの (空か `epoch` なら `samples`) で, エポックは番号. 見本の名前が直下のファイルとぶつかる場合 (`epoch_010.png` という名前など) と, 名前が `index.json` の場合はエラー
- 名前ごとのディレクトリに分けるのは, ML-Dashboard の画像の推移の表示で, 見本を名前ごとに並べ, 直下の番号付きの画像と混ぜないため. この表示は, 同じディレクトリにあり番号の前の部分が同じ画像を, 1 つの並びにする

`index.json` は `{"format_version": 2, "samples": [...]}` の形. `format_version` は一覧の形式のバージョン (整数. 無ければバージョン 1) で, `samples` の要素 1 つが 1 つの見本 (書いた順).

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `epoch` | 整数か null | エポック (学習の後は null) |
| `name` | 文字 | 見本の名前 (同じエポックの中で 1 つ. 評価の名前と同じ決まり) |
| `kind` | 文字 | `image` (PNG など), `text` (UTF-8 の文), `audio` (WAV など), `point_cloud` (PLY), `mask` (領域の番号を色分けした PNG), `file` (その他). 読む側は知らない種類を `file` として扱う |
| `file` | 文字 | `samples/` からの相対パス (区切りは `/`) |
| `split` | 文字か null | 見本の入力の分割 |
| `caption` | 文字か null | 添える説明 |
| `title` | 文字 (任意) | 画面の見出しに使う名前. 日本語も使える (`name` は英数字だけ). 無ければ `name` を使う |
| `partial` | 真偽値 (任意) | 表が大きすぎるので始めの件だけを残したか, 音が長いので始めの何秒かだけを残したなら true. 全部で何件か, 何秒かは `caption` に書く. 全てを残した見本と, この項目より前に書いた一覧には無い |
| `classes` | リストか null | `mask` の番号の表 (下). 他の種類は null |
| `convention` | 辞書か null | 値の決まり (点群の座標の単位や正規化で足した量など. 下). 無ければ null |
| `created_at` | 文字 | 書いた時刻 (タイムゾーン付きの ISO 8601) |

- `classes` と `convention` は任意の項目. 読む側は無い場合を null と読む (`load_samples` は null を補って返す)
- **バージョン 1 とバージョン 2 の違い**: 値の決まりの `shift` の向きだけ. バージョン 2 は ML-EDA の書き出しの `shift` と同じ向き (正規化した座標 = 元の座標 + shift). バージョン 1 は逆の向き (元の座標 = 値 × scale + shift) なので, バージョン 1 の `shift` の数の符号を反転するとバージョン 2 の意味になる. `load_samples` は, バージョン 1 の一覧の `shift` をバージョン 2 の意味に変換して返す. `save_sample` は, バージョン 1 の一覧に書き足すとき, 前の項目もバージョン 2 の意味に変換してバージョン 2 で書く
- **新しいバージョンの読み方 (`samples/index.json` だけの決まり)**: 知っているバージョンより新しい一覧は, 他の項目は読める項目だけを使うが, `convention` は読まない (意味が変わったかもしれず, 座標を取り違えるため). `load_samples` は `convention` を null にし, 項目に `newer_version: true` を付ける (知っているバージョンの一覧の項目は `newer_version: false`). `save_sample` は新しいバージョンの一覧に書き足さずに止まる. バージョン 2 の一覧に書き足すのは, バージョン 2 を知っている ML-Found だけにする. バージョンを知らない ML-Found は `format_version` を書かずに一覧を書き直すので, バージョン 1 と読まれて `shift` の向きを取り違えるため (実験を続けるときは, 同じか新しいバージョンの ML-Found を使う). バージョンが 1 以上の整数でない一覧 (文字, 真偽値など) はエラー (`load_samples` は一覧を読めないものとして直下の画像だけを返す)
- **`mask` の番号の表** (`classes`): 要素 1 つが 1 つの番号で, `id` (0 から 255 の整数), `name` (名前. 文字か null), `color` (PNG での色. `#rrggbb`) がある. 書いた番号の全て (名前を渡した番号と, 配列に現れた番号) を番号の順に並べる. 色は決まった色の表 (PASCAL VOC と同じく, 番号のビットから作る 256 色. 0 は黒) から番号で選ぶので, 実験が違っても同じ番号は同じ色になる. 画面は PNG をそのまま出し, この表から凡例を作る
- **値の決まり** (`convention`): 書いた側の補足で, 形は決めない (JSON の辞書). 点群では `units` (座標の単位. `m`, `mm` など), `shift` (正規化で足した量. ML-EDA と同じ向きで, 正規化した座標 = 元の座標 + shift. 数か軸ごとの 3 つの数), `scale` (正規化の後に割った大きさ. 数か軸ごとの 3 つの数. 元の座標は `値 × scale - shift`), `axes` (軸の向き. `y_up` など) を推奨する
- ML-Found が配列から書く形: 画像は PNG (8 bit), 領域の番号は色分けした PNG (8 bit の RGB), 音は WAV (16 bit の PCM), 点群は PLY (ascii. 頂点の `x`, `y`, `z` だけ). ファイルを渡すと, 形式を変えずにコピーする
- 同じエポックと名前で書き直すと, ファイルと一覧の項目を置き換える
- 一覧に無いファイル (書きかけの一時ファイル `.<名前>.*.tmp` など) は無視する. ただし直下の番号付きの画像は上の「直下の番号付きの画像」として読む
- 読む側は, シンボリックリンク, 通常のファイル以外 (FIFO など), 20 MiB を超える `index.json` を読まず, 読めない一覧として扱う. `samples/` 自体をリンクにすると, ML-Found は見本を読み書きしない (`load_samples` は一覧も直下の画像も読まずに空を返し, `save_sample` は書かずに止まる)
- 一覧の書き換えは, 同じプロセスの中では 1 つずつ行う. 複数のプロセス (DDP のランクなど) から同じ実験に書くと一覧の項目が失われるので, 1 つのプロセス (ランク 0) だけが書く
- ML-Found が書く `task.yaml`, `evaluations/`, `samples/`, `trajectories/` のファイルは, `config.yaml` と同じ権限 (umask に従う) で作る

### formulas

書いた式で学習した実験 (config の `compose`) の, 学習の後に使う値 (`compose.uses`) を, 学習のコードが無くても計算できる形で残すディレクトリ. 学習の後に書く.

```
formulas/
├── index.json     # 使う値の一覧
├── 1.yaml         # 1 つ目の値の定義 (残せなかった値の番号は欠ける)
├── 2.yaml
├── weights.pt     # 全ての定義に要る重み
├── 3_takes.npz    # 3 つ目の値に渡す値の見本 (測った値を渡す値で, 残せるときだけ)
└── hub_settings/  # 公開のモデルの設定のファイル (公開のモデルを使うときだけ)
```

`index.json` は `{"format_version": 1, "weights": "weights.pt", "formulas": [...]}` の形. `format_version` は一覧の形のバージョン (1). `weights` は重みのファイルの名前で, 重みの要る定義が無ければ null. `formulas` の要素 1 つが, 使う値の 1 つ (config に書いた順).

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 使う値の名前 (config の `compose.uses` の名前. 日本語も使う) |
| `formula` | 文字 | 値の式 (使う値に `written` を書いていれば, その式) |
| `spec` | 文字か null | 定義のファイルの名前. 残せなかった値では null |
| `reason` | 文字か null | 残せなかった理由 (画面に出す文). 残せた値では null |
| `sound` | 辞書か null | 値を音として書くための決まり. 音でない値と, 残せなかった値では null |
| `rates` | 辞書か null | 値の計算に使う音のデータの名前 (定義の `inputs` の名前) から, 学習のデータのサンプリング周波数. 音のファイルで渡す途中の値 (`takes: {重なった音: 音}`) では, 読み方を借りるデータの周波数. 音のデータを使わない値, 配列か表で渡す値, 残せなかった値では null |

- **定義**: ML-ModelControl の定義のバージョン 4 (モデルを式でつないだ定義). 受け取るデータの名前と形, 学習した座標の範囲, 途中の量, モデルの定義, 決まった値が入る. ML-ModelControl の `build_model` で組み立てる. データの名前 (`inputs` の `source`) は, データセットの中の名前 1 つを文字で書く. 前後の何行かの値を並べた入力のように表の列が何本もあれば, 並べた順のリスト (`[位置_prev1, 位置]`) で書く. 写真などの前後の行の値を受け取る入力では, `{of: x, rows: [path_next1]}` と書く. `of` は元の値の名前 (1 つか, 列の並び) で, `rows` は並べる行がどの件かの列の並び. 行の値は, 1 件の最初の軸でつなぐ (3 x 高さ x 幅の写真を 2 行分なら, 6 x 高さ x 幅)
- **立体の表面や平面の形の輪郭を取り出す値** (`surface`, `outline`): 定義の式は, 比べる式の左右の差にする (`f(x, y, z) <= 0.2` なら `f(x, y, z) - 0.2`). 条件を満たす側 (立体や形の中) で負になる. 一覧の `formula` には, config に書いた比べる式が入る
- **表の列の名前** (`ui` の `columns`): 測った値を渡す値 (`takes`) で, データの値をそのまま配列か表で渡す名前には, 定義の `ui` に `columns: {材質: 材質}` のように, 式の名前から, データセットの中の列の名前を書く. 文字の列は種類に付けた番号で学習するので, 推論パッケージを作る側が列の種類の名前を探し, 番号の代わりに名前でも渡せるようにする. 計算した値だけを渡す値には無い
- **1 件の値が範囲全体の図になる値** (`written`, `axes`): 始めの温度の並びから棒全体の温度を求める値などは, 範囲を分けた点を 1 件ごとに並べる長い式に書き換えて渡される. 書き換える前の式を `written` に, 図の軸を `axes` に, 1 件の値の後ろの軸の順で `[{name: x, low: 0, high: 1, count: 128}, ...]` (座標の名前, 範囲の下限と上限, 等間隔に並ぶ点の数) のように書くと, 見本の説明, 線の図の横軸, 一覧の `formula` に使う. 並べる値も, `beside: [{formula: 長い式, written: 書き換える前の式}]` と書ける. 定義の式は長い式のままで, `ui` に `{formula: 書き換える前の式, axes: [...]}` を足す. 計算には使わず, 推論の結果の文と図に出すためのもの. どちらも書いていない値の定義には, この 2 つの項目が無い
- **測った値から見つけた式** (`models` の行に `formula` と書いたもの): 定義には, モデルの代わりに見つけた式を書き込む (`f(x, z)` なら `2.1 * x ** 2 / z` など). 一覧の `formula` には, config に書いた式が入る
- **途中の名前に測った値を渡す値** (`takes` を書いたもの): 向きから受ける電波を式で作って学習し, 使うときは本当に受けた電波を渡す, など. 定義の `inputs` には, 式で作る前の座標やデータの代わりに, 渡す名前が入る
  - 渡す名前の行には, 学習で見た値の範囲 `seen` を書く. 中身は ML-ModelControl の `measure_seen` が返す辞書 (`low`, `high`, `size_low`, `size_high`, `size_mid`, `count`) で, 渡した値が範囲の外かは `compare_seen` で決める. 座標と乱数から作る値は 1,024 件, 学習用のデータから作る値は 4,096 件までを同じ間隔で選んで測る
  - `takes: {波: null}` は, 配列か表で渡す. どの行にも `source` は無い
  - `takes: {受け: image}` は, データ `image` と同じ読み方のファイル (写真や音) で渡す. `source` に `image` のデータセットの中の名前が入る. 読み方 (周波数, 長さのそろえ方, 正規化など) は `source` のデータの手順のまま, 件の形は `shape` から決める. 2 つの音を重ねてから分ける課題のように, チャンネルの数や画像の大きさが元のデータと違うことがある
  - 渡す値の見本 `<番号>_takes.npz`: 名前ごとの配列で, 先頭に 8 件が並ぶ. 座標か乱数だけから作った値のときだけ書く. データから作った値は, 元のデータの一部が渡した相手に届くので書かない
- **件が先頭に並ばない値**: 繰り返しの全ての回の値 (回 x 件 x 状態の数) や `transpose(…)` の値は, 件を先頭に移して残す. 定義の式は, 書いた式を `einsum('abc->bac', pos)` のように包んだものになり, 何番目の軸を移したかと 1 件の形を, 定義の `description` に書く. 一覧の `formula` には, config に書いた式が入る. どの軸に件が並ぶかは, 件の数を変えて 2 回計算し, 長さが変わった軸で決める (回の数と件の数が同じでも取り違えないように, 長さだけでは決めない)
- **乱数の形を決めるためだけに使うデータ**: `noise(動き)` と `uniform_noise(動き)` は, `動き` の値を使わず形だけを使う. ほかの所でも `動き` の値を使わなければ, `inputs` に `動き` を入れず, 定義の式を `noise(zeros(件数, 2))` のように書き換える (引く乱数は同じ). 1 か所でも値を使えば, 書いた式のまま受け取る. 外した名前は `description` に書く. 一覧の `formula` には, config に書いた式が入る
- **1 件の答えから作る形** (`ui` の `shape`): 立体の表面か平面の形の輪郭を取り出す値で, 1 件の答えが 1 つの形の配列になるものは, 定義の `ui` に `shape: {form: surface, relation: ">=", cell: [1, 1, 2.5]}` と残す. `form` は立体の表面なら `surface`, 平面の形なら `outline`, `relation` は config に書いた比べる記号, `cell` は x, y, z の順の 1 マスの大きさ. 1 件の答えが座標の範囲全体の図になる値では, `cell` の代わりに, x, y, z の順の `axes: [{name: x, low: -1, high: 1}, ...]` (座標の名前と, 範囲の下限と上限) を残し, 配列の値を, 範囲を等間隔に分けた点の値とみなす. 値は左右の差なので, 値だけからは, 立体か平面の形か, 等しい所を面にするのか中の詰まった形にするのかが分からないため. 推論の側が, 件ごとに STL と DXF のファイルを作るのに使い, 計算には使わない
- **推論の画面に出す説明** (`ui` の `notes`): 上の 3 つ (左右の差にした, 件を先頭に移した, データを外した) の読み方は, 定義の `ui` に `notes: [文, ...]` として, 画面にそのまま出せる文でも残す. 件を先頭に移すかデータを外すために式を書き換えた値では, `ui` の `formula` に, 書いた式も入る
- **正解とそのまま比べた値** (`ui` の `truth`): `mse(予測, target)` のように, 学習で値をそのままデータセットの正解と比べていれば, `truth: {data: target, compared: 差}` と残す. `data` は正解の, 式の中の名前, `compared` は比べた式の名前 (`terms` を先に, `measures` を後に調べる). 複素数の正解を実部と虚部に分けて比べ, `complex(…, …)` でつないだ値も含む. 1 件に 1 つの数 (表の列など) と比べた値では, 比べた数のデータの中の名前も, `source: columns.re` のように残す (推論の側が, 渡したデータの同じ列を探すため. 前後の行の列のように, 1 つの名前で言えない数と比べた値には `truth` を残さない). 推論では, `truth` のある値だけ, 渡したデータの正解との誤差を出せる. 正解に計算を足した差, 答えに計算を足した差, 印や重みのデータを掛けた差で学習した値には残さない. 正解と同じ単位の値か, 全ての場所で意味のある値かが分からないため. ただし, 長さの違う正解の後ろを埋めてそろえたデータセットでは, 1 件ごとの元の長さから作った印を掛けて, 埋めた所を除いた差で学習した値にも残す. 元の長さの列は, データセットの `dataset.yaml` の `arrays.target.fitted.column` から見分ける
- **組の配列とそのまま比べた値** (`ui` の `paired_truth`): 点群の 1 点ずつの圧力のように, データセットの正解でなく, 件と組にした数値の配列 (`dataset.yaml` の `materials` の種類 `array`) と比べた値では, `paired_truth: {data: 圧力, compared: 差, source: pressure}` と残す. `source` は配列のデータセットの中の名前で, ほかの決まりは `truth` と同じ. 正解とも比べていれば `truth` だけを残す
- **大きさの違うグラフの値**: グラフの頂点や辺の値のように, 1 件が表の何行かになる値では, 定義の `inputs` と `outputs` に, 何の表の 1 行ごとの値かを `table` に書く (`nodes`, `edges`, `graphs`. 推論で渡す表の名前と同じ). ほかの表の行を指す番号の入力には, 指す表の名前を `points_to` に書く. どちらも, config の `data.tables` (`{長さ: {table: edges}, 始点: {table: edges, points_to: nodes}}` など) と, 使う値の `table` に書いた名前を写す
- **重み**: `torch.load` で読む, 名前から tensor への辞書. 複数の値が同じモデルを使っても 1 回だけ入る. 1 つの定義に要るのは, 組み立てたモデルの `state_dict()` と同じ名前の重みだけ. 読む側は, その名前を全て取り出して, 重みの型のまま (`assign=True`) `load_state_dict` で読む. 足りない名前があればエラーにする
- **LoRA を足したモデル** (`models` の行に `lora` と書いたもの): 足した重みを元の重みに足し込んだモデルとして残す. 定義は LoRA の無いモデルと同じで, 重みは元のモデルと同じ大きさになる. 足し込む前のモデルと同じ値になることも, 下の確認で見る. LoRA を切って呼ぶモデル (`of` と書いたもの) は, 元の重みのまま残す. 両方を使う値では, 重みが 2 つ分入る
- **公開のモデルの設定** (`hub_settings/`): 公開のモデル (Hugging Face) の部品は, 重みを後から読むときも, 層の数や前処理の決まりを配布元の設定のファイルから読む. 配布元に届かない PC でも組み立てられるように, そのファイルを ML-ModelControl の `save_hub_settings` で写す. 定義を `formulas/` の中のファイルとして `build_model` に渡し, `load_weights=False` と `pretrained=False` を付けると, 配布元に接続せずに組み立てられる. 別の場所に写すときは, 定義と同じディレクトリに `hub_settings/` ごと写す. 設定が手元に無くて写せなかったモデルの分は入らない (学習のログに警告を書く)
- **確認した値だけを残す**: ML-Found は, 書いた定義と重みだけで何件かを計算し, 学習のコードで計算した値と同じときだけ残す. 違ったときは `spec` を null にし, 理由を `reason` に書く
- **残せない値**: 求めた数だけの値 (新しいデータから計算するものが無い), 全ての件を一度に渡して計算する値 (求める値が学習用の件と 1 つずつ対応している場合など), 学習のスクリプトが式に渡す前にデータを作り替える課題, 長さの違う列, 何の表の 1 行ごとの値かを config に書いていないグラフ, LoRA を足したモデルのうち, 重みが半分の精度のものと, 足し込めない種類の層に足したもの, 部品をつないだ定義から組み立てていないモデル
- **音の値**: `sound` は `rate` (サンプリング周波数. 1 秒のサンプル数の整数), `axis` (1 件の値の形のうち, サンプルの並ぶ軸. 0 から数える), `apart` (チャンネルを左右の音でなく別々の音とみなすか) を持つ. `apart` は, 1 つの音を 2 つの楽器に分けた値のように, チャンネルの数が音のデータと違うとき true. 音とみなす値は, 学習の後に WAV の見本にする値と同じ. 読む側は, `sound` のある値を, その周波数の音として書く. `rates` と違う周波数の音を渡されたら, 計算せずに理由を伝える (長さが同じでも, 学習した音と高さの違う音として読むことになるため). どちらの項目も無い一覧では, 周波数を分からないものとして扱う
- 読む側は, `formulas/` の無い実験を, 新しいデータで計算できる値があるか分からないものとして扱う

### again

書いた式で学習した実験の, 測定から求めた値 (`compose.unknowns`) を, 新しい測定や条件から求め直すのに要るものを残すディレクトリ. 測った壁の温度から求めた係数や, 部品ごとの形を表す値は, 測る物が替わると答えも替わる. `formulas/` の定義は求めた値を固定して計算するので, 新しい物の答えは出せない. 学習の後に書く.

```
again/
├── index.json     # 求め直す値, 渡す測定, 決まった数, 学習のときの式の値
├── settings.yaml  # 解くときの設定
├── model_1.yaml   # 固定するモデルの定義 (モデルを使うときだけ)
├── weights.pt     # 固定するモデルの重みと, 学習で求めた値
└── hub_settings/  # 公開のモデルの設定のファイル (公開のモデルを使うときだけ)
```

求め直せない課題では `index.json` だけを書き, 中身は `format_version` と `reason` だけになる.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 一覧の形のバージョン (1) |
| `reason` | 文字か null | 求め直せない理由 (画面に出す文). 求め直せる課題では null |
| `settings` | 文字 | 解くときの設定のファイルの名前 |
| `weights` | 文字 | 重みのファイルの名前 |
| `models` | 辞書 | 固定するモデルの名前から, 定義のファイルの名前 (モデルを使わない課題では空) |
| `solved` | 辞書のリスト | 求め直す値 (下の「solved の要素」) |
| `inputs` | 辞書 | 渡す測定の, 式の中の名前から, `shape`, `dtype`, `source` (`formulas/` の定義の `inputs` と同じ書き方). 渡す測定の無い課題では空 |
| `numbers` | 辞書 | 渡し直せる決まった値 (`compose.constants` に数で書いたもの) の名前から, 学習のときの値 |
| `whole` | 真偽値 | 全ての測定を一度に渡して計算するか |
| `parted` | 真偽値 | 測定の一部を解くのに使わずに残し, 求めた値が合うかを確かめるのに使えるか |
| `updates` | 整数 | 学習を最後まで進めたときに, 値を更新する回数 (早めに終わった学習でも, 予定の回数. 試しながら探す課題では 0) |
| `terms` | 辞書のリスト | 解くときに使う式の, 学習のときの値. 求め直した結果が合っているかを比べる (下の「terms の要素」) |

- **固定するもの**: モデルの重みは全て固定し, 次の値だけを求め直す: 測る物ごとの値 (番号で選ぶ値と, 1 件ごとの値), 測定で学んだモデルに渡して条件に合うように選ぶ値, 学習の後に使う値にそのまま書いた値. モデルと一緒に働く値 (記号の表など) も固定する. モデルを使わない課題では, 全ての値を求め直す
- **解くときの設定**: `compose` には, 求め直す値を使う式だけが入る. 測る式と使う値は, 渡す測定だけで計算できるものだけを残す. 学習の設定 (optimizer, エポック数など) は, 学習したときのまま写す
- **重み**: `torch.load` で読む, 名前から tensor への辞書. `models.<モデルの名前>.<重みの名前>`, `solved.<値の名前>` (求め直す値の, 学習で求めた値), `held.<名前>` (固定する値と, 測る物に依らない配列) の 3 種類が入る. LoRA を足したモデルと, LoRA を切って呼ぶモデル (`of`) は, `formulas/` と同じ形で残す
- **求め直せない課題**: 場 (温度の分布など) をモデルで学びながら係数を求める課題は, モデルを固定すると, どの測定を渡しても元の係数が返るので残さない. ほかに, 値を選ぶ番号を別の表の行を選ぶのにも使う課題, 学習のスクリプトが式に渡す前にデータを作り替える課題, 長さの違う列やグラフを使う課題, `formulas/` に残せないモデルを使う課題, 渡し直せる測定も数も無い課題では, 理由だけを残す
- 読む側は, `again/` の無い実験を, 求める値が無いか, 求め直せるか分からないものとして扱う

#### solved の要素

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 値の名前 |
| `shape` | 整数か null のリスト | 値の形. 渡す測定で長さが決まる軸は null |
| `codes` | 辞書 | 番号ごとに求める軸 (文字で書いた番号. `"0"` など) から, `input` (番号のデータの名前) と `first` (始めの番号). 新しい物の番号は, `first` から順に付け直して渡す |
| `each` | 真偽値 | データの 1 件ごとに求める値か |

#### terms の要素

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 式の名前 |
| `measured` | 真偽値 | 測定を使って小さくする式か. 値が学習のときよりずっと大きければ, 学習したものと違う物か, 式に合わない測定 |
| `value` | 数か null | 学習を終えたときの式の値 (評価の表 `terms` の値) |
| `worst`, `worst_share` | 数か null | 満たす式で, 最も大きく破った量と, その割合 |

### trajectories

強化学習の評価で走らせた軌跡 (エピソードの 1 ステップごとの観測, 行動, 報酬, 終わったか). 1 つの軌跡を, 表 `trajectories/<名前>.csv` と説明 `trajectories/<名前>.json` の 2 つのファイルに書く. 名前の決まりは評価の名前と同じ. 表は 1 ステップを 1 行とする一般的な形にし, ML-Found の外で作った表 (利用者の手元の CSV や Parquet) も, 同じ列の決まりで読めるようにする. 説明は ML-Found が書く補足で, 利用者の表には無くてよい.

```
trajectories/
├── valid_best.csv      # 1 ステップが 1 行の表
├── valid_best.json     # 表の説明 (バージョン, 列と型, 観測と行動の空間, 全てのエピソードが入ったか)
├── guarded.csv
└── guarded.json
```

表の列 (並びはこの順. 観測と行動は要素の数だけ並ぶ).

| 列 | 型 | 中身 |
| --- | --- | --- |
| `episode` | 整数 | エピソードの番号 (0 から. 評価の中の番号) |
| `step` | 整数 | エピソードの中のステップの番号 (0 から) |
| `obs` か `obs_<番号>` | 数 | 行動を選ぶ前の観測. 下の「観測と行動の列」 |
| `action` か `action_<番号>` | 数か空 | 環境に渡した行動. 安全上の制約で止めた判断の行は空 |
| `reward` | 数か空 | 行動の後に環境が返した報酬. 安全上の制約で止めた判断の行は空 |
| `terminated` | 真偽値 | 環境が終了を知らせたステップか (棒が倒れたなど) |
| `truncated` | 真偽値 | 打ち切りのステップか. 環境による打ち切り (TimeLimit など) と, ML-Found のステップ数の上限 (`max_episode_steps`, `max_steps`) で切ったステップを含む |
| `seed` | 整数か空 | エピソードを始めた乱数の種 (環境の乱数の続きなら空) |
| `guard` | 文字か空 | 安全上の制約を当てた結果 (`ok`, `clipped`, `fallback`, `stop`, `handover`). 説明の `guarded` が `true` の表 (制約を当てた評価 `evaluate_policy` の表) だけにある列 |
| `guard_reasons` | 文字 | 制約が働いた理由 (複数は `; ` でつなぐ. 働かなければ空). `guard` と同じく, 説明の `guarded` が `true` の表だけ |
| `action_prob` | 数か空 | 記録した方策が, その観測でその行の行動を選んだ確率 (0 より大きく 1 以下). 安全上の制約で止めた判断の行は空. 記録した方策が確率を返した表 (説明の `with_action_prob` が `true`) だけにある列. 方策の価値の推定 (重点サンプリング) に使う |

- **観測と行動の列**: 値が 1 つの観測と行動 (Discrete と, 形が () の Box) は, それぞれ 1 つの列 `obs`, `action` にする. 配列 (形のある Box) は, 平らにした要素 (C の順) ごとに列を分け, `obs_0`, `obs_1`, ... と `action_0`, ... にする (形が (1,) でも `obs_0`). 1 つの列に配列を入れる形は使わない. CSV には配列の型が無く, Parquet でも同じ列の決まりで読めるようにするため. 同じ表に `obs` と `obs_<番号>` は並ばない. 要素の数の上限は, 観測と行動のそれぞれで 256 (超える観測は表にしない). Discrete と Box の他の空間 (Dict, Tuple など) は表にしない
- **値の書き方**: UTF-8 で, 1 行目が見出し. 区切りは `,`, 改行は `\n`, `,` や改行を含む文字は `"` で囲む (CSV の決まり). 空の値は欠損 (null) を表し, 次の場合だけに使う: 安全上の制約で止めた判断の行の行動, 報酬, 確率. 形の合わない観測と, 数でない観測 (全ての観測の列を空にする). 真偽値は `true` か `false`. 整数は 10 進. 小数は元の型 (観測の float32 など) で読み直せる最短の書き方 (`1e-05` のような指数も). nan は `nan`, 無限大は `inf` か `-inf` と書く (欠損と見分けるため, 空にしない). 番号の空間 (Discrete) の観測と行動は整数, 他は小数
- **1 エピソードの並び**: 行は `episode`, `step` の順で, 1 つのエピソードの行は続けて並ぶ. エピソードの最後の行は, `terminated` か `truncated` が `true` の行, または安全上の制約で止めた判断の行 (`guard` が `stop` か `handover`) になる. 止めた判断の行では, 行動と報酬は空で, 環境は進めていない. 観測は止めたときの観測. 最後の歩の後の観測 (環境が返した次の観測) は表に無い
- **報酬の和とステップ数**: エピソードの報酬の和は `reward` の和 (空を除く) で, 環境を進めたステップ数は `reward` のある行の数. `evaluate_policy` の行 (`reward`, `length`) と同じになる
- **大きさ**: 表は 64 MiB まで. ML-Found は, 2 つの上限に収まるところまで, 先頭からエピソードの単位で書く. 上限は, 貯めたステップの数 (`max_rows`. 既定は 10 万ステップ) と大きさ (記録の間も書く文字数を足し上げ, 同じ 64 MiB で止める). 途中で切れるエピソードは書かない (入らなかったエピソードの数は, 説明の `dropped_episodes`)
- 同じ名前で書き直すと置き換える. ML-Found は, 表と説明の両方を一時ファイルに書き終えてから, 説明, 表の順に置き換える. どちらかの書き込みに失敗すると, 両方の一時ファイルを消し, 元の表と説明を残す. 一時ファイル (`.<名前>.csv.*.tmp` など) は無視する
- 読む側は, シンボリックリンク, 通常のファイル以外 (FIFO など), 64 MiB を超える表と 1 MiB を超える説明を読まない (上限は ML-Found の公開の `MAX_TRAJECTORY_BYTES` と `MAX_TRAJECTORY_INFO_BYTES`). `trajectories/` 自体がリンクなら軌跡が無いものとして扱う (ML-Found は書かずに止まる)
- **利用者の表**: ML-Found の外で作った表も, 上の列の名前と意味で読む. 表は少なくとも `episode`, `step`, 観測の列, 行動の列, `reward`, `terminated`, `truncated` がある. 他の列は無くてよく, 知らない列は無視する. 説明 (`<名前>.json`) の無い表は, 列の名前から観測と行動の列を決め (`obs`, `obs_<番号>`, `action`, `action_<番号>`), 型は値から決める. Parquet の表も同じ列の名前と型 (真偽値は真偽値の型) で読む

#### trajectories/<名前>.json

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 軌跡の表と説明の形のバージョン (今は 1) |
| `name` | 文字 | 軌跡の名前 (ファイルの名前と同じ) |
| `file` | 文字 | 表のファイルの名前 (`<名前>.csv`) |
| `source` | 文字か null | 何の評価の軌跡か. `evaluation_loader` (学習中の検証の `EvaluationLoader`) か `evaluate_policy` (書き出した方策に安全上の制約を当てた評価) |
| `env` | 文字か null | 環境の名前 (Gymnasium の登録の名前. `CartPole-v1` など). 分からなければ null |
| `epoch` | 整数か null | 評価した重みのエポック (分からなければ null) |
| `description` | 文字か null | 何の軌跡か (人が読む文) |
| `columns` | 文字のリスト | 表の列 (表の見出しと同じ順) |
| `types` | 辞書 | 列ごとの型. `integer`, `number`, `boolean`, `string` |
| `observation_columns` | 文字のリスト | 観測の列 (要素の順) |
| `action_columns` | 文字のリスト | 行動の列 (要素の順) |
| `observation_space` | 辞書か null | 観測の空間 (「方策パッケージ」の「空間」と同じ形). Discrete と Box の他は null |
| `action_space` | 辞書か null | 行動の空間 (同じ形) |
| `guarded` | 真偽値 | 安全上の制約の結果の列 (`guard`, `guard_reasons`) があるか |
| `with_action_prob` | 真偽値 | 記録した方策が行動を選んだ確率の列 (`action_prob`) があるか |
| `episodes` | 整数 | 表に入れたエピソードの数 |
| `rows` | 整数 | 表の行の数 (見出しを除く) |
| `complete` | 真偽値 | 評価で走らせた全てのエピソードが表に入ったか |
| `dropped_episodes` | 整数 | 上限で表に入らなかったエピソードの数 (表の最後のエピソードの後のもの) |
| `created_at` | 文字 | 書いた時刻 (タイムゾーン付きの ISO 8601) |

- `with_action_prob` の無い説明は, 表に `action_prob` の列があるかで決める
- **新しいバージョンの読み方**: 知っているバージョンより新しい説明は, 読める項目だけを使い, 新しいバージョンの ML-Found の出力であることを利用者に知らせる (上の「読む側」). バージョンが 1 以上の整数でない説明はエラーとして読まず, 説明の無い表 (利用者の表) として読む

### 外から書くもの

学習中の実験のディレクトリに `STOP` を置くと, ML-Found が学習を止める. 中身が `now` (前後の空白と大文字・小文字は問わない) ならエポックの途中で止め, それ以外ならエポックの区切りで止める. ML-Found は `STOP` を消さない (同じ `Trainer` で `fit` を呼び直した場合を除く). `STOP` は通常のファイルとして置く. リンク, ディレクトリ, FIFO の `STOP` も, エポックの区切りで止める要求として扱うが, 中身は読まない (`now` と書いてもエポックの途中では止めない). 中身を読むのはリンクでない通常のファイルだけで, 先頭の 1 KiB までを読む. 1 KiB を超える場合は `now` でないものとする.

外のシステムが実験のディレクトリに書くのは, `STOP` と `name.yaml` (下の「name.yaml」) だけにする. メモやタグなど, 外のシステム自身の情報は, 外のシステムの保存場所に保存する. 実験の名前だけは例外で, ML-Dashboard が付けた名前を実験のディレクトリに置く. ML-Provide も推論の段階で同じ名前を使えるようにするため.

### name.yaml

学習・評価の段階で実験に付けた名前 (「rain の列を足した」など). 書くのは ML-Dashboard で, 読むのは ML-Dashboard と ML-Provide. 学習のスクリプトと ML-Found の学習は書かない.

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形式のバージョン (1) |
| `title` | 文字列 | 実験の名前. 前後の空白を除いて, 空でなく, 200 文字までの文字列 |

- 読み書きは ML-Found の `read_experiment_name(run_dir)` と `write_experiment_name(run_dir, title)` で行う. ML-Found のコードを使わずに読み書きする側も, 下の決まりに従う
- 書く側は, 一時ファイルに書いてから置き換える (読む側が書きかけを読まないため). 名前を外すときはファイルを消す
- 読む側は, 次の場合を「名前が無い」として扱う (画面を止めないため): ファイルが無い, 通常のファイルでない, 64 KiB を超える, 壊れた YAML (入れ子が深すぎるものを含む), 辞書でない, `format_version` が 1 以上の整数でない, `title` が文字列でない, または空, または 200 文字を超える
- 知っているバージョンより新しい `name.yaml` も「名前が無い」として扱う. 他のファイルと違い, 読める項目だけは使わない. 名前は `title` の 1 つの値だけなので, 意味が変わったかもしれない値を名前として出さないため

## 方策パッケージ (policy/, バージョン 1)

強化学習で学習した方策を, 安全上の制約と一緒に書き出すディレクトリ (`ml_found.rl.export_policy` が書く). 実験のディレクトリの `policy/` に置くことを推奨する. 任意のディレクトリなので, 置かない実験もある (実験のディレクトリのバージョンは変えない). 後続の推論の段階 (ML-Inference) と画面が, ML-Found のコードを使わずに読めるように形を決める.

```
policy/
├── policy.json     # 中身の説明 (下の表)
└── policy.pt       # 方策の重み (state_dict, cpu のテンソル)
```

`policy.pt` はモデルの `state_dict` 全体で, 行動を決めるのに使わない重みも入る (連続値の行動を選ぶ方策の, 対数の標準偏差 `log_std` と価値関数 `value` の重み, 行動を範囲に広げる幅 `action_scale` と真ん中 `action_center` のバッファなど). `head` が読むのはモデルの `forward` の出力だけなので, 読む側にとって使わないキーがあってよい.

- **バージョン**: `policy.json` の `format_version`. 安全上の制約を読み違えると危ないので, 他のファイルと違い, 読む側は知っているバージョンより新しいパッケージと, バージョンの無いパッケージを読まずに止まる. バージョンを変えない変更と上げる変更の区別は, 上の「バージョンの決まり」と同じ. ただし空間, `guards`, `fallback` に知らない項目があれば, 書き損じを見つけるために読まずに止まる (これらに項目を足す場合はバージョンを上げる). 最上位の知らない項目は無視する
- **実機**: 推論パッケージが含むのは, 方策と安全上の制約の説明まで. 実機で動かす仕組みは ML-Found と推論の段階の外にある. 方策を使ってよいか, 制約の範囲をどうするかは人が決める

### policy.json

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 | 形式のバージョン (1) |
| `kind` | 文字 | `policy` |
| `head` | 文字 | モデルの出力の読み方. `categorical` (行動ごとのスコア. 最も高い行動を選ぶ. 行動が `discrete` の場合) か `deterministic` (出力が行動. 行動が `box` の場合) |
| `observation_space` | 辞書 | 観測の空間. `box` だけ (下の「空間」) |
| `action_space` | 辞書 | 行動の空間. `discrete` か `box` |
| `guards` | 辞書 | 安全上の制約 (下の「guards」) |
| `weights` | 文字 | 重みのファイルの名前 (`policy.pt` に限る) |
| `weights_sha256` | 文字 | 重みのファイルの sha256 (16 進の小文字 64 文字). 読む側は値を確認し, 違えば読まない |
| `model_class` | 文字 | 書き出したモデルのクラスの名前 (`モジュール.クラス`). 読む側は同じ構成のモデルを用意する (コードは自動では読み込まない) |
| `created_at` | 文字 | 書き出した時刻 (タイムゾーン付きの ISO 8601) |
| `metadata` | 辞書 | 書き出した側の補足 (環境の名前, 学習の方法など). 形は決めない. 推奨の形は下の「metadata の推奨の形」 |

### 空間

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `type` | 文字 | `discrete` (番号で選ぶ) か `box` (数の配列) |
| `n`, `start` | 整数 | `discrete` の行動の数と最初の番号 (行動は `start` から `start + n - 1`). 真偽値は不可 |
| `shape` | 整数のリスト | `box` の形 |
| `low`, `high` | 数か null のリスト | `box` の要素ごとの下限と上限を平らにしたもの. null は制限なし (無限大). 数は有限 (NaN と Infinity は JSON の外なので書かない. 読む側はエラーにする) |

### guards

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `action_low`, `action_high` | 数か null のリストか null | `box` の行動の範囲. この範囲と空間の範囲のうち, 狭い方に clip する. null なら空間の範囲のまま |
| `allowed_actions` | 整数のリストか null | `discrete` で選んでよい行動. 最もスコアの高い行動が含まれなければ, 含まれる中の最も高い行動にする. null は全て |
| `observation_low`, `observation_high` | 数か null のリストか null | 止める条件. 観測の要素がこの範囲を外れたら, 範囲外のときの動き (`fallback`) にする. 要素の null とリストの null は制限なし |
| `fallback` | 辞書 | 範囲外のときの動き. `kind` が `stop` (止める), `handover` (元の制御に戻す), `action` (決めた行動 `action` にする. `discrete` は番号, `box` は数のリストで, 行動の範囲の中の値) |

安全上の制約は次の順に当てる. 結果は `action` (行動. `stop` と `handover` では null), `status` (`ok`, `clipped`, `fallback`, `stop`, `handover`), `reasons` (制約が働いた理由の文字列のリスト) の 3 つ.

1. 観測が次のどれかに当たれば, 範囲外のときの動きにする. 範囲は元の値で比べる
    - 数の配列でない (文字や, float にできない桁の大きな整数など)
    - 形が空間と違う (同じ大きさの平らな配列は可)
    - 有限でない値がある (float32 に丸めて無限大になるものも)
    - 止める条件の範囲の外にある
2. モデルがエラーになる, 出力を数にできない (桁の大きな整数も), 出力に有限でない値がある, 出力の大きさが違う, のどれかなら, 範囲外のときの動きにする
3. 行動の範囲を当てる (`box` は clip, `discrete` は選んでよい行動). 変えた場合は `clipped`
4. `box` の行動は float32 にする. 丸めで範囲の外に出た要素は, 範囲の内側で隣にある float32 に寄せる. 無限大になる場合と, 範囲に float32 が無い場合は, 範囲外のときの動きにする. 決めた行動 (`fallback` の `action`) も同じく寄せる

### metadata の推奨の形

`model_class` は読み込んだモジュールの名前 (スクリプトの隣の `model.py` なら `model.PolicyNet`) なので, それだけではモデルを組み立て直せない. 読む側 (推論の段階, 画面) が同じ構成のモデルを用意できるように, `metadata` に次の項目を書くことを推奨する. どれも任意で, 読む側は無い項目を分からないものとして扱う (推論パッケージのバージョンは変えない).

- `env_id`: 環境の名前 (`CartPole-v1` など)
- `algorithm`: 学習の方法 (`REINFORCE` など)
- `experiment`: 書き出した実験のディレクトリ (分かれば)
- `model`: 組み立て方の辞書. 次のどちらかを書く (両方でもよい)
    - `class` と `args`: クラスの名前 (`モジュール.クラス`) と, コンストラクタに名前で渡す引数の辞書 (`{"obs_dim": 4, "hidden_dim": 64, "n_actions": 2}` など). 読む側は同じクラスを用意し, `args` を渡して作る
    - `spec`: モデルの定義 (ML-ModelControl の定義のファイル) の場所. 推論パッケージのディレクトリからの相対パス (区切りは `/`) で書く. 定義はパッケージの中にコピーして置くことを推奨する (パッケージだけを渡しても組み立てられるように)
