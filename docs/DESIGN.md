# 設計

ML-Found の今の設計と決まりをまとめる.

## 1. 役割と位置づけ

PyTorch のモデルを config に従って自動で学習させる, 基盤のライブラリ. プロジェクトに git submodule として取り込んで使い回す.

プロジェクト側で書くのは **データ**, **モデル**, **1 ステップの計算** の 3 つだけで, 実験の管理と学習ループは ML-Found が担当する.
対象は学習までとする. 推論は, 推論の段階 (ML-Inference) かプロジェクトが行う.

「機械学習を全て GUI 上で行う」アプリは, 問題の設定, データの分析, モデルの作成・選定, モデルの学習・評価, 推論の段階に分けて作ることを目指している. ML-Found はその中で「モデルの学習・評価」の段階のうち学習を担当する (画面は ML-Dashboard). 単体でも使える. ML-Found が行う評価は 2 つに限る. 学習中の検証用データでの評価と, 学習の後にプロジェクトが書く, データ全体の評価の保存場所の用意である.

- プロジェクトの形 (README の「プロジェクトの構成」) と, 実験ごとに残すディレクトリの形は ML-Found が決める. ML-Dashboard は実験のディレクトリに残るファイルを読む. config の確認と学習の起動には ML-Found のコードを使う
- プロジェクトのスクリプトは, 人が書くか, 問題の設定の段階 (ML-Quest) が書き出す雛形を使う. どちらも同じ形のプロジェクトとして動く
- モデルの組み立て (ML-ModelControl) と推論 (ML-Inference) は対象外とする. Lightning などに依存せず, 素の PyTorch だけで書く

## 2. 他のリポジトリとの約束

形とバージョンの決まりの詳細は [FORMAT.md](FORMAT.md) にある.

| 約束 | 持つか読むか | バージョン |
| --- | --- | --- |
| プロジェクトの形 (`configs/default`, `configs/experiment`, 学習のスクリプト) | 持つ (ML-Dashboard と ML-Quest の雛形が使う) | バージョン 1 |
| 実験のディレクトリ (`config.yaml`, `source.yaml`, `run.json`, `progress.json`, `heartbeat.json`, `history.csv`, `final_model.pt` など) | 持つ (ML-Dashboard と ML-Inference が読む) | バージョン 1. ファイルごとのバージョンは FORMAT.md にある |
| 実験の名前 (`name.yaml`) | 持つ (ML-Dashboard が書き, ML-Dashboard と ML-Provide が読む. 読み書きの関数は `read_experiment_name` と `write_experiment_name`) | バージョン 1 (独自のバージョン). 新しいバージョンは名前が無いものとして読む |
| 何の実験か (`task.yaml`), データ全体の評価 (`evaluations/`), 見本 (`samples/`) | 持つ (ML-Dashboard が読む) | FORMAT.md の「task.yaml」「evaluations」「samples」. 見本の一覧はバージョン 2 (点群の `shift` は ML-EDA の書き出しと同じ向き). バージョン 1 も読む |
| 方策パッケージ (`policy/`) | 持つ (`policy.json` と `apply_guards` を使えば, 他の段階も同じ安全上の制約をかけられる) | バージョン 1 |
| 評価の軌跡の表 (`trajectories/<名前>.csv` と, 説明の `<名前>.json`) | 持つ (ML-EDA が読み, ML-Fathom が分析する. 利用者の手元の表も同じ列の決まりで読めるように, 一般的な表の形にする. ML-Found も, 方策の価値の推定 (`estimate_policy_value`) で自分の書いた表を読む) | バージョン 1 |
| ML-EDA が書き出したデータセット (`dataset.yaml`) | 読む (`task.dataset` から役割と正解を埋める. ml_eda には依存しない) | バージョン 2 と 3 (バージョン 3 は, バージョン 2 に項目ごとの前処理の手順を足したもので, 役割と正解の形は同じ). バージョン 1 と未知のバージョンではエラーで止まる. `task.yaml` の `dataset.format_version` にはバージョン 1 も書ける (辞書で直接書く場合) |
| 役割, 出力の形, 正解の種類, 正解の出どころを表す値の名前 | ML-Quest と ML-EDA の名前をそのまま使う | 無し |
| モデルの定義 (ML-ModelControl の定義の YAML. config の `model.spec`) | 中身を読まずに実験へコピーする (`model_spec.yaml`. ml_modelcontrol には依存しない) | 無し (ファイルのままコピーする) |
| 追加の依存の登録簿 (`describe_requirements`, `environment_packages`) と, Optimizer と Scheduler の登録簿 (`describe_optimizers`, `describe_schedulers`) | 持つ (ML-Dashboard と ML-Quest が読む. ML-Quest の雛形は, 学習のスクリプトが import する段階ごとのライブラリ (`eda`, `modelcontrol`, `inference`) を config の `requires` に書く. 既製のモデルを使う雛形は `huggingface` も書く) | 無し (関数の戻り値) |
| 画面が使う確認と読み込みの関数 (下の一覧) | 持つ (ML-Dashboard が使う. 公開するのは各パッケージの `__all__` にある名前だけで, 内部のモジュールの名前と場所は約束しない) | 無し (関数の戻り値) |

画面 (ML-Dashboard) は, 学習を始める前の確認, config の読み方, 実験のディレクトリの読み込みに, 次の公開の名前を使う. こうすると画面が同じ決まりを自分で持たずに済み, ML-Found の内部を変えても画面が壊れない.

- `ml_found.experiment`: `start_experiment` が出力先を作る前に行う確認のうち, 次のもの. 実験の名前 (`check_experiment_name`), 学習の設定 (`check_trainer_config`), 計算の精度がデバイスで使えるか (`check_precision(cfg, device)`), 再開元 (`check_resume_path(cfg, project_dir)`), 学習を始める前に読み込む重み (`check_init_weights(cfg, project_dir)`). ほかに, 見本の一覧と形式のバージョンの読み込み (`read_samples_index`) と, 評価のファイルの大きさの上限 (`MAX_EVALUATION_BYTES`) がある. 画面が, ファイルごとの理由を出すために評価を自分で読む場合も, `load_evaluations` と同じ上限を使う. モデルの定義を写さなかった理由の文 (`SKIP_REASONS`) もある. `source.yaml` の `model_spec` の `status` から文への辞書で, `copied` は無い. 文は `train.log` と同じで, 画面は写さずにここから読み, そのまま出す. そのため文は, いつ何が起きたかまで分かる 1 文 (「学習を始めたときに定義のファイルが無かったので、コピーしていません。」など) にし, 設定のキーの名前 (`config`, `model.spec`) は書かない. 同じ `status` でも書いた文字で変わる文 (`not_file` の末尾が区切りの場合と, `missing` の `..` の直前が無い場合) は公開しない
- `ml_found.training`: Optimizer と Scheduler の確認 (`check_optim_config`, `check_optim_params`, 引数の値の範囲を確認する `check_param_values(cls, params)`, 仮のパラメータで作れるかを試す `try_build_optim(cfg, device)`, 学習を始めるときに補う Scheduler の引数を返す `missing_data_size_params`). クラスの解決 (`resolve_optimizer_class`, `resolve_scheduler_class`). 名前付きの Optimizer の扱い (`uses_named_optimizers`, 名前ごとの config を返す `named_views`). Optimizer と Scheduler の引数の画面に出す名前 (`OPTIMIZER_PARAM_NAMES`, `SCHEDULER_PARAM_NAMES`. 引数の名前から名前への辞書). 名前は登録簿の引数の説明の最初の文で, 1 つのクラスだけが持つ引数には括弧でクラスの名前を添える. クラスによって意味が違う引数 (`alpha`, `gamma` など) は, 引数の名前の後の括弧にクラスごとの意味を並べる. 画面は写さずにここから読む. そのため説明の最初の文は短い名詞にし, 真偽値の引数も名詞にする (画面は値を「する」「しない」で出すため). 補足は「。」の後に書く
- `ml_found.config`: 「項目=値」の上書きの読み方 (`parse_overrides`) と, torch のクラスに渡す引数がある項目の名前 (`params_sections`. 名前付きの Optimizer の項目も含む)
- `ml_found.rl`: 方策の重みのハッシュ (`file_sha256`). 評価の軌跡の説明のバージョンと大きさの上限 (`TRAJECTORY_FORMAT_VERSION`, `MAX_TRAJECTORY_INFO_BYTES`). 画面が軌跡の一覧を作るために説明を自分で読む場合も, 同じ上限を使う. 記録した軌跡からの方策の価値の推定 (`estimate_policy_value`)

パッケージ (`ml_found`, `ml_found.experiment`, `ml_found.training`, `ml_found.utils`) は, 公開の名前を初めて使うときに, その名前を持つモジュールを読む. パッケージを読むだけでは PyTorch を読み込まない. `SKIP_REASONS` のような名前だけを使う画面が, 起動のときに torch を読まずに済むようにするためである. `ml_found.experiment.model_spec`, `ml_found.training.notes` (Optimizer と Scheduler の説明と範囲の表), `ml_found.training.status`, `ml_found.config` も torch を読まない (テストで, torch を読めない環境でも読めることを確かめる)

学習を始める前の確認は 1 つの関数にまとめず, 個別に公開する. 確認の順と扱いが, 最初のエラーで止まる `start_experiment` と画面とで違うためである. 例えば画面は, 必須の引数の不足を止めずに注意として出す (学習のスクリプトが `start_experiment` の前に補う場合がある). デバイスのエラーも, 残りの確認を済ませてから返す. 仮の Optimizer は cpu で作る.

## 3. 用語

| 用語 | 意味 |
| --- | --- |
| プロジェクト (project) | config と学習のスクリプトがあるディレクトリ. ML-Found を submodule として取り込む. 形は [FORMAT.md](FORMAT.md) の「プロジェクトの形」にある |
| config | 学習の設定. 既定の `configs/default/train.yaml` に, そこからの差分の `configs/experiment/train.yaml` を重ね, 「項目=値」で上書きする |
| 実験 (experiment) | 1 回の学習. 出力先 `<output_dir>/<name>/<日付>/<時刻>/` (実験のディレクトリ) に, config, 記録, チェックポイント, 状態を残す (下の「出力」) |
| step | 1 バッチ分の計算 (順伝播, loss, 指標) をする関数 `step(model, batch, phase)`. プロジェクトが書く (下の「学習スクリプトと step の決まり」) |
| チェックポイント (checkpoint) | 再開に使う `last.pt` と, ベストモデルの `best.pt`. 次の状態がある: モデル, Optimizer, Scheduler, 記録, 乱数, loader (強化学習では環境の乱数と状態) |
| ベストモデル (best) | 監視する指標 (`trainer.monitor`) が最も良かったエポックの重み. 学習の後の `final_model.pt` は, 既定ではこの重みになる |
| 方策パッケージ (policy) | 強化学習で学習した方策をまとめたもの (`policy/`). 方策の重み, モデルを組み立て直すための引数, 書き出した安全上の制約を含む (下の「方策の書き出しと安全上の制約」) |
| 追加の依存 (requirement) | 任意の機能に必要なライブラリの登録簿の 1 項目. ライブラリごとに, 入っているかの確認の方法と入れ方がある (下の「追加の依存」) |

- このライブラリが返す文 (エラー, 気付き, ログに出す文) と README に, ML-Studio の DESIGN の「言い換える語」にある語 (名詞の「確かめ」「知らせ」など) を書かない. 返す文には関数の名前も書かない
- 検査は `tests/test_screen_words.py` が見る. 見るのは日本語を含む文字列で, docstring とコメントは除く
- 動詞の「確かめる」「知らせる」と, 「文字の誤り率」「窓口」「お知らせ」は普通の言い方なので使ってよい (検査では止めない)
- 関数の名前は, 書き出すコードの雛形 (複数行の文字列) では見ない
- 検査が見つけるのは `describe_*` と, 名前の直後に `(` が付く関数の名前. `(` 無しの名前は検査で見つからないので, 書くときに気を付ける

## 4. コードの構成

```
ML-Found/
├── src/ml_found/
│   ├── config/             # config の型定義, 読み込み, 差分, 起動のしかた
│   ├── experiment/         # 出力先の作成, ロガー, シード, 環境の情報, 処理されなかったエラーの記録, 何の実験か, 評価と見本
│   ├── training/           # Trainer, Optimizer と Scheduler (と登録簿), Early Stopping, 重みの指数移動平均 (EMA), 微調整の補助 (混合精度, 学習前に読み込む重み, 学習するパラメータだけのチェックポイント), チェックポイント, 記録, 実験の状態, 生成した画像の FID, 各問題の評価指標 (異常検知, 効果の見積もり, 価格の最適化, 推薦, 需要の予測と発注)
│   ├── rl/                 # 強化学習: 経験の記録, 環境とやり取りする loader, REINFORCE, Actor-Critic, 方策パッケージと安全上の制約, 制約をかけた評価, 評価の軌跡の表, 記録した軌跡からの方策の価値の推定
│   └── utils/              # デバイス, バッチの転送, 学習曲線, パラメータの一覧, 追加の依存の登録簿, 出力先のファイルをリンクを辿らずに読む関数
├── examples/
│   ├── minibatch/          # wine データセットの分類. DataLoader で学習する例
│   ├── anomaly/            # 合成した表での異常検知. 正常な行だけでオートエンコーダーを学習し, Precision@K と PR-AUC を監視して, 評価の表に残す
│   ├── demand/             # 合成した日ごとの販売数から, 予測期間の需要を分位点で学習する. 水準 τ の分位点で発注数を決め, 前の期間と同じ数を発注した場合と見込みの損を比べて, 評価の表に残す
│   ├── fullbatch/          # グラフのノード分類. マスクで学習用と検証用を分ける例
│   ├── cartpole/           # CartPole の方策を学習し, 安全上の制約と一緒に書き出す (追加の依存 rl)
│   └── pendulum/           # Pendulum の連続値の行動の方策を Actor-Critic で学習する. 安全上の制約と一緒に書き出し, 制約をかけて評価する (追加の依存 rl)
├── tests/
├── CODING_STYLE.md         # コーディングスタイルの基準
└── pyproject.toml
```

## 5. 追加の依存

任意の機能に必要なライブラリは本体の依存に含めず, 追加の依存 (pip の extras) として, 必要なときだけ入れる. ML-Found は機能ごとに「必要なもの, 入っているかの確認の方法, 入れ方」の一覧 (登録簿) がある. 足りないまま使うと (入っていないか, バージョンが下限より古い場合), 次にすること (pip のコマンドか公式の手順) を案内して止まる.

| 機能 | 必要なもの (確認の方法) | 入れ方 |
| --- | --- | --- |
| `rl` | `gymnasium` 1.0 以上 (モジュールが見つかるかと, バージョン) | `pip install -e "./ML-Found[rl]"` (追加の依存 `rl`) |
| `mujoco` | `gymnasium` 1.0 以上と `mujoco` (モジュールが見つかるか. `gymnasium` はバージョンも) | `pip install -e "./ML-Found[mujoco]"`. 描画には OpenGL が必要 ([公式の手順](https://mujoco.readthedocs.io/en/stable/python.html)) |
| `ros2` | `rclpy` か `ros2` のコマンドのどちらか | pip では入らない. [公式の手順](https://docs.ros.org/) で入れ, setup のスクリプトを source してから Python を起動する |
| `cuda` | `torch.cuda.is_available()` | NVIDIA のドライバと, [PyTorch の手順](https://pytorch.org/get-started/locally/) に従って CUDA 付きの PyTorch を入れる |
| `fid` | `pytorch_fid` (モジュールが見つかるか. 生成した画像の FID のために特徴を取り出す Inception. 下の「生成した画像の FID」) | `pip install -e "./ML-Found[fid]"` (追加の依存 `fid`. torchvision と scipy も入る). 学習済みの重みは, 初めて使うときにダウンロードする |
| `huggingface` | `transformers` 4.40 以上 (モジュールが見つかるかと, バージョン. 既製のモデルを Hugging Face から読み込む) | `pip install -e "./ML-Found[huggingface]"` (追加の依存 `huggingface`). `sentencepiece` も一緒に入る (Marian などの tokenizer を読むのに要る. 要らないモデルも多いので確認はしない). モデルの重みは, 初めて使うときにダウンロードする |
| `eda` | `ml_eda` と `pyarrow` (ML-EDA. データセットの読み込みと前処理に使う. 書き出したデータセットは parquet) | `pip install "ml-eda[parquet] @ git+https://github.com/victor-von-pooh/ML-EDA.git"` (追加の依存 `parquet` で pyarrow も入る) |
| `modelcontrol` | `ml_modelcontrol` (ML-ModelControl. モデルの定義からモデルを作る) | `pip install "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git"` |
| `inference` | `ml_inference` (ML-Inference. 学習したモデルで予測し, 判断に使う) と `pyarrow` (データセットの parquet を読む) | `pip install "ml-inference @ git+https://github.com/victor-von-pooh/ML-Inference.git"` (ML-EDA (pyarrow を含む) と ML-ModelControl も一緒に入る) |

```python
from ml_found import MissingRequirementError, describe_requirements, require

try:
    require("rl")  # 無いか古ければ入れ方を示す MissingRequirementError (ImportError の子) を送出
except MissingRequirementError as error:
    print(error)  # 入れ方の案内
entries = describe_requirements()  # 全ての機能の一覧 (JSON にできる)
```

- `describe_requirements(names=None, check=True)` は, 機能ごとに次の値を返す: `name`, `description`, `checks` (確認の方法ごとの `kind`, `name`, `ok`, `error`, `version`, `min_version`), `match` (`all` か `any`), `available`, `install` (`kind` が `pip` か `guide`, `extra`, `packages`, `url`, `command`, `extra_command`), `note`. 画面 (ML-Dashboard) のカードや, 問題の設定の受け渡し (ML-Quest) で, 足りないものを早めに知らせるために使う. `check=False` では確認しない (`ok` と `available` は `None`. JSON では null)
- 確認では import せずにモジュールを探す (`importlib.util.find_spec`). そのため, 一覧を作るだけでは重いライブラリを読み込まない. ただし `a.b` のような名前では, 親のパッケージ `a` を import する
- バージョンの下限 (`min_version`) がある確認では, 見つかったモジュールのバージョンを, import せずにパッケージの情報から読む (`importlib.metadata.version`. 読むパッケージの名前は `distribution`, 無ければ `name`). 下限より古ければ満たしていない (`ok` が `false`) とする. このとき `version` に入っているバージョンを, `error` に「バージョン 0.29.1 は古い. 1.0 以上が必要」のような説明を入れる. `require` は, 入っていない場合と同じ入れ方を添えて止まる. エラーの 1 行目は「必要なもののバージョンが足りません: gymnasium (0.29.1. 1.0 以上が必要)」となる. `MissingRequirementError` の `outdated` にはバージョンが足りないものが, `missing` には入っていないものが入る. pip のコマンドはバージョンの指定を含むので, そのまま実行すれば古いバージョンを入れ替えられる
- 下限は, pyproject.toml の任意の依存の下限と同じにする (テストで pip の指定と一緒に確認する). 今の下限は `gymnasium>=1.0`, `transformers>=4.40`, `sentencepiece>=0.2` で, `mujoco` と段階ごとのライブラリは下限が無い. バージョンの文字列は PEP 440 の順で比べる (`1.0.dev1 < 1.0a1 < 1.0rc1 < 1.0 < 1.0.post1`. `1.0` と `1.0.0` は同じ). `+` の後のローカルのバージョン (`2.11.0+cpu` の `cpu`) とエポック (`1!`) は比べない (`1!0.1` は 1.0 以上とみなさず, 止まる側に倒す). 比べ方は ML-Found が持ち, `packaging` には依存しない. バージョンを読めない場合 (パッケージの情報が無いか, 読めない形のバージョン) は止めない. `ok` を `true` にし, `error` に確認していないことを残す
- プロジェクトの機能は `register_requirement(name, description, checks, install, match, note)` で追加できる (`ml_found.utils`. ML-Found の機能の名前は上書きできない). `module` の確認には `min_version` と `distribution` も書ける. 次の場合はエラーになる: 他の種類の確認に書いた場合, 読めないバージョンの文字列の場合, `distribution` が pip で入れるパッケージの名前の形でない場合 (`[`, バージョンの指定, 空白を含む場合)
- `environment_packages(names, include_found=True, revisions=None)` は, プロジェクトの仮想環境を作るときに 1 回の `pip install` に渡す指定の一覧を返す. 先頭は ML-Found 自身 (`ml-found @ git+https://github.com/victor-von-pooh/ML-Found.git`. `include_found=False` で除く) で, 続けて各機能の pip の指定を書いた順に並べる (同じ指定は 1 回だけ). pip で入らない機能 (`ros2`, `cuda`) は含めないので, `describe_requirements` の入れ方で案内する. 登録簿に無い名前はエラーになる. 画面 (ML-Dashboard) がプロジェクトの環境を作るときに使う
- `environment_packages` に `revisions` (パッケージの名前からコミットへの対応. 例 `{"ml-found": "78be9ea...", "ml-eda": "a703f70..."}`) を渡すと, git の URL で入れる指定 (ML-Found 自身と段階ごとのライブラリ) の後ろに `@<コミット>` を付け, そのコミットに固定する. 名前は大文字と小文字, `_` と `.` と `-` を区別しない. コミットは小文字の 16 進の 7〜40 文字にする. それ以外の値と, git の URL で入れるパッケージに無い名前 (打ち間違いなど) はエラーになる. 対応に無いライブラリと, 渡さない場合は git の `main` のまま. 学習の環境に, 画面が動いているのと同じバージョンのライブラリを入れるためで, どのコミットを渡すかは呼ぶ側 (ML-Dashboard) が決める. `main` から入れると, `main` が変わるたびに誰も確認していない組み合わせが入りうる. どのコードで学習したかも, 記録からたどれなくなる
- `inference` は, ML-Inference が求める ML-EDA (`parquet`) と ML-ModelControl も git の URL で並べる. pip は ML-Inference の `tool.uv.sources` を読まないので, 並べないと PyPI を探して失敗する. コミットを固定したときは, 並べたものも同じ対応で固定する. uv で入れる場合は `--no-sources` を付ける (付けないと, ML-Inference の `tool.uv.sources` の `main` の URL と固定した URL がぶつかって止まる)
- `huggingface` の名前と下限は, ML-EDA, ML-ModelControl, ML-Inference の追加の依存 `huggingface` と同じにする. こうすると既製のモデルを使う課題で, 利用者は 1 つの名前を覚えれば, データの分析, 学習, 推論の 3 つの段階に同じ依存を入れられる
- 段階ごとのライブラリ (`eda`, `modelcontrol`, `inference`) は PyPI に公開していないので, git のリポジトリから入れる. これらは ML-Found の追加の依存 (`extra`) にはしない. ML-Found が他の段階のライブラリに依存しないためである

学習に必要な機能は, config の一番上の `requires` に, 機能の名前のリストで書ける (例: `requires: [rl]`). `start_experiment` は, 出力先を作る前に書いた順に `require` で確認し, 足りなければ入れ方を示す `MissingRequirementError` で止まる. 画面 (ML-Dashboard) も同じ項目を読み, 足りないまま学習を起動しない. そのため, 画面から始めても端末から始めても同じ決まりで止まる.

```yaml
# configs/default/train.yaml
requires: [rl]
```

- 値は文字列のリスト (1 つだけでもリストにする). 次の場合はエラーになり, 登録簿の名前を添える: リストでなく文字列 1 つの場合, 同じ名前が 2 回ある場合, 登録簿に無い名前の場合. 書かないか `null` の場合は何も確認しない. 値の参照 (`${...}`) は解決してから読む
- default に書くと, そのプロジェクトの全ての学習に効く. experiment の config は default に無い項目を書けない. 学習ごとに変える場合は, default に `requires: []` などを書いておき, experiment で置き換える. リストは置き換わり, 足し合わされない (例: default の `requires: [rl]` を, experiment の `requires: []` で外す)
- プロジェクトの機能 (`register_requirement`) の名前も書ける. ただし `start_experiment` の前に登録する. 画面は, 自分のプロセスで登録されていない名前を注意として出すだけで止めない. 実際に足りなければ `start_experiment` が止める
- 書いた名前だけを確認するので, 書き忘れは見つけられない (その場合は, 学習のスクリプトの `require` や `make_env` が止める)

## 6. config の決まり

default には, ML-Found の項目とプロジェクト固有の項目を書く.
ML-Found の項目のうち, 書かなかったものは既定値になる.

experiment で書けるのは, default にある項目の値だけである. 項目の追加や構造の変更はエラーになる.
例外は `optimizer.params` と `scheduler.params` で, クラスを変えると必要な引数も変わるので自由に書ける.
クラス名を変えた場合, default に書いた引数は捨てられる.

**参照 (`${...}`) の確認**: `start_experiment` は, 他の確認より先に (出力先を作る前に), config 全体の参照を解決できるかを確認する. 読み込み関数 (`load_config` など) も, 差分を求める前に同じ確認をする. そのため, 読み込みの後に書き込んだ値も, 読み込み関数を通らない config も, 同じ決まりで止まる. 解決できない参照は全て, 項目の場所 (`model.dim`, `paths[1]` など), 書いた参照, 理由を並べた `ValueError` になる. 次の場合をエラーとする.

- 無い項目を指す参照 (`${data.dim}` で, `data.dim` が無い)
- 無い環境変数の参照 (`${oc.env:NAME}` で既定値を書かず, 環境変数も無い). 既定値を書いた場合 (`${oc.env:NAME,既定値}`) と, 環境変数がある場合は止めない
- 登録されていない resolver の参照. プロジェクトで登録した resolver は, `start_experiment` の前 (読み込み関数を使う場合はその前) に登録すれば使え, 確認のときにも呼ばれる (resolver がエラーを出した場合は, エラーの種類を添えて止まる)
- 循環する参照 (`a: ${b}` と `b: ${a}` など)
- 値の決まっていない項目 (`???`) を指す参照. `???` そのものはエラーにしない

エラーの文には, 解決した値 (環境変数の値など) と OmegaConf のエラーの文 (値を含みうる) を入れない. 入れるのは項目の場所, 書いた参照, 理由だけである (「25. 安全」). 確認では参照を解決するので, resolver を 1 回呼ぶ. そのため `use_cache` の無い resolver (乱数や時刻など) では, 確認で得た値と, `config.yaml` に保存する値や学習で読む値とが異なりうる. 呼ぶと副作用のある resolver は, 呼ばれる回数が 1 回増える.

`start_experiment` は出力先を作る前に, `optimizer.params` と `scheduler.params` について次を確認する.

- 名前がクラスの引数にあるか (typo の確認)
- 必須の引数 (`StepLR` の `step_size` など) があるか
- 値が登録簿の範囲 (下の `describe_optimizers()` などが返すもの) に入るか. 例えば `lr` は 0 以上, `ReduceLROnPlateau` の `factor` は 0 以上 1 未満. 範囲は意味のある値の範囲で, PyTorch の確認より狭いものもある (`momentum` は 1 以下など)

補間 (`${...}`) は解決した値で確認する. 範囲がある引数に, 引用符で囲んだ数や真偽値を書いた場合もエラーにする. 値の範囲を確認するのは torch のクラスだけで, 自作のクラスは確認しない. 任意の名前の引数 (`**kwargs`) や位置専用の引数を受け取る自作のクラスも確認しない. 最後に, 学習と同じデバイス上の仮のパラメータで Optimizer と Scheduler を実際に作ってみる (データの量で決まる引数は仮の値で補う). これで, 範囲が無い引数や自作のクラスの値のエラー (PyTorch やクラスが作るときに出すエラー) も見つかる. 値の決まっていない引数 (`???`) がある場合は, 作ってみる確認はしない (解決できない補間は, その前の確認でエラーになる). 自分で作った Optimizer や Scheduler を `Trainer` に渡す場合も config の引数は確認するので, 使わない引数は消しておく.

選べる Optimizer と Scheduler の情報は, `describe_optimizers()` と `describe_schedulers()` で取得できる. ダッシュボードの入力フォームなどに使う. 取得できる情報は次の通り.

- 引数ごとの種類, 既定値, 必須か, 説明, 範囲. 範囲の端を含まない場合は `exclusive_minimum` と `exclusive_maximum` が true. 実装の都合で使う引数は `advanced` が true
- そのまま使えるか (`supported`. 使えない理由は `note`)
- closure が必要か (`requires_closure`. Optimizer のみ)
- 勾配を使うか (`uses_gradients`. Optimizer のみ)

Muon と SparseAdam はそのままでは使えないので, `supported` を false にして理由を返す. 他の Scheduler を組み合わせるものと, 関数を受け取るもの (`SequentialLR`, `ChainedScheduler`, `LambdaLR`, `MultiplicativeLR`) は返さない.

プロジェクトで作った Optimizer は, `register_optimizer` で登録すると, config の `optimizer.name` に名前だけで書ける. `describe_optimizers()` の結果にも加わる (ダッシュボードの登録簿には, ダッシュボードのプロセスで登録しないと出ない). 範囲を渡した引数は, torch のクラスと同じく出力先を作る前に確認する. 登録は `start_experiment` の前に行う (再開するスクリプトでも登録する). 登録できるのはプロジェクトのクラスだけで, torch のクラス, torch のクラスと同じ名前, 登録済みのクラスの別名は使えない. `param_notes` は引数ごとの辞書で, `description`, `minimum`, `maximum`, `exclusive_minimum`, `exclusive_maximum` を項目に持つ. 任意の名前の引数 (`**kwargs`) を受け取るクラスには範囲を渡せない. 登録は `unregister_optimizer(name)` で外せる. ダッシュボードから起動する場合は, ダッシュボードのプロセスでは登録されないので, config の名前を `custom_optim.Lion` のようにモジュールのパスで書く.

```python
from ml_found.training import register_optimizer

register_optimizer(
    Lion, description="符号だけを使う Optimizer",
    param_notes={"lr": {"description": "学習率", "minimum": 0.0}}
)
```

```python
from ml_found.training import describe_optimizers

adam = next(spec for spec in describe_optimizers() if spec["name"] == "Adam")
print([(param["name"], param["default"]) for param in adam["params"]])
```

## 7. 学習スクリプトと step の決まり

上書きは experiment の後に重なる. experiment と同じく default にある項目だけを書け, `diff.yaml` にも残る. 上書きでクラス名を変えると, default と experiment に書いた前のクラスの引数は捨てられる. 値は YAML として読むので, `scheduler.name=null` で Scheduler を使わない設定にできる. 項目の削除 (`~`) と追加 (`+`) の書き方には対応していない.
独自の引数 (`--seed` など) がある学習スクリプトでは, 自分の parser に `add_config_arguments(parser)` で `--experiment` と上書きの引数を加え, 読み込んだ引数を `load_config_from_args(project_dir, args)` に渡す. パスや上書きを自分で決める場合は, `load_config(default_path, experiment_path, overrides)` を使う.

`start_experiment` が返す `Experiment` は, 次の値がある.

- 学習に使う config (`cfg`)
- プロジェクトのディレクトリ (`project_dir`)
- 実験の出力先 (`run_dir`. `<output_dir>/<name>/<日付>/<時刻>/` の `Path`)
- ロガー (`logger`)
- デバイス (`device`)
- モデルの定義のコピーの場所 (`model_spec_path`. コピーした場合は `run_dir / "model_spec.yaml"`)
- コピー元の定義のファイル (`model_spec_source`. プロジェクトの中の絶対パス)

`model_spec_path` と `model_spec_source` は, コピーしなかった場合と `model.spec` が無い場合は `None` になる. モデルを作るのに使ったファイルを残したい場合は, `run_dir` にコピーする. モデルの定義 (ML-ModelControl) は, config の `model.spec` に場所を書けば `start_experiment` がコピーする (下の「モデルの定義のコピー」).

**モデルの定義のコピー**: config の `model.spec` (相対パスはプロジェクトから辿る) にファイルがあれば, `start_experiment` は出力先を作る前にそれを読む (学習を始める時点の中身). 出力先を作った後, 中身を変えずに `model_spec.yaml` としてコピーし, 場所と中身の sha256 を `source.yaml` の `model_spec` に書く. こうすると, 出力先だけで何を使って学習したかが分かり, 同じモデルで起動し直せる. ML-Found は定義の中身を読まない (ml_modelcontrol に依存しない) ので, 定義のエラーはモデルを組み立てるときに分かる.

- `model.spec` が無い場合と空 (`null` か空白だけの文字列) の場合は何もしない (`source.yaml` の `model_spec` は null). 文字列でない値 (`123` など) もコピーせずに null とし, そのことを `train.log` に 1 行書く. 解決できない参照 (`${nope}` や, 無い環境変数の `${oc.env:NAME}` など) も, 定義を読む段階 (`read_model_spec`) では null とする. ただし `start_experiment` は, それより先に参照の確認 (「6. config の決まり」) で止まる. `model` はプロジェクトの項目なので, ML-Found は `model.spec` 以外を読まない
- コピーできない場合はコピーせず, 理由を `status` に残して `train.log` に書き, 学習は続ける (例外で止めない). 定義を組む前に仮のモデルで学習するプロジェクトがあり, コピーは学習の補助にすぎないためである. 理由は次の通り. ファイルが無い場合と, `..` の直前の要素が無いかディレクトリでない場合 (`nosuch/../m.yaml`. OS では開けない) は `missing`. 場所として読めない書き方 (存在しないユーザーの `~`, ヌル文字など) は `invalid`. コピーを書けなかった場合 (出力先に書けない, 同じ名前のディレクトリがあるなど) は `write_failed`
- 実験に思わぬファイルをコピーしないため, 次のものはコピーしない. プロジェクトの外を指す場所 (`outside`). 場所そのものか途中のディレクトリがシンボリックリンクのもの (`link`). 通常のファイルでないもの (`not_file`. 末尾が区切りの `m.yaml/` と `m.yaml/.` も含む). 読めないもの (`unreadable`). 16 MiB を超えるもの (`too_large`. 誤って重みのファイルなどを指した場合に丸ごと読まないため). リンクには Windows のジャンクションも含む. リンクの後の `..` (`extlink/../m.yaml` など) も `link` とし, そのときだけ `path` を正規化せずに書いた文字列のまま残す (リンクと関係の無い `..` は正規化する). POSIX では, `..` を消して正規化した場所と OS が開く場所が異なるためである. ファイルを開くときは最後の要素のリンクを辿らず (`O_NOFOLLOW`), 開いたものがプロジェクトの中の同じファイルかを確認してから読む. 確認の後に途中のディレクトリを入れ替えられた場合でも, 外のファイルをコピーしないためである. プロジェクトに至るまでのリンク (macOS の `/tmp` など) は問わない. リンクを通した場所で書いた絶対パスも, プロジェクトの中として扱う
- `trainer.resume_from` で再開する学習でもコピーする. 再開でも今の定義から組み立て, 再開元の重みを strict に読むので, 学習が動いた時点で今の定義がその実験の定義になる. 再開かどうかは `config.yaml` の `trainer.resume_from` で分かる. 同じ `Trainer` で `fit` を呼び直す場合は同じ実験なので, 最初にコピーしたものが残る
- コピーしたファイルは, `config.yaml` と同じ権限 (umask に従う) で作る. 学習のスクリプトが, 学習の後に同じ名前でコピーし直しても上書きできる (そのときの中身は `sha256` と合わないことがある)

**データセットの記録**: `start_experiment` は出力先を作る前に, config の `data.dataset` (相対パスはプロジェクトから辿る) の場所を読み, 場所, 読めたか, 中身の sha256 を `source.yaml` の `dataset` に書く. 学習・評価の段階が, データセットを書き出し直した後に「実験が古い」と表示できるようにするためである. モデルの定義の sha256 と同じく, 実験がどのデータセットで学習したかを表す目印になる. 場所がディレクトリなら, 中の `dataset.yaml` の sha256 を使う. `dataset.yaml` が無い, ファイル 1 つのデータセット (表など) は, そのファイルの sha256 を使う. 形は `model_spec` と同じく `path`, `status`, `sha256` (FORMAT.md の「source.yaml」).

- `data.dataset` が無い場合, 空の場合, 文字列でない場合, 解決できない参照の場合は何もしない (`dataset` は null). `data` はプロジェクトの項目なので, ML-Found は `data.dataset` の場所以外を読まない. `dataset.yaml` の中身の形も確認しない (`task.dataset` の読み方とは別で, 目印を残すだけ)
- sha256 を求められない場合は, 理由を `status` に残して学習を続ける (例外で止めない). 理由は次の通り. 場所が無い場合と, ディレクトリに `dataset.yaml` が無い場合は `missing`. 通常のファイルでない場合は `not_file` (末尾が区切りの `table.csv/` も含む). 読めない場合は `unreadable`. 場所として読めない書き方と, リンクの後の `..` (`link/../d`) は `invalid`. 後者は, 正規化すると OS が開く場所と違う場所になるので sha256 を求めず, `path` は書いた文字列のまま残す
- コピーせずに sha256 だけを求めるので, モデルの定義と違い, プロジェクトの外とリンクも辿る (データセットは外やリンク先に置くことがあるため). FIFO などの通常のファイル以外は開かない. 表の大きさに上限は置かず, 一定の大きさずつ読む
- `trainer.resume_from` で再開する学習でも求める. 同じ実験のディレクトリに既に `dataset` があれば, 最初の値が残る (`model_spec` と同じ)

**ジョブの識別子の記録**: 学習・評価の段階 (ML-Dashboard) は, ジョブのプロセスを起動するときに, 環境変数 `ML_FOUND_JOB_ID` にジョブの識別子を設定する. `start_experiment` はこの値が識別子の形 (`0`〜`9` と `a`〜`f` を使った 12 桁の 16 進数) に合えば `source.yaml` の `job` に書き, 書けた後に環境変数から消す. 推論の段階が, 推論の結果から元のジョブをたどれるようにするためである. 同じプロセスで最初の実験だけに書き, 2 つ目以降の実験と, 消した後に起動するプロセスには渡さない. 1 つのジョブが実験を 2 つ以上作るとき, 別の実験に同じ識別子を書かないためである. 値が無い場合と形に合わない場合は null を書く. 形と決まりは FORMAT.md の「source.yaml」.

**モデルは定義のコピーから組み立てる (推奨)**: 学習のスクリプトは, `model.spec` の場所ではなく, `Experiment` の `model_spec_path` (コピーした `model_spec.yaml`) からモデルを組み立てる. コピーの中身は `source.yaml` の `sha256` と一致するので, 記録した定義と学習に使った定義がそろう. `sha256` は `start_experiment` が読んだ時点の中身である. そのため `model.spec` の場所 (か別の場所) から組み立てると, 別の時点 (`start_experiment` の前や後) に書き換えた定義を使い, 記録と一致しないことがある. `model_spec_path` が `None` の場合 (コピーしなかった場合. 理由は `source.yaml` の `status` と `train.log`) は, 記録に `sha256` が無いので, プロジェクトの定義から組み立てても記録との食い違いは起きない.

- 定義の中の相対の参照 (外部の重みのファイルなど) は, コピーのある `run_dir` ではなく, 元の定義の場所から辿る. 組み立てる関数には, 相対の参照の起点として `model_spec_source.parent` を渡す (渡さずにコピーのディレクトリから辿ると, 参照したファイルが見つからない). ML-Found がコピーするのは定義のファイルだけで, 定義が参照するファイルはコピーしない
- 定義のエラーで空の出力先が残らないように, 元の定義の確認 (組み立てずに形を確認する関数など) は `start_experiment` の前に行う. 組み立てはコピーから行う

```python
# 元の定義を確認してから実験を始める (エラーなら出力先を作る前に止まる)
check_spec(project_dir / cfg.model.spec)
experiment = start_experiment(cfg, diff, str(project_dir))

# コピーがあればコピーから (相対の参照は元の定義の場所から辿る),
# 無ければ (仮のモデルなど) プロジェクトで組み立てる
if experiment.model_spec_path is not None:
    model = build_model(
        experiment.model_spec_path,
        base_dir=experiment.model_spec_source.parent
    )
else:
    model = build_fallback_model(cfg)
```

`check_spec`, `build_model`, `build_fallback_model` はプロジェクトで用意する. 例えば ML-ModelControl では, 定義の確認に `infer` を, 組み立てに `build_model(path, base_dir=...)` を使える (`base_dir` を省くと, 定義のファイルのディレクトリから辿る).

`step(model, batch, phase)` の決まりは以下の通り.

- `batch` は, ML-Found がデバイスに移してから渡す
- `phase` は, 学習時に `"train"`, 検証時に `"valid"` になる (`trainer.eval_train: true` の場合, 学習用データを評価し直すときは `"train_eval"`)
- 戻り値は辞書で, `loss` は必須. その他の値は `train/acc` や `valid/acc` のように指標として記録され, 学習曲線も描かれる
- `loss` が nan か無限大になったら, エラーで止める. エラーの文には, よくある原因 (データセットに残った欠損 (nan) か無限大, 大きすぎる学習率) と確かめることを書く. この文は ML-Dashboard の画面に出るので, 利用者が次に何を見ればよいかを分かるようにするため
- 指標は 1 つの値にし, 名前には `/` を使わない (学習曲線の画像のファイル名に使うため)
- 指標は, バッチのサンプル数で重み付けして平均する. サンプル数は自動で推定するが, 戻り値に `batch_size` を入れるとその値を使う. 推定できない場合 (テンソルを含まないバッチなど) は 1 として扱い, `train.log` に警告を 1 回出す
- 重み付き平均してよいのは, loss, MAE, accuracy のように「サンプルごとの値の平均」になる指標だけである. RMSE, AUC, F1 のようにエポック全体から求める指標は, 下の `on_epoch_end` で求める
- 平均せずに記録だけしたい値 (KL の重みのようなスケジュールの値など) は, 戻り値の `extra` に「名前: 値」の辞書で入れる. `train/` や `valid/` を付けずに, エポックの最後に返した値を `history.csv` の列に記録する (学習率の `lr` と同じ扱い). 検証でも返した場合は, 検証の値が残る (`trainer.eval_train` の評価し直しで返した値は記録しない). 名前は空でない文字列にする. 次の名前は使えない: `/`, カンマ, `=` を含む名前, `epoch`, `lr`, `optimizers` を使う場合の `lr_<名前>`, 指標と同じ名前 (`loss` など. 学習曲線で混ざるため). 値は数か, 要素が 1 つのテンソル. `extra` という名前の指標は返せない

## 8. フルバッチ学習

グラフ全体のように 1 度に全てのデータを流す場合は, 要素が 1 つのリストを渡す.
学習用と検証用で同じデータを使い, `phase` に応じてマスクを使い分ける.

```python
def step(model: nn.Module, batch: dict, phase: str) -> dict:
    mask = batch[f"{phase}_mask"]
    ...


history = trainer.fit([graph], [graph])
```

`trainer.eval_train: true` と一緒に使う場合は, `phase` に `train_eval` も渡るので, `train` のマスクに読み替える (`"train" if phase == "train_eval" else phase`).

## 9. 継承して細かく変える

`Trainer` を継承すると, 次のメソッドを上書きできる.

| メソッド | 呼ばれるタイミング | 用途 |
| --- | --- | --- |
| `step(batch, phase)` | バッチごと | `step_fn` を渡す代わりに書く |
| `on_epoch_start(phase)` | エポックの学習または検証の前 | 予測を集める入れ物を用意する |
| `on_epoch_end(phase)` | エポックの学習または検証の後 | AUC など, バッチの平均では求められない指標を辞書で返す. 指標は `train/` や `valid/` (評価し直しでは `train_eval/`) を付けて記録される. `valid` では検証するエポックだけで呼ばれるので, 重い評価は `phase == "valid"` のときに書く (「検証の間隔」) |

継承したクラスの中では, `self.epoch` (今のエポック) と `self.global_step` (パラメータの更新回数) を参照できる.
`step_fn` を渡す形では引数にエポックが渡らない. エポックに応じて loss を変える場合 (KL annealing など) は, 継承して `self.epoch` を使う.

`__init__` を上書きする場合は, 親クラスに `step_fn` などを渡してから自分の属性を足す.

```python
class MyTrainer(Trainer):
    def __init__(self, model: nn.Module, experiment: Experiment, pos_weight: torch.Tensor):
        # step を上書きするので step_fn は None
        super(MyTrainer, self).__init__(model, experiment, None)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(self.device))
```

ほかにも次のメソッドを上書きできる.

| メソッド | 用途 |
| --- | --- |
| `update_parameters(loss)` | 更新の手順を変える. 例えば, `super().update_parameters(loss)` の後に, 自分で持つ平均の重みを更新する (`trainer.ema.decay` の EMA は, `super().update_parameters(loss)` の中で更新される). 学習のバッチごとに呼ばれる. 勾配を蓄積する設定 (`trainer.accumulate_grad_batches`) では, 実際に更新した回だけ `self.global_step` が増える (自分の処理を更新の回だけに限る場合は, 呼ぶ前と後の `global_step` を比べる). バッチ数が無い loader では, 端数のバッチの更新をエポックの終わりに `update_parameters` の外で行う |
| `extra_state_dict()` | チェックポイントに加える状態を辞書で返す (EMA の重み, ML-Found の外で作った Optimizer など). `load_extra_state_dict(state)` も合わせて上書きすると, 再開時に状態が戻る |
| `eval_model()` | 検証, ベストモデルの判定, `final_model.pt` に使うモデルを返す (既定は `self.model`. `trainer.ema.decay` を使う場合は EMA のモデル). 自分で持つ平均の重みで検証する場合は, そのモデルを返す |

EMA は `trainer.ema.decay` を設定するだけで使える (「重みの指数移動平均 (EMA)」). 以下は, 設定に無い平均の取り方 (更新の間隔を空ける, 減衰率を学習の進捗に応じて変えるなど) を自分で書く場合の決まりと例である.

`eval_model` を上書きした場合の動作は次の通り.

- 検証と, 学習用データの評価し直しでは, `step_fn` にこのモデルが渡され, 推論モードになる. `step` を上書きしている場合は, 学習以外 (`phase` が `valid` か `train_eval`) のときに自分で `self.eval_model()` を使う
- ベストモデルの重みはこのモデルから取り, 学習後に `self.model` に戻す. ベストモデルに戻さない設定 (`restore_best: false` か `select_best: false`) では, 最後の時点でのこのモデルの重みを `self.model` に読み込み, `final_model.pt` に保存する. どちらの場合も `self.model` に読み込むので, このモデルは `self.model` と同じ名前と形の重みがある必要がある (違う場合は学習を始める前にエラーになる)
- `last.pt` と `best.pt` の `model` には, 学習している `self.model` の重みをそのまま入れる (再開に使うため). ベストモデルの重みは, `best.pt` でも省かずに `checkpoint` の `best_model` に入れる. 重みだけの `best.pt` (`best_weights_only: true`) の `model` は, このモデルのベストモデルの重みになる
- このモデルの状態 (EMA の重みなど) は, 自分で `extra_state_dict` と `load_extra_state_dict` を使って保存し, 戻す. 戻さないと, 再開した学習ではこのモデルが作り直された状態から始まる
- 再開時に `last.pt` にベストモデルの重みが無い場合 (`last_with_best: false`) は, 再開元のエポックがベストでも `best.pt` から戻す
- エポックの途中で止めた場合, このモデルの状態は, `extra_state_dict` で保存していれば前のエポックの状態に戻る. 保存していない場合は戻せないので, `final_model.pt` は途中までの重み (`final_weights` は `partial`) になり, 警告が出る
- 検証しない場合は, `train/loss` (学習している `self.model` で計算した値) でベストモデルを判定し, このモデルの重みを記録する. EMA の重みの良し悪しで選ぶには, 検証用のデータを渡す
- `torch.optim.swa_utils.AveragedModel` は, 既定では BatchNorm の統計量を平均せず, 学習しているモデルの値をコピーする (`use_buffers=True` にすると平均する)

```python
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ml_found import Experiment, Trainer


class EMATrainer(Trainer):
    def __init__(self, model: nn.Module, experiment: Experiment, step_fn, decay: float):
        super(EMATrainer, self).__init__(model, experiment, step_fn)
        self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(decay))

    def update_parameters(self, loss: torch.Tensor) -> None:
        super(EMATrainer, self).update_parameters(loss)
        self.ema.update_parameters(self.model)

    def extra_state_dict(self) -> dict:
        return {"ema": self.ema.state_dict()}

    def load_extra_state_dict(self, state: dict) -> None:
        # extra の無いチェックポイントからの再開では空の辞書が渡される
        if "ema" in state:
            self.ema.load_state_dict(state["ema"])

    def eval_model(self) -> nn.Module:
        return self.ema.module
```

`on_epoch_end` は, 勾配の計算を止める範囲の外で呼ばれる (検証の後でも勾配の計算が有効). 中で推論する場合は `torch.no_grad()` を書く.
指標を返さない場合 (画像を保存するだけ, など) は空の辞書を返す. `step` の指標と同じ名前は使えない (エラーになる).
Optimizer や Scheduler を自分で作る場合は, `Trainer(model, experiment, step, optimizer, scheduler)` のように渡す.
渡した Scheduler にも, config で作った場合と同じく, `scheduler.interval` と ReduceLROnPlateau の確認を行う.
自分で作った Scheduler は `config.yaml` に残らない. クラス名と主な引数は `run.json` の `optimizers` (`scheduler` と `scheduler_params`) に, クラス名と状態は `train.log` に残る. `scheduler_params` の形は [FORMAT.md](FORMAT.md) の「run.json」の節にある. config から作った Scheduler も同じ形で書く.

## 10. Scheduler の総ステップ数と warmup

`OneCycleLR` の総ステップ数 (`total_steps`, または `epochs` と `steps_per_epoch`) は, 書かなければ `fit` が学習を始めるときに補う. `steps_per_epoch` は, `scheduler.interval: step` なら学習用データのバッチ数 (`len(train_loader)`), `epoch` なら 1 (1 エポックに 1 回進めるため) にする. `epochs` は `trainer.epochs` にする. 補った値は `config.yaml` と `train.log` に残る. そのため, config から作る `OneCycleLR` は `fit` を呼ぶまで作られない (`trainer.scheduler` は `None`). `scheduler.interval: step` で `train_loader` が `len()` が無い場合は補えないのでエラーになる. その場合は `total_steps` か `steps_per_epoch` を書く.

`OneCycleLR` の総ステップ数は, 補ったかどうかに関係なく, `trainer.epochs` とバッチ数から求めた予定と比べる. 予定より少なければ学習を始める前にエラーにし, 多ければ警告を出す (学習率が下がりきらないため). 再開した場合は再開元の総ステップ数が使われる. そのため, `trainer.epochs` やバッチ数を変えて再開した場合も, 補った値の入った `config.yaml` を default にして条件を変えた場合も, この確認で分かる. エポック数を増やして再開する場合は, `trainer.resume_scheduler: config` にすると, 補い直した総ステップ数で Scheduler を作り直して続きを学習する (下の「学習の再開」を参照).

学習全体で決まる他の Scheduler の引数 (`CosineAnnealingLR` の `T_max` と, `LinearLR`, `ConstantLR`, `PolynomialLR` の `total_iters`) は, 値に `auto` と書くと, `fit` が学習を始めるときに学習全体のステップ数で補う. 補う値は, `scheduler.interval: step` ならエポック数 × 学習用データのバッチ数, `epoch` ならエポック数である. 補った値は `config.yaml` と `train.log` に残る. `auto` と書けるのはこれらのクラス (と継承したクラス) の上記の引数だけである. 他の引数 (範囲が無い `eta_min` など. Optimizer の引数も同じ) に書くと, 出力先を作る前にエラーになる. warmup のように学習の一部の長さを表す値には使えない (`auto` は学習全体の長さを表す). `OneCycleLR` と同じく, Scheduler は `fit` を呼ぶまで作られない (`trainer.scheduler` は `None`). エポック数などを変えて再開すると, 補う値が再開元と変わる. 既定の `trainer.resume_scheduler: checkpoint` ではエラーになり, `config` にすると補い直した値で作り直す. 補った値の入った `config.yaml` を default にすると, `auto` ではなく数値になっている. エポック数を変える場合は `auto` に書き直す.

学習の始めに学習率を少しずつ上げる warmup は, `scheduler.warmup_steps` (回数. 単位は `interval`) か `scheduler.warmup_ratio` (学習全体のステップ数に対する割合) で書く. 学習率は, 最初の値の `scheduler.warmup_start_factor` (既定は 0.01) 倍から線形に上げ, その後は `scheduler.name` の Scheduler に引き継ぐ (`SequentialLR` で組み合わせる). `auto` と書いた引数は, warmup の後に残るステップ数で補う. `warmup_ratio` は, `fit` が学習を始めるときに回数に直し, `config.yaml` の `warmup_steps` に残す. `scheduler.name` が無い場合は warmup だけを行い, その後の学習率は一定になる.

- ReduceLROnPlateau, OneCycleLR, CyclicLR とは組み合わせられない (エラーになる)
- warmup の他に複数の Scheduler を組み合わせる設定 (config に `SequentialLR` を書く形) には対応しない. warmup と 1 つの Scheduler で, 実用の大半に足りるためである
- `warmup_ratio` を使う場合も, Scheduler は `fit` を呼ぶまで作られない
- warmup が学習全体のステップ数以上の場合と, 割合が小さく 0 回になった場合は警告を出す
- 再開時に, warmup の有無を変えた場合 (Scheduler の組み立てが変わる) と, 割合から補った回数が再開元と変わった場合は, 既定ではエラーになる. `trainer.resume_scheduler: config` にすると作り直す

```yaml
scheduler:
  name: CosineAnnealingLR
  interval: step
  params:
    T_max: auto        # warmup の後の残りのステップ数
  warmup_ratio: 0.1    # 学習全体の 1 割で学習率を上げる
```
値を自分で決める場合は, `load_config` の後, `start_experiment` の前に config に書き込むと, `config.yaml` にも残る.

```python
cfg, diff = load_project_config(str(project_dir))
train_loader = make_loader(cfg)
cfg.scheduler.params.steps_per_epoch = len(train_loader)
experiment = start_experiment(cfg, diff, str(project_dir))
```

## 11. 更新の手順

- 勾配法の Optimizer は, `zero_grad`, `loss.backward()`, 勾配のクリッピング, `optimizer.step()` の順に更新する. 勾配を蓄積する設定 (`trainer.accumulate_grad_batches`) では, 決めた数のバッチの勾配を蓄積してから, 1 回クリップして更新する (「大きな学習済みモデルの微調整」)
- LBFGS のように `step` に closure が必要な Optimizer は自動で判別し, 同じバッチで loss と勾配を計算し直す closure を渡す. 判別に使うものは, 順に次の通り. クラスの属性 `requires_closure` (自作の Optimizer が `True` か `False` で宣言する), torch の Optimizer の仕様 (LBFGS. `describe_optimizers()` の `requires_closure` と同じ), `step` の `closure` が既定値の無い引数かどうか. 自作の Optimizer で, `closure` に既定値があるのに実際には必要な場合は, クラスの本体に `requires_closure = True` と書く (property や `__init__` の中で付けた属性は見ない). closure では `step` が何度も呼ばれる. `step` で予測を蓄積するなどの処理は, closure の中では `self.in_closure` が `True` になることを使って飛ばす
- Nelder-Mead 法のような勾配を使わない Optimizer では, クラスの本体に `uses_gradients = False` と書く. このとき ML-Found は学習でも勾配を計算せず (逆伝播しない), 今のパラメータでの loss を求める closure を `step` に渡す (`step` は勾配の記録を止めて呼ぶので, パラメータを直接書き換えてよい). `trainer.grad_clip_norm` や `log_grad_norm` とは一緒に使えない (config で指定した場合は, 出力先を作る前にエラーになる). `trainer.valid_grad` は検証だけに効く. `manual_optimization: true` の場合はそちらが優先され, 学習でも勾配を記録し, `step` の中で自分で更新する. 登録簿の仕様でも `uses_gradients` を返す
- 複数の Optimizer を使う場合は, 下の「複数の Optimizer」のように, config の `optimizers` に名前付きで書く. 更新の順番が込み入る場合 (識別器を更新した後の値で生成器の loss を求めるなど) は, `trainer.manual_optimization: true` にして `step` の中で更新する. このとき ML-Found は逆伝播, 勾配のクリッピング, 更新を行わず, 更新回数と Scheduler (`interval` に応じて step ごとかエポックごと) だけを進める (`grad_clip_norm` や `log_grad_norm` と同時に使うとエラーになる). `step` は勾配の流れない loss (`loss.detach()`) を返してよい
- パラメータを 1 つも持たないモデル (`model.parameters()` が空) は勾配で学習しないので, `Trainer` は Optimizer と Scheduler を作らない. 例えば, 距離に基づく異常スコアのモデルがこれに当たる (学習用の正常な行の中心と精度行列をバッファに持ち, 新しい行の近さから異常スコアを出す). config の `optimizer`, `scheduler`, `optimizers` は, 書いてあってもエラーにしない. 値は他の実験と同じく `start_experiment` で確認する (クラス名のエラーなどは出力先を作る前に止まる) が, 学習には使わない. 使わないことは `train.log` に 1 行書く. 自分で作った Optimizer と Scheduler は渡せない (`Trainer` を作るときにエラーになる). バッファは `fit` の前にプロジェクトで求めておく
    - **fit**: 学習のフェーズ (`train`) は回さない (更新は 0 回で, `global_step` は 0 のまま). 判定するエポックごとに, 検証 (`step`, `on_epoch_start`, `on_epoch_end` に渡る `phase` は `valid`) と, `trainer.eval_train: true` の場合は評価し直しだけを行う. 検証用のデータが必要になる. 監視する指標は `valid/` (`eval_train: true` の場合は `train_eval/` も) で始まるものにする (`train/` は記録しないため). 検証用のデータを渡さない場合と, それ以外の監視する指標を書いた場合は, 学習を始める前に `fit` がエラーで止まり, `run.json` は `failed` になる
    - **エポック数**: 毎エポック同じ検証になるので, `trainer.epochs: 1` にする. 1 でない場合もエラーにはせず, 毎エポック同じ検証をして, `train.log` に警告を 1 行書く
    - **残すもの**: `run.json` の状態, `history.csv`, ベストモデルの判定, `best.pt`, `last.pt`, `final_model.pt` (バッファを含む), 評価は, 他の実験と同じ形で残す. 違うのは 2 点で, `history.csv` に `train/` と `lr` の列が無いことと, `run.json` の `optimizers` が空のリストであることである. パラメータの無いモデルの `last.pt` から再開できるのは, パラメータの無いモデルだけである (逆も同じ)
    - 凍結したパラメータだけがあるモデル (全てが `requires_grad` 偽) は, パラメータがあるので Optimizer を作り, 学習のフェーズを回す (途中で凍結を解ける)

## 12. 複数の Optimizer

GAN (生成器と識別器) や強化学習の Actor-Critic のように, モデルの部分ごとに別の loss と別の Optimizer で更新する場合は, `optimizer` と `scheduler` の代わりに `optimizers` に名前付きで書く.

```yaml
# configs/default/train.yaml
optimizers:
  discriminator:
    name: Adam
    params: {lr: 0.0002, betas: [0.5, 0.999]}
    modules: [discriminator]      # 担当する部分 (model の属性の名前, . で区切って入れ子も可)
  generator:
    name: Adam
    params: {lr: 0.0002, betas: [0.5, 0.999]}
    modules: [generator]
    scheduler:                    # 書き方は一番上の scheduler と同じ (省略可)
      name: StepLR
      params: {step_size: 10}
```

`step` は, `loss` に Optimizer の名前ごとの loss の辞書を入れて返す (`Trainer` に渡す関数でも, 継承したクラスの `step` でもよい).

```python
bce = nn.BCEWithLogitsLoss()


def step(model, batch, phase):
    x, _ = batch
    fake = model.generator(torch.randn(len(x), 64, device=x.device))
    real_logits = model.discriminator(x)
    fake_logits = model.discriminator(fake)
    d_loss = (
        bce(real_logits, torch.ones_like(real_logits))
        + bce(fake_logits, torch.zeros_like(fake_logits))
    )
    g_loss = bce(fake_logits, torch.ones_like(fake_logits))
    return {"loss": {"discriminator": d_loss, "generator": g_loss}}
```

- **更新**: ML-Found は, loss ごとに, 担当する部分のパラメータだけの勾配を求める (`torch.autograd.grad`). その後 Optimizer ごとに勾配をクリップし, config に書いた順に更新する. 全ての loss の勾配は, 更新前の同じパラメータで求める (同時の更新). 例えば, 生成器の loss の勾配は識別器のパラメータに入らないので, 上の例の `d_loss` で `fake.detach()` を使わなくてもよい. loss が届かないパラメータの勾配は `None` になり, その更新では Optimizer がそのパラメータを飛ばす (weight decay や momentum も進まない). クリップでは, Optimizer ごとのパラメータを, それぞれ `trainer.grad_clip_norm` に収める
- **担当する部分**: `modules` は, `model.get_submodule` で探す名前のリスト (空のリストと, モデル全体を表す `''` は不可). その中のパラメータを担当する. 凍結したパラメータも担当し, 学習の途中で凍結を解くと更新する. 途中で凍結したものは勾配を求めない. 学習するパラメータ (`requires_grad`) は, どれかの Optimizer が担当する必要がある. 次の場合は, `Trainer` を作るとき (出力先を作った後) にエラーになる: どれにも入らない学習するパラメータ, 2 つ以上に入るパラメータ, モデルに無い名前, パラメータを 1 つも担当しない Optimizer
- **記録**: 次の値を記録する. 名前ごとの loss (`train/loss_<名前>`, 検証では `valid/loss_<名前>`), その合計 (`train/loss`, `valid/loss`), 名前ごとの学習率 (`lr_<名前>`. `lr_steps.csv` の列も同じ), `log_grad_norm` の場合は名前ごとのクリップ前の勾配のノルム (`train/grad_norm_<名前>`). 合計の `loss` が既定の監視する指標になる. GAN のように loss の合計が良し悪しを表さない場合は, `trainer.monitor` を書くか, `trainer.select_best: false` にする. `step` は `loss_<名前>` と `grad_norm_<名前>` を返せず, `extra` は `lr_<名前>` を返せない. 名前ごとの loss は, 勾配がある `torch.Tensor` にする
- **Scheduler**: `interval` は, Scheduler を付けた全ての Optimizer で同じにする. `auto`, warmup, `OneCycleLR` で補う引数は, Scheduler ごとに補う (補う前と, Scheduler を付けない名前では, `self.scheduler["名前"]` は `None`)
- **保存と再開**: Optimizer と Scheduler の状態は, 名前ごとにチェックポイントに保存し, 再開できる. 名前と, 名前ごとの Scheduler の組み立て (有無, クラス, warmup の有無) は再開元と同じにする. 1 つの Optimizer で学習した `last.pt` から名前付きで再開することはできず, その逆もできない. `auto` や `warmup_ratio` で補った値が再開元と違う場合 (エポック数を変えた場合など) はエラーになる. それ以外の Scheduler の引数の違いは確認せず, 再開元の状態を使う (`trainer.resume_scheduler: config` は使えない)
- **config の書き方**: 名前は, `.`, `/`, 空白を含まない文字列にする. `optimizers` は default の config に書く. experiment と上書きでは, 既にある名前の項目だけを変えられる (名前の追加と削除はできない). `optimizer` と `optimizers` は一方だけを書く (default に両方を書いた場合と, `optimizers` を使う default に対して experiment で `optimizer` を書いた場合はエラー). 一番上の `scheduler` は既定値のまま使わない (変えるとエラー). 使わない `optimizer` の既定値は `config.yaml` に残る. 名前ごとの `name` と `params` を省略すると, `Adam` と `{lr: 0.001}` になる
- **ログ**: `train.log` に次を書く. `Optimizer:` (名前ごとの Optimizer), `Scheduler: discriminator=なし, generator=StepLR`, `Optimizer <名前> が担当する部分: [...] (学習するパラメータ数: ...)`, 名前ごとの Scheduler の状態
- **継承したクラス**: 名前ごとの Optimizer は `self.optimizer["generator"]` で, Scheduler は `self.scheduler["generator"]` で取り出せる (`self.optimizer` と `self.scheduler` は, 名前ごとのものをまとめたもの). `update_parameters` は合計の loss を受け取る. 名前ごとの loss は `self.named_losses` にある
- **使えないもの**: closure が必要な Optimizer (LBFGS など), 勾配を使わない Optimizer (`manual_optimization` でも不可), `Trainer` に渡す自作の Optimizer と Scheduler. これらは出力先を作る前に確認する (`modules` の書き方, 一番上の `scheduler`, `interval` の違い, `resume_scheduler: config` も同じ)
- **`trainer.manual_optimization: true`**: ML-Found は更新を行わない. `step` は, 名前ごとの loss の辞書 (`loss_<名前>` と合計を記録する) か, 1 つの loss を返す. 更新の順番が込み入る場合 (識別器を更新した後の値で生成器の loss を求めるなど) に使う

## 13. 検証の設定

- PINN のように検証でも入力に対する微分を使う場合は, `trainer.valid_grad: true` にする
- 拡散モデルのように loss が乱数を含む場合は, `trainer.valid_seed` を決めると, 毎エポック同じ乱数で検証する. これでベストモデルの判定が乱数で揺れなくなる. 検証の後は学習の乱数の状態に戻すので, 学習には影響しない. 固定するのは Python, NumPy, torch の全体の乱数である. そのため, 自分の `generator` を渡した DataLoader の乱数と, ワーカーを使い回す DataLoader のワーカーの乱数は固定されない. `register_rng` で登録した乱数 (下の「外部ライブラリの乱数」) は固定の対象になる
- Dropout などで学習時と推論時の振る舞いが違うモデルでは, `train/` の指標は学習中の振る舞いでの値になる. `trainer.eval_train: true` にすると, 各エポックの学習の後に, 学習用データを推論モードで評価し直し, `train_eval/` を付けて記録する (`train_eval/loss` など). 推論モードでは勾配を計算せず, `valid_grad` と `valid_seed` は検証と同じく効く. これで学習用と検証用の指標を同じ条件で比べられる
    - 評価し直しの前後で乱数の状態 (全体の乱数, `register_rng` で登録した乱数, DataLoader と sampler に渡した `generator`) を戻す. そのため, データを並べ替える DataLoader でも学習そのものは変わらない. ただし `persistent_workers=True` の DataLoader では, 使い回すワーカーの中の乱数 (データ拡張など) が進むので, 学習の結果が変わる (学習を始めるときに警告が出る)
    - `step` が評価し直しで返した `extra` は記録しない (学習中の値が残る)
    - DataLoader の中のデータ拡張 (`Dataset` の変換など) は評価し直しにもかかる. 拡張をかけない値が必要な場合は, 拡張の無い学習用データの DataLoader で別に評価する
    - 増える時間は, 学習用データ 1 周分の推論だけである
    - `step`, `on_epoch_start`, `on_epoch_end` には `phase` として `train_eval` が渡る. 学習かどうかは `phase == "train"` で判別する書き方にする
    - 監視する指標にも使える (`trainer.monitor: train_eval/loss`)

## 14. 検証の間隔

FID, Chamfer 距離, 検索の recall のような重い評価を毎エポック行わない場合は, `trainer.valid_every_n_epochs` で検証の間隔を空ける. 検証するのは, エポックの番号 (1 から数えた通し番号) が間隔で割り切れるエポックと, 予定の最後のエポック (`trainer.epochs`. `fit` を呼び直した場合はその `fit` の最後) だけである. 例えば 7 エポックで間隔が 3 なら, エポック 3, 6, 7 を検証する. 既定の 1 では毎エポック検証する.

```yaml
trainer:
  epochs: 100
  valid_every_n_epochs: 5
  monitor: valid/fid
  early_stopping:
    use: true
    patience: 3   # 検証 3 回 (15 エポック) 改善しなければ止める
```

- 次の処理は, 検証するエポック (判定するエポック) だけで行う: 検証, `eval_train` の評価し直し, 監視する指標の確認 (無いか, nan や inf ならエラー), ベストモデルの判定, Early Stopping, ReduceLROnPlateau. ベストモデルは, 判定したエポックの中から選ぶ. 検証用のデータを渡さない場合 (`train/loss` を監視する場合) も, 同じエポックだけで判定する
- Early Stopping の `patience` と ReduceLROnPlateau の `patience` は, エポック数ではなく判定の回数で数える. 間隔が 5 で `patience: 3` なら, 15 エポック改善しなければ止まる
- 判定しないエポックでは, 学習の指標 (`train/`), 学習率, `extra` だけを記録する. `history.csv` の `valid/` と `train_eval/` の列は空になり, `History.get` では `None` になる. 学習曲線では, 記録のあるエポックだけを点で描く
- `step` が `extra` で返した値は, 判定するエポックでは検証の値が, 判定しないエポックでは学習の値が残る. 学習と検証の両方で返す値は, `history.csv` で学習の値と検証の値が交互に混ざる. そのため, どちらか一方のフェーズだけで返すか, フェーズごとに別の名前にする
- `extra` の名前が指標と同じ場合のエラーも, その指標が検証だけのもの (`valid/` だけにある名前) なら, 最初に判定するエポックまで出ない
- ReduceLROnPlateau 以外の Scheduler (`scheduler.interval: epoch` の StepLR など) は, 判定しないエポックでも毎エポック進める
- 重い評価は, `on_epoch_end` を継承し, `phase == "valid"` のときに書く. `on_epoch_start` と `on_epoch_end` はフェーズごとに呼ばれる. 検証しないエポックでは `valid` で呼ばれないので, 重い評価も行われない. 評価の間は `progress.json` の段階が `epoch_end` になり, 画面に評価中と表示される
- 判定しないエポックで, `STOP` や `add_callback` の関数によって止めた場合は, 検証せずに止める. ベストモデルは最後に判定したエポックのままになる (1 回も判定しないうちに止めた場合はベストモデルが無く, `final_model.pt` は最後のエポックの重みになる). 止めたエポックの `last.pt` は保存する
- 監視する指標が無い場合や nan, inf の場合のエラーは, 最初に判定するエポック (間隔が 5 ならエポック 5) まで出ない. 名前のエラーに早く気付くには, 初めは `trainer.epochs` を小さくして試す
- エポックの番号は通し番号なので, 再開しても `fit` を呼び直しても, 同じエポックで判定する. 再開時に間隔を変えると警告が出る (待つ回数は判定の回数のまま続く). ただし予定の最後のエポックは必ず判定する. そのため, 途中のエポック数で区切った学習 (例えば `trainer.epochs: 4` で学習し, 7 まで再開) では, 区切りの最後のエポック (4) も判定し, 通しで学習した場合より判定が 1 回多くなる (間隔で割り切れるエポック数で区切れば同じになる)

### 生成した画像の FID

生成した画像が本物の画像にどれだけ近いかは, `FrechetInceptionDistance` で FID (Fréchet Inception Distance) として求め, `on_epoch_end` の指標として記録する. 学習済みの Inception (pytorch-fid) で画像ごとの特徴 (既定は 2048 次元) を取り出し, 本物と生成の特徴の平均と共分散から, 2 つの正規分布のフレシェ距離を求める. 小さいほど本物に近い. 重い評価なので, `trainer.valid_every_n_epochs` で間隔を空け, 検証のときだけ求める. 監視する指標にすると, ベストモデルを FID で選べる (`trainer.monitor: valid/fid`, `trainer.mode: min`).

```python
import torch

from ml_found import FrechetInceptionDistance, Trainer


class GenerativeTrainer(Trainer):
    def __init__(self, model, experiment, step_fn, real_loader):
        super(GenerativeTrainer, self).__init__(model, experiment, step_fn)
        # 追加の依存 fid が無ければ入れ方を示す MissingRequirementError
        self.fid = FrechetInceptionDistance(device=self.device)
        self.real_loader = real_loader

    def on_epoch_end(self, phase: str) -> dict:
        if phase != "valid":
            return {}
        with torch.no_grad():
            # 本物の特徴は 1 回だけ足して使い回す
            if not self.fid.has_real:
                for images, _ in self.real_loader:
                    self.fid.update_real(images)
            # 生成はエポックごとに作り直す
            self.fid.reset_fake()
            for _ in range(10):
                self.fid.update_fake(self.eval_model().sample(500))
        return {"fid": self.fid.compute()}
```

- 画像は `(N, 3, H, W)` か `(N, 1, H, W)` のテンソルで, 値は `[0, 1]` にする (白黒の画像は 3 チャンネルに複製する). 範囲外の値か nan を含む画像はエラーになる (`[-1, 1]` で生成するモデルは, `(x + 1) / 2` にして渡す). 大きさは Inception が 299 x 299 に変換するので問わない. 特徴は, 推論モードで勾配を計算せずに取り出す
- 特徴は 1 枚ずつ保持せず, 枚数, 和, 外積の和を float64 で累積する (mps でも CPU で累積する). バッチに分けて足しても, まとめて足した場合と同じ値になる. 共分散を求めるので, 本物と生成はそれぞれ 2 枚以上必要になる (足りなければエラー). FID は枚数によって偏る. また, 枚数が特徴の次元 (2048) より少ないと共分散が退化する. そのため, 比べる FID は同じ枚数で求め, 枚数は特徴の次元より多くする (よく使われるのは 1 万から 5 万枚)
- `reset_fake` は生成の特徴だけを捨て, 本物の特徴は残す. `reset` は両方を捨てる. 本物の特徴はチェックポイントに入れないので, 再開した学習では最初の検証で求め直す
- 生成に乱数を使う場合は, `trainer.valid_seed` を決めると毎回同じ乱数で生成するので, FID が乱数で揺れにくくなる
- `dims` (64, 192, 768, 2048) で, Inception のどのブロックから特徴を取るかを選べる. 論文などの FID と比べられるのは, 既定の 2048 だけである
- `feature_model` に自分の特徴抽出のモデルを渡すと, pytorch-fid も重みも使わない. 渡すのは, `(N, 3, H, W)` で値が `[0, 1]` の画像から `(N, D)` の特徴を返す `nn.Module` である (テストや, 画像でない領域の特徴の距離に使う)
- `frechet_distance(mean1, cov1, mean2, cov2)` は, 平均と共分散からフレシェ距離だけを求める. 行列の平方根は, 対称な `cov1^(1/2) cov2 cov1^(1/2)` の固有値から求めるので, scipy に依存しない
- 学習済みの重み (`pt_inception-2015-12-05-6726825d.pth`, 約 91 MB) は, 特徴抽出のモデルを渡さずに `FrechetInceptionDistance` を作るとき (pytorch-fid の Inception を作るとき) に, pytorch-fid の GitHub のリリースからダウンロードする. 保存先は PyTorch のキャッシュ (`TORCH_HOME`. 既定は `~/.cache/torch/hub/checkpoints`) で, 2 回目からはキャッシュを使う. ネットワークにつながらない計算機では, ネットワークのある所で一度作り, キャッシュをコピーしておく
- 利用条件: pytorch-fid は Apache License 2.0. 重みは, TensorFlow の FID の公式の実装 (TTUR, Apache License 2.0) が使う Inception (TensorFlow が配布した `inception-2015-12-05`) を PyTorch に移植したもので, 重みに別の条件は書かれていない. ImageNet で学習した重みなので, 公開や商用に使う場合は ImageNet の利用条件も確認する. 重みは ML-Found に含めず, 利用者の計算機にダウンロードする

### 異常検知の Precision@K と PR-AUC

異常検知の評価は, `precision_at_k` (Precision@K. 異常スコアの上位 K 件のうち異常な行の割合) と `average_precision` (PR-AUC. 平均 precision) で求める. 正常な行だけで学習する流れと, 評価の表の残し方の形は, `examples/anomaly/` に例がある. 前者では, `step` で正常な行だけを loss に入れ, 重み付き平均に使う `batch_size` として正常な行の数を返す. 後者では, 指標の表, 異常スコアの分布の曲線, 上位の行の要約の表を残す.

入力は, 行ごとの異常スコア (大きいほど異常) と, 異常か正常かの正解である. 学習の段階では `on_epoch_end` の指標に, 学習の後は `save_evaluation` の表の値に使う. 戻り値は Python の `float` で, torch だけで計算する (scikit-learn と scipy に依存しない). 推論の段階 (ML-Inference) は ML-Found に依存せず, 下の照合用の例で同じ値になることを自分のテストで確認する.

```python
from ml_found import average_precision, precision_at_k, save_evaluation

scores = errors_per_row     # 行ごとの再構成の誤差など (N,)
labels = is_anomaly         # 異常なら 1 か True (N,)

# on_epoch_end の中で, 監視する指標に
metrics = {
    "precision_at_10": precision_at_k(scores, labels, 10),
    "pr_auc": average_precision(scores, labels)
}

# 学習の後の評価の表に
save_evaluation(
    experiment, "anomaly", metrics, "test",
    better={"precision_at_10": "higher", "pr_auc": "higher"}
)
```

入力の決まりは次の通り.

- 異常スコアと正解は, 1 次元で同じ長さの, テンソル, NumPy の配列, 数の並びのいずれか. 勾配の付いたテンソルと GPU 上のテンソルも受け付け, CPU の float64 に変換して計算する. 長さが 0 の場合と, 形が違う場合はエラー
- 正解は, 真偽値か, 0 と 1 だけの数. 他の値 (2, -1, 0.5, nan) はエラー
- 異常スコアの nan はエラー (欠損した異常スコアを, 正常とも異常とも決めないため. 欠損した行は渡す前に除く). 無限大は使える. 同じ符号の無限大どうしは同点とする

PR-AUC は, scikit-learn の `average_precision_score` と同じ方法で求める. ただし, 無限大の異常スコアを受け付ける点だけは, scikit-learn (無限大をエラーにする) より広い.

- 異常スコアの高い順に並べ, 同じ異常スコアの行はまとめて 1 つのしきい値とする. しきい値 t ごとに, 異常スコアが t 以上の行について, precision P(t) と recall R(t) を求める
- PR-AUC = Σ (R(t) - R(前のしきい値)) × P(t). 最初のしきい値の前の recall は 0 とする. 曲線は補間せず, 同点の行の並び順にも依らない
- 正解に異常が 1 件も無い場合は 0 (`average_precision_score` と同じ値. 警告は出さない)

Precision@K の決まりは次の通り.

- 異常スコアの高い順の上位 K 件のうち, 異常な行の割合. `k` は 1 以上の整数 (真偽値はエラー)
- K 件目の境界に同点がある場合は, 境界より上の行を全て数える. 境界の同点の行からは, 残りの枠の数だけを, 同点の行の中の異常の割合で数える (同点を無作為に並べた場合の期待値). 同点の行の並び順に依らない. 異常の数が小数になる場合がある
- K が行数より多い場合は, K を行数とする (全ての行の中の異常の割合)
- 正解に異常が 1 件も無い場合は 0

照合用の例 (手で計算した値. ML-Inference も同じ値を確認する) は次の通り.

| 例 | 異常スコア | 正解 | 値 |
| --- | --- | --- | --- |
| 同点を含む | `[0.9, 0.8, 0.8, 0.5, 0.3, 0.3]` | `[1, 0, 1, 0, 1, 0]` | PR-AUC = 13/18 (1/3 × 1 + 1/3 × 2/3 + 0 × 1/2 + 1/3 × 1/2). K = 1 は 1. K = 2 は 0.75 (境界の同点の 0.8 の 2 行から 1 枠. 異常の割合は 1/2). K = 3 は 2/3. K = 5 は 0.5 (境界の同点の 0.3 の 2 行から 1 枠). K = 10 は 0.5 (K を 6 とする) |
| 上位が正常 | `[0.1, 0.4, 0.35, 0.8, 0.4]` | `[0, 1, 1, 0, 0]` | PR-AUC = 5/12 (0 × 0 + 1/2 × 1/3 + 1/2 × 1/2). K = 2 は 0.25 (0.8 の 1 行と, 境界の同点の 0.4 の 2 行から 1 枠). K = 3 は 1/3 |
| 全て同点 | `[0.5, 0.5, 0.5, 0.5]` | `[1, 0, 0, 1]` | PR-AUC = 0.5. K = 1 は 0.5, K = 3 は 0.5 |
| 異常が無い | `[0.3, 0.2, 0.1]` | `[0, 0, 0]` | PR-AUC = 0. K = 2 は 0 |

### 効果の見積もりの Qini 曲線と Qini 係数, 上位 K 割の効果の差

効果の見積もりとは, 行ごとの処置の効果 (uplift) を見積もる問題である. 例えば, クーポンを配ったときに購入確率がどれだけ上がるかを見積もる. その評価は, `qini_curve` (Qini 曲線), `qini_coefficient` (Qini 係数), `uplift_at_k` (上位 K 割の効果の差) で求める.

入力は 3 つある. 行ごとの効果の見積もり値 (大きいほど処置する価値がある), 処置 (処置群か対照群か), 結果 (購入したかを表す 0 と 1, または購入額) である. 行ごとの真の効果は観測できない. そのため, 見積もり値の高い順に並べた上位の行の中で, 処置群と対照群の結果を比べて求める. 学習の段階では `on_epoch_end` の指標に, 学習の後は `save_evaluation` の表と曲線 (`kind="curve"`) に使う. 係数と効果の差は Python の `float` で, 曲線は列の名前から値の並びへの辞書である. 異常検知の指標と同じく torch だけで計算する (scikit-uplift と scikit-learn に依存しない). 推論の段階 (ML-Inference) は ML-Found に依存せず, 下の照合用の例で同じ値になることを自分のテストで確認する.

```python
from ml_found import (
    qini_coefficient, qini_curve, save_evaluation, uplift_at_k
)

scores = predicted_uplift   # 行ごとの効果の見積もり (N,)
treatment = is_treated      # 処置群なら 1 か True (N,)
outcome = purchased         # 結果の 0 と 1 か額 (N,)

# on_epoch_end の中で, 監視する指標に (trainer.monitor: valid/qini)
metrics = {
    "qini": qini_coefficient(scores, treatment, outcome),
    "uplift_at_30": uplift_at_k(scores, treatment, outcome, 0.3)
}

# 学習の後の評価の表と曲線に
save_evaluation(
    experiment, "uplift", metrics, "test",
    better={"qini": "higher", "uplift_at_30": "higher"}
)
save_evaluation(
    experiment, "qini_curve", qini_curve(scores, treatment, outcome),
    "test", kind="curve", x="fraction"
)
```

入力の決まりは次の通り.

- 見積もり値, 処置, 結果は, 1 次元で同じ長さの, テンソル, NumPy の配列, 数の並びのいずれか. 勾配の付いたテンソルと GPU 上のテンソルも受け付け, CPU の float64 に変換して計算する. 長さが 0 の場合と, 形が違う場合はエラー
- 処置は, 真偽値か, 0 と 1 だけの数. 他の値 (2, -1, 0.5, nan) はエラー. 全体で処置群か対照群の行が 1 行も無い場合もエラー (効果を比べられないため)
- 結果は有限の数 (0 と 1 でも額でもよく, 負の額も使える). nan と無限大はエラー
- 見積もり値の nan はエラー (欠損した行は渡す前に除く). 無限大は使える. 同じ符号の無限大どうしは同点とする

Qini 曲線と Qini 係数は, scikit-uplift (0.5.1) の `qini_curve` と `qini_auc_score` (既定の `negative_effect=True`) に合わせる. 違いは次の 3 点だけである. 結果として額を受け付ける (scikit-uplift は 0 と 1 だけを受け付ける. 額にも同じ式を使う). 無限大の見積もり値を受け付ける. 割る面積が 0 の場合に 0 を返す (scikit-uplift はゼロ除算のエラーになる).

- 見積もり値の高い順に並べ, 同じ見積もり値の行はまとめて 1 つの点とする (同点の行の並び順に依らない). 上位 n 行のうち, 処置群の行数を n_t, 対照群の行数を n_c, それぞれの結果の和を Y_t, Y_c とする. Qini の値は Y_t - Y_c × n_t / n_c で, 対照群の行数を処置群に合わせたときの結果の和の差を表す. n_c が 0 の間は Y_t とする
- 曲線は 0 行の点 (0, 0) から始め, 同点のまとまりの終わりごとに 1 点を置く. 横軸として, 件数の `rows` (上位の行数) と割合の `fraction` (`rows` / 全行数) の両方がある. 縦軸の `qini` は件数で表した値で, scikit-uplift の `qini_curve` と同じ値になる (結果が 0 と 1 なら処置で増えた件数, 額なら増えた額). `random` は, 無作為に処置した場合の直線 (0 から全行での Qini の値まで) の値
- 係数 = (A - B) / (P - B). A は曲線の下の面積 (台形で求める), B は無作為の直線の下の面積 (全行数 × 全行での Qini の値 / 2), P は理想の並びの曲線の下の面積である. 理想の並びとは, 見積もり値の代わりに「処置群の行は結果, 対照群の行は結果の符号を反転した値」を使った並びで, 効果の出る処置群の行を先に, 効果の出る対照群の行を後に置く. 係数は, 理想の並びで 1, 無作為な並びで 0 に近くなる. 負の場合は無作為より悪い
- 係数は, 横軸を割合で書くか件数で書くかに依らない (横軸と縦軸を全行数で割ると, A, B, P が同じ比で縮むため). 件数の曲線から求める
- P - B が 0 の場合 (結果が全て 0 の場合など) は 0
- 曲線の点の数は, 見積もり値の種類の数 + 1 になる. `points` に 2 以上の整数を渡すと, 先頭と最後の点に加えて, `rows` が全行数の j / (`points` - 1) (j = 1, ..., `points` - 2) に初めて届く点だけを残す (値は間引く前の点と同じ. 重なる点は 1 つにする). 評価のファイルの上限 (20 MiB) に収めるために使う. 1 点はおよそ 100 バイトなので, 10 万行を超える場合は `points` を渡す

上位 K 割の効果の差の決まりは次の通り.

- 見積もり値の高い順で上位 K 割の行について, 処置群の結果の平均から対照群の結果の平均を引いた値. `k` は 0 より大きく 1 以下の割合 (0.3 で上位 3 割, 1 で全ての行. 真偽値と nan はエラー)
- 上位の行数は, K × 全行数を切り捨てた値. K は 10 進の表記どおりに扱う (0.3 は 3/10. NumPy の float32 と `Decimal` も表記どおり). 2 進の丸めによって, 0.29 × 100 が 28 にならないようにするためである. scikit-uplift の `uplift_at_k` (`strategy="overall"`) は float のまま切り捨てる. そのため, K × 全行数が 2 進では整数よりわずかに小さくなる K では, 同点が無くても 1 行違う (例: 100 行で K = 0.29 のとき, scikit-uplift は 28 行, ここでは 29 行. 0.57 と 0.58 も同じ). それ以外の K で同点が無ければ, 同じ値になる. scikit-uplift は K = 1 をエラーにするが, ここでは全ての行として受け付ける. scikit-uplift の値と照合する場合は, 0.3 や 0.5 のように, 2 進の丸めで切り捨ての結果が変わらない K を使う
- 境界に同点がある場合は, 境界より上の行を全て数え, 境界の同点のまとまりの行は全てを (残りの枠の数 / まとまりの行数) の重みで数える (重み付きの平均. 同点の行の並び順に依らない. scikit-uplift は並び順で決める)
- 上位の行に処置群か対照群が無い場合 (上位の行数が 0 の場合も含む) は nan になる (scikit-uplift と同じ. 平均を決められないため). `save_evaluation` では null になり, 監視する指標にするとエラーになるので, K を大きくする

照合用の例 (手で計算した値. ML-Inference も同じ値を確認する) は次の通り. 曲線は (`rows`, `qini`) の点の並びで示す.

| 例 | 見積もり値 | 処置 | 結果 | 値 |
| --- | --- | --- | --- | --- |
| 同点を含む | `[0.9, 0.8, 0.8, 0.6, 0.5, 0.5, 0.3, 0.2]` | `[1, 1, 0, 1, 0, 1, 0, 0]` | `[1, 0, 1, 1, 0, 0, 0, 1]` | 曲線は (0, 0), (1, 1), (3, -1), (4, -1), (6, 0), (7, 2/3), (8, 0) (例えば 3 行では Y_t = 1, Y_c = 1, n_t / n_c = 2 なので 1 - 2). 係数 = -5/72 (A = -5/6, B = 0. 理想の曲線は (0, 0), (2, 2), (6, 2), (8, 0) で, P = 12). K = 0.25 は -1/3 (2 行. 0.9 の 1 行と, 境界の同点の 0.8 の 2 行を重み 1/2 で数える. 処置群は 1 / 1.5 = 2/3, 対照群は 0.5 / 0.5 = 1). K = 0.3 は -1/3 (2.4 を切り捨てて 2 行). K = 0.75 は 0. K = 1 は 0 |
| 上位が処置群だけ | `[0.9, 0.7, 0.7, 0.4, 0.4, 0.1]` | `[1, 0, 1, 1, 0, 0]` | `[1, 0, 1, 0, 0, 1]` | 曲線は (0, 0), (1, 1), (3, 2), (5, 2), (6, 1) (1 行では対照群が無いので Y_t). 係数 = 12/13 (A = 9, B = 3. 理想の曲線は (0, 0), (2, 2), (5, 2), (6, 1) で, P = 9.5). K = 0.25 は nan (1 行で対照群が無い). K = 0.5 は 1. K = 1 は 1/3 |
| 結果が額 | `[3.0, 2.0, 2.0, 1.0, 0.5, 0.5]` | `[1, 1, 0, 1, 0, 0]` | `[500, 0, 200, 300, 0, 100]` | 曲線は (0, 0), (1, 500), (3, 100), (4, 200), (6, 500). 係数 = 2/23 (A = 1700, B = 1500. 理想の曲線は (0, 0), (1, 500), (2, 800), (4, 800), (5, 650), (6, 500) で, P = 3800). K = 0.25 は nan. K = 0.5 は 50. K = 1 は 500/3 |
| 全て同点 | `[0.5, 0.5, 0.5, 0.5]` | `[1, 0, 1, 0]` | `[1, 0, 0, 1]` | 曲線は (0, 0), (4, 0). 係数 = 0 (A = B = 0. 理想の曲線は (0, 0), (1, 1), (3, 1), (4, 0) で, P = 3). K = 0.25 は 0 (1 行の枠を, 4 行に重み 1/4 で分ける). K = 0.5 は 0 |
| 結果が全て 0 | `[0.3, 0.2, 0.1]` | `[1, 0, 1]` | `[0, 0, 0]` | 曲線は (0, 0), (1, 0), (2, 0), (3, 0). 係数 = 0 (P - B = 0). K = 0.5 は nan (1 行). K = 1 は 0 |

### 価格の最適化の弾力性と利益の比較

価格の最適化とは, 試しに値段を変えたときの売れ行きの記録から, 値段を入力に含めて販売数を予測し, 決めた値段の候補の中から, 利益が最も大きい値段を商品ごとに選ぶ問題である. その評価は, `price_elasticity` (価格弾力性) と `profit_lift` (選んだ値段と今の値段での見込みの利益の比較) で求める. どちらも, 学習したモデルが予測した販売数を受け取り, 予測そのものは行わない. 候補の値段ごとに値段の列だけを変えて予測するのは, 呼ぶ側の雛形と推論の段階である. 販売数の予測の誤差は, 通常の回帰の指標 (loss の `valid/loss` など) で測る. 学習の段階では `on_epoch_end` の指標と `save_evaluation` の表に, 推論の段階 (ML-Inference) では結論の値に使う. 効果の見積もりの指標と同じく torch だけで計算する. ML-Inference は ML-Found に依存せず, 下の照合用の例で同じ値になることを自分のテストで確認する.

```python
import torch

from ml_found import price_elasticity, profit_lift, save_evaluation

price = current_price               # 商品ごとの今の値段 (N,)
candidates = [-0.1, 0, 0.1, 0.2]    # 今の値段に対する変える割合 (0 を含む)

# 今の値段と 1 % 上げた値段での予測した数 (N,)
elasticity = price_elasticity(predict(price), predict(price * 1.01))

# 候補の値段 price × (1 + c) ごとの予測した数 (N, 候補の数)
units = torch.stack(
    [predict(price * (1 + c)) for c in candidates], dim=1
)
lift = profit_lift(price, candidates, units, cost=cost, max_change=0.1)

# 学習の後の評価の表と, 商品ごとの選んだ値段の表に
metrics = {
    "elasticity": elasticity["mean"], "profit_ratio": lift["ratio"],
    "profit_gain": lift["gain"]
}
save_evaluation(
    experiment, "price", metrics, "test",
    better={"profit_ratio": "higher", "profit_gain": "higher"}
)
save_evaluation(experiment, "price_items", lift["items"], "test")
```

入力の決まりは次の通り.

- 値段, 予測した販売数, 原価は, テンソル, NumPy の配列, 数の並びのいずれか. 勾配の付いたテンソルと GPU 上のテンソルも受け付け, CPU の float64 に変換して計算する. 商品の数が 0 の場合と, 形が合わない場合はエラー
- 予測した販売数は, 有限で 0 以上の数. 負の数, nan, 無限大はエラー
- 今の値段は有限の正の数. 原価は有限で 0 以上の数. 原価が `None` の場合は全ての商品で 0 とする (利益は売上と同じになる)
- 値段の候補は, 今の値段に対する変更の割合を並べた 1 次元の並び (0.1 は 1 割上げる意味で, 候補の値段は 今の値段 × (1 + 割合)). 割合は -1 より大きい有限の数にする. 同じ割合が 2 つある場合, 0 (今の値段) を含まない場合, 真偽値の場合はエラー. 数の並び, NumPy の配列, テンソル, `Decimal` は 10 進の表記どおりに読む (上位 K 割の効果の差の K と同じ. float32 のテンソルの 0.1 も 1/10 として扱う)
- 変更の幅の上限 `max_change` は, 0 以上の有限の数か `None` (上限無し). 割合の絶対値が上限を超える候補は選ばない. 上限と割合は 10 進の表記どおりに比べる (上限 0.1 のとき, 割合 -0.1 と 0.1 は選べる). 今の値段 (割合 0) は常に選べる

価格弾力性の決まりは次の通り.

- 商品ごとの弾力性 = 100 × (1 % 上げた値段での予測販売数 - 今の値段での予測販売数) / 今の値段での予測販売数. 値段を 1 % 上げたときに予測販売数が何 % 変わるかを表す (-2 なら 2 % 減る). 1 % 上げた点との差で求める. 中心差分では 1 % 下げた予測も必要になり, 対数の比では 1 % 上げた予測が 0 のときに無限大になるためである. 1 % 上げた予測が 0 なら -100 になる
- 今の値段での予測販売数が 0 の商品は nan とし (変化の割合を決められないため), 平均に含めない
- 戻り値は次の辞書: `items` (列 `elasticity` に商品ごとの弾力性を並べたもの), `mean` (nan でない商品の弾力性の平均. 対象の商品が無い場合は nan), `counted` (平均に含めた商品の数)

利益の比較の決まりは次の通り.

- 商品ごと, 候補ごとの見込みの利益 = (候補の値段 - 原価) × 予測販売数. 原価より安い候補では負になる
- 商品ごとに, 上限の範囲内の候補から, 見込みの利益が最も大きい候補を選ぶ. 最大の利益との差が 1e-9 × max(1, |最大の利益|) 以下の候補は同じ利益とみなす (候補の値段の 2 進の丸めで, 選ぶ候補が揺れないため). その中からは, 割合の絶対値が小さい候補 (今の値段に近い候補. 同じなら割合の小さい候補) を選ぶ. 今の値段は常に選べるので, 選んだ値段での見込みの利益は, 今の値段での見込みの利益を下回らない
- 戻り値は次の辞書. `items` は, 列の名前から商品ごとの値の並びへの辞書 (`save_evaluation` の表にそのまま渡せる)
    - `items`: `change` (選んだ割合), `price` (選んだ値段), `profit` (選んだ値段での見込みの利益), `current_profit` (今の値段での見込みの利益)
    - `total`: 選んだ値段での見込みの利益の和
    - `current_total`: 今の値段での見込みの利益の和
    - `gain`: `total` - `current_total` (0 以上)
    - `ratio`: `total` / `current_total`. `current_total` が 0 以下の場合は nan (比が利益の増減を表さないため. `gain` で比べる). `save_evaluation` では null になり, 監視する指標にするとエラーになるので, その場合は `gain` を監視する
    - `changed`: 選んだ割合が 0 でない商品の数

照合用の例 (手で計算した値. ML-Inference も同じ値を確認する) は次の通り. まず価格弾力性の例を示す.

| 例 | 今の値段での予測販売数 | 1 % 上げた値段での予測販売数 | 値 |
| --- | --- | --- | --- |
| 0 を含む | `[100, 50, 0, 20, 0]` | `[98, 50.5, 3, 0, 0]` | 弾力性 `[-2, 1, nan, -100, nan]`, `mean` = -101/3, `counted` = 3 |
| 全て 0 | `[0, 0]` | `[1, 0]` | 弾力性 `[nan, nan]`, `mean` = nan, `counted` = 0 |

利益の比較の例は次の通り. 予測販売数は, 商品ごとに候補の順で並べる.

| 例 | 今の値段, 原価, 候補, 上限 | 予測販売数 | 値 |
| --- | --- | --- | --- |
| 上限と同じ利益を含む | 値段 `[10, 20, 5]`, 原価 `[6, 12, 5]`, 候補 `[-0.1, 0, 0.1, 0.2]`, 上限 0.1 | `[[120, 100, 85, 80], [60, 50, 40, 10], [30, 20, 10, 0]]` | 1 つ目は利益が 360, 400, 425 なので 0.1 を選ぶ (値段 11, 利益 425. 0.2 の 480 は上限を超えるので選ばない). 2 つ目は 0 と 0.1 が同じ 400 なので 0 を選ぶ (値段 20, 利益 400). 3 つ目は利益が -15, 0, 5 なので 0.1 を選ぶ (値段 5.5, 利益 5). `current_profit` は `[400, 400, 0]`, `total` = 830, `current_total` = 800, `gain` = 30, `ratio` = 83/80, `changed` = 2 |
| 原価が無い | 値段 `[10, 8, 5]`, 原価 `None`, 候補 `[-0.2, 0, 0.2]`, 上限 `None` | `[[130, 100, 70], [10, 10, 9], [20, 18, 10]]` | 売上は, 1 つ目が 1040, 1000, 840 なので -0.2 (値段 8), 2 つ目が 64, 80, 86.4 なので 0.2 (値段 9.6), 3 つ目が 80, 90, 60 なので 0 (値段 5). `profit` は `[1040, 86.4, 90]`, `current_profit` は `[1000, 80, 90]`, `total` = 1216.4, `current_total` = 1170, `gain` = 46.4, `ratio` = 3041/2925, `changed` = 2 |
| 今の利益が 0 以下 | 値段 `[10, 10]`, 原価 `[12, 10]`, 候補 `[0, 0.5]`, 上限 `None` | `[[5, 2], [0, 0]]` | 1 つ目は利益が -10, 6 なので 0.5 (値段 15). 2 つ目は 0 と 0 なので 0 (値段 10). `profit` は `[6, 0]`, `current_profit` は `[-10, 0]`, `total` = 6, `current_total` = -10, `gain` = 16, `ratio` = nan, `changed` = 1 |

### 推薦の上位 K 件の Recall@K と NDCG

推薦とは, 利用者ごとにアイテムをスコアの高い順に並べ, 上位 K 件を出す問題である. その評価は, `recall_at_k` (Recall@K) と `ndcg_at_k` (NDCG@K) で求める. 入力は, 利用者ごとに並べたアイテム (順位の順) と, 利用者ごとの正解のアイテム (並べた後に反応したアイテムなど) である. 利用者ごとに値を求め, 対象の利用者で平均する. 学習の段階では `on_epoch_end` の指標に, 学習の後は `save_evaluation` の表の値に使う. 戻り値は Python の `float` で, アイテムを Python の値に変換して計算する (scikit-learn などに依存しない). ML-Quest のランキングの問題の雛形の評価と, ML-Inference の `rank_metrics` も同じ方法で求める. 推論の段階 (ML-Inference) は ML-Found に依存せず, 下の照合用の例で同じ値になることを自分のテストで確認する.

```python
from ml_found import ndcg_at_k, recall_at_k, save_evaluation

top = ranked_items          # 利用者ごとの上位のアイテムの並び (順位の順)
relevant = reacted_items    # 利用者ごとの正解のアイテムの集合 (同じ利用者の順)

# on_epoch_end の中で, 監視する指標に (trainer.monitor: valid/ndcg_at_10)
metrics = {
    "recall_at_10": recall_at_k(top, relevant, 10),
    "ndcg_at_10": ndcg_at_k(top, relevant, 10)
}

# 学習の後の評価の表に
save_evaluation(
    experiment, "ranking", metrics, "test",
    better={"recall_at_10": "higher", "ndcg_at_10": "higher"}
)
```

入力の決まりは次の通り.

- 並べたアイテムと正解は, 次の 2 つの形のどちらかで, 両方を同じ形にする. 1 つは利用者ごとの値の並び (リストかタプル. 同じ長さで, 同じ位置が同じ利用者) で, もう 1 つは利用者から値への辞書である. 片方だけが辞書の場合と, 並びの長さが違う場合はエラー. 辞書の場合は, 並べたアイテムの辞書にいる利用者を対象とし, 正解の辞書にいない利用者は正解が無いとみなす. 正解の辞書だけにいる利用者は, 並べていないので対象にしない
- 利用者ごとの並べたアイテムは, 順位の順のリスト, タプル, 1 次元の NumPy の配列, テンソルのいずれか (集合は順序が無いのでエラー). 正解は, 集合, リスト, タプル, 1 次元の NumPy の配列, テンソルのいずれか (同じアイテムが何度あっても 1 つと数える). 文字列はエラー (1 文字ずつのアイテムと取り違えないため)
- アイテムは番号でも名前でもよく, 等しいかどうかだけで比べる. NumPy の配列とテンソルの値は, Python の数に変換して比べる
- 上位 K 件の中に同じアイテムが 2 回ある場合はエラー (同じ正解を 2 回数えないため)
- `k` は 1 以上の整数 (真偽値はエラー. NumPy の整数も使える)

計算の決まりは次の通り.

- 上位 K 件は, 利用者ごとの並べたアイテムの先頭から K 件. 並べたアイテムが K 件より少ない場合 (K が候補のアイテムの数より多い場合や, 過去に反応したアイテムを除くと残りが少ない場合) は, 並べた全てのアイテムを数え, 割る数は変えない. 上位が空の利用者も対象にし, 値は 0 とする
- 同点のアイテムは, 渡した順位のまま数える. スコアは受け取らないので, スコアの同じアイテムの順は並べる側が決める
- Recall@K = 上位 K 件に入った正解の数 / 正解の総数. 正解が K 件より多い利用者では 1 に届かない (割る数を min(K, 正解の数) にはしない)
- NDCG@K = DCG / 理想の DCG. DCG は, 上位 K 件の中の正解の順位 r (1 から数える) ごとに 1 / log2(r + 1) を足した和 (正解の重みは全て 1). 理想の DCG は, 正解を上から min(K, 正解の数) 件並べたときの和. 正解が K 件より多い利用者でも, 上位 K 件が全て正解なら 1 になる
- 正解の無い利用者は対象にしない (割る数が 0 になるため). 対象の利用者がいない場合 (利用者が 0 人の場合も含む) は 0
- どちらの指標も, 対象の利用者の値の単純な平均

照合用の例 (手で計算した値. ML-Inference も同じ値を確認する) は次の通り. 並べたアイテムと正解は, 利用者の順の並びで示す.

| 例 | 並べたアイテム | 正解 | 値 |
| --- | --- | --- | --- |
| 様々な利用者が混ざる | `[[10, 11, 12], [20, 21, 22], [], [40, 41, 42]]` | `[{11, 13, 14}, set(), {30}, {40}]` | 対象は 1, 3, 4 人目 (2 人目は正解が無い. 3 人目は上位が空なので 0, 4 人目は 1 位が正解なので 1). K = 1 は Recall 1/3, NDCG 1/3. K = 2 は Recall 4/9 ((1/3 + 0 + 1) / 3. 1 人目は 2 位の 1 件で 1/3), NDCG (1 / log2 6 + 0 + 1) / 3 (1 人目は (1 / log2 3) / (1 + 1 / log2 3) = 1 / log2 6). K = 3 は Recall 4/9, NDCG (1 / (1 + 1.5 × log2 3) + 0 + 1) / 3 (1 人目の理想の DCG は 1 + 1 / log2 3 + 1/2). K = 5 (並べた 3 件より多い) は K = 3 と同じ |
| 正解が K 件より多い | `[[3, 1, 2, 7]]` | `[{1, 2, 3, 4, 5}]` | K = 2 は Recall 2/5, NDCG 1 (上位 2 件が全て正解). K = 3 は Recall 3/5, NDCG 1. K = 4 は Recall 3/5, NDCG (1 + 1 / log2 3 + 1/2) / (1 + 1 / log2 3 + 1/2 + 1 / log2 5). K = 6 (並べた 4 件より多い) は Recall 3/5, NDCG (1 + 1 / log2 3 + 1/2) / (1 + 1 / log2 3 + 1/2 + 1 / log2 5 + 1 / log2 6) (理想の DCG は min(6, 5) = 5 件で求める) |
| 対象の利用者がいない | `[[1, 2], []]` | `[set(), set()]` | K = 1 と K = 2 の Recall と NDCG は 0 |

### 需要の予測と発注の pinball loss と見込みのコスト

需要の予測と発注とは, 商品ごとの日ごとの販売数の記録から予測期間の需要を分位点で予測し, 品切れのコストと売れ残りのコストの比から決まる分位点で, 発注数を決める問題である. その評価は, `pinball_loss` と `order_cost` (発注数の見込みのコスト) で求める. どちらも, 学習したモデルの予測と, 呼ぶ側が決めた発注数を受け取り, 予測と発注数の決定そのものは行わない. 水準 τ = `shortage_cost` / (`shortage_cost` + `holding_cost`) の分位点を選び, 在庫数を引いて 0 から上限の間に収めるのは, 呼ぶ側の雛形と推論の段階である. 需要の点予測の誤差は, 通常の回帰の指標 (mae など) で測る. 学習の段階では `on_epoch_end` の指標と `save_evaluation` の表に, 推論の段階 (ML-Inference) では結論の値に使う. 価格の最適化の指標と同じく torch だけで計算する. ML-Inference は ML-Found に依存せず, 下の照合用の例で同じ値になることを自分のテストで確認する. pinball loss で学習し, 発注数を決めて評価の表に残す流れは, `examples/demand/` に例がある.

```python
from ml_found import order_cost, pinball_loss, save_evaluation

levels = [0.1, 0.5, 0.9]    # 学んだ分位点の水準

# 予測期間の実際の需要 (N,) と, 水準ごとの予測 (N, 水準の数)
pinball = pinball_loss(actual, quantiles, levels)

# 選んだ発注の数と, 前の期間と同じ数の発注 (どちらも在庫の数を足した, 売れる数)
cost = order_cost(
    actual, order, shortage_cost=3, holding_cost=1, baseline=last_period
)

# 学習の後の評価の表と, 水準ごとと行ごとの表に
metrics = {
    "pinball_loss": pinball["mean"], "order_cost": cost["total"],
    "order_cost_baseline": cost["baseline_total"],
    "order_cost_ratio": cost["ratio"],
    "order_cost_diff": cost["total"] - cost["baseline_total"]
}
save_evaluation(
    experiment, "demand", metrics, "test",
    better={
        "pinball_loss": "lower", "order_cost": "lower",
        "order_cost_ratio": "lower", "order_cost_diff": "lower"
    }
)
save_evaluation(experiment, "pinball_levels", pinball["levels"], "test")
save_evaluation(experiment, "order_items", cost["items"], "test")
```

入力の決まりは次の通り.

- 次の値は, テンソル, NumPy の配列, 数の並びのいずれかで渡す: 実際の値 (需要), 分位点の予測, 販売可能数 (在庫数 + 発注数), 比較用の販売可能数 (在庫数 + 比較用の発注数). 勾配の付いたテンソルと GPU 上のテンソルも受け付け, CPU の float64 に変換して計算する. 行数が 0 の場合と, 形が合わない場合はエラー. 整数でない数も受け付ける (予測期間の需要の分位点は, 整数とは限らないため)
- 欠損値 (nan) と無限大はエラー. 欠損した行は渡す前に除く
- 実際の値, 販売可能数, 比較用の販売可能数は 0 以上の数 (需要, 在庫数, 発注数は負にならないため). 負の数はエラー
- 分位点の予測は, 有限の数なら負の数も受け付ける (モデルの出力を 0 で切る前の値でも, loss は決まるため). 水準の順に大きくなっていなくてもよい (分位点の交差もそのまま計算する)
- 分位点の水準は 1 次元の並びで, 0 より大きく 1 より小さい有限の数にする. 次の場合はエラー: 0 と 1, 範囲外の値, 同じ水準が 2 つある場合, 空の場合, 真偽値, 文字列. 予測の列は水準と同じ順にする. 水準を大きさの順に並べる必要はない. 数の並び, NumPy の配列, テンソル, `Decimal` は 10 進の表記どおりに読む (価格の最適化の候補と同じ. float32 の 0.1 も 0.1 として扱う)
- 品切れのコスト `shortage_cost` と売れ残りのコスト `holding_cost` は, 商品 1 つあたりの, 同じ通貨単位の有限の正の数 (Python と NumPy の数か `Decimal`. 10 進の表記どおりに読む). 0 以下はエラー (どちらかが 0 だと, 選ぶ分位点の水準 τ が 0 か 1 になり, 分位点で決まらないため). 全ての行で同じ値を使う
- 比較用の発注数 `baseline` は任意 (`None` なら比較しない). 呼ぶ側が, 前の期間の実際の需要などを渡す

pinball loss の決まりは次の通り.

- 行ごと, 水準ごとの loss = max(q (y - ŷ), (q - 1) (y - ŷ)). y は実際の値, ŷ は水準 q の予測. 予測が実際より小さいと差の q 倍が, 大きいと差の 1 - q 倍が loss になる
- 戻り値は次の辞書. `levels` は, 列 `level` (渡した順の水準) と `loss` (水準ごとの, 全ての行の loss の平均) がある辞書で, `save_evaluation` の表にそのまま渡せる. `mean` は, 全ての行と水準の loss の平均 (水準ごとの平均の平均と同じ). どちらも小さいほど良い

学習の loss には `PinballLoss` を使う. `pinball_loss` は評価用なので, 勾配を外して Python の数を返す. そのため step の loss には使えない. `PinballLoss` は `torch.nn.Module` で, 作るときに水準を受け取る. 実際の値と分位点の予測から, 勾配の付いたスカラーのテンソルを返す. 計算方法は `pinball_loss` と同じで, 値は `pinball_loss` の `mean` と一致する (下の例). 評価の値と学習の loss の計算方法がずれないよう, 雛形は loss を自分で書かずにこれを使う.

```python
from ml_found import PinballLoss

criterion = PinballLoss([0.1, 0.5, 0.9])


def step(model, batch, phase):
    inputs, actual = batch    # actual は予測期間の実際の需要 (N,)
    quantiles = model(inputs)["quantiles"]    # (N, 水準の数)
    return {"loss": criterion(actual, quantiles)}
```

- 水準の決まり (範囲, 重複, 空, 10 進の表記どおりに読むこと) は `pinball_loss` と同じで, 作るときに確認する. 水準は `levels` (渡した順の数の並び) に持つ. 重みではないので, `state_dict` とチェックポイントには入らない
- 分位点の予測は, (行数, 水準の数) の浮動小数点数のテンソルにする (勾配を流すため). 数の並び, NumPy の配列, 整数のテンソルはエラー. loss は予測と同じデバイスと型で計算し, 予測と同じデバイスと型のスカラーを返す (float32 の予測は float32 のまま, GPU 上の予測は GPU 上のまま計算し, CPU の float64 には変換しない)
- 実際の値は, テンソル, NumPy の配列, 数の並びのいずれかで, 予測と同じデバイスと型に変換して計算する. 1 次元で行数が予測と同じであることと, 0 以上の有限の数であることは, `pinball_loss` と同じ決まり. 実際の値のテンソルに勾配がある場合は, 実際の値にも勾配が流れる
- 分位点の予測の nan と無限大はエラー (`pinball_loss` と同じ). 値を確認するため, 呼ぶたびに GPU から真偽値を 1 つ読む
- 予測の勾配は, 予測が実際より大きい要素では (1 - q), 小さい要素では -q を, 行数 × 水準の数で割った値になる. 差が 0 の要素では, 2 つの傾きの平均 (0.5 - q) を同じ数で割った値になる

見込みのコストの決まりは次の通り.

- 行ごとの不足数 = max(需要 - 販売可能数, 0), 余剰数 = max(販売可能数 - 需要, 0), コスト = `shortage_cost` × 不足数 + `holding_cost` × 余剰数. 引数 `order` には, 在庫数と発注数を足した販売可能数を渡す (不足数と余剰数は, 販売可能数と需要の差で決まるため). 比較用の発注数 `baseline` にも, 同じく在庫数を足した販売可能数を渡す
- 戻り値は次の辞書. `items` は, 列の名前から行ごとの値の並びへの辞書 (`save_evaluation` の表にそのまま渡せる)
    - `items`: `shortage` (不足数), `excess` (余剰数), `cost` (コスト). 比較用の発注数を渡した場合は, `baseline_cost` (比較用の発注数でのコスト) も含む
    - `total`: コストの和 (小さいほど良い)
    - `baseline_total`: 比較用の発注数でのコストの和. 比較しない場合は nan
    - `saving`: `baseline_total` - `total` (正なら, 比較用の発注数よりコストが小さい). 比較しない場合は nan
    - `ratio`: `total` / `baseline_total` (1 より小さいと, 比較用の発注数より良い). 比較しない場合と, `baseline_total` が 0 の場合は nan (比がコストの増減を表さないため. `saving` で比べる. 評価の表には `saving` ではなく `order_cost_diff` を書く). `save_evaluation` では null になり, 監視する指標にするとエラーになるので, その場合は `total` を監視する
- 評価の表では, 比較用の発注数との比較を 1 組の列で書く. 列は `order_cost_baseline` (`baseline_total`) と `order_cost_diff` (`total` - `baseline_total`. 小さいほど良い. 負なら比較用の発注数よりコストが小さい) で, 上の例と `examples/demand/` はこの名前で書く. 同じ内容の列を, 別の名前 (`baseline_cost`) や逆の符号 (`saving` と同じ向きの `order_cost_saving`) で並べない. 評価の表で似た列が 2 つ並ぶと, どちらを見ればよいか分からなくなるため

照合用の例 (手で計算した値. ML-Inference も同じ値を確認する) は次の通り. まず pinball loss の例を示す. 予測は, 行ごとに水準の順で並べる. `PinballLoss` の戻り値も, 予測の型 (float64 と float32) とデバイスによらず `mean` と同じ値になる.

| 例 | 実際の値 | 予測 | 水準 | 値 |
| --- | --- | --- | --- | --- |
| 水準が 1 つ | `[10, 4, 7]` | `[[8], [6], [7]]` | `[0.5]` | 差 y - ŷ は 2, -2, 0 で, loss は 1, 1, 0. `loss` = `[2/3]`, `mean` = 2/3 |
| 水準が複数 | `[10, 4, 0]` | `[[6, 9, 13], [2, 5, 4], [-1, 0, 2]]` | `[0.1, 0.5, 0.9]` | 1 行目の loss は 0.4, 0.5, 0.3 (0.9 は差が -3 なので 0.1 × 3). 2 行目は 0.2, 0.5, 0 (0.5 と 0.9 の予測が交差). 3 行目は 0.1, 0, 0.2 (予測 -1 も受け付ける). `loss` = `[7/30, 1/3, 1/6]`, `mean` = 11/45 |

見込みのコストの例は次の通り.

| 例 | 需要, 販売可能数, コスト | 比較用の販売可能数 | 値 |
| --- | --- | --- | --- |
| 足りる行と余る行が混ざる | 需要 `[10, 5, 8, 0]`, 販売可能数 `[12, 3, 8, 2]`, `shortage_cost` 3, `holding_cost` 1 | `[7, 9, 8, 0]` | `shortage` = `[0, 2, 0, 0]`, `excess` = `[2, 0, 0, 2]`, `cost` = `[2, 6, 0, 2]`, `baseline_cost` = `[9, 4, 0, 0]`. `total` = 10, `baseline_total` = 13, `saving` = 3, `ratio` = 10/13 |
| 比較しない | 需要 `[4, 6]`, 販売可能数 `[6, 2.5]`, `shortage_cost` 2, `holding_cost` 0.5 | `None` | `shortage` = `[0, 3.5]`, `excess` = `[2, 0]`, `cost` = `[1, 7]` (`baseline_cost` の列は無い). `total` = 8. `baseline_total`, `saving`, `ratio` は nan |
| 比較用のコストが 0 | 需要 `[3, 0]`, 販売可能数 `[3, 1]`, `shortage_cost` 4, `holding_cost` 1 | `[3, 0]` | `cost` = `[0, 1]`, `baseline_cost` = `[0, 0]`. `total` = 1, `baseline_total` = 0, `saving` = -1, `ratio` = nan |

## 15. 外部ライブラリの乱数

ML-Found がシードを固定して状態を保存するのは, Python, NumPy, torch の全体の乱数だけ. 独自の乱数生成器があるライブラリ (qiskit など) も, `register_rng` で登録すれば同じように扱われる.

```python
from qiskit_machine_learning.utils import algorithm_globals

from ml_found import register_rng, start_experiment


def seed_qiskit(seed: int) -> None:
    algorithm_globals.random_seed = seed


def get_qiskit_state() -> dict:
    return algorithm_globals.random.bit_generator.state


def set_qiskit_state(state: dict) -> None:
    algorithm_globals.random.bit_generator.state = state


# シードを固定する start_experiment の前に登録
register_rng("qiskit", seed_qiskit, get_qiskit_state, set_qiskit_state)
experiment = start_experiment(cfg, diff, str(project_dir))
```

- 登録した乱数は, `start_experiment` で `experiment.seed` を使って固定し, `trainer.valid_seed` でも固定する (検証の後は状態を戻す). 登録した名前は `train.log` に残る. `start_experiment` の後に登録すると固定されないので, `Trainer` の作成時に警告が出る
- 状態は, チェックポイントの乱数の状態 (`rng` の `extra`) に名前ごとに保存され, 再開時に戻る. 状態に使える型は, テンソル, 数値, 文字列, `None`, NumPy の配列と, これらを要素とするリスト, タプル, 辞書だけ. NumPy の配列は安全に読み込める形に変えて保存し, 戻すときに配列に戻す. それ以外の型は `register_rng` の時点でエラーになる
- `get_state` は今の状態のコピーを返す. 検証の前に取り出して後で戻すので, 後から変わる値を返すと元に戻らない. `seed_fn` で乱数生成器を作り直す場合は, ライブラリが参照している生成器そのものを置き換える (古い生成器を持ち続けるコードには効かない)
- 登録は Python のプロセスが終わるまで続く. 同じプロセスで別の実験をする場合は, `unregister_rng(name)` で登録を外す (`register_rng` と同じく `ml_found` から import できる)
- 再開元と今回で登録した乱数が違う場合は, 戻せない乱数について警告し, `train.log` にも残す. 再開元に状態が無い乱数は, `start_experiment` がシードで固定した最初の状態から使い直す. そのため, 中断せずに学習した場合とは結果が一致しない
- 外部ライブラリの乱数から作ったテンソルは, `step` の中でバッチと同じデバイスに移す (`.to(x.device)` など)

## 16. 学習の再開

`trainer.resume_from` に前回の `last.pt` を指定すると, 学習の状態を戻して続きのエポックから学習する. 戻す状態は, モデル, Optimizer, Scheduler, 記録, Early Stopping, 乱数 (`register_rng` で登録したものを含む), loader の状態. loader の状態には, 強化学習の環境の乱数, 環境の層の状態 (正規化の統計量と `state_dict` の値), 探索の設定が含まれる (下に書く).

```yaml
# configs/experiment/train.yaml
trainer:
  resume_from: outputs/wine/2026-11-08/16-18-27/last.pt
```

- 相対パスは, `experiment.output_dir` と同じくプロジェクトのディレクトリを基準にする
- `last.pt` にはベストモデルの重みも含まれるので, `last.pt` だけで再開できる. `trainer.checkpoint.last_with_best: false` の場合は, 同じディレクトリの `best.pt` からベストモデルの重みを戻す
    - `best.pt` には, 学習しているモデルの重み (`model`) と, 別のモデルから取ったベストモデルの重み (`checkpoint` の `best_model`) がある. どちらを使うかは, 再開元のチェックポイントに残した `separate_best_model` で決める. この値は, ベストモデルの重みを別のモデル (`trainer.ema.decay` の EMA か, 上書きした `eval_model` が返すモデル) から取ったかを表す. そのため, EMA の有無や `eval_model` の上書きを変えて再開しても, 再開元のベストモデルの重みが戻る. `separate_best_model` が無いチェックポイントでは, 再開元の `ema` の有無と今の `eval_model` の上書きで決める
    - `best.pt` が無い場合と, `every_n_epochs` によって `last.pt` の後に `best.pt` が更新されていてエポックが合わない場合は, 警告が出る. このとき再開後に改善しなければ, 最後のエポックの重みが残る (`run.json` の `final_weights` は `last`)
    - `best_weights_only: true` の `best.pt` と `final_model.pt` は学習の状態を含まない. これらを再開に指定すると, 出力先を作る前にエラーになる
- `trainer.monitor` や `trainer.mode` を再開元から変えるとエラーになる
- Early Stopping で止めた学習を再開しても, 学習は進まない
- Scheduler の状態は, 引数 (`T_max` など) も含めて再開元から戻る. そのため config で引数を変えて再開しても効かず, 警告が出る. 例えば `T_max: ${trainer.epochs}` は, 再開時に `epochs` を増やしても変わらない
    - `trainer.resume_scheduler: config` にすると, 引数が違う場合は config の引数で Scheduler を作り直し, 再開元と同じステップ数まで進める. 再開元で進めた回数が config の総ステップ数を超える場合はエラーになる. 再開した後の学習率は, config の引数で最初から中断せずに学習した場合と同じになる (再開元までのエポックは元の引数で学習したまま). 作り直すのは, 引数を書き換えるだけでは戻らない学習率があるため (例えば `T_max` を過ぎて 0 になった学習率)
    - 指標で学習率を変える ReduceLROnPlateau は進め直せないので, 警告を出して再開元の状態を使う. 自分で作って渡した Scheduler は対象外
    - 引数の違いは, config から作った直後の Scheduler の状態 (学習の進捗で変わる値を除く) と, Scheduler が Optimizer に書き込む値 (`OneCycleLR` の `max_lr` など) を比べて調べる. そのため, 別の名前で持つ引数の違いも分かる (`OneCycleLR` の `epochs` は `total_steps`, `pct_start` は区切りのステップ, `CyclicLR` の `max_lr` は `max_lrs`, `base_lr` は `base_lrs` として持つ). Optimizer の引数 (`lr` など) の違いは対象外で, 再開元の値が使われる
- `last.pt` を保存する間隔を空けていると, 再開元の `best.pt` が `last.pt` より後のエポックのベストモデルの場合がある. この `best.pt` は再開で捨てる履歴に属するので, 新しい出力先にコピーしない (`train.log` に警告が出る)
- `persistent_workers=True` の DataLoader では, ワーカーの乱数のシードを最初の 1 回だけ引く. そのため再開した学習は, 中断せずに学習した場合と一致しない (警告が出る). 一致させたい場合は `num_workers: 0` にする
- 存在しない `resume_from` を指定すると, 出力先を作る前にエラーになる
- `trainer.ema.decay` の EMA の重みと更新回数も戻る. 再開元と EMA の設定が違う場合は, 「重みの指数移動平均 (EMA)」の「再開」に書く
- 学習と検証の loader の状態も戻せる. loader が `checkpoint_state()` (チェックポイントに入れる状態を返す) と `load_checkpoint_state(state)` (状態を戻す) の両方がある場合は, その状態を `last.pt` の `loaders` (`train` と `valid`) に入れる. 再開時と, エポックの途中で止めた場合に, この状態を戻す
    - `RolloutLoader` と `EvaluationLoader` はこの 2 つがある (「強化学習」の「再開」). 自分で書く loader も, この 2 つを持てば同じように戻る
    - `load_checkpoint_state` は, 文のリストを返してよい. 戻せなかった状態や, 再開元の値で上書きした設定を伝える文で, `Trainer` が警告を出して `train.log` に残す
    - 状態は `register_rng` の状態と同じ型だけで作る (チェックポイントを安全に読み込むため). メソッドに `state_dict` の名前は使わない (DataLoader などが持つ `state_dict` を意図せず保存しないため)
    - 再開元に loader の状態が無い場合 (この仕組みより前のチェックポイントなど) と, 状態を受け取る loader が無い場合は警告し, `train.log` にも残す

同じ `Trainer` で `fit` を呼び直すと, 前の `fit` の続きとして学習する. 最後に終えたエポックの次から, `trainer.epochs` の数だけ学習する (3 エポックの後なら 4 から 6). 記録と `last.pt` は, 同じ実験のディレクトリに続けて書く.

```python
trainer = Trainer(model, experiment, step)
trainer.fit(train_loader, valid_loader)   # エポック 1 から 3
trainer.fit(train_loader, valid_loader)   # エポック 4 から 6 (続き)
```

- モデルの重みは, 前の `fit` の最後のエポックのものから続ける. 学習の後にベストモデルや `eval_model` の重みに置き換えていても, 置き換える前の重みに戻す. 置き換える前の重みは, 呼び直しに備えて `fit` の後も cpu に持つ
- 前の `fit` がエポックの途中でエラーか割り込み (Ctrl-C) で止まった場合は, そのエポックを捨てて, 最後に終えたエポックの状態に戻してから続ける (「学習の外からの確認と中断」のエポックの途中で止める場合と同じ). Optimizer, Scheduler, 更新回数, 乱数, ベストモデルもそのまま続く
- Early Stopping は, 呼び直すたびに停止のフラグと patience のカウンタを戻す (前の `fit` で止まっていても学習する)
- `resume_from` は最初の `fit` でだけ使う
- 監視する指標は前の `fit` と同じにする. 検証用データを渡すかどうかを変えて指標が変わる場合はエラーになる
- `auto` で補った Scheduler の引数 (`T_max` など) は, 最初の `fit` の長さに合わせた値. そのため続きの学習では予定を超えて進む (警告が出る). `OneCycleLR` は総ステップ数を超えられない. 学習用データのバッチ数が分かる場合は, 前の `fit` までを含めた総ステップ数が予定を超える時点で, 学習を始める前にエラーになる
- `run.json` の開始時刻, 終えたエポック数, ベストモデルは前の `fit` から引き継ぐ. 所要時間 (`duration_sec`) は全ての `fit` の合計. 前の `fit` で置いた `STOP` のファイルは消す
- 学習の前の確認 (`OneCycleLR` の総ステップ数など) でエラーになった場合は, モデルの重みなどを変えない. 前の `fit` が学習を始める前に止まった場合は, 続きではなく最初の `fit` として扱う (`resume_from` も使う)
- Optimizer を差し替えたい場合 (一部を凍結して学習した後に全体を学習するなど) は, 新しい `Trainer` を作る

## 17. 学習後のモデル

`fit` の後の `trainer.model` は, ベストモデルの重みになっている (`trainer.restore_best: true` かつ `select_best: true` の場合). `trainer.ema.decay` を使った場合は EMA のモデルの重みに, `eval_model` を上書きした場合はそのメソッドが返すモデルの重みになる.
後から使う場合は `final_model.pt` を読み込む. `final_model.pt` は cpu のテンソルで保存するので, 学習したデバイスに関わらず読み込める.

GAN のように, loss がモデルの良し悪しの指標にならない場合がある. このときは `trainer.select_best: false` にすると, ベストモデルを選ばず (`best.pt` も作らない), 最後のエポックの重みが残る. β-VAE などのように学習の途中で loss の定義が変わる場合は, ベストモデルを記録しつつ最後の重みも残したいことがある. このときは `trainer.restore_best: false` にする.

```python
import torch

model.load_state_dict(torch.load("outputs/wine/.../final_model.pt"))
```

## 18. 重みの指数移動平均 (EMA)

`trainer.ema.decay` に減衰率を書くと, ML-Found は学習するモデルの重みの指数移動平均 (EMA) があり, 検証, ベストモデル, `final_model.pt` に使う. 拡散モデルや画像の生成でよく使う手法. 既定の `null` では使わない.

```yaml
# configs/default/train.yaml
trainer:
  ema:
    decay: 0.999         # 更新ごとに EMA = decay × EMA + (1 - decay) × 今の重み
    use_buffers: false   # BatchNorm の統計量などのバッファは平均せずにコピー
```

- **更新**: パラメータを更新するたびに, Optimizer の更新の後で EMA を 1 回更新する (`update_parameters` の中. `torch.optim.swa_utils.AveragedModel` と `get_ema_multi_avg_fn` を使う). 最初の更新では今の重みをコピーする. 勾配を使わない Optimizer, closure を使う Optimizer, 名前付きの複数の Optimizer でも同じ. `manual_optimization: true` では, `step` の中で更新した後に 1 回更新する. `update_parameters` を上書きする場合は, `super().update_parameters(loss)` を呼べば EMA も更新される (呼ばないと更新されない)
- **バッファ**: `trainer.ema.use_buffers: false` (既定) では, バッファ (BatchNorm の統計量など) を平均しない. 更新のたびに, 学習しているモデルの値をコピーする. `true` ではパラメータと同じく平均する
- **検証と保存に使うモデル**:
    - 検証, 学習用データの再評価 (`eval_train`), ベストモデルの判定には, EMA のモデルとその重みを使う
    - `final_model.pt` と `fit` の後の `trainer.model` は, EMA のベストモデルの重みになる (`restore_best: false` か `select_best: false` では, 最後の EMA の重み)
    - `last.pt` と `best.pt` の `model` は, 再開に使うため学習しているモデルの重みのまま. EMA の状態 (重み, 更新回数, 減衰率, `use_buffers`) はチェックポイントの `ema` に入れる
    - EMA のベストモデルの重みは, `best.pt` でも `checkpoint` の `best_model` に入れる. 重みだけの `best.pt` (`best_weights_only: true`) の `model` は, EMA のベストモデルの重み
    - どれも, 「継承して細かく変える」で `eval_model` を上書きした場合と同じ動作
- **ベストモデルの選び方**: 監視する指標は, EMA のモデルで検証した値. 減衰率が大きいと, 学習の始めの EMA は最初の重みを多く含む. そのため始めのエポックでは, 検証の値が学習しているモデルの値より悪い (ベストモデルは EMA の値どうしで比べるので, 選び方は変わらない). 検証しない場合は `train/loss` (学習しているモデルで計算した値) で判定し, EMA の重みを記録する. EMA の重みの良し悪しで選ぶには, 検証用のデータを渡す
- **再開**: `last.pt` の `ema` から EMA の重みと更新回数を戻すので, 再開した学習は中断せずに学習した場合と一致する (他の状態と同じく「学習の再開」の条件を満たす場合). エポックの途中で止めた場合 (「学習の外からの確認と中断」) と, 同じ `Trainer` で `fit` を呼び直した場合も, EMA は他の状態と一緒に戻って続く. 再開元と設定が違う場合の動作は次のとおりで, どれも警告を出して `train.log` に残す
    - 再開元に EMA の状態が無い場合 (EMA を使わなかった実験, `ema` が無いチェックポイント): 再開した重みから EMA を始める. 再開元のベストモデルは, 値も重みも, 再開元で検証に使ったモデル (既定は学習しているモデル. `eval_model` を上書きした場合はそのモデル) のもの. `last_with_best: false` では, 再開元の `best.pt` の `model` から戻す (`eval_model` を上書きした場合は `checkpoint` の `best_model` から戻す). 再開した後は, EMA で検証した値と比べる
    - 再開元は EMA を使い, 今回は使わない場合: 再開元の EMA の状態は使わない. 再開元のベストモデルは, 値も重みも, 再開元で検証に使ったモデル (既定は EMA. `eval_model` を上書きした場合はそのモデル) のもの. `last_with_best: false` では, 再開元の `best.pt` の `checkpoint` の `best_model` から戻す. 再開した後は, 学習しているモデルで検証した値と比べる
    - 減衰率か `use_buffers` が再開元と違う場合: 戻した EMA の重みから, 今回の値で続ける
- **継承で上書きできるメソッドとの関係**:
    - EMA は `trainer.ema_model` (`AveragedModel`. 使わない場合は `None`) が持つ. 既定の `eval_model()` は, その中のモデル (`trainer.ema_model.module`) を返す. 学習中に生成のサンプルを作る場合などは `self.eval_model()` を使う
    - `fit` の後の `trainer.eval_model()` は最後の EMA の重みのまま. EMA のベストモデルの重みがあるのは, `trainer.model` と `final_model.pt` だけ
    - 継承したクラスでは, `ema_model` という名前の属性を使わない. EMA の更新がこの属性を使うので, 自分の EMA をこの名前で置くと, 知らないうちに 2 回更新される
    - `eval_model` を上書きした場合は, 上書きした方を使う (EMA を持ったまま, 学習しているモデルで検証する場合など). このとき EMA の重みは `final_model.pt` にならず, チェックポイントの `ema` にだけ残る
    - EMA の状態は ML-Found がチェックポイントの `ema` に入れるので, `extra_state_dict` に足さなくてよい (`extra` は継承したクラスの状態だけのまま)
    - 継承したクラスで EMA を自分で持つ書き方 (「継承して細かく変える」の例) も動く. ただし `trainer.ema.decay` と両方を使うと 2 つの EMA があることになるので, どちらかにする
- **メモリ**: モデルと同じ大きさのコピーをデバイスに持つ. コピーは `Trainer` の作成時に `copy.deepcopy` で作る. そのためコピーできないモデルでは, `Trainer` の作成時にエラーになる (出力先が作られた後なので, `run.json` は `failed`)
- **確認**: `trainer.ema.decay` は `null` か, 0 より大きく 1 より小さい数 (真偽値は不可). エラーは, 出力先を作る前に見つかる (`check_trainer_config`)

### 他のリポジトリへの影響

- **出力の形**:
    - 形式のバージョンは変えない. `config.yaml` と `diff.yaml` に `trainer.ema` の項目が増える (項目を足すだけの変更)
    - `final_model.pt` は, EMA を使っても, 学習するモデルと同じ名前と形の `state_dict` なので, 読み方は変わらない (重みが EMA のものになるだけ)
    - `run.json` の `final_weights` の値 (`best`, `last`, `partial`) の意味も同じ. EMA を使った実験では, どのエポックの EMA の重みかを表す
    - チェックポイントの中の形は, 他のリポジトリとの約束に含まない (FORMAT.md)
    - 読む側は, `config.yaml` の `trainer.ema.decay` が `null` でなければ, `final_model.pt` が EMA の重みだと分かる
- **画面 (ML-Dashboard) の起動フォームと config の確認**:
    - 画面は config の確認に `check_trainer_config` を使うので, 減衰率のエラーも起動の前に見つかる
    - 起動フォームに欄が無くても, experiment の config に `trainer.ema.decay` を書けば使える. 欄を足すかは画面の側が決める. 足す場合は, この項目を知らないバージョンの ML-Found の config では欄を出さない
    - 画面の submodule の ML-Found がこの項目を知らないバージョンだと, `trainer.ema` を書いた config は「default に無い項目」のエラーになる. そのため画面とプロジェクトで ML-Found のバージョンをそろえる

## 19. 大きな学習済みモデルの微調整

学習済みモデルの一部を凍結して微調整するときに, 学習のスクリプトや継承したクラスで毎回書いていた処理を, config の項目で指定できるようにする. 項目は次の 4 つで, どれも既定では使わない: 勾配の蓄積, 混合精度 (bf16), 学習を始める前に読む重み, 学習するパラメータだけのチェックポイント.

```yaml
# configs/default/train.yaml
trainer:
  accumulate_grad_batches: 4     # 4 バッチの勾配を貯めて 1 回更新
  precision: bf16                # 順伝播と loss を bfloat16 の自動混合精度で計算
  init_weights:
    path: weights/pretrained.pt  # 始める前に読む重み (プロジェクトからの相対パス)
    source_prefix: encoder.      # ファイルのキーのうち, この接頭辞で始まるものを
    target_prefix: backbone.     # この接頭辞に付け替えて読む
    strict: false
  checkpoint:
    trainable_only: true         # last.pt と best.pt から凍結した重みを省く
```

**勾配の蓄積** (`trainer.accumulate_grad_batches`. 1 以上の整数, 既定 1): 指定した数のバッチの勾配を貯めてから, 1 回更新する. メモリに載る小さなバッチで, 大きなバッチと同じ更新をするため.

- 各バッチの loss を貯める数で割ってから逆伝播するので, 貯めた勾配は loss の平均の勾配になる (バッチの大きさがそろっていれば, 合わせた大きなバッチの勾配と同じ). 勾配のクリッピングと `train/grad_norm` の記録は, 貯めた勾配に対して 1 回行う
- エポックの最後の端数 (バッチ数が割り切れない場合) も 1 回更新し, 勾配は貯めた数での平均に直す. 勾配はエポックをまたがない. 再開とエポックの途中での停止はエポックの区切りで決まるので, 中断せずに学習した場合と一致する. バッチ数が無い loader では, エポックの終わりに端数の分を更新する
- 更新回数 (`global_step`), `scheduler.interval: step` の Scheduler, EMA, 更新ごとの学習率の記録は, 実際に更新した回だけ進む. 学習全体のステップ数 (`auto`, `warmup_ratio`, `OneCycleLR` の総ステップ数) は, エポックごとの更新の回数 (バッチ数を貯める数で割って切り上げた数) から補う. 指標はバッチごとに記録する (変わらない)
- 使えるのは, 勾配を使う 1 つの Optimizer を ML-Found が更新する場合だけ. 次と一緒に書くと, 出力先を作る前にエラーになる: closure を使う Optimizer (LBFGS など), 勾配を使わない Optimizer, `optimizers`, `manual_optimization`. 自分で作って渡した Optimizer では, `Trainer` の作成時にエラーになる
- BatchNorm の統計量はバッチごとに更新されるので, 大きなバッチで学習した場合とは一致しない

**混合精度** (`trainer.precision`. `fp32` か `bf16`, 既定 `fp32`): `bf16` では, 学習, 検証, 学習用データの再評価の `step` (closure の中も含む) を, `torch.autocast(device_type, dtype=torch.bfloat16)` の中で呼ぶ. 重み, 勾配, Optimizer の状態, チェックポイント, `final_model.pt` は, モデルの重みの型 (普通は float32) のまま. bfloat16 は float32 と同じ指数の範囲があるので, loss のスケーリング (`GradScaler`) は使わない. 逆伝播は, PyTorch の推奨に従い autocast の外で行う. loss を float32 で計算したい場合は, `step` の中で `pred.float()` にしてから loss を計算する.

- 学習のデバイスで bf16 を使えるかは, 出力先を作る前に確認する (`check_precision`). 小さな行列の積を実際に計算し, 結果が bfloat16 になるかを調べる. bfloat16 に対応しない GPU と, 自動混合精度が無いデバイスではエラーになる. 使えるのは cpu, cuda (対応する GPU), mps
- 再開した場合と, 同じ `Trainer` で `fit` を呼び直した場合は, 同じ精度なら中断せずに学習した場合と一致する. 精度を変えて再開してもよい (エラーにはしない)
- mps での効果の目安 (Apple M3, PyTorch 2.15, `nn.TransformerEncoder` の 6 層, 幅 512, 長さ 256, AdamW):
    - バッチ 32 での 1 回の更新は, fp32 が 655 ms, bf16 が 589 ms (1 割ほど速い)
    - 確保したメモリ (`torch.mps.driver_allocated_memory`) は, fp32 と bf16 でほぼ同じ (3.3 GB)
    - バッチ 8 を 4 回貯めると, 確保したメモリは 1.2 GB に減り, 1 回の更新は 3% から 8% 遅くなる
    - まとめると, mps でメモリを減らすのは勾配の蓄積で, bf16 は速さが少し上がるだけ

**学習を始める前に読む重み** (`trainer.init_weights`): `Trainer` の作成時 (EMA のコピーと Optimizer を作る前) に, ファイルの重みの一部をモデルに読み込む. 学習済みのバックボーンを自分のモデルの一部に読み込む場合や, 学習するパラメータだけのチェックポイントから新しい学習を始める場合に使う.

- `path` のファイルは次のどちらか: `state_dict` を保存したもの (`final_model.pt` など), ML-Found のチェックポイント (`last.pt`, `best.pt`. 中の `model` を読む). 相対パスはプロジェクトのディレクトリを基準にする. `torch.load(weights_only=True)` で, テンソルをメモリに読み込まずにファイルを参照して (`mmap`) 読む. ファイルが無い場合と, 重みの辞書でないファイルは, 出力先を作る前にエラーになる (`check_init_weights`)
- `source_prefix` で始まるキーだけを選び, その接頭辞を `target_prefix` に付け替えて, モデルにある名前の重みを読み込む. 形が違う重みがある場合と, 1 つも読み込めない場合 (接頭辞のエラーなど) はエラーになる. `strict: true` では, モデルの全ての重みがそろい, 使わない重みも無いことが必要. 次の内容を `train.log` に書く: 読み込んだ数, ファイルに無いモデルの重み, 使わなかったファイルの重み (後の 2 つは 10 個まで名前も書く). 同じ内容は, `Trainer` の属性 `init_weights_report` (キー `loaded`, `missing`, `unused` ごとのリスト) でも読める
- `trainer.resume_from` で再開する場合も読み込む. 読み込んだ重みは再開元の重みで上書きされる. ただし学習するパラメータだけのチェックポイントに無い凍結した重みは, ここで読み込んだ値になる
- 凍結 (`requires_grad`) は変えない. 凍結は, モデルの組み立て (ML-ModelControl の `train: false` など) か学習のスクリプトで行う. ML-ModelControl のモデルの定義で外部の重み (`weights`) を指定できる場合は, 定義に書く方を勧める (付け替えの書き方と報告がより多い). この項目は, 定義を使わないモデルの場合と, ML-Found のチェックポイントを読む場合のためにある

**学習するパラメータだけのチェックポイント** (`trainer.checkpoint.trainable_only`. 既定 `false`): `true` では, `last.pt` と `best.pt` (重みだけの `best.pt` も含む) を保存するときに, 学習しない (`requires_grad` が偽の) パラメータを省く. 対象は, モデル, ベストモデル, EMA の重み. 省いたパラメータの名前と形は `trainable_only` に残す. バッファ (BatchNorm の統計量など) は学習で変わるので省かない. 凍結した重みの分だけファイルが軽くなる. `final_model.pt` は, 読む側との約束を変えないため, 全ての重みがあるまま.

- 再開では, 省いた重みを今のモデルの値で補ってから読み込む. そのため学習のスクリプトは, 再開する場合も, 同じ凍結した重みがあるモデルを作る (同じ学習済みの重みを読み込むか, `init_weights` で読み込む)
- 次の場合はエラーになる: 省いた名前が今のモデルに無い場合, 形が違う場合, 省いた名前の他にも足りない重みがある場合. 凍結した重みの値が同じかどうかは確認しない
- 再開元では凍結していて, 今回は学習する (凍結を外した) 重みも, 今のモデルの値で補う. その名前 (10 個まで) を `train.log` に警告として書く
- 再開元が学習するパラメータだけのチェックポイントかどうかは, 再開元の `trainable_only` で判断する. そのため今回の設定に関わらず再開できる. `last_with_best: false` で再開元の `best.pt` からベストモデルの重みを戻す場合も, 同じように補う
- エポックの途中で止めた場合と `fit` を呼び直した場合に戻す重みは, メモリの上にある全ての重みなので, この設定の影響を受けない

### 他のリポジトリへの影響

- **出力の形**: 形式のバージョンは変えない. `config.yaml` と `diff.yaml` に次の項目が増える (項目を足すだけの変更): `trainer.accumulate_grad_batches`, `trainer.precision`, `trainer.init_weights`, `trainer.checkpoint.trainable_only`. `final_model.pt` は, bf16 でも, 学習するパラメータだけのチェックポイントでも, モデルの重みの型のまま全ての重みがある. `last.pt` と `best.pt` の中の形は, 他のリポジトリとの約束に含まない (FORMAT.md)
- **画面 (ML-Dashboard) の起動フォームと config の確認**:
    - 画面が欄を出す項目は, `trainer.precision` (文字列. 選べる値は `fp32` と `bf16`) と `trainer.accumulate_grad_batches` (1 以上の整数)
    - 値のエラーと組み合わせのエラーは `check_trainer_config` で, デバイスで bf16 を使えるかは `check_precision(cfg, device)` (デバイスは `get_device(cfg.experiment.device)`) で, 起動の前に分かる
    - 欄を出すのは, 画面の submodule の ML-Found がこの項目を知っているバージョンの場合だけにする. 知らないバージョンでは「default に無い項目」のエラーになる
    - `trainer.init_weights.path` を書いた config は, `check_init_weights(cfg, project_dir)` で確認する

## 20. 何の実験か, データ全体の評価, 見本

実験のディレクトリには, 次の 3 つを任意で書ける (形は [docs/FORMAT.md](FORMAT.md)). 書かなくても学習は変わらず, 書かなかった実験も同じように読める.

- **`task.yaml`** (何の実験か): 次の内容を書く.
    - 役割 (`role`. `predict`, `generate`, `rank`, `group`, `effect`)
    - 出力の形と意味 (`output`, `what`. 方策の出力の形は `action`)
    - 正解の種類と出どころ (`target.kind`, `target.origin`)
    - 作り方 (`method`. `scratch`, `finetune` など) と, 元にした実験や重み (`base`)
    - 学習に使ったデータセット (`dataset`)

  値の名前は ML-Quest と ML-EDA のものに合わせる. このファイルは, 指標が何を表すかを指標と一緒に読めるようにするためのもの. 例えば正解が今ある処理の出力 (`target.origin.type: process`) なら, 指標はその処理との一致度なので, モデルはその処理を超えられない. 環境の報酬で学習した方策 (`environment`) なら, 指標はシミュレータなどの環境での報酬なので, 実機での結果は別に確認する必要がある
- **`evaluations/<名前>.json`** (データ全体の評価): グループごとの表, 曲線, 比べる相手との差, ガードレール指標を, 名前と分割の付いた表として書く
- **`samples/`** (見本): 画像, 文, 音, 点群の見本を, エポックと名前ごとに書く. 一覧は `samples/index.json` に残す

`task.yaml` は, default の config に `task` を書くと `start_experiment` が書き出す.

- `task.dataset` に ML-EDA が書き出したデータセットを書くと, 役割, 正解の種類, 正解の出どころを埋める. 書けるのは, `dataset.yaml` (バージョン 2 か 3) か, そのディレクトリ. 相対パスはプロジェクトを基準にする
- 自分で書いた項目は, 埋めた値より優先する. `target.origin` は, 欄ごとではなく丸ごと置き換える. null と書いた項目は書かなかったものとして扱い, 埋めた値を残す
- 次のエラーは, 出力先を作る前に見つかる: 知らない項目, 選択肢に無い値, バージョンが 2 でも 3 でもない `dataset.yaml`, 1 以上の整数でない `task.dataset.format_version`
- ML-Found は ml_eda を使わずに `dataset.yaml` を読む. バージョン 1 (列の正解. 正解の出どころが無い) と, 知らないバージョンでは止まる. バージョン 1 のデータセット (画像の生成など) で学習する場合は, `role` と `target` を直接書き, `task.dataset` を辞書 (`path`, `name`, `format_version: 1`) で書く. この辞書は `dataset.yaml` を読まずにそのまま書き出す
- 辞書でない `task` と, `task.yaml` の項目 (`role`, `output`, `what`, `target`, `method`, `base`, `dataset`) を 1 つも持たない `task` は, プロジェクトが別の意味で使っている項目と見なし, 警告を出して使わない. `task.yaml` の項目と他の項目が混ざった `task` はエラーになる. `task` に自分の辞書を書いているプロジェクトは, 項目の名前を変える

```yaml
# configs/default/train.yaml
task:
  dataset: outputs/dataset          # 役割, 正解の種類と出どころを埋める
  output: shape
  what: 撮影ごとの物の表面の点群
  method: scratch
```

```yaml
# バージョン 1 のデータセット (画像の生成) で学ぶ場合
task:
  role: generate
  output: image
  target:
    kind: image
    origin: {type: self}
  method: scratch
  dataset:
    path: outputs/faces
    name: faces
    format_version: 1
```

スクリプトから書く場合は `write_task` を使う (後から書いた内容で置き換える). 微調整では, 元にした実験 (`base.experiment`) か重み (`base.weights`. Hugging Face のモデルの名前など) を書く.

強化学習の方策では, 次のように書く: 役割は `effect` (問題の設定 (ML-Quest) では効果の見積もりとして扱う), 出力の形は `action`, 正解の種類は `reward`, 正解の出どころは `environment` (環境の報酬).

```python
write_task(experiment, {
    "role": "effect",
    "output": "action",
    "what": "観測から押す向きを選ぶ方策",
    "target": {
        "kind": "reward",
        "origin": {"type": "environment", "name": "CartPole-v1"}
    },
    "method": "scratch"
})
```

クラスタリングのように正解を使わずに学ぶ実験では, 正解の出どころを書かないと既定の `unknown` (分からない) になり, 画面に「分からない」と出る. ユーザーは問題の設定で「正解は無い」と答えているので, 答えが通じていないように見える. このため, 正解の出どころに `none` (正解が無い) を書く.

```python
write_task(experiment, {
    "role": "group",
    "output": "cluster",
    "target": {"origin": {"type": "none"}},
    "method": "scratch"
})
```

```python
from ml_found import save_evaluation, save_sample, task_from_dataset, write_task

experiment = start_experiment(cfg, diff, PROJECT_DIR)
task = task_from_dataset("outputs/dataset", project_dir=PROJECT_DIR)
task.update({
    "what": "文ごとの感情",
    "method": "finetune",
    "base": {"weights": "bert-base-uncased"}
})
write_task(experiment, task)
```

評価は, 学習の後に `save_evaluation(experiment, 名前, 表, 分割)` で書く.

- 表には次のどれかを渡す: 行の辞書のリスト, 列の名前から値のリストへの辞書, 1 行分の辞書, pandas の DataFrame. DataFrame のインデックスは使わないので, 必要なら `reset_index()` で列にする
- 値は, 数, 文字列, 真偽値, None (テンソルと NumPy の数も可). nan と無限大は null として書く
- 次の引数を添えられる: `description` (何の評価か), `kind="curve"` と `x` (曲線の横軸の列), `baseline` (比べる相手の名前), `guard=True` (ガードレール指標の表), `epoch` (評価した重みのエポック), `better` (列ごとの指標の向き. 列の名前から `"lower"` か `"higher"` への辞書)
- 実験の代わりに実験のディレクトリのパスを渡すと, 終わった実験にも後から書ける

```python
save_evaluation(
    experiment, "per_group",
    {
        "group": ["a", "b"],
        "iou": [0.81, 0.64],
        "iou_baseline": [0.78, 0.70],
        "iou_diff": [0.03, -0.06]
    },
    "test", baseline="今の処理", guard=True, better={"iou": "higher"}
)
```

`better` (列ごとの指標の向き) の決まりは次の通り.

- 書かなくてもよい. 書かない列については, 画面が指標の名前から向きを推測するか, 向きを不明とする. 名前から向きが決まらない指標 (`neg_log_loss`, 独自の指標など) と, ガードレール指標の表では, 書くことを推奨する (守れたかどうかを画面が断定できるように)
- 表に無い列と, `lower` でも `higher` でもない値はエラー. グループの列や曲線の横軸の列にも書けるが, 指標でない列には書かなくてよい. DictConfig などの Mapping も受け付け, NumPy の文字列などは `str` にそろえる
- 比べる相手との表の形では, `<指標>`, `<指標>_baseline`, `<指標>_diff` は同じ向きがある. そのため, どれか 1 つに書けば, JSON には同じ指標の列全てに広げて書く (上の例では `iou_baseline` と `iou_diff` も `higher`)
    - 広げるときは, 名前の末尾を 1 段ずつ外し, 広げた列からさらに広げて, 変化が無くなるまで続ける. 例えば `acc_baseline_diff` に書くと `acc_baseline` に届き, そこから `acc` と `acc_diff` にも届く. 書き出した JSON の `better` は, それ以上広げる所の無い形になる
    - 広げるのは末尾を外す向きだけ. そのため `<指標>` に書いても `<指標>_baseline_diff` には届かない (`acc` に書くと, 届くのは `acc_baseline` と `acc_diff` まで). `acc_baseline_diff` にも向きが必要なら, そこにも書く
- 1 つの列に違う向きが届く書き方はエラー (例えば `acc` と `acc_baseline_diff` に違う向きを書くと, `acc_baseline` に 2 つの向きが届く)
- `_diff` や `_baseline` で終わる本物の指標の名前 (`score_diff` という独自の指標など) も, 末尾を外した名前の指標の仲間と見なす. 仲間と違う向きにする場合は, その表で列の名前を変える
- `load_evaluations` は, 各評価の `better` を辞書で返す. 書かなかった評価と, `better` が無い以前の形式のファイルでは空の辞書を返す. 表に無い列の欄と, 知らない値の欄は除く. 欠けている同じ指標の列には, 書くときと同じく広げる. 違う向きが届く列は埋めない

比べる相手との表は, 上の例のように 1 行を 1 つのグループにし, 指標ごとに次の 3 列を並べる形を推奨する (画面が差の列を見分けられる): `<指標>` (この実験), `<指標>_baseline` (比べる相手), `<指標>_diff` (この実験 - 比べる相手). 相手が 2 つ以上ある場合などは, 1 行を (グループ, 答えた側) の組にし, 答えた側を `answer` の列 (`model` か相手の名前) に書く形も使える (docs/FORMAT.md の「evaluations」).

評価と見本の名前に使えるのは, 英数字と `_`, `.`, `@`, `-` だけで, 先頭に `.` は使えない. 見本では, `index.json` と, `samples/` の直下のファイルと同じ名前も使えない.

見本は `save_sample(experiment, 名前, 値, epoch=...)` で書く.

- 値の種類ごとの書き方:
    - 文字列は文 (`.txt`) として書く
    - `pathlib.Path` はファイルをそのままコピーする (種類は拡張子から決める)
    - 配列とテンソルは `kind` を渡す
- `kind` ごとの形と値:
    - `image`: 形は (高さ, 幅), (高さ, 幅, チャンネル), (チャンネル, 高さ, 幅) のどれか. 値は, 小数なら 0 から 1, 整数なら 0 から 255 (PNG で書く)
    - `audio`: 形は (サンプル数,) か (チャンネル, サンプル数) で, 値は -1 から 1. `sample_rate` も渡す (16 bit の WAV で書く. チャンネルは 8 まで). (サンプル数, チャンネル) の配列は `.T` で入れ替える
    - `point_cloud`: 形は (点の数, 3) で, nan を含まない座標 (PLY で書く)
    - `mask`: 形は (高さ, 幅) で, 値は領域の番号 (0 から 255 の整数か真偽値). 決まった色の表 (PASCAL VOC と同じ. 0 は黒) で色分けした PNG を書く. 番号ごとの名前と色の表は, 一覧の `classes` に残す. 名前は `classes` に, 名前のリストか番号から名前への辞書で渡す. 小数の配列は確率を渡した間違いと見なしてエラーにする (argmax で番号にしてから渡す)
- 画像と音の nan と無限大はエラーになる. 整数の音もエラーになる (型の最大値で割って小数にしてから渡す)
- 学習の途中では, `on_epoch_end` の中で `epoch=self.epoch` を渡す (`samples/<名前>/epoch_0005.png` に保存される). 学習の後はエポックを省く (`samples/<名前>/final.png`). 同じエポックと名前で書き直すと置き換える
- `split` と `caption` (どちらも文字列) も添えられる. 値の決まり (点群の座標の単位, 正規化で足した量など) は, `caption` の文ではなく `convention` (JSON にできる辞書) に書く (画面が元の座標に戻せるように)
- 点群の `shift` は, ML-EDA の書き出しの `shift` と同じ向き (正規化した座標 = 元の座標 + shift) なので, ML-EDA の値をそのまま使える. `scale` は, 正規化で `shift` を足した後に割った大きさ
- 同じプロセスの複数のスレッドからは同時に書ける. 複数のプロセス (DDP のランクなど) から書く場合は, ランク 0 だけが書く
- 以前からプロジェクトが `samples/` の直下に置いていた番号付きの画像 (`samples/epoch_010.png`) もそのまま使える. `load_samples` もこれを見本として返す (`legacy: true`)

```python
save_sample(experiment, "seg", pred_mask, kind="mask",
            classes=["背景", "物", "縁"], caption="予測")
save_sample(experiment, "cloud", points, kind="point_cloud",
            convention={"units": "m", "shift": [0.1, 0.0, 0.5], "scale": 1.0})
```

`original_coordinates(点群, 項目["convention"])` は, `load_samples` が返した点群の見本の座標を, 元の座標 (`値 × scale - shift`) に戻す (画面が符号を取り違えないため). `samples/index.json` は形式のバージョン (`format_version`. 今は 2) がある. バージョンの無い一覧 (バージョン 1. `shift` の向きが逆) は, `load_samples` が今の意味に直して返す. 新しいバージョンの一覧の見本は, `convention` を null にし, `newer_version: true` を付けて返す (docs/FORMAT.md の「samples」).

読む側は, `load_task`, `load_evaluations`, `load_samples` で読める (無い場合は `None` か空のリストを返す).

- `load_evaluations` は, 次のファイルを読まずに飛ばす: シンボリックリンク, 通常のファイルでないもの (FIFO など), 20 MiB (公開の定数 `MAX_EVALUATION_BYTES`. 画面も同じ上限を使う) を超えるファイル. `evaluations/` 自体がリンクの実験は, 評価が無いものとする. 実験のディレクトリの外を読まず, 処理が止まらないようにするため
- 読み方は次の通り. 開く前に, リンクを辿らずにファイルを調べる. 開くときもリンクを辿らず (`O_NOFOLLOW`), 待たずに (`O_NONBLOCK`) 開く. 開いたものが, 調べたものと同じ通常のファイルかを確認する. 読むのは上限の 1 バイト先まで
- `dir_fd` を使える環境では, `evaluations/` をリンクを辿らずに開き, そのファイル記述子を基準にファイルを調べて開く (確認した後に `evaluations/` を入れ替えられても, 外を読まないため). 実験のディレクトリより上の階層の入れ替えは確認しない
- `load_task` (1 MiB まで) と, `load_samples` と `save_sample` が読む `samples/index.json` (20 MiB まで) も, 同じ読み方で読む. 読まなかった `task.yaml` は無いものとして `None` を返す. 読まなかった一覧は読めない一覧として扱う (`load_samples` は直下の画像だけを返し, `save_sample` はエラーで止まる)
- `samples/` 自体がリンクの場合, ML-Found は見本を読み書きしない. `load_samples` は一覧も直下の画像も読まずに空のリストを返し, `save_sample` は外にディレクトリを作る前に止まる
- 実験の名前 (`name.yaml`) は `read_experiment_name(run_dir)` で読む (64 KiB まで. 読み方は `load_task` と同じ). 無いファイル, 壊れたファイル, 新しいバージョンのファイルは名前が無いものとして `None` を返す (画面を止めないため). `write_experiment_name(run_dir, title)` は一時ファイルに書いてから置き換えて, `title` が `None` か空白だけならファイルを消す. 名前は 200 文字までで, 200 文字を超える `title` は読むときも名前が無いものとする
- `describe_origin(task["target"]["origin"])` は, 指標が何との一致度かを説明する文を返す (画面が指標の横に出すため)
- 新しいバージョンの ML-Found が書いた `task.yaml` は, `load_task` が正解の出どころを不明 (`unknown`) に置き換え, `newer_version: true` を付けて返す. 意味が変わったかもしれない欄をもとに「処理を超えられない」と断定しないため. バージョンが整数でない `task.yaml` はエラーになる

## 21. 強化学習

Gymnasium の形式の環境とやり取りして, 行動を選ぶ方策を学習できる. Gymnasium の形式とは, `reset(seed=...)` が `(観測, info)` を返し, `step(行動)` が `(観測, 報酬, 終了, 打ち切り, info)` を返すもの. 強化学習のための別の仕組みは作らない. 環境とのやり取りを「バッチを返す loader」として実装し, `Trainer` の step とエポックの決まりに乗せる. 使うには追加の依存 `rl` (Gymnasium) を入れる (上の「追加の依存」). 例は次の 2 つ.

- `examples/cartpole/`: CartPole の方策を REINFORCE で学習し, 安全上の制約と一緒に書き出す
- `examples/pendulum/`: Pendulum の連続値の行動の方策を `ActorCriticStep` で学習する. トルクの範囲と, 角速度による停止条件を安全上の制約として一緒に書き出し, `evaluate_policy` で確認する

```python
from ml_found import Trainer, load_project_config, start_experiment
from ml_found.rl import (
    EvaluationLoader, Exploration, ReinforceStep, RolloutLoader, make_env
)

# 学習用と評価用の環境は別に作る (Gymnasium が無ければ入れ方を示して止まる)
train_env = make_env("CartPole-v1")
valid_env = make_env("CartPole-v1")
model = PolicyNet(...)  # 観測から行動ごとのスコアを返すモデル

# 1 エポックは 20 エピソード (5 エピソードで 1 回更新), 評価は別の種の 10 エピソード
train_loader = RolloutLoader(
    train_env, model, episodes=20, batch_episodes=5, gamma=0.99,
    exploration=Exploration(temperature=1.0, epsilon=0.0), seed=42
)
valid_loader = EvaluationLoader(valid_env, model, episodes=10, seed=10000)
trainer = Trainer(model, experiment, ReinforceStep(entropy_coef=0.01))
history = trainer.fit(train_loader, valid_loader)
```

連続値の行動 (Box) の方策のモデルは, 観測から行動の平均を返し, 対数の標準偏差 `log_std` がある (下の「連続値の行動」).

```python
import torch
from torch import nn


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        # 親クラスのコンストラクタを呼び出す
        super(GaussianPolicy, self).__init__()

        # 平均の線形層と, 観測によらない対数の標準偏差
        self.mean = nn.Linear(obs_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 行動の平均
        mean = self.mean(x)

        return mean
```

- **経験の記録**: `ExperienceBuffer` が, 1 ステップごとに次の値を貯める: 観測, 行動, 報酬, 実際にその行動を選んだ確率 (連続値の行動では確率密度. 対数で持つ), 安全上の違反. エピソードを終えるときに, 割引した報酬の和を計算する. `to_batch()` は, 次の値をテンソルの辞書にまとめる
    - 1 ステップごとの値: `observations`, `actions`, `rewards`, `returns` (割引した報酬の和), `behavior_log_probs`, `behavior_probs`
    - エピソードごとの値: `episode_rewards`, `episode_lengths`, `episode_violations`, `episode_terminated` (環境の終了なら 1, 打ち切りなら 0), `final_observations`, `episode_success` (環境が成功を知らせた場合)
    - 割引率 `gamma` (0 次元)
    - `final_observations` は, 最後のステップの後の観測. 打ち切りで `end_episode(terminated=False)` に `final_observation` を渡さない場合はエラーになる (行動の前の観測で価値を推定しないため). 終了で渡さない場合は, 最後のステップの観測を入れ, 価値は 0 にする
    - 自分で loader を書く場合に必要な値: `ReinforceStep` に渡すなら, `observations`, `actions`, `returns`, `behavior_probs` (連続値の行動では `behavior_log_probs`) と, エピソードごとの 3 つの集計. `ActorCriticStep` に渡すなら, さらに `rewards`, `episode_terminated`, `final_observations`, `gamma`
- **エポック**: `RolloutLoader` は今の方策でエピソードを集め, `batch_episodes` ごとに 1 つのバッチを返す. バッチごとに 1 回更新するので, 次のバッチは更新した方策で集める
    - エポックの長さは, `episodes` (エピソードの数) か `steps` (ステップ数. 達したエピソードの終わりまで) のどちらかで決める
    - 環境の乱数のシードは, 最初の `reset` にだけ渡す. その後は環境の乱数を続けて使う
    - `max_episode_steps` で, 1 エピソードのステップ数を打ち切れる
    - 環境の打ち切り (TimeLimit など) と `max_episode_steps` で打ち切ったエピソードも, 終わったもの (最後のステップの後の報酬を 0) として報酬の和を計算する (モンテカルロ法の REINFORCE. 打ち切りの後の価値を足すのは, 下の `ActorCriticStep`)
- **探索**: `Exploration(temperature, epsilon)` は, 方策の分布を温度で平らにし, `epsilon` の割合で一様に行動を選ぶ. 実際に選んだ確率を記録し, `ReinforceStep` は方策の確率との比 (1 で打ち切る) で重みを補正する. 比に使う方策の確率は, 行動を選んだときと同じ推論モードで計算する. そのため Dropout があっても, 既定の温度 1, `epsilon` 0 では更新の前の比は 1 になる (loss の勾配は学習モードで計算する). 学習の途中で探索の設定を変える場合は, `add_callback` で登録した関数で `train_loader.exploration` を差し替える
- **評価**: `EvaluationLoader` は, 学習とは別の環境で, 毎回 `seed`, `seed + 1`, ... のシードでエピソードを始め, 最もスコアの高い行動で動かす (エポックの間で結果を比べられる). 全てのエピソードを 1 つのバッチにする. `record_trajectory=True` にすると, 1 ステップごとの軌跡も記録する (下の「評価の軌跡の表」)
- **指標**: エピソードごとに次の値を求め, エピソードの数で重み付けして平均する: 報酬の和 (`reward`), ステップ数 (`length`), 安全上の違反の数 (`violations`). 違反の数は, 環境が `info` の `safety_key` (既定 `cost`) に 0 より大きい値を入れたステップの数. `success_key` (`is_success` など) を指定すると, 最後のステップの値から成功の割合 (`success`) も記録する. 学習と検証では, 方策の loss (`loss`) とエントロピー (`entropy`) も記録する
- **loss**: `ReinforceStep` は, バッチの平均をベースラインにした REINFORCE. 学習の `loss` は方策勾配の loss で, 検証の `loss` は評価での報酬の和の平均の符号を反転した値. 2 つは意味が違うので, 監視する指標は `trainer.monitor: valid/reward` と `trainer.mode: max` にする. 検証では, 評価で通った観測ごとの方策のエントロピーの平均 (`valid/entropy`) も記録する
- **報酬が上限で並ぶ場合**: CartPole のように報酬の和に上限がある環境では, 評価の報酬が上限に達すると, 後のエポックは全て同じ値になる. するとベストモデルは, 最初に上限に達したエポックのままになる
    - `valid/loss` と `valid/length` は `valid/reward` と一緒に動くので, `trainer.monitor_tiebreak` に指定しても差が付かない. 報酬とは別に動く指標を指定する
    - 推奨は `trainer.monitor_tiebreak: train/reward` と `trainer.monitor_tiebreak_mode: max`. 探索を含む学習のエピソードでも高い報酬を得る方策を選ぶ (学習の環境の乱数で値は揺れる)
    - 迷いの少ない方策を選ぶなら, `valid/entropy` と `min` にする. 安全上の違反が起きる環境では, `valid/violations` と `min` も使える (違反が 0 で並ぶ場合は差が付かない)
- **行動空間**: 行動を番号で選ぶ環境 (Discrete. 番号は 0 から) と, 連続値の行動の環境 (Box) に対応する. 他の空間 (MultiBinary など) はエラーになる
- **連続値の行動**: 方策は正規分布にする
    - モデルは, 観測から行動の平均 (要素の数は行動空間の要素の数) を返し, 観測によらない対数の標準偏差 `log_std` (要素ごとか 1 つの `nn.Parameter`) がある. `log_std` が無ければ, `RolloutLoader` と step がエラーになる
    - 標準偏差は, `log_std` の値を -20 以上 2 以下に制限してから計算する. 発散して標準偏差が 0 か無限大になり, loss が inf や nan になるのを避けるため
    - 範囲の外に出た `log_std` も, 勾配は 0 にならない (値だけを制限し, 勾配はそのまま通す). そのため更新で範囲の中に戻れる. ただし範囲の外で, さらに外へ向かう勾配 (標準偏差を広げるか狭める向き) が続くと, `log_std` の元の値は動き続ける (使う値は範囲の端のまま). 範囲の中に戻るまでの更新の回数は, 外に出た量が大きいほど増える. 無限大になった `log_std` は, 使う値を範囲の端にし, 勾配を 0 にする (戻せないので, モデルを作り直す)
    - 形が () の Box には対応しない (形を (1,) にする)
    - 学習では, 平均と標準偏差 (`Exploration` の温度を掛ける) の正規分布から行動を選ぶ. 評価 (`EvaluationLoader`) では平均を選ぶ. `epsilon` は番号で選ぶ行動にだけ使え, 連続値の行動ではエラーにする
    - バッチの `actions` は (ステップ数, 要素の数) の float32. 選んだ確率密度の対数を `behavior_log_probs` に入れる. `behavior_probs` は確率密度で, 小さい値は 0 にアンダーフローするので, 連続値の行動では使わない. `ReinforceStep` は, 要素ごとの対数の確率密度の和で方策勾配を計算し, 比は対数の差から計算する
- **行動の範囲**: 環境には, 選んだ行動を行動空間の範囲で clip して渡す. 経験には, 選んだ確率密度と合わせるため, clip する前の値を記録する
    - 書き出した方策 (下の「方策の書き出しと安全上の制約」) は, 平均を行動とする (`head` は `deterministic`). 行動は, 安全上の制約の `action_low` と `action_high` (行動空間の範囲と比べて狭い方) で clip する
    - 学習での clip は行動空間の範囲だけ. そのため, 安全上の制約で行動空間より狭くした範囲は, 学習の間は効かない. 狭い範囲の中で学習させる場合は, 環境の行動空間をその範囲にする (Gymnasium の `RescaleAction` など)
- 行動を選ぶときは, モデルを一時的に推論モードにする. 1 件の観測での BatchNorm と, Dropout によって, 確率がずれるのを避けるため
- `RolloutLoader` は学習にだけ使う. `trainer.eval_train: true` では, 再評価で学習の環境の乱数が進み結果が変わるので, エラーにする (評価には `EvaluationLoader` を使う)
- 再開 (`resume_from`) した場合と, エポックの途中で止めた場合の戻し方は, 下の「再開」に書く
- `eval_model` を上書きした場合は, `EvaluationLoader` に渡すモデルもそのモデルにする (loader は渡されたモデルで行動を選ぶ)

### 再開

`resume_from` で再開した学習では, 環境の乱数と状態も戻るので, 中断せずに学習した場合と一致する. `RolloutLoader` と `EvaluationLoader` の状態は `last.pt` に保存される (「学習の再開」).

- **エピソードの途中では保存しない**: `RolloutLoader` は, エピソードを途中で止めずにエポックを区切る. チェックポイントは, エポックの終わりにだけ書く. そのため保存するときの環境は必ずエピソードの間 (次は `reset`) にあり, 環境の中の物理の状態 (CartPole の `state` など) は保存しない. エポックの途中で止めた場合は, 前のエポックの終わり (か学習を始めた時点) の状態に戻し, 次の `reset` から続ける
- **環境の乱数**: Gymnasium の環境は, `reset` のときに環境の乱数 (`np_random`) から初期状態を決める. そのため乱数を戻せば, 続きのエピソードが中断しない場合と同じになる. `RolloutLoader` は, `env.unwrapped.np_random` の状態 (`bit_generator.state`) を保存して戻す (対応するのは NumPy の MT19937, PCG64, PCG64DXSM, Philox, SFC64). 最初の `reset` の前は保存しない. 自作の Wrapper は, `unwrapped` で中の環境を返すようにする. 返さないと乱数が見つからず, `state_dict` も無ければ, 戻すときに警告が出る
- **loader の中の状態**: 次の 2 つを戻す
    - 最初の `reset` にだけシードを渡すためのフラグ. 戻さないと, 再開した loader が最初の `reset` でシードを渡し直し, 同じエピソードを繰り返す
    - 探索の設定 (`exploration`). 登録した関数で差し替えた値も引き継ぐため, 再開元の値で続ける (今の設定と違う場合は警告を出す)
    - 行動を選ぶ乱数は torch の全体の乱数なので, `Trainer` が戻す
- **エピソードを越えて続く状態**: `reset` で初期化されない状態は, 環境の層 (外側の Wrapper から `.env` で辿った各層と `unwrapped`) ごとに保存して戻す. 再開元の層との対応は, 層の深さ (外側が 0), クラスの名前, 種類で決める. 対応しない層 (違う Wrapper で包んだ場合など) は戻さずに警告する
    - Gymnasium の観測と報酬の正規化の統計量 (`NormalizeObservation` の `obs_rms`, `NormalizeReward` の `return_rms` と `discounted_reward`) は, 何もしなくても保存して戻す
    - 自作の環境と Wrapper には, `state_dict()` (状態を返す) と `load_state_dict(state)` (状態を戻す) を持たせる. 両方がある層では, 正規化の統計量より優先してこの 2 つを使う. Gymnasium には状態の取り出しと戻しの決まりが無く, MuJoCo の環境の `set_state(qpos, qvel)` と名前がぶつかるので, PyTorch と同じ名前にしている
    - `state_dict` の値は, `register_rng` の状態と同じ型だけで作る (テンソル, 数値, 文字列, `None`, NumPy の配列と, これらを要素とするリスト, タプル, 辞書. 辞書のキーは文字列か整数). それ以外の型は, 保存のときにエラーになる
    - `RecordEpisodeStatistics` のエピソードの統計 (`info` の `episode` と数) は戻せないので, 再開時に警告する (学習には使わない)
    - **制限**: `state_dict` が無い自作の環境と Wrapper では, エピソードを越えて続く状態は戻らない. 外から見つけられないので, 警告も出ない. その場合, 再開した学習は中断しない場合と一致しない. 普通の Gymnasium の環境 (CartPole, Pendulum など) は, 乱数を戻すだけで一致する
- **評価の環境**: `EvaluationLoader` は, エピソードごとに決まったシード (`seed`, `seed + 1`, ...) で `reset` するので, 環境の乱数は保存しない. 保存して戻すのは, 環境の層の状態 (上の正規化の統計量と `state_dict` の値) だけ

次は, エピソードを越えて続く状態がある自作の環境の例 (エピソードの数を数え, 観測に出す). `state_dict` と `load_state_dict` があるので, 再開した学習は中断しない場合と一致する (同じ形の環境 `CarryEnv` を使い, `tests/test_rl_resume.py` で確認している).

```python
class CountingEnv:
    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.episodes += 1
        obs = np.array([self.episodes % 10], dtype=np.float32)
        return obs, {}

    def state_dict(self) -> dict:
        return {"episodes": self.episodes}

    def load_state_dict(self, state: dict) -> None:
        self.episodes = int(state["episodes"])
```

### 価値関数を使う方法 (ActorCriticStep)

`ActorCriticStep(value_coef=0.5, entropy_coef=0.0, gae_lambda=0.95, normalize=True)` は, 状態価値関数でアドバンテージを推定する Actor-Critic. 集めた経験で 1 回だけ更新する形で, アドバンテージは GAE で計算する. 番号で選ぶ行動と連続値の行動のどちらにも使える. PPO のように同じ経験で何度も更新する方法も, loader と step を自分で書けば今の仕組みで動かせる (名前付きの複数の Optimizer も使える).

```python
import torch
from torch import nn

from ml_found.rl import ActorCriticStep


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        # 親クラスのコンストラクタを呼び出す
        super(ActorCritic, self).__init__()

        # 方策 (平均と log_std) と価値の関数
        self.mean = nn.Linear(obs_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Linear(obs_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 行動の平均 (書き出した方策もこの出力だけを使う)
        mean = self.mean(x)

        return mean

    def value(self, x: torch.Tensor) -> torch.Tensor:
        # 状態の価値
        values = self.critic(x)

        return values


model = ActorCritic(obs_dim, action_dim)
train_loader = RolloutLoader(train_env, model, episodes=10, gamma=0.95)
valid_loader = EvaluationLoader(valid_env, model, episodes=5)
step = ActorCriticStep(value_coef=0.5, gae_lambda=0.95)
trainer = Trainer(model, experiment, step)
history = trainer.fit(train_loader, valid_loader)
```

- **モデルの決まり**: モデルは, 方策の出力 (`forward`. 番号で選ぶ行動ならスコア, 連続値の行動なら平均) に加えて, 観測から状態価値を返す `value(観測)` がある (形は (バッチ,) か (バッチ, 1). 無ければエラー). 方策と価値関数を 1 つのモデルにまとめ, 1 つの Optimizer で学習する. 勾配を流す価値は学習モードで計算する. アドバンテージと目標値に使う価値は, 行動を選んだときと同じ推論モードで, 勾配なしに計算する (BatchNorm の統計量を進めず, Dropout のノイズを入れないため)
- **アドバンテージ**: エピソードの後ろから, 1 ステップの TD 誤差 (`報酬 + gamma × 次の状態の価値 - 状態の価値`) を `gamma × gae_lambda` の重みで足し合わせて計算する (`gae_lambda` が 0 なら 1 ステップの TD, 1 ならモンテカルロ法)
    - 最後のステップの後の価値は, 環境が終了したエピソードでは 0, 打ち切ったエピソード (TimeLimit と `max_episode_steps`) では最後のステップの後の観測の価値にする
    - `gamma` は `RolloutLoader` の値を, バッチの `gamma` から読む
    - 足し合わせの計算は, GPU で 1 ステップずつの小さな処理を並べないように, まとめて行う. 報酬と価値の勾配を切り, CPU の 64 ビットの配列にまとめる. バッチの全てのステップを後ろから 1 回で足し合わせ (エピソードの最後のステップで区切る), 報酬と同じデバイスと型のテンソルに戻す
- **loss と指標**: 学習の `loss` は, 方策勾配の loss + `value_coef ×` 価値関数の loss - `entropy_coef ×` エントロピー. 方策勾配の loss では, アドバンテージを `normalize` で標準化する. 価値関数の loss は, アドバンテージと価値の和を目標値にした平均 2 乗誤差. 検証は `ReinforceStep` と同じ
    - 記録する指標: `train/loss`, `train/value_loss`, `train/entropy`, `train/reward`, `train/length`, `train/violations`, `valid/loss` (評価での報酬の和の平均の符号を反転した値), `valid/entropy`, `valid/reward`, `valid/length`, `valid/violations` (`success_key` を指定した場合は `success` も)
    - 監視する指標は, `trainer.monitor: valid/reward` と `trainer.mode: max` にする
- **報酬のスケール**: 価値関数の loss は, 報酬のスケールの 2 乗に比例して大きくなる. 1 ステップの報酬が大きい環境 (Pendulum は -16 から 0) では, 次のどちらかをする
    - 学習の環境の報酬を縮める (Gymnasium の `TransformReward` など). 検証の環境は元の報酬のままにすると, `valid/reward` が元のスケールで記録される
    - `value_coef` と `trainer.grad_clip_norm` で, 価値関数の勾配の大きさを調整する

## 22. 方策の書き出しと安全上の制約

学習した方策は, 1 つのディレクトリ (方策パッケージ) に書き出す. 中身は, 重み, 観測空間と行動空間, 安全上の制約 (行動の範囲, 停止条件, 制約を外れたときの動作). 保存先は, 実験のディレクトリの `policy/` を推奨する (形とバージョンは [docs/FORMAT.md](FORMAT.md) の「policy/」).

```python
from ml_found.rl import export_policy, load_policy, make_guards

# 台車の位置と棒の角度が範囲を外れたら, 元の制御に戻す
guards = make_guards(
    env.observation_space, env.action_space,
    observation_low=[-2.4, None, -0.21, None],
    observation_high=[2.4, None, 0.21, None],
    fallback="handover"
)
# 組み立て直すための引数を metadata に (下の「組み立て直し」)
model_args = {"obs_dim": 4, "hidden_dim": 64, "n_actions": 2}
export_policy(
    experiment.run_dir / "policy", model, env.observation_space,
    env.action_space, guards,
    metadata={
        "env_id": "CartPole-v1", "algorithm": "REINFORCE",
        "model": {"class": "model.PolicyNet", "args": model_args}
    }
)

# 読み直して, 観測に安全上の制約を当てた行動を得る
policy = load_policy(experiment.run_dir / "policy", PolicyNet(**model_args))
result = policy.act(observation)
# {"action": 0, "status": "ok", "reasons": []}
```

- **行動の範囲**: 連続値の行動 (Box) は, `action_low` と `action_high` (行動空間の範囲と比べて狭い方) で clip する. 番号で選ぶ行動 (Discrete) は, `allowed_actions` の中で最もスコアの高い行動にする. どちらも `status` は `clipped` になる
- **停止条件**: 観測の要素ごとの範囲 (`observation_low`, `observation_high`. `None` は制限なし) で決める. 次の場合は, 制約を外れたときの動作をとる
    - 範囲の外の観測
    - 観測の形の違いと, 有限でない値
    - 数値にできない観測とモデルの出力 (float にできない大きな整数も含む)
    - モデルの出力の大きさの違いと, 有限でない値
    - モデルのエラー
- 範囲は, 有限の数か `None` (制限なし) で書く. nan は安全上の制約を知らないうちに無効にしてしまうので, 書き出しでも読み込みでもエラーにする. 安全上の制約, 空間, 制約を外れたときの動作に知らない項目 (`observation_hihg` のような書き間違い) がある場合もエラーにする
- 連続値の行動は float32 で返す. 0.1 のような範囲の端は, float32 に丸めると少し外に出る. そのため外に出た要素は, 範囲の内側で隣にある float32 の値に寄せる. float32 で無限大になる行動と観測 (1e39 など) は, 制約を外れたときの動作にする
- 書き出しでは `policy.pt` の sha256 を `policy.json` に書き, 読み込むときに確認する (違えばエラー)
- `policy.pt` はモデルの `state_dict` 全体なので, 連続値の行動の方策の `log_std` と, `ActorCriticStep` で学習した価値関数 (`value`) の重みも含む. `head` が読むのはモデルの `forward` の出力だけで, `log_std` と `value` は行動に使わない. 読む側は, 使わないキーがあってもよい (`load_policy` には同じ構成のモデルを渡すので, 全てのキーを読み込む)
- **制約を外れたときの動作** (`fallback`): 次の 3 つから選ぶ
    - `stop`: 行動を返さずに止める (`status` は `stop`)
    - `handover`: 行動を返さず, 元の制御に戻す (`status` は `handover`)
    - `action`: 決めておいた行動をとる (連続値の行動の既定は 0 の行動. `status` は `fallback`)
- `apply_guards(spec, observation, output)` は, モデルの出力に安全上の制約を当てるだけの純粋な関数. 推論の段階 (ML-Inference) は, この関数と `policy.json` を使って同じ制約を当てられる
- `load_policy` には, 書き出したときと同じ構成のモデルを渡す (重みは方策パッケージから読み, cpu で動かす). 方策パッケージに入るのはクラスの名前 (`model_class`) だけなので, 組み立て方は `metadata` に書く (下の「組み立て直し」)
- 返す方策は, 観測から行動と安全上の制約の結果を返すだけで, 環境や機械には触れない. 実機での実行はこのライブラリの範囲の外にある. 方策を使ってよいかどうかと, 安全上の制約の範囲は, 人が決める

**組み立て直し**: `model_class` は読み込んだモジュールでのクラスの名前 (スクリプトの隣の `model.py` なら `model.PolicyNet`) で, これだけではモデルを組み立てられない. そのため `metadata` に, `env_id`, `algorithm`, `model` を書くことを推奨する. `model` には, `class` とコンストラクタの引数 `args` を書くか, モデルの定義 (ML-ModelControl) のファイルを方策パッケージにコピーした場所 `spec` を書く (形は docs/FORMAT.md の「metadata の推奨の形」). 読む側は次のように作り直す.

```python
from ml_found.rl import load_policy, read_policy_spec

spec = read_policy_spec(policy_dir)
args = spec["metadata"]["model"]["args"]
policy = load_policy(policy_dir, PolicyNet(**args))
```

**安全上の制約を当てた評価**: `evaluate_policy(policy, env_or_id, episodes, seed)` は, 読み直した方策を, 安全上の制約を当てたまま環境で動かし, エピソードごとの結果を返す. `stop` と `handover` では行動を返さないので, そこでエピソードを終える (止めたか, 元の制御に戻したものとして扱う). `fallback` では, 決めておいた行動で続ける. 環境の名前を渡すと `make_env` で環境を作り (追加の依存 `rl` が必要), 終わったら閉じる. 環境そのものを渡した場合は閉じない. 返す行は, `save_evaluation` にそのまま渡せる.

```python
from ml_found import save_evaluation
from ml_found.rl import evaluate_policy

rows = evaluate_policy(policy, "CartPole-v1", episodes=10, seed=20000)
# [{"episode": 0, "seed": 20000, "reward": 500.0, "length": 500,
#   "end": "truncated", "ok": 500, "clipped": 0, "fallback": 0, "stop": 0,
#   "handover": 0}, ...]
save_evaluation(experiment, "guarded_episodes", rows, "simulator",
                description="安全上の制約を当てて動かしたエピソード", guard=True)
```

- 列は次の通り
    - `episode`: エピソードの番号 (0 から)
    - `seed`: エピソードの乱数のシード (`seed`, `seed + 1`, ...)
    - `reward`: 報酬の和
    - `length`: 環境を進めたステップ数
    - `end`: 終わった理由 (`terminated`, `truncated`, `max_steps`, `stop`, `handover`)
    - `ok`, `clipped`, `fallback`, `stop`, `handover`: 安全上の制約の結果ごとの回数. `act` を呼んだ回数で数え, 止めた判断も 1 回と数える
- `max_steps` で, 1 エピソードのステップ数を打ち切れる. `seed=None` では, 環境の乱数を続けて使う
- 推論の段階 (ML-Inference) と画面でも, 同じ数え方 (`stop` と `handover` でエピソードを終える) にする

### 評価の軌跡の表

評価で走らせた軌跡を, 1 ステップを 1 行とする表 (`trajectories/<名前>.csv`) と, その説明 (`trajectories/<名前>.json`) に書き出せる. 列は次の通り (形は [docs/FORMAT.md](FORMAT.md) の「trajectories」): エピソードの番号, ステップの番号, 観測, 行動, 報酬, 終了と打ち切りの区別, 乱数のシード. 安全上の制約を当てた評価では, 制約の結果と理由も入る. 記録した方策が確率を返した場合は, 行動を選んだ確率も入る. ML-EDA がこの表を読み, ML-Fathom が分析する. 既定では記録も書き出しもしない.

```python
from ml_found.rl import (
    EvaluationLoader, Trajectory, evaluate_policy, save_trajectory
)

# 学習中の検証の軌跡. ベストモデルを更新した評価の軌跡を書き出す
valid_loader = EvaluationLoader(
    valid_env, model, episodes=10, seed=10000, record_trajectory=True
)


def keep_best(info: dict) -> None:
    if info["improved"]:
        save_trajectory(
            experiment, "valid_best", valid_loader.trajectory,
            epoch=info["epoch"], description="ベストモデルの検証の軌跡"
        )


trainer.add_callback(keep_best)
history = trainer.fit(train_loader, valid_loader)

# 書き出した方策を安全上の制約付きで動かした軌跡 (制約の結果の列が付く)
trajectory = Trajectory()
rows = evaluate_policy(
    policy, "CartPole-v1", episodes=10, seed=20000, trajectory=trajectory
)
save_trajectory(experiment, "guarded", trajectory, epoch=best_epoch)
```

- **記録**: `EvaluationLoader(record_trajectory=True)` は, 評価のたびに新しい軌跡を作り, 終わった評価の軌跡を `trajectory` に置く (前の評価の軌跡は置き換える. 記録する前は `None`)
    - `trainer.valid_every_n_epochs` が 2 以上のとき, 検証しないエポックの `trajectory` は前の検証のまま
    - `evaluate_policy` には, 何も記録していない `Trajectory` を渡す. 1 回の評価に 1 つ使う (エピソードの番号が重ならないため)
    - 学習用の `RolloutLoader` は記録しない
- **行の中身**: 観測は, 行動を選ぶ前の観測. 行動は, 環境に渡した行動 (連続値の行動では, 行動空間の範囲で clip した値. `evaluate_policy` では, 安全上の制約を当てた行動)
    - `evaluate_policy` で制約が `stop` か `handover` にした判断は, 行動と報酬を空にした行として書く (その観測で止めたことが分かるように)
    - `max_episode_steps` と `max_steps` で打ち切ったステップは, 打ち切り (`truncated`) とする (`RolloutLoader` の扱いと同じ)
- **行動を選んだ確率**: `evaluate_policy` は, 方策の `act` が `action_prob` (実際にとった行動を選んだ確率. 0 より大きく 1 以下) を返したステップでだけ, 表の `action_prob` の列に書く. 確率で行動を選ぶ方策や ε-greedy の方策を自分で書いた場合が対象
    - 安全上の制約で変えた行動 (`clipped`, `fallback`) でも, `act` が返した確率をそのまま書く. そのため `act` は, 環境に渡す行動の確率を返すようにする
    - `load_policy` の方策と `EvaluationLoader` は, 最もスコアの高い行動を選ぶ. 確率は常に 1 で, 他の方策の推定には使えないので書かない
    - 自分で記録する場合は, `Trajectory.add(..., action_prob=確率)` で渡す. 範囲の外の確率と, 行動の無いステップ (止めた判断) の確率はエラーになる
- **上限**: `Trajectory(max_rows=100000)` (`EvaluationLoader` では `max_trajectory_rows`) は, 貯めるステップ数の上限
    - 記録の間も, 書き出す文字数 (ヘッダーを含む) を足し合わせ, 書き出しと同じ 64 MiB (`MAX_TRAJECTORY_BYTES`) を超えたら貯めるのを止める
    - どちらかの上限に達したエピソードとそれ以降のエピソードは, 途中までも残さずに捨てる (メモリを使い切らないため). `save_trajectory` も, 表が 64 MiB に収まるエピソードまでを書く
    - どちらの上限で切ったかに関わらず, 入らなかったエピソードの数を説明の `dropped_episodes` に, 全てが入ったかを `complete` に書く
    - 観測と行動の要素の数は, それぞれ 256 まで (画像のような観測は表にしない). これを超える空間と, Discrete と Box 以外の空間 (Dict, Tuple など) は, `EvaluationLoader` の作成時と `evaluate_policy` の開始時にエラーになる. 空間から分からない値は, 記録の最初のステップでエラーになる
- **書き出し**: `save_trajectory(実験, 名前, 軌跡, epoch=None, description=None)`. 名前の決まりは評価の名前と同じで, 同じ名前で書き直すと置き換える. 説明, 表の順に置き換え, 失敗した場合は元の表と説明を残す. 書き出すのは評価の後だけ. 学習中の軌跡の記録は `last.pt` に入らない (再開で戻さない)
- 形式を CSV にしたのは, 追加の依存 (pyarrow など) なしに書けて, ML-Dashboard と人がそのまま読めるため. 利用者の Parquet の表も, 同じ列の決まりで読む (FORMAT.md の「利用者の表」)

### 記録した軌跡からの方策の価値の推定

記録した軌跡 (確率の列 `action_prob` の付いた表) から, 別の方策 (推定する対象の方策) がエピソードで得る割引報酬の和の期待値を推定する. 環境で動かさずに, 重点サンプリングで推定する.

```python
from ml_found.rl import estimate_policy_value


def target_prob(observation, action) -> float:
    # 見積もる方策がその観測でその行動を選ぶ確率
    return float(new_policy_probs(observation)[action])


result = estimate_policy_value(
    experiment.run_dir / "trajectories" / "explore.csv", target_prob, gamma=1.0
)
print(result["value"], result["effective_sample_size"], result["notes"])
```

- **入力**: `save_trajectory` が書いた表 (CSV) のパスか, メモリ上の `Trajectory` (記録を終えたエピソードだけを使う)
    - 隣に説明 (`<名前>.json`) があれば, 型と観測の形はそこから読む. 無ければ, 列の名前と値から決める
    - 表は ML-Found の中の小さな読み込み処理で読む (ML-Found は ML-EDA に依存しないため). 読むのは通常のファイルだけで, リンクを辿らずに 64 MiB まで読む
    - `target_prob(観測, 行動)` に渡す値: 値が 1 つの列 (`obs`, `action`) は数値 (Discrete の空間では整数), 番号付きの複数の列は配列 (観測は説明にある空間の形)
- **推定**: エピソードの重み `w` (ステップごとの `target_prob` / `action_prob` の積) と, 割引報酬の和 `G` を使う
    - 主な値 `value` は, 重み付き重点サンプリング (`w * G` の和 / `w` の和) で求める. 普通の重点サンプリングよりバイアスはあるが, 値が報酬の和の範囲に収まり, 分散が小さい. また, 記録の方策と同じ方策を推定すると, 記録した報酬の平均にそのまま一致する
    - 比較のために, 普通の重点サンプリング (`ordinary`. `w * G` の平均. バイアスが無い) と, ステップごとの重点サンプリング (`per_decision`. 各ステップの報酬に, そのステップまでの比の積を掛ける) も返す
    - `behavior_value` は, 記録した方策の報酬の和の平均
- **重みの計算**: 比の積は対数の和で求め, 最大の重みの対数を引いてから元に戻す (長いエピソードでオーバーフローしないため). 推定する方策の確率が 0 のステップより後の重みは 0 のまま (無限大と 0 の積で nan にならないようにする). 普通の重点サンプリングとステップごとの重点サンプリングは, 元に戻した値が有限にならない場合は `None` にし, `notes` で知らせる (重み付きの推定は, 最大の値を引いたままで値が決まる). 重みの和が有限にならない場合は止まる
- **重みのばらつきの目安**: 次の値を返す
    - 有効サンプルサイズ `effective_sample_size` (`w` の和の 2 乗 / `w` の 2 乗の和)
    - 最大の重みが占める割合 `max_weight_share`
    - 推定する方策の確率が 0 の行動を含み, 重みが 0 になったエピソードの数 `zero_weight_episodes`
    - 最大の重みと比べて非常に小さく, 0 として計算したエピソードの数 `underflow_episodes`
    - 有効サンプルサイズがエピソードの数の 1 割より少なければ, `low_ess` を `true` にして `notes` で知らせる (画面が文を読まずに判断できるように). 全ての重みが 0 で `value` が決まらない場合は `false`
- **止まる場合**: 次の場合はエラーで止まる
    - 確率の列が無い表 (最もスコアの高い行動を選んだ評価など)
    - 値の数がヘッダーと違う行
    - 行動があるのに, 確率か報酬が無い行
    - nan か無限大の報酬
    - 範囲の外の確率 (表では 0 より大きく 1 以下, `target_prob` では 0 以上 1 以下)
    - 計算できないほど大きな重み
- **知らせる場合** (`notes`): 次の場合は `notes` で知らせる
    - 推定する方策の確率が 0 の行動を, 記録の方策がとったステップ (そのエピソードの重みは 0. 全ての重みが 0 なら `value` は `None`)
    - 0 として計算した小さな重み
    - 安全上の制約で止めた判断の行 (行動と報酬が無いので飛ばし, そこでエピソードが終わったものとする)
    - 終わりの目印が無いエピソード
    - 説明の `complete` が `false` の表
- 記録の方策が選ばない (確率 0 の) 行動を, 推定する方策が選ぶ場合は, 表から見分けられないので推定が偏る. 記録の方策には, 推定する方策が選ぶ行動を全て正の確率で選ぶもの (ε-greedy など) を使う
- 使えるのは, 番号で選ぶ行動 (Discrete) の確率. 連続値の行動の確率密度は扱わない

## 23. config の項目

ML-Found が使う項目と既定値.

| 項目 | 既定値 | 説明 |
| --- | --- | --- |
| `model.spec` | (無し) | モデルの定義 (ML-ModelControl の定義の YAML) の場所. 相対パスはプロジェクトのディレクトリを基準にする. 指定があれば, `start_experiment` が実験のディレクトリに `model_spec.yaml` としてコピーする (「モデルの定義のコピー」). `model` の他の項目はプロジェクトが使う |
| `requires` | (無し) | 学習に必要な機能の名前のリスト (「追加の依存」). `start_experiment` が出力先を作る前に確認する. experiment で変える場合は default にも書く |
| `experiment.name` | `experiment` | 実験の名前. 出力先のディレクトリ名になる |
| `experiment.output_dir` | `outputs` | 出力先. 相対パスはプロジェクトのディレクトリを基準にする |
| `experiment.seed` | `42` | 乱数シード |
| `experiment.deterministic` | `true` | 速度より再現性を優先して cuDNN を設定するかどうか |
| `experiment.device` | `auto` | デバイス. `auto` の場合は cuda, mps, cpu の順に選ぶ |
| `experiment.log_format` | (省略) | ログの書式 |
| `optimizer.name` | `Adam` | `torch.optim` のクラス名. `.` を含めると自作のクラスも読み込める |
| `optimizer.params` | `{lr: 0.001}` | Optimizer に渡す引数 |
| `scheduler.name` | `null` | `torch.optim.lr_scheduler` のクラス名. `null` の場合は使わない |
| `scheduler.params` | `{}` | Scheduler に渡す引数 |
| `scheduler.interval` | `epoch` | 学習率を更新する間隔. `epoch` か `step` |
| `scheduler.warmup_steps` | `null` | 学習の始めに学習率を線形に上げる回数 (`interval` の単位) |
| `scheduler.warmup_ratio` | `null` | warmup の回数を, 学習全体のステップ数に対する割合で書く (学習を始めるときに `warmup_steps` に換算する) |
| `scheduler.warmup_start_factor` | `0.01` | warmup の最初の学習率の倍率 |
| `optimizers` | `{}` | 名前付きの複数の Optimizer (「複数の Optimizer」). 名前ごとに `name` (既定 `Adam`), `params` (既定 `{lr: 0.001}`), `modules` (必須), `scheduler` (一番上の `scheduler` と同じ項目) を書く |
| `trainer.epochs` | `100` | エポック数 (同じ `Trainer` で `fit` を呼び直した場合は, 1 回の `fit` で追加するエポック数) |
| `trainer.monitor` | `null` | ベストモデルの判定に使う指標. `null` の場合は `valid/loss` を使い, 検証しない場合は `train/loss` を使う |
| `trainer.mode` | `min` | 指標は小さい方と大きい方のどちらが良いか |
| `trainer.monitor_tiebreak` | `null` | 監視する指標が同点のときに比べる指標 (例: `valid/loss`). 同点とは, 最良値と同じ値 (相対誤差 1e-6 以内) の場合か, 最良値より悪くないが改善が `min_delta` 未満の場合. `null` の場合, 同じ値は改善とみなさない |
| `trainer.monitor_tiebreak_mode` | `min` | 同点のときに比べる指標は, 小さい方と大きい方のどちらが良いか |
| `trainer.grad_clip_norm` | `null` | 勾配のノルムの上限. `null` の場合はクリッピングしない. 対象は Optimizer が更新するパラメータだけ (`optimizers` の場合は Optimizer ごと) |
| `trainer.log_grad_norm` | `false` | クリップ前の勾配のノルムを `train/grad_norm` (`optimizers` の場合は `train/grad_norm_<名前>`) として記録するかどうか |
| `trainer.restore_best` | `true` | 学習後にベストモデルの重みに戻すかどうか. `false` の場合は最後のエポックの重みが残る |
| `trainer.select_best` | `true` | 監視する指標でベストモデルを選ぶかどうか. GAN のように loss で良し悪しを決められない学習では `false` にする. このとき `best.pt` は作らず, `final_model.pt` に最後のエポックの重みを残す. `false` は Early Stopping, `monitor_tiebreak` と一緒に使えない (監視する指標は, 発散の検出と ReduceLROnPlateau に使う). ベストモデルを選ぶ設定で保存した `last.pt` から `false` で再開すると, 再開元のベストモデルは使わない |
| `trainer.valid_grad` | `false` | 検証時にも勾配を計算するかどうか |
| `trainer.valid_seed` | `null` | 検証の前に乱数を固定するシード. 検証の後は, 学習の乱数の状態に戻す |
| `trainer.eval_train` | `false` | 学習の後に学習用データを推論モードで再評価し, `train_eval/` を付けて記録するかどうか |
| `trainer.valid_every_n_epochs` | `1` | 検証するエポックの間隔 (1 以上の整数). 検証するのは, エポックの番号が割り切れるエポックと, 予定の最後のエポックだけ (`eval_train` の再評価も同じ). そのエポックで, ベストモデル, Early Stopping, ReduceLROnPlateau を判定する (「検証の間隔」) |
| `trainer.manual_optimization` | `false` | ML-Found が逆伝播と更新を行わず, `step` の中で更新するかどうか |
| `trainer.accumulate_grad_batches` | `1` | 何バッチ分の勾配を貯めてから 1 回更新するか (1 以上の整数. 「大きな学習済みモデルの微調整」). 使えるのは, 勾配を使う 1 つの Optimizer を ML-Found が更新する場合だけ |
| `trainer.precision` | `fp32` | 計算の精度. `fp32` か `bf16`. `bf16` では, `step` を bfloat16 の自動混合精度で計算する (重みの型は変えない) |
| `trainer.resume_scheduler` | `checkpoint` | 再開時に Scheduler の引数が config と違う場合の扱い. 再開元の状態のまま使う (`checkpoint`) か, config の引数で作り直して同じステップ数まで進める (`config`) |
| `trainer.resume_from` | `null` | 再開するチェックポイントのパス. 相対パスはプロジェクトのディレクトリを基準にする |
| `trainer.progress_bar` | `true` | 進捗バーを表示するかどうか |
| `trainer.progress_bar_batches` | `false` | エポックの中のバッチ単位の進捗バーも表示するかどうか (1 エポックが長い場合に使う) |
| `trainer.early_stopping.use` | `false` | Early Stopping を使うかどうか |
| `trainer.early_stopping.patience` | `10` | 改善しないまま待つ回数. 判定するエポック (`valid_every_n_epochs` が 1 なら毎エポック) の回数で数える |
| `trainer.early_stopping.min_delta` | `0.0` | これより小さい変化は改善とみなさない |
| `trainer.checkpoint.save_best` | `true` | `best.pt` を保存するかどうか |
| `trainer.checkpoint.save_last` | `true` | `last.pt` を保存するかどうか |
| `trainer.checkpoint.every_n_epochs` | `1` | `last.pt` を保存するエポックの間隔. 最後のエポックと, エポックの区切りで止めたエポック (Early Stopping, `STOP`, `add_callback`) では必ず保存する. `STOP` の `now` でエポックの途中で止めた場合は保存しない |
| `trainer.checkpoint.best_weights_only` | `false` | `best.pt` にモデルの重みだけを保存する (Optimizer などを含めないので軽いが, 再開には使えない) |
| `trainer.checkpoint.last_with_best` | `true` | `last.pt` にベストモデルの重みも入れる. `false` にするとファイルが軽くなり, 再開時は再開元の `best.pt` から戻す |
| `trainer.ema.decay` | `null` | 重みの指数移動平均 (EMA) の減衰率 (0 より大きく 1 より小さい数). 書くと EMA の重みで検証し, ベストモデルと `final_model.pt` も EMA の重みにする (「重みの指数移動平均 (EMA)」). `null` の場合は使わない |
| `trainer.ema.use_buffers` | `false` | EMA でバッファ (BatchNorm の統計量など) も平均するかどうか. `false` の場合は, 学習しているモデルの値をコピーする |
| `trainer.checkpoint.trainable_only` | `false` | `last.pt` と `best.pt` のモデルの重みを, 学習するパラメータとバッファだけにする (凍結した重みを省いて軽くする. 再開では今のモデルの値で補う). `final_model.pt` は全ての重みがある |
| `trainer.init_weights.path` | `null` | 学習を始める前にモデルに読み込む重みのファイル (`state_dict` か ML-Found のチェックポイント). 相対パスはプロジェクトのディレクトリを基準にする. `null` の場合は読み込まない |
| `trainer.init_weights.source_prefix` | `""` | ファイルのキーのうち, この接頭辞で始まるものだけを, 接頭辞を外して読み込む |
| `trainer.init_weights.target_prefix` | `""` | 接頭辞を外した後のキーの先頭に足す接頭辞 (モデルの一部に読み込む場合) |
| `trainer.init_weights.strict` | `false` | モデルの全ての重みがそろい, 使わない重みも無いことを求めるかどうか |

ReduceLROnPlateau は, `trainer.monitor` の値で学習率を下げる.
`scheduler.interval` を `step` にした場合と, `scheduler.params.mode` を `trainer.mode` と違う値にした場合はエラーになる.
`mode` を省略した場合は, `trainer.mode` と同じ値になる.

監視する指標が nan や inf になった場合は, エラーで止まる.

監視する指標が最良値とちょうど同じ値の場合は, 改善とみなさない. そのため, accuracy のように同じ値を取りやすい指標を監視すると, ベストモデルは最初にその値に達したエポックのままになり, Early Stopping も止まりやすい.

- `trainer.monitor_tiebreak` に `valid/loss` などを指定すると, 同じ値の場合はその指標で比べる. 比べた結果は, ベストモデルの判定と Early Stopping の両方に使う
- バッチごとの平均の丸め誤差で, 同じ accuracy がわずかに違う値になることがある. そのため相対誤差 1e-6 以内は同じ値とみなす
- Early Stopping では, 最良値より悪くないが改善が `min_delta` 未満の場合も, 比べる指標で判定する (`min_delta` は Early Stopping にだけ使い, ベストモデルの判定には使わない)
- 比べる指標が nan や inf になった場合も, エラーで止まる
- 再開するときは, 比べる指標とその向きを再開元と同じにする (違う場合はエラー). この設定が入る前のチェックポイントから再開した場合は, 次に監視する指標が改善するまで比べない

学習の途中で起きたエラーは, `train.log` にも記録する.

次のエラーは, 出力先を作る前に見つかる.

- Optimizer と Scheduler のクラス名と引数 (名前, 必須の引数, 範囲がある値)
- `scheduler.interval` と ReduceLROnPlateau の組み合わせ
- デバイス
- `trainer.epochs` (1 以上の整数), `trainer.mode`, `trainer.checkpoint.every_n_epochs`, `trainer.valid_every_n_epochs` (1 以上の整数), `trainer.monitor_tiebreak_mode`
- `manual_optimization` と, `grad_clip_norm` または `log_grad_norm` の組み合わせ
- `select_best: false` と, Early Stopping または `monitor_tiebreak` の組み合わせ
- `trainer.resume_scheduler` の値
- `eval_train: false` なのに `train_eval/` の指標を監視する設定
- `auto` と書けない引数に書いた `auto`
- 存在しないか, 再開に使えない `resume_from`

範囲がある引数が配列 (Adam の `betas` など) の場合は, 要素ごとに確認する. 範囲が無い引数や, 自作のクラスの値のエラーも, 仮のパラメータでクラスを作ってみて見つける.

それ以外の `Trainer` の作成時のエラー (モデルをデバイスに移せない, 実際のパラメータでだけ起きる Optimizer のエラーなど) は, 出力先が作られた後に起きる. そのためエラーを `train.log` に書き, `run.json` を `failed` にしてから例外を投げ直す (継承したクラスが `super().__init__()` の後に行う処理のエラーは対象外). 作成の処理は `_build_parts` にあるので, 継承したクラスではこの名前を使わない. 自分で作った Optimizer や Scheduler を `Trainer` に渡す場合も, config の `optimizer` と `scheduler` の名前と組み合わせは確認する. そのため, 使わない設定にも正しい値を書いておく.

`last.pt` と `best.pt` には, 次のものが入る: モデル, Optimizer, Scheduler, 記録の全て (列ごとの数の配列で持つので, エポックが多くても保存は軽い), 乱数の状態.

- `last.pt` には, ベストモデルの重みも入る. `best.pt` では今のモデルがベストモデルなので, 同じ重みを 2 つは持たない. ただし `trainer.ema.decay` を使う場合と `eval_model` を上書きした場合は, 別の重みなので両方がある
- `trainer.ema.decay` を使う場合は, EMA の状態 (`ema`) も入るので, モデルの重みの分だけ重くなる
- 凍結した重みの多い微調整では, `trainer.checkpoint.trainable_only: true` で, 学習しないパラメータの重みを省ける (「大きな学習済みモデルの微調整」)
- 継承して加えた状態 (`extra_state_dict`) は, 重みだけの `best.pt` には入らない

保存の時間とファイルの大きさを減らす方法は次の通り.

- 1 エポックが短い学習 (フルバッチなど) では, 保存が学習時間の大部分を占めることがある. この場合は, `trainer.checkpoint.every_n_epochs` で `last.pt` を保存する間隔を空ける. 再開しない場合は, `save_best` と `save_last` を `false` にする
- `best.pt` は改善するたびに保存するので, `every_n_epochs` では減らない. ベストモデルの重みは `last.pt` にも入るので, 再開だけが目的なら `save_best: false` でもよい. ただし `last_with_best: false` と組み合わせると, 再開後にベストモデルに戻せないので, `start_experiment` で警告が出る
- 大きなモデルでは, 1 ファイルが数 GB になる. 再開に使わない `best.pt` は `best_weights_only: true` で重みだけにし, `last_with_best: false` で `last.pt` からベストモデルの重みを外すと軽くなる. 例えば 100 万個のパラメータがあるモデルと Adam では, 既定で `best.pt` が 12 MB, `last.pt` が 16 MB のところ, それぞれ 4 MB と 12 MB になる
- 重みだけの `best.pt` は, `weights_only` (true), `epoch`, `monitor`, `best_value`, `model` (重み) の辞書なので, `torch.load(...)["model"]` で読む. 重みは, `trainer.ema.decay` を使う場合は EMA の重み, `eval_model` を上書きした場合はそのモデルの重み

`best.pt` を保存する間隔の設定は持たない. 理由は次の測定による. フルバッチの学習を設定ごとに 3 回ずつ実行し, `train.log` の学習時間を比べた. 保存が占める割合は, 保存しない設定 (`save_best` と `save_last` が `false`) との平均の差を, その設定の平均の学習時間で割った値.

- 学習の内容: 1 次元の関数 `y = sin(2πx) + 0.5 sin(6πx)` を, 学習用 1,000 点と検証用 200 点で近似する. モデルはパラメータ数 8,513 の MLP (幅 64 の隠れ層 3 つ), Optimizer は Adam (学習率 0.001), 5000 エポック
- 5000 エポックの約半分で改善した (改善の回数は乱数のシードとデータで変わる). 1 エポックは約 1 ms
- 環境: Apple M3 の cpu, PyTorch 2.15.0

| 設定 (`trainer.checkpoint`) | 学習時間の平均 (最小から最大) | その設定の学習時間のうち保存が占める割合 |
| --- | --- | --- |
| `save_best: false`, `save_last: false` | 4.8 秒 (4.5 から 5.2 秒) | - |
| `every_n_epochs: 5000`, `best_weights_only: true` | 6.0 秒 (5.3 から 6.6 秒) | 約 2 割 (`best.pt` の 1 回の保存は約 0.5 ms) |
| `every_n_epochs: 5000` | 7.8 秒 (7.0 から 8.5 秒) | 約 4 割 |
| 既定 | 14.2 秒 (13.7 から 14.8 秒) | 約 7 割 |

重みだけの `best.pt` の保存は, 学習時間の大部分を占めない. そのため保存の間隔を空けるより, `best.pt` が常にベストモデルの重みがあることを優先する. ただし 1 エポックが数 ms で毎エポック改善する学習では, 重みだけの `best.pt` でも学習時間が約 2 割増える. 保存を省く場合は `save_best: false` にする (ベストモデルの重みは `last.pt` に入る).

`train.log` に書くモデルの構造は `print(model)` の内容なので, 中身を `nn.Module` の子として持たない層 (外部ライブラリの層など) は, 構造が残らない. そのため学習を始めるときに, パラメータとバッファの一覧を `model_summary.csv` に保存する. 一覧の列は, 名前, `parameter` か `buffer`, 持っている層のクラス名, 形, 型, 要素数, 学習するか, 重みを共有している場合は最初の名前. また, 学習するパラメータ, 学習しないパラメータ, バッファの要素数を `train.log` に書く. `nn.Module` のパラメータやバッファとして持たない値 (外部ライブラリの回路の設定など) は残らないので, 再現に必要な情報は, モデルに `extra_repr` を書いて出力するとよい.

`experiment.device: auto` は, 小さなモデルでも GPU を選ぶ (Apple Silicon の Mac では, CPU バージョンの PyTorch でも `mps` を選ぶ). パラメータが少ないモデルや, 内部で cpu を使うモデル (外部ライブラリの計算など) では, `cpu` を明示した方が速いことがある.

## 24. 出力

実験ごとに `<output_dir>/<name>/<日付>/<時刻>/` が作られる.
他のシステム (ML-Dashboard など) と受け渡すプロジェクトと実験のディレクトリの形, そのバージョンの決まりは, [docs/FORMAT.md](FORMAT.md) にまとめた.

| ファイル | 内容 |
| --- | --- |
| `config.yaml` | 学習に使った config 全体. default として読み込めば, 同じ条件で学習できる. 再開した実験では `trainer.resume_from` も残っているので, 最初から学習し直す場合は消す |
| `diff.yaml` | default から変えた項目 |
| `source.yaml` | 実験の起動方法. 項目は, 形式のバージョン (`format_version`), 実行したスクリプト (`script`), default と experiment の config (`default`, `experiment`), 「項目=値」の上書き (`overrides`), モデルの定義のコピー (`model_spec`. 場所 `path`, コピーできたか `status`, 中身の `sha256`), データセットの記録 (`dataset`. 場所 `path`, 計算できたか `status`, 中身の `sha256`. 「データセットの記録」), 実験を作ったジョブの識別子 (`job`. 「ジョブの識別子の記録」). パスは, プロジェクトの中ならプロジェクトからの相対パス. `load_config`, `load_project_config`, `load_config_from_args` で作った config を `start_experiment` に渡すと記録される. 別の方法で作った config (これらのコピーを含む) では, `default`, `experiment`, `overrides` が `null`. ノートブックの中と `python -c` では, `script` が `null`. コマンドラインのその他の引数は, 秘密の値を含み得るので記録しない |
| `train.log` | 差分, 環境の情報, モデルの構造, エポックごとの指標, 結果 |
| `model_summary.csv` | モデルのパラメータとバッファの一覧. 列は, 名前, 種類, 持っている層のクラス名, 形, 型, 要素数, 学習するか, 共有している場合は最初の名前 `same_as`. 要素数の合計では, 共有したものを 1 回だけ数える |
| `model_spec.yaml` | 学習を始めたときのモデルの定義のコピー (「モデルの定義のコピー」). config の `model.spec` の場所にプロジェクトの中の通常のファイルがあり, コピーできた場合だけ作る. 同じモデルで起動し直すときは, これをプロジェクトの定義の場所にコピーする |
| `git_diff.patch` | 未コミットの変更がある場合だけ作る. commit id からの差分. 未追跡のファイルも含むが, `.gitignore` で除外したファイルと submodule の中の変更は含まない. バイナリファイルは, 変更されたことだけを記録する |
| `history.csv` | エポックごとの指標, エポックを始めた時点の学習率 (`lr`. `optimizers` の場合は `lr_<名前>`. エポックの中の変化は `lr_steps.csv`), `step` の `extra` で返した値 |
| `lr_steps.csv` | Scheduler を `scheduler.interval: step` (`optimizers` の場合は名前ごとの `scheduler.interval: step`) で使う場合だけ作る (エポックごとに変える設定で再開した場合は保存しない). 列は, 学習全体での更新の番号 (`step`), エポック (`epoch`), その更新に使った学習率 (`lr`. `history.csv` と同じく最初のパラメータグループの値). 学習を終えたときに保存し, 再開しても続きから記録する |
| `<指標>_curve.png` | 指標ごとの学習曲線. 学習率の推移 (`lr_curve.png`. `optimizers` の場合は `lr_<名前>_curve.png`. エポックを始めた時点の値) も含む |
| `lr_steps.png` | `lr_steps.csv` の学習率の推移 (横軸は更新の番号) |
| `best.pt` | ベストモデルのチェックポイント (`best_weights_only: true` の場合は重みだけ. `select_best: false` の場合は作らない) |
| `last.pt` | 最後のエポックのチェックポイント. ベストモデルの重みも含む (`last_with_best: false` の場合は含まない). `trainer.ema.decay` を使う場合は EMA の状態も含む. 再開に使う |
| `final_model.pt` | ベストモデルの重みだけを, cpu のテンソルで保存したもの. `restore_best: false` か `select_best: false` の場合は最後のエポックの重み. `trainer.ema.decay` を使った場合は EMA の重み, `eval_model` を上書きした場合はそのモデルの重み |
| `run.json` | 実験の状態と結果 (項目は表の下に書く). 学習を始めたときに作り, エポックごと, 再開したとき, 終了時に更新する. エポックごとの更新は 1 秒以上の間隔を空け, 間隔の中の更新は次の進捗の書き込みと一緒に書く. `Trainer` の作成で失敗した場合と, `start_experiment` の後に `fit` の外 (データの読み込みやモデルの作成など) で処理されなかったエラーでスクリプトが止まった場合も, `failed` (キーボードの割り込みでは `stopped`) で書く |
| `task.yaml` | 任意. 何の実験か (役割, 出力の意味, 正解の種類と出どころ, 作り方, 元にしたもの, データセット). config の `task` か `write_task` で書く (「何の実験か, データ全体の評価, 見本」) |
| `name.yaml` | 任意. 学習・評価の段階が実験に付けた名前 (`title`). 学習では書かない. `write_experiment_name` で書き, `read_experiment_name` で読む (FORMAT.md の「name.yaml」) |
| `evaluations/` | 任意. `save_evaluation` で書いたデータ全体の評価 (`<名前>.json`) |
| `samples/` | 任意. `save_sample` で書いた見本と一覧 (`index.json`) |
| `trajectories/` | 任意. `save_trajectory` で書いた強化学習の評価の軌跡の表 (`<名前>.csv`) と説明 (`<名前>.json`) (「評価の軌跡の表」) |
| `progress.json` | 学習中だけ置かれる進捗のファイル (項目は表の下に書く). 1 秒以上の間隔で上書きする. 1 エポックが短い学習の妨げにならないように, フェーズの始めと終わりの書き込みも間隔を守る. 学習を終えると消す |
| `heartbeat.json` | 学習後の処理 (`fit` を終えた後の評価や, 推論パッケージの書き出しなど) が動いていることを示すハートビート. `fit` が `completed` か `stopped` で終わったときに書き始め, プロセスの中の別のスレッドが 10 秒ごとに置き換えて書き直す. プロセスが普通に終わったとき, `trainer.end_post()` を呼んだとき, 同じプロセスで次の `start_experiment` か `fit` を始めたときに, `ended` を書いて止める (下の「学習後の処理のハートビート」) |

`run.json` の項目は次の通り.

- 実験の状態 (`running`, `completed`, `stopped`, `failed`)
- 開始, 更新, 終了の時刻 (タイムゾーン付き) と, 所要時間 (`duration_sec`)
- 予定のエポック数と, 終えたエポック数 (`fit` を呼び直した場合は, 前の `fit` までを含めた数)
- 再開した最初のエポック (`fit` を呼び直した場合は, 続きの最初のエポック)
- 監視する指標とその向き (`mode`)
- ベストモデルを選ぶか (`select_best`. `false` の場合は, ベストのエポックと値が `null`)
- ベストのエポックと値, Early Stopping で止めたエポック
- `final_model.pt` の重みの種類 (`best`, `last`, `partial`). `partial` は, エポックの途中で止めて重みを戻せなかった場合 (`eval_model` を上書きし, そのモデルの状態を `extra_state_dict` で保存していない場合を含む)
- 乱数シード, デバイス
- Optimizer ごとの情報 (`optimizers`. `Trainer` の作成で失敗した場合は `null`): 名前 (名前付きの場合), クラスの名前, 担当するモジュール (名前付きの場合), Scheduler のクラスの名前と主な引数 (`scheduler_params`). Scheduler のクラスの名前は, warmup を付けた場合は `SequentialLR(LinearLR, CosineAnnealingLR)` のように中のクラスも書く. `fit` を呼ぶまで作らない Scheduler は, 学習を始めるときに書く
- プロセスの ID とホスト名, エラーの内容, 形式のバージョン

`progress.json` の項目は次の通り.

- 今のフェーズ (`train`, `train_eval`, `valid`)
- エポックと, 予定のエポック数 (`fit` を呼び直した場合は, 前の `fit` までを含めた数)
- エポックの中で終えたバッチの数と総数
- 段階 (`stage`). `on_epoch_end` を継承した場合, その処理の間だけ `epoch_end` になる (時間のかかる評価の最中であることを画面に知らせる)
- 経過時間, 更新時刻 (`updated_at`)

### エポックごとの結果を受け取る

Python のコードでエポックごとの結果を受け取る場合は, `trainer.add_callback(fn)` で関数を登録する. 関数は, 各エポックの記録を保存する前に, 次の辞書を受け取る.

- `epoch`: 終えたエポック
- `record`: そのエポックの記録のコピー (`history.csv` の 1 行と同じ. 書き換えても記録は変わらない)
- `improved`: ベストモデルを更新したか
- `best_epoch`, `best_value`: これまでのベストモデルのエポックと値 (ベストモデルを選ばない設定では `None`)
- `early_stopping`: このエポックで Early Stopping が学習を止めるか
- `judged`: このエポックで検証し, ベストモデルなどを判定したか (`trainer.valid_every_n_epochs` が 2 以上の場合, 判定しないエポックの `record` には `valid/` の指標が無い)

関数が真の値 (`True`, numpy の真偽値など) を返すと, `STOP` のファイルと同じく, そのエポックで学習を止める (`last.pt` を保存し, 状態は `stopped`. 予定の最後のエポックなら `completed`).

- 同じエポックで Early Stopping も止める場合は, Early Stopping として記録する
- 関数の中のエラーは, 学習のエラーとして扱う (状態は `failed`)
- 関数が呼ばれるのは, そのエポックのチェックポイントを保存する前. そのため関数の中から読む `last.pt` と `best.pt` は, 前のエポックまでのもの
- 関数の処理の間, `progress.json` の段階は `epoch_end` にならない. 時間のかかる評価は, `on_epoch_end` を継承して書くと, 画面に評価中と表示される

```python
def notify(info: dict) -> bool:
    print(info["epoch"], info["record"]["valid/loss"])
    # 検証用の loss が十分に下がったら止める
    return info["record"]["valid/loss"] < 0.01


trainer.add_callback(notify)
history = trainer.fit(train_loader, valid_loader)
```

### 学習の外からの確認と中断

ダッシュボードや別の端末のスクリプトから, `run.json` と `progress.json` を読めば, 学習中の状態と進捗が分かる.

- 2 つのファイルは, 書きかけの内容を読まれないように, 一時ファイルに書いてから置き換える. ディスクまで書き出す (fsync) のは, `run.json` の開始と終了のときだけ (他には `heartbeat.json` の `ended`)
- 書き込めない場合 (ディスクの不足など) は, `train.log` に警告を 1 回残し, 学習は続ける
- 状態の画面の名前 (実行中, 完了, 中断, 失敗) は, `ml_found.experiment` の `RUN_STATUS_NAMES` (`run_names.py`) が 1 か所だけで持つ. 値を書くのは `ml_found.training.status` だが, 名前だけを使う画面が PyTorch を読まずに済むように, PyTorch を読まないモジュールに置く (`ml_found.training` からも読める). 表に無い値と `run.json` の無い実験は `UNKNOWN_RUN_STATUS_NAME` (未完了) で呼ぶ. ML-Dashboard のジョブの状態と ML-CreateArchitecture の実験の一覧は, ここから受け取る
- 状態は `Trainer.fit` が書く. そのため `fit` を使わずに `train_epochs` などを直接呼んだ場合は, `running` のまま終わりが記録されない (ただし下に書く, 処理されなかったエラーは記録する)

学習中の実験のディレクトリに `STOP` という名前のファイルを置くと (中身が `now` 以外の場合), そのエポックを終えたところで学習を止める. 結果 (`final_model.pt` など) を保存し, 状態を `stopped` にする.

- `checkpoint.save_last` が true の場合は, 保存の間隔に関係なく `last.pt` も保存するので, そこから再開できる
- 1 エポックが長い学習をすぐに止めたい場合は, 下のように `STOP` に `now` と書く
- 予定の最後のエポックで置いた場合と, Early Stopping と同じエポックで止まった場合は, `completed` になる
- `STOP` は学習を止めた後も残るので, 同じ出力先で `fit` をやり直す場合は消しておく (同じ `Trainer` で `fit` を呼び直す場合は, ML-Found が消す)
- エポックの区切りでの確認は毎エポック行うので, ファイルを開かず, リンクを辿らずに有無を調べるだけにする. リンク, ディレクトリ, FIFO の `STOP` も, 止める要求として扱う (開かないので, FIFO でも処理が止まらず, リンク先も読まない)

`STOP` に `now` と書くと, エポックの途中でも止める. バッチを終えるたびに, 前の確認から 1 秒以上空いていれば確認する.

- 中身は `load_evaluations` と同じ読み方で, リンクでない通常のファイルの 1 KiB までだけを読む. リンク, 通常のファイル以外, 1 KiB を超えるファイルは中身を読まず, 中身の無い `STOP` と同じくエポックの区切りで止める
- 途中のエポックは捨てて記録に加えず, 最後に終えたエポックの状態に戻す. そのエポックの最後のフェーズ (検証. 検証しない場合は `eval_train` の再評価か学習. 判定しないエポックでは学習) の最後のバッチで気付いた場合は, 中身の無い `STOP` と同じくエポックの区切りで止める
- 前のエポックの `last.pt` (学習を始めたエポックなら, 始めた時点の状態) から, 次の状態をメモリの上でも戻す: モデル, Optimizer, Scheduler, 更新回数 (`global_step`), 乱数, 継承したクラスが加えた状態 (`extra_state_dict`). 使う `last.pt` は, この `fit` で前のエポックに保存したもの (エポックと更新回数が合うもの) だけ. ただし学習の後には, 設定に応じて, モデルの重みがベストモデルや `eval_model` の重みに置き換わる. 続きを学習する場合は, 同じ `Trainer` で `fit` を呼び直すか (「学習の再開」), `last.pt` から再開する
- `final_model.pt` は, `restore_best` と `select_best` によってベストモデルがあれば, その重みになる. そうでなければ戻した重みになる. 次の場合は途中までの重みが残り, 警告が出て, `run.json` の `final_weights` が `partial` になる: `every_n_epochs` などの設定で前のエポックの `last.pt` が無い場合, `eval_model` を上書きし, そのモデルの状態を `extra_state_dict` で保存していない場合 (戻した後もそのモデルの重みが変わらない場合)
- `last.pt` は書かないので, 再開は最後に保存した `last.pt` から行う. `every_n_epochs` が 2 以上だと, 再開できる `last.pt` が無いこともある
- 予定の最後のエポックでも, 状態は `stopped` になる. 最初の `fit` の 1 エポック目の途中で止めると, 記録は 0 件になる
- `train_epochs` を上書きしたクラスでは, エポックの途中で止めるための例外が `fit` まで伝わり `failed` になるので, `now` は使わない

```bash
touch outputs/wine/2026-11-12/10-00-00/STOP
echo now > outputs/wine/2026-11-12/10-00-00/STOP   # エポックの途中でも止める
```

キーボードの割り込み (Ctrl-C) で止めた場合も `stopped` になり, エラーで止まった場合は `failed` になる.

`start_experiment` の後に `fit` の外で起きて処理されなかったエラー (データの読み込みの失敗など) も, `train.log` に traceback を残し, `run.json` を `failed` (キーボードの割り込みでは `stopped`) で書く. `start_experiment` が `sys.excepthook` を置き換えて記録する (置き換えた関数は元の関数も呼ぶ). そのためスクリプトを変える必要は無く, エラーの表示と終了コードも変わらない.

- 記録するのは, 次の 2 つの場合だけ
    - `run.json` が無い場合 (学習を始める前に止まった場合). `run.json` は `load_evaluations` と同じ読み方で読み, リンク, 通常のファイル以外, 1 MiB を超えるファイルも無いものとする
    - `running` のままの場合 (`fit` を使わずに `train_epochs` などを直接呼んだ場合)
- `fit` と `Trainer` の作成が記録したエラーと, `fit` で終わった実験は書き換えない (例えば学習の後のテストデータの評価で起きたエラー). `train_epochs` を直接呼んだ実験は終わりが記録されないので, 学習を終えた後のエラーでも `failed` になる
- 同じプロセスで `start_experiment` を何度も呼んだ場合は, 最後に始めた実験に記録する
- ノートブックと IPython のセルで起きたエラーは記録しない. カーネルが動き続け, `sys.excepthook` を通らないため (`run.json` が無い実験は, ダッシュボードで未完了に見える). `sys.exit()` での終了と, メインでないスレッドで起きたエラーも記録しない. 後から別のライブラリ (traceback の表示を変えるものなど) が, 元の関数を呼ばない形で `sys.excepthook` を置き換えた場合も記録しない

プロセスが強制終了された場合は, `run.json` が `running` のまま残る. 同じ端末であれば, `run.json` の `hostname` と `pid` のプロセスが動いているかで見分ける. 別の端末からは, `progress.json` の `updated_at` が長く更新されていないかで見分ける.

**学習後の処理のハートビート**: 学習のスクリプトは, `fit` を終えた後も同じプロセスで, テストデータの評価や推論パッケージの書き出しを続ける. この間は `run.json` が完了になっていて, 書き直すと約束したファイルが他に無い. そのため画面が `pid` でプロセスの生死を確認できない場合 (pid が使い回され, 起動時刻を読めない環境など) は, 学習後の処理を実行中のプロセスと, 終わったプロセスを見分けられない. そこで `fit` が `completed` か `stopped` で終わったときから, 実験のディレクトリの `heartbeat.json` に, 動いていることを示す値を書く (形は [docs/FORMAT.md](FORMAT.md) の「heartbeat.json」).

- **ファイル**: `progress.json` とは別のファイルにする. `progress.json` は学習中だけ置いて学習を終えると消す約束で, 中身もエポックとバッチの進捗なので, 学習後の処理には使い回さない
- **間隔**: 10 秒ごと. `progress.json` は `fit` の中でバッチの区切りに書くが, 学習後の処理はスクリプトが書くので, ML-Found には処理の区切りが分からない. そこでデーモンスレッドが決まった間隔で書き, 学習後の処理の長さに関わらずハートビートが続くようにする
    - 書くたびに一時ファイルから置き換え, 連番 `beat` と `updated_at` を変える (i-node は前の番号が再利用されうるので, 約束に含めない)
    - GIL を解放しない 1 つの重い処理の間は, 書き込みが遅れうる. そのため読む側は, `beat` が間隔の 6 倍 (今は 60 秒) 以上変わらない場合に, プロセスが止まったとみなす
- **終わり**: 次のときに `state` を `ended` にして, 書き直しを止める
    - プロセスが普通に終わったとき (`atexit`. 処理されなかったエラー, キーボードの割り込み, `sys.exit()` も含む)
    - スクリプトが `trainer.end_post()` を呼んだとき
    - 同じプロセスで次の `start_experiment` か `fit` を始めたとき
    - `ended` は, `run.json` の終了と同じくディスクまで書き出す (1 回だけなので負担は小さい). ファイルは消さない (ハートビートを書かない実験と, 学習後の処理を終えた実験を見分けるため). ただし同じ `Trainer` で `fit` を呼び直した場合は, 学習中の状態を `progress.json` が表すので, ファイルを消す
    - 強制終了 (SIGKILL など) では, `running` のまま書き直しが止まるので, 読む側はそれで止まったと分かる
- ノートブックのようにプロセスが残り続ける場合は, 学習後の処理を終えたところで `trainer.end_post()` を呼ぶ (呼ばないと, カーネルを止めるまで `running` が続く)
- 書き込めない場合 (ディスクの不足など) は, `train.log` に警告を 1 回残し, 学習後の処理は続ける. `fork` で作った子プロセス (DataLoader の worker など) は書かない
- `fit` の後はハートビートのスレッドが動いている. そのため Python 3.12 以上で, fork で worker を作る DataLoader (Linux で `num_workers` が 1 以上など) を学習後の処理で使うと, マルチスレッドのプロセスの fork として DeprecationWarning が出ることがある (子プロセスではハートビートを書かないので, 害は無い)

## 25. 安全

- 次の重みは `torch.load(weights_only=True)` で読む (任意のコードを実行できる `pickle` を読まないため): チェックポイント, 重み, 方策パッケージの重み, 学習を始める前に読む重み (`trainer.init_weights.path`)
- config は OmegaConf で読み, ML-EDA の `dataset.yaml` と `task.yaml` は `yaml.safe_load` で読む
- Optimizer と Scheduler の名前に `.` を含めると, そのモジュールを import して自作のクラスを読み込む. そのため config は, 学習のスクリプトと同じく, 信頼できるものだけを使う
- 評価, 見本, 軌跡の名前に使えるのは, 英数字と `_ . @ -` だけ (先頭に `.` は使えない). 名前によって実験のディレクトリの外にファイルを書くことはない. `trajectories/` がリンクなら, 軌跡を書かない
- 評価の軌跡の表を読む側 (ML-EDA, 画面, ML-Found の `estimate_policy_value`) は, 通常のファイルだけを, リンクを辿らずに読む. 読むのは, 表は 64 MiB (`MAX_TRAJECTORY_BYTES`) まで, 説明は 1 MiB (`MAX_TRAJECTORY_INFO_BYTES`) まで (FORMAT.md の「trajectories」)
- `source.yaml` には, コマンドラインのその他の引数を残さない (秘密の値を含み得るため)
- config の参照のエラーを伝える文には, 解決した値と OmegaConf のエラーの文を入れない (環境変数の値などの秘密を出さないため). ただし `config.yaml` は解決した値で保存するので, 環境変数の参照 (`${oc.env:...}`) で config に秘密の値 (トークンなど) を入れない. 秘密の値は, 学習のスクリプトで環境変数から読む
- データセットの記録を計算するときは, 通常のファイルだけを読む (FIFO などは開かない). 中身は `source.yaml` に残さず, sha256 だけを残す
- モデルの定義のコピー (`model_spec.yaml`) を作るときは, プロジェクトの中の通常のファイル (16 MiB まで) だけを, リンクを辿らずに読む. ここでのリンクには, 途中のディレクトリ, リンクの後の `..`, Windows のジャンクションを含む. プロジェクトの外のファイルとリンクはコピーしない. `train.log` には, 場所を `repr` で書く (改行で偽の行を作らないため)
- 実験のディレクトリのファイルは, 通常のファイルだけを, リンクを辿らずに, 大きさの上限までだけ読む. FIFO などの通常のファイル以外は開かない. 対象と上限は次の通り
    - `load_evaluations` が読む `evaluations/*.json` (20 MiB)
    - `load_samples` と `save_sample` が読む `samples/index.json` (20 MiB)
    - `load_task` が読む `task.yaml` (1 MiB)
    - 処理されなかったエラーを記録するときに読む `run.json` (1 MiB)
    - 学習中の `STOP` の中身 (1 KiB. `STOP` の有無は, リンクを辿らず, 開かずに調べる)
    - `evaluations/` と `samples/` 自体がリンク (Windows のジャンクションを含む) なら, 中を読まない. `samples/` には見本を書かない
- ML-Found はネットワークを使わない. 追加の依存については, 入れるためのコマンドと公式の手順の URL を示すだけで, 自分ではインストールしない
