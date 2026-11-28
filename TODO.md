# TODO

このリポジトリでまだやっていないことを, 優先度の順に並べる. 終えたら消す.
優先度: 高・中・低は相対で, 項目があるかぎり高と中を空にしない. 高 = 今の節目「段階をまたいで 1 つのアプリとして流れる」に要るものと, リポジトリの間の食い違い. 中 = 高の次に進めるもの. 低 = 残り (まだ扱っていない型を足す作業もここに置く). 条件待ち = 実例か利用者の判断か上流の版が要る.

## 優先度 高

### 実験の source.yaml に dataset.yaml の sha256 を残す
- 何を: `start_experiment` が, config の `data.dataset` (学習のプロジェクトの骨組みが書くデータセットの場所. 相対パスはプロジェクトから辿る) の `dataset.yaml` を読み, 場所, 読めたか, 中身の sha256 を `source.yaml` の新しい欄に残す. 形は `model_spec` の欄 (`path`, `status`, `sha256`) にそろえ, 版を上げるかは docs/FORMAT.md の版の決まりに従う (`model_spec` の欄と同じく, 欄の無い `source.yaml` は分からないものとして読む). 場所がディレクトリなら中の `dataset.yaml` の sha256, `dataset.yaml` を持たないファイル 1 つのデータセット (並べるの反応の表, まとめるの群を作る表など) はそのファイルの sha256 にする (ML-Studio の docs/DESIGN.md の 9 の節のデータセットの印の規則. モデルの作成・選定の段階が残す値と同じにし, 学習・評価の段階が比べられるようにするため). `data.dataset` が無い, 空, 文字でない場合は null. ML-Found は `dataset.yaml` の中身の形を確かめない (`task.dataset` の読み方と別にし, 印を残すだけにするため). `data` はプロジェクトの項目なので, ML-Found が読むのは `data.dataset` の場所だけで, docs/DESIGN.md の「モデルの定義の写し」の決まりに並べて書く
- なぜ: 学習・評価の段階が, データセットを書き出し直した後に実験が古いと出すには, 実験がどのデータセットで学習したかの印が要る. 今の `source.yaml` はモデルの定義の sha256 しか残さない
- 終わりの条件: テストで, `data.dataset` のディレクトリとファイル 1 つの場合に sha256 が残ること, 無い場合と読めない場合に `status` が分かること, 欄の無い前の版の `source.yaml` を読めることを確かめる. docs/FORMAT.md の「source.yaml」と docs/DESIGN.md に欄と読み方を書く
- つながり: ML-Studio の docs/DESIGN.md の 9 の節の R15 と段階の物の表 (学習・評価の段階の残す印). ML-Dashboard の「実験の比べる物に `dataset.yaml` の sha256 を足す」の前

## 優先度 中

無し

## 優先度 低

無し

## 条件待ち

### 出力のファイルの権限
- 何を: `run.json` と `progress.json` の権限 (一時ファイルから置き換えるので 0600) を, `config.yaml` と同じ (umask に従う) にそろえるかを決める
- 待っているもの: 画面 (ML-Dashboard) を学習と別のユーザーで動かす実例

### 型ごとの指標の共有
- 何を: 共有の場所に置いた型ごとの指標 (FID の `FrechetInceptionDistance`, 異常の検知の `precision_at_k` と `average_precision`, 効果を見積もるの `qini_curve`, `qini_coefficient`, `uplift_at_k`, 値段を変える判断の `price_elasticity` と `profit_lift`, 推薦の `recall_at_k` と `ndcg_at_k`, 時間をまたぐ量の判断の `pinball_loss` と `order_cost`) の他に, Chamfer 距離のような型ごとの指標の計算も共有の場所に置く
- 待っているもの: 2 つ以上の段階で同じ計算が要る実例. それまではプロジェクトに書く

### 追加の依存の登録簿に機能を足す
- 何を: 登録簿にある機能 (`rl`, `mujoco`, `ros2`, `cuda`, `fid` と段階のライブラリの `eda`, `modelcontrol`, `inference`) の他に, 問題の設定が要る機能 (学習済みのモデルの重みの取得など) を足す
- 待っているもの: その機能が要る実例 (ML-Quest の要る機能の答え)
