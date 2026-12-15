# 実験の状態 (run.json の status. 書くのは ml_found.training.status) の画面の
# 名前. ML-Found の中でここだけが持ち, 学習・評価の画面のジョブの状態と
# モデルの作成・選定の画面の実験の一覧はここから受け取る. 名前だけを使う
# 画面が PyTorch を読まずに済むように, PyTorch を読まないモジュールに置く
RUN_STATUS_NAMES: dict[str, str] = {
    "running": "実行中",
    "completed": "完了",
    "stopped": "中断",
    "failed": "失敗",
}

# run.json が無いか, status が表に無い値の実験の名前
UNKNOWN_RUN_STATUS_NAME = "未完了"
