# 実験の状態 (run.json の status. 書くのは ml_found.training.status) の画面の
# 名前. 持つのは ML-Found の中でここだけで, 受け取る側は学習・評価の画面の
# ジョブの状態とモデルの作成・選定の画面の実験の一覧. 置き場所は, 名前だけを
# 使う画面が PyTorch を読まずに済むよう, PyTorch を読まないモジュール
RUN_STATUS_NAMES: dict[str, str] = {
    "running": "実行中",
    "completed": "完了",
    "stopped": "中断",
    "failed": "失敗",
}

# run.json が無いか, status が表に無い値の実験の名前
UNKNOWN_RUN_STATUS_NAME = "未完了"
