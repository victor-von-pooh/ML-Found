# 実験の状態 (run.json の status) の画面の名前. 名前だけを使う画面が
# PyTorch を読まずに済むよう, PyTorch を読まないモジュールに置く
RUN_STATUS_NAMES: dict[str, str] = {
    "running": "実行中",
    "completed": "完了",
    "stopped": "中断",
    "failed": "失敗",
}

# run.json が無いか, status が表に無い値の実験の名前
UNKNOWN_RUN_STATUS_NAME = "未完了"
