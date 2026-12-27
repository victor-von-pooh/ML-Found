from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt

# 日本語の指標の名前を書ける字体 (前から順に探し, 入っているものだけを使う).
# 初めの字体に無い文字だけが, 後の字体で書かれる
FONTS = ("DejaVu Sans", "Hiragino Sans", "Yu Gothic", "Meiryo",
         "Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic")


def usable_fonts() -> list[str]:
    """
    入っている字体のうち, 図に使うものを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    fonts: list[str]
        FONTS のうち入っているもの (日本語の字体が無ければ, 日本語は四角に
        なるが, 記録と画面の値には影響しない)
    """
    installed = set(font_manager.get_font_names())
    fonts = [name for name in FONTS if name in installed]

    return fonts


def get_keys(records: list[dict]) -> list[str]:
    """
    記録されている項目の名前を取得する関数

    Parameters
    ----------
    records: list[dict]
        エポックごとの記録

    Returns
    ----------
    keys: list[str]
        現れた順に並べた項目の名前
    """
    # 途中から増えた項目も含めて現れた順に整列
    keys = []
    for record in records:
        for key in record:
            if key not in keys:
                keys.append(key)

    return keys


def get_metric_names(records: list[dict]) -> list[str]:
    """
    学習曲線を描く指標の名前を取得する関数

    Parameters
    ----------
    records: list[dict]
        エポックごとの記録

    Returns
    ----------
    names: list[str]
        train/, train_eval/, valid/ を除いた指標の名前
    """
    # train/loss, train_eval/loss, valid/loss は同じ loss として 1 つの図に集約
    names = []
    for key in get_keys(records):
        if key == "epoch":
            continue
        name = key.split("/", 1)[1] if "/" in key else key
        if name not in names:
            names.append(name)

    return names


def plot_metric(records: list[dict], name: str, output_path: str) -> None:
    """
    1 つの指標の学習曲線を描いて保存する関数

    Parameters
    ----------
    records: list[dict]
        エポックごとの記録
    name: str
        指標の名前
    output_path: str
        画像の保存先のパス

    Returns
    ----------
    None
    """
    # 出力画像の設定
    plt.rcParams["font.family"] = usable_fonts() or ["sans-serif"]
    fig, ax = plt.subplots(figsize=(18, 12), tight_layout=True)
    ax.set_title(f"{name} over Epochs", size=15, color="red")
    ax.grid()
    ax.set_xlabel("Epoch")
    ax.set_ylabel(name)

    # train, train_eval, valid, または接頭辞の無い指標を, 記録があるエポック
    # だけ描画
    keys = get_keys(records)
    for key in (f"train/{name}", f"train_eval/{name}", f"valid/{name}", name):
        if key not in keys:
            continue
        points = [
            (record["epoch"], record[key])
            for record in records
            if record.get(key) is not None
        ]
        # 数エポックおきの記録 (検証の間隔など) は, 1 点でも見えるように目印
        marker = "o" if len(points) < len(records) else None
        ax.plot(
            [epoch for epoch, _ in points], [value for _, value in points],
            label=key, marker=marker
        )

    # 凡例を表示して保存
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    fig.savefig(output_path)
    plt.close(fig)


def plot_history(records: list[dict], output_dir: str) -> list[Path]:
    """
    全ての指標の学習曲線を描いて保存する関数

    Parameters
    ----------
    records: list[dict]
        エポックごとの記録, History.records を渡す
    output_dir: str
        画像の保存先のディレクトリ

    Returns
    ----------
    paths: list[Path]
        保存した画像のパス
    """
    # 指標ごとに <指標名>_curve.png として保存
    paths = []
    for name in get_metric_names(records):
        path = Path(output_dir) / f"{name}_curve.png"
        plot_metric(records, name, str(path))
        paths.append(path)

    return paths


def plot_lr_steps(records: list[dict], output_path: str) -> None:
    """
    更新ごとの学習率の推移を描いて保存する関数

    Parameters
    ----------
    records: list[dict]
        更新ごとの step (通しの更新回数), epoch と, 学習率の列 (lr か
        lr_<名前>)
    output_path: str
        画像の保存先のパス

    Returns
    ----------
    None
    """
    # 出力画像の設定
    fig, ax = plt.subplots(figsize=(18, 12), tight_layout=True)
    ax.set_title("lr over Steps", size=15, color="red")
    ax.grid()
    ax.set_xlabel("Step")
    ax.set_ylabel("lr")

    # 更新ごとの学習率を, 列 (名前付きの Optimizer なら lr_<名前>) ごとに描画
    columns = [
        key for key in (records[0] if records else {"lr": None})
        if key not in ("step", "epoch")
    ]
    for column in columns:
        ax.plot(
            [record["step"] for record in records],
            [record[column] for record in records], label=column
        )
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    fig.savefig(output_path)
    plt.close(fig)
