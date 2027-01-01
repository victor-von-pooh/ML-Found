import copy
import importlib.metadata
import importlib.util
import re
import shutil
from typing import Any, Optional

import torch


class MissingRequirementError(ImportError):
    def __init__(
        self, feature: str, missing: list[str], install: dict,
        note: Optional[str] = None, outdated: Optional[list[str]] = None
    ):
        # 親クラスのコンストラクタを呼び出す
        super(MissingRequirementError, self).__init__(
            format_missing(feature, missing, install, note, outdated)
        )

        # 機能の名前, 足りないもの, 入れ方, 補足, バージョンが足りないものを保存
        self.feature = feature
        self.missing = missing
        self.install = install
        self.note = note
        self.outdated = list(outdated or [])

    def __reduce__(self) -> tuple:
        """
        pickle で送れるように, 作り直すための引数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        state: tuple
            クラスと, コンストラクタの引数
        """
        # 別のプロセス (DataLoader の worker など) で作り直すための引数
        state = (
            type(self),
            (self.feature, self.missing, self.install, self.note,
             self.outdated)
        )

        return state


def cuda_available() -> bool:
    """
    PyTorch から CUDA の GPU を使えるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    available: bool
        使える場合は True
    """
    # CUDA 付きの PyTorch と, 見える GPU の確認
    available = bool(torch.cuda.is_available())

    return available


# 「機械学習を全て GUI 上で行う」ためのライブラリを置く場所
GITHUB = "https://github.com/victor-von-pooh"

# ML-Found 自身を pip で入れるときの指定
FOUND_PACKAGE = f"ml-found @ git+{GITHUB}/ML-Found.git"

# 機能ごとの要るもの, 確認の方法, 入れ方の登録簿
# checks の kind は module (import できるか), command (コマンドがあるか),
# function (関数が True を返すか). match は all (全て要る) か any (どれか 1 つ)
# module の min_version はバージョンの下限 (pyproject.toml の任意の依存の下限と同じ),
# distribution はバージョンを読むパッケージの名前 (無ければ name と同じ)
REQUIREMENTS: dict[str, dict[str, Any]] = {
    "rl": {
        "description": "強化学習の環境 (Gymnasium 形式の環境を作る)",
        "checks": [
            {"kind": "module", "name": "gymnasium", "min_version": "1.0"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": "rl",
            "packages": ["gymnasium>=1.0"],
            "url": "https://gymnasium.farama.org/introduction/basic_usage/"
        },
        "note": None
    },
    "mujoco": {
        "description": "MuJoCo の物理シミュレータ (Gymnasium の MuJoCo の環境)",
        "checks": [
            {"kind": "module", "name": "gymnasium", "min_version": "1.0"},
            {"kind": "module", "name": "mujoco"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": "mujoco",
            "packages": ["gymnasium>=1.0", "mujoco"],
            "url": "https://mujoco.readthedocs.io/en/stable/python.html"
        },
        "note": (
            "pip で入る。画面への描画には OpenGL が必要。画面の無い計算機で描画"
            "する場合は、公式の手順にある MUJOCO_GL (egl, osmesa) の設定を見る"
        )
    },
    "ros2": {
        "description": "ROS 2 (ロボットのシステムとの通信。rclpy)",
        "checks": [
            {"kind": "module", "name": "rclpy"},
            {"kind": "command", "name": "ros2"}
        ],
        "match": "any",
        "install": {
            "kind": "guide",
            "extra": None,
            "packages": [],
            "url": "https://docs.ros.org/"
        },
        "note": (
            "pip では入らない。公式の手順でディストリビューション (Humble など) を選んで入れ、"
            "使う端末で setup のスクリプトを source してから Python を起動する"
        )
    },
    "cuda": {
        "description": "CUDA の GPU で学習する",
        "checks": [
            {"kind": "function", "name": "torch.cuda.is_available",
             "function": cuda_available}
        ],
        "match": "all",
        "install": {
            "kind": "guide",
            "extra": None,
            "packages": [],
            "url": "https://pytorch.org/get-started/locally/"
        },
        "note": (
            "NVIDIA のドライバを入れ、公式の手順で CUDA 付きの PyTorch を"
            "入れ直す。Mac の GPU は CUDA ではなく mps (experiment.device) を使う"
        )
    },
    "fid": {
        "description": "生成した画像の FID (pytorch-fid の Inception の特徴量で求める)",
        "checks": [{"kind": "module", "name": "pytorch_fid"}],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": "fid",
            "packages": ["pytorch-fid"],
            "url": "https://github.com/mseitzer/pytorch-fid"
        },
        "note": (
            "torchvision と scipy も一緒に入る。初めて使うときに学習済みの"
            "重み (約 91 MB) を GitHub から取り、PyTorch のキャッシュ "
            "(TORCH_HOME) に置く。ネットワークの無い計算機では先に取っておく"
        )
    },
    # 名前と下限は ML-EDA, ML-ModelControl, ML-Inference の追加の依存
    # huggingface と同じ
    "huggingface": {
        "description": "学習済みのモデル (transformers で Hugging Face のモデルを読み込む)",
        "checks": [
            {"kind": "module", "name": "transformers", "min_version": "4.40"}
        ],
        "match": "all",
        # sentencepiece は Marian などの tokenizer を読むときだけ要るので,
        # 入れ方にだけ書き, 確認はしない
        "install": {
            "kind": "pip",
            "extra": "huggingface",
            "packages": ["transformers>=4.40", "sentencepiece>=0.2"],
            "url": "https://huggingface.co/docs/transformers/installation"
        },
        "note": (
            "モデルの重みは、初めて使うときに Hugging Face から取り、"
            "Hugging Face のキャッシュ (HF_HOME) に置く。ネットワークの無い"
            "計算機では先に取っておく"
        )
    },
    # 下限は, LoRA を付けない層を選べる (exclude_modules) ようになったバージョン
    "peft": {
        "description": (
            "学習済みのモデルの調整 (peft の LoRA などで、少しの重みだけを足して"
            "学習する)"
        ),
        "checks": [
            {"kind": "module", "name": "peft", "min_version": "0.14"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": "peft",
            "packages": ["peft>=0.14"],
            "url": "https://huggingface.co/docs/peft/install"
        },
        "note": (
            "transformers と accelerate も一緒に入る。元のモデルの重みは含まれ"
            "ないので、学習でも推論でも別に用意する"
        )
    },
    # 下限は ML-ModelControl の追加の依存 diffusers と同じ
    "diffusers": {
        "description": (
            "公開の VAE (diffusers で画像を潜在表現に移し、画像に戻す)"
        ),
        "checks": [
            {"kind": "module", "name": "diffusers", "min_version": "0.30"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": "diffusers",
            "packages": ["diffusers>=0.30"],
            "url": "https://huggingface.co/docs/diffusers/installation"
        },
        "note": (
            "VAE の重みは、初めて使うときに Hugging Face から取り、"
            "Hugging Face のキャッシュ (HF_HOME) に置く。ネットワークの無い"
            "計算機では先に取っておく"
        )
    },
    "eda": {
        "description": "データの分析 (ML-EDA でデータセットを読み込み、前処理する)",
        # 書き出したデータセットは parquet なので, 読む pyarrow の確認も
        "checks": [
            {"kind": "module", "name": "ml_eda"},
            {"kind": "module", "name": "pyarrow"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": None,
            "packages": [
                f"ml-eda[parquet] @ git+{GITHUB}/ML-EDA.git"
            ],
            "url": f"{GITHUB}/ML-EDA"
        },
        "note": (
            "ML-EDA (ML-Fathom) が書き出すデータセットは parquet なので、"
            "読むための pyarrow (追加の依存 parquet) も入れる"
        )
    },
    "modelcontrol": {
        "description": "モデルの組み立て (ML-ModelControl でモデルの定義から作る)",
        "checks": [{"kind": "module", "name": "ml_modelcontrol"}],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": None,
            "packages": [
                f"ml-modelcontrol @ git+{GITHUB}/ML-ModelControl.git"
            ],
            "url": f"{GITHUB}/ML-ModelControl"
        },
        "note": None
    },
    # 式の計算が入る前の ML-ModelControl も, 足りないものとして伝える
    "formula": {
        "description": "式の計算 (config に書いた式を ML-ModelControl で計算する)",
        "checks": [{"kind": "module", "name": "ml_modelcontrol.formula"}],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": None,
            "packages": [
                f"ml-modelcontrol @ git+{GITHUB}/ML-ModelControl.git"
            ],
            "url": f"{GITHUB}/ML-ModelControl"
        },
        "note": None
    },
    "inference": {
        "description": "推論 (ML-Inference で学習したモデルを使って予測し、判断に使う)",
        "checks": [
            {"kind": "module", "name": "ml_inference"},
            {"kind": "module", "name": "pyarrow"}
        ],
        "match": "all",
        "install": {
            "kind": "pip",
            "extra": None,
            # ML-Inference が求める ML-EDA と ML-ModelControl も git の URL で
            # 並べる (pip は ML-Inference の tool.uv.sources を読まないため.
            # 環境を作るときにコミットを固定すると, 並べたものも同じく固定する)
            "packages": [
                f"ml-inference @ git+{GITHUB}/ML-Inference.git",
                f"ml-eda[parquet] @ git+{GITHUB}/ML-EDA.git",
                f"ml-modelcontrol @ git+{GITHUB}/ML-ModelControl.git"
            ],
            "url": f"{GITHUB}/ML-Inference"
        },
        "note": (
            "ML-Inference は ML-EDA (parquet を読む pyarrow を含む) と "
            "ML-ModelControl も一緒に入れる"
        )
    }
}

# 確認の方法の種類
CHECK_KINDS = {"module", "command", "function"}

# 入れ方の種類
INSTALL_KINDS = {"pip", "guide"}


def module_found(name: str) -> bool:
    """
    モジュールを import せずに, 入っているかを確かめる関数

    importlib.util.find_spec で探す (バージョンは module_version で別に確かめる).
    a.b のような名前では, 親のパッケージ a は import される

    Parameters
    ----------
    name: str
        モジュールの名前 (a.b のような名前も可)

    Returns
    ----------
    found: bool
        見つかった場合は True
    """
    # 親のパッケージが無い場合の例外も, 見つからないものとして判定
    try:
        found = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        found = False

    return found


def module_version(distribution: str) -> Optional[str]:
    """
    パッケージを import せずに, 入っているバージョンの文字を読む関数

    Parameters
    ----------
    distribution: str
        パッケージの名前 (pip で入れるときの名前)

    Returns
    ----------
    version: Optional[str]
        バージョンの文字, 読めない場合は None
    """
    # パッケージの情報 (dist-info) が無い場合は読めないものとして判定
    try:
        version = importlib.metadata.version(distribution)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        version = None

    return version


# バージョンの文字の形 (PEP 440 の公開のバージョンと, + の後のローカルのバージョン)
VERSION_PATTERN = re.compile(
    r"^v?(?:\d+!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>a|alpha|b|beta|c|rc|pre|preview)[-_.]?(?P<pre_n>\d*))?"
    r"(?:-(?P<post_implicit>\d+)"
    r"|[-_.]?(?:post|rev|r)[-_.]?(?P<post_n>\d*))?"
    r"(?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d*))?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?$",
    re.IGNORECASE
)

# pip で入れるときのパッケージの名前の形 (PEP 508)
DISTRIBUTION_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?$", re.IGNORECASE
)

# 先行バージョンの目印の順 (alpha, beta, release candidate)
PRE_ORDER = {
    "a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2,
    "preview": 2
}


def version_key(text: str) -> Optional[tuple]:
    """
    バージョンの文字を, 大小を比べられる組に直す関数

    PEP 440 の順 (1.0.dev1 < 1.0a1 < 1.0rc1 < 1.0 < 1.0.post1) に並べる.
    1.0 と 1.0.0 は同じ. + の後のローカルのバージョン (2.11.0+cpu の cpu) と
    エポック (1!) は比べない. そのため 1!0.1 は 0.1 として比べ, 1.0 以上
    とは見ない (PEP 440 の順より古く見る側に倒れ, 入れ方を案内して止まる).
    packaging に依存しないための, 下限の比較に足りるだけの実装

    Parameters
    ----------
    text: str
        バージョンの文字

    Returns
    ----------
    key: Optional[tuple]
        比べるための組, 読めない形の場合は None
    """
    # 形の確認
    match = VERSION_PATTERN.match(text.strip())
    if match is None:
        key = None
        return key

    # 末尾の 0 を除いた数の並び
    release = [int(part) for part in match["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()

    # 先行バージョン, 後のバージョン, 開発バージョンの順位
    post = match["post_implicit"] or match["post_n"]
    has_post = match["post_implicit"] is not None or (
        match["post_n"] is not None
    )
    if match["pre"]:
        pre = (0, PRE_ORDER[match["pre"].lower()], int(match["pre_n"] or 0))
    elif match["dev"] and not has_post:
        pre = (-1, 0, 0)
    else:
        pre = (1, 0, 0)
    post_rank = int(post or 0) if has_post else -1
    dev = (0, int(match["dev_n"] or 0)) if match["dev"] else (1, 0)
    key = (tuple(release), pre, post_rank, dev)

    return key


def version_at_least(version: str, minimum: str) -> Optional[bool]:
    """
    入っているバージョンが下限以上かを確かめる関数

    Parameters
    ----------
    version: str
        入っているバージョンの文字
    minimum: str
        バージョンの下限

    Returns
    ----------
    enough: Optional[bool]
        下限以上なら True, 古ければ False, バージョンの文字が読めない場合は None
    """
    # 末尾の 0 を除いた組どうしの比較
    found, needed = version_key(version), version_key(minimum)
    if found is None or needed is None:
        enough = None
        return enough
    enough = found >= needed

    return enough


def check_module(check: dict) -> tuple[bool, Optional[str], Optional[str]]:
    """
    モジュールがあるかと, バージョンの下限を満たすかを確かめる関数

    Parameters
    ----------
    check: dict
        name と, 任意の min_version と distribution を持つ辞書

    Returns
    ----------
    ok: bool
        あってバージョンの下限を満たす場合は True
    error: Optional[str]
        バージョンが足りない場合とバージョンを確かめられない場合の説明, 無ければ None
    version: Optional[str]
        入っているバージョン, 無いか読めない場合は None
    """
    # モジュールが無ければバージョンは読まない
    if not module_found(check["name"]):
        return False, None, None

    # バージョンの下限の確認, バージョンが分からない場合は使えるものとして説明だけ残す
    minimum = check.get("min_version")
    version = module_version(check.get("distribution") or check["name"])
    if minimum is None:
        return True, None, version
    if version is None:
        return True, f"バージョンを読めないので {minimum} 以上かを確認していない", None
    enough = version_at_least(version, minimum)
    if enough is None:
        error = f"バージョン {version} を読めないので {minimum} 以上かを確認していない"
        return True, error, version
    if not enough:
        error = f"バージョン {version} は古い。{minimum} 以上が必要"
        return False, error, version

    return True, None, version


def run_check(check: dict) -> tuple[bool, Optional[str], Optional[str]]:
    """
    1 つの確認の方法を実行する関数

    Parameters
    ----------
    check: dict
        kind と name (function の場合は function, module の場合は任意の
        min_version と distribution も) を持つ辞書

    Returns
    ----------
    ok: bool
        満たしている場合は True
    error: Optional[str]
        確かめる途中のエラーかバージョンが足りない説明, 無ければ None
    version: Optional[str]
        module の場合の入っているバージョン, それ以外か読めない場合は None
    """
    # 種類ごとの確認, 関数の例外は満たしていないものとして記録
    error = None
    version = None
    if check["kind"] == "module":
        ok, error, version = check_module(check)
    elif check["kind"] == "command":
        ok = shutil.which(check["name"]) is not None
    else:
        try:
            ok = bool(check["function"]())
        except Exception as exc:
            ok = False
            error = f"{type(exc).__name__}: {exc}"

    return ok, error, version


def install_command(install: dict) -> Optional[str]:
    """
    pip で入る場合のコマンドを作る関数

    Parameters
    ----------
    install: dict
        入れ方の辞書

    Returns
    ----------
    command: Optional[str]
        pip のコマンド, pip で入らない場合は None
    """
    # バージョンの指定を含むので, パッケージごとに引用符で囲む
    if install["kind"] != "pip":
        command = None
        return command
    packages = " ".join(f'"{package}"' for package in install["packages"])
    command = f"pip install {packages}"

    return command


def extra_command(install: dict) -> Optional[str]:
    """
    ML-Found の追加の依存として入れる場合のコマンドを作る関数

    Parameters
    ----------
    install: dict
        入れ方の辞書

    Returns
    ----------
    command: Optional[str]
        submodule の ML-Found に追加の依存を付けて入れるコマンド,
        追加の依存が無い場合は None
    """
    # README の導入と同じく, プロジェクトの直下の submodule を想定
    if not install.get("extra"):
        command = None
        return command
    command = f'pip install -e "./ML-Found[{install["extra"]}]"'

    return command


def format_missing(
    feature: str, missing: list[str], install: dict,
    note: Optional[str] = None, outdated: Optional[list[str]] = None
) -> str:
    """
    足りないものと次にすることを伝えるメッセージを作る関数

    Parameters
    ----------
    feature: str
        機能の名前
    missing: list[str]
        足りないもの (確認の方法の名前)
    install: dict
        入れ方の辞書
    note: Optional[str] = None
        補足, None の場合は書かない
    outdated: Optional[list[str]] = None
        バージョンが足りないもの (名前とバージョンの説明), None の場合は無し

    Returns
    ----------
    message: str
        エラーメッセージ
    """
    # 足りないものとバージョンが足りないもの
    lines = []
    if missing:
        lines.append(
            f"機能 {feature} に必要なものがインストールされていません: {', '.join(missing)}"
        )
    if outdated:
        lines.append(
            f"機能 {feature} に必要なもののバージョンが足りません: {', '.join(outdated)}"
        )

    # pip のコマンドか公式の手順の案内
    if install["kind"] == "pip":
        lines.append(f"次にすること: {install_command(install)}")
        extra = extra_command(install)
        if extra is not None:
            lines.append(
                f"(ML-Found の追加の依存 {install['extra']} でも入る: {extra})"
            )
        if install.get("url"):
            lines.append(f"説明: {install['url']}")
    else:
        lines.append(
            f"次にすること: pip では入らないので、公式の手順 {install['url']} "
            "に従って入れる。"
        )
    if note:
        lines.append(f"補足: {note}")
    message = "\n".join(lines)

    return message


def describe_one(name: str, spec: dict, check: bool) -> dict[str, Any]:
    """
    1 つの機能の要るもの, 確かめた結果, 入れ方を JSON にできる形にする関数

    Parameters
    ----------
    name: str
        機能の名前
    spec: dict
        登録簿の定義
    check: bool
        入っているかを確かめる場合は True

    Returns
    ----------
    entry: dict[str, Any]
        機能の説明 (関数そのものは含めない)
    """
    # 確認の方法ごとの結果 (確かめない場合は null)
    checks = []
    for item in spec["checks"]:
        ok, error, version = run_check(item) if check else (None, None, None)
        checks.append(
            {"kind": item["kind"], "name": item["name"], "ok": ok,
             "error": error, "version": version,
             "min_version": item.get("min_version")}
        )

    # all か any で全体の判定
    if not check:
        available = None
    elif spec["match"] == "any":
        available = any(item["ok"] for item in checks)
    else:
        available = all(item["ok"] for item in checks)

    # 入れ方にコマンドを添えて集約
    install = copy.deepcopy(spec["install"])
    install["command"] = install_command(install)
    install["extra_command"] = extra_command(install)
    entry = {
        "name": name,
        "description": spec["description"],
        "checks": checks,
        "match": spec["match"],
        "available": available,
        "install": install,
        "note": spec["note"]
    }

    return entry


def describe_requirements(
    names: Optional[list[str]] = None, check: bool = True
) -> list[dict[str, Any]]:
    """
    機能ごとの要るもの, 入っているか, 入れ方の一覧を返す関数

    画面 (ML-Dashboard) のカードや, 問題の設定の受け渡し (ML-Quest) で,
    足りないものを早めに知らせるために使う. 戻り値は JSON にできる

    Parameters
    ----------
    names: Optional[list[str]] = None
        機能の名前, None の場合は全て
    check: bool = True
        入っているかを確かめる場合は True. False の場合は checks の ok と
        available が None

    Returns
    ----------
    entries: list[dict[str, Any]]
        機能ごとの説明 (name, description, checks, match, available,
        install, note)
    """
    # 名前の確認と, 登録の順の説明
    selected = list(REQUIREMENTS) if names is None else list(names)
    for name in selected:
        get_spec(name)
    entries = [
        describe_one(name, REQUIREMENTS[name], check) for name in selected
    ]

    return entries


def get_spec(name: str) -> dict:
    """
    登録簿から機能の定義を取り出す関数

    Parameters
    ----------
    name: str
        機能の名前

    Returns
    ----------
    spec: dict
        機能の定義
    """
    # 知らない名前は登録済みの名前を添えてエラー
    if name not in REQUIREMENTS:
        raise ValueError(
            f"機能 {name} は登録されていません。登録済み: "
            f"{', '.join(sorted(REQUIREMENTS))}"
        )
    spec = REQUIREMENTS[name]

    return spec


def require(feature: str) -> None:
    """
    機能に要るものが入っていることを確かめ, 無ければ入れ方を示して止める関数

    Parameters
    ----------
    feature: str
        機能の名前 (rl, mujoco, ros2, cuda など)

    Returns
    ----------
    None
    """
    # 確かめて, 足りなければ入れ方を添えたエラー
    entry = describe_one(feature, get_spec(feature), check=True)
    if entry["available"]:
        return

    # 無いものと, あるがバージョンが足りないものに分けて案内
    missing, outdated = [], []
    for item in entry["checks"]:
        if item["ok"]:
            continue
        if item["version"] is not None and item["min_version"] is not None:
            outdated.append(
                f"{item['name']} (今は {item['version']}、"
                f"{item['min_version']} 以上が必要)"
            )
        else:
            missing.append(item["name"])
    raise MissingRequirementError(
        feature, missing, entry["install"], entry["note"], outdated
    )


# git の URL で入れる指定の形 (名前[追加の依存] @ git+URL. URL の後ろに
# @<コミット> が無いもの)
GIT_PACKAGE_PATTERN = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])? @ git\+[^@\s]+"
)

# コミットの形 (git の小文字の 16 進. 短いものも書ける)
REVISION_PATTERN = re.compile(r"[0-9a-f]{7,40}")


def pin_package(package: str, revisions: dict[str, str]) -> str:
    """
    git の URL で入れる指定を, 決めたコミットに固定した指定に替える関数

    Parameters
    ----------
    package: str
        pip に渡す指定 (ml-eda[parquet] @ git+https://... など)
    revisions: dict[str, str]
        パッケージの名前 (ml-eda など) からコミットへの対応

    Returns
    ----------
    pinned: str
        コミットを付けた指定. git の URL でない指定, 既にコミットか
        ブランチを付けた指定, 対応に無い名前はそのまま
    """
    match = GIT_PACKAGE_PATTERN.fullmatch(package)
    if match is None:
        pinned = package
        return pinned

    # 名前は小文字にし, _ と . を - にそろえて対応を引く (PEP 503)
    name = re.sub(r"[-_.]+", "-", match["name"]).lower()
    revision = revisions.get(name)
    pinned = package if revision is None else f"{package}@{revision}"

    return pinned


def git_package_names() -> set[str]:
    """
    git の URL で入れるパッケージの名前 (ML-Found 自身と, 登録簿の pip の
    指定のうち git の URL のもの) を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: set[str]
        小文字にし, _ と . を - にそろえた名前
    """
    # ML-Found 自身と, 登録した全ての機能の pip の指定
    packages = [FOUND_PACKAGE]
    for spec in REQUIREMENTS.values():
        if spec["install"]["kind"] == "pip":
            packages.extend(spec["install"]["packages"])
    names = set()
    for package in packages:
        match = GIT_PACKAGE_PATTERN.fullmatch(package)
        if match is not None:
            names.add(re.sub(r"[-_.]+", "-", match["name"]).lower())

    return names


def check_revisions(revisions: dict[str, str]) -> dict[str, str]:
    """
    固定するコミットの対応の書き方を確認し, 名前をそろえる関数

    名前の打ち間違いで固定が効かないまま main から入るのを防ぐため,
    git の URL で入れるパッケージに無い名前はエラーにする

    Parameters
    ----------
    revisions: dict[str, str]
        パッケージの名前からコミットへの対応

    Returns
    ----------
    normalized: dict[str, str]
        名前を小文字にし, _ と . を - にそろえた対応
    """
    # 名前は pip で入れるときの形, コミットは小文字の 16 進の 7〜40 文字
    known = git_package_names()
    normalized = {}
    for name, revision in revisions.items():
        if not isinstance(name, str) or DISTRIBUTION_PATTERN.fullmatch(
            name
        ) is None:
            raise ValueError(
                f"revisions の名前は pip で入れるときのパッケージの名前にして"
                f"ください: {name!r}"
            )
        if not isinstance(revision, str) or REVISION_PATTERN.fullmatch(
            revision
        ) is None:
            raise ValueError(
                f"revisions のコミットは小文字の 16 進の 7〜40 文字にして"
                f"ください: {name}={revision!r}"
            )
        normalized_name = re.sub(r"[-_.]+", "-", name).lower()
        if normalized_name not in known:
            raise ValueError(
                f"revisions の {name} は git の URL で入れるパッケージに"
                f"ありません。書ける名前: {', '.join(sorted(known))}"
            )
        normalized[normalized_name] = revision

    return normalized


def environment_packages(
    names: list[str], include_found: bool = True,
    revisions: Optional[dict[str, str]] = None
) -> list[str]:
    """
    プロジェクトの環境に pip で入れるものの指定の一覧を返す関数

    学習のプロジェクトの仮想環境を作るとき (画面の ML-Dashboard など) に,
    ML-Found 自身と, 要る機能のうち pip で入るものを 1 回の pip install で
    入れられる形にする. pip で入らない機能 (install の kind が guide) は
    含めないので, describe_requirements の入れ方で案内する. 同じ指定は
    文字が同じものだけを 1 回にまとめる. 登録簿に無い名前は ValueError.
    revisions を渡すと, git の URL で入れるもの (ML-Found と段階ごとの
    ライブラリ) をそのコミットに固定する (main が変わっても同じものが入る)

    Parameters
    ----------
    names: list[str]
        要る機能の名前 (config の requires など)
    include_found: bool = True
        ML-Found 自身を先頭に含める場合は True
    revisions: Optional[dict[str, str]] = None
        パッケージの名前 (ml-found, ml-eda など) からコミットへの対応.
        None の場合と, 対応に無い名前は git の main

    Returns
    ----------
    packages: list[str]
        pip に渡す指定 (書いた順. 同じ指定は 1 回だけ)
    """
    # 名前を先に全て確かめてから, 書いた順に pip の指定を集約
    specs = [get_spec(name) for name in names]
    pins = check_revisions(revisions or {})
    packages = [FOUND_PACKAGE] if include_found else []
    for spec in specs:
        if spec["install"]["kind"] != "pip":
            continue
        for package in spec["install"]["packages"]:
            if package not in packages:
                packages.append(package)
    packages = [pin_package(package, pins) for package in packages]

    return packages


def check_definition(
    checks: list[dict], match: str, install: dict
) -> None:
    """
    登録する機能の確認の方法と入れ方の書き方を確かめる関数

    Parameters
    ----------
    checks: list[dict]
        確認の方法のリスト
    match: str
        all か any
    install: dict
        入れ方の辞書

    Returns
    ----------
    None
    """
    # 確認の方法は 1 つ以上で, 種類ごとに要る項目を持つこと
    if not checks:
        raise ValueError("checks に確認の方法を 1 つ以上書いてください。")
    for item in checks:
        if item.get("kind") not in CHECK_KINDS or not item.get("name"):
            raise ValueError(
                f"確認の方法は kind ({sorted(CHECK_KINDS)}) と name がある辞書に"
                f"してください: {item!r}"
            )
        if item["kind"] == "function" and not callable(item.get("function")):
            raise ValueError(
                f"function で確認する場合は、呼び出せる function が必要です: "
                f"{item!r}"
            )
        check_version_fields(item)
    if match not in ("all", "any"):
        raise ValueError(f"match は all か any にしてください: {match!r}")

    # pip はパッケージを, 公式の手順は URL を持つこと
    if install.get("kind") not in INSTALL_KINDS:
        raise ValueError(
            f"install の kind は {sorted(INSTALL_KINDS)} のどれかにしてください。"
        )
    if install["kind"] == "pip" and not install.get("packages"):
        raise ValueError("pip で入れる場合は install に packages を書いてください。")
    if install["kind"] == "guide" and not install.get("url"):
        raise ValueError("公式の手順に案内する場合は install に url を書いてください。")


def check_version_fields(item: dict) -> None:
    """
    確認の方法のバージョンの下限の書き方を確かめる関数

    Parameters
    ----------
    item: dict
        1 つの確認の方法

    Returns
    ----------
    None
    """
    # バージョンの下限は module だけに書け, 読めるバージョンの文字とパッケージの名前であること
    fields = [key for key in ("min_version", "distribution") if key in item]
    if fields and item["kind"] != "module":
        raise ValueError(
            f"{', '.join(fields)} は kind が module の場合だけ書けます: "
            f"{item!r}"
        )
    minimum = item.get("min_version")
    if minimum is not None and (
        not isinstance(minimum, str) or version_key(minimum) is None
    ):
        raise ValueError(
            f"min_version は 1.0 のようなバージョンの文字にしてください: {minimum!r}"
        )
    distribution = item.get("distribution")
    if distribution is not None and (
        not isinstance(distribution, str)
        or DISTRIBUTION_PATTERN.fullmatch(distribution) is None
    ):
        raise ValueError(
            "distribution は pip で入れるときのパッケージの名前 (バージョンの指定や"
            f"追加の依存の [ ] を含まない) にしてください: {distribution!r}"
        )


def register_requirement(
    name: str, description: str, checks: list[dict], install: dict,
    match: str = "all", note: Optional[str] = None
) -> None:
    """
    プロジェクトの機能の要るものと入れ方を登録簿に加える関数

    Parameters
    ----------
    name: str
        機能の名前
    description: str
        登録簿に出す説明
    checks: list[dict]
        確認の方法 (kind が module, command, function の辞書. function の場合は
        引数の無い関数を function に入れる. module の場合はバージョンの下限
        min_version と, バージョンを読むパッケージの名前 distribution を書ける)
    install: dict
        入れ方 (kind が pip なら packages, guide なら url. extra は ML-Found
        の追加の依存の名前で, 無ければ None)
    match: str = "all"
        all なら全ての確認の方法, any ならどれか 1 つを満たせば入っている
    note: Optional[str] = None
        補足

    Returns
    ----------
    None
    """
    # ML-Found が持つ機能の名前は上書きさせず, 書き方を確かめて登録
    if name in BUILTIN_NAMES:
        raise ValueError(f"機能 {name} は ML-Found が持つので上書きできません。")
    check_definition(checks, match, install)
    full_install = {"extra": None, "packages": [], "url": None}
    full_install.update(install)
    REQUIREMENTS[name] = {
        "description": description,
        "checks": [dict(item) for item in checks],
        "match": match,
        "install": full_install,
        "note": note
    }


def unregister_requirement(name: str) -> None:
    """
    register_requirement で登録した機能を登録簿から除く関数

    Parameters
    ----------
    name: str
        機能の名前

    Returns
    ----------
    None
    """
    # ML-Found が持つ機能はエラー
    if name in BUILTIN_NAMES:
        raise ValueError(f"機能 {name} は ML-Found が持つので除けません。")
    REQUIREMENTS.pop(name, None)


# ML-Found が持つ機能の名前
BUILTIN_NAMES = frozenset(REQUIREMENTS)
