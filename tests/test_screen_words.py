"""
画面に出る文に, 使わない語と関数の名前が入っていないことを確認するテスト

使わない語は, このテストの WORDS の表.
画面に出る文は, ライブラリの文字列 (docstring とコメントを除く.
問いと確認の文, エラーの文, 書き出すテンプレートの中の文) と README. 各アプリの
画面の文は, そのアプリのテストが見る
"""

import ast
import io
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

from ml_modelcontrol.formula.syntax import FUNCTIONS as FORMULA_FUNCTIONS

# リポジトリの根
ROOT = Path(__file__).resolve().parents[1]

# 使わない語と, 代わりに使う語. 動詞の「確かめる」「知らせる」は使ってよく,
# 名詞の形だけを見る. 「文字の誤り率」と「窓口」と「お知らせ」は普通の言い方
WORDS = [
    (r"利用者", "ユーザー"),
    (r"(?<!お)知らせ(?=[のがをはもと])", "通知"),
    (r"確かめ(?=[のがをはもと]|なし)", "確認"),
    (r"誤り(?!率)", "エラー"),
    (r"札", "バッジ"),
    (r"窓(?!口)", "ダイアログ"),
    (r"つなぐ先", "接続先"),
    (r"経路", "パス, エンドポイント"),
    (r"見回り", "定期チェック"),
    (r"起こし直|流し直", "再実行"),
    (r"待ちきれ", "タイムアウト"),
    (r"機械の負荷", "PC の負荷"),
    (r"一式", "推論パッケージ"),
    (r"殻", "ML-Studio"),
    (r"(?<!出)版", "バージョン"),
    (r"答え残し", "答えていない問い"),
    (r"段に依らな", "段に関係のない"),
    (r"損失", "loss"),
    (r"正解率", "accuracy"),
    (r"適合率", "precision"),
    (r"再現率", "recall"),
    (r"F1 値", "F1"),
    (r"平均絶対誤差", "MAE"),
]

# 画面の文に出る関数の名前 (コードを書かない人には意味が分からない)
FUNCTION = re.compile(
    r"(?<![\w.])describe_[a-z_]+|(?<![\w.])[a-z]+(?:_[a-z0-9]+)+\("
)

# 日本語を含む文字列だけを画面の文とみなす (英字だけの鍵や値を除くため)
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


def found_words(text: str, functions: bool = True) -> list[str]:
    """
    文に入っている使わない語と関数の名前を返す関数

    Parameters
    ----------
    text: str
        画面に出る文
    functions: bool = True
        関数の名前も見るか

    Returns
    ----------
    found: list[str]
        見つけた語と, 代わりに使う語
    """
    found = [
        f"{match.group(0)} (→ {instead})"
        for pattern, instead in WORDS
        for match in re.finditer(pattern, text)
    ]
    # 複数行の文字列は書き出すコードのテンプレートなので, 関数の名前を見ない
    if functions and "\n" not in text.strip():
        # 式に書ける関数 (gauss_kl など) は, 画面で式を書くときの名前なので除く
        found += [f"{match.group(0)} (関数の名前)"
                  for match in FUNCTION.finditer(text)
                  if match.group(0).rstrip("(") not in FORMULA_FUNCTIONS]

    return found


def without_fields(token: str) -> str:
    """
    f 文字列のトークンから, 置き換えの欄 ({...}) を除いた文字を返す関数

    Python 3.11 までは f 文字列が 1 つのトークンで, 欄の式 (関数の呼び出し
    など) も入るので, 画面の文として見る前に除く. 3.12 からは欄の外の文字
    だけが FSTRING_MIDDLE で来る

    Parameters
    ----------
    token: str
        文字列のトークン (引用符と接頭辞を含む)

    Returns
    ----------
    text: str
        欄を除いた文字. f 文字列でなければそのまま
    """
    prefix = re.match(r"[A-Za-z]*", token)
    if prefix is None or "f" not in prefix.group(0).lower():
        return token
    # 欄の外の {{ と }} は文字の { と } なので 1 つ残し, 欄の中の {} (入れ子の
    # 書式指定) は深さで数える
    text, depth, index = [], 0, 0
    while index < len(token):
        char = token[index]
        if depth == 0 and token[index:index + 2] in ("{{", "}}"):
            text.append(char)
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
        elif depth == 0:
            text.append(char)
        index += 1

    return "".join(text)


def python_strings(path: Path) -> Iterator[tuple[int, str]]:
    """
    Python のファイルの文字列を, docstring を除いて返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    strings: Iterator[tuple[int, str]]
        行の番号と文字列
    """
    source = path.read_text(encoding="utf-8")
    docstrings = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(
                first.value, ast.Constant
            ) and isinstance(first.value.value, str):
                docstrings.add(first.lineno)
    kinds = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in kinds and token.start[0] not in docstrings:
            # 3.12 からの FSTRING_MIDDLE は欄の外の文字だけで, 引用符も
            # 接頭辞も無いので, without_fields をかけない
            text = token.string
            if token.type == tokenize.STRING:
                text = without_fields(text)
            yield token.start[0], text


def test_library_strings() -> None:
    """
    ライブラリの文字列に使わない語と関数の名前が無いことを確認する関数

    Returns
    ----------
    None
    """
    problems = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        # テンプレート (*skeleton.py) は学習のプロジェクトの README とスクリプトを
        # 書き出す. コードを読む人に向けた文なので, 関数の名前は見ない
        functions = not path.name.endswith("skeleton.py")
        for line, text in python_strings(path):
            if not JAPANESE.search(text):
                continue
            problems += [f"{path.relative_to(ROOT)}:{line}: {word}"
                         for word in found_words(text, functions)]
    assert problems == []


def test_documents() -> None:
    """
    README に使わない語が無いことを確認する関数

    Returns
    ----------
    None
    """
    problems = []
    for path in (ROOT / "README.md",):
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, text in enumerate(lines, 1):
            problems += [
                f"{path.relative_to(ROOT)}:{number}: {word}"
                for pattern, instead in WORDS
                for word in (f"{m.group(0)} (→ {instead})"
                             for m in re.finditer(pattern, text))
            ]
    assert problems == []


def test_found_words() -> None:
    """
    使わない語の形と, 使ってよい言い方を見分けることを確認する関数

    Returns
    ----------
    None
    """
    assert found_words("利用者が確かめの窓を開く") == [
        "利用者 (→ ユーザー)", "確かめ (→ 確認)", "窓 (→ ダイアログ)",
    ]
    assert found_words("値を確かめる。お知らせ。窓口。文字の誤り率") == []
    assert found_words("ML-EDA の describe_groups で確認します") == [
        "describe_groups (関数の名前)",
    ]
    assert found_words("gauss_kl(平均, 分散の log) と書きます") == []
    assert found_words("x = load_items(path)\n# テンプレート") == []
    assert without_fields('f"値は {range_text(x)} です"') == 'f"値は  です"'
    assert without_fields('f"一式 {x!r:>{w}} 殻"') == 'f"一式  殻"'
    assert without_fields('f"{{一式}} {x}"') == 'f"{一式} "'
    assert found_words("'# 推論では read_items(path) で読む'") == [
        "read_items( (関数の名前)",
    ]


def test_python_strings(tmp_path: Path) -> None:
    """
    f 文字列の欄の外の文字を, Python のバージョンに依らず返すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時のフォルダ

    Returns
    ----------
    None
    """
    path = tmp_path / "sample.py"
    path.write_text(
        'a = f"一式 {x!r:>{w}} 殻"\nb = f"fit {{x}} 窓 {y}"\n',
        encoding="utf-8",
    )
    text = " ".join(text for _, text in python_strings(path))
    assert "殻" in text and "fit {" in text and "窓" in text
