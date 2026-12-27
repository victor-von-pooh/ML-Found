# 小さくするもの, 満たす式, 測る値を 1 行の式で書くときの, 書き方の決まり.
# 計算はしないので PyTorch を読まない (問題の設定の画面が, 書いた式を
# その場で確かめるため). 計算は formula.py. 式は構文木で読み, Python の
# コードとしては実行しない (書いた式から任意の処理を動かせないように)
import ast
import re
from typing import Iterable, Optional

# 式の長さと, 構文木の大きさと深さの上限 (計算が終わらない式を断るため)
MAX_LENGTH = 2000
MAX_NODES = 800
MAX_DEPTH = 40

# いつでも使える数の名前
CONSTANTS = ("pi",)

# 比べる記号と, 満たす式での意味
RELATIONS = {ast.Eq: "==", ast.Lt: "<=", ast.LtE: "<=", ast.Gt: ">=",
             ast.GtE: ">="}

# キーボードで打ちにくい記号と, 数式でよく使う記号の読み替え
REPLACEMENTS = (
    ("^", "**"), ("²", "**2"), ("³", "**3"), ("≦", "<="), ("≤", "<="),
    ("≧", ">="), ("≥", ">="), ("×", "*"), ("·", "*"), ("÷", "/"),
    ("−", "-"), ("（", "("), ("）", ")"), ("，", ","), ("、", ","),
    ("＝", "="), ("＋", "+"), ("＊", "*"), ("／", "/"), ("：", ":"),
    ("π", "pi"), ("　", " ")
)

# 関数の表. args は並べて書く引数の数の下限と上限 (上限が None なら
# いくつでも), options は名前を付けて書く引数, label は画面に出す説明
FUNCTIONS = {
    # 微分と, 場所を決めた値
    "d": {"args": (2, None), "options": (),
          "label": "微分。d(u, x) は u を x で微分した値、d(u, x, x) は 2 回"
                   "微分した値"},
    "at": {"args": (1, 1), "options": None,
           "label": "決めた場所での値。at(u, t=0) は t を 0 にした u"},
    # まとめる
    "mean": {"args": (1, 1), "options": ("dim",), "label": "平均"},
    "sum": {"args": (1, 1), "options": ("dim",), "label": "合計"},
    "prod": {"args": (1, 1), "options": ("dim",), "label": "全ての積"},
    "max": {"args": (1, None), "options": ("dim",),
            "label": "最大。2 つ以上並べると、位置ごとに大きい方"},
    "min": {"args": (1, None), "options": ("dim",),
            "label": "最小。2 つ以上並べると、位置ごとに小さい方"},
    "var": {"args": (1, 1), "options": ("dim",), "label": "分散"},
    "std": {"args": (1, 1), "options": ("dim",), "label": "標準偏差"},
    "norm": {"args": (1, 1), "options": ("dim",),
             "label": "長さ (2 乗の合計の平方根)"},
    "logsumexp": {"args": (1, 1), "options": ("dim",),
                  "label": "exp の合計の log"},
    "count": {"args": (1, 1), "options": ("dim",),
              "label": "成り立つものの数。count(x > 0) のように書く"},
    # 要素ごとの計算
    "abs": {"args": (1, 1), "options": (),
            "label": "絶対値 (複素数なら大きさ)"},
    "sqrt": {"args": (1, 1), "options": (), "label": "平方根"},
    "exp": {"args": (1, 1), "options": (), "label": "指数関数"},
    "log": {"args": (1, 1), "options": (), "label": "自然対数"},
    "sin": {"args": (1, 1), "options": (), "label": "正弦"},
    "cos": {"args": (1, 1), "options": (), "label": "余弦"},
    "tan": {"args": (1, 1), "options": (), "label": "正接"},
    "atan2": {"args": (2, 2), "options": (),
              "label": "向きの角度。atan2(縦, 横)"},
    "sinh": {"args": (1, 1), "options": (), "label": "双曲線正弦"},
    "cosh": {"args": (1, 1), "options": (), "label": "双曲線余弦"},
    "tanh": {"args": (1, 1), "options": (), "label": "双曲線正接"},
    "sigmoid": {"args": (1, 1), "options": (), "label": "シグモイド"},
    "relu": {"args": (1, 1), "options": (),
             "label": "0 より小さい値を 0 にする"},
    "softplus": {"args": (1, 1), "options": (),
                 "label": "滑らかな relu"},
    "softmax": {"args": (1, 1), "options": ("dim",),
                "label": "合計が 1 の割合にする"},
    "sign": {"args": (1, 1), "options": (), "label": "符号"},
    "round": {"args": (1, 1), "options": (), "label": "四捨五入"},
    "clip": {"args": (3, 3), "options": (),
             "label": "範囲に収める。clip(x, 下限, 上限)"},
    "where": {"args": (3, 3), "options": (),
              "label": "条件で選ぶ。where(条件, 成り立つ所, 他の所)"},
    # 複素数
    "real": {"args": (1, 1), "options": (), "label": "実部"},
    "imag": {"args": (1, 1), "options": (), "label": "虚部"},
    "conj": {"args": (1, 1), "options": (), "label": "共役"},
    "angle": {"args": (1, 1), "options": (), "label": "位相"},
    "complex": {"args": (2, 2), "options": (),
                "label": "実部と虚部から複素数を作る"},
    "polar": {"args": (2, 2), "options": (),
              "label": "大きさと位相から複素数を作る"},
    # 並びと格子
    "roll": {"args": (2, 2), "options": ("dim",),
             "label": "端をつないでずらす。roll(x, 1)"},
    "diff": {"args": (1, 1), "options": ("dim",), "label": "隣との差"},
    "cumsum": {"args": (1, 1), "options": ("dim",), "label": "累計"},
    "sort": {"args": (1, 1), "options": ("dim",),
             "label": "小さい順に並べる"},
    "fft": {"args": (1, 1), "options": ("dim",),
            "label": "フーリエ変換 (大きさを保つ)"},
    "ifft": {"args": (1, 1), "options": ("dim",),
             "label": "逆フーリエ変換 (大きさを保つ)"},
    "fft2": {"args": (1, 1), "options": (),
             "label": "縦と横の 2 次元のフーリエ変換"},
    "ifft2": {"args": (1, 1), "options": (),
              "label": "縦と横の 2 次元の逆フーリエ変換"},
    # 行列と点
    "transpose": {"args": (1, 1), "options": (), "label": "転置"},
    "trace": {"args": (1, 1), "options": (), "label": "対角の合計"},
    "det": {"args": (1, 1), "options": (), "label": "行列式"},
    "logdet": {"args": (1, 1), "options": (), "label": "行列式の log"},
    "inv": {"args": (1, 1), "options": (), "label": "逆行列"},
    "eye": {"args": (1, 1), "options": (),
            "label": "単位行列。eye(3) は 3 行 3 列"},
    "dist": {"args": (1, 2), "options": (),
             "label": "点どうしの距離。dist(p) は全ての 2 点の組、dist(p, q) "
                      "は p と q の全ての組"},
    "chamfer": {"args": (2, 2), "options": (),
                "label": "点の集まりどうしの近さ (Chamfer distance)"},
    # よく使う loss
    "mse": {"args": (2, 2), "options": (),
            "label": "差の 2 乗の平均 (複素数なら差の大きさ)"},
    "mae": {"args": (2, 2), "options": (), "label": "差の絶対値の平均"},
    "huber": {"args": (2, 2), "options": (),
              "label": "Huber loss (大きな外れに強い)"},
    "ce": {"args": (2, 2), "options": (),
           "label": "cross entropy。ce(logits, 番号)"},
    "bce": {"args": (2, 2), "options": (),
            "label": "binary cross entropy。bce(logits, 0 か 1)"},
    "kl": {"args": (2, 2), "options": (),
           "label": "KL divergence。kl(手本の logits, モデルの logits)"},
    "gauss_kl": {"args": (2, 2), "options": (),
                 "label": "平均と log 分散の正規分布と、標準正規分布の KL "
                          "divergence"},
    "nce": {"args": (2, 2), "options": ("scale",),
            "label": "InfoNCE。同じ番号の行どうしを近づけ、他を遠ざける"},
    "cosine": {"args": (2, 2), "options": (),
               "label": "コサイン類似度"},
    # 学習の道具
    "stop": {"args": (1, 1), "options": (),
             "label": "ここから先へ勾配を流さない"},
    "noise": {"args": (1, 1), "options": (),
              "label": "同じ形の標準正規分布の乱数"},
}

# dim と同じく, 数だけを書く名前付きの引数
NUMBER_OPTIONS = ("dim", "scale")

# 二項演算と単項演算の構文の種類
OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult,
             ast.Mod)
SIGNS = (ast.USub, ast.UAdd)


class FormulaError(ValueError):
    # 式の書き方と計算のエラー (文は画面にそのまま出すもの)
    pass


def clean_text(text: str) -> str:
    """
    数式でよく使う記号を, 式の記号に読み替える関数

    Parameters
    ----------
    text: str
        書いた式

    Returns
    ----------
    cleaned: str
        読み替えた式 (前後の空白は除く)
    """
    cleaned = str(text)
    for old, new in REPLACEMENTS:
        cleaned = cleaned.replace(old, new)

    # 満たす式の「=」は「==」と同じ意味 (at(u, t=0) の括弧の中は除く)
    cleaned = equal_signs(cleaned.strip())

    return cleaned


def equal_signs(text: str) -> str:
    """
    括弧の外に 1 つだけ書いた「=」を「==」に替える関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    replaced: str
        替えた式
    """
    depth = 0
    replaced = []
    for index, letter in enumerate(text):
        depth += (letter in "([") - (letter in ")]")
        around = text[max(index - 1, 0):index] + text[index + 1:index + 2]
        single = letter == "=" and not re.search("[=<>!]", around)
        replaced.append("==" if single and depth == 0 else letter)

    return "".join(replaced)


def parse_formula(text: str) -> ast.expr:
    """
    式の文字を構文木にし, 使えない書き方を断る関数

    Parameters
    ----------
    text: str
        式. 例: mean((u - v)**2)

    Returns
    ----------
    tree: ast.expr
        構文木 (使える書き方だけを含む)

    Raises
    ----------
    FormulaError
        空の式, 長すぎる式, 読めない式, 使えない書き方の場合
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise FormulaError("式が空です。")
    if len(cleaned) > MAX_LENGTH:
        raise FormulaError(
            f"式が長すぎます ({len(cleaned)} 文字)。{MAX_LENGTH} 文字までに"
            "してください。"
        )
    try:
        tree = ast.parse(cleaned, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise FormulaError(
            f"式「{cleaned}」を読めません。括弧の数と、掛け算の * の書き忘れ"
            "を確認してください。"
        ) from None

    # 大きさと深さは, 中身を見る前に確認 (再帰で読むため)
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES or (
        tree_depth(tree) > MAX_DEPTH
    ):
        raise FormulaError(
            "式が複雑すぎます。いくつかの式に分けて書いてください。"
        )
    check_node(tree, True)

    return tree


def tree_depth(tree: ast.AST) -> int:
    """
    構文木の深さを, 再帰を使わずに数える関数

    Parameters
    ----------
    tree: ast.AST
        構文木

    Returns
    ----------
    depth: int
        深さ
    """
    depth = 0
    layer = [tree]
    while layer:
        depth += 1
        layer = [child for node in layer
                 for child in ast.iter_child_nodes(node)
                 if isinstance(child, (ast.expr, ast.keyword, ast.Slice))]

    return depth


def check_node(node: ast.AST, top: bool = False) -> None:
    """
    構文木に使えない書き方が無いことを確かめる関数

    Parameters
    ----------
    node: ast.AST
        確かめる節
    top: bool = False
        式の一番外側か (満たす式は一番外側だけに書ける)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない書き方の場合
    """
    if isinstance(node, ast.Constant):
        # 真偽の値は int の仲間なので, 種類そのものを見る
        if type(node.value) not in (int, float, complex):
            raise unusable(node)
        children = []
    elif isinstance(node, ast.Name):
        children = []
    elif isinstance(node, ast.BinOp) and isinstance(node.op, OPERATORS):
        children = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, SIGNS):
        children = [node.operand]
    elif isinstance(node, ast.Compare):
        check_compare(node, top)
        children = [node.left, *node.comparators]
    elif isinstance(node, ast.Call):
        check_call(node)
        children = [*node.args, *(item.value for item in node.keywords)]
    elif isinstance(node, ast.Subscript):
        children = [node.value, *index_parts(node.slice)]
    else:
        raise unusable(node)

    for child in children:
        check_node(child)


def index_parts(index: ast.AST) -> list[ast.expr]:
    """
    添字の中の式を取り出す関数

    Parameters
    ----------
    index: ast.AST
        添字. 例: x[1:, 0] の 1:, 0

    Returns
    ----------
    parts: list[ast.expr]
        添字と範囲の端の式
    """
    items = index.elts if isinstance(index, ast.Tuple) else [index]
    parts = []
    for item in items:
        if isinstance(item, ast.Slice):
            ends = (item.lower, item.upper, item.step)
            parts.extend(end for end in ends if end is not None)
        else:
            parts.append(item)

    return parts


def check_compare(node: ast.Compare, top: bool) -> None:
    """
    比べる式の書き方を確かめる関数

    Parameters
    ----------
    node: ast.Compare
        比べる式
    top: bool
        式の一番外側か

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない記号か, 1 つの式に比べる記号が 2 つ以上ある場合
    """
    if any(type(item) not in RELATIONS for item in node.ops):
        raise FormulaError(
            f"「{ast.unparse(node)}」の比べ方は使えません。==、<、<=、>、>= "
            "のどれかで書いてください。"
        )
    if len(node.ops) > 1:
        raise FormulaError(
            f"「{ast.unparse(node)}」には、比べる記号が 2 つ以上あります。"
            + ("1 行に 1 つずつ、分けて書いてください。" if top else
               "(0 < x) * (x < 1) のように、分けて掛けてください。")
        )


def check_call(node: ast.Call) -> None:
    """
    関数の名前と引数の書き方を確かめる関数

    Parameters
    ----------
    node: ast.Call
        関数の呼び出し

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        使えない関数か, 引数の数や名前が合わない場合
    """
    if not isinstance(node.func, ast.Name):
        raise unusable(node)
    name = node.func.id
    if name not in FUNCTIONS:
        near = near_names(name, FUNCTIONS)
        raise FormulaError(
            f"{name} という関数は使えません。"
            + (f"近い名前の関数: {'、'.join(near)}。" if near else "")
            + f"変数 {name} に掛けるなら {name} * (…) と書いてください。"
        )

    # 並べて書く引数の数
    entry = FUNCTIONS[name]
    low, high = entry["args"]
    count = len(node.args)
    if count < low or (high is not None and count > high):
        wanted = f"{low} つ" if low == high else (
            f"{low} つ以上" if high is None else f"{low} つから {high} つ"
        )
        raise FormulaError(
            f"{name} の括弧の中の数が合いません ({count} つ)。{wanted}に"
            f"してください。{name}: {entry['label']}。"
        )

    # 名前を付けて書く引数. at は座標の名前なので, 1 つ以上あればよい
    given = [item.arg for item in node.keywords]
    if None in given or (name == "at" and not given):
        raise FormulaError(
            f"「{ast.unparse(node)}」の書き方は使えません。{name}: "
            f"{entry['label']}。"
        )
    if name == "at":
        return
    unknown = [item for item in given if item not in entry["options"]]
    if unknown:
        usable = "、".join(entry["options"]) or "ありません"
        raise FormulaError(
            f"{name} に {unknown[0]}= は書けません。使えるもの: {usable}。"
        )
    for item in node.keywords:
        if item.arg in NUMBER_OPTIONS and constant_number(item.value) is None:
            raise FormulaError(
                f"{name} の {item.arg}= には数を書いてください。"
            )


def constant_number(node: ast.AST) -> Optional[float]:
    """
    数だけの式の値を返す関数

    Parameters
    ----------
    node: ast.AST
        式

    Returns
    ----------
    number: Optional[float]
        符号の付いた 1 つの数 (それ以外の式なら None)
    """
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, SIGNS):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    plain = isinstance(node, ast.Constant) and type(node.value) in (int, float)
    number = sign * node.value if plain else None

    return number


def unusable(node: ast.AST) -> FormulaError:
    """
    使えない書き方のエラーを作る関数

    Parameters
    ----------
    node: ast.AST
        使えない所

    Returns
    ----------
    error: FormulaError
        直し方の分かるエラー
    """
    hint = "数、名前、四則、比べる記号、決まった関数、添字だけで書いてください。"
    if isinstance(node, ast.Attribute):
        hint = "「.」でつなぐ書き方はできません。関数は abs(x) のように書きます。"
    elif isinstance(node, ast.BoolOp):
        hint = "and は (x > 0) * (x < 1) のように掛け算で書いてください。"
    elif isinstance(node, ast.IfExp):
        hint = "条件で選ぶときは where(条件, a, b) と書いてください。"
    error = FormulaError(f"「{ast.unparse(node)}」の書き方は使えません。{hint}")

    return error


def near_names(name: str, names: Iterable[str]) -> list[str]:
    """
    つづりの近い名前を返す関数

    Parameters
    ----------
    name: str
        書いた名前
    names: Iterable[str]
        使える名前

    Returns
    ----------
    near: list[str]
        近い順に 3 つまで
    """
    # 使うときだけ読む (import の時間を増やさないため)
    import difflib

    near = difflib.get_close_matches(name, list(names), 3, 0.6)

    return near


def formula_names(tree: ast.expr) -> list[str]:
    """
    式が使う変数の名前を, 出てくる順に返す関数

    Parameters
    ----------
    tree: ast.expr
        parse_formula の結果

    Returns
    ----------
    names: list[str]
        重なりの無い名前 (関数といつでも使える数の名前は除く. at で値を
        決める座標は含む)
    """
    called = {id(node.func) for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in called:
            found.append(node.id)
        elif isinstance(node, ast.Call) and node.func.id == "at":
            found.extend(item.arg for item in node.keywords)
    names = [name for name in dict.fromkeys(found) if name not in CONSTANTS]

    return names


def formula_error(
    text: str, names: Iterable[str], coordinates: Iterable[str] = ()
) -> Optional[str]:
    """
    書いた式を計算の前に確かめ, 直す所があれば伝える文を返す関数

    Parameters
    ----------
    text: str
        書いた式
    names: Iterable[str]
        使える変数の名前
    coordinates: Iterable[str] = ()
        使える名前のうち, 微分と at で使える座標の名前

    Returns
    ----------
    message: Optional[str]
        直す所の文 (無ければ None)
    """
    try:
        tree = parse_formula(text)
    except FormulaError as error:
        return str(error)

    # 無い名前
    known = list(dict.fromkeys(names))
    for name in formula_names(tree):
        if name not in known:
            near = near_names(name, known)
            listed = "、".join(near or known) or "ありません"
            label = "近い名前" if near else "使える名前"
            return f"{name} という名前がありません。{label}: {listed}。"

    # 微分する座標と, 場所を決める座標
    places = list(coordinates)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.id not in ("d", "at"):
            continue
        if node.func.id == "d":
            wrong = [item for item in node.args[1:]
                     if not isinstance(item, ast.Name)
                     or item.id not in known]
            texts = [ast.unparse(item) for item in wrong]
        else:
            texts = [item.arg for item in node.keywords
                     if item.arg not in places]
        if texts:
            usable = places if node.func.id == "at" else known
            return (
                f"{node.func.id} で使えるのは座標の名前だけです ({texts[0]} "
                f"は使えません)。使える名前: {'、'.join(usable) or 'ありません'}。"
            )

    return None


def relation_of(tree: ast.expr) -> Optional[str]:
    """
    満たす式なら, 比べる記号を返す関数

    Parameters
    ----------
    tree: ast.expr
        parse_formula の結果

    Returns
    ----------
    relation: Optional[str]
        ==, <=, >= のどれか (小さくする式なら None). < と > は, 等しい場合
        も満たすとみなして <= と >= にする (数の計算では区別できないため)
    """
    relation = (
        RELATIONS[type(tree.ops[0])] if isinstance(tree, ast.Compare)
        else None
    )

    return relation


def split_weight(text: str) -> tuple[float, str]:
    """
    式の先頭に掛けた数を, 重みとして分ける関数

    重みは config に出し, 実験ごとに変えられるようにする

    Parameters
    ----------
    text: str
        書いた式. 例: 10 * mean(u**2)

    Returns
    ----------
    weight: float
        重み (先頭に正の数が無ければ 1.0)
    formula: str
        残りの式

    Raises
    ----------
    FormulaError
        式を読めない場合
    """
    tree = parse_formula(text)
    weight = 1.0
    formula = clean_text(text)
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        # 「2 * a * b」の構文木は (2 * a) * b なので, 左端までたどる
        first = tree
        while isinstance(first.left, ast.BinOp) and isinstance(
            first.left.op, ast.Mult
        ):
            first = first.left
        number = constant_number(first.left)
        if number is not None and number > 0:
            weight = float(number)
            formula = ast.unparse(without_first(tree))

    return weight, formula


def without_first(tree: ast.BinOp) -> ast.expr:
    """
    掛け算の並びから, 左端の数を除いた構文木を返す関数

    Parameters
    ----------
    tree: ast.BinOp
        左端が数の, 掛け算の並び

    Returns
    ----------
    rest: ast.expr
        残りの構文木
    """
    if not isinstance(tree.left, ast.BinOp) or not isinstance(
        tree.left.op, ast.Mult
    ):
        rest = tree.right
    else:
        rest = ast.BinOp(without_first(tree.left), ast.Mult(), tree.right)

    return rest
