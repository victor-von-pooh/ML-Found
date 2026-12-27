# 式で使える関数のうち, 形, 番号, 確率, 行列, 信号の関数の値と勾配を, PyTorch で
# 直接計算した値と比べるテスト
import math
from functools import partial
from typing import Any, Callable

import pytest
import torch

from ml_found.compose.scope import Scope
from ml_found.formula import compute
from ml_found.formula_syntax import FUNCTIONS, FormulaError, parse_formula

# 数えない位置を含む番号の列と, 数える位置
LABELS = torch.tensor([[1, 2, -100, 3, 0], [0, -100, -100, 6, 6]])
KEEP = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 0, 1, 1]])

# 4 つの行の番号
INDEX = torch.tensor([0, 2, 1, 1])


def samples() -> dict:
    """
    テストの式で使う値を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    values: dict
        名前から値. 小数と複素数は, 勾配を計算する倍精度の値
    """
    generator = torch.Generator().manual_seed(0)
    shapes = {
        "a": (4, 3), "b": (4, 3), "m": (3, 3), "v": (3,), "one": (),
        "L": (2, 5, 7), "K": (2, 5, 7), "s": (3, 32), "g": (2, 8, 9),
        "f": (3, 2), "q": (6, 2, 20), "w": (4, 2, 3), "Q": (6, 2, 9, 8),
        "W": (4, 2, 3, 3), "c": (2, 4, 5, 6)
    }
    values = {
        name: torch.randn(shape, generator=generator, dtype=torch.double)
        for name, shape in shapes.items()
    }
    # 複素数の値 (z で始まる名前) と, 対称な行列
    for name in ("a", "b", "m", "v", "s", "g", "q", "w"):
        values[f"z{name}"] = torch.randn(
            shapes[name], generator=generator, dtype=torch.cdouble
        )
    values["sym"] = values["m"] + values["m"].T
    values["her"] = values["zm"] + values["zm"].mH
    # 格子の中の場所 (端の外を含む)
    values["p1"] = 36 * torch.rand(3, 7, 1, generator=generator,
                                   dtype=torch.double) - 2
    values["p2"] = 12 * torch.rand(2, 7, 2, generator=generator,
                                   dtype=torch.double) - 2
    values["p3"] = 8 * torch.rand(2, 7, 3, generator=generator,
                                  dtype=torch.double) - 1
    for value in values.values():
        value.requires_grad_()
    values.update(i=INDEX, y=LABELS, keep=KEEP)

    return values


def value_at(text: str, values: dict) -> Any:
    """
    式を計算する関数

    Parameters
    ----------
    text: str
        式
    values: dict
        名前から値

    Returns
    ----------
    value: Any
        式の値
    """
    value = compute(
        parse_formula(text),
        Scope(values, generator=torch.Generator().manual_seed(0))
    )

    return value


def grid_sample(value: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """
    番号で書いた場所の値を, torch.grid_sampler で取り出す関数

    Parameters
    ----------
    value: torch.Tensor
        格子の上の値 (件数, 場所の軸…)
    places: torch.Tensor
        場所 (件数, 点の数, 場所の軸の数). 値は番号

    Returns
    ----------
    result: torch.Tensor
        (件数, 点の数) の値
    """
    # 1 次元は, 高さ 1 の画像とみなす
    if places.shape[-1] == 1:
        value = value[:, None]
        places = torch.cat([torch.zeros_like(places), places], -1)
    # grid_sampler の場所は, 後ろの軸から並べた -1 から 1 の値
    sizes = torch.tensor(value.shape[1:], dtype=places.dtype)
    grid = (2 * places / (sizes - 1).clamp(min=1) - 1).flip(-1)
    axes = places.shape[-1]
    grid = grid.reshape(len(value), *[1] * (axes - 1), -1, axes)
    # 0 は線形の補間, 1 は端の外を端の値にする指定
    result = torch.grid_sampler(value[:, None], grid, 0, 1, True)
    result = result.reshape(len(value), -1)

    return result


def picked_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    番号の log 確率を, 1 つずつ足す関数

    Parameters
    ----------
    logits: torch.Tensor
        (件数, 長さ, 語彙の数) の値
    labels: torch.Tensor
        番号

    Returns
    ----------
    result: torch.Tensor
        件ごとの合計
    """
    table = torch.log(torch.softmax(logits, -1))
    result = torch.stack([
        sum(table[row, place, label] for place, label in enumerate(line)
            if label != -100)
        for row, line in enumerate(labels.tolist())
    ])

    return result


def masked_kl(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """
    KEEP の位置だけの KL divergence の平均を計算する関数

    Parameters
    ----------
    first: torch.Tensor
        手本の logits
    second: torch.Tensor
        モデルの logits

    Returns
    ----------
    result: torch.Tensor
        平均
    """
    left, right = first[KEEP == 1], second[KEEP == 1]
    result = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)(
        right.log_softmax(-1), left.log_softmax(-1)
    )

    return result


def replaced(value: torch.Tensor, new: Any, index: int = 1) -> torch.Tensor:
    """
    1 か所を書き換えた写しを返す関数

    Parameters
    ----------
    value: torch.Tensor
        元の値
    new: Any
        入れる値
    index: int = 1
        書き換える番号

    Returns
    ----------
    result: torch.Tensor
        書き換えた値
    """
    result = value.clone()
    result[index] = new

    return result


def gathered(
    function: Callable, empty: float, value: torch.Tensor, index: torch.Tensor,
    count: int
) -> torch.Tensor:
    """
    番号が同じ行を, 番号ごとに 1 つずつ集めてまとめる関数

    Parameters
    ----------
    function: Callable
        行の集まりと, まとめる軸を受け取る関数
    empty: float
        行の無い番号に入れる値
    value: torch.Tensor
        値
    index: torch.Tensor
        行の番号
    count: int
        番号の数

    Returns
    ----------
    result: torch.Tensor
        番号の順に並べた値
    """
    result = torch.stack([
        function(value[index == number], 0) if (index == number).any()
        else torch.full_like(value[0], empty) for number in range(count)
    ])

    return result


def spectrum(value: torch.Tensor, onesided: bool = True) -> torch.Tensor:
    """
    長さ 8 の区間を 4 ずつずらした, 短い区間ごとのフーリエ変換を計算する関数

    Parameters
    ----------
    value: torch.Tensor
        (件数, 長さ) の値
    onesided: bool = True
        負の周波数を除くか

    Returns
    ----------
    result: torch.Tensor
        (件数, 周波数, 時刻) の複素数
    """
    # 端を折り返してから, 区間を切り出して窓を掛ける
    padded = torch.cat([
        value[:, 1:5].flip(1), value, value[:, -5:-1].flip(1)
    ], 1)
    window = torch.hann_window(8, dtype=torch.double)
    pieces = padded.unfold(1, 8, 4) * window
    function = torch.fft.rfft if onesided else torch.fft.fft
    result = function(pieces, dim=-1).transpose(1, 2)

    return result


# 式, 使う値, PyTorch で直接計算する関数
CASES: list[tuple[str, str, Callable]] = [
    # 形
    ("reshape(a, 2, -1)", "a", lambda a: a.reshape(2, 6)),
    ("reshape(za, 3, 4)", "za", lambda z: z.reshape(3, 4)),
    ("reshape(i, 2, 2)", "i", lambda i: i.reshape(2, 2)),
    ("reshape(one, 1, 1)", "one", lambda one: one[None, None]),
    ("cat(a, b)", "a b", lambda a, b: torch.cat([a, b], 0)),
    ("cat(a, za, dim=1)", "a za",
     lambda a, z: torch.cat([a.to(z.dtype), z], 1)),
    ("cat(i, i)", "i", lambda i: torch.cat([i, i])),
    ("cat(i, v)", "i v", lambda i, v: torch.cat([i.double(), v])),
    ("stack(a, b, dim=1)", "a b", lambda a, b: torch.stack([a, b], 1)),
    ("stack(za, b, dim=-1)", "za b",
     lambda z, b: torch.stack([z, b.to(z.dtype)], -1)),
    ("stack(one, 2, v[0])", "one v", lambda one, v: torch.stack([
        one, torch.tensor(2.0, dtype=torch.double), v[0]
    ])),
    ("stack(1, 2)", "", lambda: torch.tensor([1, 2])),
    ("zeros(3, 2)", "", lambda: torch.zeros(3, 2)),
    ("arange(5)", "", lambda: torch.arange(5)),
    ("linspace(-1, 2, 7)", "", lambda: torch.linspace(-1, 2, 7)),
    ("linspace(one, v[1], 5)", "one v", lambda one, v: torch.stack([
        one + (v[1] - one) * k / 4 for k in range(5)
    ])),
    ("put(a, 1, v)", "a v", replaced),
    ("put(a, -1, 7)", "a", lambda a: replaced(a, 7, 3)),
    ("put(za, i[2], v)", "za v i",
     lambda z, v, i: replaced(z, v.to(z.dtype))),
    ("put(i, 1, 9)", "i", lambda i: replaced(i, 9)),
    # 番号
    ("int(3 * a)", "a", lambda a: (3 * a.detach()).trunc().long()),
    ("one_hot(i, 4)", "i", lambda i: torch.eye(4)[i]),
    ("one_hot(2, 4)", "", lambda: torch.tensor([0.0, 0.0, 1.0, 0.0])),
    ("argmax(a, dim=1)", "a", lambda a: a.max(1).indices),
    ("argmax(a, dim=-1)", "a", lambda a: a.max(1).indices),
    ("argmax(v)", "v", lambda v: v.max(0).indices),
    ("argmin(v)", "v", lambda v: v.min(0).indices),
    ("argmax(reshape(a, -1))", "a", lambda a: a.flatten().max(0).indices),
    ("argmin(a, dim=0)", "a", lambda a: a.min(0).indices),
    ("argsort(a)", "a", lambda a: a.sort(-1).indices),
    ("argsort(a, dim=0)", "a", lambda a: a.sort(0).indices),
    ("a[argsort(a[:, 0])]", "a", lambda a: a[a[:, 0].sort().indices]),
    # 番号ごとのまとめ. 値の無い番号, 番号の後ろの軸, 番号の軸が 2 つの場合
    ("sum_at(a, i, 4)", "a i", partial(gathered, torch.sum, 0, count=4)),
    ("sum_at(za, i, v)", "za i", partial(gathered, torch.sum, 0, count=3)),
    # データの番号は小数の型で届くことがある
    ("sum_at(a, 1.0 * i, 4)", "a i", partial(gathered, torch.sum, 0, count=4)),
    ("sum_at(1, i, 4)", "i", lambda i: torch.tensor([1, 2, 1, 0])),
    ("sum_at(i, i, sum(i))", "i", lambda i: torch.tensor([0, 2, 2, 0])),
    ("sum_at(a, i[:3], 5, dim=1)", "a i", lambda a, i: gathered(
        torch.sum, 0, a.T, i[:3], 5
    ).T),
    ("sum_at(L, y % 7, 7)", "L y", lambda a, y: gathered(
        torch.sum, 0, a.reshape(10, 7), y.reshape(10) % 7, 7
    )),
    ("max_at(L, y[0] % 7, 7, dim=-2)", "L y", lambda a, y: gathered(
        torch.amax, -math.inf, a.transpose(0, 1), y[0] % 7, 7
    ).transpose(0, 1)),
    ("min_at(a, i, 4)", "a i",
     partial(gathered, torch.amin, math.inf, count=4)),
    ("max_at(a[:, 0], i, a)", "a i", lambda a, i: gathered(
        torch.amax, -math.inf, a[:, 0], i, 4
    )),
    ("min_at(3 - i, i, 4)", "i", lambda i: torch.tensor(
        [3, 2, 1, torch.iinfo(torch.long).max]
    )),
    ("max_at(i, i, 4)", "i", lambda i: torch.tensor(
        [0, 1, 2, torch.iinfo(torch.long).min]
    )),
    # 整数だけなら整数のまま選び, 足す
    ("where(a > 0, 1, 0)", "a", lambda a: (a > 0).long()),
    ("where(i > 1, i, -1)", "i", lambda i: torch.tensor([-1, 2, -1, -1])),
    ("where(i > 1, i, 0.5)", "i",
     lambda i: torch.tensor([0.5, 2.0, 0.5, 0.5])),
    ("where(i > 1, 123456789, i)", "i",
     lambda i: torch.tensor([0, 123456789, 1, 1])),
    ("where(i > 1, v[0], i)", "v i", lambda v, i: torch.stack([
        i[0].double(), v[0], i[2].double(), i[3].double()
    ])),
    ("cumsum(i)", "i", lambda i: torch.tensor([0, 2, 3, 4])),
    ("cumsum(y, dim=0)", "y", lambda y: torch.stack([y[0], y[0] + y[1]])),
    ("cumsum(a, dim=0)", "a",
     lambda a: torch.ones(4, 4, dtype=torch.double).tril() @ a),
    ("2 ** where(i > 0, i, -1)", "i",
     lambda i: torch.tensor([0.5, 4.0, 2.0, 2.0])),
    ("where(i > 0, i, 4) ** -1", "i",
     lambda i: torch.tensor([0.25, 0.5, 1.0, 1.0])),
    ("i ** 2", "i", lambda i: i * i),
    ("inv(2 * int(eye(3)))", "", lambda: torch.eye(3) / 2),
    ("a[where(a[:, 0] > 0, 1, 0)]", "a",
     lambda a: a[(a[:, 0] > 0).long()]),
    # 確率
    ("log_softmax(a)", "a", lambda a: a - a.logsumexp(1, keepdim=True)),
    ("log_softmax(a, dim=0)", "a",
     lambda a: a - a.logsumexp(0, keepdim=True)),
    ("cdf(a)", "a", lambda a: torch.distributions.Normal(0, 1).cdf(a)),
    ("logp(L, y)", "L y", picked_logp),
    ("logp(a, i % 3)", "a i",
     lambda a, i: a.log_softmax(1)[torch.arange(4), i % 3]),
    ("kl(L, K, keep)", "L K", masked_kl),
    ("kl(L, K, y >= 0)", "L K", masked_kl),
    ("kl(L, K)", "L K", lambda first, second: torch.nn.KLDivLoss(
        reduction="batchmean", log_target=True
    )(second.reshape(10, 7).log_softmax(-1),
      first.reshape(10, 7).log_softmax(-1))),
    # 行列と空間
    ("cross(a, b)", "a b", lambda a, b: torch.stack([
        a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
        a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    ], 1)),
    ("cross(za, v)", "za v", lambda z, v: torch.linalg.cross(
        z, v.to(z.dtype).expand(4, 3)
    )),
    ("svd(a)[0]", "a", lambda a: torch.linalg.svd(a, False).U),
    ("svd(a)[1]", "a", torch.linalg.svdvals),
    ("svd(a)[2]", "a", lambda a: torch.linalg.svd(a, False).Vh.T),
    ("svd(za)[1]", "za", torch.linalg.svdvals),
    ("abs(svd(za)[0])", "za", lambda z: torch.linalg.svd(z, False).U.abs()),
    ("abs(svd(za)[2])", "za", lambda z: torch.linalg.svd(z, False).Vh.T.abs()),
    ("eigh(sym)[0]", "sym", torch.linalg.eigvalsh),
    ("eigh(sym)[1]", "sym", lambda s: torch.linalg.eigh(s).eigenvectors),
    ("eigh(her)[0]", "her", torch.linalg.eigvalsh),
    ("abs(eigh(her)[1])", "her",
     lambda h: torch.linalg.eigh(h).eigenvectors.abs()),
    ("expm(m)", "m", torch.linalg.matrix_exp),
    ("expm(1j * her)", "her", lambda h: torch.linalg.matrix_exp(1j * h)),
    ("einsum('ij,kj->ik', a, b)", "a b", lambda a, b: a @ b.T),
    ("einsum('ij, j -> i', za, v)", "za v",
     lambda z, v: z @ v.to(z.dtype)),
    ("einsum('bhwc,hw->bc', c, c[0, :, :, 0])", "c",
     lambda c: (c * c[0, :, :, 0][None, :, :, None]).sum((1, 2))),
    ("einsum('ii->', m)", "m", torch.trace),
    # 信号と画像
    ("conv(s, v)", "s v", lambda s, v: s.unfold(1, 3, 1) @ v),
    ("conv(s, v, stride=2, pad=1)", "s v", lambda s, v: torch.conv1d(
        s[:, None], v[None, None], stride=2, padding=1
    )[:, 0]),
    ("conv(zs, zv)", "zs zv", lambda s, v: s.unfold(1, 3, 1) @ v),
    ("conv(g, m, pad=1)", "g m", lambda g, m: torch.conv2d(
        g[:, None], m[None, None], padding=1
    )[:, 0]),
    ("conv(zg, m)", "zg m", lambda g, m: (
        g.unfold(1, 3, 1).unfold(2, 3, 1) * m
    ).sum((-1, -2))),
    ("conv(c, m)", "c m", lambda c, m: (
        c.unfold(2, 3, 1).unfold(3, 3, 1) * m
    ).sum((-1, -2))),
    ("conv(q, w)", "q w", torch.conv1d),
    ("conv(zq, w)", "zq w",
     lambda q, w: torch.conv1d(q, w.to(q.dtype))),
    ("conv(q, zw, stride=3)", "q zw", lambda q, w: torch.einsum(
        "nclk,ock->nol", q.unfold(2, 3, 3).to(w.dtype), w
    )),
    ("conv(Q, W, stride=2, pad=1)", "Q W",
     lambda q, w: torch.conv2d(q, w, stride=2, padding=1)),
    ("stft(s, 8, 4)", "s", spectrum),
    ("stft(s[0], 8, 4)", "s", lambda s: spectrum(s)[0]),
    ("stft(zs, 8, 4)", "zs", lambda s: spectrum(s, False)),
    ("resample(s, p1)", "s p1", grid_sample),
    ("resample(g, p2)", "g p2", grid_sample),
    ("resample(g[0], p2)", "g p2",
     lambda g, p: grid_sample(g[:1].expand(2, 8, 9), p)),
    ("resample(c, p3)", "c p3", grid_sample),
    ("resample(g, reshape(p2[0], 1, 7, 2))", "g p2",
     lambda g, p: grid_sample(g, p[:1].expand(2, 7, 2))),
    ("resample(zg, p2)", "zg p2", lambda g, p: torch.complex(
        grid_sample(g.real, p), grid_sample(g.imag, p)
    )),
]

# 形が違うか使えない書き方と, エラーの文に入る言葉
MISTAKES = [
    ("reshape(a, 5, 2)", "4 × 3、数は 12"), ("reshape(a, 5, -1)", "12 に"),
    ("reshape(a, -1, -1)", "1 か所だけ"), ("reshape(a, 0.5)", "正の整数"),
    ("reshape(a, i)", "正の整数"), ("cat(a, v)", "軸の数をそろえて"),
    ("cat(1, 2)", "stack に書きます"), ("cat(a, m, dim=1)", "4 × 3、3 × 3"),
    ("cat(a, b, dim=2)", "dim= に書いた番号の軸"),
    ("stack(a, m)", "4 × 3、3 × 3"), ("zeros(0)", "正の整数"),
    ("zeros(2, 1.5)", "正の整数"), ("arange(-3)", "正の整数"),
    ("linspace(0, 1, 0)", "正の整数"), ("linspace(v, 1, 5)", "1 つずつ"),
    ("zeros(100000, 100000)", "10,000,000,000 個"),
    ("arange(1e9)", "1,000,000,000 個"), ("linspace(0, 1, 1e9)", "多すぎ"),
    ("one_hot(i, 1e9)", "多すぎ"), ("conv(a, m, pad=100000)", "多すぎ"),
    ("einsum('abc,def,ghi,jkl,mno->abcdefghijklmno', L, L, L, L, L)",
     "多すぎ"),
    ("put(a, 4, 0)", "0 から 3 まで"), ("put(a, i, 0)", "1 つの整数"),
    ("put(a, 0.5, 0)", "整数ではありません"), ("put(a, 0, i)", "4.*3"),
    ("put(2, 0, 1)", "軸のある値"), ("int(za)", "複素数"),
    ("int(a / 0)", "無限大か NaN"), ("int(1e200 * 1e200)", "無限大か NaN"),
    ("a[a[:, 0]]", r"int\( \)"), ("one_hot(a, 3)", r"int\( \)"),
    ("one_hot(i, 2)", r"0 から 1 の範囲.*1 個で、始めは 2.*位置 \[1\] \("),
    ("sum_at(a, -i, 3)", r"0 から 2 の範囲.*3 個で、始めは -2.*\[1\] \("),
    ("max_at(L, y % 7, 6)", r"始めは 6、番号の並びの位置 \[1, 3\] "),
    ("min_at(a, i, stack(1, 2))", r"3 つ目に書いた並びの長さ \(2\) です"),
    ("sum_at(v, i, 3)", "値の形 .3. が、番号の形 .4. .*並べてください。$"),
    ("sum_at(transpose(a), i, 3)", "3 × 4.*先頭の軸に、.*dim= で指定して"),
    ("sum_at(a, i, 3, dim=1)", "4 × 3.*1 番目 .0 から数える. の軸に"),
    ("sum_at(a, i, 3, dim=2)", "dim=2 の軸は.*形は 4 × 3.。"),
    ("sum_at(a, a[:, 0], 3)", "整数でない値か欠損"),
    ("sum_at(a, 2, 3)", "番号の並び"),
    ("sum_at(a, i, 1.5)", "3 つ目 .番号の数. には、正の整数か、長さを"),
    ("max_at(a, i, a[0, 0])", "正の整数か、長さを"),
    ("sum_at(a, i, 1e9)", "多すぎ"),
    ("min_at(za, i, 3)", "複素数の大小"),
    ("a[i + 3]", "番号 5、選ぶ並びの長さ 4.。番号は 0 から 3 まで"),
    ("a[4:][0]", "選ぶ並びの長さ 0.。選ぶ並びに値が 1 つもありません。"),
    ("argmax(L)", r"3 つあります.*最も大きい.*argmax\(logits, dim=-1\)。"),
    ("argmin(a)", r"4 × 3.*最も小さい.*argmin\(x, dim=-1\)。"),
    ("mean(argmax(L) == y)", "dim で書いて"),
    ("argmax(za)", "複素数の大小"), ("argsort(za)", "複素数の大小"),
    ("pick(za)", "複素数の大小"), ("pick(one)", "最後の軸"),
    ("pick(a / 0)", "NaN か無限大"), ("logp(L, i)", "2 × 5"),
    ("logp(L, y + 101)", "0 から 6 の範囲"), ("kl(L, K, i)", "4.*2 × 5"),
    ("cross(i, i)", "3 つの成分"), ("cross(a, m)", "形が合いません"),
    ("svd(v)", "形が合いません"), ("svd(a) + 1", "番号で 1 つを選んで"),
    ("sum(eigh(sym))", "番号で 1 つを選んで"),
    ("sum(svd(reshape(one, 1, 1)))", "番号で 1 つを選んで"), ("eigh(m)", "対称な行列"),
    ("eigh(a)", "形が合いません"), ("eigh(0 / (0 * sym))", "分解できない"),
    ("expm(a)", "形が合いません"), ("einsum('ij,jk->ik', a, b)", "3 と 4"),
    ("einsum('i->i', a)", "軸が 1 つ"), ("einsum('ij->', 2)", "1 つの数"),
    ("conv(a, 2)", "軸のある値"), ("conv(v, m)", "3、w の形は 3 × 3"),
    ("conv(q, Q)", "合いません"), ("conv(a, s[0])", "置ける場所"),
    ("stft(s, 80, 4)", "長すぎ"), ("stft(s, 8, 0)", "正の整数"),
    ("resample(g, p1)", "2 × 8 × 9.*3 × 7 × 1"),
    ("resample(g, p2[0])", "2 × 8 × 9.*7 × 2"),
    ("resample(g, 1)", "軸のある値"), ("resample(g, zg)", "合いません|複素数"),
    ("eigh(stack(1000000 * sym, m))", "対称な行列"),
    ("logp(L, y + 0.5)", "logp の番号に、整数でない値"),
    ("logp(L, 0 / (0 * y))", "logp の番号に、整数でない値か欠損"),
    ("ce(a, i / 2)", "ce の番号に、整数でない値"),
    ("ce(a, za)", "ce の番号に、整数でない値"),
    ("roll(a, 1.5)", "1 つの整数"), ("roll(a, i)", "1 つの整数"),
    ("conv(v, m)", "縦 × 横 なら最後の 2 つの軸"),
    ("chamfer(v, a)", "chamfer には"),
]

# 1,000 個を超える値を作る式と, 超えない式 (作る値の数え方のテストに使う)
SIZES = [
    ("conv", "conv(zeros(1, 1, 3), zeros({}, 1, 1), pad=12)", 40, 30),
    ("conv", "conv(zeros(1, 1, 3, 1), zeros({}, 1, 1, 1), pad=3)", 20, 15),
    ("dist", "dist(zeros({}, 1))", 46, 45),
    ("dist", "dist(zeros({}, 1), zeros(20, 1))", 51, 50),
    ("chamfer", "chamfer(zeros({}, 1), zeros(20, 1))", 51, 50),
    ("nce", "nce(zeros({0}, 2), zeros({0}, 2))", 32, 31),
    ("einsum", "einsum('ab,cd,ac,bd->', zeros({0}, {0}), zeros({0}, {0}), "
               "zeros({0}, {0}), zeros({0}, {0}))", 6, 5),
]


@pytest.mark.parametrize(
    ("text", "names", "wanted"), CASES, ids=[case[0] for case in CASES]
)
def test_value_and_slope(text: str, names: str, wanted: Callable) -> None:
    """
    関数の値, 種類, 勾配が, PyTorch で直接計算したものと同じことを確かめる
    関数

    Parameters
    ----------
    text: str
        式
    names: str
        式が使う値の名前
    wanted: Callable
        同じ値を PyTorch で直接計算する関数

    Returns
    ----------
    None
    """
    found, slopes = [], []
    for compute_value in (
        lambda values: value_at(text, values),
        lambda values: wanted(*(values[name] for name in names.split()))
    ):
        values = samples()
        value = compute_value(values)
        found.append(value.detach())
        leaves = [values[name] for name in names.split()
                  if values[name].requires_grad]
        if value.requires_grad:
            # 要素ごとに違う重みを掛け, 場所の取り違えも見つける
            weight = torch.linspace(1, 2, value.numel(), dtype=torch.double)
            total = (value.reshape(-1) * weight).sum()
            total = total.real + 2 * total.imag if value.is_complex() else (
                total
            )
            slopes.append(torch.autograd.grad(total, leaves))

    assert found[0].dtype == found[1].dtype
    assert found[0].shape == found[1].shape
    assert torch.allclose(*found, atol=1e-9)
    # 整数の値と, 数だけから作った値には勾配が無い
    whole = not (found[0].is_floating_point() or found[0].is_complex())
    assert len(slopes) == (0 if whole or not leaves else 2)
    for given, exact in zip(*slopes):
        assert torch.allclose(given, exact, atol=1e-8)
        assert exact.abs().sum() > 0


@pytest.mark.parametrize("text", [
    *dict.fromkeys(case[0] for case in CASES), "a ** 2", "abs(a) ** b",
    "2 ** where(a > 0, 1, -1)", "max(a, dim=1)", "std(a)", "sort(a)",
    "fft(a)", "roll(a, 1)", "dist(a)", "chamfer(a, b)", "det(m)",
    "logdet(m @ transpose(m))", "nce(a, b)", "ce(a, i % 3)",
    "ce(a, argmax(b, dim=1))", "one_hot(argmax(a, dim=1), 3)",
    "a[argmax(a, dim=1)]", "a * normal(4, 3)", "a * noise(a)",
    "a[randint(4, 2)]", "at(a, a=b)"
])
def test_groups_are_computed_together(text: str) -> None:
    """
    値の違う 3 組を torch.vmap でまとめて計算しても, 値と勾配が 1 組ずつの
    計算と同じことを確かめる関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    None
    """
    shared = {name: value for name, value in samples().items()
              if not value.requires_grad}
    moving = {
        name: torch.stack([value.detach() * rate for rate in (1, 0.8, 1.3)])
        for name, value in samples().items() if value.requires_grad
    }

    def total_of(values: dict) -> torch.Tensor:
        """
        式の値に, 要素ごとに違う重みを掛けて合計する関数

        Parameters
        ----------
        values: dict
            1 組分の値

        Returns
        ----------
        total: torch.Tensor
            合計
        """
        value = torch.as_tensor(value_at(text, {**shared, **values}))
        weight = torch.linspace(1, 2, value.numel(), dtype=torch.double)
        total = (value.reshape(-1) * weight).sum()
        total = total.real + 2 * total.imag if total.is_complex() else total

        return total

    results = []
    for together in (True, False):
        leaves = {name: value.clone().requires_grad_()
                  for name, value in moving.items()}
        totals = torch.vmap(total_of, randomness="same")(
            leaves
        ) if together else torch.stack([
            total_of({name: value[index] for name, value in leaves.items()})
            for index in range(3)
        ])
        slopes = torch.autograd.grad(
            totals.sum(), list(leaves.values()), allow_unused=True
        ) if totals.requires_grad else ()
        results.append([totals, *(
            torch.zeros_like(leaf) if slope is None else slope
            for leaf, slope in zip(leaves.values(), slopes)
        )])
    for one, other in zip(*results):
        assert torch.allclose(one, other, atol=1e-8)


def test_every_new_function_is_compared() -> None:
    """
    画面に出す表の, 形から信号までの全ての関数を, 上の一覧で比べていることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = [
        "reshape", "cat", "stack", "zeros", "arange", "linspace", "one_hot",
        "put", "int", "argmin", "argmax", "argsort", "log_softmax", "logp",
        "cdf", "cross", "svd", "eigh", "expm", "einsum", "conv", "stft",
        "resample", "kl", "sum_at", "min_at", "max_at"
    ]
    compared = " ".join(case[0] for case in CASES)
    for name in names:
        assert name in FUNCTIONS and f"{name}(" in compared, name


@pytest.mark.parametrize(("text", "part"), MISTAKES)
def test_mistakes_are_told(text: str, part: str) -> None:
    """
    引数の間違いを, 直す所の分かる文で断ることを確かめる関数

    Parameters
    ----------
    text: str
        間違えた式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part) as error:
        value_at(text, samples())
    assert str(error.value).endswith("。")
    assert "エラーの文" not in str(error.value)


@pytest.mark.parametrize(("name", "text", "over", "within"), SIZES)
def test_made_values_are_counted(
    name: str, text: str, over: int, within: int,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    渡した値より大きい値を作る関数が, 作る数を上限と比べることを確かめる関数

    Parameters
    ----------
    name: str
        関数の名前
    text: str
        大きさを入れる式
    over: int
        上限を超える大きさ
    within: int
        上限までに収まる大きさ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくするのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.formula.MAX_SIZE", 1000)
    with pytest.raises(FormulaError, match=f"^{name} で作る値が多すぎます"):
        value_at(text.format(over), samples())
    assert value_at(text.format(within), samples()) is not None


@pytest.mark.parametrize(("text", "shapes", "wanted"), [
    ("cat(a, b, dim=1)", [(16, 64, 256, 256)] * 2, (16, 128, 256, 256)),
    ("stack(a, b)", [(16, 64, 256, 256)] * 2, (2, 16, 64, 256, 256)),
    ("conv(a, b, pad=1)", [(32, 3, 256, 256), (64, 3, 3, 3)],
     (32, 64, 256, 256)),
    ("conv(a, b, pad=1)", [(32, 64, 256, 256), (3, 3)], (32, 64, 256, 256)),
    ("resample(a, b)", [(32, 64, 128, 128), (32, 1, 256, 256, 2)],
     (32, 64, 256, 256)),
    ("stft(a, 1024, 256)", [(256, 160000)], (256, 513, 626)),
    ("einsum('bhid,bhjd->bhij', a, b)", [(32, 8, 1024, 64)] * 2,
     (32, 8, 1024, 1024))
])
def test_usual_sizes_of_layers_are_allowed(
    text: str, shapes: list, wanted: tuple
) -> None:
    """
    画像の層でよく使う大きさを, 件数が多いだけで断らないことを確かめる関数

    Parameters
    ----------
    text: str
        式
    shapes: list
        渡す値の形
    wanted: tuple
        計算した値の形

    Returns
    ----------
    None
    """
    values = {name: torch.empty(shape, device="meta")
              for name, shape in zip("ab", shapes)}
    assert value_at(text, values).shape == wanted


def test_whole_labels_of_data_are_accepted() -> None:
    """
    小数の型で届いた整数の番号を, 整数の番号と同じに扱うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = samples()
    for text in ("logp(L, {})", "ce(L, {})"):
        found = value_at(text.format("1.0 * y"), values)
        assert torch.equal(found, value_at(text.format("y"), values))
    assert torch.equal(value_at("roll(a, 4 / 2)", values),
                       value_at("roll(a, 2)", values))


@pytest.mark.parametrize(("text", "part"), [
    ("einsum(a, b)", "'ij,jk->ik' のように"), ("einsum('ij', a)", "のように"),
    ("einsum('ij->i', a, b)", "渡した値は 2 つ"),
    ("einsum('ij->k', a)", "左にある軸"), ("einsum('ij->ii', a)", "1 回ずつ"),
    ("einsum('ij->i', 'a')", "使えません"), ("sum('ij->i')", "使えません"),
    ("conv(a, m, stride=0)", "1 以上の整数"), ("conv(a, m, pad=-1)", "0 以上"),
    ("conv(a, m, pad=0.5)", "0 以上の整数"), ("cat(a, b, dim=i)", "整数を"),
    ("pick(a, 3)", "1 つにして"), ("reshape(a)", "2 つ以上"),
])
def test_mistakes_are_told_before_computing(text: str, part: str) -> None:
    """
    書き方の間違いを, 値を渡す前に断ることを確かめる関数

    Parameters
    ----------
    text: str
        間違えた式
    part: str
        文に含む言葉

    Returns
    ----------
    None
    """
    with pytest.raises(FormulaError, match=part):
        parse_formula(text)


def test_pick_follows_chances() -> None:
    """
    pick が確率のとおりに番号を引き, 桁の大きい logits と選べない番号も扱い,
    勾配を流さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    chance = torch.tensor([0.1, 0.0, 0.6, 0.3])
    logits = chance.log().expand(3, 20000, 4) + 5000
    found = value_at("pick(x)", {"x": logits.clone().requires_grad_()})
    assert found.shape == (3, 20000)
    assert found.dtype == torch.long and not found.requires_grad
    share = found.flatten().bincount(minlength=4) / found.numel()
    assert torch.allclose(share, chance, atol=0.01) and share[1] == 0

    # 引く番号は種だけで決まり, 種を続けて使うと変わる
    scope = Scope({"x": logits}, generator=torch.Generator().manual_seed(0))
    tree = parse_formula("pick(x)")
    assert torch.equal(compute(tree, scope), found)
    assert not torch.equal(compute(tree, scope), found)


def test_masked_rows_get_no_slope() -> None:
    """
    数えない位置の logits へは勾配が流れず, 数える位置が 1 つも無ければ 0 に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in ("sum(logp(L, y))", "kl(K, L, y >= 0)"):
        values = samples()
        value_at(text, values).backward()
        used = values["L"].grad.abs().sum(-1) > 0
        assert torch.equal(used, LABELS >= 0), text
    values = samples()
    for text in ("logp(L, 0 * y - 100)", "kl(L, K, 0 * y)"):
        assert not value_at(text, values).any(), text

    # 数えない位置の値が無限大でも, 結果は有限
    wild = torch.where(LABELS[..., None] < 0, torch.inf, 1.0) * torch.ones(7)
    for text in ("sum(logp(w, y))", "kl(w, w, y >= 0)"):
        value = value_at(text, {"w": wild, "y": LABELS})
        assert value.isfinite(), text


def test_parts_restore_the_matrix() -> None:
    """
    svd と eigh の分けた値から, 式で元の行列に戻せることと, 戻した値の勾配を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name, split, restore in (
        ("a", "svd(a)", "(p[0] * p[1]) @ transpose(p[2])"),
        ("za", "svd(za)", "(p[0] * p[1]) @ transpose(conj(p[2]))"),
        ("sym", "eigh(sym)", "(p[1] * p[0]) @ transpose(p[1])"),
        ("her", "eigh(her)", "(p[1] * p[0]) @ transpose(conj(p[1]))")
    ):
        values = samples()
        parts = value_at(split, values)
        found = value_at(restore, {"p": parts})
        assert torch.allclose(found, values[name]), name
        # 元の値に戻るので, 勾配は行列そのものの勾配と同じ
        slope, = torch.autograd.grad((found.abs() ** 2).sum(), values[name])
        assert torch.allclose(slope, 2 * values[name]), name


def test_resample_is_differentiable_twice() -> None:
    """
    取り出した値を場所で 2 回微分できることと, 番号のとおりの場所では元の値に
    なることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = samples()
    places = torch.tensor([[0, 0], [7, 8], [3, 5]])
    found = value_at("resample(g[0], p)", {**values, "p": places})
    assert torch.equal(found, values["g"][0][places[:, 0], places[:, 1]])

    # 場所の中に格子の値を混ぜると, 2 回目の微分が 0 でなくなる
    assert torch.autograd.gradgradcheck(
        lambda grid, spots: value_at(
            "resample(x, p)", {"x": grid, "p": spots}
        ) ** 2, (values["g"], values["p2"])
    )


def test_unknown_place_is_not_a_number() -> None:
    """
    NaN の場所の値は, 別の場所の値にせず NaN のままにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    places = torch.tensor([[1.0], [torch.nan]])
    found = value_at("resample(x, p)", {"x": torch.arange(4.0), "p": places})
    assert found[0] == 1 and found[1].isnan()


def test_made_values_follow_the_device() -> None:
    """
    数だけから作る値が, ほかの値と同じデバイスになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 計算をせずに形, 種類, デバイスだけを持つ meta を, GPU の代わりに使う
    values = {"a": torch.ones(3, 3, device="meta")}
    for text in ("zeros(3)", "arange(3)", "linspace(0, 1, 3)", "eye(3)",
                 "stack(0, 1, 2)", "reshape(1, 1, 1)", "stack(a, a)",
                 "cat(a, a)", "conv(a, a)", "stft(a, 2, 1)", "svd(a)[1]"):
        assert value_at(text, values).device.type == "meta", text
