# 学習の後に使う値のうち, 音になるものを WAV にして実験に残す部分. 波の図だけでは
# 音の良し悪しが分からないので, もとの音, 求めた音, 比べる音を同じ件で聞けるよう
# にする
from typing import (
    TYPE_CHECKING, Iterator, Mapping, NamedTuple, Optional, Sequence
)

import torch

from ml_found.compose.uses import (
    FIXED, PLACES, TRIED, Found, Part, Shown, Viewer
)
from ml_modelcontrol.formula.syntax import FormulaError, normal_name

if TYPE_CHECKING:
    from ml_found.compose.figures import Album

# 音にする件の数 (波の図と同じ) と, 1 つの値から分ける音の数の上限
HEARD, TRACKS = 4, 4

# 1 つの音に残す長さ (秒) とファイルの大きさ (バイト) の上限. 大きさは, 48 kHz の
# 2 チャンネルの音の 30 秒が収まる数
SECONDS, MOST_BYTES = 30, 6_000_000

# WAV の 1 つのサンプルのバイト数
SAMPLE_BYTES = 2

# 音とみなすサンプル数の下限と, チャンネルの数の上限 (WAV に書ける数)
LEAST_SAMPLES, MOST_CHANNELS = 16, 8

# 座標から決まる音を, 1 回に計算する点の数
POINTS = 16_384

# 何の音か. 並べる順
GIVEN, MADE, OTHER = "もとの音", "求めた音", "比べる音"
ROLES = (GIVEN, MADE, OTHER)


class Track(NamedTuple):
    # 聞く音 1 つ. role は何の音か, title は見出し, source は分ける前の値の見出し,
    # wave は (チャンネル, サンプル) の値, rate はサンプリング周波数
    role: str
    title: str
    source: str
    wave: torch.Tensor
    rate: int


class Known(NamedTuple):
    # サンプリング周波数が分かっている音のデータの, サンプル数とチャンネルの数
    rate: int
    samples: int
    channels: int


def save_sounds(album: "Album", name: str, label: str) -> None:
    """
    使う値と並べる値のうち, 音になるものを件ごとに WAV にして残す関数

    音とみなすのは, サンプリング周波数が分かる値だけ. 使う値の設定の sound に書いた
    数か, サンプル数が同じ音のデータの数を使う

    Parameters
    ----------
    album: Album
        見本を残していく部分
    name: str
        使う値の名前
    label: str
        使う値の評価と見本の名前

    Returns
    ----------
    None
    """
    viewer = album.viewer
    use, known = viewer.uses[name], known_sounds(viewer)
    placed = viewer.kind(use.formula) == PLACES
    if use.shape or use.rate is None and (placed or not known):
        return
    found = timed(viewer, name) if placed else viewer.found(name, HEARD)
    if found.sizes is not None:
        return
    full = width_of(viewer, found.axes[0][0]) if placed else None
    for index, shown in pieces_of(found):
        tracks = tracks_of(viewer, shown, known, album.first)
        # 件の無い値には, 件の番号を付けない
        single = index is None
        save_tracks(
            album, tracks,
            f"{label}_sound" if single else f"{label}_{index + 1}_sound",
            [place_text(album, found, track.source, index)
             for track in tracks],
            full
        )


def place_text(
    album: "Album", found: Found, title: str, index: Optional[int]
) -> str:
    """
    音 1 つが何の何件目かの文を返す関数

    Parameters
    ----------
    album: Album
        見本を残していく部分
    found: Found
        計算した結果
    title: str
        値の見出し
    index: Optional[int]
        0 から数えた件の番号 (件の無い値なら None)

    Returns
    ----------
    text: str
        文 (件の無い値で, 書くことが無ければ空)
    """
    if found.axes:
        return f"{found.axes[0][0]} の 1 を 1 秒とみなした音"
    if index is None:
        return album.source_text(found, [title], 1)
    # 件ごとに求める値は, 横に並べたデータと同じ件
    single, titles = found._replace(total=0), [item.title for item
                                               in found.shown]
    text = album.source_text(single, [title], 1, index) or (
        album.source_text(single, titles, 1, index)
    )

    return text


def known_sounds(viewer: Viewer) -> dict[str, Known]:
    """
    サンプリング周波数が分かっている音のデータを集める関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの

    Returns
    ----------
    known: dict[str, Known]
        データの名前から, サンプリング周波数と形
    """
    tensors = {} if viewer.data is None else viewer.data.tensors
    known = {}
    for name, rate in viewer.composition.sample_rates.items():
        value = tensors.get(name)
        # 件ごとに長さの違う列などは, 1 件の形が決まらない
        if isinstance(value, torch.Tensor) and value.ndim and len(value):
            wave = wave_of(value[0])
            if wave is not None:
                known[name] = Known(rate, wave.shape[1], wave.shape[0])

    return known


def wave_of(value: torch.Tensor) -> Optional[torch.Tensor]:
    """
    1 件分の値を, 音の形にして返す関数

    Parameters
    ----------
    value: torch.Tensor
        1 件分の値

    Returns
    ----------
    wave: Optional[torch.Tensor]
        (チャンネル, サンプル) の値 (音の形でなければ None)
    """
    if value.ndim not in (1, 2) or not value.is_floating_point():
        return None
    wave = value[None] if value.ndim == 1 else value
    # 長い方の軸をサンプルとみなす (波の図と同じ)
    if wave.shape[0] > wave.shape[1]:
        wave = wave.T
    if wave.shape[1] < LEAST_SAMPLES or not (
        1 <= wave.shape[0] <= MOST_CHANNELS
    ):
        wave = None

    return wave


def pieces_of(
    found: Found
) -> Iterator[tuple[Optional[int], list[Shown]]]:
    """
    計算した値を, 1 件ずつに分ける関数

    Parameters
    ----------
    found: Found
        計算した結果

    Returns
    ----------
    pieces: Iterator[tuple[Optional[int], list[Shown]]]
        0 から数えた件の番号 (件の無い値なら None) と, その件の値
    """
    # 件の無い値のうち, 件ごとに求める音は件に分ける. 1 件が 1 つのサンプルの音 (値の
    # 数がデータの件の数と同じ音) は, 全体で 1 つの音
    main = found.shown[-1].value
    listed = found.kind != FIXED or main.ndim > 0 and (
        found.total == len(main) and wave_of(main[0]) is not None
    )
    if found.axes or not listed:
        yield None, found.shown
        return
    for index in range(min(HEARD, *(
        len(item.value) for item in found.shown if item.value.ndim
    ))):
        yield index, [Shown(item.title, item.value[index])
                      for item in found.shown if item.value.ndim]


def tracks_of(
    viewer: Viewer, shown: list[Shown], known: dict[str, Known], first: int
) -> list[Track]:
    """
    1 件分の値から, 聞く音を選ぶ関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    shown: list[Shown]
        1 件分の値 (最後が使う値)
    known: dict[str, Known]
        サンプリング周波数が分かっている音のデータ
    first: int
        チャンネルを何から数えるか

    Returns
    ----------
    tracks: list[Track]
        もとの音, 求めた音, 比べる音の順
    """
    main = shown[-1]
    use, made = viewer.uses[main.title], wave_of(main.value)
    used = viewer.composition.uses(use.formula)
    tracks = []
    for item in shown:
        wave, name = wave_of(item.value), normal_name(item.title)
        if wave is None:
            continue
        same = alike(known, wave)
        rate = shared_rate(same)
        # 設定に書いた数は, 使う値とサンプル数が同じ値にだけ使う
        if use.rate and made is not None and (
            wave.shape[1] == made.shape[1]
        ):
            rate = use.rate
        if item is not main and name in known:
            rate = known[name].rate
        if rate is None:
            continue
        role = MADE if item is main else GIVEN if name in used else OTHER
        if not is_apart(wave, same):
            tracks.append(Track(role, item.title, item.title, wave, rate))
        else:
            tracks.extend(
                Track(role, f"{item.title} {channel + first}", item.title,
                      wave[channel, None], rate)
                for channel in range(min(len(wave), TRACKS))
            )
    tracks.sort(key=lambda track: ROLES.index(track.role))

    return tracks


def alike(known: Mapping[str, Known], wave: torch.Tensor) -> set[Known]:
    """
    サンプル数が同じ音のデータを集める関数

    Parameters
    ----------
    known: Mapping[str, Known]
        サンプリング周波数が分かっている音のデータ
    wave: torch.Tensor
        (チャンネル, サンプル) の値

    Returns
    ----------
    same: set[Known]
        サンプル数が同じデータの, 周波数と形
    """
    same = {data for data in known.values() if data.samples == wave.shape[1]}

    return same


def shared_rate(same: set[Known]) -> Optional[int]:
    """
    同じ長さの音のデータから, 値のサンプリング周波数を決める関数

    Parameters
    ----------
    same: set[Known]
        サンプル数が同じ音のデータ

    Returns
    ----------
    rate: Optional[int]
        サンプリング周波数 (データが無いか, 2 通りあって決められなければ None)
    """
    rates = {data.rate for data in same}
    rate = next(iter(rates)) if len(rates) == 1 else None

    return rate


def is_apart(wave: torch.Tensor, same: set[Known]) -> bool:
    """
    チャンネルを左右の音でなく, 別々の音とみなすかを返す関数

    Parameters
    ----------
    wave: torch.Tensor
        (チャンネル, サンプル) の値
    same: set[Known]
        サンプル数が同じ音のデータ

    Returns
    ----------
    apart: bool
        チャンネルの数が音のデータと違う値 (分けた 2 つの音など) なら True
    """
    apart = len(wave) > 1 and len(wave) not in {
        data.channels for data in same
    }

    return apart


def sound_form(
    viewer: Viewer, name: str, shape: Sequence[int], dtype: str
) -> Optional[dict]:
    """
    使う値を新しいデータで計算したときに, 音として書くための決まりを返す関数

    音とみなす値は, 学習の後に WAV にして残す値と同じ

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前
    shape: Sequence[int]
        1 件の値の形
    dtype: str
        値の型の名前

    Returns
    ----------
    form: Optional[dict]
        rate (サンプリング周波数), axis (1 件の形のうち, サンプルの並ぶ軸),
        apart (チャンネルを別々の音とみなすか). 音にしない値と, 1 行が 1 つの
        サンプルになる, 座標から決まる値は None
    """
    use = viewer.uses[name]
    if use.shape or viewer.kind(use.formula) == PLACES or (
        not dtype.startswith("float")
    ):
        return None
    wave = wave_of(torch.zeros([*shape]))
    if wave is None:
        return None
    same = alike(known_sounds(viewer), wave)
    rate = use.rate or shared_rate(same)
    form = None if rate is None else {
        "rate": rate, "axis": [*shape].index(wave.shape[1]),
        "apart": is_apart(wave, same)
    }

    return form


def save_tracks(
    album: "Album", tracks: list[Track], label: str, places: list[str],
    full: Optional[float] = None
) -> None:
    """
    1 件分の音を, 大きさと長さをそろえて WAV にして残す関数

    Parameters
    ----------
    album: Album
        見本を残していく部分
    tracks: list[Track]
        並べる順の音
    label: str
        見本の名前の始め
    places: list[str]
        音ごとの, 何の何件目かの文 (無ければ空)
    full: Optional[float] = None
        全体の長さ (秒. None なら, 渡した音の長さ)

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        音に nan か無限大の値がある場合
    """
    if not tracks:
        return

    # 長い音は, 比べる音と終わりがずれないように, 全て同じ秒数で切る
    seconds = min(SECONDS, *(
        MOST_BYTES / (SAMPLE_BYTES * len(track.wave) * track.rate)
        for track in tracks
    ))
    waves = [track.wave[:, :int(seconds * track.rate)] for track in tracks]
    peak = max(float(wave.abs().max()) for wave in waves)
    if not all(wave.isfinite().all() for wave in waves):
        raise FormulaError(
            "音の値に nan か無限大があるので、聞ける音にできませんでした。"
        )

    # WAV は -1 から 1 を超えると音が割れる. 別々に小さくすると, 求めた音だけが小
    # さいといった違いが聞こえなくなるので, 全て同じ倍率にする
    scale = 1 / max(1.0, peak)
    shrunk = "" if scale == 1 else (
        f"大きい値で音が割れないように、この件の音を全て {scale:.3g} 倍にしてい"
        "ます。"
    )
    for order, (track, wave, place) in enumerate(
        zip(tracks, waves, places), 1
    ):
        whole = track.wave.shape[1] / track.rate if full is None else full
        partial = wave.shape[1] < track.wave.shape[1]
        cut = (f"長いので、全部で {whole:.3g} 秒あるうちの、始めの "
               f"{seconds:.3g} 秒だけを残しています。")
        length = "" if partial else f"、{whole:.3g} 秒"
        source = f"{place}、" if place else ""
        album.save_file(
            f"{label}_{order}", wave * scale,
            f"{track.role}「{track.title}」({source}{track.rate:,} Hz{length})。"
            f"{cut if partial else ''}{shrunk}",
            kind="audio", partial=partial, sample_rate=track.rate
        )


def width_of(viewer: Viewer, name: str) -> float:
    """
    座標の範囲の幅を返す関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        座標の名前

    Returns
    ----------
    width: float
        幅
    """
    item = viewer.composition.places[name]
    width = float(item["high"]) - float(item["low"])

    return width


def timed(viewer: Viewer, name: str) -> Found:
    """
    時刻の座標から決まる値を, 音のサンプルの時刻ごとに計算する関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    name: str
        使う値の名前 (設定にサンプリング周波数があるもの)

    Returns
    ----------
    found: Found
        計算した結果 (座標の 1 は 1 秒とみなす. 長ければ, 残す長さの分だけ)
    """
    use = viewer.uses[name]
    moving = viewer.moving(use.formula)
    count = round(width_of(viewer, moving[0][0]) * use.rate)
    rows, axes = viewer.grid(moving, count)
    parts = [Part(name, use.formula, PLACES), *viewer.beside(name, PLACES)]
    lines = {part.title: viewer.item_axis(part, rows, TRIED, False)
             for part in parts}
    # 切ったと分かるように, 残す長さより 1 つ多く計算
    count = min(count, int(SECONDS * use.rate) + 1)
    pieces = []
    for start in range(0, count, POINTS):
        stop = min(start + POINTS, count)
        pieces.append(viewer.batched(
            parts, lines,
            {place: row[start:stop] for place, row in rows.items()},
            stop - start
        ))
    main, *others = (
        Shown(piece[0].title, torch.cat([item.value for item in piece]))
        for piece in zip(*pieces)
    )
    found = Found(name, use.formula.text, PLACES, [*others, main],
                  {part.title: part.kind for part in parts}, rows, axes)

    return found


def check_sound(viewer: Viewer, found: Found) -> None:
    """
    音にすると書いた使う値を, 音にできるかを確かめる関数

    Parameters
    ----------
    viewer: Viewer
        使う値を計算するもの
    found: Found
        始めの何件かで計算した結果

    Returns
    ----------
    None

    Raises
    ----------
    FormulaError
        音にできない場合
    """
    value = found.shown[-1].value
    if found.axes:
        width = width_of(viewer, found.axes[0][0])
        rate = viewer.uses[found.name].rate
        if len(found.axes) > 1:
            names = "、".join(name for name, _ in found.axes)
            raise FormulaError(
                f"音にするには、動かす座標を時刻の 1 つだけにしてください (今は "
                f"{names})。ほかの座標は、at(u, x=0.3) のように場所を決めます。"
            )
        if round(width * rate) < LEAST_SAMPLES:
            raise FormulaError(
                f"音にするには、時刻の範囲が短すぎます。座標の 1 を 1 秒とみなし"
                f"て、{LEAST_SAMPLES} 個以上の値を並べられる範囲にしてください。"
            )
        value = torch.zeros(LEAST_SAMPLES, *value.shape[1:])
        waves = [wave_of(value)]
    elif found.sizes is None:
        waves = [wave_of(shown[-1].value) for _, shown in pieces_of(found)]
    else:
        waves = [None]
    if any(wave is None for wave in waves):
        shape = " × ".join(map(str, value.shape[1:])) or "1 つの数"
        raise FormulaError(
            f"音にできるのは、1 件が 長さ か チャンネル × 長さ の実数の値だけです"
            f" (長さは {LEAST_SAMPLES} 以上、チャンネルは {MOST_CHANNELS} まで)。"
            f"この値は、1 件が {shape} です。"
        )
