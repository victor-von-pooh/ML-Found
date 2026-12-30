# 学習の後に使う値の見本を, 今の画面で見られる図と表にして実験に残す部分. 図に
# するか表にするかは, 1 件分の形から決める (画像は絵, 立体の格子は断面の絵, 信号
# と波形は線の図, 数値が少ないものは表)
import csv
from functools import cached_property
import math
from pathlib import Path
import tempfile
from typing import (
    TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence
)

import numpy as np
import torch

from ml_found.compose.checks import place_name
from ml_found.compose.clouds import save_clouds
from ml_found.compose.labels import (
    first_number, named_values, row_title, table_size
)
from ml_found.compose.photos import Photos, is_field, read_photos
from ml_found.compose.portable import save_formulas
from ml_found.compose.routes import save_routes
from ml_found.compose.slices import is_layered, sheet_rows, sheets_text
from ml_found.compose.solids import save_solid
from ml_found.compose.sounds import save_sounds
from ml_found.compose.spread import moves_text, spots_of
from ml_found.compose.uses import (
    DATA, DRAWN, FIXED, GROUPS, PLACES, Found, Shown, Viewer
)
from ml_found.compose.voxels import save_voxels
from ml_found.experiment.results import save_evaluation, save_sample
from ml_modelcontrol.formula.syntax import FormulaError

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer
    from ml_found.compose.definition import Composition
    from ml_found.experiment import Experiment

# 図にする件の数
PICTURED = 4

# 座標が 1 つの線の図と, 2 つの画像の, 軸 1 つの点の数
LINE_POINTS, GRID_POINTS = 200, 128

# 画像とみなす縦と横の長さの下限と, 表に書く並びの長さと数の上限
IMAGE_SIDE, TABLE_SIDE, TABLE_SIZE = 8, 16, 64

# 図にする 1 つの値の列の数の上限
COLUMNS = 4

# グラフの頂点ごとの値などの, 図にする行の数の上限
GROUP_POINTS = 1_000

# 線の図に残す行の数の上限. ML-Dashboard が評価から読む行の数に合わせる. 超えた行は画
# 面に出ないので, 長い波形の始めだけの図になる
CURVE_ROWS = 2_000

# 0 から 1 の画像とみなす値の下限と上限 (学んだモデルの出力は少しはみ出す). 一番
# 大きい値が LIT より小さいか, 負の値がその UNDER 倍より大きくはみ出すなら, 波の
# 高さのような小さい値とみなす. データセットの説明から数値の場と分かる値には使わ
# ない
BRIGHT, LIT, UNDER = (-0.25, 1.25), 0.5, 0.2

# -1 から 1 の画像とみなす値の大きさの下限と上限と, チャンネルの値の幅がそろってい
# るとみなす, 全体の幅に対する割合の下限. 標準化した画像の 3 つの色は幅がほぼそろ
# い, 横と縦の速さと圧力のような違う量はそろわない
SIGNED, ALIKE = (0.5, 1.25), 0.75

# 全ての件は残していない表の説明に足す文
CUT = "全部で {total:,} 件あるうちの、始めの件だけです。"

# 数の段と並ぶ, 色の付いた段の組の名前 (チャンネルの番号とは重ならない)
COLORED = "色"

# 画像どうしの間の幅と, 小さい画像を引き伸ばすときの 1 辺の目安
GAP, SIDE = 4, 128


class Album:
    # 使う値の見本を, 1 つの実験に残していく部分
    def __init__(
        self, viewer: Viewer, experiment: "Experiment",
        epoch: Optional[int] = None, note: str = ""
    ):
        # 値を計算するものと, 残す先の実験, 結果に使ったエポック, 結果の読み方
        # の文, 今残している使う値の名前を保存
        self.viewer = viewer
        self.experiment = experiment
        self.epoch = epoch
        self.note = note
        self.title = ""

        # 表と図の番号を何から数えるか (答えが 0 から数えた番号になる課題は 0)
        self.first = first_number(viewer.composition.settings["unknowns"])

    def save(self, name: str, label: str) -> None:
        """
        使う値 1 つの見本を残す関数

        Parameters
        ----------
        name: str
            使う値の名前
        label: str
            評価と見本の名前 (英数字だけ. 使う値の名前は画面の見出しと説明に
            書く)

        Returns
        ----------
        None
        """
        self.title = name
        if self.viewer.uses[name].shape:
            self.save_shape(name, label)
            return

        # 1 点の値が図や立体なら, 点ごとの表にすると列が何万にもなるので, 1 件ずつ
        # の値と同じように, 何点かの図を並べる
        found = self.viewer.found(name, PICTURED, lined=True)
        if found.lined and way_of(found.shown[-1].value[0])[0] == "table":
            self.save_places(name, label)
            return
        if found.sizes is not None:
            self.save_groups(found, label)
            return
        savers = {"table": self.save_rows, "curve": self.save_curves,
                  "image": self.save_images, "sheets": self.save_layers,
                  "file": self.save_arrays,
                  "answer": self.save_answer, "whole": self.save_whole}

        # 順番の無い点の集まりは, 番号を横にした線の図の代わりに, 点の位置の図に
        # する
        clouds = save_clouds(self, found, label, formula_text(found), PICTURED)

        # 見せ方と大きさが同じ値を 1 つの図か表にまとめ, 使う値の分から残す
        groups: dict = {}
        for item in reversed(found.shown):
            way = answer_way(item.value) if found.kind == FIXED else (
                way_of(item.value[0])
            )
            groups.setdefault(way, []).insert(0, item)
        for index, (way, shown) in enumerate(groups.items()):
            shown = [item for item in shown
                     if way[0] != "curve" or item.title not in clouds]
            if shown:
                savers[way[0]](found, shown, beside_label(label, index))

    def save_path(self, name: str, label: str) -> None:
        """
        道とみなすと書いた点の並びを, 道の形の図にして残す関数

        Parameters
        ----------
        name: str
            使う値の名前
        label: str
            見本の名前の始め

        Returns
        ----------
        None
        """
        self.title = name
        placed = self.viewer.kind(self.viewer.uses[name].formula) == PLACES
        found = self.viewer.found(name, LINE_POINTS if placed else PICTURED)
        save_routes(self, found, label, formula_text(found), PICTURED)

    def axes_of(self, found: Found, title: str) -> list:
        """
        1 件の値が範囲全体の図になる値の, 図の軸を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        title: str
            図にした値の見出し

        Returns
        ----------
        axes: list
            使う値の axes に書いた軸 (使う値と別の図にした, 横に並べる値では空)
        """
        axes = self.viewer.uses[found.name].axes if (
            title == found.name
        ) else []

        return axes

    def names_of(self, found: Found, title: str) -> Optional[list]:
        """
        値の列に付けた名前を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        title: str
            値の見出し

        Returns
        ----------
        names: Optional[list]
            使う値の columns に書いた名前か, 求める値そのものなら, その columns
            (どちらも無ければ None). 横に並べる値は, 列の意味が違うことがある.
            道の図に重ねる値にだけ, 使う値と同じ名前を付ける
        """
        use, own = self.viewer.uses[found.name], self.unknown_of(
            found, title
        ).get("columns")
        if title == found.name:
            names = use.columns or own
        else:
            names = own or (use.columns if use.path else None)

        return names

    def columns(
        self, found: Found, title: str, value: torch.Tensor, first: int = 1
    ) -> dict[str, torch.Tensor]:
        """
        値を, 付けた名前の列に分ける関数

        Parameters
        ----------
        found: Found
            計算した結果
        title: str
            値の見出し
        value: torch.Tensor
            先頭の軸に件か点が並ぶ値
        first: int = 1
            名前の無い列の番号を何から数えるか

        Returns
        ----------
        columns: dict[str, torch.Tensor]
            列の名前から値
        """
        columns = columns_of(title, value, first, self.names_of(found, title))

        return columns

    def save_shape(self, name: str, label: str) -> None:
        """
        使う値の式が決める立体か平面の形を残す関数

        Parameters
        ----------
        name: str
            使う値の名前
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        found = self.viewer.found(name, PICTURED)
        if self.viewer.is_voxels(found):
            save_voxels(self, found, label, PICTURED)
        else:
            save_solid(self, name, label)

    def save_answer(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        求めた値と決まっている値だけから決まる値と, 全ての件を一度に渡して計算した
        値を, 全ての行の表にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            並べる値 (行の数は同じ)
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        columns: dict = {}
        for item in shown:
            value = item.value.reshape(1) if item.value.ndim == 0 else (
                item.value
            )
            columns.update(self.named_columns(found, item.title, value))
        count = len(next(iter(columns.values())))
        text = formula_text(found, shown[-1].title)
        titles = [item.title for item in shown]
        place = self.source_text(found, titles, count)

        # 求めた値とデータを並べた表は, 1 行が 1 件. 行の意味を取り違えないよう
        # に, 上からの順で並べたことも書く
        matched = self.is_matched(found, count)
        order = "件" if matched else "番号"
        note = f"{place}です。" if place else ""
        if matched:
            note = f"1 行が 1 件です ({place})。"
            if any(found.sources[title] == FIXED for title in titles):
                note += "求めた値も、上から同じ順に並べています。"
        if count >= TABLE_SIDE and len(columns) <= COLUMNS:
            self.save_curve(label, numbered(order, count, {
                name: column.tolist() for name, column in columns.items()
                if isinstance(column, torch.Tensor)
            }, self.first), f"{text} ({place})" if place else text,
                self.draw_of(found))
        # 並べ替えた値などもある表では, 行の名前がどの値のものか分からないので
        # 付けない
        names = self.name_columns(found, columns, count, count) or (
            {} if place and not matched
            else self.row_names(found, titles, columns, count)
        )
        self.save_table(label, numbered(order, count, {**names, **columns},
                                        self.first), f"{text}。{note}")

    @cached_property
    def photos(self) -> Photos:
        """
        値が写真か, 数値の場かの見分け方を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        photos: Photos
            データセットの説明から決めた見分け方
        """
        photos = read_photos(self.experiment)

        return photos

    def looks_of(
        self, found: Found, titles: Iterable[str]
    ) -> dict[str, Optional[bool]]:
        """
        並べる値が, 写真かを返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        titles: Iterable[str]
            並べる値の見出し

        Returns
        ----------
        looks: dict[str, Optional[bool]]
            見出しから, 写真なら True, 数値なら False, 分からなければ None
        """
        looks = {title: self.photos.is_photo(
            found.text if title == found.name else title
        ) for title in titles}

        return looks

    def unknown_of(self, found: Found, title: str) -> Mapping:
        """
        表に並べた値が求める値そのものなら, その設定を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        title: str
            表に並べる値の見出し

        Returns
        ----------
        item: Mapping
            求める値の設定 (求める値を使って計算した値なら空)
        """
        text = found.text if title == found.name else title
        item = self.viewer.composition.settings["unknowns"].get(text, {})

        return item

    def named_columns(
        self, found: Found, title: str, value: torch.Tensor
    ) -> dict[str, Any]:
        """
        値を列に分け, 番号の列の横に, 番号が指すものの名前の列を足す関数

        Parameters
        ----------
        found: Found
            計算した結果
        title: str
            見出し
        value: torch.Tensor
            先頭の軸に行が並ぶ値

        Returns
        ----------
        columns: dict[str, Any]
            列の名前から値 (名前の列は文字の並び)
        """
        item = self.unknown_of(found, title)
        columns: dict[str, Any] = {}
        for name, column in self.columns(found, title, value,
                                         self.first).items():
            columns[name] = column
            columns.update(named_values(item, name, column))

        return columns

    def row_names(
        self, found: Found, titles: Iterable[str], columns: Mapping[str, Any],
        count: int
    ) -> dict[str, list]:
        """
        求める値の行に付けた名前の列を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        titles: Iterable[str]
            表に並べる値の見出し
        columns: Mapping[str, Any]
            表の列
        count: int
            行の数

        Returns
        ----------
        names: dict[str, list]
            見出しから名前 (求める値そのものを並べない表と, 行に名前の無い求める
            値なら空)
        """
        items = [self.unknown_of(found, title) for title in titles]
        names = next((
            {row_title(columns): list(map(str, item["rows"]))}
            for item in items if item.get("rows") is not None
            and table_size(item)[0] == count
        ), {})

        return names

    def name_columns(
        self, found: Found, columns: Mapping[str, Any], count: int,
        total: Optional[int]
    ) -> dict[str, list]:
        """
        使う値の rows に書いた種類の, 行の名前の列を返す関数

        名前が合わなくても, 終わった学習の結果は残す. 並べなかったことはログに
        書く

        Parameters
        ----------
        found: Found
            計算した結果
        columns: Mapping[str, Any]
            表のほかの列
        count: int
            表に並べる行の数
        total: Optional[int]
            途中で切らないときの行の数 (分からなければ None)

        Returns
        ----------
        names: dict[str, list]
            見出しから名前 (rows を書いていないか, 名前が行と合わなければ空)
        """
        uses = self.viewer.composition.settings["uses"]
        key = uses[found.name].get("rows")
        if key is None:
            return {}
        named = self.viewer.row_names.get(key)
        sizes = {len(names) for names in (named or {}).values()}
        if named is None:
            reason = "この種類の名前が、学習に渡されていません。"
        elif any(size < count or total not in (None, size) for size in sizes):
            lines = count if total is None else total
            reason = (f"名前は {max(sizes):,} 個ですが、値は {lines:,} 行です。"
                      "種類を選び直してください。")
        else:
            return {titled(title, columns): list(map(str, names[:count]))
                    for title, names in named.items()}
        self.experiment.logger.warning(
            f"使う値「{found.name}」の表に、rows に書いた「{key}」の名前を並べら"
            f"れませんでした。{reason}"
        )

        return {}

    def draw_of(self, found: Found) -> Optional[str]:
        """
        1 行ごとの値の図の描き方を返す関数

        rows を書いた値 (グラフの頂点や辺ごとの値) は, 番号の隣どうしがグラフの
        中でつながっているとは限らないので, 線で結ばない

        Parameters
        ----------
        found: Found
            計算した結果

        Returns
        ----------
        draw: Optional[str]
            点を線で結ばないなら points
        """
        uses = self.viewer.composition.settings["uses"]
        draw = "points" if uses[found.name].get("rows") else None

        return draw

    def save_whole(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        求めた値から決まる大きい値を, 絵と NumPy の配列にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            残す値 (形は同じ)
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        savers = {"image": self.save_images, "sheets": self.save_sheets}
        listed = found.total == len(shown[-1].value)
        each, whole = (savers.get(way_of(value)[0]) for value in (
            shown[-1].value[0], shown[-1].value
        ))
        if listed and each:
            # 画像 1 枚ごとの値 (潜在変数から戻した画像など) は, 始めの何枚かを
            # 並べる
            each(found, [
                Shown(item.title, item.value[:PICTURED]) for item in shown
            ], f"{label}_picture")
        elif whole:
            whole(
                found, [Shown(item.title, item.value[None]) for item in shown],
                f"{label}_picture"
            )
        self.save_arrays(found, shown, label)

    def save_rows(self, found: Found, shown: list[Shown], label: str) -> None:
        """
        1 件ごとの数値が少ない値を, 1 行が 1 件の表にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            並べる値
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        # 図より多くの件を書くので, 件の数を増やして計算し直す
        titles = [item.title for item in shown]
        found = self.viewer.found(found.name, self.viewer.listed(found))
        if found.sizes is not None:
            # 始めの何件かだけが 1 行の値 (辺が 1 本のグラフなど)
            self.save_groups(found, label)
            return
        shown = [item for item in found.shown if item.title in titles]
        count = min(len(item.value) for item in shown)
        columns: dict = {}
        for item in shown:
            columns.update(self.columns(found, item.title,
                                        item.value[:count], self.first))
        full = self.viewer.full
        total = None if full is None else full.count
        names = self.name_columns(found, columns, count, total)
        if not names and self.viewer.composition.followed:
            # 件と対応する求める値の行に付けた名前も並べる
            names = {title: values[:count] for title, values
                     in self.row_names(found, titles, columns, total).items()}
        place = self.source_text(found, titles, count)
        text = f"{formula_text(found, titles[-1])}。1 行が 1 件です ({place})。"
        cut = DATA in found.sources.values() and count < total
        self.save_table(
            label, numbered("件", count, {**names, **columns}, self.first),
            text + CUT.format(total=total) if cut else text, cut
        )

    def save_groups(self, found: Found, label: str) -> None:
        """
        1 件が何行かになる値 (グラフの頂点ごとの値など) を, 件と番号の付いた表
        と, 始めの何件かの点か線の図にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果 (件ごとの行の数がある)
        label: str
            評価と見本の名前

        Returns
        ----------
        None
        """
        found = self.viewer.found(found.name, GROUPS)
        columns: dict = {}
        for item in found.shown:
            columns.update(self.columns(found, item.title, item.value,
                                        self.first))
        titles = [item.title for item in found.shown]
        count = len(found.shown[-1].value)
        text = formula_text(found)

        # 番号は, 辺の両端に書く頂点の番号と同じく 0 から数える
        sizes = found.sizes
        order = titled(counted("番号", 0), columns)
        places = torch.cat([torch.arange(size) for size in sizes])
        items = self.first + torch.arange(len(sizes)).repeat_interleave(
            torch.tensor(sizes)
        )
        whole = len(sizes) == self.viewer.data.count
        names = self.name_columns(found, columns, count,
                                  sum(sizes) if whole else None)
        table = {titled(counted("件", self.first), columns): items[:count],
                 order: places[:count], **names, **columns}
        place = self.source_text(found, titles, len(sizes))
        notes = [f"1 件 (1 枚のグラフなど) が何行かになります ({place})。"
                 "番号は、件の中の上からの順です。"]
        if not whole:
            notes.append(CUT.format(total=self.viewer.data.count))
        if count < sum(sizes):
            notes.append(f"行が多いので、{sizes[0]:,} 行のうち始めの {count:,} "
                         "行だけを残しています。")
        self.save_table(label, table, f"{text}。{''.join(notes)}",
                        not whole or count < sum(sizes))

        # 点か線の図. 列が多ければ, 使う値を含む後ろの何列か. 辺の両端のような頂点
        # の番号は, ほかの値と縦の軸がそろわないので並べない
        *others, last = found.shown
        lined: dict = {}
        for item in (*(item for item in others
                       if item.title not in self.viewer.data.numbered), last):
            lined.update(self.columns(found, item.title, item.value,
                                      self.first))
        drawn = dict(list(lined.items())[-2 * COLUMNS:])
        called, start = item_names(names, sizes), 0
        for index, size in enumerate(sizes[:PICTURED]):
            lines = {name: column[start:start + size][:GROUP_POINTS]
                     for name, column in drawn.items()}
            start += size
            length = len(lines[next(iter(lines))])
            if length < 2:
                continue
            place = self.source_text(found, titles, 1, index)
            if called:
                place += f"「{called[index]}」"
            cut = f"、始めの {length:,} 行" if length < size else ""
            self.save_curve(f"{label}_{index + 1}", {
                order: list(range(length)),
                **{name: column.tolist() for name, column in lines.items()}
            }, f"{text} ({place}{cut})", self.draw_of(found))

    def save_curves(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        信号や波形になる値を, 1 件ごとの線の図にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            並べる値 (点の数は同じ)
        label: str
            評価の名前

        Returns
        ----------
        None
        """
        titles = [item.title for item in shown]
        for index in range(min(len(item.value) for item in shown)):
            columns: dict = {}
            for item in shown:
                # 長い方の軸を横に並べ, 短い方の軸は線に分ける
                value = item.value[index]
                if value.ndim == 2 and value.shape[0] < value.shape[1]:
                    value = value.T
                columns.update({
                    name: column.tolist() for name, column
                    in self.columns(found, item.title, value,
                                    self.first).items()
                })
            place = self.source_text(found, titles, 1, index)
            text = formula_text(found, titles[-1])
            count = len(next(iter(columns.values())))
            # 1 件の値が座標の範囲全体の値なら, 横軸は番号でなく座標にする
            axes = self.axes_of(found, titles[-1])
            spots = spots_of(axes, count)
            table = numbered("番号", count, columns, self.first) if (
                spots is None
            ) else {titled(axes[0].name, columns): spots, **columns}
            self.save_curve(f"{label}_{index + 1}", table,
                            f"{text} ({place})" if place else text)

    def save_images(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        画像になる値を, 横に件, 縦に値を並べた 1 枚の絵にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            並べる値 (縦と横の長さは同じ)
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        count = min(len(item.value) for item in shown)
        titles = [item.title for item in shown]
        looks = self.looks_of(found, titles)
        values: dict = {}
        for item in shown:
            value, title = item.value[:count].cpu(), item.title
            if value.is_complex():
                value, title = value.abs(), f"{title} (大きさ)"
                looks[title] = looks[item.title]
            values[title] = (
                value[:, None] if value.ndim == 3 else value
            ).float()

        # 色とみなせないチャンネルは, 1 つずつの絵にする. 並べる値どうしを比べら
        # れるように, 同じ数のチャンネルは同じ分け方にして, 同じ番号のチャンネル
        # の明るさをそろえる
        rows: dict = {}
        parts: dict = {}
        for title, value in values.items():
            channels = value.shape[1]
            same = {name: other for name, other in values.items()
                    if other.shape[1:] == value.shape[1:]}
            alike = is_alike([*same.values()],
                             is_field(looks[name] for name in same))
            if channels == 1 or channels == 3 and alike:
                rows[title] = value
                continue
            for channel in range(channels):
                row = f"{title} {channel + self.first}"
                rows[row], looks[row] = value[:, channel, None], looks[title]
                if not alike:
                    parts[row] = str(channel + self.first)
        picture, text = joined_picture(rows, parts, looks)
        place = self.source_text(found._replace(total=0), titles, count)
        if found.kind == FIXED and not found.matched:
            # 1 行が 1 件とは言い切れない値は, 何行目かだけを書く
            place = "" if not found.total or count == 1 else (
                f"1〜{count} 行目" if self.first else f"始めの {count} 行"
            )
        order = f"上から {'、'.join(rows)}。" if len(rows) > 1 else ""
        order += f"左から {place}。" if place else ""
        moves = moves_text(self.axes_of(found, titles[-1]),
                           ("上から下へ", "左から右へ"))
        order += f"1 枚の中では、{moves}" if moves else ""
        self.save_file(
            label, picture, f"{formula_text(found, titles[-1])}。{order}{text}",
            kind="image"
        )

    def save_layers(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        立体の格子になる値を, 断面の絵と NumPy の配列にして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            残す値 (形は同じ)
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        self.save_sheets(found, shown, f"{label}_picture")
        self.save_arrays(found, shown, label)

    def save_sheets(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        断面を横に, 件と値を縦に並べた 1 枚の絵を残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            並べる値 (先頭の軸に件が並び, 1 件の形は同じ)
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        rows, count = sheet_rows(shown, self.first)
        titles = [item.title for item in shown]
        field = is_field(self.looks_of(found, titles).values())
        picture, text = joined_picture(
            rows, looks={title: False for title in rows} if field else None
        )
        order = sheets_text(shown[-1].value.shape[-3], self.first)
        order += f"上から {'、'.join(rows)}。" if len(rows) > 1 else ""

        # 1 行が 1 件とは言い切れない値では, 何の何件目かを書かない
        place = "" if found.kind == FIXED and not found.matched else (
            self.source_text(found._replace(total=0), titles, count)
        )
        order += f"{place}です。" if place else ""
        order += moves_text(self.axes_of(found, titles[-1]),
                            ("断面ごとに", "断面の上から下へ", "左から右へ"))
        self.save_file(
            label, picture, f"{formula_text(found, titles[-1])}。{order}{text}",
            kind="image"
        )

    def save_arrays(
        self, found: Found, shown: list[Shown], label: str
    ) -> None:
        """
        図にも表にもできない形の値を, NumPy の配列のファイルにして残す関数

        Parameters
        ----------
        found: Found
            計算した結果
        shown: list[Shown]
            残す値
        label: str
            見本の名前

        Returns
        ----------
        None
        """
        for index, item in enumerate(reversed(shown)):
            place = self.source_text(found, [item.title], len(item.value))
            text = formula_text(found, item.title)
            shape = " × ".join(map(str, item.value.shape))
            axes = self.axes_of(found, item.title)
            size = item.value.ndim - len(axes)
            moves = moves_text(axes, [f"{size + order + 1} 番目の軸で"
                                      for order in range(len(axes))])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "values.npy"
                np.save(path, item.value.cpu().numpy())
                self.save_file(
                    beside_label(label, index), path,
                    f"{text}。{f'{place}。' if place else ''}{shape} の NumPy "
                    f"の配列 (.npy) です。{moves}"
                )

    def save_places(self, name: str, label: str) -> None:
        """
        座標から決まる値を, 線の図か色の図と, 点ごとの表にして残す関数

        Parameters
        ----------
        name: str
            使う値の名前
        label: str
            評価と見本の名前

        Returns
        ----------
        None
        """
        places = self.viewer.composition.places
        moving = self.viewer.moving(self.viewer.uses[name].formula)
        most = LINE_POINTS if len(moving) == 1 else GRID_POINTS
        points = self.viewer.fitting(name, moving, most)
        found = self.viewer.found(name, points)

        # 点ごとの表 (動かした座標の後に, 値を並べる)
        lines = {
            place if places[place]["size"] == 1 else f"{place} {column + 1}":
            found.rows[place][:, column].cpu() for place, column in found.axes
        }
        values: dict = {}
        for item in found.shown:
            values.update(self.columns(found, item.title, item.value))
        text = formula_text(found) + held_text(places, moving[2:])
        if points < most:
            text += (f"。モデルの計算が重いので、座標ごとに {points} 点だけを計算"
                     "しています")
        self.save_table(f"{label}_values", {**lines, **values},
                        f"{text}。1 行が 1 点です。")

        # 図 (列が多ければ, 使う値を含む後ろの何列か)
        drawn = dict(list(values.items())[-COLUMNS:])
        if len(lines) == 1:
            self.save_curve(label, {
                title: value.tolist()
                for title, value in {**lines, **drawn}.items()
            }, text)
            return
        first, second = lines
        joined = torch.cat([value.float().reshape(points, points)
                            for value in drawn.values()], dim=1)
        # 点の数を減らした図も, ほかの図と同じ大きさにする
        scale = most // points
        joined = joined.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
        held = joined[joined.isfinite()]
        if not len(held):
            raise FormulaError("どの点でも値になりませんでした。")
        low, high = float(held.min()), float(held.max())
        order = f"左から {'、'.join(drawn)}。" if len(drawn) > 1 else ""
        gap = torch.ones(3, most, GAP)
        tiles = heat_map(joined.nan_to_num(low, high, low)).chunk(
            len(drawn), dim=-1
        )
        picture = torch.cat([part for tile in tiles
                             for part in (gap, tile)][1:], dim=-1)
        self.save_file(
            label, picture,
            f"{text}。{order}縦が {first} (上ほど大きい)、横が {second}、明るい"
            f"ほど大きい値です ({low:.3g} から {high:.3g})。", kind="image"
        )

    def save_curve(
        self, label: str, columns: Mapping[str, list], text: str,
        draw: Optional[str] = None
    ) -> None:
        """
        列の並びを, 始めの列を横軸にした線か点の図にして残す関数

        長い並びは, 始めから終わりまで見えるように行を減らす

        Parameters
        ----------
        label: str
            評価の名前
        columns: Mapping[str, list]
            列の名前から値の並び
        text: str
            説明 (「。」で閉じない)
        draw: Optional[str] = None
            点を線で結ばないなら points

        Returns
        ----------
        None
        """
        count = len(next(iter(columns.values())))
        note = self.note
        if count > CURVE_ROWS:
            columns = shortened(columns, CURVE_ROWS // 2)
            note = (f"{count:,} 点を {CURVE_ROWS // 2:,} の区間に分けて、区間ごと"
                    f"の最小と最大を描いています。{note}")
        save_evaluation(
            self.experiment, label, columns, self.viewer.split, kind="curve",
            x=next(iter(columns)), epoch=self.epoch, title=self.title,
            description=f"{text}。{note}" if note else text, draw=draw
        )

    def save_file(
        self, label: str, value: Any, text: str, kind: str = "file",
        partial: bool = False, sample_rate: Optional[int] = None
    ) -> None:
        """
        絵か音かファイルを, 説明と一緒に残す関数

        Parameters
        ----------
        label: str
            見本の名前
        value: Any
            絵か音か, ファイルの場所
        text: str
            説明 (「。」で閉じる)
        kind: str = "file"
            絵なら image, 音なら audio
        partial: bool = False
            始めの件だけを残した表か, 始めの何秒かだけを残した音か
        sample_rate: Optional[int] = None
            音のサンプリング周波数

        Returns
        ----------
        None
        """
        save_sample(self.experiment, label, value, kind=kind,
                    split=self.viewer.split, caption=f"{text}{self.note}",
                    title=self.title, partial=partial,
                    sample_rate=sample_rate)

    def save_table(
        self, label: str, columns: Mapping[str, Any], caption: str,
        partial: bool = False
    ) -> None:
        """
        列の並びを, 表計算のソフトで開ける CSV にして残す関数

        Parameters
        ----------
        label: str
            見本の名前
        columns: Mapping[str, Any]
            列の名前から値の並び
        caption: str
            説明
        partial: bool = False
            始めの件だけを残した表か

        Returns
        ----------
        None
        """
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "values.csv"
            write_csv(path, columns)
            self.save_file(label, path, caption, partial=partial)

    def is_matched(self, found: Found, count: int) -> bool:
        """
        全ての件を一度に渡して計算した値の, 1 行が 1 件かを返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        count: int
            図か表に並べた行の数

        Returns
        ----------
        matched: bool
            1 行が 1 件なら True
        """
        matched = found.matched and count == found.total

        return matched

    def source_text(
        self, found: Found, titles: Iterable[str], count: int,
        index: Optional[int] = None
    ) -> str:
        """
        何の何件目かの文を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        titles: Iterable[str]
            図か表に並べた値の見出し
        count: int
            図か表に並べた件の数
        index: Optional[int] = None
            1 件だけを図にしたときの, 0 から数えた件の番号

        Returns
        ----------
        text: str
            文 (乱数から作った値と, データから決まる値を分けて書く. 座標から決
            まる図なら, 図ごとに動かした座標の値. 件の無い値なら空)
        """
        if found.lined:
            return self.spots_text(found, count, index)

        # 検証やテストの代わりに学習用の件で測ったときは, 学習用と書く
        split, titles = self.viewer.split, list(titles)
        if split in self.viewer.composition.replaced:
            split = "train"
        # 分割に分けずに毎回渡す表には, 分割の名前を付けない
        split = "" if self.viewer.handed is not None else (
            f"{place_name(split)}用の"
        )
        full = self.viewer.full
        total = None if full is None else full.count
        data = joined(split, items_text(count, index, self.first, total))
        made = joined("作った", items_text(count, index, self.first))
        drawn = [title for title in titles if found.sources[title] == DRAWN]
        given = [title for title in titles if found.sources[title] == DATA]
        if found.total and not self.is_matched(found, count):
            # 1 行が 1 件でない表では, どの値にデータを使ったかを書く
            names = "" if len(given) == len(titles) else (
                f"{'、'.join(given)}は、"
            )
            used = joined(split, f"{found.total:,} 件")
            text = f"{names}{used}を全て使って計算した値" if given else ""
        elif not drawn:
            text = data if given else ""
        elif not given:
            text = made
        else:
            text = (f"{'、'.join(drawn)}は{made}、"
                    f"{'、'.join(given)}は{data}")

        return text

    def spots_text(
        self, found: Found, count: int, index: Optional[int] = None
    ) -> str:
        """
        座標から決まる図を並べたときの, 図ごとの座標の値の文を返す関数

        Parameters
        ----------
        found: Found
            計算した結果
        count: int
            並べた図の数
        index: Optional[int] = None
            1 つだけを図にしたときの, 0 から数えた番号

        Returns
        ----------
        text: str
            例: a が 0、0.333、0.667、1 (b が 0.5 のとき) の値 (座標を動かして
            も変わらない図なら空)
        """
        if not found.axes:
            return ""
        places = self.viewer.composition.places
        (name, column), = found.axes
        spots = found.rows[name][:, column].tolist()
        spots = spots[:count] if index is None else [spots[index]]
        moving = self.viewer.moving(self.viewer.uses[found.name].formula)
        title = name if places[name]["size"] == 1 else f"{name} {column + 1}"
        text = (f"{title} が {'、'.join(f'{spot:.3g}' for spot in spots)}"
                f"{held_text(places, moving[1:])} の値")

        return text


def save_uses(
    composition: "Composition", composer: "Composer", loader: Any,
    split: str, epoch: Optional[int] = None, note: str = ""
) -> None:
    """
    学習の後に使う値の見本を, 実験に残す関数 (書いていなければ何もしない)

    Parameters
    ----------
    composition: Composition
        並べた行
    composer: Composer
        学習を終えた Composer
    loader: Any
        測った分割の, 点とデータを順に返すもの
    split: str
        測った分割
    epoch: Optional[int] = None
        結果に使ったエポック
    note: str = ""
        説明に足す, 結果の読み方の文

    Returns
    ----------
    None
    """
    if not composition.settings["uses"]:
        return
    viewer = Viewer(composition, composer.model, loader, split)
    album = Album(viewer, composer.experiment, epoch, note)
    for index, name in enumerate(viewer.uses, 1):
        # 見本を残せなくても, 終わった学習の結果は残す. 式の直す所でない
        # エラー (メモリの不足など) は, 起きた場所もログに書く
        try:
            album.save(name, f"use_{index}")
            save_sounds(album, name, f"use_{index}")
            if viewer.uses[name].path:
                album.save_path(name, f"use_{index}")
        except Exception as error:
            known = isinstance(error, FormulaError)
            reason = error if known else f"{type(error).__name__}: {error}"
            composer.logger.warning(
                f"使う値「{name}」の見本を残せませんでした: {reason}",
                exc_info=not known
            )
    save_formulas(viewer, composer)


def beside_label(label: str, index: int) -> str:
    """
    使う値と別の図か表に分けた値の, 評価と見本の名前を返す関数

    Parameters
    ----------
    label: str
        使う値の評価と見本の名前
    index: int
        何番目の図か表か (0 が使う値)

    Returns
    ----------
    name: str
        名前
    """
    name = label if index == 0 else f"{label}_beside_{index}"

    return name


def items_text(
    count: int, index: Optional[int] = None, first: int = 1,
    total: Optional[int] = None
) -> str:
    """
    どの件かの文を返す関数

    Parameters
    ----------
    count: int
        始めから並べた件の数
    index: Optional[int] = None
        1 件だけのときの, 0 から数えた件の番号
    first: int = 1
        件を何から数えるか. 0 なら, 答えの番号と読み違える「1 件目」を書かない
    total: Optional[int] = None
        データの件の数 (作った値なら None)

    Returns
    ----------
    text: str
        「1〜4 件目」か「全 7 件」のような文
    """
    if first and index is not None:
        text = f"{index + first} 件目"
    elif first:
        text = "1 件目" if count == 1 else f"1〜{count:,} 件目"
    elif index is not None:
        text = f"0 から数えて {index} 番の件"
    elif total is None:
        text = f"{count:,} 件"
    else:
        text = f"{'全' if count == total else '始めの'} {count:,} 件"

    return text


def joined(text: str, items: str) -> str:
    """
    「テスト用の」のような言葉の後に, 件の文をつなぐ関数

    Parameters
    ----------
    text: str
        前に置く言葉 (無ければ空)
    items: str
        件の文

    Returns
    ----------
    joined: str
        つないだ文. 数で始まる文の前だけに空白を入れる
    """
    space = " " if text and items[0].isdigit() else ""

    return f"{text}{space}{items}"


def formula_text(found: Found, title: Optional[str] = None) -> str:
    """
    使う値の名前と式を並べた文を返す関数

    Parameters
    ----------
    found: Found
        計算した結果
    title: Optional[str] = None
        図か表にした値の見出し (None なら使う値)

    Returns
    ----------
    text: str
        文 (使う値と別の図か表にした値は, 何と並べる値かを書く)
    """
    if title not in (None, found.name):
        text = f"{title} (「{found.name}」と並べる値)"
    elif found.name == found.text:
        text = found.name
    else:
        text = f"{found.name} = {found.text}"

    return text


def way_of(value: torch.Tensor) -> tuple:
    """
    1 件分の値の形から, 見せ方を決める関数

    Parameters
    ----------
    value: torch.Tensor
        1 件分の値

    Returns
    ----------
    way: tuple
        image (絵) と縦と横, table (表), curve (線の図) と点の数, sheets (断面
        の絵と NumPy の配列) と形, file (NumPy の配列) と形のどれか. 同じなら
        1 つの図か表に並べられる
    """
    shape = tuple(value.shape)
    # 複素数は, 1 つを実部と虚部の 2 つの列に書く
    size = math.prod(shape) * (1 + value.is_complex())
    longest = max(shape, default=1) * (1 + value.is_complex())
    if len(shape) in (2, 3) and min(shape[-2:]) >= IMAGE_SIDE and (
        len(shape) == 2 or shape[0] <= COLUMNS
    ):
        way = ("image", *shape[-2:])
    elif longest < TABLE_SIDE and size <= TABLE_SIZE:
        way = ("table",)
    elif len(shape) == 1 or len(shape) == 2 and min(shape) < IMAGE_SIDE:
        way = ("curve", max(shape))
    else:
        way = ("sheets" if is_layered(shape) else "file", *shape)

    return way


def answer_way(value: torch.Tensor) -> tuple:
    """
    件の無い値の形から, 見せ方を決める関数

    Parameters
    ----------
    value: torch.Tensor
        求めた値と決まっている値だけから決まる値

    Returns
    ----------
    way: tuple
        answer (表) と行の数か, whole (絵と配列) と形
    """
    if value.ndim > 2 or math.prod(value.shape[1:]) >= TABLE_SIDE:
        way = ("whole", *value.shape)
    else:
        way = ("answer", len(value) if value.ndim else 1)

    return way


def columns_of(
    title: str, value: torch.Tensor, first: int = 1,
    names: Optional[Sequence] = None
) -> dict[str, torch.Tensor]:
    """
    先頭の軸に並んだ値を, 実数の列に分ける関数

    Parameters
    ----------
    title: str
        見出し
    value: torch.Tensor
        先頭の軸に件か点が並ぶ値
    first: int = 1
        列の番号を何から数えるか
    names: Optional[Sequence] = None
        最後の軸の番号の代わりに付ける名前 (数が合わなければ使わない)

    Returns
    ----------
    columns: dict[str, torch.Tensor]
        列の名前から値. 列が 2 つ以上なら番号を付け, 複素数は実部と虚部に
        分ける
    """
    value = value.cpu()
    shape = value.shape[1:]
    if names is not None and len(names) != (shape[-1] if shape else 1):
        names = None
    table = value.reshape(len(value), -1)
    columns = {}
    for index in range(table.shape[1]):
        places = [str(place + first) for place in (
            np.unravel_index(index, shape) if shape else ()
        )]
        if names is not None:
            places = [*places[:-1], str(names[index % len(names)])]
        name = title if table.shape[1] == 1 and names is None else (
            f"{title} {'-'.join(places)}"
        )
        column = table[:, index]
        if column.is_complex():
            columns[f"{name} (実部)"] = column.real
            columns[f"{name} (虚部)"] = column.imag
        else:
            columns[name] = column

    return columns


def titled(name: str, columns: Mapping[str, Any]) -> str:
    """
    番号の列の見出しを, ほかの列と見分けられるようにする関数

    Parameters
    ----------
    name: str
        番号の列の見出し
    columns: Mapping[str, Any]
        ほかの列

    Returns
    ----------
    title: str
        同じ見出しの列があれば, 言葉を足した見出し
    """
    title = f"{name} (上から)" if name in columns else name

    return title


def counted(name: str, first: int) -> str:
    """
    番号の列の見出しに, 0 から数えることを書き足す関数

    Parameters
    ----------
    name: str
        番号の列の見出し
    first: int
        何から数えるか

    Returns
    ----------
    title: str
        見出し (1 から数えるならそのまま)
    """
    title = name if first else f"{name} (0 から)"

    return title


def numbered(
    name: str, count: int, columns: Mapping[str, Any], first: int = 1
) -> dict:
    """
    列の前に, 番号の列を足す関数

    Parameters
    ----------
    name: str
        番号の列の名前 (同じ名前の列があれば, 見分けられるように言葉を足す)
    count: int
        行の数
    columns: Mapping[str, Any]
        列の名前から値の並び
    first: int = 1
        何から数えるか

    Returns
    ----------
    table: dict
        番号の列を足した並び
    """
    title = titled(counted(name, first), columns)
    table = {title: list(range(first, first + count)), **columns}

    return table


def item_names(
    names: Mapping[str, Sequence[str]], sizes: Sequence[int]
) -> list[str]:
    """
    表の行に付けた名前から, 1 件が何行かになる値の件の名前を返す関数

    Parameters
    ----------
    names: Mapping[str, Sequence[str]]
        見出しから, 行ごとの名前. 件の名前 (グラフの名前など) の列は始めにある
    sizes: Sequence[int]
        件ごとの行の数

    Returns
    ----------
    called: list[str]
        件ごとの名前. 名前の列が無いか, 始めの列が件の中で 1 つにそろわなければ
        (辺の始点の名前など) 空
    """
    column, start = next(iter(names.values()), []), 0
    called: list[str] = []
    for size in sizes:
        found = {*column[start:start + size]}
        start += size
        if len(found) != 1:
            return []
        called.append(found.pop())

    return called


def shortened(columns: Mapping[str, list], parts: int) -> dict:
    """
    長い列の並びを, 区間ごとの最小と最大だけに減らす関数

    決まった間隔で行を抜くと, 細かく揺れる波形の高さが変わって見える. 区間ごとの最小と
    最大なら, 全体の形と高さが残る

    Parameters
    ----------
    columns: Mapping[str, list]
        列の名前から値の並び. 始めの列が横軸
    parts: int
        区間の数 (行の数の半分以下)

    Returns
    ----------
    table: dict
        1 つの区間を 2 行にした並び. 横軸は区間の両端で, ほかの列は, 最小と最大を元の
        順に並べる
    """
    axis, *names = columns
    count = len(columns[axis])
    edges = [part * count // parts for part in range(parts + 1)]
    spans = list(zip(edges, edges[1:]))
    table = {axis: [columns[axis][row] for start, stop in spans
                    for row in (start, stop - 1)]}
    for name in names:
        table[name] = []
        for start, stop in spans:
            part = columns[name][start:stop]
            # 計算できなかった値は比べられないので, ほかの値から選ぶ
            rows = [row for row, value in enumerate(part) if value == value]
            ends = sorted((min(rows, key=part.__getitem__),
                           max(rows, key=part.__getitem__))) if rows else (
                [0, 0]
            )
            table[name] += [part[row] for row in ends]

    return table


def write_csv(path: Path, columns: Mapping[str, Any]) -> None:
    """
    列の並びを, 表計算のソフトで開ける CSV に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    columns: Mapping[str, Any]
        列の名前から値の並び

    Returns
    ----------
    None
    """
    texts = [map(number_text, column) for column in columns.values()]

    # 日本語の列の名前を読めるように, 印を付けた UTF-8 で書く
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*texts))


def number_text(value: Any) -> str:
    """
    1 つの数を, 表に書く文字にする関数

    Parameters
    ----------
    value: Any
        1 つの数か, 番号か, 行の名前

    Returns
    ----------
    text: str
        整数と真偽はそのままの数, 小数は計算の精度までの桁, 名前はそのまま
    """
    if isinstance(value, str):
        text = value
    elif isinstance(value, torch.Tensor) and value.is_floating_point():
        digits = 7 if value.dtype != torch.float64 else 15
        text = f"{value.item():.{digits}g}"
        # 探す課題では, 1.59 と渡したデータも倍精度に直すので 1.5900000333786 に
        # なる. 直す前の値と同じなら, 直す前の桁で書く
        if digits == 15 and bool(value == value.float()):
            short = str(np.float32(value.item()))
            # (1e+18 のような書き方は, 大きい整数の桁が落ちるので使わない)
            text = text if "e+" in short else min(text, short, key=len)
    else:
        text = str(int(value))

    return text


def is_alike(values: list[torch.Tensor], field: bool = False) -> bool:
    """
    チャンネルが, 色のように同じ明るさの決め方で描ける値かを返す関数

    Parameters
    ----------
    values: list[torch.Tensor]
        並べて描く (件, チャンネル, 縦, 横) の値. 1 件の形は同じ
    field: bool = False
        数値の場と分かっているか (値の範囲から画像とみなさない)

    Returns
    ----------
    alike: bool
        0 から 1 か, -1 から 1 の画像があるか, どのチャンネルも値の幅が同じほど
        なら True. 違う量が並んでいれば False
    """
    # 学習の足りないモデルの答えははみ出すので, 隣の元の画像で決める
    for value in [] if field else values:
        held = value[value.isfinite()]
        if not len(held):
            continue
        low, high = float(held.min()), float(held.max())
        if is_bright(low, high) or (
            SIGNED[0] <= -low <= SIGNED[1] and SIGNED[0] <= high <= SIGNED[1]
        ):
            return True
    ends = [(float(held.min()), float(held.max())) for held in (
        part[part.isfinite()] for part in torch.cat(values).unbind(1)
    ) if len(held)]
    whole = max((high for _, high in ends), default=0.0) - min(
        (low for low, _ in ends), default=0.0
    )
    alike = all(high - low >= ALIKE * whole for low, high in ends)

    return alike


def is_bright(low: float, high: float, field: bool = False) -> bool:
    """
    0 から 1 の画像とみなす値かを返す関数

    Parameters
    ----------
    low: float
        一番小さい値
    high: float
        一番大きい値
    field: bool = False
        数値の場と分かっているか

    Returns
    ----------
    bright: bool
        明るさを変えずに描くなら True (その範囲で全て同じ値の絵も)
    """
    bright = BRIGHT[0] <= low and high <= BRIGHT[1] and (
        low == high or not field and LIT <= high and -UNDER * high <= low
    )

    return bright


def joined_picture(
    rows: Mapping[str, torch.Tensor],
    parts: Optional[Mapping[str, str]] = None,
    looks: Optional[Mapping[str, Optional[bool]]] = None
) -> tuple:
    """
    同じ大きさの画像を, 縦と横に並べた 1 枚にする関数

    Parameters
    ----------
    rows: Mapping[str, torch.Tensor]
        名前から (件, チャンネル, 縦, 横) の値. 1 つが 1 段になる
    parts: Optional[Mapping[str, str]] = None
        段の名前から, 明るさをそろえる組の名前 (チャンネルの番号). 無い段は, 残
        りの全ての段とそろえる. ただし, 色の付いた段と 1 色の段は, 値の範囲が違
        えば別に決める
    looks: Optional[Mapping[str, Optional[bool]]] = None
        段の名前から, 写真なら True, 数値の場なら False. 無い段は, 値の範囲から
        決める

    Returns
    ----------
    joined: tuple
        (3, 縦, 横) の 0 から 1 の色と, 明るさの決め方の文
    """
    # 写真と深度のように, 色と数の段が並ぶなら, 色の段だけを別の組にする. 0 から
    # 5 の深度に写真の明るさをそろえると, 写真が真っ黒になるため
    shared = parts or {}
    colored = [title for title, value in rows.items()
               if value.shape[1] == 3 and title not in shared]
    parts = {**shared, **(
        {title: COLORED for title in colored} if len(colored) < len(rows)
        else {}
    )}

    # 組ごとに, 黒と白にする値を決める. 0 から 1 の画像と, その範囲で全て同じ値の
    # 絵は明るさを変えない. ほかは, 組の全ての値の幅に合わせる
    groups: dict[str, list] = {}
    states: dict[str, list] = {}
    for title, value in rows.items():
        part = parts.get(title, "")
        groups.setdefault(part, []).append(value.flatten())
        states.setdefault(part, []).append((looks or {}).get(title))
    ends: dict[str, tuple] = {}
    over, lost = "", 0
    for part, given in groups.items():
        values = torch.cat(given)
        held = values[values.isfinite()]
        lost += len(values) - len(held)
        low, high = (float(held.min()), float(held.max())) if len(held) else (
            0.0, 1.0
        )
        if is_bright(low, high, is_field(states[part])):
            if low < 0 or high > 1:
                over = "はみ出した値は黒か白にしています。"
            low, high = 0.0, 1.0
        ends[part] = low, high

    # 範囲が同じなら, 分けて伝えることが無い
    if COLORED in ends and ends[COLORED] == ends.get(""):
        del ends[COLORED]
        parts = shared
    lines = []
    for title, value in rows.items():
        low, high = ends[parts.get(title, "")]
        level = ((value - low) / max(high - low, 1e-12)).nan_to_num(0.0)
        level = level.clamp(0, 1).expand(-1, 3, -1, -1)
        scale = max(1, SIDE // max(level.shape[-2:]))
        level = level.repeat_interleave(scale, -1).repeat_interleave(scale, -2)
        gap = torch.ones(3, level.shape[-2], GAP)
        tiles = [tile for image in level for tile in (gap, image)][1:]
        lines += [torch.ones(3, GAP, sum(tile.shape[-1] for tile in tiles)),
                  torch.cat(tiles, dim=-1)]
    picture = torch.cat(lines[1:], dim=-2)
    if all(value.shape[1] == 3 for value in rows.values()):
        # 色だけの絵に黒と白の値を書くと, 何の話かが分からない. 色を変えずに描い
        # た絵には, 伝えることが無い
        low, high = ends[""]
        text = "" if (low, high) == (0.0, 1.0) else (
            f"赤、緑、青の値は、{low:.3g} を一番暗く、{high:.3g} を一番明るく描い"
            "ています。"
        )
        if over:
            text = "0 から 1 をはみ出した色の値は、0 か 1 にしています。"
    else:
        text = "、".join(
            ("" if not shared and COLORED not in ends
             else f"{part} は" if part else "ほかは")
            + f"黒が {low:.3g}、白が {high:.3g}"
            for part, (low, high) in ends.items() if part != COLORED
        ) + f" です。{over}"
    if shared:
        text = f"明るさはチャンネルごとに合わせ、{text}"
    if COLORED in ends:
        low, high = ends[COLORED]
        text = f"{'、'.join(colored)} は" + (
            "元の明るさのままです。" if (low, high) == (0.0, 1.0)
            else f"黒が {low:.3g}、白が {high:.3g} です。"
        ) + text
    if lost:
        text += f"値にならない所 ({lost:,} か所) は黒にしています。"

    return picture, text


def held_text(
    places: Mapping[str, Mapping], held: Iterable[tuple[str, int]]
) -> str:
    """
    動かさなかった座標を, どの値にしたかの文を返す関数

    Parameters
    ----------
    places: Mapping[str, Mapping]
        座標の名前から範囲
    held: Iterable[tuple[str, int]]
        動かさなかった座標の, 名前と列の番号

    Returns
    ----------
    text: str
        「 (z が 0.5 のとき)」のような文 (全て動かしたなら空)
    """
    texts = [
        f"{name if places[name]['size'] == 1 else f'{name} {column + 1}'} が "
        f"{(places[name]['low'] + places[name]['high']) / 2:g}"
        for name, column in held
    ]
    text = f" ({'、'.join(texts)} のとき)" if texts else ""

    return text


def heat_map(value: torch.Tensor) -> torch.Tensor:
    """
    2 次元の値を, 大きいほど明るい色の画像にする関数

    Parameters
    ----------
    value: torch.Tensor
        縦と横の値

    Returns
    ----------
    image: torch.Tensor
        (3, 縦, 横) の 0 から 1 の色. 上が 1 つ目の座標の大きい側
    """
    from matplotlib import colormaps

    spread = (value.max() - value.min()).clamp(min=1e-12)
    level = ((value - value.min()) / spread).flip(0)
    image = torch.as_tensor(
        colormaps["viridis"](level.numpy())[..., :3], dtype=torch.float32
    ).permute(2, 0, 1)

    return image
