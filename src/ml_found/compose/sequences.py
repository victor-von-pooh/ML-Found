# 長さの違う列 (文の番号の列, 動きの記録など) を, 1 回に渡す中で一番長いもの
# にそろえて渡す部分. 見なくてよい位置の印と, 答えの所だけを数える正解の番号
# も一緒に作る
from typing import Any, Iterable, Mapping, Optional, Union

import torch
from torch import nn

# 数えない位置の番号 (cross entropy と同じ)
IGNORED = -100

# 行の名前の後ろに付けて, 式で使えるようにする名前
MASK, LABELS = "_mask", "_labels"

# 行に書く, データの列の名前の項目. scored は, 答えの番号ごとに, 正解にするな
# ら 1, しないなら 0 を並べた列 (何往復もある会話で, assistant の発言だけを正
# 解にするときなど)
COLUMNS = ("column", "prompt", "answer", "scored")


class Padded:
    def __init__(self, rows: Iterable[torch.Tensor], fill: float = 0):
        # 件ごとの値 (先頭の軸の長さは件ごとに違ってよい) と, 足りない所に
        # 入れる値を保存
        self.rows = list(rows)
        self.fill = fill

    def __len__(self) -> int:
        """
        件数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            件数
        """
        count = len(self.rows)

        return count

    def __getitem__(self, index: Union[torch.Tensor, slice]) -> torch.Tensor:
        """
        選んだ件を, その中で一番長いものにそろえて返す関数

        Parameters
        ----------
        index: Union[torch.Tensor, slice]
            選ぶ件の番号か, 並びの範囲

        Returns
        ----------
        values: torch.Tensor
            (件数, 一番長い長さ, …) の値. 足りない所は後ろに詰める
        """
        rows = self.rows[index] if isinstance(index, slice) else [
            self.rows[item] for item in index.tolist()
        ]
        values = nn.utils.rnn.pad_sequence(rows, batch_first=True,
                                           padding_value=self.fill)

        return values

    def shortest(self) -> torch.Tensor:
        """
        一番短い 1 件を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        values: torch.Tensor
            (1, 長さ, …) の値
        """
        lengths = torch.tensor([len(row) for row in self.rows])
        values = self[lengths.argmin()[None]]

        return values


def sequence_names(sequences: Mapping[str, Mapping]) -> list[str]:
    """
    長さの違う列の行から, 式で使えるようになる名前を返す関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences

    Returns
    ----------
    names: list[str]
        行の名前と, その印と, 正解の番号の名前 (答えの列がある行だけ)
    """
    names = [name + ending for name, item in sequences.items()
             for ending in ("", MASK, *(
                 [LABELS] if item.get("answer") is not None else []
             ))]

    return names


def columns_of(
    sequences: Mapping[str, Mapping], values: Mapping[str, Any]
) -> dict:
    """
    渡したデータの, 長さの違う列を, 式で使う名前の値に替える関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    columns: dict
        名前から, 件の番号で選べる値 (tensor と, グラフなどの入れ物はそのまま)
    """
    columns = {name: value for name, value in values.items()
               if not isinstance(value, (list, tuple))}
    for name, item in sequences.items():
        if item.get("column") is not None:
            rows = [row_of(row) for row in values[item["column"]]]
        else:
            rows, labels = answers_of(values[item["answer"]], *(
                None if item.get(key) is None else values[item[key]]
                for key in ("prompt", "scored")
            ))
            columns[name + LABELS] = Padded(labels, IGNORED)
        columns[name] = Padded(rows)
        columns[name + MASK] = Padded(
            torch.ones(len(row), dtype=torch.long) for row in rows
        )

    return columns


def row_of(row: Any) -> torch.Tensor:
    """
    1 件の列を tensor にする関数

    Parameters
    ----------
    row: Any
        数の並びか tensor

    Returns
    ----------
    value: torch.Tensor
        実数はそのまま, 整数は番号に使える型
    """
    value = torch.as_tensor(row)
    if not value.numel():
        value = value.long()
    if not value.is_floating_point() and not value.is_complex():
        value = value.long()

    return value


def answers_of(
    answers: Iterable[Any], prompts: Optional[Iterable[Any]] = None,
    scored: Optional[Iterable[Any]] = None
) -> tuple[list, list]:
    """
    問いと答えをつなぎ, 次の番号を当てる形にする関数

    モデルの出力の i 番目が, i 番目の正解と比べられるように, 正解を 1 つ前に
    ずらす. 最後の番号の次は無いので, モデルには渡さない

    Parameters
    ----------
    answers: Iterable[Any]
        件ごとの答えの番号の列 (終わりの印も含める)
    prompts: Optional[Iterable[Any]] = None
        件ごとの問いの番号の列 (無ければ, 答えの 2 つ目からを数える)
    scored: Optional[Iterable[Any]] = None
        件ごとの, 答えの番号を正解にするかの印の列 (無ければ, 全て正解にする)

    Returns
    ----------
    rows: list
        モデルに渡す番号の列
    labels: list
        正解の番号の列 (答えでない所と, 印が 0 の所は IGNORED)
    """
    rows, labels = [], []
    answers = list(answers)
    for prompt, answer, marks in zip(
        [()] * len(answers) if prompts is None else prompts, answers,
        [None] * len(answers) if scored is None else scored
    ):
        prompt, answer = row_of(prompt), row_of(answer)
        whole = torch.cat([prompt, answer])
        if marks is not None:
            answer = answer.masked_fill(row_of(marks) == 0, IGNORED)
        label = torch.cat([torch.full_like(prompt, IGNORED), answer])
        rows.append(whole[:-1])
        labels.append(label[1:])

    return rows, labels


def sequence_errors(
    sequences: Mapping[str, Mapping], split: str, values: Mapping[str, Any]
) -> list[str]:
    """
    長さの違う列の行と, 渡したデータの食い違いを返す関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences
    split: str
        分割の名前
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in sequences.items():
        columns = [item[key] for key in COLUMNS if item.get(key) is not None]
        lost = [column for column in columns if column not in values]
        if lost:
            errors.append(
                f"「{name}」に書いた列 {'、'.join(lost)} が、{split} のデータに"
                f"ありません。使える列: {'、'.join(values) or '無し'}。"
            )
            continue
        errors.extend(kind_errors(item, split, values) or (
            length_errors(item, split, values)
        ))

    # 同じ列を 2 つの行で使うと, 同じ文が行の数だけ並ぶ
    errors = list(dict.fromkeys(errors))

    return errors


def loose_errors(
    sequences: Mapping[str, Mapping], columns: Iterable[Mapping[str, Any]]
) -> list[str]:
    """
    どの行にも書いていない, 長さの違う列を伝える関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences
    columns: Iterable[Mapping[str, Any]]
        分割ごとの, 名前を付けたデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空). どの分割にもある列は 1 回だけ
    """
    used = {item.get(key) for item in sequences.values() for key in COLUMNS}
    loose = dict.fromkeys(
        name for values in columns for name, value in values.items()
        if isinstance(value, (list, tuple)) and name not in used
    )
    errors = [
        f"列 {name} を使う行が sequences にありません。行を足すか (例: text: "
        f"{{column: {name}}})、tensor にして渡してください。"
        for name in loose
    ]

    return errors


def kind_errors(
    item: Mapping, split: str, values: Mapping[str, Any]
) -> list[str]:
    """
    並べて渡せない件を伝える関数

    Parameters
    ----------
    item: Mapping
        行の中身
    split: str
        分割の名前
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for key in COLUMNS:
        if key == "scored" or item.get(key) is None:
            continue
        shape = None
        for index, row in enumerate(values[item[key]]):
            try:
                value = row_of(row)
            except (RuntimeError, TypeError, ValueError):
                value = None
            wrong = value is None or not value.ndim

            # 問いと答えは, モデルに番号で渡すトークンの並び
            if key != "column":
                wrong = wrong or value.ndim > 1 or value.dtype != torch.long
                kind = "整数を 1 列に並べたものではありません"
            else:
                kind = ("数の並びではないか、ほかの件と形が違います。違ってよい"
                        "のは、先頭の軸の長さだけです")
                if not wrong and len(value):
                    shape = value.shape[1:] if shape is None else shape
                    wrong = value.shape[1:] != shape
            if wrong:
                errors.append(
                    f"{split} の {item[key]} の {index} 件目 (0 から数える) が、"
                    f"{kind}。文は、tokenizer でトークンの番号の並びにしてから"
                    "渡してください。"
                )
                break
    if item.get("scored") is not None and not errors:
        errors = mark_errors(item, split, values)

    return errors


def mark_errors(
    item: Mapping, split: str, values: Mapping[str, Any]
) -> list[str]:
    """
    正解にする番号の印が, 答えの番号と合わない件を伝える関数

    Parameters
    ----------
    item: Mapping
        行の中身 (答えの列は, 番号の並びと確かめたもの)
    split: str
        分割の名前
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for index, (marks, answer) in enumerate(zip(
        values[item["scored"]], values[item["answer"]]
    )):
        try:
            marks = torch.as_tensor(marks)
        except (RuntimeError, TypeError, ValueError):
            marks = None
        if marks is None or marks.shape != row_of(answer).shape or not (
            (marks == 0) | (marks == 1)
        ).all():
            errors.append(
                f"{split} の {item['scored']} の {index} 件目 (0 から数える) "
                f"が、{item['answer']} の同じ件と同じ長さの、0 と 1 の並びでは"
                "ありません。正解にする番号の所を 1、しない所を 0 にしてくださ"
                "い。"
            )
            break

    return errors


def row_lengths(item: Mapping, values: Mapping[str, Any]) -> list[int]:
    """
    モデルに渡す, 件ごとのトークンの数を返す関数

    Parameters
    ----------
    item: Mapping
        sequences の 1 つの行の中身
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    lengths: list[int]
        長さ. 問いと答えをつなぐ行では, 次の無い最後の 1 つを除く. トークン
        の列でない行 (動きの記録など) では空
    """
    if item.get("column") is not None:
        rows = [row_of(row) for row in values[item["column"]]]
        tokens = all(row.dtype == torch.long and row.ndim == 1 for row in rows)
        return [len(row) for row in rows] if tokens else []
    lengths = [len(row) - 1 for row in values[item["answer"]]]
    if item.get("prompt") is not None:
        lengths = [length + len(row) for length, row in zip(
            lengths, values[item["prompt"]]
        )]

    return lengths


def length_errors(
    item: Mapping, split: str, values: Mapping[str, Any]
) -> list[str]:
    """
    学べない短い件を伝える関数

    Parameters
    ----------
    item: Mapping
        行の中身
    split: str
        分割の名前
    values: Mapping[str, Any]
        名前を付けた 1 つの分割のデータ

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    if item.get("column") is not None:
        empty = [index for index, row in enumerate(values[item["column"]])
                 if not len(row)]
        return [f"{split} の {item['column']} の {empty[0]} 件目 (0 から数え"
                "る) が空です。空の件を除いてください。"] if empty else []
    _, labels = answers_of(values[item["answer"]], *(
        None if item.get(key) is None else values[item[key]]
        for key in ("prompt", "scored")
    ))

    # 答えが空か, 前に何も無い 1 つだけのトークンでは, 予測するものが無い
    short = next((index for index, label in enumerate(labels)
                  if not (label != IGNORED).any()), None)
    if short is None:
        return []
    advice = (
        "空の答えを除き、問いが無い件の答えは 2 トークン以上にしてください。"
        if item.get("scored") is None else
        f"{item['scored']} に 1 が無いか、1 が先頭のトークンにしかありません。"
        "その件を除いてください。"
    )
    errors = [
        f"{split} の {item['answer']} の {short} 件目 (0 から数える) に、予測す"
        f"るトークンがありません。{advice}"
    ]

    return errors


def shape_errors(sequences: Mapping[str, Mapping]) -> list[str]:
    """
    長さの違う列の行の, 書き方の間違いを返す関数

    Parameters
    ----------
    sequences: Mapping[str, Mapping]
        config の compose の sequences

    Returns
    ----------
    errors: list[str]
        直す所の文 (無ければ空)
    """
    errors = []
    for name, item in sequences.items():
        extras = [key for key in ("prompt", "scored")
                  if item.get(key) is not None]
        if (item.get("column") is None) == (item.get("answer") is None):
            errors.append(
                f"「{name}」には、column (そのまま使う列) か answer (答えの列。"
                "前に付ける問いは prompt) のどちらか 1 つを書いてください。"
            )
        elif item.get("column") is not None and extras:
            errors.append(
                f"「{name}」の {' と '.join(extras)} は、answer と一緒に書く項"
                "目です。column の行からは消してください。"
            )

    return errors
