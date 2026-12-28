# 会話を, モデルの対話の書き方で番号の並びと正解の印に直す部分の確認. 会話は意
# 味の無い短い文字, tokenizer は手元で作った小さなもの
from pathlib import Path
import random
from typing import Any, Optional

import pytest
import torch

from ml_found.compose import definition_errors
from ml_found.compose.conversations import (
    NUMBER_FAULTS, number_conversations
)
from ml_found.compose.sequences import columns_of
from test_compose import evaluation, learn
from test_compose_tuning import EXACT, INPUTS, Reader, WORDS

# 終わりの印の後ろに改行が付き, system をそのまま並べる書き方
LINES = (
    "{% for m in messages %}<|start|>{{ m.role }}\n{{ m.content }}<|end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|start|>assistant\n{% endif %}"
)

# 終わりの印の前に空白が付き, system を初めの user の発言に入れる書き方
WRAPPED = (
    "{% set first = messages[0].content if messages[0].role == 'system' %}"
    "{% for m in messages if m.role != 'system' %}{% if m.role == 'user' %}"
    "<s>[INST] {% if loop.first and first %}<<SYS>>\n{{ first }}\n<</SYS>>"
    "\n\n{% endif %}{{ m.content | trim }} [/INST]{% else %} "
    "{{ m.content | trim }} </s>{% endif %}{% endfor %}"
)

# 書かせないときは, 会話の最後に別の印を足す書き方
CLOSED = LINES + "{% if not add_generation_prompt %}</s>{% endif %}"

# 途中の発言から, 考えた過程を消す書き方
FORGETS = (
    "{% for m in messages %}<|start|>{{ m.role }}\n{{ m.content if loop.last "
    "else m.content.split('</think>')[-1] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant\n{% endif %}"
)

# 最後の発言の前にだけ, 空の考えた過程を足す書き方
THINKS = (
    "{% for m in messages %}<|start|>{{ m.role }}\n{% if loop.last and m.role "
    "== 'assistant' %}<think>\n\n</think>\n\n{% endif %}{{ m.content }}"
    "<|end|>\n{% endfor %}{% if add_generation_prompt %}<|start|>assistant\n"
    "{% endif %}"
)

# system の発言を受け付けない書き方
STRICT = (
    "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}"
    "{% endif %}" + LINES
)


def talk(*texts: str, first: Optional[str] = None) -> list[dict]:
    """
    user から交互に話す会話を作る関数

    Parameters
    ----------
    *texts: str
        発言の文
    first: Optional[str] = None
        先頭に置く system の発言

    Returns
    ----------
    messages: list[dict]
        role と content の辞書の並び
    """
    messages = [] if first is None else [{"role": "system", "content": first}]
    messages += [
        {"role": ("user", "assistant")[place % 2], "content": text}
        for place, text in enumerate(texts)
    ]

    return messages


def small_tokenizer(template: Optional[str]) -> Any:
    """
    続いた文字をまとめて 1 つの番号にする, 小さな tokenizer を作る関数

    Parameters
    ----------
    template: Optional[str]
        対話の書き方

    Returns
    ----------
    tokenizer: Any
        transformers の tokenizer (続いた 2 つの改行も, 1 つの番号になる)
    """
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    core = tokenizers.Tokenizer(tokenizers.models.BPE())
    parts = tokenizers.pre_tokenizers
    core.pre_tokenizer = parts.Sequence([
        parts.Split(tokenizers.Regex(r"\s*[\r\n]+| ?\w+|[^\s\w]+|\s+"),
                    "isolated"),
        parts.ByteLevel(add_prefix_space=False, use_regex=False)
    ])
    core.decoder = tokenizers.decoders.ByteLevel()
    core.train_from_iterator(
        ["user assistant system", "a1 a2 a3 q1 q2", "\n\n", "\n\n"],
        tokenizers.trainers.BpeTrainer(
            vocab_size=400, special_tokens=["<s>", "</s>", "<|start|>",
                                            "<|end|>"],
            initial_alphabet=parts.ByteLevel.alphabet(),
            show_progress=False
        )
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", eos_token="</s>"
    )
    tokenizer.chat_template = template

    return tokenizer


def scored_texts(tokenizer: Any, ids: list, scored: list) -> list[str]:
    """
    正解の印が続いている所ごとに, 番号を文字に戻す関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    ids: list
        番号の並び
    scored: list
        正解の印

    Returns
    ----------
    texts: list[str]
        印の付いた所の文字
    """
    groups: list[list] = []
    for place, (number, mark) in enumerate(zip(ids, scored)):
        if mark and (not place or not scored[place - 1]):
            groups.append([])
        if mark:
            groups[-1].append(number)
    texts = [tokenizer.decode(group) for group in groups]

    return texts


@pytest.mark.parametrize(("template", "answer"), [
    (LINES, "{}<|end|>"), (WRAPPED, " {} </s>"), (CLOSED, "{}<|end|>")
])
@pytest.mark.parametrize("first", [None, "s s"])
def test_only_assistant_is_scored(
    template: str, answer: str, first: Optional[str]
) -> None:
    """
    書き方が違っても, 全ての assistant の発言と終わりの印だけが正解になり,
    ほかの発言も並びに残ることを, 番号を文字に戻して確かめる関数

    Parameters
    ----------
    template: str
        対話の書き方
    answer: str
        正解にする文字の形
    first: Optional[str]
        system の発言

    Returns
    ----------
    None
    """
    tokenizer = small_tokenizer(template)
    texts = ["q1", "a1", "q2 a1", "あ\nい", "q3", "a3  3"]
    messages = talk(*texts, first=first)
    item, = number_conversations(tokenizer, [messages])
    assert item.fault is None and not item.cut
    assert len(item.ids) == len(item.scored)
    expected = [answer.format(text) for text in texts[1::2]]
    assert scored_texts(tokenizer, item.ids, item.scored) == expected
    assert [tokenizer.decode(item.ids[start:end])
            for start, end in item.answers] == expected

    # 全体を 1 回で直した文字の, 最後の終わりの印までと同じ
    whole = tokenizer.apply_chat_template(messages, tokenize=False)
    end = whole.rindex(expected[-1]) + len(expected[-1])
    assert tokenizer.decode(item.ids) == whole[:end]
    assert first is None or first in whole[:end]

    # 書かせるときに読ませる番号の続きが, 正解の番号になる
    for place, (start, _) in zip((1, 3, 5), item.answers):
        asked = tokenizer.apply_chat_template(
            messages[:place - 6], tokenize=False, add_generation_prompt=True
        )
        assert tokenizer(asked, add_special_tokens=False)["input_ids"] == (
            item.ids[:start]
        )


@pytest.mark.parametrize(("template", "messages", "part"), [
    (FORGETS, talk("q1", "x</think>a1", "q2", "a2"), "1 番目の assistant"),
    (FORGETS, talk("q1", "a1", "q2", "x</think>a2", "q3", "a3"),
     "2 番目の assistant"),
    (THINKS, talk("q1", "a1", "q2", "a2"), "1 番目の assistant"),
    (LINES.replace("|start|>assistant", "|start|>assistant\n<think>"),
     talk("q1", "a1"), "1 番目の assistant"),
    (LINES.replace("m.content", "m.content.split('</think>')[-1]"),
     talk("q1", "x</think>a1"), "assistant の発言の一部が消える"),
    (LINES.replace("m.content", "m.content if m.role != 'system'"),
     talk("q1", "a1", first="z z"), "system の発言の一部が消える"),
    (LINES.replace("<|end|>", ""), talk("q1", "a1"), "終わりの印が付きません"),
    (None, talk("q1", "a1"), "対話の書き方 (chat_template) がありません")
])
def test_templates_that_change_talks_stop(
    template: Optional[str], messages: list, part: str
) -> None:
    """
    発言を足すと前の発言を書き換える書き方や, 発言を消す書き方では, 止めるこ
    とを確かめる関数

    Parameters
    ----------
    template: Optional[str]
        対話の書き方
    messages: list
        会話
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError) as error:
        number_conversations(small_tokenizer(template), [messages])
    assert part in str(error.value)


def test_added_thoughts_are_scored() -> None:
    """
    往復が 1 つなら, 書き方が発言の前に足す文字も正解に入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tokenizer = small_tokenizer(THINKS)
    item, = number_conversations(tokenizer, [talk("q1", "a1")])
    assert scored_texts(tokenizer, item.ids, item.scored) == [
        "<think>\n\n</think>\n\na1<|end|>"
    ]


@pytest.mark.parametrize(("template", "messages", "fault"), [
    (LINES, talk("q1", "a1<|end|>"), "mark"),
    (WRAPPED, talk("<s>q1</s>", "a1"), "mark"),
    (LINES, talk("q1", "\na1"), "joined"), (WRAPPED, talk("q1", "\na1"), None),
    (STRICT, talk("q1", "a1", first="s"), "refused"),
    (STRICT, talk("q1", "a1"), None)
])
def test_unusable_talks_have_reasons(
    template: str, messages: list, fault: Optional[str]
) -> None:
    """
    番号の並びにできない会話だけに理由を付け, 残りの会話は使えることを確かめ
    る関数

    Parameters
    ----------
    template: str
        対話の書き方
    messages: list
        会話
    fault: Optional[str]
        理由

    Returns
    ----------
    None
    """
    item, other = number_conversations(small_tokenizer(template), [
        messages, talk("q2", "a2")
    ])
    assert item.fault == fault and bool(item.ids) is (fault is None)
    assert fault is None or fault in NUMBER_FAULTS
    assert other.fault is None and other.ids


def test_long_talks_keep_whole_turns() -> None:
    """
    上限より長い会話は, 入る所までの往復を使い, 最後を assistant の発言で終え
    ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tokenizer = small_tokenizer(LINES)
    texts = ["q1", "a1", "q2", "a2", "q3", "a3"]
    whole, = number_conversations(tokenizer, [talk(*texts)])
    ends = [end for _, end in whole.answers]
    for limit in range(1, len(whole.ids) + 2):
        item, = number_conversations(tokenizer, [talk(*texts)], limit)
        turns = sum(end <= limit for end in ends)
        assert item.fault == (None if turns else "long")
        assert item.answers == whole.answers[:turns]
        assert item.ids == (whole.ids[:ends[turns - 1]] if turns else [])
        assert item.scored == whole.scored[:len(item.ids)]
        assert item.cut is (0 < turns < 3)

        # 縮めないと書いたら, 全体が入る会話だけを使う
        item, = number_conversations(tokenizer, [talk(*texts)], limit, False)
        assert item.fault == (None if turns == 3 else "long")
        assert not item.cut


def test_marks_become_labels() -> None:
    """
    印が 1 の番号だけが, 1 つ前にずらした正解になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tokenizer = small_tokenizer(LINES)
    items = number_conversations(tokenizer, [
        talk("q1", "a1", "q2", "a2"), talk("q3", "a3")
    ])
    values = {"talk": [item.ids for item in items],
              "marks": [item.scored for item in items], "ask": [[5], []]}
    row = {"answer": "talk", "scored": "marks"}
    columns = columns_of({"text": row}, values)
    batch = {name: value[torch.tensor([1, 0])]
             for name, value in columns.items()}
    for place, item in enumerate(reversed(items)):
        count = len(item.ids) - 1
        assert batch["text"][place, :count].tolist() == item.ids[:-1]
        assert batch["text_mask"][place].sum() == count
        assert batch["text_labels"][place].tolist() == [
            number if mark else -100
            for number, mark in zip(item.ids[1:], item.scored[1:])
        ] + [-100] * (batch["text"].shape[1] - count)

    # 問いの列も書いた行では, 問いの後ろの番号に印を当てる
    columns = columns_of({"text": {**row, "prompt": "ask"}}, values)
    first, second = columns["text_labels"].rows
    assert first.tolist() == [
        number if mark else -100
        for number, mark in zip(items[0].ids, items[0].scored)
    ]
    assert len(second) == len(items[1].ids) - 1


@pytest.mark.parametrize(("row", "marks", "part"), [
    ({"answer": "talk", "scored": "marks"}, [[0, 1], [1]],
     "marks の 1 件目 (0 から数える) が、talk の同じ件と同じ長さの"),
    ({"answer": "talk", "scored": "marks"}, [[0, 2], [0, 1]],
     "marks の 0 件目"),
    ({"answer": "talk", "scored": "marks"}, [["x", 1], [0, 1]],
     "marks の 0 件目"),
    ({"answer": "talk", "scored": "marks"}, [[0, 1], [1, 0]],
     "talk の 1 件目 (0 から数える) に、予測するトークンがありません。marks "
     "に 1 が無いか"),
    ({"column": "talk", "scored": "marks"}, [[0, 1], [0, 1]],
     "「text」の scored は、answer と一緒に書く項目です"),
    ({"answer": "talk", "scored": "lost"}, [[0, 1], [0, 1]],
     "書いた列 lost が、train のデータにありません")
])
def test_mistakes_of_marks_are_told(
    row: dict, marks: list, part: str
) -> None:
    """
    印の列の間違いを, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    row: dict
        sequences の行
    marks: list
        印の列
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    values = {"talk": [[1, 2], [3, 4]], "marks": marks}
    errors = definition_errors({
        "sequences": {"text": row}, "models": {"lm": {"inputs": INPUTS}},
        "terms": {"次": {"formula": "ce(lm, text_labels)"}}
    }, {"lm": Reader()}, {"train": values, "valid": values})
    assert sum(part in error for error in errors) == 1, errors


def test_same_column_is_told_once() -> None:
    """
    同じ列を 2 つの行で使っても, 同じ間違いの文を 1 回だけ伝えることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {"ask": [[1], ["x"]], "good": [[2], [3]], "bad": [[3], [2]]}
    errors = definition_errors({
        "sequences": {"win": {"prompt": "ask", "answer": "good"},
                      "lose": {"prompt": "ask", "answer": "bad"}},
        "models": {"lm": {}}, "terms": {"差": {"formula": "ce(lm, win_labels)"}}
    }, {"lm": Reader()}, {"train": values, "valid": values})
    assert len(errors) == 1 and "ask の 1 件目" in errors[0]


def test_talks_are_learned_only_by_answers(tmp_path: Path) -> None:
    """
    user の発言が乱数でも, 途中の答えと最後の答えの両方を当てられるようになる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dice, tensors = random.Random(0), {}
    for split, count in {"train": 2048, "valid": 128, "test": 128}.items():
        rows, marks = [], []
        for _ in range(count):
            row, mark = [], []
            for _ in range(dice.randint(1, 3)):
                digit = dice.randrange(10)

                # 数字を 1 つ聞き, 区切りの後に同じ数字と終わりの印を答える
                row += [digit, WORDS - 2, digit, WORDS - 1]
                mark += [0, 0, 1, 1]
            rows.append(row)
            marks.append(mark)
        tensors[split] = {"talk": rows, "marks": marks}
    _, run_dir = learn(tmp_path, {
        "sequences": {"text": {"answer": "talk", "scored": "marks"}},
        "models": {"lm": {"inputs": INPUTS}},
        "terms": {"正解": {"formula": "ce(lm, text_labels)"}},
        "measures": {"答え": {
            "formula": EXACT.format("lm", "text_labels"), "better": "higher"
        }}
    }, {"lm": Reader(32)}, tensors=tensors, epochs=6, rate=1e-2)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["答え"] > 0.99, row
