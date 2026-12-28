# 会話 (system, user, assistant の発言の並び) を, モデルの対話の書き方で番号の
# 並びにし, assistant の発言の所だけに正解の印を付ける部分. sequences の行の
# answer と scored に渡す列を作る
import re
from typing import Any, Iterable, Mapping, NamedTuple, Optional

from jinja2 import TemplateError

# 番号の並びにできない会話の理由と, 画面に出す言い方
NUMBER_FAULTS = {
    "mark": "発言の中に、モデルが区切りに使う印と同じ文字がある",
    "refused": "モデルの対話の書き方が受け付けない (system の発言を持てないモデ"
               "ルなど)",
    "joined": "assistant の発言の始まりが、前の改行などとつながって 1 つの"
              "トークンになる",
    "long": "トークンの数が上限を超える"
}


class NumberedConversation(NamedTuple):
    # ids は番号の並び (最後の assistant の発言の, 終わりの印まで), scored は
    # ids と同じ長さの, 正解にする所が 1 の印, answers は assistant の発言ごと
    # の (始まり, 終わり) の位置, fault は使えない理由 (NUMBER_FAULTS のキー.
    # 使えるなら None), cut は上限に入らない後ろの往復を除いたか
    ids: list[int]
    scored: list[int]
    answers: list[tuple[int, int]]
    fault: Optional[str]
    cut: bool


def number_conversations(
    tokenizer: Any, conversations: Iterable[list[Mapping[str, str]]],
    limit: Optional[int] = None, shorten: bool = True
) -> list[NumberedConversation]:
    """
    会話を, モデルの対話の書き方で番号の並びにする関数

    正解の印は, 全ての assistant の発言と, その終わりの印に付ける. 終わりの印
    も学ばせないと, 書き終える所が分からないモデルになる. 対話の書き方が発言
    のすぐ前に足す文字 (空の考えた過程など) も, 書かせるときはモデルが自分で書
    くので, 正解に含める

    Parameters
    ----------
    tokenizer: Any
        対話の書き方 (chat_template) を持つ, Hugging Face の tokenizer
    conversations: Iterable[list[Mapping[str, str]]]
        会話ごとの, role (system, user, assistant) と content の辞書の並び.
        先頭の system を除いて, user と assistant が交互に並ぶもの
    limit: Optional[int] = None
        番号の数の上限 (無ければ, 全て使う)
    shorten: bool = True
        上限より長い会話を, 入る所までの往復に縮めて使うか. False なら使わな
        い (2 つの会話を比べるときに, 片方の終わりだけが変わらないように)

    Returns
    ----------
    numbered: list[NumberedConversation]
        会話ごとの番号の並びと, 正解の印 (使えない会話は空の並びと理由)

    Raises
    ----------
    ValueError
        対話の書き方が無いか, 正解の位置が決められない書き方の場合
    """
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "モデルの tokenizer に、対話の書き方 (chat_template) がありません。"
            "会話を学ばせるには、対話用に調整したモデル (名前に Instruct や "
            "Chat が付くものなど) を選んでください。"
        )
    marks = end_marks(tokenizer)
    numbered = [
        number_conversation(tokenizer, marks, messages, limit, shorten)
        for messages in conversations
    ]

    return numbered


def end_marks(tokenizer: Any) -> re.Pattern:
    """
    モデルが区切りに使う特別なトークンの文字を探す, 正規表現を作る関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer

    Returns
    ----------
    marks: re.Pattern
        どれか 1 つの文字に合う正規表現 (1 つも無ければ, 何にも合わない)
    """
    found = {token.content for token in tokenizer.added_tokens_decoder.values()
             if token.special} | set(tokenizer.all_special_tokens)

    # 1 つの印が別の印の始まりと同じ文字なら, 長い方を先に探す
    listed = sorted(filter(None, found), key=lambda text: (-len(text), text))
    marks = re.compile("|".join(map(re.escape, listed)) or "(?!)")

    return marks


def number_conversation(
    tokenizer: Any, marks: re.Pattern, messages: list[Mapping[str, str]],
    limit: Optional[int], shorten: bool
) -> NumberedConversation:
    """
    会話 1 つを番号の並びにする関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    marks: re.Pattern
        区切りに使う印 (end_marks の値)
    messages: list[Mapping[str, str]]
        発言の並び
    limit: Optional[int]
        番号の数の上限
    shorten: bool
        長い会話を縮めて使うか

    Returns
    ----------
    numbered: NumberedConversation
        番号の並びと, 正解の印
    """
    # 発言の中の同じ文字は, 区切りそのものの番号になってしまう
    if any(marks.search(message["content"]) for message in messages):
        return NumberedConversation([], [], [], "mark", False)
    try:
        texts = part_texts(tokenizer, marks, messages)
    except TemplateError:
        return NumberedConversation([], [], [], "refused", False)

    # 書かせるときは, 発言の始まりまでを番号にしてから続きを選ばせる. 全体を
    # 番号にしたときと区切りの位置が違う会話では, 同じ続きを学べない
    rows = tokenizer(texts, add_special_tokens=False)["input_ids"]
    whole = rows[-1]
    if any(whole[:len(row)] != row for row in rows):
        return NumberedConversation([], [], [], "joined", False)
    answers = [(len(start), len(end))
               for start, end in zip(rows[::2], rows[1::2])]
    kept = [span for span in answers if limit is None or span[1] <= limit]
    if not kept or len(kept) < len(answers) and not shorten:
        return NumberedConversation([], [], [], "long", False)
    ids = whole[:kept[-1][1]]
    scored = [0] * len(ids)
    for start, end in kept:
        scored[start:end] = [1] * (end - start)
    numbered = NumberedConversation(ids, scored, kept, None,
                                    len(kept) < len(answers))

    return numbered


def part_texts(
    tokenizer: Any, marks: re.Pattern, messages: list[Mapping[str, str]]
) -> list[str]:
    """
    会話を, assistant の発言の始まりと終わりまでの文字にする関数

    発言を 1 つずつ足して直した文字が, 全体を 1 回で直した文字の始まりと同じ
    ことを確かめる. 途中の発言から考えた過程を消すなど, 後の発言を足すと前の
    発言を書き換えるモデルでは, 正解の位置が分からず, 書かせるときと違う並び
    を学ぶことになる

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    marks: re.Pattern
        区切りに使う印
    messages: list[Mapping[str, str]]
        発言の並び

    Returns
    ----------
    texts: list[str]
        1 つ目の発言の始まりまで, 1 つ目の発言の終わりまで, 2 つ目の始まりま
        で, … の順の文字 (どれも会話の先頭から)

    Raises
    ----------
    ValueError
        全体を 1 回で直した文字と食い違うか, 発言の一部が消えるか, 終わりの印
        が付かない場合
    """
    places = [place for place, message in enumerate(messages)
              if message["role"] == "assistant"]
    whole = tokenizer.apply_chat_template(messages[:places[-1] + 1],
                                          tokenize=False)
    texts: list[str] = []
    for order, place in enumerate(places, start=1):
        start = tokenizer.apply_chat_template(
            messages[:place], tokenize=False, add_generation_prompt=True
        )
        spoken = tokenizer.apply_chat_template(messages[:place + 1],
                                               tokenize=False)
        if not spoken.startswith(start) or not whole.startswith(start):
            raise ValueError(changed_text(order))

        # 前の発言の後ろから, この発言の終わりの印まで. 対話の書き方は, 発言の
        # 前後の空白だけは除いてよい
        since = len(texts[-1]) if texts else 0
        asked = messages[places[order - 2] + 1:place] if texts else (
            messages[:place]
        )
        for message in asked:
            if message["content"].strip() not in start[since:]:
                raise ValueError(lost_text(message["role"]))
        text = messages[place]["content"].strip()
        found = spoken.find(text, len(start))
        if found < 0:
            raise ValueError(lost_text("assistant"))
        mark = marks.search(spoken, found + len(text))
        if mark is None:
            raise ValueError(
                "モデルの対話の書き方では、assistant の発言の後ろに終わりの印が"
                "付きません。書き終える所を学べないので、別のモデルを選んでくだ"
                "さい。"
            )
        end = spoken[:mark.end()]
        if not whole.startswith(end):
            raise ValueError(changed_text(order))
        texts += [start, end]

    return texts


def changed_text(order: int) -> str:
    """
    対話の書き方が前の発言を書き換えることを伝える文を返す関数

    Parameters
    ----------
    order: int
        食い違った assistant の発言が, 何番目か (1 から数える)

    Returns
    ----------
    text: str
        止める理由と直し方
    """
    text = (
        "モデルの対話の書き方で会話の全体を 1 回で直した並びと、発言を 1 つずつ"
        f"足して直した並びが、{order} 番目の assistant の発言で食い違います。こ"
        "のまま学ばせると、実際に書かせるときとは違う並びを覚えます。途中の発言"
        "を書き換えない対話の書き方のモデル (考えた過程を書かないモデルなど) を"
        "選んでください。"
    )

    return text


def lost_text(role: str) -> str:
    """
    対話の書き方が発言の一部を消すことを伝える文を返す関数

    Parameters
    ----------
    role: str
        発言の役割

    Returns
    ----------
    text: str
        止める理由と直し方
    """
    text = (
        f"モデルの対話の書き方を通すと、{role} の発言の一部が消えるか、別の文字"
        "に変わります。データと違う会話を学ばせることになるので、別のモデルを選"
        "んでください。"
    )

    return text
