# 既製の言語モデルの調整に使う行 (長さの違う列, LoRA, LoRA を切った同じモデル,
# 値の作り替え) の確認. モデルは手元で作った小さなもの, データは数字の規則から
# 作ったもの
import copy
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Callable, Optional
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from ml_found.compose import Composition, definition_errors
from ml_found.compose.definition import joint_of
from ml_found.compose.sequences import columns_of
from ml_found.compose.tuning import (
    WithoutLora, add_lora, length_limit, lora_layers, merged_lora
)
from ml_found.training import load_trained_weights
from ml_modelcontrol.formula.compute import Formula
from test_compose import evaluation, learn, solution
from test_requirements import hide_modules

# 数字のほかの番号 (問いの終わり, 答えの終わり)
ASK, END = 10, 11
WORDS = 12

# 答えの全ての番号を, 1 つも違わずに選ぶ割合. 前の番号が全て正しいときに次も
# 正しく選ぶので, 1 つずつ書かせたときに同じ答えになる割合と同じ
EXACT = ("mean(min(where({1} >= 0, argmax({0}, dim=-1) == {1}, 1), "
         "dim=1))")

# モデルの引数の名前と, 渡す値
INPUTS = {"input_ids": "text", "attention_mask": "text_mask"}
TEXT = {"text": {"prompt": "ask", "answer": "say"}}


class Reader(nn.Module):
    # 前の番号だけから次を当てる, transformers を使わない小さなモデル. 引数の
    # 順と名前が, 渡す順と違っても合うことを確かめるために, 印を先に受け取る
    def __init__(self, width: int = 16):
        # 親クラスのコンストラクタを呼び出す
        super(Reader, self).__init__()

        # 層の定義
        self.table = nn.Embedding(WORDS, width)
        self.memory = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(width, WORDS)

    def forward(
        self, attention_mask: torch.Tensor, input_ids: torch.Tensor
    ) -> dict:
        """
        番号ごとの次の番号の点を計算する関数

        Parameters
        ----------
        attention_mask: torch.Tensor
            使う位置の印
        input_ids: torch.Tensor
            番号の列

        Returns
        ----------
        outputs: dict
            点と, 式では使えない途中の計算 (既製のモデルと同じ形)
        """
        inputs = self.table(input_ids) * attention_mask[..., None]
        values, last = self.memory(inputs)
        outputs = {"logits": self.head(self.drop(values)), "cache": [last]}

        return outputs


def questions(
    count: int, seed: int, answer: Callable[[int, random.Random], list],
    **more: Callable[[int, random.Random], list]
) -> dict:
    """
    長さの違う数字の並びと, 最後の数字を答える列を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        種
    answer: Callable[[int, random.Random], list]
        最後の数字から, 答えの番号の列を作る関数
    more: Callable[[int, random.Random], list]
        ほかの答えの列

    Returns
    ----------
    columns: dict
        ask と say と, 足した列
    """
    dice = random.Random(seed)
    asks = [[dice.randrange(10) for _ in range(dice.randint(2, 6))]
            for _ in range(count)]
    columns = {
        "ask": [[*digits, ASK] for digits in asks],
        **{name: [[*write(digits[-1], dice), END] for digits in asks]
           for name, write in {"say": answer, **more}.items()}
    }

    return columns


def split_questions(count: int, **answers: Callable) -> dict:
    """
    学習, 検証, テストの 3 つの分割を作る関数

    Parameters
    ----------
    count: int
        学習の件数
    answers: Callable
        列の名前から, 答えを作る関数

    Returns
    ----------
    tensors: dict
        分割の名前から列
    """
    tensors = {
        split: questions(size, seed, **answers)
        for seed, (split, size) in enumerate(
            {"train": count, "valid": 64, "test": 64}.items()
        )
    }

    return tensors


def tiny(width: int = 64, layers: int = 2, seed: int = 0) -> nn.Module:
    """
    重みを乱数で決めた, transformers の小さな言語モデルを作る関数

    Parameters
    ----------
    width: int = 64
        隠れ層の大きさ
    layers: int = 2
        層の数
    seed: int = 0
        種

    Returns
    ----------
    network: nn.Module
        モデル (入力の埋め込みと最後の層が, 同じ重みを使う)
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    network = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=WORDS, hidden_size=width, intermediate_size=2 * width,
        num_hidden_layers=layers, num_attention_heads=4,
        max_position_embeddings=32, tie_word_embeddings=True,
        pad_token_id=END, bos_token_id=None, eos_token_id=END
    ))

    return network


@pytest.fixture(scope="module")
def before(tmp_path_factory: pytest.TempPathFactory) -> nn.Module:
    """
    最後の数字を, 1 回か 2 回のどちらかで答えるモデル (調整の前のモデル) を
    作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    network: nn.Module
        モデル (使う側で複製する)
    """
    network = tiny()
    tensors = split_questions(
        4096, answer=lambda digit, dice: [digit] * dice.randint(1, 2)
    )
    composer, _ = learn(
        tmp_path_factory.mktemp("before"), {
            "sequences": TEXT, "models": {"lm": {"inputs": INPUTS}},
            "terms": {"次の番号": {"formula": "ce(lm, text_labels)"}}
        }, {"lm": network}, tensors=tensors, epochs=5, rate=3e-3, settle=True
    )
    network = composer.model.networks["lm"].eval()

    return network


def written(network: nn.Module, ask: list) -> list:
    """
    一番出やすい番号を 1 つずつ書かせた答えを返す関数

    Parameters
    ----------
    network: nn.Module
        言語モデル
    ask: list
        問いの番号の列

    Returns
    ----------
    answer: list
        答えの番号の列
    """
    network.eval()
    ids = torch.tensor([ask])
    outputs = network.generate(ids, attention_mask=torch.ones_like(ids),
                               max_new_tokens=6, do_sample=False)
    answer = outputs[0, len(ask):].tolist()

    return answer


def test_sequences_are_padded_with_masks_and_labels() -> None:
    """
    長さの違う問いと答えが, 1 つ前にずらした正解と印になり, そろえても 1 件
    ずつ計算した値と変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {"ask": [[1, 2], [3], []], "say": [[4, 5], [6], [7, 8, 9]],
              "path": [torch.rand(3, 2), torch.rand(1, 2), torch.rand(2, 2)],
              "x": torch.rand(3, 4)}
    columns = columns_of({**TEXT, "move": {"column": "path"}}, values)
    batch = {name: value[torch.tensor([1, 0, 2])]
             for name, value in columns.items()}
    assert batch["text"].tolist() == [[3, 0, 0], [1, 2, 4], [7, 8, 0]]
    assert batch["text_mask"].tolist() == [[1, 0, 0], [1, 1, 1], [1, 1, 0]]
    assert batch["text_labels"].tolist() == [
        [6, -100, -100], [-100, 4, 5], [8, 9, -100]
    ]
    assert batch["move"].shape == (3, 3, 2)
    assert batch["move_mask"].tolist() == [[1, 0, 0], [1, 1, 1], [1, 1, 0]]
    assert torch.equal(batch["move"][1], values["path"][0])
    assert torch.equal(batch["x"][0], values["x"][1])

    # まとめて計算した 1 件ごとの値と, 1 件ずつ計算した値
    definition = {
        "sequences": TEXT, "models": {"lm": {"inputs": INPUTS}},
        "terms": {"次": {"formula": "ce(lm, text_labels)"}}
    }
    network = Reader().eval()
    rows = {key: values[key] for key in ("ask", "say")}
    assert definition_errors(definition, {"lm": network}, {
        "train": rows, "valid": rows
    }) == []
    composition = Composition(definition)
    joint = joint_of(composition, {"lm": network}, 0)
    row = Formula("mean(logp(lm, text_labels))", ("lm",))
    whole = row.value(composition.scope(joint, batch))
    alone = [row.value(composition.scope(joint, {
        name: value[torch.tensor([index])] for name, value in columns.items()
    })) for index in range(3)]
    assert torch.allclose(whole, sum(alone) / 3, atol=1e-6)


def counted(
    batch: dict, networks: dict, generator: Optional[torch.Generator]
) -> dict:
    """
    1 件ごとの列の長さを足す関数

    Parameters
    ----------
    batch: dict
        1 歩分の値
    networks: dict
        名前ごとのモデル (使わない)
    generator: Optional[torch.Generator]
        乱数生成器 (使わない)

    Returns
    ----------
    made: dict
        長さを足した値
    """
    made = {**batch, "length": batch["text_mask"].sum(1).float()}

    return made


def test_measures_use_all_rows_of_uneven_sequences(tmp_path: Path) -> None:
    """
    長さの違う列を何件かずつに分けて測っても, 測る式の値が, 1 件ずつ計算して
    全件を合わせた値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    network, sums = Reader(), "logp(lm, text_labels)"
    definition = {
        "sequences": TEXT, "models": {"lm": {"inputs": INPUTS}},
        "terms": {"次": {"formula": "ce(lm, text_labels)"}},
        "measures": {
            "番号ごと": {"formula": "ce(lm, text_labels)"},
            "一番悪い答え": {"formula": f"max(-{sums})"},
            "ばらつき": {"formula": f"std({sums})"},
            "長さとの積": {"formula": f"mean({sums} * length)"}
        }
    }
    tensors = split_questions(
        128, answer=lambda digit, dice: [digit] * dice.randint(1, 5)
    )
    columns = columns_of(TEXT, tensors["test"])
    _, run_dir = learn(tmp_path, definition, {"lm": network},
                       tensors=tensors, epochs=1, remake=counted)
    found = evaluation(run_dir, "measures")["rows"][0]

    # 1 件ずつ計算した, 答えの対数尤度, 数える番号の数, 列の長さ
    composition, network = Composition(definition), network.eval()
    joint = joint_of(composition, {"lm": network}, 0)
    row, rows = Formula(f"mean({sums})", ("lm",)), []
    for index in range(64):
        batch = {name: value[torch.tensor([index])]
                 for name, value in columns.items()}
        rows.append([
            float(row.value(composition.scope(joint, batch)).detach()),
            float((batch["text_labels"] != -100).sum()),
            float(batch["text_mask"].sum())
        ])
    scores, counts, lengths = torch.tensor(rows).T
    assert len(set(lengths.tolist())) > 5
    wanted = {
        "番号ごと": -scores.sum() / counts.sum(), "一番悪い答え": -scores.min(),
        "ばらつき": scores.std(), "長さとの積": (scores * lengths).mean()
    }
    for name, value in wanted.items():
        assert found[name] == pytest.approx(float(value), rel=1e-4), name

    # 件ごとに長さの違う値を全件つなげる式は, 学習の前に直し方を伝える.
    # 始めと最後の回の長さが同じでも見つける
    definition["measures"] = {
        "ばらつき": {"formula": "std(argmax(lm, dim=-1) * 1.0)"}
    }
    long = [[1] * 7, [2] * 7]
    for part in ("valid", "test"):
        for name in ("ask", "say"):
            tensors[part][name] = [*long, *tensors[part][name], *long]
    errors = definition_errors(definition, {"lm": network}, tensors)
    assert len(errors) == 1 and "1 件に 1 つの値にしてから" in errors[0]


@pytest.mark.parametrize("name", ["text_mask", "length"])
def test_slope_of_uneven_values_is_told(name: str) -> None:
    """
    長さの違う列と, 値を作り替える関数が足した値を座標で微分すると, 0 として
    進めずに, 変わり方が分からないことを伝えるのを確かめる関数

    Parameters
    ----------
    name: str
        微分する値の名前

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "sequences": TEXT,
        "models": {"u": {"inputs": ["x"]}},
        "terms": {"式": {
            "formula": f"mean((u(x) * d(mean({name} * 1.0), x) + u(x))^2)"
        }}
    }
    tensors = split_questions(16, answer=lambda digit, dice: [digit])
    errors = definition_errors(definition, {"u": nn.Linear(1, 1)}, tensors,
                               remake=counted)
    assert len(errors) == 1 and f"{name} はデータの列なので" in errors[0]


def test_answer_form_is_learned(tmp_path: Path, before: nn.Module) -> None:
    """
    正解つきの調整で決めた形で答えるようになり, 足した重みだけを保存して読み直
    せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    network = copy.deepcopy(before)
    definition = {
        "sequences": TEXT,
        "models": {
            "policy": {"inputs": INPUTS, "lora": 8, "checkpointing": True},
            "base": {"of": "policy", "lora": "off"}
        },
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}},
        "measures": {
            "形と中身": {"formula": EXACT.format("policy", "text_labels"),
                      "better": "higher", "known": 1},
            "元の答え方": {"formula": "ce(base, text_labels)"}
        }
    }

    # 3 回書く形. 元のモデルが一度も出したことの無い番号を答えに使うと, 埋め
    # 込みと最後の層を変えない LoRA では覚えるのが遅く, 種に左右される
    tensors = split_questions(1024, answer=lambda digit, _: [digit] * 3)
    _, run_dir = learn(
        tmp_path, definition, {"policy": network}, tensors=tensors, epochs=5,
        rate=5e-3, settle=True, checkpoint={"final_trainable_only": True}
    )
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["形と中身_baseline"] == 0 and row["形と中身"] > 0.95
    assert row["元の答え方"] == pytest.approx(row["元の答え方_baseline"])
    asks = tensors["test"]["ask"]
    right = [written(network, ask) == say
             for ask, say in zip(asks, tensors["test"]["say"])]
    assert sum(right) / len(right) == pytest.approx(row["形と中身"])

    # 元の重みは変わらず, 足した重みだけが保存され, 組み立て直すと同じになる
    after = {key.replace(".base_layer", ""): value
             for key, value in network.state_dict().items()}
    assert all(torch.equal(after[key], value)
               for key, value in before.state_dict().items())
    saved = torch.load(run_dir / "trained_weights.pt", weights_only=True)
    assert saved["model"] and all("lora_" in key for key in saved["model"])
    assert not any("lm_head" in key for key in saved["model"])
    again = joint_of(Composition(definition),
                     {"policy": copy.deepcopy(before)}, 5)
    load_trained_weights(again, run_dir / "trained_weights.pt")
    ids = torch.tensor([asks[0]])
    assert torch.equal(again.networks["policy"].eval()(ids).logits,
                       network.eval()(ids).logits)


def test_preferred_answers_are_learned(
    tmp_path: Path, before: nn.Module
) -> None:
    """
    選ばれた答えと選ばれなかった答えの組から, 選ばれた答え方になり, 式の値が
    別に計算した DPO の loss と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: nn.Module
        調整の前のモデル (2 つの答え方が半々)

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    network = copy.deepcopy(before)
    definition = {
        "sequences": {"good": {"prompt": "ask", "answer": "say"},
                      "bad": {"prompt": "ask", "answer": "lose"}},
        "models": {"policy": {"lora": 4},
                   "base": {"of": "policy", "lora": False}},
        "values": {
            "win": "logp(policy(good, good_mask), good_labels)"
                   " - logp(base(good, good_mask), good_labels)",
            "drop": "logp(policy(bad, bad_mask), bad_labels)"
                    " - logp(base(bad, bad_mask), bad_labels)"
        },
        "terms": {
            "好み": {"formula": "mean(softplus(-0.5 * (win - drop)))"},
            "選ばれた答え": {
                "formula": "ce(policy(good, good_mask), good_labels)"
            }
        },
        "measures": {"選ばれた答え方": {
            "formula": EXACT.format("policy(good, good_mask)", "good_labels"),
            "better": "higher"
        }}
    }
    tensors = split_questions(1024, answer=lambda digit, _: [digit],
                              lose=lambda digit, _: [digit, digit])
    _, run_dir = learn(
        tmp_path, definition, {"policy": network}, tensors=tensors, epochs=3,
        rate=3e-3, settle=True
    )
    network.eval()
    terms = evaluation(run_dir, "terms")["rows"][0]
    assert terms["value_baseline"] == pytest.approx(0.6931, abs=1e-3)
    assert terms["value"] < 0.1

    # 調整の前のモデルを別に持って, 1 件ずつ計算した loss
    test, losses = tensors["test"], []
    for ask, say, lose in zip(test["ask"], test["say"], test["lose"]):
        gains = []
        for answer in (say, lose):
            ids = torch.tensor([ask + answer])
            now, old = (
                model(ids).logits[0, :-1].log_softmax(-1).gather(
                    1, ids[0, 1:, None]
                )[len(ask) - 1:].sum().item() for model in (network, before)
            )
            gains.append(now - old)
        losses.append(math.log1p(math.exp(-0.5 * (gains[0] - gains[1]))))
    assert terms["value"] == pytest.approx(sum(losses) / len(losses), rel=1e-3)
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["選ばれた答え方"] > 0.9
    assert row["選ばれた答え方_baseline"] < 0.8
    assert written(network, tensors["test"]["ask"][0]) == (
        tensors["test"]["say"][0]
    )


def test_small_model_follows_large_one(
    tmp_path: Path, before: nn.Module
) -> None:
    """
    大きいモデルの答え方が, 正解を使わずに小さいモデルに移ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: nn.Module
        大きいモデル

    Returns
    ----------
    None
    """
    student = tiny(32, 1, seed=1)
    definition = {
        "sequences": TEXT,
        "models": {"large": {"inputs": INPUTS, "frozen": True},
                   "small": {"inputs": INPUTS}},
        "terms": {"違い": {
            "formula": "kl(large, small, text_labels >= 0)"
        }}
    }
    tensors = split_questions(
        4096, answer=lambda digit, dice: [digit] * dice.randint(1, 2)
    )
    composer, run_dir = learn(
        tmp_path, definition, {"large": copy.deepcopy(before),
                               "small": student},
        tensors=tensors, epochs=8, rate=1e-2, settle=True
    )
    row = evaluation(run_dir, "terms")["rows"][0]
    assert row["value"] < 0.05 < 1 < row["value_baseline"]
    assert not any("large" in key for key in composer.model.state_dict())

    # 1 回で終える割合も, 大きいモデルと同じく半分ほどになる
    ids = torch.tensor([[1, 2, 3, ASK, 3]])
    chance = student.eval()(ids).logits[0, -1].softmax(-1)[END].item()
    assert 0.3 < chance < 0.7


def test_lora_off_leaves_training_as_is(before: nn.Module) -> None:
    """
    LoRA を切って呼んだ値が付ける前と同じで, 間に呼んでも, 途中の結果を捨てる
    設定でも, 学習の勾配が変わらないことを確かめる関数

    Parameters
    ----------
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    ids = torch.tensor([[1, 2, ASK, 2], [3, 4, ASK, 4]])
    wanted = before(ids).logits
    slopes = []
    for checkpointing, between in ((False, False), (True, True)):
        network = copy.deepcopy(before)
        composition = Composition({
            "models": {"policy": {"lora": {"rank": 4, "dropout": 0.0},
                                  "checkpointing": checkpointing},
                       "base": {"of": "policy", "lora": "off"}},
            "terms": {"量": {"formula": "mean(policy(ids))"}}
        }, {"ids": ids})
        joint = joint_of(composition, {"policy": network}, 0).train()
        assert checkpointing is any(
            getattr(module, "gradient_checkpointing", False)
            for module in network.modules()
        )
        for param in joint.movable():
            nn.init.normal_(param, std=0.1,
                            generator=torch.Generator().manual_seed(3))

        # 学習しないと決めた LoRA の重みは, 切って戻した後も学習しない
        joint.movable()[-1].requires_grad_(False)
        flags = [param.requires_grad for param in joint.parameters()]
        modes = [module.training for module in joint.modules()]
        value = joint.callables["policy"](ids).logits
        assert not torch.allclose(value, wanted, atol=1e-3)
        if between:
            plain = joint.callables["base"](ids).logits
            assert torch.equal(plain, wanted) and not plain.requires_grad
        assert flags == [param.requires_grad for param in joint.parameters()]
        assert modes == [module.training for module in joint.modules()]
        (value ** 2).mean().backward()
        slopes.append([param.grad for param in joint.movable()])
        assert all("lora_" in name for name, param in joint.named_parameters()
                   if param.requires_grad)
    assert all(torch.allclose(left, right, atol=1e-7)
               for left, right in zip(*slopes))
    assert any(slope.abs().max() > 0 for slope in slopes[0])


def test_check_leaves_model_and_random_course(before: nn.Module) -> None:
    """
    定義の確認が渡したモデルを変えず, 足す重みの始めの値が種だけで決まることを
    確かめる関数

    Parameters
    ----------
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    network = copy.deepcopy(before)
    network.model.embed_tokens.requires_grad_(False)
    flags = [param.requires_grad for param in network.parameters()]
    definition = {
        "sequences": TEXT, "models": {"policy": {"inputs": INPUTS, "lora": 4}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}}
    }
    assert definition_errors(
        definition, {"policy": network},
        split_questions(8, answer=lambda digit, _: [digit])
    ) == []
    state = torch.random.get_rng_state()
    joints = [joint_of(Composition(definition),
                       {"policy": copy.deepcopy(before)}, seed)
              for seed in (0, 0, 1)]
    assert torch.equal(torch.random.get_rng_state(), state)
    assert not lora_layers(network)
    assert list(network.state_dict()) == list(before.state_dict())
    assert flags == [param.requires_grad for param in network.parameters()]
    first, same, other = (
        torch.cat([param.flatten() for param in joint.movable()])
        for joint in joints
    )
    assert torch.equal(first, same) and not torch.equal(first, other)


def test_half_precision_keeps_added_weights_in_full(
    before: nn.Module
) -> None:
    """
    半精度のモデルに足す重みだけが float32 になり, 全ての重みを学習しようと
    したときは止まることを確かめる関数

    Parameters
    ----------
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    network = copy.deepcopy(before).to(torch.bfloat16)
    definition = {
        "sequences": TEXT, "models": {"policy": {"inputs": INPUTS}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}}
    }
    tensors = split_questions(8, answer=lambda digit, _: [digit])
    errors = definition_errors(definition, {"policy": network}, tensors)
    assert len(errors) == 1 and "float32 で読み込むか" in errors[0]

    definition["models"]["policy"]["lora"] = 4
    assert definition_errors(definition, {"policy": network}, tensors) == []
    joint = joint_of(Composition(definition), {"policy": network}, 0)
    kinds = {param.requires_grad: param.dtype for param in joint.parameters()}
    assert kinds == {True: torch.float32, False: torch.bfloat16}
    joint.callables["policy"](torch.tensor([[1, ASK]])).logits.sum().backward()
    assert all(param.grad is not None and param.grad.dtype == torch.float32
               for param in joint.movable())


def test_half_precision_outputs_are_summed_in_full(
    before: nn.Module
) -> None:
    """
    半精度のモデルの出力も float32 で合計し, 長い答えの対数尤度が丸めで飛ばな
    いことを確かめる関数

    Parameters
    ----------
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    network = copy.deepcopy(before).to(torch.bfloat16)
    rows = torch.randint(0, ASK, (4, 200), generator=torch.manual_seed(0))
    batch = {name: column[torch.arange(4)] for name, column in columns_of(
        TEXT, {"ask": rows[:, :1].tolist(), "say": rows[:, 1:].tolist()}
    ).items()}
    definition = {
        "sequences": TEXT, "models": {"policy": {"inputs": INPUTS}},
        "terms": {"次": {"formula": "ce(policy, text_labels)"}}
    }
    composition = Composition(definition)
    joint = joint_of(composition, {"policy": network}, 0)
    row = Formula("mean(logp(policy, text_labels))", ("policy",))
    value = row.value(composition.scope(joint, batch))

    logits = network(rows[:, :-1]).logits.float().log_softmax(-1)
    wanted = logits.gather(-1, rows[:, 1:, None])[..., 0].sum(-1).mean()
    assert value.dtype == torch.float32
    assert value.item() == pytest.approx(wanted.item(), rel=1e-6)


def test_layers_for_lora_are_chosen() -> None:
    """
    LoRA を付ける層を名前で選べて, 書かなければ全結合の層だけに付くことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    settings = {"rank": 2, "alpha": 4, "dropout": 0.0, "targets": None}
    network = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4), nn.Sequential(
        nn.Linear(4, 4), nn.Conv1d(2, 2, 1)
    ), nn.MultiheadAttention(4, 2))
    add_lora("net", network, settings, 0)
    names = [name for name, module in network.named_modules()
             if module in lora_layers(network)]
    assert names == ["0", "2.0"]

    network = tiny()
    add_lora("net", network, {**settings, "targets": ["q_proj"]}, 0)
    assert len(lora_layers(network)) == 2
    with pytest.raises(ValueError, match="すでに LoRA が付いています"):
        add_lora("net", network, settings, 0)
    with pytest.raises(ValueError, match=r"targets \(w_proj\)"):
        add_lora("net", tiny(), {**settings, "targets": ["w_proj"]}, 0)
    with pytest.raises(ValueError, match="全結合の層がありません"):
        add_lora("net", nn.Conv1d(2, 2, 1), settings, 0)


def test_added_weights_are_merged(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    足した重みを元の重みに足し込んだ写しは同じ値を返し, 学習したモデルは変わらな
    いことと, 足し込むと値が変わるものと, 足し込めない層は断ることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        足し込めない層の代わりに使う

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    settings = {"rank": 2, "alpha": 4, "dropout": 0.5, "targets": None}
    plain = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    network = copy.deepcopy(plain)
    add_lora("net", network, settings, 0)
    for name, param in network.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param)
    network.eval()
    before = copy.deepcopy(network.state_dict())
    merged, x = merged_lora("net", network), torch.randn(5, 4)
    assert merged.state_dict().keys() == plain.state_dict().keys()
    with torch.no_grad():
        torch.testing.assert_close(merged(x), network(x))
        assert (merged(x) - plain(x)).abs().max() > 0.1
    assert len(lora_layers(network)) == 2
    for name, value in network.state_dict().items():
        assert torch.equal(value, before[name])

    half = copy.deepcopy(plain).half()
    add_lora("net", half, settings, 0)
    with pytest.raises(ValueError, match="net の LoRA は、元の重みに足し込め"):
        merged_lora("net", half)
    monkeypatch.setattr(type(lora_layers(network)[0]), "merge",
                        Mock(side_effect=NotImplementedError))
    with pytest.raises(ValueError, match="net の LoRA は、元の重みに足し込め"):
        merged_lora("net", network)


def rewarded(
    batch: dict, networks: dict, generator: Optional[torch.Generator]
) -> dict:
    """
    今のモデルに答えを 1 つ書かせ, 問いの最後の数字と合えば点を付ける関数

    Parameters
    ----------
    batch: dict
        1 歩分の値
    networks: dict
        名前ごとのモデル
    generator: Optional[torch.Generator]
        乱数生成器

    Returns
    ----------
    made: dict
        書いた答え, 今までより良いかの点, 平均の点を足した値
    """
    assert not torch.is_grad_enabled() and not networks["policy"].training
    asks, masks = batch["asks"], batch["asks_mask"]
    ends = masks.sum(1) - 1
    rows = torch.arange(len(asks))
    logits = networks["policy"](masks, asks)["logits"][rows, ends]
    said = torch.multinomial(logits.softmax(-1), 1, generator=generator)
    labels = torch.full_like(asks, -100)
    labels[rows, ends] = said[:, 0]
    score = (said[:, 0] == asks[rows, ends - 1]).float()
    made = {**batch, "said": labels, "score": score}

    return made


def test_answers_written_during_training_are_used(tmp_path: Path) -> None:
    """
    学習の途中のモデルが書いた答えに点を付け, その点だけから学べることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = {
        "sequences": {"asks": {"column": "ask"}},
        "models": {"policy": {"inputs": {
            "input_ids": "asks", "attention_mask": "asks_mask"
        }}},
        "terms": {"良い答えを増やす": {
            "formula": "-mean((score - mean(score)) * logp(policy, said))"
        }},
        "measures": {"正しい割合": {"formula": "mean(score)",
                                "better": "higher"}},
        "best": "正しい割合"
    }
    tensors = split_questions(2048, answer=lambda digit, _: [digit])
    for columns in tensors.values():
        del columns["say"]
    torch.manual_seed(0)
    _, run_dir = learn(
        tmp_path, definition, {"policy": Reader(64)}, tensors=tensors,
        epochs=20, rate=5e-3, remake=rewarded
    )
    row = evaluation(run_dir, "measures")["rows"][0]
    assert row["正しい割合_baseline"] < 0.3 and row["正しい割合"] > 0.8

    # 作り替える関数が, ほかの行と同じ名前を足したら伝える
    taken = {**definition, "values": {"score": "1"}}
    errors = definition_errors(taken, {"policy": Reader()}, tensors,
                               remake=rewarded)
    assert errors == ["「score」という名前が 2 つあります。"]


@pytest.mark.parametrize(("change", "part"), [
    ({"models": {"policy": {"lora": 0.5}}}, "1 以上の整数"),
    ({"models": {"policy": {"lora": True}}}, "1 以上の整数"),
    ({"models": {"policy": {"lora": 0}}}, "1 以上の整数"),
    ({"models": {"policy": {"lora": {"alpha": 8}}}}, "1 以上の整数"),
    ({"models": {"policy": {"lora": {"rank": 8, "r": 1}}}},
     "lora に r という項目はありません"),
    ({"models": {"policy": {"lora": {"rank": 8, "targets": "q_proj"}}}},
     "層の名前を並べて"),
    ({"models": {"policy": {"lora": {"rank": 8, "dropout": 1}}}},
     "0 以上 1 未満"),
    ({"models": {"policy": {"lora": {"rank": 8, "alpha": 0}}}},
     "alpha には、正の数"),
    ({"models": {"policy": {"lora": 8, "frozen": True}}},
     "frozen と lora を一緒に書けません"),
    ({"models": {"policy": {"checkpointing": "yes"}}}, "true か false"),
    ({"models": {"policy": {"lora": 8}, "still": {"follows": "policy"}}},
     "追いかける policy には、lora を書けません"),
    ({"models": {"policy": {"lora": 8}, "base": {"of": "polcy",
                                                 "lora": "off"}}},
     "polcy は、models にありません。LoRA を付けて学習するモデルの名前を書いて"
     "ください (使える名前: policy)。"),
    ({"models": {"policy": {}, "base": {"of": "base", "lora": "off"}}},
     "モデル base の of に書いた base は、自分の名前です"),
    ({"models": {"policy": {"lora": 8}, "base": {"of": "policy", "lora": 0}}},
     "{of: policy, lora: off} と書いてください"),
    ({"models": {"policy": {}, "base": {"of": "policy"}}},
     "{of: policy, lora: off} と書いてください"),
    ({"models": {"policy": {}, "base": {"of": "policy", "lora": "off",
                                        "frozen": True}}},
     "{of: policy, lora: off} と書いてください"),
    ({"terms": {"正解": {"formula": "ce(policy(text_mask, text), text_labels)",
                      "moves": ["still"]}},
      "models": {"policy": {}, "still": {"frozen": True}}},
     "動かすもの still は、固定したモデルか"),
    ({"sequences": {"text": {"prompt": "ask", "answer": "said"}}},
     "書いた列 said が、train のデータにありません。使える列: ask、say"),
    ({"sequences": {"text": {"prompt": "ask"}}}, "どちらか 1 つを書いて"),
    ({"sequences": {"text": {"column": "ask", "answer": "say"}}},
     "どちらか 1 つを書いて"),
    ({"sequences": {"text": {"column": "ask", "prompt": "say"}}},
     "「text」の prompt は、answer と一緒に書く項目です"),
    ({"sequences": {"text": {"column": "say"}}},
     "列 ask を使う行が sequences にありません。行を足すか (例: text: "
     "{column: ask})"),
    ({"constants": {"text_mask": 1}}, "「text_mask」という名前が 2 つ")
])
def test_mistakes_of_tuning_are_told(change: dict, part: str) -> None:
    """
    調整の行の間違いを, 学習の前に伝えることを確かめる関数

    Parameters
    ----------
    change: dict
        間違えた行
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    definition = {
        "sequences": TEXT, "models": {"policy": {}},
        "terms": {"正解": {
            "formula": "ce(policy(text_mask, text), text_labels)"
        }}, **change
    }
    tensors = {split: {"ask": [[1, 2], [3]], "say": [[2], [3]]}
               for split in ("train", "valid")}
    networks = {"policy": Reader(), "still": Reader()}
    errors = definition_errors(definition, networks, tensors)

    # 同じ直しで済む間違いを, 分割の数だけ繰り返さない
    assert sum(part in error for error in errors) == 1, errors


@pytest.mark.parametrize(("columns", "part"), [
    ({"ask": [[1], [2]], "say": [[1]]}, "学習のデータの件数がそろって"),
    ({"ask": [[1], [2]], "say": [[1], []]}, "say の 1 件目 (0 から数える)"),
    ({"ask": [[1], []], "say": [[1], [2]]},
     "予測するトークンがありません"),
    ({"ask": [[1], [2]], "say": [[1], "二"]},
     "train の say の 1 件目 (0 から数える) が、整数を 1 列に並べたものではあり"
     "ません。文は、tokenizer でトークンの番号の並びにしてから渡してください。"),
    ({"ask": [[1], [2.5]], "say": [[1], [2]]}, "ask の 1 件目"),
    ({"ask": [[1], [2]], "say": [[[1]], [[2]]]}, "say の 0 件目"),
    ({"ask": [[1], [2]], "say": [[1], [[1], [2, 3]]]}, "say の 1 件目"),
    ({"ask": [[1], [2]], "say": [[1], 2]}, "say の 1 件目"),
    (None, "sequences に書いた列のデータが渡されていません")
])
def test_rows_without_answers_are_told(
    columns: Optional[dict], part: str
) -> None:
    """
    当てる番号の無い件と, 件数の違いを伝えることを確かめる関数

    Parameters
    ----------
    columns: Optional[dict]
        渡すデータ
    part: str
        伝える文の一部

    Returns
    ----------
    None
    """
    definition = {
        "sequences": TEXT, "models": {"policy": {"inputs": INPUTS}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}}
    }
    errors = definition_errors(
        definition, {"policy": Reader()}, None if columns is None else {
            "train": columns, "valid": {"ask": [[1]], "say": [[2]]}
        }
    )
    assert len(errors) == 1 and part in errors[0]


def test_model_without_lora_is_told(before: nn.Module) -> None:
    """
    LoRA の無いモデルを切って呼ぶ行と, 計算し直す仕組みの無いモデルを伝える
    ことを確かめる関数

    Parameters
    ----------
    before: nn.Module
        調整の前のモデル

    Returns
    ----------
    None
    """
    pytest.importorskip("peft")
    tensors = {split: {"ask": [[1, 2], [3]], "say": [[2], [3]]}
               for split in ("train", "valid")}
    definition = {
        "sequences": TEXT,
        "models": {"policy": {"inputs": INPUTS},
                   "base": {"of": "policy", "lora": "off"}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}},
        "measures": {"元の答え方": {"formula": "ce(base, text_labels)"}}
    }
    errors = definition_errors(definition, {"policy": Reader()}, tensors)
    assert len(errors) == 1 and "policy に LoRA が付いていません" in errors[0]

    # 渡す前に自分で LoRA を付けたモデルは, そのまま使えて, 外さない
    network = copy.deepcopy(before)
    add_lora("policy", network, {"rank": 2, "alpha": 4, "dropout": 0.0,
                                 "targets": None}, 0)
    assert definition_errors(definition, {"policy": network}, tensors) == []
    definition["models"]["policy"]["lora"] = 8
    errors = definition_errors(definition, {"policy": network}, tensors)
    assert len(errors) == 1 and "すでに LoRA が付いています" in errors[0]
    assert lora_layers(network)
    assert isinstance(joint_of(Composition({
        **definition, "models": {**definition["models"],
                                 "policy": {"inputs": INPUTS}}
    }), {"policy": network}, 0).callables["base"], WithoutLora)

    del definition["measures"]
    definition["models"] = {"policy": {"inputs": INPUTS,
                                       "checkpointing": True}}
    errors = definition_errors(definition, {"policy": Reader()}, tensors)
    assert len(errors) == 1 and "gradient checkpointing に対応" in errors[0]


@pytest.mark.parametrize(("second", "part"), [
    ([[1.0, 2.0, 3.0]], "先頭の軸の長さだけです"), (["ab"], "数の並びではない"),
    ([1.0, 2.0], "ほかの件と形が違います"), ([], "が空です"),
    ([[1.0, 2.0]] * 5, None), ([[1, 2]] * 5, None)
])
def test_other_shape_in_records_is_told(
    second: list, part: Optional[str]
) -> None:
    """
    動きの記録のような列は, 件ごとに長さが違ってよく, ほかの軸の大きさが違う
    件と, 数でない件だけを伝えることを確かめる関数

    Parameters
    ----------
    second: list
        2 件目の値
    part: Optional[str]
        伝える文の一部 (無ければ使える)

    Returns
    ----------
    None
    """
    definition = {
        "sequences": {"moves": {"column": "record"}},
        "models": {"net": {}},
        "terms": {"再現": {
            "formula": "sum(moves_mask * mean((net(moves) - moves)^2, dim=2))"
        }}
    }
    rows = {"record": [[[0.0, 1.0]] * 3, second]}
    errors = definition_errors(definition, {"net": nn.Linear(2, 2)},
                               {"train": rows, "valid": rows})
    if part is None:
        assert errors == []
        return
    assert len(errors) == 1 and part in errors[0]
    assert "train の record の 1 件目" in errors[0]


def reader(places: int) -> nn.Module:
    """
    受け取れる長さに上限があり, 2 つ目の引数が印でない, 小さな GPT-2 を作る
    関数

    Parameters
    ----------
    places: int
        受け取れる長さ

    Returns
    ----------
    network: nn.Module
        重みを乱数で決めたモデル
    """
    transformers = pytest.importorskip("transformers")
    network = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=WORDS, n_positions=places, n_embd=16, n_layer=1, n_head=2,
        bos_token_id=END, eos_token_id=END
    ))

    return network


def test_rows_over_length_limit_are_told() -> None:
    """
    モデルの上限より長い件を, 後ろの方や検証のデータだけにあっても, 学習の前
    に伝えることを確かめる関数

    Returns
    ----------
    None
    """
    definition = {
        "sequences": TEXT,
        "models": {"policy": {"inputs": INPUTS, "lora": 2}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}}
    }
    pytest.importorskip("peft")
    fits = {"ask": [[1] * 6] * 9, "say": [[2, 3, 4]] * 9}
    long = {"ask": [[1] * 6] * 8 + [[1] * 7], "say": [[2, 3, 4]] * 9}

    # 問い 6 と答え 3 は, 次の無い最後の 1 つを渡さないので 8
    network = reader(8)
    assert definition_errors(
        definition, {"policy": network}, {"train": fits, "valid": fits}
    ) == []
    errors = definition_errors(
        definition, {"policy": network}, {"train": fits, "valid": long}
    )
    assert errors == [
        "valid の text の 1 件は、モデル policy に渡す長さが上限の 8 を超えます "
        "(例: 0 から数えて 8 件目の長さは 9)。短くするか、除いてください。"
    ]

    # 調整の前のモデルだけに渡す列も, 元のモデルの上限で見る
    definition["terms"]["正解"]["formula"] = "ce(policy, text_labels) + 0 * " \
        "mean(base(more))"
    definition["models"]["base"] = {"of": "policy", "lora": "off"}
    definition["sequences"] = {**TEXT, "more": {"column": "extra"}}
    errors = definition_errors(definition, {"policy": network}, {
        split: {**fits, "extra": [[1] * 9] * 9} for split in ("train", "valid")
    })
    assert len(errors) == 2 and "more の 9 件は、モデル base" in errors[0]


def test_length_limit_of_models() -> None:
    """
    長さの上限を読む設定と, 上限が無いか, どの部品のものか分からないモデルを
    見分けることを確かめる関数

    Returns
    ----------
    None
    """
    network = nn.Linear(2, 2)
    network.config = SimpleNamespace(max_position_embeddings=512)
    assert length_limit(network) == 512
    assert length_limit(nn.ModuleDict({"text": network})) == 512
    assert length_limit(nn.Sequential(network, nn.Linear(2, 2))) is None
    assert length_limit(nn.Linear(2, 2)) is None

    # 画像も受け取るモデルと, 相対の位置を使うモデル
    network.config = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(n_positions=77)
    )
    assert length_limit(network) == 77
    network.config = SimpleNamespace(relative_attention_num_buckets=32,
                                     n_positions=512)
    assert length_limit(network) is None


def test_mask_given_to_other_input_is_told() -> None:
    """
    2 つ目の引数が印でないモデルに, 印を 2 つ目に並べて渡すと, 引数の名前を
    書く行を伝えることを確かめる関数

    Returns
    ----------
    None
    """
    definition = {
        "sequences": TEXT, "models": {"policy": {}},
        "terms": {"正解": {
            "formula": "ce(policy(text, text_mask), text_labels)"
        }}
    }
    rows = {"ask": [[1, 2], [3]], "say": [[2], [3]]}
    tensors = {"train": rows, "valid": rows}
    errors = definition_errors(definition, {"policy": reader(8)}, tensors)
    assert len(errors) == 1 and errors[0].endswith(
        "models の policy の行に inputs: {input_ids: text, attention_mask: "
        "text_mask} と書いてください。"
    )

    # 書いてあるとおりに直すと使える
    definition["models"]["policy"] = {"inputs": INPUTS}
    definition["terms"]["正解"]["formula"] = "ce(policy, text_labels)"
    assert definition_errors(definition, {"policy": reader(8)}, tensors) == []

    # 列だけを渡すときと, 印を受け取る順が合うモデルは, そのまま使える
    definition["models"]["policy"] = {}
    definition["terms"]["正解"]["formula"] = "ce(policy(text), text_labels)"
    assert definition_errors(definition, {"policy": reader(8)}, tensors) == []
    definition["terms"]["正解"]["formula"] = (
        "ce(policy(text, text_mask), text_labels)"
    )
    assert definition_errors(definition, {"policy": tiny()}, tensors) == []


def shifted(
    batch: dict, networks: dict, generator: Optional[torch.Generator]
) -> dict:
    """
    式が使う目標の値を足す関数

    Parameters
    ----------
    batch: dict
        1 歩分の値 (データも範囲も無いので空)
    networks: dict
        名前ごとのモデル (使わない)
    generator: Optional[torch.Generator]
        乱数生成器 (使わない)

    Returns
    ----------
    made: dict
        目標を足した値
    """
    made = {**batch, "goal": torch.tensor(4.0)}

    return made


def test_starts_use_remade_values(tmp_path: Path) -> None:
    """
    始めの値の違う組を同時に解くときも, 作り替えた値を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # (x^2 - 目標)^2 の谷は 2 つで, 正の方だけが 2 つ目の式も小さくする
    definition = {
        "unknowns": {"x": {"low": -3, "high": 3}},
        "terms": {"谷": {"formula": "sum((x^2 - goal)^2 + (x - 2)^2)"}},
        "starts": 8, "steps": 40
    }
    composer, run_dir = learn(tmp_path, definition, epochs=20, rate=5e-2,
                              settle=True, remake=shifted)
    rows = evaluation(run_dir, "starts")["rows"]
    assert composer.starts is not None and len(rows) == 8
    assert solution(run_dir)["x"][0] == pytest.approx(2, abs=1e-3)
    assert max(row["total"] for row in rows) > 1


def test_missing_peft_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    LoRA に必要なライブラリが無ければ, 学習の前に入れ方を伝えることを確かめる
    関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        peft を隠すのに使う

    Returns
    ----------
    None
    """
    hide_modules(monkeypatch, {"peft"})
    definition = {
        "sequences": TEXT, "models": {"policy": {"inputs": INPUTS, "lora": 4}},
        "terms": {"正解": {"formula": "ce(policy, text_labels)"}}
    }
    rows = {"ask": [[1, 2]], "say": [[2]]}
    errors = definition_errors(definition, {"policy": Reader()},
                               {"train": rows, "valid": rows})
    assert len(errors) == 1 and 'pip install "peft>=0.14"' in errors[0]
