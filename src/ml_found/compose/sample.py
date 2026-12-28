# モデルを組み立てる前に, そのモデルに渡す値を計算する. 公開のモデルの特徴の数
# のように, 計算してみるまで分からない大きさから, 受け取るモデルの形を決める
from typing import Any, Mapping, Optional

import torch
from torch import nn

from ml_found.compose.definition import (
    Composition, loaders_of, normal_definition, normal_keys, plain
)
from ml_found.compose.each import fill_rows
from ml_found.compose.parts import Unknowns
from ml_found.compose.streams import generator_of
from ml_found.compose.tuning import quiet
from ml_modelcontrol.formula.book import PROGRESS
from ml_modelcontrol.formula.compute import compute, tensor_of
from ml_modelcontrol.formula.scope import Scope
from ml_modelcontrol.formula.syntax import FormulaError, parse_formula

# 計算に使う件数 (1 件だけでは, 件をまたぐ計算の結果が 0 の割り算になることが
# ある)
ROWS = 2


def sample_value(
    definition: Mapping[str, Any], formula: str,
    networks: Optional[Mapping[str, nn.Module]] = None,
    tensors: Optional[Mapping[str, Mapping]] = None
) -> torch.Tensor:
    """
    学習用のデータの始めの 2 件で, 式を 1 つ計算する関数

    Parameters
    ----------
    definition: Mapping[str, Any]
        config の compose
    formula: str
        計算する式 (途中の量の名前だけでもよい)
    networks: Optional[Mapping[str, nn.Module]] = None
        名前から, 組み立て終えたモデル (この式が使うものだけでよい. 重みと状態
        は変えない)
    tensors: Optional[Mapping[str, Mapping]] = None
        分割の名前から, 名前を付けたデータ (データを使わない課題なら None)

    Returns
    ----------
    value: torch.Tensor
        式の値 (求める値は, 範囲から引いた値で計算)

    Raises
    ----------
    FormulaError
        式を計算できない場合と, まだ渡していないモデルを使う場合
    """
    filled, errors = fill_rows(
        normal_definition(plain(definition)), tensors, None
    )
    if errors:
        raise FormulaError("\n".join(errors))
    composition = Composition(filled)
    settings, networks = composition.settings, normal_keys(networks)
    tree = parse_formula(formula, composition.book.models, mixed=True)
    called = composition.reached(tree) & set(composition.book.models)
    lacking = sorted(called - set(networks))
    if lacking:
        raise FormulaError(
            f"「{formula}」を計算するには、先にモデル {'、'.join(lacking)} を組み"
            "立ててください。"
        )

    # 検証用として渡すと, 並べ替えずに先頭から 2 件と, 毎回同じ点になる
    loaders = loaders_of(composition, None if not tensors else {
        "valid": tensors["train"]
    }, ROWS)

    # 件と 1 つずつ対応する求める値も, 渡す件の分だけにそろえる
    solved = {
        name: value[:ROWS] if settings["unknowns"][name].get("each") else value
        for name, value in Unknowns(settings["unknowns"]).actual(None).items()
    }
    scope = Scope(
        {**composition.fixed, **next(iter(loaders["valid"])), **solved,
         PROGRESS: 1.0},
        composition.book, networks, generator_of("sample")
    )
    with quiet(nn.ModuleDict(networks)):
        value = tensor_of(compute(tree, scope)).detach()

    return value
