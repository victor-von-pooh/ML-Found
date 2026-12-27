# 用途ごとに重ならない乱数
import hashlib

import torch


def generator_of(use: str, seed: int = 0) -> torch.Generator:
    """
    用途と種の組ごとに違う値を引く乱数生成器を作る関数

    隠した正解と求める値の始めの値のように, 用途の違う乱数を同じ種で引くと同じ
    値になり, 解く前から答えを知っていることになる. 実験の種にどの数を選んでも
    用途の間で重ならないように, 用途の名前と種を合わせた文字から種を決める

    Parameters
    ----------
    use: str
        用途の名前
    seed: int = 0
        種 (実験の種など)

    Returns
    ----------
    generator: torch.Generator
        乱数生成器
    """
    digest = hashlib.sha256(f"{use}:{seed}".encode()).digest()
    generator = torch.Generator()
    generator.manual_seed(int.from_bytes(digest[:4], "big"))

    return generator
