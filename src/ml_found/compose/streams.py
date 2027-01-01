# 用途ごとに重ならない乱数
import hashlib

import torch


def generator_of(use: str, seed: int = 0) -> torch.Generator:
    """
    用途と種の組ごとに違う値を引く乱数生成器を作る関数

    用途の違う乱数を同じ種で引くと同じ値になるので, 用途の名前と種を合わせた文
    字から種を決める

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
