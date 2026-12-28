# config に並べた行 (範囲, データ, 求める値, モデル, 途中の量, 繰り返し) と式
# だけで学習する部分. 式の計算には ML-ModelControl を使う. 名前は初めて使う
# ときに読む (パッケージを読むだけでは, PyTorch も ML-ModelControl も要らない
# ように)
from typing import TYPE_CHECKING

from ml_found.lazy import lazy_attributes

if TYPE_CHECKING:
    from ml_found.compose.composer import Composer, train_composition
    from ml_found.compose.definition import Composition, definition_errors
    from ml_found.compose.sample import sample_value

SOURCES = {
    "Composer": "ml_found.compose.composer",
    "Composition": "ml_found.compose.definition",
    "definition_errors": "ml_found.compose.definition",
    "sample_value": "ml_found.compose.sample",
    "train_composition": "ml_found.compose.composer"
}

__all__ = [
    "Composer", "Composition", "definition_errors", "sample_value",
    "train_composition"
]

__getattr__, __dir__ = lazy_attributes("ml_found.compose", SOURCES, "formula")
