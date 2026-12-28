from typing import TYPE_CHECKING

from ml_found.lazy import lazy_attributes

# 型の検査と IDE が定義に飛べるように, 公開の名前を読む (動かすときは
# 読まない)
if TYPE_CHECKING:
    from ml_found.search.formulas import (
        FormulaChoice, FormulaResult, FormulaSearch, find_formula
    )
    from ml_found.search.runner import (
        METHODS, Search, SearchResult, default_budget, random_best,
        run_search
    )
    from ml_found.search.variables import KIND_NAMES, check_variables

# パッケージの公開の名前と, その名前を持つモジュール. 読むのは初めて使う
# とき (決めるものの書き方だけを確認する画面が, PyTorch を読まずに
# 使えるように)
SOURCES = {
    "FormulaChoice": "ml_found.search.formulas",
    "FormulaResult": "ml_found.search.formulas",
    "FormulaSearch": "ml_found.search.formulas",
    "find_formula": "ml_found.search.formulas",
    "METHODS": "ml_found.search.runner",
    "Search": "ml_found.search.runner",
    "SearchResult": "ml_found.search.runner",
    "default_budget": "ml_found.search.runner",
    "random_best": "ml_found.search.runner",
    "run_search": "ml_found.search.runner",
    "KIND_NAMES": "ml_found.search.variables",
    "check_variables": "ml_found.search.variables"
}

__all__ = [
    "FormulaChoice", "FormulaResult", "FormulaSearch", "KIND_NAMES",
    "METHODS", "Search", "SearchResult", "check_variables",
    "default_budget", "find_formula", "random_best", "run_search"
]

__getattr__, __dir__ = lazy_attributes("ml_found.search", SOURCES)
