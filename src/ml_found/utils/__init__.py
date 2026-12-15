from ml_found.lazy import lazy_attributes

# パッケージの公開の名前と, その名前を持つモジュール. 読むのは初めて使う
# とき (ml_found.utils.files だけを使うモジュールが, PyTorch を読まずに
# 使えるように)
SOURCES = {
    "get_batch_size": "ml_found.utils.batch",
    "move_to_device": "ml_found.utils.batch",
    "get_device": "ml_found.utils.device",
    "plot_history": "ml_found.utils.plotting",
    "MissingRequirementError": "ml_found.utils.requirements",
    "describe_requirements": "ml_found.utils.requirements",
    "environment_packages": "ml_found.utils.requirements",
    "register_requirement": "ml_found.utils.requirements",
    "require": "ml_found.utils.requirements",
    "unregister_requirement": "ml_found.utils.requirements"
}

__all__ = [
    "MissingRequirementError", "describe_requirements",
    "environment_packages", "get_batch_size",
    "get_device", "move_to_device", "plot_history", "register_requirement",
    "require", "unregister_requirement"
]

__getattr__, __dir__ = lazy_attributes("ml_found.utils", SOURCES)
