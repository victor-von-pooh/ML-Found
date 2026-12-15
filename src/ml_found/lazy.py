from importlib import import_module
from typing import Any, Callable


def lazy_attributes(
    package: str, sources: dict[str, str]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """
    パッケージの公開の名前を, 初めて使うときにモジュールから読む関数を作る
    関数

    パッケージを読むだけでは PyTorch を読み込まないようにするため
    (名前の表だけを使う画面のアプリが, torch を読まずに使えるように)

    Parameters
    ----------
    package: str
        パッケージの名前 (例: "ml_found.experiment")
    sources: dict[str, str]
        公開の名前から, その名前を持つモジュールの名前への辞書

    Returns
    ----------
    get_attribute: Callable[[str], Any]
        パッケージの __getattr__ に置く関数
    list_names: Callable[[], list[str]]
        パッケージの __dir__ に置く関数
    """
    def get_attribute(name: str) -> Any:
        """
        公開の名前を, その名前を持つモジュールから読む関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        value: Any
            名前の値
        """
        # 知らない名前は属性の無いエラー (from で読むサブモジュールは,
        # このエラーの後に import の仕組みが読む)
        if name not in sources:
            raise AttributeError(
                f"{package} に {name} という名前はありません"
            )
        value = getattr(import_module(sources[name]), name)

        return value

    def list_names() -> list[str]:
        """
        パッケージの名前の一覧 (読み込み済みの名前と公開の名前) を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            名前の一覧
        """
        names = sorted(set(sources) | set(vars(import_module(package))))

        return names

    return get_attribute, list_names
