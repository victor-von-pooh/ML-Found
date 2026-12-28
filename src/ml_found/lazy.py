from importlib import import_module
from importlib.util import find_spec
from typing import Any, Callable, Optional


def lazy_attributes(
    package: str, sources: dict[str, str], feature: Optional[str] = None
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
    feature: Optional[str] = None
        公開の名前を読むのに要る機能 (utils.requirements の名前). 入っていな
        ければ, 入れ方を示して止める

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
        # 公開の名前でなければサブモジュール (ml_found.training.X のように
        # 属性で読む書き方を, 全てを読んでいた頃と同じく使えるように).
        # どちらでもなければ属性の無いエラー
        if name in sources:
            if feature is not None:
                from ml_found.utils.requirements import require

                require(feature)
            value = getattr(import_module(sources[name]), name)
        elif find_spec(f"{package}.{name}") is not None:
            value = import_module(f"{package}.{name}")
        else:
            raise AttributeError(
                f"{package} に {name} という名前はありません。"
            )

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
