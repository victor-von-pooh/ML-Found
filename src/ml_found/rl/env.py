from typing import Any, Mapping, Optional

from ml_found.utils.requirements import require


def make_env(env_id: str, **kwargs: Any) -> Any:
    """
    Gymnasium の環境を作る関数 (Gymnasium が無ければ入れ方を示して止める)

    Parameters
    ----------
    env_id: str
        Gymnasium に登録された環境の名前
    **kwargs: Any
        gymnasium.make に渡す引数

    Returns
    ----------
    env: Any
        作った環境
    """
    # 追加の依存なので, 確認の後に関数の中で読み込み
    require("rl")
    import gymnasium

    env = gymnasium.make(env_id, **kwargs)

    return env


def make_formula_env(
    definition: Mapping, given: Optional[Mapping[str, Any]] = None,
    safety_key: str = "cost", success_key: str = "is_success"
) -> Any:
    """
    config に並べた式から, Gymnasium の形の環境を作る関数

    definition に書ける項目は次のとおり. 式の書き方は compose と同じ

    - constants: 変わらない値
    - state: 状態ごとの start と next
    - action: 行動の名前と, choice か low と high
    - values: 途中の量
    - loops: 1 歩の中の繰り返し
    - observation: 方策に渡す値の式の並び
    - reward: 報酬の式
    - success, failure: うまくいった終わりと, 失敗の終わりの条件
    - violation: 安全の違反の条件 (終わらせずに数える)
    - steps: 1 つのエピソードの歩数の上限

    条件の式では, 進む前の状態に prev_ を, 今の歩の番号に step を使える

    Parameters
    ----------
    definition: Mapping
        config の environment
    given: Optional[Mapping[str, Any]] = None
        一緒に渡すデータ
    safety_key: str = "cost"
        安全の違反を知らせる info の名前
    success_key: str = "is_success"
        うまくいったかを知らせる info の名前

    Returns
    ----------
    env: Any
        作った環境 (FormulaEnv)
    """
    # 追加の依存なので, 確認の後に関数の中で読み込み
    require("rl")
    require("formula")
    from ml_found.rl.formula_env import FormulaEnv

    env = FormulaEnv(definition, given, safety_key, success_key)

    return env
