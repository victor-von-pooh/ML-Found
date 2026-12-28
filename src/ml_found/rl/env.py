from typing import Any, Mapping, Optional

from ml_found.utils.requirements import require


def make_env(env_id: str, **kwargs: Any) -> Any:
    """
    Gymnasium の環境を作る関数 (Gymnasium が無ければ入れ方を示して止める)

    Parameters
    ----------
    env_id: str
        Gymnasium に登録された環境の名前 (CartPole-v1 など)
    **kwargs: Any
        gymnasium.make に渡す引数 (max_episode_steps など)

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

    - constants: 変わらない値 (数, 表, 学習の前に 1 回だけ計算する式)
    - state: 状態ごとの start (始めの値の式. 乱数も使える) と next (次の値の
      式). 全ての状態が同時に進む
    - action: 行動の名前と, choice (番号で選ぶときの通りの数) か, low と high
      (範囲のある 1 つの数. 部屋ごとに選ぶときなどは, shape: [2] のように書く
      と並びになる)
    - values: 途中の量, loops: 1 歩の中で細かく進める繰り返し (繰り返しの中の
      状態は, 1 回ごとの値を並べたものになるので, 最後の値は 位置[-1] のよう
      に書く)
    - observation: 方策に渡す値の式の並び (書かなければ状態の全て)
    - reward: 報酬の式
    - success: うまくいった終わりの条件, failure: 失敗の終わりの条件 (同じ歩
      で両方が成り立てば, 失敗に数える)
    - violation: 安全の違反の条件 (終わらせずに数える)
    - steps: 1 つのエピソードの歩数の上限

    reward, success, failure, violation の中の状態は, 進んだ後の値. 進む前の
    値は, 名前の前に prev_ を付ける. 途中の量のうち, 行動か乱数で決まるもの
    (売れた数など) は, その歩で次の状態を決めたときの値になる. step は今の歩
    の番号 (0 から)

    行動は, 範囲に書いた単位のまま方策に選ばせる. 範囲が -1 から 1 でないとき
    は, 方策のモデルが平均を範囲に広げて返し, 範囲の半分の幅を action_scale
    に持つようにする (範囲は environment_sizes の action_range で読める)

    Parameters
    ----------
    definition: Mapping
        config の environment. 先に environment_errors で確かめる
    given: Optional[Mapping[str, Any]] = None
        一緒に渡すデータ (名前から表)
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
