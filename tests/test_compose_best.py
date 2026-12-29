# stop で動かすものを分けた課題で, 学習が届いた答えを保存するかのテスト
import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest
from test_compose import Net, evaluation, learn, solution

from ml_found.compose import composer as composing

# 2 社が, 相手の量を決まったものとして, 自分の利益を大きくする量を決める. 答えは
# どちらも 30. 2 社の利益の合計は, 揃って量を減らした所の方が大きい
OWN = "-(90 - {own} - {other}) * {own}"
WAYS = {
    # 式に直接書く
    "式": ({}, "stop(甲)", "stop(乙)"),
    # 途中の量を 2 つ通す
    "途中の量": ({"甲の量": "1 * 相手から見た甲", "相手から見た甲": "stop(甲)",
              "乙の量": "stop(乙)"}, "甲の量", "乙の量")
}


def firms(way: str, **parts: object) -> dict:
    """
    2 社の競争の定義を作る関数

    Parameters
    ----------
    way: str
        stop の書き方 (WAYS の鍵)
    parts: object
        足す項目

    Returns
    ----------
    definition: dict
        config の compose
    """
    values, first, second = WAYS[way]
    limits = {"low": 0, "high": 100}
    definition = {
        "unknowns": {"甲": limits, "乙": limits}, "values": values,
        "terms": {
            "甲の損": {"formula": OWN.format(own="甲", other=second)},
            "乙の損": {"formula": OWN.format(own="乙", other=first)}
        },
        "measures": {"離れ方": {"formula": "abs(甲 - 30)", "better": "lower"}},
        "steps": 20, **parts
    }

    return definition


@pytest.mark.parametrize("way", WAYS)
def test_last_moment_is_the_answer(tmp_path: Path, way: str) -> None:
    """
    検証の値の合計が途中で一番小さくなっても, 学習が届いた最後の時点を答えにす
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        stop の書き方

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, firms(way), epochs=60, rate=2e-2,
                              settle=True, seed=1)
    losses = [row["valid/loss"] for row in composer.history.records]
    assert min(losses) < losses[-1] - 10
    assert not composer.trainer_cfg.select_best
    found = solution(run_dir)
    assert found["甲"] + found["乙"] == pytest.approx([30, 30], abs=0.01)
    assert evaluation(run_dir, "measures")["rows"][0]["離れ方"] < 0.01


def test_starts_tell_the_last_moment(tmp_path: Path) -> None:
    """
    最後の時点を答えにする課題では, 始めの値の違う組ごとの表にも, 最後のエポッ
    クを書くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, firms("式", starts=3), epochs=2)
    assert composer.final_weights == "last"
    assert evaluation(run_dir, "starts")["epoch"] == 2


def test_written_choice_is_kept(tmp_path: Path) -> None:
    """
    最良の時点を選ぶ値を best か trainer.monitor に書いた課題では, 書いたとおり
    に選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, _ = learn(tmp_path / "best", firms("式", best="離れ方"),
                        epochs=2)
    assert composer.trainer_cfg.select_best
    assert composer.trainer_cfg.monitor == "valid/離れ方"
    composer, _ = learn(tmp_path / "monitor", firms("式"), epochs=2,
                        monitor="valid/甲の損")
    assert composer.trainer_cfg.select_best


@pytest.mark.parametrize("target", ["stop(u(x))", "狙い", "w(x)"])
def test_models_choose_the_best_moment(tmp_path: Path, target: str) -> None:
    """
    モデルを学習する課題では, stop を直接書いても, 途中の量や, 重みの平均を取る
    モデルを通して使っても, 今までどおり最良の時点を選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    target: str
        目標の式

    Returns
    ----------
    None
    """
    definition = {
        "places": {"x": [0, 1]}, "points": 16, "check_points": 16, "steps": 1,
        "models": {"u": {}, "w": {"follows": "u", "rate": 0.1}},
        "unknowns": {"a": {"low": 0, "high": 1}},
        "values": {"狙い": "stop(w(x))"},
        "terms": {"差": {"formula": f"mean((u(x) - a * {target})^2)"},
                  "形": {"formula": "mean((u(x) - x)^2)"}},
        "measures": {"追う値": {"formula": "mean(w(x))"}}
    }
    composer, _ = learn(tmp_path, definition, {
        "u": Net(1, 1), "w": Net(1, 1)
    }, epochs=1)
    assert composer.trainer_cfg.select_best


def test_resume_drops_the_old_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    最良の時点を選んでいた前のバージョンの保存から続きを学習しても, 保存された
    途中の時点には戻らず, 通しで学習した答えと同じになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        前のバージョンの選び方に替えるもの

    Returns
    ----------
    None
    """
    whole = solution(learn(tmp_path / "whole", firms("式"), epochs=60,
                           rate=2e-2, seed=1)[1])
    with monkeypatch.context() as patch:
        patch.setattr(composing, "choose_best", lambda *parts: None)
        old, run_dir = learn(tmp_path / "old", firms("式"), epochs=30,
                             rate=2e-2, seed=1)
    assert old.trainer_cfg.select_best and old.checkpoint.best_epoch < 30
    with pytest.warns(UserWarning, match="再開元のベストモデルは使わずに"):
        again, last_dir = learn(
            tmp_path / "again", firms("式"), epochs=60, rate=2e-2, seed=1,
            resume_from=str(run_dir / "last.pt")
        )
    assert solution(last_dir) == whole
    assert not (last_dir / "best.pt").exists()
    assert whole["甲"] == pytest.approx([30], abs=0.05)


@pytest.mark.parametrize("written", [{}, {"monitor": "valid/甲の損"}])
def test_config_keeps_only_written_choice(
    tmp_path: Path, written: dict
) -> None:
    """
    config.yaml には使う人が書いた選び方だけを残し, 自動で決めた選び方は
    run.json にだけ残すことを確認する関数

    config.yaml は, Scheduler の引数を補ったときに書き直す. 自動で決めた値が入る
    と, 設定を引き継いだ別の課題でも使われる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    written: dict
        使う人が書いた trainer の項目

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, firms("式", best="離れ方"), epochs=2,
                              settle=True, **written)
    config = OmegaConf.load(run_dir / "config.yaml")
    assert config.scheduler.params.T_max == 2
    assert config.trainer.monitor == written.get("monitor")
    assert composer.experiment.cfg.trainer.monitor == written.get("monitor")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["monitor"] == written.get("monitor", "valid/離れ方")
    assert run["select_best"] and run["mode"] == "min"


def test_config_keeps_choice_of_last_moment(tmp_path: Path) -> None:
    """
    最後の時点を残すと自動で決めた課題でも, config.yaml の select_best は変えな
    いことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    composer, run_dir = learn(tmp_path, firms("式"), epochs=2, settle=True)
    assert OmegaConf.load(run_dir / "config.yaml").trainer.select_best
    assert not composer.trainer_cfg.select_best
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert not run["select_best"]


def test_direction_reaches_the_scheduler(tmp_path: Path) -> None:
    """
    大きいほど良い値で選ぶ課題では, 最良の時点と, 伸びが止まったら学習率を下げ
    る Scheduler の両方が, 大きい方を良いとみなすことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    definition = firms("式", best="近さ", measures={
        "近さ": {"formula": "-abs(甲 - 30)", "better": "higher"}
    })
    composer, run_dir = learn(tmp_path, definition, epochs=2,
                              scheduler={"name": "ReduceLROnPlateau"})
    assert composer.scheduler.mode == "max"
    assert composer.checkpoint.mode == "max"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "max"
    assert OmegaConf.load(run_dir / "config.yaml").trainer.mode == "min"
