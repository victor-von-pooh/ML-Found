from typing import Any

# Optimizer と Scheduler の説明と, 引数の説明と範囲の表
# PyTorch を読まないモジュールに置く (画面のアプリが, torch を読まずに
# 引数の名前を受け取れるように). 引数の仕様は registry.py が組み立てる

# 学習の結果ではなく実装の都合で使う引数 (画面では詳細設定として扱う)
ADVANCED = {
    "foreach", "capturable", "differentiable", "fused", "last_epoch",
    "verbose", "maximize"
}

# Optimizer の説明 (無いものは説明なしで, 引数だけを返す設定)
OPTIMIZER_NOTES = {
    "Adam": "勾配の 1 次と 2 次のモーメントで学習率を調整する。多くの問題で最初に試す選択肢",
    "AdamW": "Adam の重み減衰を勾配から切り離したもの。Transformer などで標準的",
    "SGD": "確率的勾配降下法。momentum と組み合わせて画像分類などで使う",
    "RMSprop": "勾配の 2 乗の移動平均で学習率を調整する",
    "LBFGS": "準ニュートン法。小さなデータのフルバッチ学習向け (closure を自動で渡す)",
    "Adagrad": "パラメータごとに、過去の勾配の 2 乗の和で学習率を下げる",
    "Adadelta": "Adagrad の学習率が下がり続ける問題を移動平均で抑えたもの",
    "Adamax": "Adam の 2 次のモーメントを無限ノルムにしたもの",
    "NAdam": "Adam に Nesterov の加速を加えたもの",
    "RAdam": "学習の初期に Adam の分散を補正するもの",
    "ASGD": "重みの平均を取る確率的勾配降下法",
    "Rprop": "勾配の符号だけで更新するフルバッチ向けの方法",
    "Adafactor": "2 次のモーメントを分解して省メモリにしたもの"
}

# そのままでは ML-Found で使えない Optimizer と理由
UNSUPPORTED = {
    "Muon": "2 次元の重みだけを受け付けるので、他の Optimizer と組み合わせが必要",
    "SparseAdam": "疎な勾配 (nn.Embedding の sparse=True など) だけを受け付ける"
}

# Scheduler の説明
SCHEDULER_NOTES = {
    "StepLR": "step_size エポックごとに学習率を gamma 倍にする",
    "MultiStepLR": "milestones のエポックで学習率を gamma 倍にする",
    "ExponentialLR": "毎エポック学習率を gamma 倍にする",
    "CosineAnnealingLR": "T_max エポックかけて学習率をコサインの形で eta_min まで下げる",
    "CosineAnnealingWarmRestarts": "コサインの形で下げて T_0 ごとに戻す",
    "ReduceLROnPlateau": "監視する指標が改善しなくなったら学習率を下げる",
    "OneCycleLR": "1 周期で学習率を上げてから下げる (scheduler.interval は step)",
    "LinearLR": "total_iters かけて学習率の倍率を線形に変える",
    "ConstantLR": "total_iters の間だけ学習率を factor 倍にする",
    "CyclicLR": "base_lr と max_lr の間を周期的に動かす (interval は step)",
    "PolynomialLR": "total_iters かけて学習率を多項式の形で下げる"
}

# 引数の説明と範囲 (名前ごとに, 2 つ以上の Optimizer が持つ引数)
# 説明の最初の文 (「。」の前) は, 画面が項目の名前として使う短い名詞に
# する. 真偽値の引数も名詞にする (画面は値を「する」「しない」で出すため).
# 範囲は意味のある値の範囲で, PyTorch の確認より狭いものもある
# (momentum の上限など). torch のクラスでは, 範囲の外の値を学習の前にエラー
OPTIMIZER_PARAM_NOTES: dict[str, dict[str, Any]] = {
    "lr": {"description": "学習率", "minimum": 0.0},
    "weight_decay": {"description": "重み減衰の強さ", "minimum": 0.0},
    "momentum": {
        "description": "モメンタムの係数", "minimum": 0.0, "maximum": 1.0
    },
    "betas": {
        "description": "1 次と 2 次のモーメントの減衰率", "minimum": 0.0,
        "maximum": 1.0, "exclusive_maximum": True
    },
    "eps": {"description": "0 除算を避ける小さな値", "minimum": 0.0},
    "nesterov": {"description": "Nesterov モメンタム"},
    "amsgrad": {"description": "AMSGrad"},
    "decoupled_weight_decay": {"description": "勾配から切り離した重み減衰"},
    # 以下は学習の結果ではなく実装の都合で使う引数
    "maximize": {"description": "目的関数の最大化"},
    "foreach": {"description": "まとめて計算する実装"},
    "fused": {"description": "1 つにまとめた計算の実装"},
    "capturable": {"description": "CUDA グラフでの記録への対応"},
    "differentiable": {"description": "Optimizer の更新を通した微分"}
}

# 引数の説明と範囲 (名前ごとに, 2 つ以上の Scheduler が持つ引数)
SCHEDULER_PARAM_NOTES: dict[str, dict[str, Any]] = {
    "gamma": {"description": "学習率に掛ける倍率", "minimum": 0.0},
    "eta_min": {"description": "コサインで下げる学習率の最小値"},
    "max_lr": {"description": "学習率の最大値", "minimum": 0.0},
    "total_iters": {"description": "学習率を変える回数"},
    "cycle_momentum": {"description": "モメンタムの周期での変化"},
    "base_momentum": {"description": "モメンタムの下限"},
    "max_momentum": {"description": "モメンタムの上限"}
}

# 名前ごとの引数の説明と範囲 (全てのクラスで共通. 上の 2 つの表は名前が
# 重ならない)
PARAM_NOTES: dict[str, dict[str, Any]] = {
    **OPTIMIZER_PARAM_NOTES, **SCHEDULER_PARAM_NOTES
}

# 1 つのクラスだけが持つ引数と, 同じ名前でもクラスによって意味が違う引数の
# 説明 (上の説明より優先)
# 範囲は PyTorch が初期化で確かめる範囲か, 外れると学習中に 0 除算になる
# 範囲. 範囲は両端を含み, 端を含まない場合は exclusive_minimum などで指定
CLASS_PARAM_NOTES: dict[tuple[str, str], dict[str, Any]] = {
    # Optimizer
    ("SGD", "dampening"): {
        "description": "モメンタムの減衰", "minimum": 0.0, "maximum": 1.0
    },
    ("RMSprop", "alpha"): {"description": "勾配の 2 乗の移動平均の係数"},
    ("RMSprop", "centered"): {"description": "勾配の中心化"},
    ("Adadelta", "rho"): {"description": "勾配の 2 乗の移動平均の係数"},
    ("Adagrad", "lr_decay"): {"description": "学習率の減衰"},
    ("Adagrad", "initial_accumulator_value"): {
        "description": "勾配の 2 乗の和の初期値"
    },
    ("NAdam", "momentum_decay"): {"description": "モメンタムの減衰の速さ"},
    ("Adafactor", "eps"): {"description": "0 除算を避ける小さな値の組"},
    ("Adafactor", "beta2_decay"): {
        "description": "2 次モーメントの減衰の指数"
    },
    ("Adafactor", "d"): {"description": "更新の大きさを抑える閾値"},
    # ASGD は lambd を, 重みを縮める項と学習率を下げる式の両方に使用
    ("ASGD", "lambd"): {"description": "重みと学習率の減衰の係数"},
    ("ASGD", "alpha"): {"description": "学習率を下げる指数"},
    ("ASGD", "t0"): {"description": "平均を取り始めるステップ"},
    ("Rprop", "etas"): {"description": "更新の幅を減らす倍率と増やす倍率"},
    ("Rprop", "step_sizes"): {"description": "更新の幅の下限と上限"},
    ("LBFGS", "max_iter"): {
        "description": "1 ステップの最大の反復回数", "minimum": 1
    },
    ("LBFGS", "max_eval"): {"description": "1 ステップの関数評価の最大回数"},
    ("LBFGS", "tolerance_grad"): {"description": "反復を止める勾配の大きさ"},
    ("LBFGS", "tolerance_change"): {
        "description": "反復を止める値の変化の大きさ"
    },
    ("LBFGS", "history_size"): {
        "description": "保存する過去の勾配の数", "minimum": 1
    },
    ("LBFGS", "line_search_fn"): {
        "description": "直線探索の方法。strong_wolfe か、使わない場合は null"
    },
    # Scheduler
    ("StepLR", "step_size"): {
        "description": "学習率を下げる間隔。単位はエポック", "minimum": 1
    },
    ("MultiStepLR", "milestones"): {"description": "学習率を下げるエポック"},
    ("CosineAnnealingLR", "T_max"): {
        "description": "学習率が最小になるまでの回数。interval が step なら"
        "ステップ数",
        "minimum": 1
    },
    ("CosineAnnealingWarmRestarts", "T_0"): {
        "description": "最初に学習率を戻すまでのエポック数", "minimum": 1
    },
    ("CosineAnnealingWarmRestarts", "T_mult"): {
        "description": "学習率を戻すたびに周期に掛ける倍率", "minimum": 1
    },
    ("ReduceLROnPlateau", "mode"): {
        "description": "監視する指標の向き。省略すると ML-Found が trainer.mode を使用"
    },
    ("ReduceLROnPlateau", "patience"): {
        "description": "改善しなくても待つ判定の回数。判定は既定で毎エポック",
        "minimum": 0
    },
    ("ReduceLROnPlateau", "factor"): {
        "description": "改善しないときに学習率に掛ける倍率",
        "minimum": 0.0, "maximum": 1.0, "exclusive_maximum": True
    },
    ("ReduceLROnPlateau", "min_lr"): {
        "description": "学習率の下限", "minimum": 0.0
    },
    ("ReduceLROnPlateau", "eps"): {
        "description": "無視する学習率の変化の大きさ", "minimum": 0.0
    },
    ("ReduceLROnPlateau", "threshold"): {
        "description": "改善とみなす最小の変化"
    },
    ("ReduceLROnPlateau", "threshold_mode"): {
        "description": "改善の測り方。rel は threshold を割合として、abs は"
        "差として使う"
    },
    ("ReduceLROnPlateau", "cooldown"): {
        "description": "学習率を下げた後に待つ回数"
    },
    ("CyclicLR", "mode"): {
        "description": "周期の形。triangular, triangular2, exp_range から選ぶ"
    },
    # exp_range では, 周期の振幅に反復ごとに gamma を掛ける
    ("CyclicLR", "gamma"): {
        "description": "exp_range で周期の振幅に掛ける倍率", "minimum": 0.0
    },
    ("CyclicLR", "base_lr"): {"description": "周期の下端の学習率"},
    ("CyclicLR", "step_size_up"): {
        "description": "学習率を上げるステップ数", "minimum": 1
    },
    ("CyclicLR", "step_size_down"): {
        "description": "学習率を下げるステップ数。省略すると step_size_up と同じ"
    },
    ("CyclicLR", "scale_mode"): {
        "description": "振幅の倍率を変える単位。cycle は周期ごと、iterations は"
        "ステップごと"
    },
    ("OneCycleLR", "total_steps"): {
        "description": "全ステップ数。省略すると epochs と steps_per_epoch から",
        "minimum": 1
    },
    ("OneCycleLR", "epochs"): {
        "description": "全体のエポック数。省略すると trainer.epochs",
        "minimum": 1
    },
    ("OneCycleLR", "steps_per_epoch"): {
        "description": "1 エポックのステップ数。省略すると学習用データのバッチ数",
        "minimum": 1
    },
    ("OneCycleLR", "pct_start"): {
        "description": "学習率を上げる期間の割合", "minimum": 0.0,
        "maximum": 1.0
    },
    ("OneCycleLR", "div_factor"): {
        "description": "最初の学習率を決める除数。最初の学習率は"
        " max_lr / div_factor",
        "minimum": 0.0, "exclusive_minimum": True
    },
    ("OneCycleLR", "final_div_factor"): {
        "description": "最後の学習率を決める除数。最後の学習率は最初の学習率の"
        " 1 / final_div_factor",
        "minimum": 0.0, "exclusive_minimum": True
    },
    ("OneCycleLR", "anneal_strategy"): {
        "description": "学習率の変え方。cos か linear"
    },
    # 真偽値なので名詞にする. する: 上げた後に最初の学習率へ戻し, 3 段目で
    # 下げきる. しない: 2 段目で下げきる
    ("OneCycleLR", "three_phase"): {
        "description": "3 段目での学習率の下げきり。しない場合は 2 段目で下げきる"
    },
    ("ConstantLR", "factor"): {
        "description": "total_iters の間だけ学習率に掛ける倍率",
        "minimum": 0.0, "maximum": 1.0
    },
    ("LinearLR", "start_factor"): {
        "description": "最初の学習率の倍率",
        "minimum": 0.0, "maximum": 1.0, "exclusive_minimum": True
    },
    ("LinearLR", "end_factor"): {
        "description": "total_iters の後の学習率の倍率",
        "minimum": 0.0, "maximum": 1.0
    },
    ("PolynomialLR", "power"): {
        "description": "学習率を下げる多項式の次数", "minimum": 0.0
    }
}


def short_name(description: str) -> str:
    """
    引数の説明から, 画面が項目の名前に使う最初の文を取り出す関数

    Parameters
    ----------
    description: str
        引数の説明

    Returns
    ----------
    name: str
        説明の最初の文 (「。」の前)
    """
    name = description.split("。", 1)[0]

    return name


def joined(subject: str, name: str) -> str:
    """
    「<主語> は<名前>」の形の文を作る関数

    Parameters
    ----------
    subject: str
        主語 (クラスの名前か「ほか」)
    name: str
        名前

    Returns
    ----------
    text: str
        英数字の前後に空白を入れた文
    """
    # 英数字の前後の空白
    space = " " if name[:1].isascii() and name[:1].isalnum() else ""
    left = " " if subject[-1:].isascii() else ""
    text = f"{subject}{left}は{space}{name}"

    return text


def param_names(
    classes: dict[str, str], common: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """
    引数の名前から, 画面に出す項目の名前への辞書を作る関数

    1 つのクラスだけが持つ引数は, 名前の後ろの括弧にクラスの名前を添える.
    クラスによって意味が違う引数は, 引数の名前の後ろの括弧にクラスごとの
    意味を書く

    Parameters
    ----------
    classes: dict[str, str]
        クラスの名前からクラスの説明への辞書 (OPTIMIZER_NOTES など)
    common: dict[str, dict[str, Any]]
        2 つ以上のクラスが持つ引数の説明 (OPTIMIZER_PARAM_NOTES など)

    Returns
    ----------
    names: dict[str, str]
        引数の名前から項目の名前への辞書
    """
    # クラスごとの説明を, 引数の名前と項目の名前ごとにまとめる
    by_param: dict[str, dict[str, list[str]]] = {}
    for (cls, param), note in CLASS_PARAM_NOTES.items():
        if cls in classes:
            name = short_name(note["description"])
            by_param.setdefault(param, {}).setdefault(name, []).append(cls)

    names = {}
    for param in sorted(set(common) | set(by_param)):
        base = (
            short_name(common[param]["description"]) if param in common
            else None
        )
        others = {
            name: owners for name, owners in by_param.get(param, {}).items()
            if name != base
        }
        if not others and base is not None:
            names[param] = base
        elif base is None and len(others) == 1:
            ((name, owners),) = others.items()
            names[param] = (
                f"{name} ({owners[0]})" if len(owners) == 1 else name
            )
        else:
            # 意味がクラスで分かれる引数 (共通の説明は「ほか」として最後)
            parts = [
                joined(", ".join(owners), name)
                for name, owners in others.items()
            ]
            if base is not None:
                parts.append(joined("ほか", base))
            names[param] = f"{param} ({'、'.join(parts)})"

    return names


# Optimizer と Scheduler の引数の画面に出す名前 (引数の名前から名前への
# 辞書). 画面は表を写さずにここから読む (ML-Studio#271)
OPTIMIZER_PARAM_NAMES = param_names(OPTIMIZER_NOTES, OPTIMIZER_PARAM_NOTES)
SCHEDULER_PARAM_NAMES = param_names(SCHEDULER_NOTES, SCHEDULER_PARAM_NOTES)
