"""Optuna search, same protocol as ``trajectory_models/tune.py``.

Each trial runs the whole pipeline on ``fit`` (early stopping on ``stop``) and
returns the loss on ``tune`` (last origin). The study is stored in SQLite and
resumed if interrupted; only finished trials count towards the budget.
"""

import hashlib
import json
import time

import numpy as np
import torch

from .config import (BATCH_SIZE, EPOCHS, FINETUNE_LR_FACTOR, HEAD, HIDDEN_DIMS, INPUT_WEEKS,
                     LAYER_DIM_RANGE, LR_RANGE, N_TRIALS, OPTUNA_DIR, PATIENCE, SEED, TARGETS,
                     DROP_DAYS, WEIGHT_DECAY_RANGE)
from .train import eval_loss, fit_pipeline, predict


def _contract(data):
    """Fingerprint of data, protocol and search space: a study is only resumed when it matches."""
    return {
        "task": "weekly_trajectory", "head": HEAD, "input_weeks": INPUT_WEEKS,
        "drop_days": DROP_DAYS, "targets": list(TARGETS), "batch_size": BATCH_SIZE,
        "epochs": EPOCHS, "patience": PATIENCE, "finetune_lr_factor": FINETUNE_LR_FACTOR,
        "space": {"hidden": list(HIDDEN_DIMS), "layers": list(LAYER_DIM_RANGE),
                  "lr": list(LR_RANGE), "wd": list(WEIGHT_DECAY_RANGE)},
        "sizes": {k: int(len(data[k][0])) for k in ("fit_all", "stop_all", "fit_last", "tune_last")},
        "torch": torch.__version__,
    }


def tune(data, n_trials=N_TRIALS, seed=SEED, optuna_dir=OPTUNA_DIR):
    """Search layer_dim, hidden_dim, lr, weight_decay. Returns (study, best_params)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    optuna_dir.mkdir(parents=True, exist_ok=True)
    contract = _contract(data)
    tag = hashlib.sha1(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    study = optuna.create_study(
        study_name=f"weekly_lstm_{tag}",
        storage=f"sqlite:///{(optuna_dir / 'weekly_lstm_study.sqlite3').as_posix()}",
        load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=max(1, min(3, n_trials // 2))),
    )
    study.set_user_attr("contract", contract)

    def objective(trial):
        params = {
            "layer_dim": trial.suggest_int("layer_dim", *LAYER_DIM_RANGE),
            "hidden_dim": trial.suggest_categorical("hidden_dim", list(HIDDEN_DIMS)),
            "lr": trial.suggest_float("lr", *LR_RANGE, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
            "batch_size": BATCH_SIZE, "head": HEAD,
        }
        t0 = time.time()
        print(f"trial {trial.number}: {params}", flush=True)
        models = fit_pipeline(data, params, seed=seed + trial.number)
        model, sc = models["finetuned"]
        tune_loss = eval_loss(model, *data["tune_last"], sc)
        mae = np.abs(predict(model, data["tune_last"][0], sc) - data["tune_last"][1]).mean(0)
        trial.set_user_attr("n_parameters", int(sum(p.numel() for p in model.parameters())))
        trial.set_user_attr("epochs_rolling", len(models["rolling"][0].history))
        trial.set_user_attr("epochs_finetune", len(model.history))
        trial.set_user_attr("tune_mae", [float(v) for v in mae])
        print(f"trial {trial.number}: tune_loss={tune_loss:.5f} | tune MAE={np.round(mae, 4)} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return tune_loss

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, n_trials - done)
    print(f"Optuna budget={n_trials} | remaining={remaining}", flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)

    best_params = {**study.best_params, "batch_size": BATCH_SIZE, "head": HEAD}
    study.trials_dataframe().to_csv(optuna_dir / "weekly_lstm_trials.csv", index=False)
    (optuna_dir / "weekly_lstm_best_params.json").write_text(json.dumps(best_params, indent=2))
    print(f"best trial #{study.best_trial.number}: tune_loss={study.best_value:.5f} | {best_params}")
    return study, best_params
