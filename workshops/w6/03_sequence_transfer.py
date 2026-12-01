"""W6 · Step 3: Workshop 2 recurrent models and domain-transfer strategies.

Arms (see ``src/transfer.py``): GRU T0, T0_frozen, T1_frozen, T1_finetune, T2 and
LSTM T0, T1_finetune; ablations A2 (naive preprocessing) and A3 (class weights)
on GRU T0. Each arm is trained with several seeds; every run writes its test
predictions to ``artifacts/predictions/`` and its weights to
``checkpoints/sequence/``. Finished runs are skipped, so the script can resume.

    python 03_sequence_transfer.py                 # everything
    python 03_sequence_transfer.py --only hp       # learning-rate grid only
    python 03_sequence_transfer.py --only transfer --seeds 0 1 2
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from src.constants import ARTIFACTS_DIR, CHECKPOINT_DIR, SEED, SERIES
from src.data import Prepared, save_predictions
from src.transfer import build_and_train, predict_proba, pretrain_forecaster

torch.set_num_threads(2)
OUT = ARTIFACTS_DIR / "sequence"
CKPT = CHECKPOINT_DIR / "sequence"
BASE_HP = {"hidden_dim": 64, "layer_dim": 2, "batch_size": 128}   # W2 architecture
LR_GRID = [(1e-4, 1e-5), (3e-4, 1e-5), (1e-3, 1e-5), (3e-3, 1e-5), (3e-4, 1e-3), (1e-3, 1e-3)]

TRANSFER_ARMS = [("gru", "T0"), ("gru", "T0_frozen"), ("gru", "T1_frozen"),
                 ("gru", "T1_finetune"), ("gru", "T2"), ("lstm", "T0"), ("lstm", "T1_finetune")]


def run_name(cell, strategy, seed, tag=""):
    return f"W2_{cell.upper()}_{strategy}{tag}_s{seed}"


def done(name):
    return (ARTIFACTS_DIR / "predictions" / f"{name}.csv").exists()


def record(prep, name, model, log, hp, started, extra=None):
    proba = predict_proba(model, prep.x_current)
    meta = {"family": "sequence (W2)", "hp": hp, **{k: v for k, v in log.items() if k not in ("train", "warmup")},
            "best_epoch": log["train"]["best_epoch"], "stop_log_loss": log["train"]["stop_log_loss"],
            "seconds": round(time.time() - started, 1), **(extra or {})}
    save_predictions(name, prep, proba, meta)
    torch.save({"state_dict": model.state_dict(), "hp": hp, "meta": meta}, CKPT / f"{name}.pt")
    hist = log["train"]["history"]
    if "warmup" in log:
        hist = [dict(h, phase="warmup") for h in log["warmup"]["history"]] + \
               [dict(h, phase="finetune") for h in hist]
    pd.DataFrame(hist).to_csv(OUT / "histories" / f"{name}.csv", index=False)
    print(f"{name}: epoch {meta['best_epoch']} stop log-loss {meta['stop_log_loss']:.4f} "
          f"({meta['seconds']} s)", flush=True)


def lr_grid(prep):
    """Small learning-rate / weight-decay grid on GRU T0 (seed 0), chosen on stop."""
    path = OUT / "hp_grid.csv"
    if path.exists():
        grid = pd.read_csv(path)
    else:
        rows = []
        for lr, wd in LR_GRID:
            hp = {**BASE_HP, "lr": lr, "weight_decay": wd}
            t = time.time()
            _, log = build_and_train("gru", "T0", prep.x_current, prep.y, prep.idx("fit"),
                                     prep.idx("stop"), hp, seed=0)
            rows.append({"lr": lr, "weight_decay": wd, "stop_log_loss": log["train"]["stop_log_loss"],
                         "best_epoch": log["train"]["best_epoch"], "seconds": time.time() - t})
            print(rows[-1], flush=True)
        grid = pd.DataFrame(rows)
        grid.to_csv(path, index=False)
    best = grid.sort_values("stop_log_loss").iloc[0]
    return {**BASE_HP, "lr": float(best["lr"]), "weight_decay": float(best["weight_decay"])}


def get_forecaster(prep, hp):
    """T2 pretext model, trained once (seed 110) and shared by the T2 seeds."""
    path = CKPT / "T2_forecaster_gru.pt"
    s = len(SERIES)
    from src.models import RecurrentForecaster
    if path.exists():
        ck = torch.load(path, weights_only=False)
        model = RecurrentForecaster("gru", prep.x_current.shape[2], s, 12, hp["hidden_dim"], hp["layer_dim"])
        model.load_state_dict(ck["state_dict"])
        return model
    t = time.time()
    model, log = pretrain_forecaster("gru", prep.x_current, prep.idx("fit"), prep.idx("stop"),
                                     slice(0, s), slice(s, 2 * s), seed=SEED, lr=hp["lr"],
                                     weight_decay=hp["weight_decay"], batch_size=hp["batch_size"])
    torch.save({"state_dict": model.state_dict(), "log": log}, path)
    pd.DataFrame(log["history"]).to_csv(OUT / "histories" / "T2_forecaster_gru.csv", index=False)
    (OUT / "T2_forecaster.json").write_text(json.dumps(
        {"stop_masked_mse": log["stop_masked_mse"], "last_value_mse": log["last_value_mse"],
         "seconds": time.time() - t}, indent=2))
    print("forecaster", log["stop_masked_mse"], "vs last value", log["last_value_mse"], flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["hp", "transfer", "ablations"], default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    (OUT / "histories").mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)

    prep = Prepared()
    prep.x_current = prep.x_medical
    hp = lr_grid(prep)
    (OUT / "selected_hp.json").write_text(json.dumps(hp, indent=2))
    if args.only == "hp":
        return
    fit, stop = prep.idx("fit"), prep.idx("stop")

    if args.only in (None, "transfer"):
        forecaster = get_forecaster(prep, hp)
        for seed in args.seeds:
            for cell, strategy in TRANSFER_ARMS:
                name = run_name(cell, strategy, seed)
                if done(name):
                    continue
                t = time.time()
                model, log = build_and_train(cell, strategy, prep.x_current, prep.y, fit, stop, hp, seed,
                                             forecaster=forecaster if strategy == "T2" else None)
                record(prep, name, model, log, hp, t, {"arm": f"{cell.upper()} {strategy}"})

    if args.only in (None, "ablations"):
        pos_weight = float((prep.y[fit] == 0).sum() / (prep.y[fit] == 1).sum())
        for seed in args.seeds:
            # A3: class weights (pos_weight = negatives / positives)
            name = run_name("gru", "T0", seed, "_posweight")
            if not done(name):
                t = time.time()
                model, log = build_and_train("gru", "T0", prep.x_current, prep.y, fit, stop, hp, seed,
                                             pos_weight=pos_weight)
                record(prep, name, model, log, hp, t, {"arm": "GRU T0 + pos_weight", "pos_weight": pos_weight})
            # A2: naive preprocessing (raw values, no ranges/BP merge/log/masks/delta-t)
            name = run_name("gru", "T0", seed, "_naive")
            if not done(name):
                prep.x_current = prep.x_naive
                t = time.time()
                model, log = build_and_train("gru", "T0", prep.x_current, prep.y, fit, stop, hp, seed)
                record(prep, name, model, log, hp, t, {"arm": "GRU T0 naive input"})
                prep.x_current = prep.x_medical


if __name__ == "__main__":
    main()
