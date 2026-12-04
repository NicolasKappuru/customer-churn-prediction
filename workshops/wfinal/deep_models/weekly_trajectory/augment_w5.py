"""W5 ablation: train the weekly LSTM with synthetic WGAN-GP customers added.

Same scenario as the W5 trajectory bridge (``w5/evaluation/w2_bridge.py``): the
WTimeGAN-v2 generator (Wasserstein loss with gradient penalty, TCN critic;
``w5/artifacts/wtimegan_tcn``) produced, for each class, as many synthetic
90-day users as there are real ``fit`` users, in the same v6 encoding. We add
50 % of the real fit size, drawn at the real fit churn rate, to the training
users; early stopping still uses the real ``stop`` users, and tune / March test
are real only. W5 found +50 % to be its best trajectory scenario.

The selected weekly variant ("last-origin only", tuned parameters stored in
``weekly_lstm.pt``) is trained with and without synthetic users for seeds
110-114, so the comparison is paired by seed. The augmented seed-110 model is
saved as ``weekly_lstm_w5.pt`` for the environment
(``WFINAL_TRAJ_CKPT=.../weekly_lstm_w5.pt``). w5 artifacts are read only.

Run from workshops/wfinal:  python -m deep_models.weekly_trajectory.augment_w5
"""

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .config import CHECKPOINT, EXPORT, FEATURE_DIR, LAST_WEEK, OUT_DIR, WFINAL_ROOT
from .data import load_data, weekly, windows
from .evaluation import bootstrap_diff, metrics
from .train import predict, save_checkpoint, train

W5_RUNS = WFINAL_ROOT.parent / "w5" / "artifacts" / "wtimegan_tcn"
FRACTION = 0.5
SEEDS = (110, 111, 112, 113, 114)
OUT_CKPT = OUT_DIR / "weekly_lstm_w5.pt"


def synthetic_users(n_fit, churn_rate, seed=0):
    """``FRACTION * n_fit`` synthetic users, both classes, at the real churn rate (as W5's mixed_synthetic_rows)."""
    n = int(round(FRACTION * n_fit))
    n_churn = int(round(n * churn_rate))
    rng = np.random.default_rng(seed)
    parts = []
    for label, k in ((1, n_churn), (0, n - n_churn)):
        X = np.load(W5_RUNS / f"label{label}" / "synthetic.npy", mmap_mode="r")
        idx = np.sort(rng.choice(len(X), size=k, replace=False))
        parts.append(np.asarray(X[idx], dtype=np.float32))
    return np.concatenate(parts)


def main():
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    params = ck["params"]
    data = load_data()
    split = data["split"]
    labels = pd.read_parquet(EXPORT / "labels_train_feb.parquet").is_churn.to_numpy()
    churn_rate = float(labels[split["fit"]].mean())
    synth = synthetic_users(len(split["fit"]), churn_rate)
    f_syn, y_syn = weekly(synth)
    xs, ys = windows(f_syn, y_syn, (LAST_WEEK,))
    x_fit, y_fit = data["fit_last"]
    x_aug, y_aug = np.concatenate([x_fit, xs]), np.concatenate([y_fit, ys])
    print(f"real fit users {len(x_fit)} | synthetic {len(xs)} (churn rate {churn_rate:.3f}) | params {params}")

    rows, preds = [], {}
    for seed in SEEDS:
        for name, (x, y) in (("real", (x_fit, y_fit)), ("real + 50% WGAN-GP", (x_aug, y_aug))):
            model, sc = train(x, y, *data["stop_last"], name, params=params, seed=seed, verbose=False)
            for part in ("tune", "test"):
                xe, ye = data[f"{part}_last"]
                p = predict(model, xe, sc)
                preds[(name, seed, part)] = p
                rows.append({"training": name, "seed": seed, "set": part, "best_epoch": int(np.argmin(model.history)) + 1,
                             **metrics(p, ye)})
            if name != "real" and seed == SEEDS[0]:
                save_checkpoint(model, sc, OUT_CKPT, params,
                                {"variant": ck.get("variant"), "augmentation": f"+{int(FRACTION * 100)}% wtimegan_tcn",
                                 "seed": seed})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "w5_augmentation_metrics.csv", index=False)

    mcols = ["MAE_active_days", "MAE_log_secs", "MAE_log_songs", "AUC_any_activity"]
    summary = []
    for part in ("tune", "test"):
        a = df[(df.set == part) & (df.training == "real")].set_index("seed")[mcols]
        b = df[(df.set == part) & (df.training != "real")].set_index("seed")[mcols]
        for c in mcols:
            summary.append({"set": part, "metric": c, "real": a[c].mean(), "real_sd": a[c].std(),
                            "augmented": b[c].mean(), "augmented_sd": b[c].std(), "diff": (b[c] - a[c]).mean(),
                            "aug_better_seeds": int(((b[c] < a[c]) if c.startswith("MAE") else (b[c] > a[c])).sum()),
                            "p_t": stats.ttest_rel(b[c], a[c]).pvalue})
    s = pd.DataFrame(summary)
    # Paired user bootstrap on March for seed 110 (the model used in the environment).
    ye = data["test_last"][1]
    for col, t in enumerate(("active_days", "log_secs", "log_songs")):
        d, lo, hi = bootstrap_diff(preds[("real + 50% WGAN-GP", SEEDS[0], "test")], preds[("real", SEEDS[0], "test")], ye, col)
        print(f"seed {SEEDS[0]} March, {t}: MAE(aug) - MAE(real) = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    s.to_csv(OUT_DIR / "w5_augmentation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    print("saved", OUT_CKPT)


if __name__ == "__main__":
    main()
