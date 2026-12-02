"""W6 · Step 5: Workshop 5 generative model for the minority class (ablation A3).

Reuses the W5 Wasserstein TimeGAN with the temporal-convolution critic
(``w5/models/WTimeGAN.py``, ``critic="tcn"``) without changes. As in W5 it is
trained per class, here only on the patients of ``fit`` who died (785 stays), to
generate synthetic deaths. The GAN sees value + mask + static channels; the
hours-since-last channels are rebuilt from the generated masks, binary channels
are rounded and ICU type is one-hot again, so every synthetic stay has the exact
input format of the GRU.

Quality (W5 metrics): Fréchet distance in the feature space of the W6 GRU T0
encoder, post-hoc discriminative score (real vs synthetic, accuracy - 0.5),
marginal statistics per channel. Downstream (A3), GRU T0 is retrained with
+50% and +100% synthetic deaths, and with the real deaths replaced by synthetic
ones ("synthetic deaths only", the analogue of W5 TSTR).

CPU budget: the W5 runs used 10,000 iterations per phase on a GPU; here the
budget is reduced (``ITERATIONS``) and stated in the report.
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.constants import ARTIFACTS_DIR, CHECKPOINT_DIR, N_HOURS, SERIES, W5_MODELS_DIR
from src.data import Prepared, save_predictions
from src.plotting import DIED, SERIES as PALETTE, plt, save
from src.transfer import build_and_train, predict_proba

sys.path.insert(0, str(W5_MODELS_DIR))
from WTimeGAN import wtimegan  # noqa: E402  (W5 code, unchanged)

torch.set_num_threads(2)
OUT = ARTIFACTS_DIR / "gan"
CKPT = CHECKPOINT_DIR / "gan"
S = len(SERIES)
ITERATIONS, JOINT_ITERATIONS = 1500, 1500
GAN_PARAMS = {  # W5 v2 (WTimeGAN-TCN) tuned values for the churn class, smaller budget
    "module": "gru", "hidden_dim": 28, "num_layer": 3, "batch_size": 128,
    "iterations": ITERATIONS, "joint_iterations": JOINT_ITERATIONS, "n_critic": 3,
    "g_lr": 1.6e-3, "d_lr": 6.4e-5, "critic": "tcn", "seed": 110, "log_every": 50,
    "device": "cpu",
}
SCENARIOS = {"plus50": 0.5, "plus100": 1.0, "synthetic_only": None}


def gan_channels(x):
    """Values + masks + static channels (the hours-since-last channels are derived)."""
    return np.concatenate([x[..., :2 * S], x[..., 3 * S:]], axis=2)


def rebuild(gen, n_static):
    """Generated (N, 48, 2S + static) -> full GRU input (N, 48, 3S + static)."""
    values = gen[..., :S]
    mask = (gen[..., S:2 * S] >= 0.5).astype(np.float32)
    static = gen[..., 2 * S:].mean(axis=1)                         # constant over time
    # static layout (medical_preprocessing.static_channels):
    # Age_missing, Age, Height_missing, Height, Gender_missing, Gender, ICUType_1..4
    for j in (0, 2, 4, 5):
        static[:, j] = (static[:, j] >= 0.5).astype(np.float32)
    icu = np.zeros_like(static[:, 6:10])
    icu[np.arange(len(icu)), static[:, 6:10].argmax(1)] = 1
    static[:, 6:10] = icu
    hours = np.arange(N_HOURS, dtype=np.float32)[None, :, None]
    last = np.where(mask > 0, hours, np.nan)
    last = pd.DataFrame(last.transpose(0, 2, 1).reshape(-1, N_HOURS)).ffill(axis=1).to_numpy()
    last = last.reshape(len(gen), S, N_HOURS).transpose(0, 2, 1)
    delta = (np.where(np.isnan(last), N_HOURS, hours - last) / N_HOURS).astype(np.float32)
    stat = np.repeat(static[:, None, :], N_HOURS, axis=1)
    return np.concatenate([values, mask, delta, stat], axis=2).astype(np.float32)


@torch.no_grad()
def encoder_features(model, x):
    model.eval()
    return model.encode(torch.as_tensor(x)).numpy()


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    prep = Prepared()
    X, y = prep.x_medical, prep.y
    fit, stop = prep.idx("fit"), prep.idx("stop")
    deaths = fit[y[fit] == 1]
    n_static = X.shape[2] - 3 * S

    synth_path = CKPT / "synthetic_deaths.npy"          # gitignored (33 MB)
    ckpt_path = CKPT / "wtimegan_tcn_deaths.pt"
    if synth_path.exists():
        synth = np.load(synth_path)
    elif ckpt_path.exists():   # regenerate from the versioned checkpoint
        from TimeGAN import generate_from_checkpoint
        gen = generate_from_checkpoint(torch.load(ckpt_path, weights_only=False), 2 * len(deaths), seed=110)
        synth = rebuild(np.stack(gen), n_static)
        np.save(synth_path, synth)
    else:
        t = time.time()
        params = {**GAN_PARAMS, "n_samples": 2 * len(deaths), "return_artifacts": True}
        gen, art = wtimegan(gan_channels(X[deaths]), params)
        synth = rebuild(np.stack(gen), n_static)
        np.save(synth_path, synth)
        torch.save(art["checkpoint"], CKPT / "wtimegan_tcn_deaths.pt")
        pd.DataFrame(art["history"]).to_csv(OUT / "wtimegan_history.csv", index=False)
        (OUT / "gan_run.json").write_text(json.dumps(
            {"params": GAN_PARAMS, "n_real_deaths": int(len(deaths)), "seconds": time.time() - t}, indent=2))

    # ---- quality ------------------------------------------------------------
    import torch as _t
    ref = _t.load(CHECKPOINT_DIR / "sequence" / "W2_GRU_T0_s0.pt", weights_only=False)
    from src.models import GRUModel
    enc = GRUModel(X.shape[2], ref["hp"]["hidden_dim"], ref["hp"]["layer_dim"])
    enc.load_state_dict(ref["state_dict"])
    f_real = encoder_features(enc, X[deaths])
    f_syn = encoder_features(enc, synth[: len(deaths)])
    f_surv = encoder_features(enc, X[fit[y[fit] == 0]][: len(deaths)])
    stop_deaths = stop[y[stop] == 1]
    f_real_stop = encoder_features(enc, X[stop_deaths])
    quality = {
        "frechet_synthetic_vs_real_deaths": frechet(f_real, f_syn),
        "frechet_real_survivors_vs_real_deaths": frechet(f_real, f_surv),
        "frechet_real_deaths_stop_vs_fit": frechet(f_real, f_real_stop),
    }
    # discriminative score: logistic regression on encoder features, 5-fold
    feats = np.vstack([f_real, f_syn])
    lab = np.r_[np.zeros(len(f_real)), np.ones(len(f_syn))]
    acc = cross_val_score(LogisticRegression(max_iter=2000), feats, lab, cv=5).mean()
    quality["discriminative_score"] = float(abs(acc - 0.5))
    # predicted risk of synthetic deaths under GRU T0 (W5: churn probability check)
    quality["mean_risk_real_deaths"] = float(predict_proba(enc, X[deaths]).mean())
    quality["mean_risk_synthetic_deaths"] = float(predict_proba(enc, synth).mean())
    quality["mask_rate_real"] = float(X[deaths][..., S:2 * S].mean())
    quality["mask_rate_synthetic"] = float(synth[..., S:2 * S].mean())
    (OUT / "quality.json").write_text(json.dumps(quality, indent=2))
    print(quality, flush=True)

    # marginals: mean hourly trajectory of a few series, real vs synthetic deaths
    show = ["GCS", "HR", "MAP", "BUN", "Lactate", "Urine"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, layout="constrained")
    for ax, s in zip(axes.ravel(), show):
        k = SERIES.index(s)
        ax.plot(X[deaths][..., k].mean(0), color=DIED, label="Real deaths (fit)")
        ax.plot(synth[..., k].mean(0), color=PALETTE[6], label="Synthetic deaths (WTimeGAN-TCN)")
        ax.set_title(f"{s} (standardised, mean per hour)")
    fig.legend(handles=axes[0, 0].get_lines(), loc="outside upper center", ncols=2)
    for ax in axes[1]:
        ax.set_xlabel("Hours since ICU admission")
    save(fig, "real_vs_synthetic_trajectories", "gan")

    # ---- downstream: GRU T0 with synthetic deaths --------------------------
    hp = json.loads((ARTIFACTS_DIR / "sequence" / "selected_hp.json").read_text())
    for seed in (0, 1, 2):
        for scen, share in SCENARIOS.items():
            name = f"W5aug_GRU_T0_{scen}_s{seed}"
            if (ARTIFACTS_DIR / "predictions" / f"{name}.csv").exists():
                continue
            rng = np.random.default_rng(seed)
            t = time.time()
            if share is None:   # real survivors + as many synthetic deaths as real ones
                fit_used = fit[y[fit] == 0]
                extra = synth[rng.choice(len(synth), len(deaths), replace=False)]
            else:
                fit_used = fit
                extra = synth[rng.choice(len(synth), int(share * len(deaths)), replace=False)]
            model, log = build_and_train("gru", "T0", X, y, fit_used, stop, hp, seed,
                                         x_extra=extra, y_extra=np.ones(len(extra), dtype=np.float32))
            meta = {"family": "sequence + W5 augmentation", "scenario": scen,
                    "n_synthetic": int(len(extra)), "best_epoch": log["train"]["best_epoch"],
                    "stop_log_loss": log["train"]["stop_log_loss"], "seconds": time.time() - t}
            save_predictions(name, prep, predict_proba(model, X), meta)
            print(name, meta, flush=True)


if __name__ == "__main__":
    main()
