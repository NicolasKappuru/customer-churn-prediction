"""Sweep over beta / z, selection by segment quality, and diagnostics."""

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import AE_Z_DIM, BETAS, SEEDS, Z_DIMS
from .segments import choose_k, fit_kmeans, k_table, stability
from .train import active_units, encode, reconstruction, train_model


def run_sweep(prepared, betas=BETAS, z_dims=Z_DIMS, seeds=SEEDS, ae_z=AE_Z_DIM, verbose=True):
    """Train every (beta, z) x seed plus the deterministic AE; score each run on ``tune``.

    Returns (runs DataFrame, models dict keyed by (name, seed)).
    Per run: tune reconstruction (numeric MSE per element, categorical accuracy),
    KL, active units, best k and its silhouette, tune segment labels (for stability).
    """
    (xt_num, xt_cat) = prepared["parts"]["tune"]
    (xf_num, xf_cat) = prepared["parts"]["fit"]
    configs = [(f"VAE b={b} z={z}", z, b, True) for z in z_dims for b in betas] + [(f"AE z={ae_z}", ae_z, 0.0, False)]
    rows, models, labels = [], {}, {}
    for name, z, beta, variational in configs:
        for seed in seeds:
            t0 = time.time()
            model, hist = train_model(prepared, z_dim=z, beta=beta, variational=variational, seed=seed)
            mu_fit, mu_tune = encode(model, xf_num, xf_cat), encode(model, xt_num, xt_cat)
            kt = k_table(mu_fit, mu_tune)
            k = choose_k(kt)
            lab = fit_kmeans(mu_fit, k).predict(mu_tune)
            mse, acc = reconstruction(model, xt_num, xt_cat)
            best = hist.loc[hist["val_loss"].idxmin()]
            rows.append({"model": name, "z": z, "beta": beta, "variational": variational, "seed": seed,
                         "epochs": len(hist), "recon_mse": mse, "cat_acc": acc, "val_kl": best["val_kl"],
                         "active_units": active_units(mu_tune), "k": k,
                         "silhouette": float(kt.set_index("k").loc[k, "silhouette"]), "seconds": time.time() - t0})
            models[(name, seed)] = (model, hist)
            labels[(name, seed)] = lab
            if verbose:
                r = rows[-1]
                print(f"{name:16s} seed={seed} | mse={r['recon_mse']:.3f} kl={r['val_kl']:.2f} "
                      f"au={r['active_units']} k={k} sil={r['silhouette']:.3f} | {r['seconds']:.0f}s", flush=True)
    runs = pd.DataFrame(rows)
    # Stability: same model, different seeds, same tune customers.
    stab = {name: stability([labels[(name, s)] for s in seeds]) for name, *_ in configs}
    runs["stability_ari"] = runs["model"].map(stab)
    return runs, models, labels


def summarize(runs):
    """Mean over seeds per model, and the selection rank (VAEs only).

    Selection = best average rank of silhouette (higher), stability ARI (higher)
    and reconstruction MSE (lower). The ELBO is not used: it always prefers the
    smallest beta and says nothing about segment quality.
    """
    agg = runs.groupby(["model", "z", "beta", "variational"], as_index=False).agg(
        recon_mse=("recon_mse", "mean"), cat_acc=("cat_acc", "mean"), val_kl=("val_kl", "mean"),
        active_units=("active_units", "mean"), k=("k", lambda s: int(s.mode().iloc[0])),
        silhouette=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        stability_ari=("stability_ari", "first"), epochs=("epochs", "mean"))
    vae = agg["variational"]
    agg["rank"] = np.nan
    agg.loc[vae, "rank"] = (agg.loc[vae, "silhouette"].rank(ascending=False)
                            + agg.loc[vae, "stability_ari"].rank(ascending=False)
                            + agg.loc[vae, "recon_mse"].rank(ascending=True))
    return agg.sort_values(["variational", "rank"], ascending=[False, True]).reset_index(drop=True)


def select(summary):
    best = summary[summary["variational"]].sort_values(["rank", "silhouette"], ascending=[True, False]).iloc[0]
    return {"model": best["model"], "z": int(best["z"]), "beta": float(best["beta"])}


def linear_probe(train_x, train_y, eval_sets):
    """Churn AUC of a logistic regression on a representation (diagnostic: information kept)."""
    clf = LogisticRegression(max_iter=2000).fit(train_x, train_y)
    return {name: roc_auc_score(y, clf.predict_proba(x)[:, 1]) for name, (x, y) in eval_sets.items()}
