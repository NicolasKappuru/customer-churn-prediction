"""W6 · Step 4: Workshop 4 autoencoders on the medical domain.

As in W4 (churners as anomalies of the non-churn population), a dense AE and a
VAE are trained only on *survivors* of ``fit``; in-hospital death is scored as an
anomaly through the reconstruction error. Inputs are the standardised tabular
features (median imputation + missing indicators, fitted on ``fit``).

Outputs (``artifacts/predictions``):

- ``W4_AE`` / ``W4_VAE``: reconstruction error, turned into a probability with a
  one-variable logistic recalibration on ``fit`` (as SAPS-I and SOFA).
- ``W4_AE_latent_LR``: logistic regression on the AE latent code (W4
  "representation comparison" with the supervised models).

The size of the latent space (AE) and beta (VAE) are chosen on the AUROC of
``stop``, as in the W4 sweep (z = 8 / 16 / 32, beta = 0.5 / 1 / 4).
"""

import copy
import json

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.constants import ARTIFACTS_DIR, CHECKPOINT_DIR, SEED
from src.data import Prepared, save_predictions
from src.models import TabularAE, TabularVAE
from src.plotting import DIED, SURVIVED, plt, save

torch.set_num_threads(2)
OUT = ARTIFACTS_DIR / "autoencoders"
CKPT = CHECKPOINT_DIR / "autoencoders"
EPOCHS, PATIENCE, BATCH, LR = 200, 10, 128, 1e-3


def features(prep):
    fit = prep.idx("fit")
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(prep.tabular.iloc[fit])
    Z = imp.transform(prep.tabular)
    sc = StandardScaler().fit(Z[fit])
    Z = np.clip(sc.transform(Z), -6, 6).astype(np.float32)
    return Z


def train(kind, X, train_idx, val_idx, z_dim, beta=1.0, seed=SEED):
    torch.manual_seed(seed)
    model = TabularAE(X.shape[1], z_dim=z_dim) if kind == "ae" else TabularVAE(X.shape[1], z_dim=z_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    Xt, Xv = torch.as_tensor(X[train_idx]), torch.as_tensor(X[val_idx])

    def loss_fn(xb, epoch):
        if kind == "ae":
            rec, _ = model(xb)
            return ((rec - xb) ** 2).mean()
        rec, mu, logvar = model(xb)
        anneal = min(1.0, epoch / 10)          # KL warm-up, as in W4
        return ((rec - xb) ** 2).sum(1).mean() / xb.shape[1] + beta * anneal * TabularVAE.kl(mu, logvar) / xb.shape[1]

    best, best_loss, bad, hist = None, np.inf, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(Xt)))
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(Xt[b], epoch)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(Xv, epoch).item()
        hist.append({"epoch": epoch, "val_loss": v})
        if v < best_loss - 1e-5:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), v, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best)
    return model, hist


@torch.no_grad()
def recon_error(model, X):
    model.eval()
    out = model(torch.as_tensor(X))
    return ((out[0] - torch.as_tensor(X)) ** 2).mean(1).numpy()


@torch.no_grad()
def latent(model, X):
    model.eval()
    out = model(torch.as_tensor(X))
    return out[1].numpy()     # AE: z; VAE: mu


def recalibrate(score, prep):
    fit = prep.idx("fit")
    s = np.log(score)[:, None]
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(s[fit], prep.y[fit])
    return lr.predict_proba(s)[:, 1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    prep = Prepared()
    X = features(prep)
    y = prep.y
    fit, stop = prep.idx("fit"), prep.idx("stop")
    fit_neg, stop_neg = fit[y[fit] == 0], stop[y[stop] == 0]

    rows, models = [], {}
    for kind, grid in (("ae", [(8, 1.0), (16, 1.0), (32, 1.0)]), ("vae", [(16, 0.5), (16, 1.0), (16, 4.0)])):
        for z, beta in grid:
            model, hist = train(kind, X, fit_neg, stop_neg, z, beta)
            err = recon_error(model, X)
            rows.append({"model": kind.upper(), "z_dim": z, "beta": beta if kind == "vae" else None,
                         "epochs": len(hist), "stop_recon_survivors": hist[-1]["val_loss"],
                         "stop_auroc": roc_auc_score(y[stop], err[stop]),
                         "stop_auprc": average_precision_score(y[stop], err[stop])})
            models[(kind, z, beta)] = (model, err)
            print(rows[-1], flush=True)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "sweep.csv", index=False)

    summary = {}
    for kind in ("ae", "vae"):
        best = sweep[sweep["model"] == kind.upper()].sort_values("stop_auroc").iloc[-1]
        key = (kind, int(best["z_dim"]), 1.0 if kind == "ae" else float(best["beta"]))
        model, err = models[key]
        name = f"W4_{kind.upper()}"
        torch.save({"state_dict": model.state_dict(), "z_dim": key[1], "beta": key[2]}, CKPT / f"{name}.pt")
        save_predictions(name, prep, recalibrate(err, prep),
                         {"family": "unsupervised (W4)", "z_dim": key[1], "beta": key[2],
                          "score": "reconstruction MSE, recalibrated on fit"})
        summary[name] = {"z_dim": key[1], "beta": key[2]}
        if kind == "ae":
            Z = latent(model, X)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[fit], y[fit])
            save_predictions("W4_AE_latent_LR", prep, lr.predict_proba(Z)[:, 1],
                             {"family": "unsupervised (W4) + LR", "z_dim": key[1]})
            # latent space figure (PCA of the code, test set)
            test = prep.idx("test")
            pc = PCA(2, random_state=SEED).fit(Z[fit]).transform(Z[test])
            fig, ax = plt.subplots(figsize=(5, 4.2))
            for label, color, nm in ((0, SURVIVED, "Survived"), (1, DIED, "Died")):
                sel = y[test] == label
                ax.scatter(pc[sel, 0], pc[sel, 1], s=8, alpha=0.5 if label else 0.25, color=color,
                           label=nm, edgecolors="none")
            ax.set_xlabel("PC 1 of AE latent code")
            ax.set_ylabel("PC 2")
            ax.legend()
            ax.set_title(f"AE latent space (z={key[1]}), test set C")
            save(fig, "ae_latent_pca", "autoencoders")

    # reconstruction-error distributions
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    test = prep.idx("test")
    _, err = models[("ae", summary["W4_AE"]["z_dim"], 1.0)]
    bins = np.linspace(np.log(err[test]).min(), np.log(err[test]).max(), 50)
    for label, color, nm in ((0, SURVIVED, "Survived"), (1, DIED, "Died")):
        ax.hist(np.log(err[test][y[test] == label]), bins=bins, density=True, alpha=0.55, color=color, label=nm)
    ax.set_xlabel("log reconstruction error (AE trained on survivors)")
    ax.set_ylabel("Density")
    ax.legend()
    save(fig, "ae_reconstruction_error", "autoencoders")
    (OUT / "selected.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
