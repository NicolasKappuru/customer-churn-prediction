"""Preparation, training loop with KL warm-up (W4 protocol), encoding and checkpoints."""

import numpy as np
import pandas as pd
import torch

from .config import (ACTIVE_UNIT_THRESHOLD, BATCH_SIZE, CATEGORICAL, DEVICE, FEATURES, KL_ANNEAL_EPOCHS,
                     LR, MAX_EPOCHS, NUMERIC, PATIENCE, SEED)
from .model import VAE, VAEConfig, elbo
from .preprocess import TabularPreprocessor


def prepare(data):
    """Fit the preprocessor on ``fit`` (all manual customers) and build the tensors of every part."""
    frame = data["frame"]
    prep = TabularPreprocessor(NUMERIC, CATEGORICAL).fit(frame.iloc[data["split"]["fit"]])
    parts = {}
    for name, rows in data["split"].items():
        x_num, x_cat = prep.transform(frame.iloc[rows])
        parts[name] = (x_num.to(DEVICE), x_cat.to(DEVICE))
    return {"prep": prep, "parts": parts, "y": {k: data["y"][v] for k, v in data["split"].items()}}


def active_units(mu, threshold=ACTIVE_UNIT_THRESHOLD):
    """Latent dimensions with Var(mu) above the threshold (posterior-collapse detector)."""
    return int((np.var(mu, axis=0) > threshold).sum())


def _batches(n, bs, gen):
    perm = torch.randperm(n, generator=gen)
    return [perm[i:i + bs] for i in range(0, n, bs)]


@torch.no_grad()
def evaluate(model, x_num, x_cat, beta, bs=8192):
    """Mean (total, recon, kl) and mu on a set (eval mode: z = mu)."""
    model.eval()
    tot = rec = kl = 0.0
    mus = []
    for i in range(0, len(x_num), bs):
        mu, logvar, num_out, cat_logits = model(x_num[i:i + bs], x_cat[i:i + bs])
        t, r, k = elbo(num_out, x_num[i:i + bs], cat_logits, x_cat[i:i + bs], mu, logvar, beta, per_sample=True)
        tot += t.sum().item(); rec += r.sum().item(); kl += k.sum().item()
        mus.append(mu.cpu())
    n = len(x_num)
    return tot / n, rec / n, kl / n, torch.cat(mus).numpy()


def train_model(prepared, z_dim=16, beta=1.0, variational=True, seed=SEED, verbose=False):
    """Train on fit, early-stop on stop (only after the KL warm-up, as in W4).

    Returns (model, history DataFrame).
    """
    torch.manual_seed(seed)
    prep = prepared["prep"]
    cfg = VAEConfig(prep.numeric_dim, prep.cat_cardinalities, z_dim=z_dim,
                    beta=beta if variational else 0.0, variational=variational)
    model = VAE(cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    (xf_num, xf_cat), (xs_num, xs_cat) = prepared["parts"]["fit"], prepared["parts"]["stop"]
    gen = torch.Generator().manual_seed(seed)
    warmup = KL_ANNEAL_EPOCHS if variational else 0
    best, best_state, bad, rows = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        beta_t = cfg.beta * min(1.0, epoch / max(warmup, 1)) if variational else 0.0
        model.train()
        for idx in _batches(len(xf_num), BATCH_SIZE, gen):
            idx = idx.to(DEVICE)
            mu, logvar, num_out, cat_logits = model(xf_num[idx], xf_cat[idx])
            loss, _, _ = elbo(num_out, xf_num[idx], cat_logits, xf_cat[idx], mu, logvar, beta_t)
            opt.zero_grad(); loss.backward(); opt.step()
        v_tot, v_rec, v_kl, v_mu = evaluate(model, xs_num, xs_cat, cfg.beta)
        rows.append({"epoch": epoch, "beta_t": beta_t, "val_loss": v_tot, "val_recon": v_rec,
                     "val_kl": v_kl, "active_units": active_units(v_mu)})
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"  epoch {epoch:3d} beta_t={beta_t:.2f} val={v_tot:.3f} recon={v_rec:.3f} "
                  f"kl={v_kl:.3f} au={rows[-1]['active_units']}", flush=True)
        if epoch <= warmup:
            continue
        if v_tot < best - 1e-4:
            best, bad = v_tot, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    hist = pd.DataFrame(rows)
    model.best_epoch = int(hist.loc[hist["epoch"] > warmup, "val_loss"].idxmin() + 1) if len(hist) > warmup else len(hist)
    return model, hist


@torch.no_grad()
def encode(model, x_num, x_cat, bs=8192):
    """Deterministic representation: mu (eval mode)."""
    model.eval()
    return torch.cat([model.encode(x_num[i:i + bs], x_cat[i:i + bs])[0].cpu()
                      for i in range(0, len(x_num), bs)]).numpy()


@torch.no_grad()
def reconstruction(model, x_num, x_cat, bs=8192):
    """Per-element numeric MSE and mean categorical accuracy (z = mu)."""
    model.eval()
    se, acc = 0.0, 0.0
    for i in range(0, len(x_num), bs):
        _, _, num_out, cat_logits = model(x_num[i:i + bs], x_cat[i:i + bs])
        se += ((num_out - x_num[i:i + bs]) ** 2).sum().item()
        acc += sum((l.argmax(-1) == x_cat[i:i + bs, j]).float().sum().item() for j, l in enumerate(cat_logits))
    return se / x_num.numel(), acc / x_cat.numel()


def save_checkpoint(model, prep, path, segments=None, extra=None):
    """Weights + config + preprocessor + KMeans centres: everything the environment needs."""
    torch.save({"state_dict": model.state_dict(), "config": model.config.to_dict(),
                "preprocessor": prep.state_dict(), "features": FEATURES,
                "segments": segments, **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["config"])
    cfg["cat_cardinalities"] = tuple(cfg["cat_cardinalities"])
    cfg["hidden_dims"] = tuple(cfg["hidden_dims"])
    model = VAE(VAEConfig(**cfg)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, TabularPreprocessor.from_state_dict(ck["preprocessor"]), ck
