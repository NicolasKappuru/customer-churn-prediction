"""Scaling, loss, training loop and the rolling -> fine-tune pipeline."""

import numpy as np
import torch
import torch.nn as nn

from .config import (DEFAULT_PARAMS, DEVICE, DROP_DAYS, EPOCHS, FINETUNE_LR_FACTOR, GRAD_CLIP_NORM,
                     INPUT_WEEKS, PATIENCE, SEED, TARGETS)
from .model import WeeklyLSTM


class Scaler:
    """Standardise the 14 weekly features and the two log amounts (fit on ``fit`` only)."""

    def fit(self, x, y):
        flat = x.reshape(-1, x.shape[-1])
        self.xm, self.xs = flat.mean(0), flat.std(0) + 1e-6
        self.ym, self.ys = y[:, 1:].mean(0), y[:, 1:].std(0) + 1e-6
        return self

    def x(self, x):
        return ((x - self.xm) / self.xs).astype(np.float32)


def loss_fn(out, y, sc):
    """BCE on the active fraction (binomial likelihood) + Huber on standardised log amounts."""
    l_act = nn.functional.binary_cross_entropy_with_logits(out[:, 0], y[:, 0] / 7.0)
    ym = torch.as_tensor(sc.ym, device=out.device)
    ys = torch.as_tensor(sc.ys, device=out.device)
    return l_act + nn.functional.huber_loss(out[:, 1:], (y[:, 1:] - ym) / ys)


def decode(out, sc):
    """Network outputs -> [active days (0..7), log1p seconds, log1p songs]."""
    out = out.detach().cpu().numpy()
    act = 7.0 / (1.0 + np.exp(-out[:, 0]))
    return np.column_stack([act, np.maximum(out[:, 1:] * sc.ys + sc.ym, 0.0)])


def predict(model, x, sc, bs=8192):
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            parts.append(decode(model(torch.from_numpy(sc.x(x[i:i + bs])).to(DEVICE)), sc))
    return np.concatenate(parts)


def eval_loss(model, x, y, sc, bs=8192):
    """Mean loss over a set (weighted by batch size)."""
    model.eval()
    xt, yt = torch.from_numpy(sc.x(x)).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(xt), bs):
            total += loss_fn(model(xt[i:i + bs]), yt[i:i + bs], sc).item() * len(xt[i:i + bs])
    return total / len(xt)


def train(x_fit, y_fit, x_stop, y_stop, label, params=None, epochs=EPOCHS, patience=PATIENCE,
          init=None, lr=None, seed=SEED, verbose=True):
    """Train from scratch, or fine-tune ``init=(model, scaler)`` keeping its scaler.

    ``params``: hidden_dim, layer_dim, lr, weight_decay, batch_size, head.
    Early stopping on the stop loss. Returns (model, scaler); ``model.history``
    holds the stop loss per epoch.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    torch.manual_seed(seed)
    if init is None:
        sc = Scaler().fit(x_fit, y_fit)
        model = WeeklyLSTM(hidden=int(params["hidden_dim"]), layers=int(params["layer_dim"]),
                           head=params["head"]).to(DEVICE)
    else:
        base, sc = init
        model = WeeklyLSTM(hidden=base.hidden, layers=base.layers, head=base.head_type).to(DEVICE)
        model.load_state_dict(base.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr or params["lr"], weight_decay=params["weight_decay"])
    bs = int(params["batch_size"])
    xf, yf = torch.from_numpy(sc.x(x_fit)).to(DEVICE), torch.from_numpy(y_fit).to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, history = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xf), generator=g).to(DEVICE)
        for i in range(0, len(xf), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:          # BatchNorm needs more than one sample
                continue
            opt.zero_grad()
            loss = loss_fn(model(xf[idx]), yf[idx], sc)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
        val = eval_loss(model, x_stop, y_stop, sc)
        history.append(val)
        if verbose:
            print(f"  [{label}] epoch {ep + 1:2d}  stop loss {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.history = history
    return model, sc


def fit_pipeline(data, params=None, seed=SEED, verbose=False):
    """Rolling origins on fit (early stop on stop), then fine-tune on the last origin.

    Returns {"rolling": (model, scaler), "finetuned": (model, scaler)}.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    roll = train(*data["fit_all"], *data["stop_all"], "rolling", params=params, seed=seed, verbose=verbose)
    ft = train(*data["fit_last"], *data["stop_last"], "fine-tune", params=params, init=roll,
               lr=params["lr"] * FINETUNE_LR_FACTOR, seed=seed, verbose=verbose)
    return {"rolling": roll, "finetuned": ft}


def save_checkpoint(model, sc, path, params, extra=None):
    """Save weights, scaler and architecture (what wfinal needs to rebuild the model)."""
    torch.save({
        "state_dict": model.state_dict(), "scaler": vars(sc),
        "arch": {"hidden_dim": model.hidden, "layer_dim": model.layers, "head": model.head_type},
        "params": params, "input_weeks": INPUT_WEEKS, "drop_days": DROP_DAYS, "targets": TARGETS,
        **(extra or {}),
    }, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    a = ck["arch"]
    model = WeeklyLSTM(hidden=a["hidden_dim"], layers=a["layer_dim"], head=a["head"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    sc = Scaler()
    sc.__dict__.update(ck["scaler"])
    return model, sc, ck
