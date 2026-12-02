"""Domain transfer KKBox churn (W2) -> ICU mortality (W6).

Strategies compared in ``03_sequence_transfer.py``:

=================  ===========================================================
``T0``             from scratch: random initialisation, all weights trained.
``T0_frozen``      control for T1a: random recurrent weights frozen, only the
                   input projection (``weight_ih_l0``), BatchNorm and head trained.
``T1_frozen``      feature reuse: KKBox recurrent weights loaded and frozen; the
                   first-layer input weights are re-initialised (14 KKBox channels
                   != 112 ICU channels) and trained with BatchNorm and head.
``T1_finetune``    fine-tuning: as T1_frozen for a warm-up phase, then every weight
                   unfrozen with a 10x smaller learning rate (W2 protocol:
                   freeze -> train head -> unfreeze with a lower rate).
``T2``             in-domain self-supervised pretraining: the W2 behaviour
                   forecaster task (read hours 0-35, predict the measured values
                   of hours 36-47) on ``fit`` without labels, then fine-tuning.
=================  ===========================================================

All arms share the W2 architecture (2 layers, 64 units) so that the KKBox weights
fit, the same optimiser (AdamW, gradient clipping 1.0) and early stopping on the
log-loss of ``stop`` (patience 5, at most 40 epochs, as in W2).
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss

from .constants import EPS, W2_CHECKPOINTS
from .models import CELLS, RecurrentForecaster, masked_mse

EPOCHS, PATIENCE, GRAD_CLIP = 40, 5, 1.0
WARMUP_EPOCHS = 10            # T1_finetune phase 1
FINETUNE_LR_FACTOR = 0.1      # T1_finetune phase 2
HEAD_PARAMS = ("rnn.weight_ih_l0", "bn.", "fc.")
STRATEGIES = ("T0", "T0_frozen", "T1_frozen", "T1_finetune", "T2")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n, batch_size, rng=None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]


@torch.no_grad()
def predict_proba(model, X, batch_size=1024):
    model.eval()
    out = []
    for b in _batches(len(X), batch_size):
        out.append(torch.sigmoid(model(torch.as_tensor(X[b]))).squeeze(1).numpy())
    return np.concatenate(out)


def _set_trainable(model, prefixes=None):
    for name, p in model.named_parameters():
        p.requires_grad = prefixes is None or name.startswith(prefixes)


def train_classifier(model, X, y, fit_idx, stop_idx, *, lr, weight_decay, batch_size,
                     seed, pos_weight=None, epochs=EPOCHS, patience=PATIENCE,
                     trainable=None, x_extra=None, y_extra=None):
    """Early-stopped training on ``fit`` (+ optional synthetic rows); returns history.

    ``trainable``: tuple of parameter-name prefixes to train (None = all).
    ``x_extra/y_extra``: rows appended to the training set only (W5 augmentation).
    """
    _set_trainable(model, trainable)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    pw = None if pos_weight is None else torch.tensor([pos_weight])
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    X_tr, y_tr = X[fit_idx], y[fit_idx]
    if x_extra is not None:
        X_tr = np.concatenate([X_tr, x_extra]).astype(np.float32)
        y_tr = np.concatenate([y_tr, y_extra]).astype(np.float32)
    X_stop, y_stop = X[stop_idx], y[stop_idx]
    rng = np.random.default_rng(seed)

    best, best_loss, bad, history = None, np.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for b in _batches(len(X_tr), batch_size, rng):
            if len(b) < 2:      # BatchNorm needs > 1 row
                continue
            xb, yb = torch.as_tensor(X_tr[b]), torch.as_tensor(y_tr[b]).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
            total += loss.item() * len(b)
        p_stop = np.clip(predict_proba(model, X_stop), EPS, 1 - EPS)
        stop_loss = log_loss(y_stop, p_stop, labels=[0, 1])
        history.append({"epoch": epoch, "train_loss": total / len(X_tr), "stop_log_loss": stop_loss})
        if stop_loss < best_loss - 1e-5:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), stop_loss, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    _set_trainable(model, None)
    return {"history": history, "stop_log_loss": best_loss,
            "best_epoch": int(np.argmin([h["stop_log_loss"] for h in history]) + 1)}


# ---------------------------------------------------------------------------
# Initialisations
# ---------------------------------------------------------------------------

def load_kkbox_weights(model, cell):
    """Copy every KKBox W2 tensor whose shape matches; re-init ``weight_ih_l0``.

    The BatchNorm running statistics are reset (they describe KKBox hidden states).
    Returns the names of the copied and re-initialised tensors.
    """
    ckpt = torch.load(W2_CHECKPOINTS[cell], map_location="cpu", weights_only=False)
    source = ckpt["state_dict"]
    target = model.state_dict()
    copied, skipped = [], []
    for name, tensor in source.items():
        if name in target and target[name].shape == tensor.shape and not name.startswith("bn.running") \
                and name != "bn.num_batches_tracked":
            target[name] = tensor.clone()
            copied.append(name)
        else:
            skipped.append(name)
    model.load_state_dict(target)
    return {"copied": copied, "reinitialised": skipped, "kkbox_params": ckpt.get("params")}


def pretrain_forecaster(cell, X, fit_idx, stop_idx, value_slice, mask_slice, *, seed,
                        t_in=36, lr=1e-3, weight_decay=1e-5, batch_size=128,
                        epochs=EPOCHS, patience=PATIENCE, hidden_dim=64, layer_dim=2):
    """Self-supervised pretext task (W2 forecaster): hours [0, t_in) -> values of
    hours [t_in, 48) where a measurement exists (masked MSE). Uses no labels."""
    set_seed(seed)
    horizon = X.shape[1] - t_in
    n_targets = value_slice.stop - value_slice.start
    model = RecurrentForecaster(cell, X.shape[2], n_targets, horizon, hidden_dim, layer_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    def split(idx):
        x = torch.as_tensor(X[idx, :t_in])
        tgt = torch.as_tensor(X[idx, t_in:, value_slice])
        m = torch.as_tensor(X[idx, t_in:, mask_slice])
        return x, tgt, m

    best, best_loss, bad, history = None, np.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for b in _batches(len(fit_idx), batch_size, rng):
            if len(b) < 2:
                continue
            x, tgt, m = split(fit_idx[b])
            opt.zero_grad(set_to_none=True)
            loss = masked_mse(model(x), tgt, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            x, tgt, m = split(stop_idx)
            stop_loss = masked_mse(model(x), tgt, m).item()
            # naive baseline: carry the last known value forward
            last = torch.as_tensor(X[stop_idx, t_in - 1, value_slice]).unsqueeze(1).expand_as(tgt)
            naive = masked_mse(last, tgt, m).item()
        history.append({"epoch": epoch, "stop_masked_mse": stop_loss, "last_value_mse": naive})
        if stop_loss < best_loss - 1e-5:
            best, best_loss, bad = copy.deepcopy(model.state_dict()), stop_loss, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return model, {"history": history, "stop_masked_mse": best_loss,
                   "last_value_mse": history[0]["last_value_mse"]}


def build_and_train(cell, strategy, X, y, fit_idx, stop_idx, hp, seed, *,
                    forecaster=None, pos_weight=None, x_extra=None, y_extra=None):
    """Initialise one transfer arm and train it. Returns model and log."""
    set_seed(seed)
    model = CELLS[cell](X.shape[2], hp["hidden_dim"], hp["layer_dim"])
    log = {"cell": cell, "strategy": strategy, "seed": seed}
    common = dict(batch_size=hp["batch_size"], seed=seed, pos_weight=pos_weight,
                  x_extra=x_extra, y_extra=y_extra)

    if strategy == "T0":
        log["train"] = train_classifier(model, X, y, fit_idx, stop_idx, lr=hp["lr"],
                                        weight_decay=hp["weight_decay"], **common)
    elif strategy in ("T0_frozen", "T1_frozen"):
        if strategy == "T1_frozen":
            log["init"] = load_kkbox_weights(model, cell)
        log["train"] = train_classifier(model, X, y, fit_idx, stop_idx, lr=hp["lr"],
                                        weight_decay=hp["weight_decay"], trainable=HEAD_PARAMS, **common)
    elif strategy == "T1_finetune":
        log["init"] = load_kkbox_weights(model, cell)
        log["warmup"] = train_classifier(model, X, y, fit_idx, stop_idx, lr=hp["lr"],
                                         weight_decay=hp["weight_decay"], trainable=HEAD_PARAMS,
                                         epochs=WARMUP_EPOCHS, **common)
        log["train"] = train_classifier(model, X, y, fit_idx, stop_idx,
                                        lr=hp["lr"] * FINETUNE_LR_FACTOR,
                                        weight_decay=hp["weight_decay"], **common)
    elif strategy == "T2":
        if forecaster is None:
            raise ValueError("T2 needs a pretrained forecaster")
        state = {k: v for k, v in forecaster.state_dict().items() if k.startswith("rnn.")}
        model.load_state_dict(state, strict=False)
        log["init"] = {"copied": sorted(state)}
        log["train"] = train_classifier(model, X, y, fit_idx, stop_idx, lr=hp["lr"],
                                        weight_decay=hp["weight_decay"], **common)
    else:
        raise ValueError(strategy)
    return model, log
