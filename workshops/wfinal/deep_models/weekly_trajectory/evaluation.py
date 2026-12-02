"""Metrics, baselines, the daily model of approach 3 at week level, and the head ablation."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .config import CH, DAILY_CKPT, DEFAULT_PARAMS, DEVICE, EXPORT, FEATURE_DIR, LAST_WEEK, LISTEN, SEED, SONGS, W2_ROOT
from .data import windows
from .train import fit_pipeline, predict


def metrics(pred, y):
    """Per-user MAE of the three targets + AUC of 'any activity next week' (score = active days)."""
    err = np.abs(pred - y)
    any_next = (y[:, 0] > 0).astype(int)
    return {
        "MAE_active_days": err[:, 0].mean(),
        "MAE_log_secs": err[:, 1].mean(),
        "MAE_log_songs": err[:, 2].mean(),
        "AUC_any_activity": roc_auc_score(any_next, pred[:, 0]) if 0 < any_next.mean() < 1 else np.nan,
    }


def bootstrap_diff(pred_a, pred_b, y, col, n=1000, seed=SEED):
    """Paired bootstrap over users: mean and 95% CI of MAE(a) - MAE(b) on one target."""
    rng = np.random.default_rng(seed)
    d = np.abs(pred_a[:, col] - y[:, col]) - np.abs(pred_b[:, col] - y[:, col])
    stats = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def baselines(feats, ys, ridge, ridge_sc):
    """Last week, mean of the last 4 weeks and ridge, for the last origin."""
    x, _ = windows(feats, ys, (LAST_WEEK,))
    prev4 = ys[:, LAST_WEEK - 4:LAST_WEEK, :]
    return {
        "last week": ys[:, LAST_WEEK - 1, :],
        "mean last 4 weeks": np.column_stack([
            prev4[:, :, 0].mean(1),
            np.log1p(np.expm1(prev4[:, :, 1]).mean(1)),
            np.log1p(np.expm1(prev4[:, :, 2]).mean(1)),
        ]),
        "ridge": np.clip(ridge.predict(ridge_sc.x(x).reshape(len(x), -1)), [0, 0, 0], [7, np.inf, np.inf]),
    }


def daily_model_weekly(raw, batch=1024):
    """Daily trajectory LSTM (approach 3) on days 0..82, aggregated to days 83..89.

    Active days = sum of P(active); amounts = log1p of sum of P(active) * E[amount | active].
    Small batches: hidden 128 over 83 days is memory-heavy on the GPU.
    """
    # The daily model's code lives in the W2 workshop (imported read-only).
    import sys
    if str(W2_ROOT) not in sys.path:
        sys.path.insert(0, str(W2_ROOT))
    from src.models.feature_preparation.scaling import transform_sequence
    from src.models.trajectory_models.decode import unscale_listening
    from src.models.trajectory_models.model import build_model

    meta = json.loads((EXPORT / "metadata.json").read_text())
    specs = meta["sequences"]["lstm"]["channel_specs"]
    state = json.loads((FEATURE_DIR / "preprocessing" / "development.json").read_text())
    ck = torch.load(DAILY_CKPT, map_location="cpu", weights_only=False)
    model = build_model("lstm", ck["params"], len(CH))
    model.load_state_dict(ck["state_dict"])
    model.to(DEVICE).eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(raw), batch):
            x = transform_sequence(raw[i:i + batch, :83], state, specs)
            out.append(model(torch.from_numpy(x).to(DEVICE)).cpu().numpy())
    pred = np.concatenate(out)                                   # (N, 7, 11)
    p_act = 1.0 / (1.0 + np.exp(-pred[:, :, 7]))
    listen_raw = p_act[..., None] * np.expm1(unscale_listening(pred[:, :, 0:7], state))
    secs = listen_raw[:, :, LISTEN.index("total_secs")].sum(1)
    songs = listen_raw[:, :, [LISTEN.index(c) for c in SONGS]].sum((1, 2))
    return np.column_stack([p_act.sum(1), np.log1p(secs), np.log1p(songs)])


def head_ablation(data, path, seeds=(110, 111, 112)):
    """W2 head vs MLP head with the untuned configuration, 3 seeds; cached in ``path``."""
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for head in ("mlp", "w2"):
        for seed in seeds:
            model, sc = fit_pipeline(data, {**DEFAULT_PARAMS, "head": head}, seed=seed)["finetuned"]
            n = int(sum(p.numel() for p in model.parameters()))
            for name in ("tune", "test"):
                x, y = data[f"{name}_last"]
                rows.append({"head": head, "seed": seed, "set": name, "params": n, **metrics(predict(model, x, sc), y)})
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
