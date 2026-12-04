"""Clinical evaluation metrics for in-hospital mortality (Workshop 6).

- ``event1`` and ``hosmer_lemeshow_h``: the two official scores of the
  PhysioNet/CinC Challenge 2012, ported from ``score.c`` / ``lemeshow.m``
  (Silva & Moody, 2012). Event 1 = min(Se, PPV) of a binary prediction;
  Event 2 = Hosmer-Lemeshow H over risk deciles, normalised by the range of
  decile risk (lower is better).
- Operating points chosen on ``tune`` (sensitivity >= 0.90 / 0.80, specificity
  >= 0.90, max Event 1, max F1) and applied unchanged to the test set.
- Sensitivity, specificity, PPV and NPV, bootstrap confidence intervals,
  decision-curve net benefit and the DeLong test (same implementation as
  ``w2/src/models/evaluation/significance.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)

from .constants import EPS, SEED

OPERATING_POINTS = ("se90", "se80", "sp90", "event1", "f1")


# ---------------------------------------------------------------------------
# Confusion-matrix metrics
# ---------------------------------------------------------------------------

def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fp, fn, tn


def clinical_at(y, proba, threshold):
    tp, fp, fn, tn = confusion(y, np.asarray(proba) >= threshold)
    se = tp / (tp + fn) if tp + fn else 0.0
    sp = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"threshold": float(threshold), "sensitivity": se, "specificity": sp,
            "ppv": ppv, "npv": npv, "f1": f1, "event1": min(se, ppv),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "flagged_share": (tp + fp) / len(y)}


def event1(y, proba, threshold):
    """Official Event 1: min(Se, PPV) of the binary prediction ``proba >= threshold``."""
    return clinical_at(y, proba, threshold)["event1"]


def hosmer_lemeshow_h(y, risk, return_deciles=False, ids=None):
    """Official Event 2 (score.c): normalised Hosmer-Lemeshow H over risk deciles.

    Rows are sorted by risk (ties by RecordID ``ids``, as in ``score.c``); each decile has
    ``floor(N / 10)`` stays and the last ``N mod 10`` stays are ignored, as in the
    official code.
    """
    y = np.asarray(y, dtype=float)
    risk = np.asarray(risk, dtype=float)
    ids = np.arange(len(y)) if ids is None else np.asarray(ids)
    order = np.lexsort((ids, risk))
    y, risk = y[order], risk[order]
    m = len(y) // 10
    rows, h = [], 0.0
    for d in range(10):
        sl = slice(d * m, (d + 1) * m)
        centroid = risk[sl].mean()
        obs = y[sl].sum()
        exp = m * centroid
        h += (obs - exp) ** 2 / (m * (centroid * (1 - centroid) + 0.001))   # as in score.c
        rows.append({"decile": d + 1, "mean_risk": centroid, "observed": obs, "expected": exp})
    rng = rows[-1]["mean_risk"] - rows[0]["mean_risk"]
    value = h / rng if rng > 0 else np.inf
    if return_deciles:
        return value, pd.DataFrame(rows)
    return value


# ---------------------------------------------------------------------------
# Thresholds (chosen on tune, applied to test)
# ---------------------------------------------------------------------------

def choose_threshold(y, proba, rule):
    """Threshold on the ``tune`` partition for one operating point."""
    y = np.asarray(y).astype(int)
    grid = np.unique(np.r_[np.quantile(proba, np.linspace(0, 1, 401)), 0.5])
    stats = [clinical_at(y, proba, t) for t in grid]
    if rule == "se90":   # highest threshold that keeps sensitivity >= 0.90
        ok = [s for s in stats if s["sensitivity"] >= 0.90]
        return max(ok, key=lambda s: s["threshold"])["threshold"]
    if rule == "se80":
        ok = [s for s in stats if s["sensitivity"] >= 0.80]
        return max(ok, key=lambda s: s["threshold"])["threshold"]
    if rule == "sp90":   # lowest threshold that keeps specificity >= 0.90
        ok = [s for s in stats if s["specificity"] >= 0.90]
        return min(ok, key=lambda s: s["threshold"])["threshold"]
    if rule == "event1":
        return max(stats, key=lambda s: (s["event1"], s["threshold"]))["threshold"]
    if rule == "f1":
        return max(stats, key=lambda s: (s["f1"], s["threshold"]))["threshold"]
    raise ValueError(rule)


def thresholds_from_tune(y_tune, p_tune, rules=OPERATING_POINTS):
    return {r: choose_threshold(y_tune, p_tune, r) for r in rules}


# ---------------------------------------------------------------------------
# Summary rows
# ---------------------------------------------------------------------------

def ranking_metrics(y, proba, ids=None):
    proba = np.clip(np.asarray(proba, dtype=float), EPS, 1 - EPS)
    return {"auroc": roc_auc_score(y, proba), "auprc": average_precision_score(y, proba),
            "brier": brier_score_loss(y, proba), "log_loss": log_loss(y, proba),
            "hl_h": hosmer_lemeshow_h(y, proba, ids=ids)}


def evaluate_model(name, y_test, p_test, thresholds, extra=None, ids=None):
    """One row per operating point: ranking metrics + clinical metrics on test."""
    base = ranking_metrics(y_test, p_test, ids)
    rows = []
    for rule, t in thresholds.items():
        rows.append({"model": name, "operating_point": rule, **base,
                     **clinical_at(y_test, p_test, t), **(extra or {})})
    return rows


def threshold_table(y, proba, grid=None):
    grid = np.round(np.arange(0.05, 0.61, 0.05), 2) if grid is None else grid
    return pd.DataFrame([clinical_at(y, proba, t) for t in grid])


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------

def bootstrap_ci(y, proba, threshold=None, n_boot=1000, seed=SEED, alpha=0.05):
    """95% percentile intervals for AUROC, AUPRC, Brier and (if given) Event 1."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        row = [roc_auc_score(y[i], proba[i]), average_precision_score(y[i], proba[i]),
               brier_score_loss(y[i], proba[i])]
        if threshold is not None:
            row.append(event1(y[i], proba[i], threshold))
        draws.append(row)
    draws = np.asarray(draws)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    names = ["auroc", "auprc", "brier"] + (["event1"] if threshold is not None else [])
    return {f"{n}_ci": (float(a), float(b)) for n, a, b in zip(names, lo, hi)}


def _fast_delong(scores_pos_first, n_pos):
    k, total = scores_pos_first.shape
    n_neg = total - n_pos
    tx = np.vstack([rankdata(r) for r in scores_pos_first[:, :n_pos]])
    ty = np.vstack([rankdata(r) for r in scores_pos_first[:, n_pos:]])
    tz = np.vstack([rankdata(r) for r in scores_pos_first])
    aucs = tz[:, :n_pos].sum(axis=1) / n_pos / n_neg - (n_pos + 1.0) / (2.0 * n_neg)
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    cov = np.atleast_2d(np.cov(v01)) / n_pos + np.atleast_2d(np.cov(v10)) / n_neg
    return aucs, cov


def delong_test(y, proba_a, proba_b):
    """Two-sided DeLong test for AUROC(a) - AUROC(b) on the same patients."""
    y = np.asarray(y).astype(int)
    order = np.r_[np.flatnonzero(y == 1), np.flatnonzero(y == 0)]
    scores = np.vstack([np.asarray(proba_a), np.asarray(proba_b)])[:, order]
    aucs, cov = _fast_delong(scores, int((y == 1).sum()))
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff),
            "z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


# ---------------------------------------------------------------------------
# Calibration and decision curves
# ---------------------------------------------------------------------------

def calibration_bins(y, proba, n_bins=10):
    """Observed vs predicted mortality per risk decile."""
    df = pd.DataFrame({"y": y, "p": proba})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(mean_predicted=("p", "mean"), observed=("y", "mean"),
                                 n=("y", "size")).reset_index()


def net_benefit(y, proba, thresholds):
    """Decision-curve net benefit: TP/n - FP/n * pt / (1 - pt) (Vickers & Elkin, 2006)."""
    y = np.asarray(y).astype(int)
    n = len(y)
    rows = []
    for pt in thresholds:
        tp, fp, _, _ = confusion(y, np.asarray(proba) >= pt)
        rows.append(tp / n - fp / n * pt / (1 - pt))
    return np.asarray(rows)


def net_benefit_all(y, thresholds):
    prev = np.mean(y)
    return np.asarray([prev - (1 - prev) * pt / (1 - pt) for pt in thresholds])


def platt_recalibrate(p_cal, y_cal, p_apply):
    """Logistic recalibration on the logit (Platt scaling), fitted on held-out rows.

    Monotone: AUROC, AUPRC and the operating points do not change; only the
    probabilities (Brier, Hosmer-Lemeshow H, calibration plots) do.
    """
    from sklearn.linear_model import LogisticRegression

    def logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))[:, None]
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_cal), np.asarray(y_cal).astype(int))
    return lr.predict_proba(logit(p_apply))[:, 1]
