"""Explanations for the W6 models.

- ``shap_values_tree``: exact TreeSHAP for XGBoost (Lundberg et al., 2020).
- ``integrated_gradients``: Integrated Gradients for the recurrent models
  (Sundararajan et al., 2017), the sequence analogue of Grad-CAM: it attributes
  the predicted logit to every (hour, channel) cell of the input.
- ``series_of``: maps a tabular feature or an input channel back to its clinical
  series, so that explanations can be read per variable (GCS, lactate, ...).

The IG baseline is an *empty stay*: every series at the ``fit`` median (as if
never measured: mask 0, hours-since-last = 48 h) and the static channels at their
``fit`` mean. Attributions therefore answer "what in this stay moved the risk
away from an unmeasured average patient".
"""

import re

import numpy as np
import shap
import torch

from .constants import SERIES

# Variables that enter SAPS-I (Le Gall et al., 1984), used to check whether the
# explanations agree with established clinical knowledge.
SAPS_I_VARIABLES = {"Age", "HR", "SysABP", "Temp", "RespRate", "MechVent", "Urine", "BUN", "HCT",
                    "WBC", "Glucose", "K", "Na", "HCO3", "GCS"}


def series_of(name):
    """'GCS_last' -> 'GCS', 'Lactate_mask' -> 'Lactate', 'ICUType_3' -> 'ICUType'."""
    for s in sorted(SERIES, key=len, reverse=True):
        if name == s or name.startswith(s + "_"):
            return s
    base = re.sub(r"_(missing|\d+)$", "", name)
    return base


def feature_kind(name):
    """'value' / 'frequency' (counts, masks, recency) / 'static'."""
    if re.search(r"_(count|hours_since_last|mask|dt)$", name) or name in ("n_measurements", "n_series_observed"):
        return "measurement process"
    if series_of(name) in SERIES:
        return "physiological value"
    return "descriptor"


def shap_values_tree(model, X):
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X), explainer.expected_value


def ig_baseline(x_fit, n_series):
    """Empty-stay baseline (see module docstring)."""
    base = np.zeros(x_fit.shape[1:], dtype=np.float32)
    s = n_series
    # value channels of a never-measured series are the fit median after scaling:
    # take, per series, the value seen in stays where it was never measured
    vals = x_fit[..., :s]
    mask_any = x_fit[..., s:2 * s].max(axis=1) > 0                      # (N, S)
    for k in range(s):
        never = ~mask_any[:, k]
        base[:, k] = vals[never, 0, k].mean() if never.any() else np.median(vals[:, :, k])
    base[:, s:2 * s] = 0.0
    base[:, 2 * s:3 * s] = 1.0
    base[:, 3 * s:] = x_fit[:, 0, 3 * s:].mean(axis=0)
    return base


def integrated_gradients(model, x, baseline, steps=32, batch=64):
    """IG of the logit w.r.t. the input; returns (N, T, C) attributions."""
    model.eval()
    out = []
    alphas = torch.linspace(1.0 / steps, 1.0, steps)
    b = torch.as_tensor(baseline)
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch])
        total = torch.zeros_like(xb)
        for a in alphas:
            inp = (b + a * (xb - b)).requires_grad_(True)
            logit = model(inp).sum()
            grad, = torch.autograd.grad(logit, inp)
            total += grad
        out.append(((xb - b) * total / steps).detach().numpy())
    return np.concatenate(out)
