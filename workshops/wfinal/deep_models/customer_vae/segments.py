"""Customer segments = KMeans on the VAE mean (mu)."""

import itertools

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .config import K_RANGE, MIN_SEGMENT_SHARE, SEED, SILHOUETTE_SAMPLE


def _sample(n, seed=SEED, size=SILHOUETTE_SAMPLE):
    rng = np.random.default_rng(seed)
    return rng.choice(n, min(n, size), replace=False)


def fit_kmeans(mu_fit, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(mu_fit)


def k_table(mu_fit, mu_eval, k_range=K_RANGE, seed=SEED):
    """Silhouette on ``mu_eval`` (sample) and smallest segment share, for each k."""
    idx = _sample(len(mu_eval), seed)
    rows = []
    for k in k_range:
        km = fit_kmeans(mu_fit, k, seed)
        lab = km.predict(mu_eval)
        rows.append({"k": k, "silhouette": silhouette_score(mu_eval[idx], lab[idx]),
                     "min_share": np.bincount(lab, minlength=k).min() / len(lab)})
    return pd.DataFrame(rows)


def choose_k(table):
    """Best silhouette among k whose smallest segment holds at least MIN_SEGMENT_SHARE."""
    ok = table[table["min_share"] >= MIN_SEGMENT_SHARE]
    return int((ok if len(ok) else table).sort_values("silhouette", ascending=False)["k"].iloc[0])


def stability(label_sets):
    """Mean pairwise adjusted Rand index between segmentations of the same customers."""
    pairs = list(itertools.combinations(label_sets, 2))
    return float(np.mean([adjusted_rand_score(a, b) for a, b in pairs])) if pairs else np.nan


def profile(frame, labels, features, y=None):
    """Median of each feature per segment, plus size and (diagnostic) churn rate."""
    df = frame[features].copy()
    df["segment"] = labels
    med = df.groupby("segment").median()
    med.insert(0, "share", df["segment"].value_counts(normalize=True).sort_index())
    if y is not None:
        med.insert(1, "churn_rate", pd.Series(y).groupby(np.asarray(labels)).mean())
    return med


def standardized_profile(frame, labels, features):
    """(segment mean - overall mean) / overall std: what makes each segment different."""
    df = frame[features].astype(float)
    z = (df.groupby(np.asarray(labels)).mean() - df.mean()) / df.std().replace(0, 1)
    return z
