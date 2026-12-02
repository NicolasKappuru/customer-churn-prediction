"""Weekly features and (input, target) windows from the v6 export."""

import numpy as np

from .config import (CH, DROP_DAYS, EXPORT, FEATURE_DIR, I, INPUT_WEEKS, LAST_WEEK, LISTEN,
                     N_WEEKS, SONGS, TARGET_WEEKS)


def _inv_slog(x):
    return np.sign(x) * np.expm1(np.abs(x))


def weekly(raw):
    """Raw v6 days ``(N, 90, 14)`` -> weekly features ``(N, 12, 14)`` and targets ``(N, 12, 3)``.

    Features of a week (only that week's days): active days, log1p weekly totals
    of the 7 listening counters, log1p weekly tx_count and plan days,
    signed-log1p weekly amount paid, and tx_state_known / tx_days_since_last /
    tx_days_to_expire on the week's last day.
    Targets: active days, log1p seconds, log1p songs (num_25 + ... + num_100).

    The environment (``environment/neural_network/trajectory_forecaster.py``)
    calls this same function on sequences built from raw customer dicts.
    """
    x = raw[:, DROP_DAYS:, :].astype(np.float64).reshape(len(raw), N_WEEKS, 7, len(CH))
    weekly_listen = np.expm1(x[..., [I[c] for c in LISTEN]]).sum(axis=2)    # (N, 12, 7)
    active_days = (x[..., I["active"]] > 0).sum(axis=2)                      # (N, 12)
    tx_count = np.expm1(x[..., I["tx_count"]]).sum(axis=2)
    paid = _inv_slog(x[..., I["tx_paid_sum"]]).sum(axis=2)
    plan = np.expm1(x[..., I["tx_plan_days_sum"]]).sum(axis=2)
    last = x[:, :, -1, :]

    feats = np.concatenate([
        active_days[..., None],
        np.log1p(weekly_listen),
        np.log1p(tx_count)[..., None],
        (np.sign(paid) * np.log1p(np.abs(paid)))[..., None],
        np.log1p(plan)[..., None],
        last[..., [I["tx_state_known"], I["tx_days_since_last"], I["tx_days_to_expire"]]],
    ], axis=-1).astype(np.float32)

    songs = weekly_listen[..., [LISTEN.index(c) for c in SONGS]].sum(axis=-1)
    targets = np.stack([
        active_days,
        np.log1p(weekly_listen[..., LISTEN.index("total_secs")]),
        np.log1p(songs),
    ], axis=-1).astype(np.float32)
    return feats, targets


def windows(feats, targets, target_weeks):
    """Stack (8 input weeks, next week) pairs for the given target weeks."""
    xs, ys = [], []
    for t in target_weeks:
        xs.append(feats[:, t - INPUT_WEEKS:t, :])
        ys.append(targets[:, t, :])
    return np.concatenate(xs), np.concatenate(ys)


def load_data():
    """Weekly tensors and every (x, y) set used by training and evaluation.

    ``*_all``: the 4 rolling origins; ``*_last``: the last origin only
    (target = days 83..89). fit / stop / tune = split of the classifier run;
    test = March cohort.
    """
    split = np.load(FEATURE_DIR / "split_indices.npz")
    raw_dev = np.load(EXPORT / "seq_lstm_train_feb.npy")
    raw_test = np.load(EXPORT / "seq_lstm_test.npy")
    f_dev, y_dev = weekly(raw_dev)
    f_test, y_test = weekly(raw_test)
    fit, stop, tune = split["fit"], split["stop"], split["tune"]
    d = {"split": split, "raw_dev": raw_dev, "raw_test": raw_test,
         "f_dev": f_dev, "y_dev": y_dev, "f_test": f_test, "y_test": y_test}
    d["fit_all"] = windows(f_dev[fit], y_dev[fit], TARGET_WEEKS)
    d["stop_all"] = windows(f_dev[stop], y_dev[stop], TARGET_WEEKS)
    d["fit_last"] = windows(f_dev[fit], y_dev[fit], (LAST_WEEK,))
    d["stop_last"] = windows(f_dev[stop], y_dev[stop], (LAST_WEEK,))
    d["tune_last"] = windows(f_dev[tune], y_dev[tune], (LAST_WEEK,))
    d["test_last"] = windows(f_test, y_test, (LAST_WEEK,))
    return d
