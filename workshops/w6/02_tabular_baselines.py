"""W6 · Step 2: Workshop 1 baselines on the medical domain + clinical scores.

Transfers the W1 tabular pipeline to PhysioNet 2012:

- Features: KKBox-style aggregates per series (last, first, min, max, mean, trend,
  count, hours since last) + descriptors (``cache/tabular.parquet``).
- Models: M1 logistic regression, M2 random forest, M3 XGBoost, tuned with Optuna
  on the log-loss of ``stop`` (same budget logic as W1), trained on ``fit``.
- Clinical baselines: SAPS-I and SOFA, turned into probabilities with a
  one-variable logistic recalibration fitted on ``fit``.

Run from ``workshops/w6``: ``python 02_tabular_baselines.py``. Writes
``artifacts/predictions/<model>.csv`` and ``checkpoints/tabular/*.joblib``.
"""

import argparse
import json

import joblib
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.constants import ARTIFACTS_DIR, CHECKPOINT_DIR, RAW_SERIES, SEED
from src.data import Prepared, save_predictions
from src.medical_preprocessing import build_tabular, hourly_grid, load_all

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = {"logistic": 15, "random_forest": 20, "xgboost": 40}
OUT = CHECKPOINT_DIR / "tabular"


def logistic(params):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
        LogisticRegression(C=params["C"], max_iter=4000, random_state=SEED))


def random_forest(params):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                               min_samples_leaf=params["min_samples_leaf"],
                               max_features=params["max_features"], n_jobs=-1, random_state=SEED))


def xgboost(params):
    return XGBClassifier(
        n_estimators=2000, learning_rate=params["learning_rate"], max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"], reg_lambda=params["reg_lambda"],
        reg_alpha=params["reg_alpha"], early_stopping_rounds=50, eval_metric="logloss",
        tree_method="hist", n_jobs=2, random_state=SEED)


SPACES = {
    "logistic": lambda t: {"C": t.suggest_float("C", 1e-4, 10, log=True)},
    "random_forest": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 200, 800, step=100),
        "max_depth": t.suggest_int("max_depth", 4, 20),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 50, log=True),
        "max_features": t.suggest_float("max_features", 0.05, 0.5)},
    "xgboost": lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": t.suggest_int("max_depth", 2, 8),
        "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True)},
}
BUILDERS = {"logistic": logistic, "random_forest": random_forest, "xgboost": xgboost}
NAMES = {"logistic": "M1_logistic", "random_forest": "M2_random_forest", "xgboost": "M3_xgboost"}


def fit_model(kind, params, X_fit, y_fit, X_stop, y_stop):
    model = BUILDERS[kind](params)
    if kind == "xgboost":
        model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
    else:
        model.fit(X_fit, y_fit)
    return model


def tune(kind, X_fit, y_fit, X_stop, y_stop):
    def objective(trial):
        model = fit_model(kind, SPACES[kind](trial), X_fit, y_fit, X_stop, y_stop)
        return log_loss(y_stop, model.predict_proba(X_stop)[:, 1])
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS[kind])
    return study


def recalibrated_score(prep, column):
    """SAPS-I / SOFA -> probability with a logistic fit on ``fit`` (missing = median)."""
    score = prep.static[column].astype(float)
    score = score.fillna(score[prep.split == "fit"].median()).to_numpy()[:, None]
    fit = prep.idx("fit")
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(score[fit], prep.y[fit])
    return lr.predict_proba(score)[:, 1], lr


def naive_tabular(prep):
    """Ablation A2: same aggregates from the raw records (no unit fixes, no ranges,
    -1 codes kept, no blood-pressure merge)."""
    long, _ = load_all()
    values, counts = hourly_grid(long, prep.ids, RAW_SERIES)
    return build_tabular(values, counts, prep.static, RAW_SERIES)


def ablations(prep):
    """Seed repeats of M3 and the A2 / A3 variants of XGBoost (same tuned params)."""
    best = json.loads((ARTIFACTS_DIR / "predictions" / "M3_xgboost.json").read_text())["best_params"]
    fit, stop = prep.idx("fit"), prep.idx("stop")
    X_med, X_naive = prep.tabular, naive_tabular(prep)
    spw = float((prep.y[fit] == 0).sum() / (prep.y[fit] == 1).sum())
    variants = {"M3_xgboost_rep": (X_med, {}), "A2_XGB_naive": (X_naive, {}),
                "A3_XGB_scale_pos_weight": (X_med, {"scale_pos_weight": spw})}
    for name, (X, extra) in variants.items():
        for seed in (0, 1, 2):
            model = xgboost(best)
            model.set_params(random_state=seed, **extra)
            model.fit(X.iloc[fit], prep.y[fit], eval_set=[(X.iloc[stop], prep.y[stop])], verbose=False)
            proba = model.predict_proba(X)[:, 1]
            save_predictions(f"{name}_s{seed}", prep, proba,
                             {"family": "tabular (W1)", "variant": name, "n_features": X.shape[1],
                              "stop_log_loss": log_loss(prep.y[stop], proba[stop]), **extra})
            print(name, seed, round(log_loss(prep.y[stop], proba[stop]), 4), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ablations"], default=None)
    args = ap.parse_args()
    prep_ = Prepared()
    if args.only == "ablations":
        return ablations(prep_)
    OUT.mkdir(parents=True, exist_ok=True)
    prep = prep_
    X = prep.tabular
    fit, stop = prep.idx("fit"), prep.idx("stop")
    summary = {}

    for column, name in (("SAPS-I", "B1_SAPS-I"), ("SOFA", "B2_SOFA")):
        proba, lr = recalibrated_score(prep, column)
        save_predictions(name, prep, proba, {"family": "clinical score", "input": column,
                                             "coef": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])})
        summary[name] = {"stop_log_loss": log_loss(prep.y[stop], proba[stop])}

    for kind in ("logistic", "random_forest", "xgboost"):
        study = tune(kind, X.iloc[fit], prep.y[fit], X.iloc[stop], prep.y[stop])
        best = study.best_params
        model = fit_model(kind, best, X.iloc[fit], prep.y[fit], X.iloc[stop], prep.y[stop])
        proba = model.predict_proba(X)[:, 1]
        name = NAMES[kind]
        joblib.dump(model, OUT / f"{name}.joblib")
        study.trials_dataframe().to_csv(OUT / f"{name}_optuna_trials.csv", index=False)
        meta = {"family": "tabular (W1)", "best_params": best, "n_trials": N_TRIALS[kind],
                "stop_log_loss": study.best_value, "n_features": X.shape[1]}
        if kind == "xgboost":
            meta["best_iteration"] = int(model.best_iteration)
        save_predictions(name, prep, proba, meta)
        summary[name] = {"stop_log_loss": study.best_value, "best_params": best}
        print(name, round(study.best_value, 4), best)

    (ARTIFACTS_DIR / "tabular_summary.json").write_text(json.dumps(summary, indent=2))
    ablations(prep)


if __name__ == "__main__":
    main()
