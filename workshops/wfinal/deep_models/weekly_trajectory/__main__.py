"""Full run without the notebook: search, final models, evaluation, checkpoint.

Run from workshops/wfinal:  python -m deep_models.weekly_trajectory
"""

import time

import pandas as pd
from sklearn.linear_model import Ridge

from .config import CHECKPOINT, OUT_DIR, TARGETS, VARIANTS
from .data import load_data
from .evaluation import baselines, bootstrap_diff, daily_model_weekly, metrics
from .train import fit_pipeline, predict, save_checkpoint, train
from .tune import tune


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    _, best_params = tune(data)
    models = fit_pipeline(data, best_params)
    variants = {VARIANTS[0]: models["finetuned"], VARIANTS[1]: models["rolling"],
                VARIANTS[2]: train(*data["fit_last"], *data["stop_last"], "last-origin",
                                   params=best_params, verbose=False)}
    x_fit, y_fit = data["fit_all"]
    ridge_sc = models["rolling"][1]
    ridge = Ridge(alpha=1.0).fit(ridge_sc.x(x_fit).reshape(len(x_fit), -1), y_fit)

    rows, preds = [], {}
    tune_rows = data["split"]["tune"]
    for name, feats, ys, raw, (x, y) in (
        ("tune", data["f_dev"][tune_rows], data["y_dev"][tune_rows], data["raw_dev"][tune_rows], data["tune_last"]),
        ("test", data["f_test"], data["y_test"], data["raw_test"], data["test_last"]),
    ):
        p = baselines(feats, ys, ridge, ridge_sc)
        p["daily trajectory LSTM (approach 3)"] = daily_model_weekly(raw)
        p.update({k: predict(m, x, s) for k, (m, s) in variants.items()})
        preds[name] = (p, y)
        rows += [{"set": name, "predictor": k, **metrics(v, y)} for k, v in p.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "metrics.csv", index=False)

    mae = ["MAE_active_days", "MAE_log_secs", "MAE_log_songs"]
    tune_tab = df[(df["set"] == "tune") & df["predictor"].isin(VARIANTS)].set_index("predictor")
    sel = tune_tab[mae].rank().sum(1).idxmin()

    p_test, y_test = preds["test"]
    ci = pd.DataFrame([
        {"vs": base, "target": t, **dict(zip(("MAE_diff", "ci_low", "ci_high"),
                                              bootstrap_diff(p_test[sel], p_test[base], y_test, col)))}
        for base in p_test if base != sel for col, t in enumerate(TARGETS)
    ])
    ci["selected_better"] = ci["ci_high"] < 0
    ci.to_csv(OUT_DIR / "bootstrap_test.csv", index=False)

    save_checkpoint(*variants[sel], CHECKPOINT, best_params, {"variant": sel, "selected_on": "tune"})
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(f"\nselected on tune: {sel}\n", ci.round(4).to_string(index=False))
    print(f"\nsaved {CHECKPOINT} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
