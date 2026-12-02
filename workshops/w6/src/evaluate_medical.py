"""Comprehensive medical evaluation of Workshop 6 (run by ``06_evaluate_medical.py``).

Reads every ``artifacts/predictions/*.csv`` and, for each run:

1. chooses five operating points on ``tune`` (Se >= 0.90, Se >= 0.80,
   Sp >= 0.90, max Event 1, max F1);
2. scores the test set (set C, never used before): AUROC, AUPRC, Brier,
   log-loss, Hosmer-Lemeshow H (official Event 2), and Se / Sp / PPV / NPV /
   Event 1 at each operating point.

Seeded arms are summarised as mean +- std; the *selected* run of each arm is the
seed with the lowest ``stop`` log-loss (validation, no test peeking). The
selected runs feed the master table (bootstrap 95% CI), DeLong tests, the
threshold table, calibration, decision curves and the fairness audit.
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from .constants import AGE_BANDS, ARTIFACTS_DIR, ICU_TYPES
from .data import Prepared
from .medical_metrics import (OPERATING_POINTS, bootstrap_ci, calibration_bins, clinical_at,
                                 delong_test, evaluate_model, hosmer_lemeshow_h, net_benefit,
                                 net_benefit_all, platt_recalibrate, ranking_metrics,
                                 threshold_table, thresholds_from_tune)
from .plotting import SERIES as PALETTE, TEXT_2, plt, save

PRED = ARTIFACTS_DIR / "predictions"
OUT = ARTIFACTS_DIR / "evaluation"

LABELS = {
    "B1_SAPS-I": "SAPS-I (clinical score)", "B2_SOFA": "SOFA (clinical score)",
    "M1_logistic": "W1 Logistic regression", "M2_random_forest": "W1 Random forest",
    "M3_xgboost": "W1 XGBoost", "M3_xgboost_rep": "W1 XGBoost (3 seeds)",
    "A2_XGB_naive": "XGBoost, naive preprocessing", "A3_XGB_scale_pos_weight": "XGBoost + scale_pos_weight",
    "W2_GRU_T0": "W2 GRU T0 (from scratch)", "W2_GRU_T0_frozen": "W2 GRU T0 frozen (random reservoir)",
    "W2_GRU_T1_frozen": "W2 GRU T1 frozen (KKBox features)", "W2_GRU_T1_finetune": "W2 GRU T1 fine-tuned (KKBox init)",
    "W2_GRU_T2": "W2 GRU T2 (forecaster pretraining)", "W2_LSTM_T0": "W2 LSTM T0 (from scratch)",
    "W2_LSTM_T1_finetune": "W2 LSTM T1 fine-tuned (KKBox init)",
    "W2_GRU_T0_posweight": "W2 GRU T0 + pos_weight", "W2_GRU_T0_naive": "W2 GRU T0, naive preprocessing",
    "W5aug_GRU_T0_plus50": "W2 GRU T0 + 50% synthetic deaths (W5)",
    "W5aug_GRU_T0_plus100": "W2 GRU T0 + 100% synthetic deaths (W5)",
    "W5aug_GRU_T0_synthetic_only": "W2 GRU T0, synthetic deaths only (W5)",
    "W4_AE": "W4 AE anomaly score", "W4_VAE": "W4 VAE anomaly score",
    "W4_AE_latent_LR": "W4 AE latent code + LR",
}

# Published references (test protocols differ; only the Challenge rows use set C).
PUBLISHED = [
    {"reference": "Challenge 2012 winner, Event 1 (official top-ten, set C)", "metric": "Event 1",
     "value": 0.5310, "comparable": "yes (set C, same metric)"},
    {"reference": "Challenge 2012 winner, Event 2 (official top-ten, set C)", "metric": "Event 2 (H)",
     "value": 12.82, "comparable": "yes (set C, same metric)"},
    {"reference": "GRU-D (Horn et al., ICML 2020, SeFT benchmark)", "metric": "AUROC / AUPRC",
     "value": "0.863 / 0.537", "comparable": "partly (8k/4k split, not set C)"},
    {"reference": "Transformer (Horn et al., ICML 2020)", "metric": "AUROC / AUPRC",
     "value": "0.863 / 0.528", "comparable": "partly (8k/4k split)"},
    {"reference": "SeFT-Attn (Horn et al., ICML 2020)", "metric": "AUROC / AUPRC",
     "value": "0.851 / 0.524", "comparable": "partly (8k/4k split)"},
    {"reference": "mTAND-Full (Shukla & Marlin, ICLR 2021)", "metric": "AUROC",
     "value": "0.858", "comparable": "partly (sets A+B)"},
    {"reference": "Raindrop (as reported by ViTST, NeurIPS 2023)", "metric": "AUROC / AUPRC",
     "value": "0.828 / 0.440", "comparable": "partly (5 random 80/10/10 splits)"},
]


def arm_of(name):
    return re.sub(r"_s\d+$", "", name)


def load_runs():
    runs = {}
    for path in sorted(PRED.glob("*.csv")):
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        runs[path.stem] = (pd.read_csv(path), meta)
    return runs


def evaluate_runs(runs):
    rows, per_run = [], {}
    for name, (df, meta) in runs.items():
        tune, test = df[df.split == "tune"], df[df.split == "test"]
        stop = df[df.split == "stop"]
        thr = thresholds_from_tune(tune.y.to_numpy(), tune.proba.to_numpy())
        stop_ll = ranking_metrics(stop.y, stop.proba)["log_loss"]
        held = df[df.split.isin(["stop", "tune"])]
        p_platt = platt_recalibrate(held.proba, held.y, test.proba)
        cal = ranking_metrics(test.y, p_platt, test.RecordID)
        r = evaluate_model(name, test.y.to_numpy(), test.proba.to_numpy(), thr,
                           extra={"arm": arm_of(name), "stop_log_loss": stop_ll,
                                  "hl_h_platt": cal["hl_h"], "brier_platt": cal["brier"]},
                           ids=test.RecordID.to_numpy())
        rows += r
        per_run[name] = {"thresholds": thr, "stop_log_loss": stop_ll}
    return pd.DataFrame(rows), per_run


def seed_summary(all_runs):
    """Mean +- std over seeds per arm (operating point: max Event 1 / Se >= 0.80)."""
    out = []
    for arm, g in all_runs.groupby("arm"):
        e1 = g[g.operating_point == "event1"]
        s80 = g[g.operating_point == "se80"]
        row = {"arm": arm, "label": LABELS.get(arm, arm), "n_runs": len(e1)}
        for col in ("auroc", "auprc", "brier", "hl_h", "hl_h_platt", "brier_platt"):
            row[f"{col}_mean"], row[f"{col}_std"] = e1[col].mean(), e1[col].std(ddof=1) if len(e1) > 1 else 0.0
        row["event1_mean"], row["event1_std"] = e1["event1"].mean(), e1["event1"].std(ddof=1) if len(e1) > 1 else 0.0
        for col in ("sensitivity", "specificity", "ppv", "npv"):
            row[f"se80_{col}_mean"] = s80[col].mean()
        row["stop_log_loss_mean"] = e1["stop_log_loss"].mean()
        out.append(row)
    return pd.DataFrame(out)


def selected_runs(all_runs):
    """Per arm, the seed with the lowest stop log-loss."""
    e1 = all_runs[all_runs.operating_point == "event1"]
    return e1.loc[e1.groupby("arm")["stop_log_loss"].idxmin(), ["arm", "model"]].set_index("arm")["model"].to_dict()


def fmt_ci(v, ci):
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prep = Prepared()
    runs = load_runs()
    all_runs, per_run = evaluate_runs(runs)
    all_runs.to_csv(OUT / "all_runs_test.csv", index=False)
    summary = seed_summary(all_runs)
    summary.to_csv(OUT / "seed_summary.csv", index=False)
    chosen = selected_runs(all_runs)
    (OUT / "selected_runs.json").write_text(json.dumps(chosen, indent=2))

    # ---------------- master table (selected run of every arm) ---------------
    master = []
    for arm, name in chosen.items():
        df = runs[name][0]
        test = df[df.split == "test"]
        thr = per_run[name]["thresholds"]
        ci = bootstrap_ci(test.y.to_numpy(), test.proba.to_numpy(), thr["event1"], n_boot=500)
        base = ranking_metrics(test.y, test.proba, test.RecordID)
        row = {"arm": arm, "model": LABELS.get(arm, arm), "selected_run": name,
               "stop_log_loss": per_run[name]["stop_log_loss"],
               "AUROC [95% CI]": fmt_ci(base["auroc"], ci["auroc_ci"]),
               "AUPRC [95% CI]": fmt_ci(base["auprc"], ci["auprc_ci"]),
               "Brier": round(base["brier"], 4), "Event 2 (H)": round(base["hl_h"], 2),
               "Event 2 (H) after Platt": round(all_runs.loc[(all_runs.model == name) &
                                                            (all_runs.operating_point == "event1"),
                                                            "hl_h_platt"].iloc[0], 2),
               "Event 1 [95% CI]": fmt_ci(clinical_at(test.y, test.proba, thr["event1"])["event1"], ci["event1_ci"]),
               "auroc": base["auroc"], "auprc": base["auprc"]}
        for op in ("se90", "se80", "sp90"):
            c = clinical_at(test.y, test.proba, thr[op])
            for k in ("sensitivity", "specificity", "ppv", "npv"):
                row[f"{op}_{k}"] = round(c[k], 3)
            row[f"{op}_threshold"] = round(thr[op], 4)
        master.append(row)
    master = pd.DataFrame(master).sort_values("stop_log_loss")
    master.to_csv(OUT / "master_table.csv", index=False)
    pd.DataFrame(PUBLISHED).to_csv(OUT / "published_baselines.csv", index=False)
    print(master[["model", "stop_log_loss", "AUROC [95% CI]", "AUPRC [95% CI]", "Event 1 [95% CI]",
                  "Event 2 (H)"]].to_string(index=False))

    # best overall / best sequence / clinical score (selected on stop, not on test)
    sup = master[~master.arm.str.startswith(("B1", "B2", "W4", "A2", "A3", "W5aug", "M3_xgboost_rep"))
                 & ~master.arm.str.contains("naive|posweight")]
    best = sup.iloc[0]
    seq = sup[sup.arm.str.startswith("W2_")].iloc[0]
    key = {"best_overall": best["selected_run"], "best_sequence": seq["selected_run"],
           "clinical_score": chosen["B1_SAPS-I"], "logistic": chosen["M1_logistic"]}
    (OUT / "key_models.json").write_text(json.dumps(key, indent=2))

    def test_of(name):
        df = runs[name][0]
        return df[df.split == "test"].reset_index(drop=True)

    tb, ts, tc, tl = (test_of(key[k]) for k in ("best_overall", "best_sequence", "clinical_score", "logistic"))
    delong = {
        "best_vs_SAPS-I": delong_test(tb.y, tb.proba, tc.proba),
        "best_vs_best_sequence": delong_test(tb.y, tb.proba, ts.proba),
        "best_vs_logistic": delong_test(tb.y, tb.proba, tl.proba),
        "best_sequence_vs_SAPS-I": delong_test(ts.y, ts.proba, tc.proba),
    }
    gru_runs = {a: chosen[a] for a in chosen if a.startswith("W2_GRU_T")}
    if "W2_GRU_T0" in gru_runs:
        t0 = test_of(gru_runs["W2_GRU_T0"])
        for a, n in gru_runs.items():
            if a != "W2_GRU_T0":
                delong[f"{a}_vs_W2_GRU_T0"] = delong_test(t0.y, test_of(n).proba, t0.proba)
    (OUT / "delong.json").write_text(json.dumps(delong, indent=2))

    # ---------------- threshold table and calibration -------------------------
    threshold_table(tb.y, tb.proba).round(4).to_csv(OUT / "threshold_table_best.csv", index=False)
    threshold_table(ts.y, ts.proba).round(4).to_csv(OUT / "threshold_table_best_sequence.csv", index=False)

    calib_rows = []
    for k in ("best_overall", "best_sequence", "clinical_score"):
        df = runs[key[k]][0]
        tune, test = df[df.split == "tune"], df[df.split == "test"]
        held = df[df.split.isin(["stop", "tune"])]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(held.proba, held.y)
        p_iso = iso.predict(test.proba)
        p_platt = platt_recalibrate(held.proba, held.y, test.proba)
        fit_ = df[df.split == "fit"]
        calib_rows.append({"model": key[k], "mean_predicted_fit": fit_.proba.mean(), "observed_fit": fit_.y.mean(),
                           "mean_predicted_test": test.proba.mean(), "observed_test": test.y.mean(),
                           "H_raw": hosmer_lemeshow_h(test.y, test.proba, ids=test.RecordID),
                           "H_platt_stop_tune": hosmer_lemeshow_h(test.y, p_platt, ids=test.RecordID),
                           "H_isotonic_stop_tune": hosmer_lemeshow_h(test.y, p_iso, ids=test.RecordID),
                           "brier_raw": ranking_metrics(test.y, test.proba)["brier"],
                           "brier_platt": ranking_metrics(test.y, p_platt)["brier"]})
        if k == "best_overall":
            platt_best = p_platt
    pd.DataFrame(calib_rows).to_csv(OUT / "calibration_summary.csv", index=False)

    # ---------------- figures ------------------------------------------------
    curves = [(key["best_overall"], PALETTE[0]), (key["best_sequence"], PALETTE[1]),
              (key["logistic"], PALETTE[2]), (key["clinical_score"], PALETTE[6])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, color in curves:
        t = test_of(name)
        fpr, tpr, _ = roc_curve(t.y, t.proba)
        pr, rc, _ = precision_recall_curve(t.y, t.proba)
        lab = LABELS.get(arm_of(name), name)
        a1.plot(fpr, tpr, color=color, label=f"{lab} ({ranking_metrics(t.y, t.proba)['auroc']:.3f})")
        a2.plot(rc, pr, color=color, label=f"{lab} ({ranking_metrics(t.y, t.proba)['auprc']:.3f})")
    a1.plot([0, 1], [0, 1], ls=":", color=TEXT_2, lw=1)
    a2.axhline(tb.y.mean(), ls=":", color=TEXT_2, lw=1)
    a1.set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC, test set C")
    a2.set(xlabel="Sensitivity (recall)", ylabel="PPV (precision)", title="Precision-recall, test set C")
    a1.legend(fontsize=7, loc="lower right")
    a2.legend(fontsize=7, loc="upper right")
    save(fig, "roc_pr_test", "evaluation")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, color in curves:
        t = test_of(name)
        cb = calibration_bins(t.y, t.proba)
        ax.plot(cb.mean_predicted, cb.observed, marker="o", ms=4, color=color,
                label=LABELS.get(arm_of(name), name))
    cb = calibration_bins(tb.y, platt_best)
    ax.plot(cb.mean_predicted, cb.observed, marker="s", ms=4, color=PALETTE[0], ls="--",
            label=LABELS.get(arm_of(key["best_overall"])) + " after Platt (stop+tune)")
    ax.plot([0, 0.8], [0, 0.8], ls=":", color=TEXT_2, lw=1)
    ax.set(xlabel="Mean predicted mortality (decile)", ylabel="Observed mortality",
           title="Calibration by risk decile (test set C)")
    ax.legend(fontsize=7)
    save(fig, "calibration_test", "evaluation")

    pts = np.linspace(0.02, 0.6, 59)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in curves:
        t = test_of(name)
        ax.plot(pts, net_benefit(t.y, t.proba, pts), color=color, label=LABELS.get(arm_of(name), name))
    ax.plot(pts, net_benefit_all(tb.y, pts), color=TEXT_2, ls="--", lw=1, label="Treat all")
    ax.axhline(0, color=TEXT_2, lw=1, label="Treat none")
    ax.set_ylim(-0.02, tb.y.mean() + 0.02)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curve analysis (test set C)")
    ax.legend(fontsize=7)
    save(fig, "decision_curves", "evaluation")

    # ---------------- ablation table A1-A4 (mean +- std over seeds) ---------
    abl = {
        "A1 transfer": ["W2_GRU_T0", "W2_GRU_T0_frozen", "W2_GRU_T1_frozen", "W2_GRU_T1_finetune",
                        "W2_GRU_T2", "W2_LSTM_T0", "W2_LSTM_T1_finetune"],
        "A2 medical preprocessing": ["W2_GRU_T0", "W2_GRU_T0_naive", "M3_xgboost_rep", "A2_XGB_naive"],
        "A3 class balancing": ["W2_GRU_T0", "W2_GRU_T0_posweight", "W5aug_GRU_T0_plus50",
                               "W5aug_GRU_T0_plus100", "W5aug_GRU_T0_synthetic_only",
                               "M3_xgboost_rep", "A3_XGB_scale_pos_weight"],
        "A4 representation": ["M3_xgboost_rep", "M1_logistic", "W2_GRU_T0", "W2_LSTM_T0", "W4_AE_latent_LR"],
    }
    rows = []
    for group, arms in abl.items():
        for a in arms:
            s = summary[summary.arm == a]
            if s.empty:
                continue
            s = s.iloc[0]
            rows.append({"ablation": group, "arm": a, "label": LABELS.get(a, a), "n_runs": s.n_runs,
                         "AUROC": f"{s.auroc_mean:.3f} ± {s.auroc_std:.3f}",
                         "AUPRC": f"{s.auprc_mean:.3f} ± {s.auprc_std:.3f}",
                         "Event 1": f"{s.event1_mean:.3f} ± {s.event1_std:.3f}",
                         "Brier": f"{s.brier_mean:.4f}", "H": f"{s.hl_h_mean:.1f}",
                         "H after Platt": f"{s.hl_h_platt_mean:.1f}",
                         "stop log-loss": f"{s.stop_log_loss_mean:.4f}"})
    pd.DataFrame(rows).to_csv(OUT / "ablations.csv", index=False)

    # ---------------- fairness ------------------------------------------------
    st = prep.static.copy()
    st["age_band"] = pd.cut(st["Age"], [b[0] for b in AGE_BANDS] + [AGE_BANDS[-1][1]], right=False,
                            labels=[b[2] for b in AGE_BANDS]).astype(str)
    st["sex"] = st["Gender"].map({0: "Female", 1: "Male"}).fillna("Unknown")
    st["icu_type"] = st["ICUType"].map(ICU_TYPES).astype(str)
    frows = []
    for k in ("best_overall", "best_sequence", "clinical_score"):
        name = key[k]
        t = test_of(name).merge(st[["age_band", "sex", "icu_type"]], left_on="RecordID", right_index=True)
        thr = per_run[name]["thresholds"]["se80"]
        for attr in ("age_band", "sex", "icu_type"):
            for level, g in t.groupby(attr):
                if g.y.nunique() < 2 or len(g) < 30:
                    continue
                ci = bootstrap_ci(g.y.to_numpy(), g.proba.to_numpy(), n_boot=300)
                c = clinical_at(g.y, g.proba, thr)
                frows.append({"model": LABELS.get(arm_of(name), name), "attribute": attr, "group": level,
                              "n": len(g), "deaths": int(g.y.sum()), "mortality": g.y.mean(),
                              "auroc": ranking_metrics(g.y, g.proba)["auroc"],
                              "auroc_ci_low": ci["auroc_ci"][0], "auroc_ci_high": ci["auroc_ci"][1],
                              "sensitivity_at_se80": c["sensitivity"], "specificity_at_se80": c["specificity"],
                              "ppv_at_se80": c["ppv"], "mean_predicted": g.proba.mean(),
                              "calibration_in_the_large": g.proba.mean() - g.y.mean()})
    fair = pd.DataFrame(frows)
    fair.round(4).to_csv(OUT / "fairness.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2, 4]})
    models = fair.model.unique()
    for ax, attr in zip(axes, ("age_band", "sex", "icu_type")):
        sub = fair[fair.attribute == attr]
        order = [b[2] for b in AGE_BANDS] + ["Female", "Male"] + list(ICU_TYPES.values())
        groups = sorted(dict.fromkeys(sub.group), key=lambda g: order.index(g) if g in order else 99)
        x = np.arange(len(groups))
        w = 0.8 / len(models)
        for i, (m, color) in enumerate(zip(models, (PALETTE[0], PALETTE[1], PALETTE[6]))):
            s = sub[sub.model == m].set_index("group").reindex(groups)
            ax.bar(x + (i - (len(models) - 1) / 2) * w, s.auroc, w * 0.92, color=color, label=m)
            ax.errorbar(x + (i - (len(models) - 1) / 2) * w, s.auroc,
                        yerr=[s.auroc - s.auroc_ci_low, s.auroc_ci_high - s.auroc], fmt="none",
                        ecolor=TEXT_2, lw=0.8, capsize=1.5)
        ax.set_xticks(x, [g.replace("Cardiac surgery recovery", "Card. surg.") for g in groups])
        ax.set_ylim(0.5, 1.0)
        ax.set_title({"age_band": "Age band", "sex": "Sex", "icu_type": "ICU type"}[attr])
    axes[0].set_ylabel("AUROC on test set C (95% CI)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.08))
    save(fig, "fairness_auroc", "evaluation")
    plot_learning_curves()
    print(json.dumps(delong, indent=1))


def plot_learning_curves(seed=0):
    """Stop log-loss per epoch of the GRU transfer arms (one seed)."""
    hist_dir = ARTIFACTS_DIR / "sequence" / "histories"
    arms = [("T0", PALETTE[0]), ("T0_frozen", PALETTE[2]), ("T1_frozen", PALETTE[1]),
            ("T1_finetune", PALETTE[6]), ("T2", PALETTE[3])]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for arm, color in arms:
        path = hist_dir / f"W2_GRU_{arm}_s{seed}.csv"
        if not path.exists():
            continue
        h = pd.read_csv(path)
        x = np.arange(1, len(h) + 1)
        ax.plot(x, h.stop_log_loss, color=color, marker="o", ms=3, ls="--" if arm == "T1_frozen" else "-",
                zorder=3 if arm == "T1_frozen" else 2, label=LABELS.get(f"W2_GRU_{arm}", arm))
        if "phase" in h:
            n_warm = int((h.phase == "warmup").sum())
            ax.axvline(n_warm + 0.5, color=color, ls=":", lw=1)
    ax.set(xlabel="Epoch (T1 fine-tune: warm-up, then unfrozen after the dotted line)",
           ylabel="Log-loss on stop", title=f"Validation curves of the GRU transfer arms (seed {seed})")
    ax.set_ylim(top=0.40)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(fontsize=7, loc="upper right")
    save(fig, "learning_curves_gru_arms", "evaluation")

