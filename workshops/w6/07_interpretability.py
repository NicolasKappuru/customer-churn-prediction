"""W6 · Step 7: medical interpretability and failure modes.

- Global: TreeSHAP of the W1 XGBoost and Integrated Gradients of the best W2
  recurrent model, aggregated per clinical series; agreement with the variables
  of SAPS-I; share of attribution carried by the *measurement process*
  (counts, masks, recency) instead of physiological values.
- Local: 15 test cases chosen at the max-Event-1 threshold of XGBoost (tune):
  the 5 deaths with the highest risk (TP), the 5 deaths with the lowest risk (FN)
  and the 5 survivors with the highest risk (FP). For each: input summary,
  output, SHAP top factors and the IG heatmap (series x hour).
- Failure modes: characteristics of FN and FP against TP / TN on the whole test
  set (time to death, monitoring density, ICU type, age, clinical score).

Requires steps 2, 3 and 6.  ``python 07_interpretability.py``
"""

import json

import joblib
import numpy as np
import pandas as pd
import torch

from src.constants import ARTIFACTS_DIR, CHECKPOINT_DIR, ICU_TYPES, SERIES
from src.data import Prepared, load_predictions
from src.interpretability import (SAPS_I_VARIABLES, feature_kind, ig_baseline, integrated_gradients,
                                  series_of, shap_values_tree)
from src.medical_metrics import thresholds_from_tune
from src.models import CELLS
from src.plotting import DIED, SERIES as PALETTE, SURVIVED, TEXT_2, plt, save

torch.set_num_threads(2)
OUT = ARTIFACTS_DIR / "interpretability"
S = len(SERIES)


def load_gru(name, input_dim):
    ck = torch.load(CHECKPOINT_DIR / "sequence" / f"{name}.pt", weights_only=False)
    cell = "lstm" if "_LSTM_" in name else "gru"
    model = CELLS[cell](input_dim, ck["hp"]["hidden_dim"], ck["hp"]["layer_dim"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def per_series(values, names):
    df = pd.DataFrame({"feature": names, "value": values})
    df["series"] = df.feature.map(series_of)
    return df.groupby("series")["value"].sum().sort_values(ascending=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prep = Prepared()
    key = json.loads((ARTIFACTS_DIR / "evaluation" / "key_models.json").read_text())
    test = prep.idx("test")
    y = prep.y

    # ---------------- XGBoost: TreeSHAP --------------------------------------
    xgb = joblib.load(CHECKPOINT_DIR / "tabular" / "M3_xgboost.joblib")
    X_test = prep.tabular.iloc[test]
    sv, base_value = shap_values_tree(xgb, X_test)
    names = list(prep.tabular.columns)
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["series"] = imp.feature.map(series_of)
    imp["kind"] = imp.feature.map(feature_kind)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT / "xgb_shap_features.csv", index=False)
    by_series = imp.groupby("series")["mean_abs_shap"].sum().sort_values(ascending=False)
    by_kind = imp.groupby("kind")["mean_abs_shap"].sum() / imp["mean_abs_shap"].sum()

    import shap
    fig = plt.figure(figsize=(7, 6))
    shap.summary_plot(sv, X_test, max_display=20, show=False, plot_size=None)
    plt.title("XGBoost (W1): TreeSHAP on test set C, top 20 features")
    save(plt.gcf(), "xgb_shap_beeswarm", "interpretability")

    # ---------------- recurrent model: Integrated Gradients ------------------
    seq_name = key["best_sequence"]
    model = load_gru(seq_name, prep.x_medical.shape[2])
    base = ig_baseline(prep.x_medical[prep.idx("fit")], S)
    ig = integrated_gradients(model, prep.x_medical[test], base)          # (N, 48, C)
    ch = prep.channels_medical
    ig_abs_channel = np.abs(ig).sum(1).mean(0)                           # (C,)
    ig_ch = pd.DataFrame({"channel": ch, "mean_abs_ig": ig_abs_channel})
    ig_ch["series"] = ig_ch.channel.map(series_of)
    ig_ch["kind"] = ig_ch.channel.map(feature_kind)
    ig_ch.sort_values("mean_abs_ig", ascending=False).to_csv(OUT / "gru_ig_channels.csv", index=False)
    ig_series = ig_ch.groupby("series")["mean_abs_ig"].sum().sort_values(ascending=False)
    ig_kind = ig_ch.groupby("kind")["mean_abs_ig"].sum() / ig_ch["mean_abs_ig"].sum()
    hour_profile = np.abs(ig).sum(2).mean(0)                              # (48,)

    # global comparison per series
    glob = pd.DataFrame({"xgb_shap_share": by_series / by_series.sum(),
                         "gru_ig_share": ig_series / ig_series.sum()}).fillna(0)
    glob["in_SAPS_I"] = [s in SAPS_I_VARIABLES or (s == "Age") for s in glob.index]
    glob["rank_xgb"] = glob.xgb_shap_share.rank(ascending=False).astype(int)
    glob["rank_gru"] = glob.gru_ig_share.rank(ascending=False).astype(int)
    glob = glob.sort_values("xgb_shap_share", ascending=False)
    glob.round(4).to_csv(OUT / "global_importance_by_series.csv")
    top10 = glob.head(10)
    agreement = {
        "xgb_top10_series": list(top10.index),
        "gru_top10_series": list(glob.sort_values("gru_ig_share", ascending=False).head(10).index),
        "xgb_top10_in_SAPS_I": int(top10.in_SAPS_I.sum()),
        "spearman_xgb_vs_gru": float(glob[["xgb_shap_share", "gru_ig_share"]].corr("spearman").iloc[0, 1]),
        "xgb_share_by_kind": by_kind.round(4).to_dict(),
        "gru_share_by_kind": ig_kind.round(4).to_dict(),
        "gru_ig_share_last_12h": float(hour_profile[-12:].sum() / hour_profile.sum()),
        "gru_ig_share_first_12h": float(hour_profile[:12].sum() / hour_profile.sum()),
    }
    (OUT / "global_agreement.json").write_text(json.dumps(agreement, indent=2))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [3, 2]})
    g15 = glob.head(15).iloc[::-1]
    pos = np.arange(len(g15))
    a1.barh(pos - 0.2, g15.xgb_shap_share, 0.38, color=PALETTE[0], label="XGBoost (TreeSHAP)")
    a1.barh(pos + 0.2, g15.gru_ig_share, 0.38, color=PALETTE[1], label=f"{seq_name.split('_s')[0]} (IG)")
    a1.set_yticks(pos, [f"{s}{' *' if sap else ''}" for s, sap in zip(g15.index, g15.in_SAPS_I)])
    a1.set_xlabel("Share of total attribution")
    a1.set_title("Attribution per clinical series (* = in SAPS-I)")
    a1.legend(loc="lower right")
    a2.plot(np.arange(48), hour_profile / hour_profile.sum(), color=PALETTE[1])
    a2.set(xlabel="Hour since ICU admission", ylabel="Share of |IG| attribution",
           title="When the recurrent model looks")
    save(fig, "global_attribution", "interpretability")

    # ---------------- 15 cases ------------------------------------------------
    xgb_pred = load_predictions("M3_xgboost")
    seq_pred = load_predictions(seq_name)
    tune = xgb_pred[xgb_pred.split == "tune"]
    thr = thresholds_from_tune(tune.y.to_numpy(), tune.proba.to_numpy())["event1"]
    tp_ = xgb_pred.iloc[test].assign(pos=np.arange(len(test)), gru=seq_pred.proba.iloc[test].to_numpy())
    pred = tp_.proba >= thr
    cases = pd.concat([
        tp_[(tp_.y == 1) & pred].nlargest(5, "proba").assign(case_type="TP"),
        tp_[(tp_.y == 1) & ~pred].nsmallest(5, "proba").assign(case_type="FN"),
        tp_[(tp_.y == 0) & pred].nlargest(5, "proba").assign(case_type="FP"),
    ])
    st = prep.static
    tab = prep.tabular
    rows = []
    for i, (_, c) in enumerate(cases.iterrows(), 1):
        rid, p = int(c.RecordID), int(c.pos)
        s_row = pd.Series(sv[p], index=names)
        top = s_row.reindex(s_row.abs().sort_values(ascending=False).index)[:6]
        ig_s = pd.Series(ig[p].sum(0), index=ch)
        ig_ser = ig_s.groupby(ig_s.index.map(series_of)).sum()
        ig_top = ig_ser.reindex(ig_ser.abs().sort_values(ascending=False).index)[:4]
        r = tab.loc[rid]
        rows.append({
            "case": i, "type": c.case_type, "RecordID": rid, "xgb_risk": round(c.proba, 3),
            "gru_risk": round(c.gru, 3), "age": st.loc[rid, "Age"],
            "icu": ICU_TYPES.get(int(st.loc[rid, "ICUType"]), "?"), "SAPS-I": st.loc[rid, "SAPS-I"],
            "SOFA": st.loc[rid, "SOFA"], "length_of_stay_days": st.loc[rid, "Length_of_stay"],
            "survival_days": st.loc[rid, "Survival"],
            "GCS_last": r.get("GCS_last"), "Lactate_max": r.get("Lactate_max"), "BUN_last": r.get("BUN_last"),
            "Urine_total": r.get("Urine_total"), "MechVent_count": r.get("MechVent_count"),
            "n_measurements": r.get("n_measurements"),
            "shap_top": "; ".join(f"{k}={r.get(k, np.nan):.3g} ({v:+.2f})" for k, v in top.items()),
            "ig_top_series": "; ".join(f"{k} ({v:+.2f})" for k, v in ig_top.items()),
        })
        # per-case figure: SHAP bars + IG heatmap
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2, 3]})
        tt = top.iloc[::-1]
        a1.barh(range(len(tt)), tt.values, color=[DIED if v > 0 else SURVIVED for v in tt.values])
        a1.set_yticks(range(len(tt)), [f"{k} = {r.get(k, np.nan):.3g}" for k in tt.index], fontsize=7)
        a1.axvline(0, color=TEXT_2, lw=0.8)
        a1.set_xlabel("SHAP (log-odds), XGBoost")
        heat = ig[p][:, :S] + ig[p][:, S:2 * S] + ig[p][:, 2 * S:3 * S]   # per series and hour
        order = np.argsort(-np.abs(heat).sum(0))[:12]
        lim = np.abs(heat[:, order]).max() + 1e-9
        im = a2.imshow(heat[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        a2.set_yticks(range(len(order)), [SERIES[k] for k in order], fontsize=7)
        a2.set_xlabel("Hour since ICU admission")
        a2.grid(False)
        fig.colorbar(im, ax=a2, label="IG (red raises risk)")
        fig.suptitle(f"Case {i} ({c.case_type}), RecordID {rid}: XGBoost risk {c.proba:.2f}, "
                     f"GRU risk {c.gru:.2f}, outcome {'died' if c.y else 'survived'}", fontsize=9)
        save(fig, f"case_{i:02d}_{c.case_type}_{rid}", "interpretability/cases")
    pd.DataFrame(rows).to_csv(OUT / "cases.csv", index=False)

    # ---------------- failure modes on the whole test set ---------------------
    t = tp_.copy()
    t["pred"] = (t.proba >= thr).astype(int)
    t["outcome"] = np.select([(t.y == 1) & (t.pred == 1), (t.y == 1) & (t.pred == 0),
                              (t.y == 0) & (t.pred == 1)], ["TP", "FN", "FP"], "TN")
    t = t.join(st[["Age", "ICUType", "SAPS-I", "SOFA", "Length_of_stay", "Survival"]], on="RecordID")
    t = t.join(tab[["n_measurements", "n_series_observed", "MechVent_count", "Lactate_count"]], on="RecordID")
    t["death_after_days"] = np.where(t.y == 1, t.Survival, np.nan)
    t["late_death_gt14d"] = np.where(t.y == 1, (t.Survival > 14).astype(float), np.nan)
    # survivors whose death is recorded after discharge (Survival > 0 with label 0)
    t["died_after_discharge"] = np.where(t.y == 0, (t.Survival > 0).astype(float), np.nan)
    t["ventilated"] = (t.MechVent_count.fillna(0) > 0).astype(float)
    t["lactate_measured"] = (t.Lactate_count.fillna(0) > 0).astype(float)
    t["cardiac_surgery_unit"] = (t.ICUType == 2).astype(float)
    t["age_over_80"] = (t.Age >= 80).astype(float)
    fm = t.groupby("outcome").agg(
        n=("y", "size"), age_mean=("Age", "mean"), age_over_80=("age_over_80", "mean"),
        saps_mean=("SAPS-I", "mean"), sofa_mean=("SOFA", "mean"), los_median=("Length_of_stay", "median"),
        death_after_days_median=("death_after_days", "median"), late_death_gt14d=("late_death_gt14d", "mean"),
        died_after_discharge=("died_after_discharge", "mean"),
        n_measurements_median=("n_measurements", "median"), series_observed_mean=("n_series_observed", "mean"),
        ventilated=("ventilated", "mean"), lactate_measured=("lactate_measured", "mean"),
        cardiac_surgery_unit=("cardiac_surgery_unit", "mean"))
    fm.round(3).to_csv(OUT / "failure_modes_by_outcome.csv")
    by_icu = t.groupby("ICUType").apply(lambda g: pd.Series({
        "n": len(g), "deaths": int(g.y.sum()),
        "sensitivity": ((g.y == 1) & (g.pred == 1)).sum() / max(1, (g.y == 1).sum()),
        "ppv": ((g.y == 1) & (g.pred == 1)).sum() / max(1, g.pred.sum())}), include_groups=False)
    by_icu.index = by_icu.index.map(ICU_TYPES)
    by_icu.round(3).to_csv(OUT / "errors_by_icu_type.csv")
    # sensitivity by time to death
    deaths = t[t.y == 1].copy()
    deaths["death_window"] = pd.cut(deaths.Survival, [-1, 2, 7, 14, 30, 400],
                                    labels=["<=2 d", "3-7 d", "8-14 d", "15-30 d", ">30 d"])
    sens_time = deaths.groupby("death_window", observed=True).agg(
        deaths=("y", "size"), sensitivity=("pred", "mean"), mean_risk=("proba", "mean"))
    sens_time.round(3).to_csv(OUT / "sensitivity_by_time_to_death.csv")
    print(fm.round(2).T.to_string())
    print(sens_time)
    print(json.dumps(agreement, indent=1))


if __name__ == "__main__":
    main()
