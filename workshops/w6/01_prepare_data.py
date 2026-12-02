"""W6 · Step 1: medical preprocessing + exploratory analysis of PhysioNet 2012.

Run from ``workshops/w6``::

    python 01_prepare_data.py

Builds ``cache/`` (inputs for every later step) and ``artifacts/eda/``. As in the
KKBox EDA, the descriptive analysis only looks at the ``fit`` partition.
"""

import json

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.constants import AGE_BANDS, ARTIFACTS_DIR, ICU_TYPES, SERIES, TARGET
from src.data import save_prepared
from src.medical_preprocessing import prepare
from src.plotting import DIED, SURVIVED, TEXT_2, plt, save

OUT = ARTIFACTS_DIR / "eda"


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return lo, hi


def rate_table(df, by):
    g = df.groupby(by, observed=True)[TARGET].agg(n="size", deaths="sum")
    g["mortality"] = g["deaths"] / g["n"]
    ci = [wilson(k, n) for k, n in zip(g["deaths"], g["n"])]
    g["ci_low"], g["ci_high"] = zip(*ci)
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = prepare()
    save_prepared(d)
    static, split = d["static"].copy(), d["split"]
    static["split"] = split
    (OUT / "cleaning_report.json").write_text(json.dumps(d["report"], indent=2))

    # --- cohorts ------------------------------------------------------------
    cohort = (static.groupby(["set", "split"])[TARGET].agg(n="size", deaths="sum")
              .assign(mortality=lambda t: t["deaths"] / t["n"]))
    cohort.to_csv(OUT / "cohort_summary.csv")
    print(cohort)

    fit = (split == "fit").to_numpy()
    sf = static[fit].copy()
    y = sf[TARGET].to_numpy()
    values, counts = d["values"][fit], d["counts"][fit]

    # --- coverage and frequency per series (KKBox: activity vs churn) --------
    rows = []
    for k, s in enumerate(SERIES):
        measured = counts[..., k].sum(axis=1) > 0
        n_obs = counts[..., k].sum(axis=1)
        rows.append({
            "series": s,
            "coverage_survived": measured[y == 0].mean(),
            "coverage_died": measured[y == 1].mean(),
            "mean_count_survived": n_obs[y == 0].mean(),
            "mean_count_died": n_obs[y == 1].mean(),
            "mortality_if_measured": y[measured].mean() if measured.any() else np.nan,
            "mortality_if_not": y[~measured].mean() if (~measured).any() else np.nan,
        })
    cov = pd.DataFrame(rows).sort_values("coverage_survived")
    cov.round(4).to_csv(OUT / "coverage_by_outcome.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 7))
    pos = np.arange(len(cov))
    ax.barh(pos - 0.2, cov["coverage_survived"], 0.38, color=SURVIVED, label="Survived")
    ax.barh(pos + 0.2, cov["coverage_died"], 0.38, color=DIED, label="Died in hospital")
    ax.set_yticks(pos, cov["series"])
    ax.set_xlabel("Share of stays with at least one measurement in 48 h")
    ax.legend(loc="lower right")
    ax.set_title("Coverage of each series by outcome (fit partition)")
    save(fig, "coverage_by_outcome", "eda")

    # --- mortality by subgroup ---------------------------------------------
    sf["age_band"] = pd.cut(sf["Age"], [b[0] for b in AGE_BANDS] + [AGE_BANDS[-1][1]],
                            right=False, labels=[b[2] for b in AGE_BANDS])
    sf["icu"] = sf["ICUType"].map(ICU_TYPES)
    sf["sex"] = sf["Gender"].map({0: "Female", 1: "Male"})
    sf["n_meas_decile"] = pd.qcut(d["counts"][fit].sum(axis=(1, 2)), 10, labels=False) + 1
    tables = {k: rate_table(sf, k) for k in ("age_band", "icu", "sex", "n_meas_decile")}
    for k, t in tables.items():
        t.round(4).to_csv(OUT / f"mortality_by_{k}.csv")

    base = y.mean()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True,
                             gridspec_kw={"width_ratios": [3, 4, 2, 6]})
    titles = {"age_band": "Age band", "icu": "ICU type", "sex": "Sex",
              "n_meas_decile": "Decile of number of measurements"}
    for ax, (k, t) in zip(axes, tables.items()):
        x = np.arange(len(t))
        err = np.vstack([t["mortality"] - t["ci_low"], t["ci_high"] - t["mortality"]])
        ax.bar(x, t["mortality"], 0.6, color=SURVIVED)
        ax.errorbar(x, t["mortality"], yerr=err, fmt="none", ecolor=TEXT_2, lw=1, capsize=2)
        ax.axhline(base, ls=":", color=TEXT_2, lw=1)
        labels = [str(i) for i in t.index]
        if k == "icu":
            labels = ["Card. surg.", "Coronary", "Medical", "Surgical"][: len(labels)] if False else [
                {"Cardiac surgery recovery": "Card. surg."}.get(i, i) for i in labels]
        ax.set_xticks(x, labels)
        ax.set_title(titles[k])
        if k != "n_meas_decile":
            for xi, n in zip(x, t["n"]):
                ax.text(xi, 0.005, f"n={n}", ha="center", va="bottom", fontsize=6, color="white")
    axes[0].set_ylabel("In-hospital mortality (95% Wilson CI)")
    save(fig, "mortality_by_group", "eda")

    # --- hourly trajectories by outcome (the sequential component) ---------
    show = ["GCS", "HR", "MAP", "Urine", "Lactate", "BUN"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, layout="constrained")
    hours = np.arange(values.shape[1])
    # last known value (forward fill), the value a clinician sees at each hour
    n_, t_, s_ = values.shape
    ffilled = pd.DataFrame(values.transpose(0, 2, 1).reshape(n_ * s_, t_)).ffill(axis=1)
    ffilled = ffilled.to_numpy().reshape(n_, s_, t_).transpose(0, 2, 1)
    for ax, s in zip(axes.ravel(), show):
        k = SERIES.index(s)
        for label, color, name in ((0, SURVIVED, "Survived"), (1, DIED, "Died")):
            v = ffilled[y == label][..., k]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    med = np.nanmedian(v, axis=0)
                    q1, q3 = np.nanpercentile(v, [25, 75], axis=0)
            ax.plot(hours, med, color=color, label=name)
            ax.fill_between(hours, q1, q3, color=color, alpha=0.15, lw=0)
        ax.set_title(f"{s}: last known value, median and IQR")
    for ax in axes[1]:
        ax.set_xlabel("Hours since ICU admission")
    fig.legend(handles=axes[0, 0].get_lines()[:2], loc="outside upper center", ncols=2)
    save(fig, "hourly_trajectories", "eda")

    # --- missingness heatmap: share measured per hour ----------------------
    share = (counts > 0).mean(axis=0).T           # (S, 48)
    order = np.argsort(share.mean(axis=1))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(share[order], aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(SERIES)), [SERIES[i] for i in order])
    ax.set_xlabel("Hour since ICU admission")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Share of stays measured in that hour")
    ax.set_title("Irregular sampling: share of stays with a measurement per hour (fit)")
    save(fig, "sampling_heatmap", "eda")

    # --- clinical scores vs outcome ----------------------------------------
    sc = rate_table(sf.assign(saps_band=pd.cut(sf["SAPS-I"], [-2, 9, 13, 16, 19, 22, 60])), "saps_band")
    sc.round(4).to_csv(OUT / "mortality_by_saps_band.csv")
    print(json.dumps(d["report"], indent=1)[:1500])
    print(f"fit mortality {base:.4f}; tabular {d['tabular'].shape}; "
          f"x_medical {d['x_medical'].shape}; x_naive {d['x_naive'].shape}")


if __name__ == "__main__":
    main()
