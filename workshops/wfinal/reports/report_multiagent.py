"""Multi-agent analysis for the final report, from evaluations/results/robustness/.

Writes evaluations/results/report/*.csv and docs/final/figures/fig_{pareto,robustness}.pdf:

    robustness.csv      return per policy group x condition (customers, observation noise)
    customer_regret.csv customer welfare per offer: static, customer agent, oracle, best possible
    metagame.csv        empirical game: retention strategy x customer strategy -> both payoffs
    committee.csv       K retention agents voting (K = 1, 3, 5)
    mixture.csv         return when a share q of customers are customer agents
    failures.csv        outcome of each decision (customer-agent condition, learned policies)
    failures_by.csv     return and outcome by churn label, valid-action set and trajectory shape
    generalisation.csv  best validation return vs test return per run

    python reports/report_multiagent.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W3 = Path(__file__).resolve().parents[1]
ROB = W3 / "evaluations" / "results" / "robustness"
ABL = W3 / "evaluations" / "results" / "ablation"
OUT = W3 / "evaluations" / "results" / "report"
FIG = W3.parents[1] / "docs" / "final" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
DO_NOTHING = 5


def load() -> pd.DataFrame:
    frames = []
    for f in ROB.glob("*/*.csv"):
        cond, pol = f.stem.split("__")
        m = re.match(r"(dqn|ppo)_train-(agent|static)_(s\d+|committee\d)", pol)
        if m:
            algo, trained, which = m.groups()
        else:
            algo, trained, which = pol, "none", "ref"
        frames.append(pd.read_csv(f, dtype={"valid": str}).assign(variant=f.parent.name, condition=cond, policy=pol, algo=algo,
                                            trained=trained, which=which))
    d = pd.concat(frames, ignore_index=True)
    d["group"] = np.where(d.trained == "none", d.algo,
                          d.variant.str[:1] + " " + d.algo.str.upper() + " (" + d.trained + ")")
    return d


def _run_means(d: pd.DataFrame) -> pd.DataFrame:
    return (d.groupby(["variant", "group", "algo", "trained", "which", "condition"])
            .agg(ret=("reward", "mean"), welfare=("customer_reward", "mean"), acc=("accepted", "mean"),
                 interv=("action", lambda a: float((a != DO_NOTHING).mean())))
            .reset_index())


def robustness(runs: pd.DataFrame) -> pd.DataFrame:
    single = runs[runs.which.str.startswith("s") | (runs.which == "ref")]
    tab = single.groupby(["group", "condition"]).ret.agg(["mean", "std"]).reset_index()
    wide = tab.pivot(index="group", columns="condition", values="mean") * 1e3
    order = ["customer-agent", "customer-static", "customer-oracle", "customer-taker", "customer-contrarian",
             "customer-refuser", "noise-0.5", "noise-1.0"]
    wide = wide[[c for c in order if c in wide.columns]].round(2)
    wide.to_csv(OUT / "robustness.csv")
    # Noise: relative drop vs the clean customer-agent evaluation, paired by run.
    clean = single[single.condition == "customer-agent"].set_index(["variant", "algo", "trained", "which"]).ret
    rows = []
    for sigma in ("noise-0.5", "noise-1.0"):
        n = single[single.condition == sigma].set_index(["variant", "algo", "trained", "which"]).ret
        rel = (n / clean.reindex(n.index) - 1) * 100
        rows.append(dict(condition=sigma, mean_change_pct=rel.mean(), min_pct=rel.min(), max_pct=rel.max(), runs=len(rel)))
    pd.DataFrame(rows).round(1).to_csv(OUT / "noise.csv", index=False)
    return wide


def customer_regret(d: pd.DataFrame) -> pd.DataFrame:
    offers = d[(d.action != DO_NOTHING) & d.condition.isin(["customer-agent", "customer-static"])
               & (d.which != "ref") & d.which.str.startswith("s")]
    rows = []
    for cond, sub in offers.groupby("condition"):
        u, p = sub.utility_if_accepted, sub.p_accept
        oracle_p = np.where(u > 0, 0.95, 0.05)
        rows.append(dict(customer=cond.split("-")[1], offers=len(sub), favourable_pct=100 * (u > 0).mean(),
                         p_accept_fav=p[u > 0].mean(), p_accept_unfav=p[u <= 0].mean(),
                         welfare=(p * u).mean(), welfare_oracle_floor=(oracle_p * u).mean(),
                         welfare_best=np.maximum(u, 0).mean()))
    t = pd.DataFrame(rows)
    t["share_of_oracle_pct"] = 100 * t.welfare / t.welfare_oracle_floor
    t.round(4).to_csv(OUT / "customer_regret.csv", index=False)
    return t


def metagame(runs: pd.DataFrame) -> pd.DataFrame:
    """Empirical game: rows = retention strategies, columns = customer strategies."""
    single = runs[runs.which.str.startswith("s") | (runs.which == "ref")].copy()
    single["rstrat"] = np.where(single.trained == "none", single.algo, "trained vs " + single.trained)
    t = (single[single.condition.str.startswith("customer-")]
         .groupby(["rstrat", "condition"])[["ret", "welfare"]].mean().reset_index())
    t["customer"] = t.condition.str.replace("customer-", "")
    t = t[t.customer.isin(["static", "agent", "oracle"])]
    t.round(5).to_csv(OUT / "metagame.csv", index=False)
    return t


def committee(runs: pd.DataFrame) -> pd.DataFrame:
    r = runs[runs.condition.isin(["customer-agent", "customer-static"]) & (runs.trained != "none")].copy()
    r["K"] = np.where(r.which.str.startswith("committee"), r.which.str[-1].astype(str), "1")
    t = r.groupby(["variant", "algo", "trained", "condition", "K"]).ret.mean().unstack("K") * 1e3
    t.round(2).to_csv(OUT / "committee.csv")
    return t


def mixture(d: pd.DataFrame) -> pd.DataFrame:
    """Same episodes (paired RNG) against both customers: return if a share q are customer agents."""
    base = d[d.condition.isin(["customer-agent", "customer-static"]) & d.which.str.match(r"s\d+|ref")]
    m = base.groupby(["group", "condition"]).reward.mean().unstack() * 1e3
    rows = []
    for q in np.linspace(0, 1, 5):
        for g, r in m.iterrows():
            rows.append(dict(group=g, q=q, ret=q * r["customer-agent"] + (1 - q) * r["customer-static"]))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "mixture.csv", index=False)
    return t


def failures(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = d[(d.condition == "customer-agent") & d.which.str.startswith("s") & (d.trained == "agent")].copy()
    red = f.p_churn_before - f.p_churn_after
    f["outcome"] = np.select(
        [f.valid == "5", f.action == DO_NOTHING, f.accepted == 0, red <= 1e-9],
        ["no offer possible", "chose do nothing", "offer rejected", "accepted, no churn reduction"],
        "accepted, churn reduced")
    out = (f.groupby("outcome").agg(share=("reward", lambda r: len(r) / len(f)), ret=("reward", "mean"))
           .reset_index())
    out.round(4).to_csv(OUT / "failures.csv", index=False)
    f["valid_set"] = np.where(f.valid == "05", "content or nothing", np.where(f.valid == "5", "nothing", "other offers"))
    f["risk"] = pd.qcut(f.p_churn_before, 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    by = []
    for col in ("is_churn", "valid_set", "shape", "risk"):
        g = f.groupby(col, observed=True)
        t = pd.DataFrame({"share": g.size() / len(f), "ret": g.reward.mean(),
                          "interv": g.action.apply(lambda a: (a != DO_NOTHING).mean()),
                          "acc_given_offer": g.apply(lambda s: s.accepted[s.action != DO_NOTHING].mean()),
                          "neg_reward": g.reward.apply(lambda r: (r < 0).mean())}).reset_index()
        t.insert(0, "by", col)
        t = t.rename(columns={col: "level"})
        by.append(t)
    byt = pd.concat(by)
    byt.round(4).to_csv(OUT / "failures_by.csv", index=False)
    return out, byt


def generalisation() -> pd.DataFrame:
    val = pd.read_csv(OUT / "validation_curves.csv")
    best = val.groupby(["variant", "algo", "customer", "seed"]).ret.max().rename("val_best").reset_index()
    rows = []
    for _, r in best.iterrows():
        j = ABL / r.variant / f"{r.algo}_{r.customer}_s{r.seed}.json"
        if j.exists():
            rows.append(dict(**r.to_dict(), test=json.loads(j.read_text())["mean_episode_return"]))
    t = pd.DataFrame(rows)
    t["gap_pct"] = 100 * (t.test / t.val_best - 1)
    s = t.groupby(["algo", "customer"]).agg(val_best=("val_best", "mean"), test=("test", "mean"),
                                            gap_pct=("gap_pct", "mean")).reset_index()
    s.round(4).to_csv(OUT / "generalisation.csv", index=False)
    return s


def fig_pareto(runs: pd.DataFrame) -> None:
    single = runs[runs.which.str.startswith("s") | (runs.which == "ref")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, cond, title in ((axes[0], "customer-agent", "Against the customer agent"),
                            (axes[1], "customer-static", "Against the static customer")):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        sub = single[single.condition == cond]
        g = sub.groupby(["group", "trained"])[["ret", "welfare"]].mean().reset_index()
        for _, r in g.iterrows():
            if r.trained == "none":
                color, marker = GRAY, "s"
            else:
                color = SERIES[0] if r.trained == "agent" else SERIES[1]
                marker = "o" if "DQN" in r.group else "^"
            ax.scatter(1e3 * r.ret, r.welfare, s=46, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=3)
            if r.trained == "none":
                ax.annotate(r.group, (1e3 * r.ret, r.welfare), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
        ax.scatter(0, 0, s=46, color=GRAY, marker="D", edgecolor="white", zorder=3)
        ax.annotate("do nothing", (0, 0), xytext=(6, 2), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(r"retention return ($\times10^{-3}$)", fontsize=8, color=INK2)
        ax.set_ylabel("customer utility per episode", fontsize=8, color=INK2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", color=SERIES[0], label="trained vs customer agent (DQN)"),
               Line2D([], [], ls="", marker="^", color=SERIES[0], label="trained vs customer agent (PPO)"),
               Line2D([], [], ls="", marker="o", color=SERIES[1], label="trained vs static (DQN)"),
               Line2D([], [], ls="", marker="^", color=SERIES[1], label="trained vs static (PPO)")]
    fig.legend(handles=handles, ncol=4, fontsize=7, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_pareto.pdf")
    plt.close(fig)


def fig_robustness(wide: pd.DataFrame) -> None:
    cols = ["customer-agent", "customer-static", "customer-oracle", "customer-taker", "customer-contrarian",
            "customer-refuser", "noise-0.5", "noise-1.0"]
    labels = ["agent", "static", "oracle", "taker", "contrarian", "refuser", r"agent + noise 0.5$\sigma$",
              r"agent + noise 1$\sigma$"]
    cols = [c for c in cols if c in wide.columns]
    groups = [g for g in wide.index if g[0] in "67"] + [g for g in ("heuristic", "random") if g in wide.index]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=7.5)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    learned = [g for g in groups if g[0] in "67"]
    x = np.arange(len(cols))
    lo = wide.loc[learned, cols].min()
    hi = wide.loc[learned, cols].max()
    mean = wide.loc[learned, cols].mean()
    ax.bar(x, mean.values, width=0.55, color=SERIES[0], label="learned policies (mean of 8 groups)")
    ax.errorbar(x, mean.values, yerr=[mean - lo, hi - mean], fmt="none", ecolor=INK2, elinewidth=1, capsize=3,
                label="range over groups")
    for k, (ref, mk) in enumerate((("heuristic", "D"), ("random", "s"))):
        if ref in wide.index:
            vals = wide.loc[ref, cols].values
            ax.scatter(x, vals, marker=mk, s=34, color=[SERIES[1], GRAY][k], zorder=3, edgecolor="white", label=ref)
    ax.set_xticks(x, [labels[["customer-agent", "customer-static", "customer-oracle", "customer-taker",
                              "customer-contrarian", "customer-refuser", "noise-0.5", "noise-1.0"].index(c)] for c in cols])
    ax.set_ylabel(r"test return ($\times10^{-3}$)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "fig_robustness.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    d = load()
    runs = _run_means(d)
    runs.to_csv(OUT / "robustness_runs.csv", index=False)
    wide = robustness(runs)
    print(wide, "\n", pd.read_csv(OUT / "noise.csv"))
    print(customer_regret(d))
    mg = metagame(runs)
    print(mg.pivot(index="rstrat", columns="customer", values="ret").mul(1e3).round(2))
    print(mg.pivot(index="rstrat", columns="customer", values="welfare").round(4))
    print(committee(runs))
    mixture(d)
    fo, fb = failures(d)
    print(fo, "\n", fb)
    print(generalisation())
    fig_pareto(runs)
    fig_robustness(wide)


if __name__ == "__main__":
    main()
