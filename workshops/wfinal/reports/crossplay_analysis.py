"""Cross-play analysis: emergent exploitation of the customer agent (KKBox).

Combines the ablation evaluations (policy evaluated with the customer it was trained
with) and the cross-play evaluations (with the other customer), and writes to
evaluations/results/crossplay/:

    crossplay_matrix.csv   per variant x algo x trained-with x evaluated-with:
                           return, churn reduction, acceptance, customer welfare,
                           share of accepted offers that are unfavourable to the customer
    crossplay_paired.csv   key test, paired by seed, both against the customer agent:
                           trained-with-agent vs trained-with-static
    crossplay_actions.csv  action share in each cell
    customer_errors.csv    random policy: the customers' base error rate per action

"Unfavourable accepted" = accepted offer with negative customer utility; the static
customer's rate (~3-4 %) is the floor produced by the utility noise.

    python reports/crossplay_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W3_ROOT = Path(__file__).resolve().parents[1]
ABL = W3_ROOT / "evaluations" / "results" / "ablation"
OUT = W3_ROOT / "evaluations" / "results" / "crossplay"


def _load() -> pd.DataFrame:
    frames = []
    for variant_dir in sorted(OUT.glob("*/")):
        variant = variant_dir.name
        for f in variant_dir.glob("*_episodes.csv"):
            algo, trained, evaluated, *seed = f.name.replace("_episodes.csv", "").split("_")
            frames.append(pd.read_csv(f).assign(
                variant=variant, algo=algo, trained=trained.split("-")[1], evaluated=evaluated.split("-")[1],
                seed=int(seed[0][1:]) if seed else -1))
        if variant == "random":
            continue
        for f in (ABL / variant).glob("*_episodes.csv"):     # trained and evaluated with the same customer
            algo, cust, seed = f.name.replace("_episodes.csv", "").split("_")
            frames.append(pd.read_csv(f).assign(variant=variant, algo=algo, trained=cust, evaluated=cust,
                                                seed=int(seed[1:])))
    return pd.concat(frames, ignore_index=True)


def _per_seed(d: pd.DataFrame) -> pd.DataFrame:
    acc = d[d.accepted == 1]
    keys = ["variant", "algo", "trained", "evaluated", "seed"]
    out = d.groupby(keys).agg(ret=("reward", "mean"), churn_red=("p_churn_reduction", "mean"),
                              acceptance=("accepted", "mean"), customer_welfare=("customer_reward", "mean"),
                              intervention=("action", lambda a: float((a != 5).mean())))
    out["unfav_accepted"] = acc.groupby(keys).customer_reward.apply(lambda s: float((s < 0).mean()))
    out["unfav_per_episode"] = d.assign(u=(d.accepted == 1) & (d.customer_reward < 0)).groupby(keys).u.mean()
    return out.reset_index()


def main() -> None:
    d = _load()
    seeds = _per_seed(d)
    learned = seeds[seeds.variant != "random"]
    metrics = ["ret", "churn_red", "acceptance", "customer_welfare", "intervention", "unfav_accepted",
               "unfav_per_episode"]
    matrix = learned.groupby(["variant", "algo", "trained", "evaluated"])[metrics].agg(["mean", "std"])
    matrix.columns = [f"{m}_{s}" for m, s in matrix.columns]
    matrix.to_csv(OUT / "crossplay_matrix.csv")

    rows = []
    for (variant, algo, evaluated), g in learned.groupby(["variant", "algo", "evaluated"]):
        piv = g.pivot(index="seed", columns="trained", values=metrics).dropna()
        for m in metrics:
            a, s = piv[(m, "agent")], piv[(m, "static")]
            diff = a - s
            wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
            rows.append({"variant": variant, "algo": algo, "evaluated_with": evaluated, "metric": m,
                         "trained_agent": a.mean(), "trained_static": s.mean(), "delta": diff.mean(),
                         "agent_higher": wins, "n": len(diff),
                         "p_t": stats.ttest_rel(a, s).pvalue if len(diff) > 1 else np.nan,
                         "p_sign": stats.binomtest(wins, wins + losses).pvalue if wins + losses else np.nan})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "crossplay_paired.csv", index=False)

    ld = d[d.variant != "random"]
    actions = pd.crosstab([ld.variant, ld.algo, ld.trained, ld.evaluated], ld.action_name, normalize="index")
    actions.to_csv(OUT / "crossplay_actions.csv")

    rnd = d[d.variant == "random"]
    if not rnd.empty:
        err = rnd.assign(unfav=(rnd.accepted == 1) & (rnd.customer_reward < 0)).groupby(
            ["evaluated", "action_name"]).agg(acceptance=("accepted", "mean"), unfav_per_offer=("unfav", "mean"),
                                              n=("accepted", "size"))
        err.to_csv(OUT / "customer_errors.csv")
        print("\nRandom policy (customer base errors):\n", err.round(3).to_string())

    pd.set_option("display.width", 200)
    print("\nMatrix (mean over seeds):\n", matrix[[c for c in matrix.columns if c.endswith("_mean")]].round(4))
    key = paired[(paired.evaluated_with == "agent") & paired.metric.isin(["unfav_accepted", "customer_welfare", "ret"])]
    print("\nKey test, against the customer agent (trained with agent vs static):\n",
          key.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
