"""Learning curves, convergence and strategy evolution for the final report.

Parses the training logs (validation every 250 episodes on 100 validation episodes,
seed 0) of the 140 retention runs (experiments/logs/<variant>_<algo>_<customer>_s<seed>_train.log)
and the customer-agent log (runs/logs/customer_train_fixed.log), and writes:

    docs/final/figures/fig_learning_retention.pdf   validation return vs episode
    docs/final/figures/fig_strategy_evolution.pdf   validation action share vs episode
    docs/final/figures/fig_learning_customer.pdf    customer agent: return and acceptance
    evaluations/results/report/convergence.csv      stop reasons and lengths per algo x customer
    evaluations/results/report/validation_curves.csv

    python reports/report_learning.py
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W3 = Path(__file__).resolve().parents[1]
LOGS = W3 / "experiments" / "logs"
FIG = W3.parents[1] / "docs" / "final" / "figures"
OUT = W3 / "evaluations" / "results" / "report"

# Reference palette (dataviz skill), fixed order; "Do nothing" in neutral gray.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
ACTIONS = ["Content", "Reactivate", "Trend", "Completion", "Intensifier", "Do nothing"]
ACTION_COLORS = SERIES[:5] + [GRAY]
CONFIG_COLORS = {"exploratory": SERIES[0], "balanced": SERIES[1], "conservative": SERIES[2]}
VARIANT_LABEL = {"6_dl_only": "6 DL only", "7_norm_dl": "7 Norm + DL", "1_baseline": "1 Baseline"}

VAL = re.compile(r"Validation \| (\w+) \| episode=(\d+) \| mean_return=([+-][\d.]+).*actions=(\{.*\})")
STOP = re.compile(r"\[(\w+)\] stop at episode (\d+): (\w+)")


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def parse_retention() -> tuple[pd.DataFrame, pd.DataFrame]:
    vals, stops = [], []
    for f in sorted(LOGS.glob("*_train.log")):
        m = re.match(r"(\d_[a-z_]+)_(dqn|ppo)_(agent|static)_s(\d+)_train\.log", f.name)
        if not m:
            continue
        variant, algo, cust, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        configs_seen = []
        for line in f.read_text(errors="replace").splitlines():
            v = VAL.search(line)
            if v:
                acts = ast.literal_eval(v.group(4))
                total = sum(acts.values()) or 1
                row = dict(variant=variant, algo=algo, customer=cust, seed=seed, config=v.group(1),
                           episode=int(v.group(2)), ret=float(v.group(3)))
                row.update({ACTIONS[k]: acts.get(k, 0) / total for k in range(6)})
                vals.append(row)
                if v.group(1) not in configs_seen:
                    configs_seen.append(v.group(1))
            s = STOP.search(line)
            if s:
                stops.append(dict(variant=variant, algo=algo, customer=cust, seed=seed, config=s.group(1),
                                  episodes=int(s.group(2)), reason=s.group(3)))
        # Configurations that ran to the cap have no "stop at" line.
        stopped = {r["config"] for r in stops if (r["variant"], r["algo"], r["customer"], r["seed"]) ==
                   (variant, algo, cust, seed)}
        for c in configs_seen:
            if c not in stopped:
                last = max(r["episode"] for r in vals if (r["variant"], r["algo"], r["customer"], r["seed"],
                                                          r["config"]) == (variant, algo, cust, seed, c))
                stops.append(dict(variant=variant, algo=algo, customer=cust, seed=seed, config=c,
                                  episodes=last, reason="cap"))
    return pd.DataFrame(vals), pd.DataFrame(stops)


def convergence_table(val: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    best = (val.sort_values("ret", ascending=False)
            .groupby(["variant", "algo", "customer", "seed", "config"]).head(1)
            .rename(columns={"episode": "best_episode"})[["variant", "algo", "customer", "seed", "config",
                                                          "best_episode"]])
    d = stops.merge(best, on=["variant", "algo", "customer", "seed", "config"], how="left")
    g = d.groupby(["algo", "customer"])
    tab = pd.DataFrame({
        "runs": g.size(),
        "converged_pct": g.reason.apply(lambda r: 100 * (r == "converged").mean()),
        "diverged_pct": g.reason.apply(lambda r: 100 * (r == "diverged").mean()),
        "cap_pct": g.reason.apply(lambda r: 100 * (r == "cap").mean()),
        "episodes_median": g.episodes.median(),
        "episodes_max": g.episodes.max(),
        "best_episode_median": g.best_episode.median(),
        "best_by_1000_pct": g.best_episode.apply(lambda e: 100 * (e <= 1000).mean()),
    }).round(1)
    return tab.reset_index()


def _mean_curve(d: pd.DataFrame, col: str, min_runs: int = 3) -> pd.DataFrame:
    g = d.groupby("episode")[col]
    c = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": g.size()}).reset_index()
    return c[c.n >= min_runs]


def fig_learning(val: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True)
    for i, algo in enumerate(("dqn", "ppo")):
        for j, cust in enumerate(("agent", "static")):
            ax = axes[i, j]
            _style(ax)
            for cfg, color in CONFIG_COLORS.items():
                d = val[(val.variant == "6_dl_only") & (val.algo == algo) & (val.customer == cust) & (val.config == cfg)]
                c = _mean_curve(d, "ret")
                ax.plot(c.episode, 1e3 * c["mean"], color=color, lw=2, label=cfg)
                ax.fill_between(c.episode, 1e3 * (c["mean"] - c.sd), 1e3 * (c["mean"] + c.sd), color=color, alpha=0.12, lw=0)
            d7 = val[(val.variant == "7_norm_dl") & (val.algo == algo) & (val.customer == cust)]
            best7 = d7.groupby(["seed", "episode"]).ret.max().reset_index()
            c7 = _mean_curve(best7, "ret")
            ax.plot(c7.episode, 1e3 * c7["mean"], color=INK2, lw=1.2, ls="--", label="variant 7 (best config)")
            ax.set_title(f"{algo.upper()} vs {'customer agent' if cust == 'agent' else 'static customer'}",
                         fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(r"validation return ($\times10^{-3}$)", fontsize=8, color=INK2)
            if i == 1:
                ax.set_xlabel("training episode", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_retention.pdf")
    plt.close(fig)


def fig_strategy(val: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    for i, algo in enumerate(("dqn", "ppo")):
        for j, cust in enumerate(("agent", "static")):
            ax = axes[i, j]
            _style(ax)
            d = val[(val.variant == "6_dl_only") & (val.algo == algo) & (val.customer == cust)]
            g = d.groupby("episode")
            shares = g[ACTIONS].mean()
            shares = shares[g.size() >= 6]  # at least 6 of the 15 seed x config runs still training
            ax.stackplot(shares.index, (100 * shares.T).values, colors=ACTION_COLORS, labels=ACTIONS,
                         edgecolor="white", linewidth=0.6)
            ax.set_xlim(250, shares.index.max())
            ax.set_ylim(0, 100)
            ax.set_title(f"{algo.upper()} vs {'customer agent' if cust == 'agent' else 'static customer'}",
                         fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("validation decisions (%)", fontsize=8, color=INK2)
            if i == 1:
                ax.set_xlabel("training episode", fontsize=8, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=6, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "fig_strategy_evolution.pdf")
    plt.close(fig)


def fig_customer() -> pd.DataFrame:
    pat = re.compile(r"Validation \| episode=(\d+) \| mean_return=([+-][\d.]+) \| acceptance=([\d.]+)% \| per_action=(\[.*\])")
    rows = []
    for line in (W3 / "runs" / "logs" / "customer_train_fixed.log").read_text(errors="replace").splitlines():
        m = pat.search(line)
        if m:
            acc = [float(x) for x in ast.literal_eval(m.group(4))]
            rows.append(dict(episode=int(m.group(1)), ret=float(m.group(2)), acceptance=float(m.group(3)) / 100,
                             **{ACTIONS[k]: acc[k] for k in range(5)}))
    d = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 2.9))
    for ax in (a1, a2):
        _style(ax)
        ax.set_xlabel("training episode", fontsize=8, color=INK2)
    a1.plot(d.episode, d.ret, color=SERIES[0], lw=2, marker="o", ms=3)
    b = d.loc[d.ret.idxmax()]
    a1.annotate(f"best {b.ret:.3f}\n(episode {int(b.episode):,})", (b.episode, b.ret), xytext=(10, -28),
                textcoords="offset points", fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=GRAY))
    a1.set_ylabel("validation return", fontsize=8, color=INK2)
    a1.set_title("Customer agent: validation return", fontsize=9, color=INK, loc="left")
    for k, act in enumerate(ACTIONS[:5]):
        a2.plot(d.episode, 100 * d[act], color=SERIES[k], lw=1.6, label=act)
    a2.plot(d.episode, 100 * d.acceptance, color=INK, lw=1.2, ls="--", label="overall")
    a2.set_ylabel("offers accepted (%)", fontsize=8, color=INK2)
    a2.set_title("Acceptance by offer (validation)", fontsize=9, color=INK, loc="left")
    a2.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_customer.pdf")
    plt.close(fig)
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    val, stops = parse_retention()
    val.to_csv(OUT / "validation_curves.csv", index=False)
    stops.to_csv(OUT / "stops.csv", index=False)
    tab = convergence_table(val, stops)
    tab.to_csv(OUT / "convergence.csv", index=False)
    print(tab.to_string(index=False))
    fig_learning(val)
    fig_strategy(val)
    cust = fig_customer()
    cust.to_csv(OUT / "customer_validation.csv", index=False)
    print(cust.tail(3).to_string(index=False))
    # Early vs final strategy (variant 6): first validation vs best checkpoint episode.
    v6 = val[val.variant == "6_dl_only"]
    first = v6[v6.episode == 250].groupby(["algo", "customer"])[ACTIONS].mean()
    bestrows = v6.loc[v6.groupby(["algo", "customer", "seed", "config"]).ret.idxmax()]
    best = bestrows.groupby(["algo", "customer"])[ACTIONS].mean()
    print("\nAction share at episode 250:\n", (100 * first).round(1))
    print("\nAction share at each run's best validation:\n", (100 * best).round(1))
    (100 * first).round(1).to_csv(OUT / "strategy_first.csv")
    (100 * best).round(1).to_csv(OUT / "strategy_best.csv")


if __name__ == "__main__":
    main()
