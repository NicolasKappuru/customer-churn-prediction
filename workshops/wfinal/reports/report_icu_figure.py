"""English learning-curve figure of the ICU multi-agent transfer for the final report.

Three panels (mean of seeds 110-114): clinician agent with the "justified" indicator,
clinician agent without it (WFINAL_CLIN_NOFLAG ablation), and alert agent against the
selected clinician. Writes docs/final/figures/fig_icu_curves.pdf.

    python reports/report_icu_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

W3 = Path(__file__).resolve().parents[1]
HERE = W3 / "medical" / "multiagent"
FIG = W3.parents[1] / "docs" / "final" / "figures"
SEEDS = (110, 111, 112, 113, 114)
ARMS = {"T0": ("from scratch", "#257de0"), "T0_frozen": ("frozen random (control)", "#9c9c9c"),
        "T1_frozen": ("KKBox, frozen", "#00b894"), "T1_finetune": ("KKBox, fine-tuned", "#f47230")}
INK, INK2 = "#191919", "#666666"


def mean_curve(res: Path, prefix: str, arm: str, metric: str) -> pd.Series:
    frames = [pd.read_csv(res / "curves" / f"{prefix}{arm}_s{s}.csv").set_index("episode")[metric] for s in SEEDS
              if (res / "curves" / f"{prefix}{arm}_s{s}.csv").exists()]
    d = pd.concat(frames, axis=1)
    return d[d.notna().sum(axis=1) >= 3].mean(axis=1)


def main() -> None:
    panels = ((HERE / "results", "clinician_", "val_utility", "Clinician agent", "expected utility (validation)"),
              (HERE / "results_noflag", "clinician_", "val_utility", "Clinician agent, indicator removed",
               "expected utility (validation)"),
              (HERE / "results", "", "val_return", "Alert agent (vs clinician agent)", "return (validation)"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (res, prefix, metric, title, ylab) in zip(axes, panels):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7.5)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        for arm, (label, color) in ARMS.items():
            c = mean_curve(res, prefix, arm, metric)
            ax.plot(c.index, c.values, color=color, lw=1.8, label=label)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("training episodes in the ICU", fontsize=8, color=INK2)
        ax.set_ylabel(ylab, fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_icu_curves.pdf")
    plt.close(fig)
    print(FIG / "fig_icu_curves.pdf")


if __name__ == "__main__":
    main()
