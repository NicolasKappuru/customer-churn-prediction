"""ICU multi-agent results -> comparison CSVs, figures and LaTeX tables.

Reads medical/multiagent/results/ and writes everything to medical/multiagent/comparativas/:

    clinician_summary.csv / clinician_paired.csv     stage 1 (clinician agent)
    alert_summary.csv / alert_paired.csv             stage 2 (alert agent), both clinicians
    alert_actions.csv                                action share of the alert agents
    single_vs_multi.csv                              W3 alone (static clinician) vs. full system
    clinician_noflag.csv / clinician_noflag_paired.csv  ablation: clinician without the
                                                     "justified" indicator (results_noflag/)
    clinician_curves.pdf, alert_curves.pdf           learning curves (mean of 5 seeds)
    multiagent_tables.tex                            tables (+ findings_multiagent.tex, by hand)

    python medical/multiagent/multiagent_to_latex.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
RES = EXP_DIR / "results"
RES_NOFLAG = EXP_DIR / "results_noflag"
OUT = EXP_DIR / "comparativas"
W3_RES = EXP_DIR.parent / "w3" / "results" / "6_dl_only"
ARMS = ("T0", "T0_frozen", "T1_frozen", "T1_finetune")
ARM_NAMES = {"T0": "T0 desde cero", "T0_frozen": "T0-frozen (control)",
             "T1_frozen": "T1-frozen (KKBox)", "T1_finetune": "T1-fine-tune (KKBox)"}
REF_NAMES = {"wait": "Esperar siempre", "random": "Aleatoria",
             "xgb_threshold": "Umbral XGBoost (W1)", "saps_threshold": "Umbral SAPS-I"}
CLIN_NAMES = {"agent": "clínico agente", "static": "clínico static"}
ACTION_SHORT = ["0 Nota", "1 Signos", "2 Labs", "3 Revisión", "4 Resp.\\ rápida", "5 Esperar"]
SEEDS = (110, 111, 112, 113, 114)
COLORS = {"T0": "#257de0", "T0_frozen": "#f47230", "T1_frozen": "#00b894", "T1_finetune": "#f2a600"}
TEXT_2 = "#666666"


def pm(s: pd.Series, scale: float = 1.0, digits: int = 3) -> str:
    return f"{s.mean() * scale:.{digits}f} $\\pm$ {s.std() * scale:.{digits}f}"


def paired_row(df: pd.DataFrame, arm: str, base: str, col: str) -> dict:
    piv = df.pivot(index="seed", columns="arm", values=col).dropna()
    diff = piv[arm] - piv[base]
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    # Sign test (two-sided, ties dropped): with 5 seeds its smallest p is 0.0625, so it is the
    # honest companion of the t-test, whose p collapses when arms differ only by init noise.
    p_sign = float(stats.binomtest(wins, wins + losses).pvalue) if wins + losses else float("nan")
    p_t = float(stats.ttest_rel(piv[arm], piv[base]).pvalue) if diff.abs().sum() > 0 else float("nan")
    return {"arm": arm, "vs": base, "metric": col, "delta": float(diff.mean()),
            "wins": wins, "n": len(diff), "p": p_t, "p_sign": p_sign}


def fmt_p(p: float) -> str:
    return "--" if np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def fmt_paired(r: dict) -> str:
    txt = f"{r['delta']:+.4f} ({r['wins']}/{r['n']}, p={fmt_p(r['p'])})"
    return f"\\textbf{{{txt}}}" if r["p"] < 0.05 else txt


PAIRED_NOTE = (r" p del t pareado sobre 5 semillas (negrita si $p<0.05$); con 5 semillas un 5/5 en el test de "
               r"signos da como mucho $p=0.0625$ (bilateral), así que los p del t muy pequeños reflejan sobre todo "
               r"la poca varianza entre semillas (en T1 solo cambia la inicialización de la capa nueva), no un "
               r"efecto mayor. T1-fine-tune está congelado al inicio (warm-up) y coincide con T1-frozen en las "
               r"primeras validaciones: sus filas a 1\,000 ep.\ no son evidencia independiente.")


def table(caption: str, label: str, spec: str, header: str, lines: list[str], size: str = "scriptsize",
          fit: bool = False) -> str:
    """``fit``: scale the tabular to the text width (needs graphicx)."""
    body = [f"\\begin{{tabular}}{{{spec}}}", r"\toprule", header, r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]
    if fit:
        body = [r"\resizebox{\textwidth}{!}{%", *body, "}"]
    return "\n".join([r"\begin{table}[ht]", r"\centering", f"\\{size}", f"\\caption{{{caption}}}",
                      f"\\label{{{label}}}", *body, r"\end{table}"])


def curves_figure(prefix: str, metric: str, ylabel: str, title: str, name: str, xmax: int, res: Path = RES) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for arm, color in COLORS.items():
        files = [res / "curves" / f"{prefix}{arm}_s{s}.csv" for s in SEEDS]
        files = [f for f in files if f.exists()]
        if not files:
            continue
        wide = pd.concat([pd.read_csv(f).assign(seed=i) for i, f in enumerate(files)]).pivot(
            index="episode", columns="seed", values=metric).ffill()
        wide = wide.loc[wide.index <= xmax]
        ax.plot(wide.index, wide.mean(axis=1), color=color, lw=2, label=ARM_NAMES[arm])
    ax.set_xlabel("Episodios de entrenamiento en la UCI")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


# ============================================================ clinician (stage 1) ====
def clinician_section() -> list[str]:
    runs = pd.read_csv(RES / "clinician_runs.csv")
    cols = ["zero_shot_utility", "zero_shot_agreement", "val_at_1000", "val_at_3000", "best_val_utility",
            "best_episode", "test_agreement", "test_attend_if_justified", "test_attend_if_unjustified"]
    summ = runs.groupby("arm")[cols].agg(["mean", "std"]).reindex([a for a in ARMS if a in set(runs.arm)])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.to_csv(OUT / "clinician_summary.csv")
    pairs = [paired_row(runs, arm, base, col) for base in ("T0", "T0_frozen") for arm in ARMS[1:]
             if arm != base and {arm, base} <= set(runs.arm)
             for col in ("zero_shot_utility", "val_at_1000", "best_val_utility")]
    pd.DataFrame(pairs).to_csv(OUT / "clinician_paired.csv", index=False)

    lines = []
    for arm in ARMS:
        d = runs[runs.arm == arm]
        if d.empty:
            continue
        lines.append(f"{ARM_NAMES[arm]} & {pm(d.zero_shot_utility)} & {pm(d.zero_shot_agreement, 100, 0)} & "
                     f"{pm(d.val_at_1000)} & {pm(d.best_val_utility)} & {d.best_episode.mean():.0f} & "
                     f"{pm(d.test_agreement, 100, 1)} & {pm(d.test_attend_if_justified, 100, 0)} / "
                     f"{pm(d.test_attend_if_unjustified, 100, 0)} \\\\")
    t1 = table(r"Agente clínico (wfinal \emph{customer agent} $\to$ UCI). Utilidad esperada por decisión en "
               r"validación; zero-shot = antes de entrenar; acuerdo = \% de decisiones que coinciden con la regla "
               r"``alerta justificada''; atención = probabilidad de atender alertas justificadas / injustificadas "
               r"(test). Media $\pm$ desv.\ sobre 5 semillas.", "tab:ma_clinician", "lccccccc",
               r"Brazo & Zero-shot & Acuerdo z.-s.\ (\%) & 1\,000 ep. & Mejor val. & Ep.\ mejor & "
               r"Acuerdo test (\%) & Atención J / no J (\%) \\", lines, fit=True)
    plines = []
    for r in pairs:
        if r["metric"] == "zero_shot_utility":
            row = [x for x in pairs if x["arm"] == r["arm"] and x["vs"] == r["vs"]]
            get = {x["metric"]: fmt_paired(x) for x in row}
            plines.append(f"{ARM_NAMES[r['arm']]} & {ARM_NAMES[r['vs']]} & {get['zero_shot_utility']} & "
                          f"{get['val_at_1000']} & {get['best_val_utility']} \\\\")
    t2 = table(r"Agente clínico: comparación pareada por semilla ($\Delta$ de utilidad, semillas ganadas, p)."
               + PAIRED_NOTE, "tab:ma_clinician_paired", "llccc",
               r"Brazo & frente a & Zero-shot & 1\,000 ep. & Mejor val. \\", plines, fit=True)
    curves_figure("clinician_", "val_utility", "Utilidad esperada (validación)",
                  "Agente clínico: curvas de aprendizaje (media de 5 semillas)", "clinician_curves", 30_000)
    return [t1, t2]


# ============================================================ alert (stage 2/3) =====
def alert_section() -> list[str]:
    runs = pd.read_csv(RES / "alert_runs.csv")
    refs = pd.read_csv(RES / "references.csv")
    cols = ["mean_return", "sensitivity", "false_alarm_rate", "ppv", "alerts_per_stay", "attend_rate"]
    summ = runs.groupby(["clinician", "arm"])[cols + ["val_at_1000", "best_episode"]].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.to_csv(OUT / "alert_summary.csv")
    agent_runs = runs[runs.clinician == "agent"]
    pairs = [paired_row(agent_runs, arm, base, col) for base in ("T0", "T0_frozen") for arm in ARMS[1:]
             if arm != base and {arm, base} <= set(agent_runs.arm) for col in ("mean_return", "val_at_1000")]
    pd.DataFrame(pairs).to_csv(OUT / "alert_paired.csv", index=False)
    share = agent_runs.groupby("arm")[[f"share_a{a}" for a in range(6)]].mean()
    share.to_csv(OUT / "alert_actions.csv")

    fmt = [("mean_return", 1, 3), ("sensitivity", 100, 0), ("false_alarm_rate", 100, 1), ("ppv", 100, 0),
           ("alerts_per_stay", 1, 2), ("attend_rate", 100, 0)]
    lines = []
    for mode in ("agent", "static"):
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Evaluado con el {CLIN_NAMES[mode]}}}}} \\\\")
        for arm in ARMS:
            d = runs[(runs.clinician == mode) & (runs.arm == arm)]
            if not d.empty:
                lines.append(f"{ARM_NAMES[arm]} & " + " & ".join(pm(d[c], s, k) for c, s, k in fmt) + r" \\")
        for _, r in refs[refs.clinician == mode].iterrows():
            lines.append(f"{REF_NAMES[r['policy']]} & " + " & ".join(
                f"{r[c] * s:.{k}f}" if pd.notna(r[c]) else "--" for c, s, k in fmt) + r" \\")
        lines.append(r"\midrule")
    lines.pop()
    t1 = table(r"Agente de alertas entrenado contra el agente clínico (test set C, 4\,000 estancias; media $\pm$ "
               r"desv.\ sobre 5 semillas). Arriba con el clínico agente (el sistema completo), abajo con el clínico "
               r"static. Atención = \% de alertas atendidas.", "tab:ma_alert", "lcccccc",
               r"Brazo & Retorno & Sens.\ (\%) & F.A.\ (\%) & VPP (\%) & Alertas/estancia & Atención (\%) \\", lines)
    plines = []
    for arm in ARMS[1:]:
        for base in ("T0", "T0_frozen"):
            row = {x["metric"]: fmt_paired(x) for x in pairs if x["arm"] == arm and x["vs"] == base}
            if row:
                plines.append(f"{ARM_NAMES[arm]} & {ARM_NAMES[base]} & {row['mean_return']} & {row['val_at_1000']} \\\\")
    t2 = table(r"Agente de alertas (clínico agente): comparación pareada por semilla." + PAIRED_NOTE, "tab:ma_alert_paired",
               "llcc", r"Brazo & frente a & Retorno test & Validación a 1\,000 ep. \\", plines, fit=True)
    alines = [f"{ARM_NAMES[arm]} & " + " & ".join(f"{share.loc[arm, f'share_a{a}'] * 100:.1f}" for a in range(6))
              + r" \\" for arm in ARMS if arm in share.index]
    t3 = table(r"Reparto de acciones del agente de alertas en el sistema completo (\% de decisiones, test).",
               "tab:ma_actions", "lrrrrrr", " & " + " & ".join(ACTION_SHORT) + r" \\", alines)

    # W3 alone (static clinician, medical/w3) vs. full system (clinician agent)
    rows, slines = [], []
    w3 = pd.read_csv(W3_RES / "runs.csv") if (W3_RES / "runs.csv").exists() else None
    for arm in ARMS:
        ma = agent_runs[agent_runs.arm == arm]
        if ma.empty or w3 is None:
            continue
        single = w3[w3.arm == arm]
        rows.append({"arm": arm, "w3_return": single.mean_return.mean(), "w3_sensitivity": single.sensitivity.mean(),
                     "w3_false_alarm": single.false_alarm_rate.mean(), "ma_return": ma.mean_return.mean(),
                     "ma_sensitivity": ma.sensitivity.mean(), "ma_false_alarm": ma.false_alarm_rate.mean(),
                     "ma_attend_rate": ma.attend_rate.mean()})
        r = rows[-1]
        slines.append(f"{ARM_NAMES[arm]} & {r['w3_return']:.3f} & {r['w3_sensitivity'] * 100:.0f} & "
                      f"{r['w3_false_alarm'] * 100:.1f} & {r['ma_return']:.3f} & {r['ma_sensitivity'] * 100:.0f} & "
                      f"{r['ma_false_alarm'] * 100:.1f} & {r['ma_attend_rate'] * 100:.0f} \\\\")
    pd.DataFrame(rows).to_csv(OUT / "single_vs_multi.csv", index=False)
    t4 = table(r"W3 solo (agente de alertas con médico static, sección anterior) frente al sistema multiagente "
               r"completo (agente de alertas + agente clínico). Test, media de 5 semillas.", "tab:ma_single_vs_multi",
               "lccc|cccc", r"& \multicolumn{3}{c|}{W3 solo} & \multicolumn{4}{c}{Multiagente} \\ "
               r"Brazo & Retorno & Sens.\ & F.A.\ & Retorno & Sens.\ & F.A.\ & Atención \\", slines)
    curves_figure("", "val_return", "Retorno medio (validación)",
                  "Agente de alertas contra el agente clínico (media de 5 semillas)", "alert_curves", 8000)
    return [t1, t2, t3, t4]


# ============================================================ ablation: no flag ======
def noflag_section() -> list[str]:
    """Clinician with vs. without the "justified" indicator in its observation."""
    full = pd.read_csv(RES / "clinician_runs.csv")
    nof = pd.read_csv(RES_NOFLAG / "clinician_runs.csv")
    cols = ["zero_shot_utility", "val_at_1000", "val_at_3000", "best_val_utility", "test_agreement"]
    both = pd.concat([full.assign(obs="con indicador"), nof.assign(obs="sin indicador")])
    both.groupby(["obs", "arm"])[cols].agg(["mean", "std"]).to_csv(OUT / "clinician_noflag.csv")
    pairs = [{**paired_row(nof, arm, base, col), "obs": "sin indicador"}
             for base in ("T0", "T0_frozen") for arm in ("T1_frozen", "T1_finetune")
             if {arm, base} <= set(nof.arm) for col in ("zero_shot_utility", "val_at_1000", "best_val_utility")]
    pd.DataFrame(pairs).to_csv(OUT / "clinician_noflag_paired.csv", index=False)

    lines = []
    for obs, d0 in (("con indicador", full), ("sin indicador", nof)):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{Observación {obs}}}}} \\\\")
        for arm in ARMS:
            d = d0[d0.arm == arm]
            if not d.empty:
                lines.append(f"{ARM_NAMES[arm]} & {pm(d.zero_shot_utility)} & {pm(d.val_at_1000)} & "
                             f"{pm(d.val_at_3000)} & {pm(d.best_val_utility)} & {pm(d.test_agreement, 100, 1)} \\\\")
        lines.append(r"\midrule")
    lines.pop()
    t1 = table(r"Ablación del agente clínico: el indicador ``alerta justificada'' (posición de \emph{is\_favorable} "
               r"en KKBox) se pone a cero, de modo que el clínico debe inferirlo de los valores del paciente. "
               r"Utilidad esperada en validación; media $\pm$ desv.\ sobre 5 semillas.", "tab:ma_noflag", "lccccc",
               r"Brazo & Zero-shot & 1\,000 ep. & 3\,000 ep. & Mejor val. & Acuerdo test (\%) \\", lines, fit=True)
    plines = []
    for arm in ("T1_frozen", "T1_finetune"):
        for base in ("T0", "T0_frozen"):
            row = {x["metric"]: fmt_paired(x) for x in pairs if x["arm"] == arm and x["vs"] == base}
            if row:
                plines.append(f"{ARM_NAMES[arm]} & {ARM_NAMES[base]} & {row['zero_shot_utility']} & "
                              f"{row['val_at_1000']} & {row['best_val_utility']} \\\\")
    t2 = table(r"Ablación sin indicador: comparación pareada por semilla." + PAIRED_NOTE, "tab:ma_noflag_paired",
               "llccc", r"Brazo & frente a & Zero-shot & 1\,000 ep. & Mejor val. \\", plines, fit=True)
    curves_figure("clinician_", "val_utility", "Utilidad esperada (validación)",
                  "Agente clínico sin el indicador \"justificada\" (media de 5 semillas)", "clinician_noflag_curves",
                  30_000, res=RES_NOFLAG)
    return [t1, t2]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    if (RES / "clinician_runs.csv").exists():
        parts += clinician_section()
    if (RES / "alert_runs.csv").exists():
        parts += alert_section()
    if (RES_NOFLAG / "clinician_runs.csv").exists():
        parts += noflag_section()
    (OUT / "multiagent_tables.tex").write_text(
        "% Generated by medical/multiagent/multiagent_to_latex.py\n\n" + "\n\n".join(parts) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
