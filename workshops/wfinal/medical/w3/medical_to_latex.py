"""W3 -> ICU transfer results -> LaTeX tables, learning-curve figure and PDF.

Reads medical/w3/results/<source>/runs.csv (+ curves/) for both sources and writes, in
medical/w3/results/:

    zero_shot.csv              behaviour of each initialisation before any ICU training
    learning_curves.pdf/.png   mean validation return per arm (source 6)
    medical_tables.tex         5 tables (results, paired tests, learning speed,
                               actions, findings)
    medical_report.tex/.pdf    standalone document with all of it

    python medical/w3/medical_to_latex.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent            # medical/w3
MEDICAL_DIR = EXP_DIR.parent
sys.path.insert(0, str(MEDICAL_DIR))
sys.path.insert(0, str(EXP_DIR))
import run_transfer as rt  # noqa: E402
from icu_env import ALERT_ACTIONS  # noqa: E402
from icu_evaluate import agent_policy, metrics, reference_policies, run_policy  # noqa: E402
from icu_state import load_states  # noqa: E402

OUT = EXP_DIR / "results"
SOURCES = {"6_dl_only": "variante 6 (Solo DL)", "7_norm_dl": "variante 7 (Norm + DL)"}
ARM_NAMES = {"T0": "T0 desde cero", "T0_frozen": "T0-frozen (aleatorio, control)",
             "T1_frozen": "T1-frozen (KKBox)", "T1_finetune": "T1-fine-tune (KKBox)"}
REF_NAMES = {"wait": "Esperar siempre", "random": "Aleatoria",
             "xgb_threshold": "Umbral XGBoost (W1)", "saps_threshold": "Umbral SAPS-I"}
SEEDS = (110, 111, 112, 113, 114)
ACTION_SHORT = ["0 Nota", "1 Signos", "2 Labs", "3 Revisión", "4 Resp.\\ rápida", "5 Esperar"]
# validated categorical palette (dataviz reference, slots 1-4 in fixed order)
COLORS = {"T0": "#257de0", "T0_frozen": "#f47230", "T1_frozen": "#00b894", "T1_finetune": "#f2a600"}
TEXT_2 = "#666666"


def load_runs() -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(OUT / s / "runs.csv") for s in SOURCES if (OUT / s / "runs.csv").exists()}


def pm(s: pd.Series, scale: float = 1.0, digits: int = 3) -> str:
    return f"{s.mean() * scale:.{digits}f} $\\pm$ {s.std() * scale:.{digits}f}"


# ---------------------------------------------------------------- zero-shot -----
def zero_shot(states: dict) -> pd.DataFrame:
    """Each initialisation (random vs. KKBox) evaluated on ``stop`` before training."""
    path = OUT / "zero_shot.csv"
    if path.exists():
        return pd.read_csv(path)
    stop = np.flatnonzero(states["split"] == "stop")
    rows = []
    for src in SOURCES:
        rt.SOURCE_GLOB = rt.SOURCES[src]
        source = rt.source_checkpoint()
        for arm in (("T0", "T1_frozen") if src == "6_dl_only" else ("T1_frozen",)):
            for seed in SEEDS:
                torch.manual_seed(seed)
                agent = rt.build_agent(arm, 9 + states["z"].shape[2], source)
                ep = run_policy(agent_policy(agent), states, stop)
                acts = pd.Series(list("".join(ep["actions"]))).astype(int)
                rows.append({"init": "aleatoria" if arm == "T0" else f"KKBox {src}", "seed": seed,
                             **metrics(ep), **{f"a{i}": float((acts == i).mean()) for i in range(6)}})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------- figure ---------
def figure(states: dict) -> None:
    stop = np.flatnonzero(states["split"] == "stop")
    refs = {k: run_policy(p, states, stop)["return"].mean()
            for k, p in reference_policies(states).items() if k in ("wait", "xgb_threshold")}
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for arm, color in COLORS.items():
        curves = pd.concat([pd.read_csv(OUT / "6_dl_only" / "curves" / f"{arm}_s{s}.csv").assign(seed=s)
                            for s in SEEDS])
        # carry the last value forward once a seed stopped, so the mean uses all 5 seeds
        wide = curves.pivot(index="episode", columns="seed", values="val_return").ffill()
        wide = wide.loc[wide.index <= 6000]
        ax.plot(wide.index, wide.mean(axis=1), color=color, lw=2, label=ARM_NAMES[arm])
    for key, label, dy, va in (("wait", "Esperar siempre", -0.006, "top"),
                               ("xgb_threshold", "Umbral XGBoost", 0.005, "bottom")):
        ax.axhline(refs[key], color=TEXT_2, lw=1, ls=(0, (4, 3)))
        ax.text(5950, refs[key] + dy, label, color=TEXT_2, fontsize=8, ha="right", va=va)
    ax.set_xlabel("Episodios de entrenamiento en la UCI")
    ax.set_ylabel("Retorno medio en validación (stop)")
    ax.set_ylim(-0.48, -0.08)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Curvas de aprendizaje (fuente: variante 6, media de 5 semillas)", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"learning_curves.{ext}", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- tables ---------
def table_results(runs: dict, refs: pd.DataFrame) -> str:
    cols = [("mean_return", 1, 3), ("sensitivity", 100, 0), ("false_alarm_rate", 100, 1),
            ("ppv", 100, 0), ("alerts_per_stay", 1, 2)]
    lines = []
    base = runs["6_dl_only"]
    for arm in ("T0", "T0_frozen"):
        d = base[base.arm == arm]
        lines.append(f"{ARM_NAMES[arm]} & -- & " + " & ".join(pm(d[c], s, k) for c, s, k in cols) + r" \\")
    for src, r in runs.items():
        lines.append(r"\midrule")
        for arm in ("T1_frozen", "T1_finetune"):
            d = r[r.arm == arm]
            lines.append(f"{ARM_NAMES[arm]} & {src[0]} & " + " & ".join(pm(d[c], s, k) for c, s, k in cols) + r" \\")
    lines.append(r"\midrule")
    for _, row in refs.iterrows():
        vals = [f"{row[c] * s:.{k}f}" if pd.notna(row[c]) else "--" for c, s, k in cols]
        lines.append(f"{REF_NAMES[row['policy']]} & -- & " + " & ".join(vals) + r" \\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Política de alertas en la UCI, test set C (4\,000 estancias; media $\pm$ desv.\ sobre 5 semillas). "
        r"Fuente: variante de wfinal cuya política PPO se transfiere (6 = Solo DL, 7 = Norm + DL). "
        r"Sens.\ = muertes con revisión médica antes de morir; F.A.\ = sobrevivientes escalados; "
        r"VPP = muertes entre los escalados.}",
        r"\label{tab:icu_results}",
        r"\begin{tabular}{llccccc}", r"\toprule",
        r"Brazo & Fuente & Retorno & Sens.\ (\%) & F.A.\ (\%) & VPP (\%) & Alertas/estancia \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def paired(r: pd.DataFrame, arm: str, base: str, col: str) -> str:
    piv = r.pivot(index="seed", columns="arm", values=col)
    diff = piv[arm] - piv[base]
    p = stats.ttest_rel(piv[arm], piv[base]).pvalue
    txt = f"{diff.mean():+.4f} ({int((diff > 0).sum())}/5, p={p:.2f})"
    return f"\\textbf{{{txt}}}" if p < 0.05 else txt


def table_paired(runs: dict) -> str:
    lines = []
    for src, r in runs.items():
        for arm in ("T0_frozen", "T1_frozen", "T1_finetune"):
            if arm == "T0_frozen" and src != "6_dl_only":
                continue
            src_txt = "--" if arm == "T0_frozen" else src[0]
            vs_frozen = "--" if arm == "T0_frozen" else paired(r, arm, "T0_frozen", "mean_return")
            lines.append(f"{ARM_NAMES[arm]} & {src_txt} & {paired(r, arm, 'T0', 'mean_return')} & {vs_frozen} & "
                         f"{paired(r, arm, 'T0', 'val_at_1000')} \\\\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Comparación pareada por semilla: $\Delta$ de retorno, semillas ganadas y p (t pareado; "
        r"negrita si $p<0.05$). La columna T0-frozen es el control de Nelson: separa el efecto de los pesos "
        r"de KKBox del efecto de congelar una capa.}",
        r"\label{tab:icu_paired}",
        r"\begin{tabular}{llccc}", r"\toprule",
        r"Brazo & Fuente & vs.\ T0 (test) & vs.\ T0-frozen (test) & vs.\ T0 (validación a 1\,000 ep.) \\",
        r"\midrule", *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def table_speed(runs: dict) -> str:
    lines = []
    for src, r in runs.items():
        for arm in ("T0", "T0_frozen", "T1_frozen", "T1_finetune"):
            if arm.startswith("T0") and src != "6_dl_only":
                continue
            curves = pd.concat([pd.read_csv(OUT / src / "curves" / f"{arm}_s{s}.csv") for s in SEEDS])
            by_ep = curves.groupby("episode")["val_return"].mean()
            early = " & ".join(f"{by_ep.get(e, np.nan):.3f}" for e in (250, 500, 1000, 2000))
            d = r[r.arm == arm]
            lines.append(f"{ARM_NAMES[arm]} & {'--' if arm.startswith('T0') else src[0]} & {early} & "
                         f"{d['best_episode'].mean():.0f} & {d['best_val_return'].mean():.3f} \\\\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Velocidad de aprendizaje: retorno medio en validación (\code{stop}) tras 250--2\,000 "
        r"episodios, episodio del mejor checkpoint y mejor retorno de validación (media de 5 semillas).}",
        r"\label{tab:icu_speed}",
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r"Brazo & Fuente & 250 ep. & 500 ep. & 1\,000 ep. & 2\,000 ep. & Ep.\ del mejor & Mejor val. \\",
        r"\midrule", *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def table_actions(runs: dict, zs: pd.DataFrame) -> str:
    lines = [r"\multicolumn{7}{l}{\emph{Antes de entrenar en la UCI (zero-shot, validación)}} \\"]
    for init, d in zs.groupby("init", sort=False):
        lines.append(f"Inicialización {init.replace('_', ' ')} & " + " & ".join(
            f"{d[f'a{i}'].mean() * 100:.0f}" for i in range(6)) + r" \\")
    lines += [r"\midrule", r"\multicolumn{7}{l}{\emph{Después de entrenar (test; fuente 6)}} \\"]
    r = runs["6_dl_only"]
    for arm in ("T0", "T0_frozen", "T1_frozen", "T1_finetune"):
        d = r[r.arm == arm]
        lines.append(f"{ARM_NAMES[arm]} & " + " & ".join(
            f"{d[f'share_a{i}'].mean() * 100:.1f}" for i in range(6)) + r" \\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Reparto de acciones (\% de decisiones). Arriba: la red recién inicializada, aleatoria o con "
        r"los pesos de KKBox (capa de entrada nueva). Abajo: tras entrenar. Las 6 acciones están en el mismo "
        r"orden que en KKBox: 0 Contenido $\to$ Nota, 1 Reactivar $\to$ Signos, 2 Tendencia $\to$ Labs, "
        r"3 Completar $\to$ Revisión, 4 Intensificar $\to$ Respuesta rápida, 5 Nada $\to$ Esperar.}",
        r"\label{tab:icu_actions}",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        " & " + " & ".join(ACTION_SHORT) + r" \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


FINDINGS = r"""\begin{table}[ht]
\centering
\small
\caption{Hallazgos principales de la transferencia del agente de retención (W3) a la UCI.}
\label{tab:icu_findings}
\begin{tabular}{p{0.36\linewidth}p{0.56\linewidth}}
\toprule
Hallazgo & Evidencia \\
\midrule
El diseño de W3 transfiere: los agentes aprenden una política de alertas útil &
Todos los brazos superan a ``esperar siempre'' ($-0.146$) y a SAPS-I ($-0.141$): retorno $\approx -0.11$ a $-0.13$, VPP 45--60\%. \\
Los agentes no alcanzan la regla de umbral sobre el XGBoost &
Umbral XGBoost $-0.098$; mejor brazo $-0.115$. Los agentes son más conservadores (sens.\ 15--37\% frente a 64\%, F.A.\ 2--7\% frente a 20\%). \\
Los pesos de KKBox no transfieren conocimiento &
T1-frozen frente a T0 y frente a T0-frozen: $|\Delta| \le 0.004$, $p>0.3$, con las dos fuentes. Mismo resultado que el GRU de W2 en W6. \\
El fine-tune es peor que entrenar desde cero &
Fuente 7: $-0.016$ frente a T0 (0/5, $p=0.02$) y $-0.019$ frente a T0-frozen ($p=0.007$); con fuente 6, $-0.011$ ($p=0.17$). Converge a casi no alertar. \\
Transferencia negativa al inicio: la política de KKBox llega con sus hábitos &
Sin entrenar, la red de KKBox (fuente 6) elige ``Labs'' (= Tendencia) el 59\% de las veces y casi nunca espera (5\%), igual que en KKBox elegía Tendencia; a los 250 episodios va en $-0.45$ frente a $-0.17$ de T0 y tarda $\sim$750 episodios en desaprenderlo. \\
La fuente 7 arranca mejor, pero la ventaja desaparece &
Zero-shot: $-0.50$ (fuente 7) frente a $-0.63$ (red aleatoria) y $-0.73$ (fuente 6); a los 250 episodios ya está por debajo de T0 ($-0.33$ frente a $-0.17$). \\
No hay ganancia de velocidad &
A 1\,000 episodios todos los brazos están en $-0.14 \pm 0.005$; el mejor checkpoint llega a los 4\,600--5\,700 episodios en todos. \\
\bottomrule
\end{tabular}
\end{table}
"""


REPORT = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{float}
\usepackage[margin=2cm]{geometry}
\newcommand{\code}[1]{\texttt{#1}}
\renewcommand{\tablename}{Tabla}
\renewcommand{\figurename}{Figura}
\title{Transferencia del agente de retención (W3) a la UCI}
\date{}
\begin{document}
\maketitle
\input{medical_tables.tex}
\begin{figure}[H]
\centering
\includegraphics[width=0.72\textwidth]{learning_curves.pdf}
\caption{Retorno medio de validación por brazo (fuente 6; tras parar, cada semilla conserva su último valor).
Las líneas grises son las políticas de referencia en el mismo split.}
\label{fig:icu_curves}
\end{figure}
\end{document}
"""


def main() -> None:
    states = load_states()
    runs = load_runs()
    refs = pd.read_csv(OUT / "6_dl_only" / "references.csv")
    zs = zero_shot(states)
    figure(states)
    tex = "% Generated by medical/medical_to_latex.py -- the findings table is written by hand in the script.\n\n"
    tex += "\n\n".join([table_results(runs, refs), table_paired(runs), table_speed(runs),
                        table_actions(runs, zs), FINDINGS])
    (OUT / "medical_tables.tex").write_text(tex)
    (OUT / "medical_report.tex").write_text(REPORT)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "medical_report.tex"], cwd=OUT,
                       stdout=subprocess.DEVNULL, check=False)
    for ext in ("aux", "log"):
        (OUT / f"medical_report.{ext}").unlink(missing_ok=True)
    print(OUT / "medical_report.pdf")


if __name__ == "__main__":
    main()
