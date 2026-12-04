"""Ablation results (evaluations/results/ablation/runs.csv) -> LaTeX tables.

Writes evaluations/results/ablation/ablation_tables.tex with:
    1. mean episode return (mean +- std over seeds) per variant x algo x customer
    2. paired comparison vs 1_baseline (same seed): delta %, seeds won, p (paired t)
       plus the permutation test (% decisions changed when DL features are shuffled)
    3. action share (% of decisions) per variant x algo x customer, mean over seeds
    4. action availability (valid-action mask) vs. choice when available, per algo x customer
Needs \\usepackage{booktabs} (and multirow) in the report.

    python reports/ablation_to_latex.py
"""
import ast
import json
from pathlib import Path

import pandas as pd
from scipy import stats

ABL = Path(__file__).resolve().parents[1] / "evaluations" / "results" / "ablation"
COLS = [("dqn", "agent"), ("dqn", "static"), ("ppo", "agent"), ("ppo", "static")]
NAMES = {
    "1_baseline": "1 Baseline (raw)",
    "2_baseline_norm": "2 Norm",
    "3_baseline_traj": "3 Raw + W2 traj.",
    "4_baseline_vae": "4 Raw + W4 $z$",
    "5_baseline_dl": "5 Raw + W2 + W4",
    "6_dl_only": "6 Solo DL",
    "7_norm_dl": "7 Norm + W2 + W4",
}
# KKBox actions in index order (environment/constants.py ACTION_DEFINITIONS)
ACTIONS = ["Send content re-engagement", "Reactivate dormant listener", "Trend recovery push",
           "Completion booster", "Listening intensifier", "Do nothing"]
ACTION_SHORT = ["0 Contenido", "1 Reactivar", "2 Tendencia", "3 Completar", "4 Intensificar", "5 Nada"]
REF_NAMES = {"heuristic": "Heurística", "random": "Aleatoria"}
HEADER = r" & DQN agent & DQN static & PPO agent & PPO static \\"


def fmt_pm(s: pd.Series) -> str:
    return f"{s.mean() * 1e3:.2f}" + (f" $\\pm$ {s.std() * 1e3:.2f}" if len(s) > 1 else "")


def table_return(r: pd.DataFrame) -> str:
    agents = r[r.variant != "reference"]
    means = agents.groupby(["variant", "policy", "customer"]).mean_episode_return.mean()
    best = {c: means.xs(c, level=["policy", "customer"]).idxmax() for c in COLS}
    rows = []
    for v in [v for v in NAMES if v in set(agents.variant)]:
        cells = []
        for p, c in COLS:
            s = agents[(agents.variant == v) & (agents.policy == p) & (agents.customer == c)].mean_episode_return
            txt = fmt_pm(s)
            cells.append(f"\\textbf{{{txt}}}" if best[(p, c)] == v else txt)
        rows.append(f"{NAMES[v]} & " + " & ".join(cells) + r" \\")
    ref = r[r.variant == "reference"]
    rows.append(r"\midrule")
    for pol, name in REF_NAMES.items():
        vals = {c: ref[(ref.policy == pol) & (ref.customer == c)].mean_episode_return for c in ("agent", "static")}
        cells = [f"{vals[c].mean() * 1e3:.2f}" if len(vals[c]) else "--" for _, c in COLS]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\caption{Retorno medio por episodio ($\times 10^{-3}$, media $\pm$ desv.\ sobre 5 semillas). "
        r"En negrita el mejor por columna.}",
        r"\label{tab:ablation_return}",
        r"\begin{tabular}{lcccc}", r"\toprule", HEADER, r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def table_paired(r: pd.DataFrame) -> str:
    agents = r[r.variant != "reference"].copy()
    agents["seed"] = agents.run_tag.str.extract(r"s(\d+)$")[0]
    rows = []
    for v in [v for v in NAMES if v in set(agents.variant) and v != "1_baseline"]:
        cells_d, cells_perm = [], []
        for p, c in COLS:
            d = agents[(agents.policy == p) & (agents.customer == c)]
            piv = d.pivot(index="seed", columns="variant", values="mean_episode_return")[["1_baseline", v]].dropna()
            diff = piv[v] - piv["1_baseline"]
            pv = stats.ttest_rel(piv[v], piv["1_baseline"]).pvalue
            txt = f"{diff.mean() / piv['1_baseline'].mean() * 100:+.1f}\\% ({int((diff > 0).sum())}/{len(diff)}, p={pv:.2f})"
            cells_d.append(f"\\textbf{{{txt}}}" if pv < 0.05 else txt)
            dv = d[d.variant == v]
            perm = dv[["perm_trajectory_decisions_changed", "perm_latent_decisions_changed"]].mean()
            perm = perm.dropna()
            cells_perm.append(" / ".join(f"{x * 100:.0f}\\%" for x in perm) if len(perm) else "--")
        rows.append(f"{NAMES[v]} & " + " & ".join(cells_d) + r" \\")
        rows.append(r"\quad {\footnotesize perm.\ (traj / $z$)} & " + " & ".join(
            f"{{\\footnotesize {x}}}" for x in cells_perm) + r" \\")
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Diferencia de retorno frente al baseline, pareada por semilla: $\Delta$\%, semillas ganadas "
        r"y p (t pareado; negrita si $p<0.05$). Debajo, test de permutación: \% de decisiones que cambian al "
        r"barajar las features de trayectoria (W2) / latente (W4) entre clientes.}",
        r"\label{tab:ablation_paired}",
        r"\begin{tabular}{lcccc}", r"\toprule", HEADER, r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def _agent_runs():
    """(variant, algo, customer, json path) of every agent run."""
    for path in sorted(ABL.glob("*/*_s1[0-9][0-9].json")):
        if path.parent.name in NAMES:
            algo, customer, _ = path.stem.split("_")
            yield path.parent.name, algo, customer, path


def table_action_share() -> str:
    rows = []
    for v, algo, customer, path in _agent_runs():
        share = json.loads(path.read_text()).get("action_share", {})
        rows.append({"variant": v, "algo": algo, "customer": customer, **{a: share.get(a, 0.0) for a in ACTIONS}})
    df = pd.DataFrame(rows).groupby(["variant", "algo", "customer"])[ACTIONS].mean()
    lines = []
    for v in [v for v in NAMES if v in df.index.get_level_values(0)]:
        for i, (p, c) in enumerate(COLS):
            if (v, p, c) not in df.index:
                continue
            r = df.loc[(v, p, c)]
            top = r.idxmax()
            cells = [(f"\\textbf{{{r[a] * 100:.0f}}}" if a == top else f"{r[a] * 100:.0f}") for a in ACTIONS]
            label = NAMES[v] if i == 0 else ""
            lines.append(f"{label} & {p.upper()} {c} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\scriptsize",
        r"\caption{Reparto de acciones del agente de retención en test (\% de decisiones, media de 5 semillas). "
        r"En negrita la acción más usada.}",
        r"\label{tab:ablation_actions}",
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r"Variante & Agente & " + " & ".join(ACTION_SHORT) + r" \\", r"\midrule",
        *lines, r"\end{tabular}", r"\end{table}",
    ])


def table_action_availability() -> str:
    """How often each action is allowed by the mask and how often it is chosen when allowed."""
    stats_rows = {}
    for _, algo, customer, path in _agent_runs():
        ep = pd.read_csv(path.with_name(path.stem + "_episodes.csv"), usecols=["action", "valid_actions"])
        valid = ep["valid_actions"].map(ast.literal_eval)
        acc = stats_rows.setdefault((algo, customer), {"n": 0, "valid": [0] * 6, "chosen": [0] * 6, "nvalid": 0})
        acc["n"] += len(ep)
        acc["nvalid"] += int(valid.map(len).sum())
        for a in range(6):
            is_valid = valid.map(lambda x, a=a: a in x)
            acc["valid"][a] += int(is_valid.sum())
            acc["chosen"][a] += int(((ep["action"] == a) & is_valid).sum())
    lines = []
    for a in range(6):
        cells = []
        for key in COLS:
            acc = stats_rows.get(key)
            if acc is None:
                cells.append("--")
                continue
            avail = acc["valid"][a] / acc["n"]
            chosen = acc["chosen"][a] / acc["valid"][a] if acc["valid"][a] else float("nan")
            cells.append(f"{avail * 100:.0f} / {chosen * 100:.0f}")
        lines.append(f"{ACTION_SHORT[a]} & " + " & ".join(cells) + r" \\")
    mean_valid = " & ".join(f"{stats_rows[k]['nvalid'] / stats_rows[k]['n']:.1f}" if k in stats_rows else "--" for k in COLS)
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\caption{Disponibilidad de cada acción (máscara de acciones válidas) frente a su uso, en test, "
        r"sobre las 7 variantes y 5 semillas: \% de turnos en que la acción está permitida / \% de esos turnos "
        r"en que el agente la elige. Última fila: acciones válidas por turno.}",
        r"\label{tab:ablation_availability}",
        r"\begin{tabular}{lcccc}", r"\toprule", HEADER, r"\midrule",
        *lines, r"\midrule", r"Acciones válidas por turno & " + mean_valid + r" \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def main() -> None:
    r = pd.read_csv(ABL / "runs.csv")
    out = ABL / "ablation_tables.tex"
    out.write_text("% Generated by reports/ablation_to_latex.py -- do not edit by hand.\n\n"
                   + table_return(r) + "\n\n" + table_paired(r) + "\n\n"
                   + table_action_share() + "\n\n" + table_action_availability() + "\n")
    print(out)


if __name__ == "__main__":
    main()
