"""Observation-variant ablation of the retention agents (unattended, resumable).

Every run = train (train/retention_train_<algo>.py) + evaluate on the held-out
test pools (evaluations/ablation_evaluate.py), with the observation variant set
through WFINAL_RAW / WFINAL_DEEP and the seed in WFINAL_TAG_SUFFIX, so every
run has its own checkpoint and CSVs. A run whose result JSON exists is skipped,
so the script can be stopped and relaunched at any time.

Variants (all include p_churn, the judge's signal):
    1_baseline        48 raw features                       (project baseline)
    2_baseline_norm   48 features with the W4 preprocessing  (is it just normalisation?)
    3_baseline_traj   raw + W2 trajectory                    (contribution of W2 alone)
    4_baseline_vae    raw + W4 VAE mu                        (contribution of W4 alone)
    5_baseline_dl     raw + trajectory + mu                  (do they add up?)
    6_dl_only         trajectory + mu, no raw features       (does the VAE replace the raw view?)

Results: evaluations/results/ablation/
    <variant>/<algo>_<customer>_s<seed>.json (+ _episodes.csv)   one run
    reference/<policy>_<customer>.json                           heuristic / random
    runs.csv      one row per run
    summary.csv   mean and std over seeds per variant x algo x customer

Run from workshops/wfinal:
    python experiments/run_ablation.py --dry-run          # plan + time estimate
    python experiments/run_ablation.py                    # everything (default grid)
    python experiments/run_ablation.py --seeds 110 111 112 113 114   # 5 seeds

Training length is adaptive (train/stopping.py): every configuration trains
until its validation return converges or diverges (cap --max-episodes); the
best validation checkpoint is kept, and the stop reasons go to runs.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

W3_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RESULTS = W3_ROOT / "evaluations" / "results" / "ablation"
LOGS = W3_ROOT / "experiments" / "logs"

VARIANTS: dict[str, tuple[str, str]] = {
    "1_baseline":      ("raw", ""),
    "2_baseline_norm": ("norm", ""),
    "3_baseline_traj": ("raw", "trajectory"),
    "4_baseline_vae":  ("raw", "latent"),
    "5_baseline_dl":   ("raw", "trajectory,latent"),
    "6_dl_only":       ("none", "trajectory,latent"),
    "7_norm_dl":       ("norm", "trajectory,latent"),
    # W5 ablation: variant 6 with the weekly LSTM trained on real + 50 % WGAN-GP users
    # (deep_models/weekly_trajectory/augment_w5.py). Checkpoints carry the extra tag "_w5".
    "8_dl_only_w5":    ("none", "trajectory,latent"),
}
EXTRA_ENV: dict[str, dict[str, str]] = {
    "8_dl_only_w5": {"WFINAL_TRAJ_CKPT": str(W3_ROOT / "deep_models" / "artifacts" / "weekly_trajectory"
                                             / "weekly_lstm_w5.pt"), "TAG": "_w5"},
}
# Training length is adaptive (train/stopping.py): each of the 3 configurations
# trains until its validation return converges or diverges, up to MAX_EPISODES.
MAX_EPISODES = 10_000
# Rough minutes per run (train + evaluation) on this machine, only for the estimate:
# ~3 min with a fixed 3 000 episodes; adaptive runs take ~1.5 (early convergence) to ~8 (cap).
MINUTES = {("ppo", "static"): 4, ("dqn", "static"): 4, ("ppo", "agent"): 4, ("dqn", "agent"): 4}


def run_tag(raw: str, deep: str, seed: int, extra: str = "") -> str:
    """Same rule as environment/constants.py::RUN_TAG (extra = variant tag before the seed)."""
    tag = "" if raw == "raw" else f"_{raw}"
    tag += "".join(f"_{d}" for d in deep.split(",") if d)
    return tag + f"{extra}_s{seed}"


def checkpoint_path(algo: str, customer: str, raw: str, deep: str, seed: int, variant: str = "") -> Path:
    mode = "customer" if customer == "agent" else "static"
    extra = EXTRA_ENV.get(variant, {}).get("TAG", "")
    return W3_ROOT / "checkpoints" / f"retention_agent_{algo}{run_tag(raw, deep, seed, extra)}_{mode}.pt"


def _env(raw: str, deep: str, seed: int | None, variant: str = "") -> dict:
    env = dict(os.environ, WFINAL_RAW=raw, WFINAL_DEEP=deep, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    extra = EXTRA_ENV.get(variant, {})
    env["WFINAL_TAG_SUFFIX"] = (extra.get("TAG", "") + f"_s{seed}") if seed is not None else ""
    env.pop("WFINAL_TRAJ_CKPT", None)
    if "WFINAL_TRAJ_CKPT" in extra:
        env["WFINAL_TRAJ_CKPT"] = extra["WFINAL_TRAJ_CKPT"]
    return env


def _call(cmd: list[str], env: dict, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        fh.write(f"$ {' '.join(cmd)}\n# WFINAL_RAW={env['WFINAL_RAW']} WFINAL_DEEP={env['WFINAL_DEEP']} "
                 f"WFINAL_TAG_SUFFIX={env['WFINAL_TAG_SUFFIX']}\n\n")
        fh.flush()
        return subprocess.call(cmd, cwd=W3_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)


def plan(args) -> list[dict]:
    jobs = []
    for customer in args.customers:
        for policy in args.references:
            out = RESULTS / "reference" / f"{policy}_{customer}"
            jobs.append({"kind": "reference", "policy": policy, "customer": customer, "out": out,
                         "variant": "reference", "minutes": 1})
    for variant in args.variants:
        raw, deep = VARIANTS[variant]
        for customer in args.customers:
            for algo in args.algos:
                for seed in args.seeds:
                    out = RESULTS / variant / f"{algo}_{customer}_s{seed}"
                    jobs.append({"kind": "agent", "variant": variant, "raw": raw, "deep": deep, "algo": algo,
                                 "customer": customer, "seed": seed, "out": out,
                                 "max_episodes": args.max_episodes, "minutes": MINUTES[(algo, customer)]})
    return jobs


def run_job(job: dict) -> bool:
    name = f"{job['variant']}_{job.get('algo', job.get('policy'))}_{job['customer']}" + (
        f"_s{job['seed']}" if "seed" in job else "")
    if job["kind"] == "reference":
        env = _env("raw", "", None)
        cmd = [PYTHON, "evaluations/ablation_evaluate.py", "--policy", job["policy"],
               "--customer", job["customer"], "--out", str(job["out"])]
        return _call(cmd, env, LOGS / f"{name}_eval.log") == 0

    env = _env(job["raw"], job["deep"], job["seed"], job["variant"])
    ckpt = checkpoint_path(job["algo"], job["customer"], job["raw"], job["deep"], job["seed"], job["variant"])
    if not ckpt.exists():
        cmd = [PYTHON, f"train/retention_train_{job['algo']}.py", "--seed", str(job["seed"]),
               "--customer", job["customer"], "--episodes", str(job["max_episodes"]), "--early-stop"]
        if _call(cmd, env, LOGS / f"{name}_train.log") != 0 or not ckpt.exists():
            print(f"    TRAIN FAILED (see {LOGS / (name + '_train.log')})", flush=True)
            return False
    train_summary = Path(str(ckpt) + ".train.json")
    if train_summary.exists():                       # stop reasons and lengths, for the report
        Path(str(job["out"]) + ".train.json").parent.mkdir(parents=True, exist_ok=True)
        Path(str(job["out"]) + ".train.json").write_text(train_summary.read_text())
    cmd = [PYTHON, "evaluations/ablation_evaluate.py", "--policy", job["algo"], "--checkpoint", str(ckpt),
           "--customer", job["customer"], "--out", str(job["out"])]
    if _call(cmd, env, LOGS / f"{name}_eval.log") != 0:
        print(f"    EVAL FAILED (see {LOGS / (name + '_eval.log')})", flush=True)
        return False
    return True


def aggregate() -> pd.DataFrame | None:
    rows = []
    for path in sorted(RESULTS.glob("*/*.json")):
        if path.name.endswith(".train.json"):
            continue
        d = json.loads(path.read_text())
        row = {"variant": path.parent.name, "run": path.stem}
        row.update({k: v for k, v in d.items() if not isinstance(v, (dict, list))})
        row["deep"] = ",".join(d.get("deep", []))
        train = path.with_name(path.stem + ".train.json")
        if train.exists():
            t = json.loads(train.read_text())
            reasons = [str(c.get("stop_reason", "")).split(":")[0] for c in t["configurations"]]
            row["train_episodes_total"] = t["episodes_total"]
            row["configs_converged"] = reasons.count("converged")
            row["configs_diverged"] = reasons.count("diverged")
            row["configs_hit_cap"] = reasons.count("budget")
        rows.append(row)
    if not rows:
        return None
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "runs.csv", index=False)
    metrics = [c for c in ("mean_episode_return", "mean_churn_probability_reduction", "success_rate",
                           "acceptance_rate", "intervention_rate", "mean_d_exp_active_days",
                           "mean_d_exp_log_secs", "perm_trajectory_decisions_changed",
                           "perm_latent_decisions_changed", "train_episodes_total",
                           "configs_converged", "configs_diverged", "configs_hit_cap") if c in runs]
    summary = (runs.groupby(["variant", "policy", "customer"])[metrics]
               .agg(["mean", "std", "count"]))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.to_csv(RESULTS / "summary.csv")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--algos", nargs="+", default=["ppo", "dqn"], choices=["ppo", "dqn"])
    ap.add_argument("--customers", nargs="+", default=["static", "agent"], choices=["static", "agent"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[110, 111, 112])
    ap.add_argument("--references", nargs="*", default=["heuristic", "random"], choices=["heuristic", "random"])
    ap.add_argument("--max-episodes", type=int, default=MAX_EPISODES,
                    help="Cap per configuration; training stops earlier when it converges or diverges.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = plan(args)
    todo = [j for j in jobs if not Path(str(j["out"]) + ".json").exists()]
    est = sum(j["minutes"] for j in todo)
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already done, {len(todo)} to go "
          f"| estimate ~{est / 60:.1f} h (finish ~{(datetime.now() + timedelta(minutes=est)):%a %H:%M})")
    if args.dry_run:
        for j in todo:
            print("  ", j["variant"], j.get("algo", j.get("policy")), j["customer"], j.get("seed", ""))
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    t_start, done, failed = time.time(), 0, []
    for j in todo:
        label = f"{j['variant']:16s} {j.get('algo', j.get('policy')):9s} {j['customer']:6s} {j.get('seed', '')}"
        t0 = time.time()
        print(f"[{datetime.now():%H:%M}] {done + 1}/{len(todo)} {label} ...", flush=True)
        ok = run_job(j)
        done += 1
        if not ok:
            failed.append(label)
        elapsed = time.time() - t_start
        left = elapsed / done * (len(todo) - done)
        print(f"    {'ok' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min | "
              f"remaining ~{left / 3600:.1f} h", flush=True)
        aggregate()

    summary = aggregate()
    print(f"\nDone in {(time.time() - t_start) / 3600:.1f} h. Failed: {failed or 'none'}")
    if summary is not None:
        pd.set_option("display.width", 250)
        cols = [c for c in summary.columns if c.endswith("_mean")]
        print(summary[cols].round(4).to_string())
        print(f"\nResults: {RESULTS}")


if __name__ == "__main__":
    main()
