"""Co-evolution: iterated best responses between the customer and the retention agent.

The main experiments train the two agents once, in order (Stackelberg schedule):
the customer agent C0 learns on balanced offers (50 % favourable, 50 % not), is
frozen, and the retention agent R0 learns its best response to C0. That is one
round of adaptation. This script continues the loop for K more rounds, one chain
per (algorithm, seed):

    round k = 1..K
      1. C_k  = C_{k-1} fine-tuned on the offers that R_{k-1} actually makes
                (train/customer_train_ppo.py --init-checkpoint --retention-checkpoint)
      2. R_k  = retention agent trained from scratch against the frozen C_k, with
                the same protocol as the ablation (3 configurations, early stopping)
    then every R_j is evaluated against every C_i of its chain on the held-out test
    pools (same pools and random draws as all other experiments), plus the
    cheapest-valid-offer heuristic against every C_i.

What the result answers
    * Does the customer change once it sees the retention agent's offers instead of
      balanced ones?  (acceptance of favourable / unfavourable offers per round)
    * Does the retention agent change its strategy in response?  (share of test
      decisions that differ between R_k and R_{k-1}; action shares per round)
    * Do the two settle?  (return and customer utility per round; the R x C matrix:
      if R_k is a best response to C_k, the diagonal should be the best entry of
      each column)

Observation variant: 6_dl_only (W2 trajectory + W4 code), the best variant of the
ablation. Round 0 reuses the ablation checkpoints, so nothing of the main results
is retrained.

Run from workshops/wfinal (resumable: finished steps are skipped):
    python experiments/run_coevolution.py --smoke                # ~15 min check first (separate files)
    python experiments/run_coevolution.py --dry-run
    python experiments/run_coevolution.py                       # 3 rounds, PPO+DQN, seeds 110-112
    python experiments/run_coevolution.py --rounds 3 --seeds 110 111 112 113 114
    python reports/report_coevolution.py                        # tables + figure for the report

Outputs
    checkpoints/coevolution/customer_<algo>_s<seed>_r<k>.pt
    checkpoints/retention_agent_<algo>_none_trajectory_latent_coev<k>_s<seed>_customer.pt
    evaluations/results/coevolution/<algo>_s<seed>/R<j>_C<i>{.json,_episodes.csv}
    evaluations/results/coevolution/<algo>_s<seed>/heuristic_C<i>{.json,_episodes.csv}
    runs/csv/customer_coev_<algo>_s<seed>_r<k>.csv
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ablation import VARIANTS, checkpoint_path, run_tag  # noqa: E402

W3_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
VARIANT = "6_dl_only"
RAW, DEEP = VARIANTS[VARIANT]
CUSTOMER_C0 = W3_ROOT / "checkpoints" / "customer_agent_ppo.pt"
COEV_CKPT = W3_ROOT / "checkpoints" / "coevolution"
OUT = W3_ROOT / "evaluations" / "results" / "coevolution"
LOGS = W3_ROOT / "experiments" / "logs" / "coevolution"

# Customer fine-tuning per round: shorter than the original 50 000 episodes,
# because it starts from a trained customer (the original peaked at 20 000).
CUSTOMER_EPISODES = 10_000
CUSTOMER_EVAL_EVERY = 1_000
CUSTOMER_EVAL_EPISODES = 200
POLICY_MIX = 0.2          # 20 % of the customer's episodes keep the balanced draw
RETENTION_MAX_EPISODES = 10_000
# --smoke: one short chain (PPO, seed 110, one round) written under separate names,
# to check that everything runs before launching the full grid. Its files never
# mix with the real ones, and report_coevolution.py ignores them.
TAG = ""
SMOKE = {"customer_episodes": 300, "customer_eval_every": 100, "customer_eval_episodes": 50,
         "retention_max_episodes": 1_000}

# Rough minutes per step on the machine of the main experiments (for the estimate only).
MINUTES = {"customer": 12, "retention": 4, "eval": 1}


def customer_ckpt(algo: str, seed: int, k: int) -> Path:
    return CUSTOMER_C0 if k == 0 else COEV_CKPT / f"customer_{algo}_s{seed}_r{k}{TAG}.pt"


def retention_ckpt(algo: str, seed: int, k: int) -> Path:
    if k == 0:  # the ablation checkpoint trained against C0
        return checkpoint_path(algo, "agent", RAW, DEEP, seed, VARIANT)
    return W3_ROOT / "checkpoints" / f"retention_agent_{algo}{run_tag(RAW, DEEP, seed, f'_coev{TAG}{k}')}_customer.pt"


def _env(seed: int, k: int) -> dict:
    env = dict(os.environ, WFINAL_RAW=RAW, WFINAL_DEEP=DEEP, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    env["WFINAL_TAG_SUFFIX"] = (f"_coev{TAG}{k}" if k > 0 else "") + f"_s{seed}"
    env.pop("WFINAL_TRAJ_CKPT", None)
    return env


def _call(cmd: list[str], env: dict, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        fh.write(f"$ {' '.join(cmd)}\n# WFINAL_RAW={env['WFINAL_RAW']} WFINAL_DEEP={env['WFINAL_DEEP']} "
                 f"WFINAL_TAG_SUFFIX={env['WFINAL_TAG_SUFFIX']}\n\n")
        fh.flush()
        return subprocess.call(cmd, cwd=W3_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)


def plan(args) -> list[dict]:
    """Ordered steps; each step lists the files it needs and the file it produces."""
    steps = []
    for algo in args.algos:
        for seed in args.seeds:
            chain = f"{algo}_s{seed}"
            for k in range(1, args.rounds + 1):
                steps.append({"kind": "customer", "algo": algo, "seed": seed, "k": k,
                              "done": customer_ckpt(algo, seed, k), "label": f"{chain} C{k}"})
                steps.append({"kind": "retention", "algo": algo, "seed": seed, "k": k,
                              "done": retention_ckpt(algo, seed, k), "label": f"{chain} R{k}"})
            for i in range(args.rounds + 1):
                for j in range(args.rounds + 1):
                    out = OUT / chain / f"R{j}_C{i}"
                    steps.append({"kind": "eval", "algo": algo, "seed": seed, "i": i, "j": j, "out": out,
                                  "done": Path(str(out) + ".json"), "label": f"{chain} R{j} vs C{i}"})
                out = OUT / chain / f"heuristic_C{i}"
                steps.append({"kind": "heuristic", "algo": algo, "seed": seed, "i": i, "out": out,
                              "done": Path(str(out) + ".json"), "label": f"{chain} heuristic vs C{i}"})
    return steps


def run_step(step: dict, args) -> bool:
    algo, seed = step["algo"], step["seed"]
    name = step["label"].replace(" ", "_")
    if step["kind"] == "customer":
        k = step["k"]
        prev_r = retention_ckpt(algo, seed, k - 1)
        cmd = [PYTHON, "train/customer_train_ppo.py",
               "--episodes", str(args.customer_episodes),
               "--eval-every", str(args.customer_eval_every), "--eval-episodes", str(args.customer_eval_episodes),
               "--seed", str(seed + 1000 * k),
               "--checkpoint", str(customer_ckpt(algo, seed, k)),
               "--init-checkpoint", str(customer_ckpt(algo, seed, k - 1)),
               "--retention-checkpoint", str(prev_r), "--retention-algo", algo,
               "--policy-mix", str(args.policy_mix),
               "--run-name", f"customer_coev{TAG}_{algo}_s{seed}_r{k}"]
        return _call(cmd, _env(seed, k - 1), LOGS / f"{name}.log") == 0 and step["done"].exists()

    if step["kind"] == "retention":
        k = step["k"]
        cmd = [PYTHON, f"train/retention_train_{algo}.py", "--seed", str(seed),
               "--customer", "agent", "--customer-checkpoint", str(customer_ckpt(algo, seed, k)),
               "--episodes", str(args.retention_max_episodes), "--early-stop"]
        return _call(cmd, _env(seed, k), LOGS / f"{name}.log") == 0 and step["done"].exists()

    if step["kind"] == "eval":
        i, j = step["i"], step["j"]
        cmd = [PYTHON, "evaluations/ablation_evaluate.py", "--policy", algo,
               "--checkpoint", str(retention_ckpt(algo, seed, j)),
               "--customer", "agent", "--customer-checkpoint", str(customer_ckpt(algo, seed, i)),
               "--out", str(step["out"]), "--no-perm"]
        return _call(cmd, _env(seed, j), LOGS / f"{name}.log") == 0

    if step["kind"] == "heuristic":
        cmd = [PYTHON, "evaluations/ablation_evaluate.py", "--policy", "heuristic",
               "--customer", "agent", "--customer-checkpoint", str(customer_ckpt(algo, seed, step["i"])),
               "--out", str(step["out"])]
        return _call(cmd, _env(seed, 0), LOGS / f"{name}.log") == 0
    raise ValueError(step["kind"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3, help="Rounds after round 0 (default 3).")
    ap.add_argument("--algos", nargs="+", default=["ppo", "dqn"], choices=["ppo", "dqn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[110, 111, 112])
    ap.add_argument("--customer-episodes", type=int, default=CUSTOMER_EPISODES)
    ap.add_argument("--policy-mix", type=float, default=POLICY_MIX)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="Short check run (PPO, seed 110, 1 round, few episodes) under separate file names.")
    args = ap.parse_args()
    args.customer_eval_every, args.customer_eval_episodes = CUSTOMER_EVAL_EVERY, CUSTOMER_EVAL_EPISODES
    args.retention_max_episodes = RETENTION_MAX_EPISODES
    if args.smoke:
        global TAG, OUT, LOGS
        TAG = "smoke"
        OUT, LOGS = OUT.parent / "coevolution_smoke", LOGS.parent / "coevolution_smoke"
        args.rounds, args.algos, args.seeds = 1, ["ppo"], [110]
        args.customer_episodes = SMOKE["customer_episodes"]
        args.customer_eval_every = SMOKE["customer_eval_every"]
        args.customer_eval_episodes = SMOKE["customer_eval_episodes"]
        args.retention_max_episodes = SMOKE["retention_max_episodes"]

    missing = [p for algo in args.algos for seed in args.seeds
               for p in (CUSTOMER_C0, retention_ckpt(algo, seed, 0)) if not p.exists()]
    if missing:
        print("Round 0 checkpoints missing (run experiments/run_ablation.py first):")
        for p in dict.fromkeys(missing):
            print("  ", p)
        raise SystemExit(1)

    steps = plan(args)
    todo = [s for s in steps if not s["done"].exists()]
    est = sum(MINUTES["eval" if s["kind"] in ("eval", "heuristic") else s["kind"]] for s in todo)
    print(f"{len(steps)} steps, {len(steps) - len(todo)} done, {len(todo)} to go "
          f"| estimate ~{est / 60:.1f} h (finish ~{datetime.now() + timedelta(minutes=est):%a %H:%M})")
    if args.dry_run:
        for s in todo:
            print("  ", s["kind"], s["label"])
        return

    COEV_CKPT.mkdir(parents=True, exist_ok=True)
    t_start, failed = time.time(), []
    for n, step in enumerate(todo, 1):
        # a step whose inputs failed is skipped, the rest of the grid goes on
        if any(lbl.split()[0] == step["label"].split()[0] for lbl in failed):
            print(f"    skip {step['label']} (an earlier step of this chain failed)", flush=True)
            continue
        t0 = time.time()
        print(f"[{datetime.now():%H:%M}] {n}/{len(todo)} {step['kind']:9s} {step['label']} ...", flush=True)
        ok = run_step(step, args)
        if not ok:
            failed.append(step["label"])
        print(f"    {'ok' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"\nDone in {(time.time() - t_start) / 3600:.1f} h. Failed: {failed or 'none'}")
    print("Next: python reports/report_coevolution.py")


if __name__ == "__main__":
    main()
