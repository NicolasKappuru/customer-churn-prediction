"""Evaluation entry point of the final project.

    # one retention policy on the five held-out test pools (paired random draws)
    python src/evaluate.py retention --algo ppo --variant 6_dl_only --seed 110 \
                                     --trained-with agent --customer agent
    python src/evaluate.py retention --algo heuristic --customer agent   # W1 baseline
    python src/evaluate.py retention --algo random --customer static

    # the customer agent on its own environment
    python src/evaluate.py customer

    # regenerate every table and figure of the report from the saved results
    python src/evaluate.py reports

Results go to workshops/wfinal/evaluations/results/ (JSON summary + one CSV row
per episode). The metrics are those of the report: return (drop in churn
probability net of cost), success, acceptance and intervention rates, customer
utility, and the permutation test of the deep-learning inputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _wfinal import VARIANTS, WFINAL, retention_checkpoint, run, variant_env

REPORTS = [
    "reports/report_learning.py",
    "reports/report_multiagent.py",
    "reports/report_tables.py",
    "reports/report_icu_figure.py",
]
COEVOLUTION_REPORT = "reports/report_coevolution.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("retention", help="evaluate one retention policy on the test pools")
    p.add_argument("--algo", choices=["ppo", "dqn", "heuristic", "random"], default="ppo")
    p.add_argument("--variant", choices=list(VARIANTS), default="6_dl_only")
    p.add_argument("--seed", type=int, default=110)
    p.add_argument("--trained-with", choices=["static", "agent"], default="agent",
                   help="partner the policy was trained with (selects the checkpoint)")
    p.add_argument("--customer", choices=["static", "agent"], default="agent",
                   help="partner to evaluate against")
    p.add_argument("--checkpoint", type=Path, help="explicit checkpoint (overrides variant/seed)")
    p.add_argument("--out", type=Path, help="output prefix (default: evaluations/results/src_eval/...)")

    sub.add_parser("customer", help="evaluate the customer agent")
    sub.add_parser("reports", help="regenerate the report tables and figures")

    args, extra = ap.parse_known_args()

    if args.command == "retention":
        learned = args.algo in ("ppo", "dqn")
        ckpt = args.checkpoint or (retention_checkpoint(args.algo, args.trained_with, args.variant, args.seed)
                                   if learned else None)
        name = (f"{args.algo}_{args.variant}_train-{args.trained_with}_s{args.seed}" if learned
                else args.algo) + f"_eval-{args.customer}"
        out = args.out or WFINAL / "evaluations" / "results" / "src_eval" / name
        cmd = ["--policy", args.algo, "--customer", args.customer, "--out", str(out)]
        if ckpt is not None:
            if not Path(ckpt).exists():
                print(f"checkpoint not found: {ckpt}\ntrain it first with src/train.py retention ...")
                return 1
            cmd += ["--checkpoint", str(ckpt)]
        return run("evaluations/ablation_evaluate.py", cmd + extra,
                   variant_env(args.variant if learned else "1_baseline", args.seed if learned else None))
    if args.command == "customer":
        return run("evaluations/customer_evaluate_ppo.py", extra)
    if args.command == "reports":
        code = 0
        for script in REPORTS:
            code |= run(script, [])
        if (WFINAL / "evaluations" / "results" / "coevolution").exists():
            code |= run(COEVOLUTION_REPORT, [])
        return code
    return 1


if __name__ == "__main__":
    sys.exit(main())
