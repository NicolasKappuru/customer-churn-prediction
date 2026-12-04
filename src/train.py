"""Training entry point of the final project (multi-agent customer retention game).

Every command runs the corresponding script of workshops/wfinal; extra arguments
after the command are passed through unchanged.

    python src/train.py deep lstm                 # W2 weekly LSTM (perception)
    python src/train.py deep vae                  # W4 customer VAE (perception)
    python src/train.py deep lstm-w5              # W2 LSTM trained with W5 synthetic customers
    python src/train.py customer                  # customer agent (PPO), stage 1
    python src/train.py retention --algo ppo --customer agent --variant 6_dl_only --seed 110
                                                  # retention agent (PPO or DQN), stage 2
    python src/train.py experiment ablation       # full grids (resumable):
    python src/train.py experiment crossplay      #   ablation, cross-play, robustness,
    python src/train.py experiment robustness --variant 6_dl_only
    python src/train.py experiment coevolution    #   co-evolution rounds,
    python src/train.py experiment icu-transfer   #   ICU transfer (alert agent alone),
    python src/train.py experiment icu-multiagent #   ICU, both agents

Seeds, hyper-parameters and the stopping rule are documented in the report
(Section "Implementation") and in workshops/wfinal/README.md.
"""
from __future__ import annotations

import argparse
import sys

from _wfinal import VARIANTS, retention_checkpoint, run, variant_env

DEEP = {
    "lstm": ["-m", "deep_models.weekly_trajectory"],
    "vae": ["-m", "deep_models.customer_vae"],
    "lstm-w5": ["-m", "deep_models.weekly_trajectory.augment_w5"],
}
EXPERIMENTS = {
    "ablation": "experiments/run_ablation.py",
    "crossplay": "experiments/run_crossplay.py",
    "robustness": "experiments/run_robustness.py",
    "coevolution": "experiments/run_coevolution.py",
    "icu-transfer": "medical/w3/run_transfer.py",
    "icu-multiagent": "medical/multiagent/run_multiagent.py",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("deep", help="train a perception model")
    p.add_argument("model", choices=list(DEEP))

    sub.add_parser("customer", help="train the customer agent (PPO)")

    p = sub.add_parser("retention", help="train one retention agent run (3 configurations, early stopping)")
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--customer", choices=["static", "agent"], default="agent")
    p.add_argument("--variant", choices=list(VARIANTS), default="6_dl_only")
    p.add_argument("--seed", type=int, default=110)
    p.add_argument("--max-episodes", type=int, default=10_000)

    p = sub.add_parser("experiment", help="run a resumable experiment grid")
    p.add_argument("name", choices=list(EXPERIMENTS))

    args, extra = ap.parse_known_args()

    if args.command == "deep":
        return run(DEEP[args.model], extra)
    if args.command == "customer":
        return run("train/customer_train_ppo.py", extra)
    if args.command == "retention":
        env = variant_env(args.variant, args.seed)
        code = run(f"train/retention_train_{args.algo}.py",
                   ["--seed", str(args.seed), "--customer", args.customer,
                    "--episodes", str(args.max_episodes), "--early-stop", *extra], env)
        if code == 0:
            print("checkpoint:", retention_checkpoint(args.algo, args.customer, args.variant, args.seed))
        return code
    if args.command == "experiment":
        return run(EXPERIMENTS[args.name], extra)
    return 1


if __name__ == "__main__":
    sys.exit(main())
