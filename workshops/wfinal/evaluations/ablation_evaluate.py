"""Evaluate ONE retention policy for the observation-variant ablation.

The observation variant comes from WFINAL_RAW / WFINAL_DEEP (set by
experiments/run_ablation.py). Runs the policy on the held-out test pools with
the same paired random draws as retention_dqn_vs_ppo.py, and writes:

    <out>.json          summary metrics (means over pools) + permutation tests
    <out>_episodes.csv  one row per episode (action, acceptance, p_churn,
                        trajectory before/after, segment, ...)

Usage (normally called by the runner):
    python evaluations/ablation_evaluate.py --policy ppo --checkpoint X.pt --out results/ablation/v/run
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

W3_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(W3_ROOT), str(W3_ROOT / "environment"), str(W3_ROOT / "evaluations"), str(W3_ROOT / "baselines")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import retention_dqn_vs_ppo as ev  # noqa: E402
from constants import DEEP_FEATURES, N_OBSERVATION, RAW_MODE, RUN_TAG  # noqa: E402
from environment.constants import ACTION_DEFINITIONS  # noqa: E402


def _policy(name: str, checkpoint: Path | None, seed: int):
    if name == "ppo":
        from agent.retention_agent_ppo import RetentionPPOAgent
        agent, meta = RetentionPPOAgent.load_checkpoint(checkpoint)
        return (lambda state, va, env: agent.select_action(state, va, deterministic=True)[0]), meta
    if name == "dqn":
        from agent.retention_agent_dqn import RetentionDQNAgent
        agent, meta = RetentionDQNAgent.load_checkpoint(checkpoint)
        return (lambda state, va, env: agent.select_action(state, va, epsilon=0.0)), meta
    if name == "heuristic":
        heuristic = ev.RetentionHeuristicPolicy()
        return (lambda state, va, env: heuristic.select_action(va, env.customer_data, env.action_manager, turn=env.turn)), {}
    if name == "random":
        rng = np.random.default_rng(seed)
        return (lambda state, va, env: int(rng.choice(va))), {}
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ppo", "dqn", "heuristic", "random"], required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--customer", choices=["static", "agent"], default="static")
    ap.add_argument("--customer-checkpoint", default=str(W3_ROOT / "checkpoints" / "customer_agent_ppo.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=int, default=ev.N_POOLS)
    ap.add_argument("--episodes", type=int, default=ev.EPISODES_PER_POOL)
    ap.add_argument("--eval-seed", type=int, default=2025)
    ap.add_argument("--no-perm", action="store_true",
                    help="Skip the permutation tests of the deep blocks (faster; used by run_coevolution.py).")
    args = ap.parse_args()

    pools = ev.load_or_create_test_pools(args.pools, ev.N_CHURN_PER_POOL, ev.N_NON_CHURN_PER_POOL, 0)
    action_fn, meta = _policy(args.policy, args.checkpoint, args.eval_seed)
    with redirect_stdout(io.StringIO()):
        env = ev.KKBoxRetentionEnv(customer_mode=args.customer, customer_checkpoint=args.customer_checkpoint)

    name = args.policy.upper()
    results, episodes = [], []
    try:
        for i, pool in enumerate(pools):
            res, recs = ev._evaluate_on_pool(action_fn, env, pool, args.episodes, seed=args.eval_seed + i * args.episodes)
            for r in recs:
                r["policy"], r["pool"] = name, i
            results.append(res)
            episodes += recs

        summary = {
            "policy": args.policy, "customer": args.customer, "raw_mode": RAW_MODE,
            "deep": list(DEEP_FEATURES), "run_tag": RUN_TAG, "n_observation": N_OBSERVATION,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "pools": args.pools, "episodes_per_pool": args.episodes,
        }
        for key in ("mean_episode_return", "mean_churn_probability_reduction", "success_rate",
                    "acceptance_rate", "mean_d_exp_active_days", "mean_d_exp_log_secs"):
            if key in results[0]:
                vals = [r[key] for r in results]
                summary[key] = float(np.mean(vals))
                summary[key + "_pool_std"] = float(np.std(vals))
        df = pd.DataFrame(episodes)
        summary["intervention_rate"] = float((df["action"] != ev._DO_NOTHING_IDX).mean())
        summary["action_share"] = df["action_name"].value_counts(normalize=True).round(4).to_dict()
        if "trajectory_group_before" in df:
            summary["action_share_by_shape"] = {
                g: sub["action_name"].value_counts(normalize=True).round(4).to_dict()
                for g, sub in df.groupby("trajectory_group_before")}
        if "segment_before" in df:
            summary["action_share_by_segment"] = {
                str(g): sub["action_name"].value_counts(normalize=True).round(4).to_dict()
                for g, sub in df.groupby("segment_before")}

        # Does the policy use each deep block? (learned policies only)
        if args.policy in ("ppo", "dqn") and not args.no_perm:
            perm_dir = args.out.parent
            for block in DEEP_FEATURES:
                with redirect_stdout(io.StringIO()):
                    perm = ev._permutation_test([(name, action_fn)], env, pools, args.episodes, args.eval_seed,
                                                {name: results}, episodes, perm_dir, block=block)
                row = perm.loc[name]
                summary[f"perm_{block}_decisions_changed"] = float(row["decisions_changed"])
                summary[f"perm_{block}_return"] = float(row["return_shuffled"])
                summary[f"perm_{block}_churn_reduction"] = float(row["churn_reduction_shuffled"])
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(args.out) + "_episodes.csv", index=False)
    Path(str(args.out) + ".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
