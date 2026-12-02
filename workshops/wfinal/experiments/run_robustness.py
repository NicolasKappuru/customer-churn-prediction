"""Robustness, scalability and game-theory evaluations for the final report (KKBox).

Every retention checkpoint of variants 6 (DL only) and 7 (norm + DL), both algorithms,
both training partners and seeds 110-114, is evaluated on the five held-out test pools
(same paired random draws as the ablation) under these conditions:

  customer=static | agent        the two training partners (reference)
  customer=oracle                accepts favourable offers with p=0.95, others with 0.05
                                 (the customer's best response under the 5 % floor)
  customer=contrarian            adversarial: accepts unfavourable offers (0.95) and
                                 rejects favourable ones (0.05)
  customer=refuser               adversarial: accepts every offer with p=0.05
  customer=taker                 accepts every offer with p=0.95
  noise=0.5 | 1.0                customer agent, Gaussian noise on the retention
                                 observation (sigma x per-dimension std of the test states)
  committee K=3 | 5              K retention agents of different seeds vote (majority,
                                 ties to the lowest seed), vs static and agent customers

The heuristic (cheapest valid offer) and random policies are evaluated once (variant 6
process) under every customer. Each episode records the customer's id and churn label,
whether the offer is favourable, the offer's deterministic customer utility and, for the
customer agent, its acceptance probability.

Run from workshops/wfinal, one process per variant (the observation layout is fixed at
import time by WFINAL_RAW / WFINAL_DEEP):
    WFINAL_RAW=none WFINAL_DEEP=trajectory,latent python experiments/run_robustness.py --variant 6_dl_only
    WFINAL_RAW=norm WFINAL_DEEP=trajectory,latent python experiments/run_robustness.py --variant 7_norm_dl
Output: evaluations/results/robustness/<variant>/<condition>__<policy>.csv (resumable).
"""
from __future__ import annotations

import argparse
import io
import os
import random
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

W3_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(W3_ROOT), str(W3_ROOT / "environment"), str(W3_ROOT / "evaluations"),
           str(W3_ROOT / "baselines"), str(W3_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import retention_dqn_vs_ppo as ev  # noqa: E402
from _test_pools import DATA_DIR, use_pool  # noqa: E402
from acceptance import AcceptancePolicy, CustomerAgentAcceptance  # noqa: E402
from constants import RUN_TAG  # noqa: E402
from environment.constants import ACTION_DEFINITIONS  # noqa: E402

OUT = W3_ROOT / "evaluations" / "results" / "robustness"
SEEDS = (110, 111, 112, 113, 114)
DO_NOTHING = ev._DO_NOTHING_IDX
EVAL_SEED = 2025
FIXED = {"oracle": (0.95, 0.05), "contrarian": (0.05, 0.95), "refuser": (0.05, 0.05), "taker": (0.95, 0.95)}


class FixedAcceptance(AcceptancePolicy):
    """Accepts with p_fav if the offer is favourable to the customer, else p_unfav."""

    def __init__(self, am, p_fav: float, p_unfav: float) -> None:
        self._am, self.p_fav, self.p_unfav = am, p_fav, p_unfav
        self.last_p = np.nan

    def decide(self, customer, features_row, action, turn, n_rejections, rng, customer_data=None) -> bool:
        self.last_p = self.p_fav if self._am.is_favorable(action, customer) else self.p_unfav
        return bool(rng.random() < self.last_p)


class RecordingAgentAcceptance(CustomerAgentAcceptance):
    """Customer agent that remembers its last acceptance probability."""

    last_p = np.nan

    def decide(self, customer, features_row, action, turn, n_rejections, rng,
               times_offered: int = 0, customer_data=None) -> bool:
        self._load_agent()
        from customer_env import build_customer_observation
        obs = build_customer_observation(self._action_manager, features_row, action, customer_data=customer_data)
        self.last_p = float(self._agent.accept_probability(obs))
        return bool(rng.random() < self.last_p)


class RecordingStaticAcceptance(AcceptancePolicy):
    def __init__(self, am) -> None:
        self._am = am
        self.last_p = np.nan

    def decide(self, customer, features_row, action, turn, n_rejections, rng, customer_data=None) -> bool:
        self.last_p = float(self._am._get_acceptance_probability(action, customer))
        return bool(rng.random() < self.last_p)


def _labels() -> dict[str, int]:
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=["msno", "is_churn"])
    return dict(zip(train.msno, train.is_churn))


def _load_learned(algo: str, path: Path):
    if algo == "ppo":
        from agent.retention_agent_ppo import RetentionPPOAgent
        agent, _ = RetentionPPOAgent.load_checkpoint(path)
        return lambda s, va: int(agent.select_action(s, va, deterministic=True)[0])
    from agent.retention_agent_dqn import RetentionDQNAgent
    agent, _ = RetentionDQNAgent.load_checkpoint(path)
    return lambda s, va: int(agent.select_action(s, va, epsilon=0.0))


def _ckpt(algo: str, trained: str, seed: int) -> Path:
    tag = RUN_TAG.rsplit("_s", 1)[0] if os.environ.get("WFINAL_TAG_SUFFIX") else RUN_TAG
    mode = "customer" if trained == "agent" else "static"
    return W3_ROOT / "checkpoints" / f"retention_agent_{algo}{tag}_s{seed}_{mode}.pt"


def _committee(fns):
    def act(s, va):
        votes = [fn(s, va) for fn in fns]
        counts = Counter(votes)
        top = max(counts.values())
        return next(v for v in votes if counts[v] == top)
    return act


def _set_customer(env, kind: str):
    am = env.action_manager
    if kind == "agent":
        pol = RecordingAgentAcceptance(W3_ROOT / "checkpoints" / "customer_agent_ppo.pt", am)
    elif kind == "static":
        pol = RecordingStaticAcceptance(am)
    else:
        pol = FixedAcceptance(am, *FIXED[kind])
    env._acceptance_policy = pol
    return pol


def evaluate(env, pools, act, customer: str, labels: dict, noise_std=None, noise_rng=None,
             collect_states: list | None = None) -> pd.DataFrame:
    pol = _set_customer(env, customer)
    utility = env._customer_utility
    rows = []
    for i, pool in enumerate(pools):
        seed = EVAL_SEED + i * ev.EPISODES_PER_POOL
        use_pool(env, pool)
        env._rng = np.random.default_rng(seed)
        random.seed(seed)
        for ep in range(1, ev.EPISODES_PER_POOL + 1):
            with redirect_stdout(io.StringIO()):
                state, _ = env.reset(seed=seed + ep - 1)
            cust = env.customer_data
            va = env.get_valid_actions()
            if collect_states is not None:
                collect_states.append(np.asarray(state, dtype=np.float64))
            obs = state if noise_std is None else (state + noise_rng.normal(0.0, 1.0, size=state.shape) * noise_std).astype(state.dtype)
            a = act(obs, va)
            fav = bool(env.action_manager.is_favorable(a, cust)) if a != DO_NOTHING else False
            u_det = float(utility.utility(a, cust)) if a != DO_NOTHING else 0.0
            pol.last_p = np.nan
            with redirect_stdout(io.StringIO()):
                _, reward, _, _, info = env.step(a)
            rows.append({
                "pool": i, "episode": ep, "msno": cust["msno"], "is_churn": labels.get(cust["msno"], -1),
                "action": a, "action_name": ACTION_DEFINITIONS[a].name, "n_valid": len(va),
                "valid": "".join(str(v) for v in va), "favorable": int(fav), "utility_if_accepted": u_det,
                "p_accept": pol.last_p if a != DO_NOTHING else np.nan, "accepted": int(bool(info["accepted"])),
                "p_churn_before": float(info["probability_before"]), "p_churn_after": float(info["probability_after"]),
                "cost": float(info["action_cost"]), "reward": float(reward),
                "customer_reward": float(info.get("customer_reward", 0.0)),
                "shape": info.get("trajectory_group_before", ""), "segment": info.get("segment_before", -1),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    args = ap.parse_args()
    out = OUT / args.variant
    out.mkdir(parents=True, exist_ok=True)

    with redirect_stdout(io.StringIO()):
        pools = ev.load_or_create_test_pools(ev.N_POOLS, ev.N_CHURN_PER_POOL, ev.N_NON_CHURN_PER_POOL, 0)
        env = ev.KKBoxRetentionEnv(customer_mode="static")
    labels = _labels()

    jobs = []  # (condition, policy_name, act_fn_factory, customer, noise)
    learned = {}
    for algo in ("dqn", "ppo"):
        for trained in ("agent", "static"):
            for seed in SEEDS:
                learned[(algo, trained, seed)] = _ckpt(algo, trained, seed)
    customers = ("static", "agent", "oracle", "contrarian", "refuser", "taker")
    for (algo, trained, seed), path in learned.items():
        name = f"{algo}_train-{trained}_s{seed}"
        for c in customers:
            jobs.append((f"customer-{c}", name, ("one", algo, path), c, None))
        for sigma in (0.5, 1.0):
            jobs.append((f"noise-{sigma}", name, ("one", algo, path), "agent", sigma))
    for algo in ("dqn", "ppo"):
        for trained in ("agent", "static"):
            for k in (3, 5):
                paths = [learned[(algo, trained, s)] for s in SEEDS[:k]]
                for c in ("static", "agent"):
                    jobs.append((f"customer-{c}", f"{algo}_train-{trained}_committee{k}", ("committee", algo, paths), c, None))
    if args.variant.startswith("6"):
        for ref in ("heuristic", "random"):
            for c in customers:
                jobs.append((f"customer-{c}", ref, (ref,), c, None))

    # Per-dimension std of the test states (for the noise conditions).
    std_file = out / "state_std.npy"
    if not std_file.exists():
        states: list = []
        evaluate(env, pools, lambda s, va: DO_NOTHING, "static", labels, collect_states=states)
        np.save(std_file, np.std(np.stack(states), axis=0) + 1e-8)
    state_std = np.load(std_file)

    heur = ev.RetentionHeuristicPolicy()
    cache = {}
    for n, (cond, name, spec, cust, sigma) in enumerate(jobs, 1):
        f = out / f"{cond}__{name}.csv"
        if f.exists():
            continue
        t0 = time.time()
        if spec[0] == "one":
            key = str(spec[2])
            if key not in cache:
                cache[key] = _load_learned(spec[1], spec[2])
            act = cache[key]
        elif spec[0] == "committee":
            fns = []
            for p in spec[2]:
                if str(p) not in cache:
                    cache[str(p)] = _load_learned(spec[1], p)
                fns.append(cache[str(p)])
            act = _committee(fns)
        elif spec[0] == "heuristic":
            act = lambda s, va: heur.select_action(va, env.customer_data, env.action_manager, turn=env.turn)  # noqa: E731
        else:
            rrng = np.random.default_rng(EVAL_SEED)
            act = lambda s, va, r=rrng: int(r.choice(va))  # noqa: E731
        noise = None if sigma is None else sigma * state_std
        df = evaluate(env, pools, act, cust, labels, noise_std=noise,
                      noise_rng=np.random.default_rng(EVAL_SEED + 7))
        df.to_csv(f, index=False)
        print(f"[{n}/{len(jobs)}] {cond} {name}: ret={df.reward.mean():.4f} acc={df.accepted.mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
