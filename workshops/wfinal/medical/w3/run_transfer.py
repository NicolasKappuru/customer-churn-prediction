"""W3 -> ICU transfer: does the KKBox retention policy help to learn an ICU alert policy?

Source: the wfinal PPO retention agent of ablation variant 6 (DL-only observation:
p_churn + W2 trajectory + W4 z; static customer), the seed with the best
*validation* return in its training summary (the test set is never used to pick it).

Arms (same design as the W6 A1 study of the W2 GRU):

    T0            random init, all weights trained                    (from scratch)
    T0_frozen     random init, hidden layer 128->128 frozen           (control)
    T1_frozen     KKBox hidden layer + heads, hidden layer frozen     (feature reuse)
    T1_finetune   as T1_frozen for WARMUP episodes, then all at lr/10 (fine-tuning)

The input layer is always new: 14 KKBox values vs. ICU_OBS ICU values with another
meaning. The hidden layer, the policy head (6 actions, same order) and the value head
are copied. Training: PPO "balanced" configuration of wfinal (entropy 0.02), rollout
32 episodes, minibatch 32, validation every 250 episodes on the 1 200 ``stop`` stays, adaptive stop
(wfinal ``train/stopping.py``). Evaluation on test set C (4 000 stays) against the
wait / random / XGBoost-threshold / SAPS-I-threshold policies.

    python medical/w3/run_transfer.py                    # all arms x 5 seeds (resumable)
    python medical/w3/run_transfer.py --arms T0 T1_finetune --seeds 110 --max-episodes 2000
    python medical/w3/run_transfer.py --source 7_norm_dl     # transfer the variant-7 policy instead

Outputs in medical/w3/results/<source>/: runs.csv (one row per arm x seed), summary.csv,
references.csv, curves/<arm>_s<seed>.csv, episodes/<arm>_s<seed>.csv;
checkpoints in medical/w3/checkpoints/<source>/. runs.csv also has share_a0..a5 (action share).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXP_DIR = Path(__file__).resolve().parent            # medical/w3: this experiment
MEDICAL_DIR = EXP_DIR.parent                         # medical/: shared ICU modules
W3_ROOT = MEDICAL_DIR.parent                         # workshops/wfinal
for _p in (str(W3_ROOT), str(W3_ROOT / "environment"), str(W3_ROOT / "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from agent.retention_agent_ppo import PPOTransition, RetentionPPOAgent, RetentionPPOConfig  # noqa: E402
from stopping import StopRule, TrainingMonitor  # noqa: E402

sys.path.insert(0, str(MEDICAL_DIR))   # after wfinal: icu_* modules never clash with wfinal names
from icu_env import ICUAlertEnv  # noqa: E402
from icu_evaluate import agent_policy, metrics, reference_policies, run_policy  # noqa: E402
from icu_state import load_states  # noqa: E402

ARMS = ("T0", "T0_frozen", "T1_frozen", "T1_finetune")
SEEDS = (110, 111, 112, 113, 114)
# Source policies (PPO, static customer) by wfinal ablation variant. 6 (default) has the
# same kind of observation as the ICU state (risk + trajectory + latent, no raw block).
SOURCES = {
    "6_dl_only": "retention_agent_ppo_none_trajectory_latent_s*_static.pt",
    "7_norm_dl": "retention_agent_ppo_norm_trajectory_latent_s*_static.pt",
}
SOURCE_GLOB = SOURCES["6_dl_only"]
CHECKPOINTS = EXP_DIR / "checkpoints" / "6_dl_only"
RESULTS = EXP_DIR / "results" / "6_dl_only"

# wfinal "balanced" PPO (entropy 0.02); minibatches of 32 transitions instead of 4: ICU
# episodes are only <= 8 steps, so 4-transition minibatches make the updates very noisy.
CONFIG = replace(RetentionPPOConfig(), entropy_coefficient=0.02, minibatch_size=32)
ROLLOUT_EPISODES = 32
VALIDATION_INTERVAL = 250
VALIDATION_STAYS = 1200     # the whole stop split (validation SE ~0.01)
WARMUP = 1000            # T1_finetune: frozen episodes before unfreezing
MAX_EPISODES = 10_000
BUDGETS = (500, 1000, 2000, 4000)   # learning-speed checkpoints (validation return so far)
# ICU episodes are short (<= 8 steps) and cheap; the signal (14 % deaths) is sparse, so
# training is not judged before 3 000 episodes and waits 10 validations for a gain.
STOP_RULE = StopRule(min_episodes=3_000, patience=10)
HIDDEN = "shared.2"      # ActorCriticNetwork: shared.0 = input layer, shared.2 = hidden 128->128


def source_checkpoint() -> Path:
    """Variant-6 PPO static seed with the best validation return during its own training."""
    best, best_path = -np.inf, None
    for path in sorted((W3_ROOT / "checkpoints").glob(SOURCE_GLOB)):
        summary = json.loads(Path(f"{path}.train.json").read_text())
        value = max(c["best_validation_return"] for c in summary["configurations"])
        if value > best:
            best, best_path = value, path
    if best_path is None:
        raise FileNotFoundError(f"No source checkpoint {SOURCE_GLOB} in {W3_ROOT / 'checkpoints'}")
    return best_path


def build_agent(arm: str, n_obs: int, source: Path) -> RetentionPPOAgent:
    agent = RetentionPPOAgent(replace(CONFIG, state_size=n_obs), device="cpu")
    if arm.startswith("T1"):
        src = torch.load(source, map_location="cpu", weights_only=True)["model_state_dict"]
        own = agent.network.state_dict()
        copied = {k: v for k, v in src.items() if not k.startswith("shared.0") and own[k].shape == v.shape}
        agent.network.load_state_dict(copied, strict=False)
    if arm.endswith("frozen") or arm == "T1_finetune":
        set_hidden_trainable(agent, False)
    return agent


def set_hidden_trainable(agent: RetentionPPOAgent, trainable: bool) -> None:
    for name, param in agent.network.named_parameters():
        if name.startswith(HIDDEN):
            param.requires_grad_(trainable)


def run_episode(agent: RetentionPPOAgent, env: ICUAlertEnv) -> tuple[list[PPOTransition], float]:
    obs, done, transitions, total = env.reset(), False, [], 0.0
    while not done:
        valid = env.valid_actions()
        action, log_prob, value = agent.select_action(obs, valid)
        next_obs, reward, done, _ = env.step(action)
        transitions.append(PPOTransition(obs, action, reward, next_obs, done, valid, log_prob, value))
        obs, total = next_obs, total + reward
    return transitions, total


def train_arm(arm: str, seed: int, states: dict, source: Path, max_episodes: int,
              clinician=None) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    fit = np.flatnonzero(states["split"] == "fit")
    stop = np.flatnonzero(states["split"] == "stop")
    val_idx = np.random.default_rng(0).choice(stop, size=min(VALIDATION_STAYS, len(stop)), replace=False)
    env = ICUAlertEnv(states, fit, seed=seed, clinician=clinician)
    agent = build_agent(arm, env.n_observation, source)
    monitor = TrainingMonitor(validation_episodes=len(val_idx), rule=STOP_RULE)
    ckpt = CHECKPOINTS / f"{arm}_s{seed}.pt"
    rollout, curve, stop_reason, t0 = [], [], "budget", time.time()

    for episode in range(1, max_episodes + 1):
        transitions, _ = run_episode(agent, env)
        rollout.extend(transitions)
        if episode % ROLLOUT_EPISODES == 0:
            losses = agent.update(rollout)
            rollout.clear()
            if (reason := monitor.check_loss(losses)):
                stop_reason = reason
                break
        if arm == "T1_finetune" and episode == WARMUP:
            set_hidden_trainable(agent, True)
            for group in agent.optimizer.param_groups:
                group["lr"] = CONFIG.learning_rate / 10
        if episode % VALIDATION_INTERVAL == 0:
            val = run_policy(agent_policy(agent), states, val_idx, clinician)["return"]
            curve.append({"episode": episode, "val_return": float(val.mean()), "val_std": float(val.std())})
            if float(val.mean()) >= max(c["val_return"] for c in curve):
                agent.save_checkpoint(ckpt, arm=arm, seed=seed, episode=episode, source=str(source))
            if arm == "T1_finetune" and episode < WARMUP + VALIDATION_INTERVAL:
                monitor.update(episode, float(val.mean()), float(val.std()))   # no stop while frozen
                continue
            if (reason := monitor.update(episode, float(val.mean()), float(val.std()))):
                stop_reason = reason
                break

    curve_df = pd.DataFrame(curve)
    (RESULTS / "curves").mkdir(parents=True, exist_ok=True)
    curve_df.to_csv(RESULTS / "curves" / f"{arm}_s{seed}.csv", index=False)
    best = curve_df.loc[curve_df["val_return"].idxmax()]
    speed = {f"val_at_{b}": float(curve_df.loc[curve_df["episode"] <= b, "val_return"].max())
             if (curve_df["episode"] <= b).any() else float("nan") for b in BUDGETS}
    return {"episodes": int(curve_df["episode"].max()), "best_val_return": float(best["val_return"]),
            "best_episode": int(best["episode"]), "stop_reason": stop_reason,
            "minutes": (time.time() - t0) / 60, **speed}


def evaluate_arm(arm: str, seed: int, states: dict) -> dict:
    agent, _ = RetentionPPOAgent.load_checkpoint(CHECKPOINTS / f"{arm}_s{seed}.pt", device="cpu")
    test = np.flatnonzero(states["split"] == "test")
    episodes = run_policy(agent_policy(agent), states, test)
    (RESULTS / "episodes").mkdir(parents=True, exist_ok=True)
    episodes.to_csv(RESULTS / "episodes" / f"{arm}_s{seed}.csv", index=False)
    actions = pd.Series(list("".join(episodes["actions"].astype(str)))).astype(int)
    share = {f"share_a{a}": float((actions == a).mean()) for a in range(6)}
    return {**metrics(episodes), **share}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--max-episodes", type=int, default=MAX_EPISODES)
    ap.add_argument("--source", default="6_dl_only", choices=list(SOURCES),
                    help="wfinal ablation variant whose PPO static policy is transferred (T1 arms).")
    ap.add_argument("--rebuild-states", action="store_true")
    args = ap.parse_args()

    global SOURCE_GLOB, CHECKPOINTS, RESULTS
    SOURCE_GLOB = SOURCES[args.source]
    CHECKPOINTS = EXP_DIR / "checkpoints" / args.source
    RESULTS = EXP_DIR / "results" / args.source

    torch.set_num_threads(2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    states = load_states(rebuild=args.rebuild_states)
    source = source_checkpoint()
    print(f"Source policy (KKBox, wfinal {args.source}): {source.name}", flush=True)

    test = np.flatnonzero(states["split"] == "test")
    ref_path = RESULTS / "references.csv"
    if not ref_path.exists():
        refs = [{"policy": name, **metrics(run_policy(p, states, test))}
                for name, p in reference_policies(states).items()]
        pd.DataFrame(refs).to_csv(ref_path, index=False)
    print(pd.read_csv(ref_path).round(4).to_string(index=False))

    runs_path = RESULTS / "runs.csv"
    runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
    for seed in args.seeds:
        for arm in args.arms:
            if not runs.empty and ((runs["arm"] == arm) & (runs["seed"] == seed)).any():
                continue
            print(f"\n== {arm} seed {seed}", flush=True)
            train = train_arm(arm, seed, states, source, args.max_episodes)
            row = {"arm": arm, "seed": seed, "source": source.name, **train, **evaluate_arm(arm, seed, states)}
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
            runs.to_csv(runs_path, index=False)

    cols = ["mean_return", "sensitivity", "false_alarm_rate", "ppv", "alerts_per_stay",
            "median_lead_hours", "best_val_return", "episodes", *[f"val_at_{b}" for b in BUDGETS]]
    summary = runs.groupby("arm")[cols].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.reindex([a for a in ARMS if a in summary.index]).to_csv(RESULTS / "summary.csv")
    print("\n", runs.groupby("arm")[["mean_return", "sensitivity", "false_alarm_rate", "val_at_1000"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    main()
