"""The whole wfinal multi-agent system transferred to the ICU (PhysioNet 2012).

    wfinal (KKBox)                          ICU
    retention agent (PPO)  --offer-->       alert agent (PPO)       --alert-->
    customer agent (PPO)   accept/reject    clinician agent (PPO)   attend/ignore
    judge XGBoost p(churn)                  W1 XGBoost p(death)     (Nelson, W6)
    W2 LSTM trajectory, W4 VAE z            W2 GRU risk, W4 AE z     (Nelson, W6)

Same training order as wfinal (customer_train_ppo.py, then the retention agent in
"agent" mode against the frozen customer agent), and every learned component is
tested for weight transfer from its KKBox counterpart with the four arms of the
W6 A1 study (T0, T0_frozen, T1_frozen, T1_finetune):

  Stage 1  clinician agent  <- wfinal checkpoints/customer_agent_ppo.pt
           new: patient branch input layer (48 ICU values); copied: patient branch
           hidden layer, offer branch (5 one-hot + 5 context, same size), shared layer, heads.
  Stage 2  alert agent      <- wfinal PPO retention agent trained against the customer
           agent (variant 6, ``*_customer.pt``), trained here against the best clinician
           of stage 1 (chosen on validation), frozen.
  Stage 3  test set C: alert agents and reference policies with the clinician agent
           (main) and with the static clinician (fixed probabilities).

    python medical/multiagent/run_multiagent.py              # everything, resumable
    python medical/multiagent/run_multiagent.py --stage clinician --seeds 110
    WFINAL_CLIN_NOFLAG=1 python medical/multiagent/run_multiagent.py --stage clinician
        # ablation: clinician without the "justified" indicator (results_noflag/)

Outputs: medical/multiagent/results/ (clinician_runs.csv, alert_runs.csv, references.csv,
curves/), checkpoints in medical/multiagent/checkpoints/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXP_DIR = Path(__file__).resolve().parent
MEDICAL_DIR = EXP_DIR.parent
W3_ROOT = MEDICAL_DIR.parent
for _p in (str(W3_ROOT), str(W3_ROOT / "environment"), str(W3_ROOT / "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from agent.customer_agent_ppo import CustomerPPOAgent, CustomerPPOConfig, CustomerTransition  # noqa: E402
from agent.retention_agent_ppo import RetentionPPOAgent  # noqa: E402
from stopping import StopRule, TrainingMonitor  # noqa: E402

sys.path.insert(0, str(MEDICAL_DIR))
sys.path.insert(0, str(MEDICAL_DIR / "w3"))
import run_transfer as w3  # noqa: E402  (alert-agent arms and training loop of the W3 experiment)
from icu_clinician import HIDE_JUSTIFIED, OBS_SIZE, AgentClinician, ClinicianEnv, is_justified, observation, utility  # noqa: E402
from icu_evaluate import agent_policy, metrics, reference_policies, run_policy  # noqa: E402
from icu_state import load_states  # noqa: E402

ARMS = ("T0", "T0_frozen", "T1_frozen", "T1_finetune")
SEEDS = (110, 111, 112, 113, 114)
_SUFFIX = "_noflag" if HIDE_JUSTIFIED else ""   # WFINAL_CLIN_NOFLAG=1 ablation
RESULTS = EXP_DIR / f"results{_SUFFIX}"
CHECKPOINTS = EXP_DIR / f"checkpoints{_SUFFIX}"
KKBOX_CUSTOMER = W3_ROOT / "checkpoints" / "customer_agent_ppo.pt"
ALERT_SOURCE_GLOB = "retention_agent_ppo_none_trajectory_latent_s*_customer.pt"

# Stage 1: clinician training (one-decision episodes, as the wfinal customer agent)
CLIN_ROLLOUT = 32                 # = wfinal customer_train_ppo ROLLOUT_EPISODES
CLIN_VAL_INTERVAL = 1000
CLIN_VAL_CASES = 2000
CLIN_MAX_EPISODES = 30_000
CLIN_WARMUP = 5000
CLIN_STOP = StopRule(min_episodes=5000, patience=6)
CLIN_NEW = "customer_branch.0"    # input layer of the patient branch: always new
CLIN_FROZEN = ("customer_branch.2", "offer_branch", "shared")


# ======================================================================= stage 1 =====
def build_clinician(arm: str) -> CustomerPPOAgent:
    agent = CustomerPPOAgent(CustomerPPOConfig(state_size=OBS_SIZE), device="cpu")
    agent.normalizer = None       # the ICU patient block is already standardised
    if arm.startswith("T1"):
        src = torch.load(KKBOX_CUSTOMER, map_location="cpu", weights_only=False)["model_state_dict"]
        agent.network.load_state_dict({k: v for k, v in src.items() if not k.startswith(CLIN_NEW)}, strict=False)
    if arm != "T0":
        set_trainable(agent, False)
    return agent


def set_trainable(agent: CustomerPPOAgent, trainable: bool) -> None:
    for name, param in agent.network.named_parameters():
        if name.startswith(CLIN_FROZEN):
            param.requires_grad_(trainable)


def clinician_validation(agent: CustomerPPOAgent, states: dict, cases: list) -> dict:
    """Expected (noise-free) utility of the attend probability + agreement with the rule."""
    utils, agree, attend_j, attend_u = [], [], [], []
    for i, k, alert, n in cases:
        p = agent.accept_probability(observation(states, i, k, alert, n))
        just = is_justified(states, i, k, alert)
        utils.append(p * utility(just, alert, True) + (1 - p) * utility(just, alert, False))
        agree.append((p > 0.5) == just)
        (attend_j if just else attend_u).append(p)
    return {"val_utility": float(np.mean(utils)), "val_std": float(np.std(utils)),
            "agreement": float(np.mean(agree)), "attend_if_justified": float(np.mean(attend_j)),
            "attend_if_unjustified": float(np.mean(attend_u))}


def fixed_cases(states: dict, split: str, n: int, seed: int = 0) -> list:
    env = ClinicianEnv(states, np.flatnonzero(states["split"] == split))
    rng = np.random.default_rng(seed)
    return [env.sample(rng) for _ in range(n)]


def train_clinician(arm: str, seed: int, states: dict) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = ClinicianEnv(states, np.flatnonzero(states["split"] == "fit"), seed=seed)
    val_cases = fixed_cases(states, "stop", CLIN_VAL_CASES)
    agent = build_clinician(arm)
    monitor = TrainingMonitor(validation_episodes=CLIN_VAL_CASES, rule=CLIN_STOP)
    ckpt = CHECKPOINTS / "clinician" / f"{arm}_s{seed}.pt"
    curve = [{"episode": 0, **clinician_validation(agent, states, val_cases)}]   # zero-shot
    rollout, stop_reason, t0 = [], "budget", time.time()
    for episode in range(1, CLIN_MAX_EPISODES + 1):
        obs = env.reset()
        action, log_prob, value = agent.select_action(obs)
        reward = env.step(action)
        rollout.append(CustomerTransition(obs, action, reward, np.zeros_like(obs), True, log_prob, value))
        if len(rollout) >= CLIN_ROLLOUT:
            agent.update(rollout)
            rollout.clear()
        if arm == "T1_finetune" and episode == CLIN_WARMUP:
            set_trainable(agent, True)
            for group in agent.optimizer.param_groups:
                group["lr"] = agent.config.learning_rate / 10
        if episode % CLIN_VAL_INTERVAL == 0:
            val = clinician_validation(agent, states, val_cases)
            curve.append({"episode": episode, **val})
            if val["val_utility"] >= max(c["val_utility"] for c in curve[1:]):
                agent.save_checkpoint(ckpt, arm=arm, seed=seed, episode=episode)
            reason = monitor.update(episode, val["val_utility"], val["val_std"])
            if reason and not (arm == "T1_finetune" and episode < CLIN_WARMUP + CLIN_VAL_INTERVAL):
                stop_reason = reason
                break
    df = pd.DataFrame(curve)
    (RESULTS / "curves").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "curves" / f"clinician_{arm}_s{seed}.csv", index=False)
    best = df.iloc[1:].loc[df.iloc[1:]["val_utility"].idxmax()]
    agent, _ = CustomerPPOAgent.load_checkpoint(ckpt, device="cpu")
    test = clinician_validation(agent, states, fixed_cases(states, "test", 4000, seed=1))
    speed = {f"val_at_{b}": float(df.loc[(df.episode > 0) & (df.episode <= b), "val_utility"].max())
             for b in (1000, 3000, 5000, 10000)}
    return {"arm": arm, "seed": seed, "zero_shot_utility": float(df.iloc[0]["val_utility"]),
            "zero_shot_agreement": float(df.iloc[0]["agreement"]),
            "best_val_utility": float(best["val_utility"]), "best_episode": int(best["episode"]),
            "episodes": int(df["episode"].max()), "stop_reason": stop_reason,
            "minutes": (time.time() - t0) / 60, **speed, **{f"test_{k}": v for k, v in test.items()}}


def best_clinician() -> tuple[Path, dict]:
    runs = pd.read_csv(RESULTS / "clinician_runs.csv")
    row = runs.loc[runs["best_val_utility"].idxmax()]
    return CHECKPOINTS / "clinician" / f"{row['arm']}_s{int(row['seed'])}.pt", row.to_dict()


# ======================================================================= stage 2/3 ===
def evaluate_alert(agent, states: dict, clinicians: dict) -> list[dict]:
    test = np.flatnonzero(states["split"] == "test")
    rows = []
    for mode, clin in clinicians.items():
        ep = run_policy(agent_policy(agent), states, test, clin)
        acts = pd.Series(list("".join(ep["actions"].astype(str)))).astype(int)
        rows.append({"clinician": mode, **metrics(ep), **{f"share_a{a}": float((acts == a).mean()) for a in range(6)}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "clinician", "alert"], default="all")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--max-episodes", type=int, default=w3.MAX_EPISODES, help="alert-agent episode cap")
    args = ap.parse_args()
    torch.set_num_threads(2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (CHECKPOINTS / "clinician").mkdir(parents=True, exist_ok=True)
    states = load_states()

    # ---- stage 1: clinician agent ---------------------------------------------------
    if args.stage in ("all", "clinician"):
        path = RESULTS / "clinician_runs.csv"
        runs = pd.read_csv(path) if path.exists() else pd.DataFrame()
        print(f"Stage 1 | clinician agent | source {KKBOX_CUSTOMER.name}", flush=True)
        for seed in args.seeds:
            for arm in args.arms:
                if not runs.empty and ((runs.arm == arm) & (runs.seed == seed)).any():
                    continue
                print(f"\n== clinician {arm} seed {seed}", flush=True)
                row = train_clinician(arm, seed, states)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
                runs.to_csv(path, index=False)
        print("\n", runs.groupby("arm")[["zero_shot_utility", "best_val_utility", "test_agreement",
                                         "val_at_1000"]].mean().round(4).to_string(), flush=True)
        if args.stage == "clinician":
            return

    # ---- stage 2: alert agent against the frozen best clinician -----------------------
    clin_path, clin_row = best_clinician()
    clin_agent, _ = CustomerPPOAgent.load_checkpoint(clin_path, device="cpu")
    clinician = AgentClinician(clin_agent)
    (RESULTS / "selected_clinician.json").write_text(json.dumps(
        {"checkpoint": clin_path.name, **{k: (v if not isinstance(v, np.generic) else v.item())
                                          for k, v in clin_row.items()}}, indent=2, default=str))
    w3.SOURCE_GLOB = ALERT_SOURCE_GLOB
    w3.CHECKPOINTS = CHECKPOINTS / "alert"
    w3.RESULTS = RESULTS
    w3.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    source = w3.source_checkpoint()
    print(f"\nStage 2 | alert agent vs clinician {clin_path.name} | source {source.name}", flush=True)

    test = np.flatnonzero(states["split"] == "test")
    clinicians = {"agent": clinician, "static": None}
    ref_path = RESULTS / "references.csv"
    if not ref_path.exists():
        refs = []
        for mode, clin in clinicians.items():
            for name, policy in reference_policies(states).items():
                refs.append({"policy": name, "clinician": mode, **metrics(run_policy(policy, states, test, clin))})
        pd.DataFrame(refs).to_csv(ref_path, index=False)
    print(pd.read_csv(ref_path).round(4).to_string(index=False), flush=True)

    path = RESULTS / "alert_runs.csv"
    runs = pd.read_csv(path) if path.exists() else pd.DataFrame()
    for seed in args.seeds:
        for arm in args.arms:
            if not runs.empty and ((runs.arm == arm) & (runs.seed == seed)).any():
                continue
            print(f"\n== alert {arm} seed {seed}", flush=True)
            train = w3.train_arm(arm, seed, states, source, args.max_episodes, clinician=clinician)
            agent, _ = RetentionPPOAgent.load_checkpoint(w3.CHECKPOINTS / f"{arm}_s{seed}.pt", device="cpu")
            new = [{"arm": arm, "seed": seed, "source": source.name, **train, **ev}
                   for ev in evaluate_alert(agent, states, clinicians)]
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in new[0].items()}, flush=True)
            runs = pd.concat([runs, pd.DataFrame(new)], ignore_index=True)
            runs.to_csv(path, index=False)
    print("\n", runs.groupby(["clinician", "arm"])[["mean_return", "sensitivity", "false_alarm_rate",
                                                   "attend_rate", "val_at_1000"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
