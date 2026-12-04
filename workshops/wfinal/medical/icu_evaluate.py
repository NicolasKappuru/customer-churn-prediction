"""Evaluation of alert policies on the ICU alert MDP + clinical reference policies.

Every policy is run once per stay of a split, with the clinician's responses drawn
from a seed fixed per stay (``rng_seed = RecordID``), so all policies are compared
on the same draws (paired evaluation, as the permutation test of wfinal).

Metrics:
    mean_return        mean episode reward (the RL objective)
    sensitivity        deaths that reached a physician review before death
    false_alarm_rate   survivors that were escalated to a physician review
    ppv                deaths among escalated stays
    alerts_per_stay    alerts raised per stay (alarm burden)
    median_lead_hours  hours between the first physician review and death (detected deaths)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from icu_env import DETECT_LEVEL, N_DECISIONS, WAIT, ICUAlertEnv

# policy(obs, env) -> action
Policy = Callable[[np.ndarray, ICUAlertEnv], int]


def run_policy(policy: Policy, states: dict, indices: np.ndarray, clinician=None) -> pd.DataFrame:
    env = ICUAlertEnv(states, indices, clinician=clinician)
    rows = []
    for stay in indices:
        obs = env.reset(stay=int(stay), rng_seed=int(states["record_id"][stay]))
        total, done = 0.0, False
        while not done:
            obs, reward, done, _ = env.step(policy(obs, env))
            total += reward
        rows.append({**env.outcome(), "return": total})
    return pd.DataFrame(rows)


def metrics(episodes: pd.DataFrame) -> dict[str, float]:
    died = episodes["died"] == 1
    escalated = episodes["detected"] == 1
    return {
        "mean_return": float(episodes["return"].mean()),
        "sensitivity": float(escalated[died].mean()),
        "false_alarm_rate": float(escalated[~died].mean()),
        "ppv": float(died[escalated].mean()) if escalated.any() else float("nan"),
        "alerts_per_stay": float(episodes["n_alerts"].mean()),
        "attend_rate": float(episodes["n_attended"].sum() / max(episodes["n_alerts"].sum(), 1)),
        "median_lead_hours": float(episodes.loc[died & escalated, "lead_hours"].median()),
    }


# -- reference policies ---------------------------------------------------------------

def wait_policy(obs, env) -> int:
    return WAIT


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs, env: int(rng.integers(env.n_actions))


def threshold_policy(score: str, tau: float, action: int = 3) -> Policy:
    """Escalate with ``action`` the first time the risk score reaches ``tau``, else wait.

    ``p_xgb``: the W1 XGBoost risk at the current hour (the usual "alert when the model
    fires" rule). ``p_saps``: SAPS-I risk, only available from hour 24 (it uses the
    worst values of the first day).
    """
    def policy(obs, env) -> int:
        if env.best_level >= DETECT_LEVEL:
            return WAIT
        if score == "p_saps":
            if env.k < 3:
                return WAIT
            value = env.s["p_saps"][env.stay]
        else:
            value = env.s[score][env.stay, env.k]
        return action if value >= tau else WAIT
    return policy


def tune_threshold(score: str, states: dict, indices: np.ndarray) -> float:
    """Threshold with the best mean return on ``indices`` (the W6 ``tune`` split)."""
    values = states[score][indices] if states[score].ndim == 1 else states[score][indices].max(axis=1)
    grid = np.unique(np.quantile(values, np.linspace(0.50, 0.99, 50)))
    returns = [run_policy(threshold_policy(score, t), states, indices)["return"].mean() for t in grid]
    return float(grid[int(np.argmax(returns))])


def agent_policy(agent) -> Policy:
    return lambda obs, env: agent.select_action(obs, env.valid_actions(), deterministic=True)[0]


def reference_policies(states: dict) -> dict[str, Policy]:
    tune = np.flatnonzero(states["split"] == "tune")
    return {
        "wait": wait_policy,
        "random": random_policy(0),
        "xgb_threshold": threshold_policy("p_xgb", tune_threshold("p_xgb", states, tune)),
        "saps_threshold": threshold_policy("p_saps", tune_threshold("p_saps", states, tune)),
    }


__all__ = ["run_policy", "metrics", "reference_policies", "agent_policy", "N_DECISIONS"]
