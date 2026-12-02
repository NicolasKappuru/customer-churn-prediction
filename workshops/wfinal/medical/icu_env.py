"""ICU alert MDP: the wfinal retention game moved to the PhysioNet 2012 ICU.

Mapping with wfinal (KKBox):

    customer                -> ICU stay (first 48 h)
    churn                   -> in-hospital death
    retention offer         -> alert / escalation to the care team (6 actions, same
                               index order as ACTION_DEFINITIONS, "do nothing" = 5)
    customer accepts offer  -> clinician attends the alert (fixed probability per
                               action, reduced by alarm fatigue = static customer)
    judge XGBoost p(churn)  -> W1 XGBoost p(death) at the decision hour
    W2 trajectory / W4 z    -> W2 GRU risk and its change / W4 AE latent code

One decision every 6 h (8 turns, as the KKBox episodes). The agent never changes
the patient: the reward comes from what really happened to the patient, so no
causal effect of an action is invented.

Reward of one step (action a at decision k = 0..7, hour h):
    - cost(a)                                   every alert has a burden (survivor or not)
    + [benefit(L) - benefit(L_prev)] * (1 - k/8) if the patient dies, the alert is attended,
                                                 its level L raises the highest attended
                                                 level L_prev and h is before death
    - MISS_PENALTY                              at the end, for a death that never reached a
                                                 physician review (level >= DETECT_LEVEL)
Costs are set so that escalating pays off only above a clinically sensible risk: a
physician review is worth it when p(death) x (0.7 + MISS_PENALTY) > 0.30, i.e. p > ~0.18,
and the rapid response team when p > ~0.25. Escalating every patient (the degenerate
"alert everyone" policy) is then worse than waiting.
The episode ends after hour 48, when the patient dies (deadline) or when the rapid
response team takes over (action 4 attended).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from icu_state import DECISION_HOURS


@dataclass(frozen=True)
class AlertAction:
    name: str
    level: int          # escalation level (0 = wait)
    cost: float         # burden of raising it (staff time, alarm fatigue)
    benefit: float      # value of having reached this level for a patient who dies
    attend: float       # probability that the care team acts on it


# Same order of intensity as wfinal ACTION_DEFINITIONS; index 5 = "Do nothing" in both.
ALERT_ACTIONS = (
    AlertAction("Passive chart flag",              1, 0.010, 0.10, 0.40),  # 0 <- Send content re-engagement
    AlertAction("Increase vital-sign frequency",   2, 0.030, 0.25, 0.70),  # 1 <- Reactivate dormant listener
    AlertAction("Order extra labs (lactate, ABG)", 3, 0.060, 0.40, 0.80),  # 2 <- Trend recovery push
    AlertAction("Attending physician review",      4, 0.300, 0.70, 0.85),  # 3 <- Completion booster
    AlertAction("Rapid response / ICU consult",    5, 0.500, 1.00, 0.95),  # 4 <- Listening intensifier
    AlertAction("Wait",                            0, 0.000, 0.00, 1.00),  # 5 <- Do nothing
)
WAIT = 5
RAPID_RESPONSE = 4
DETECT_LEVEL = 4          # a death counts as detected once a physician review is attended
MISS_PENALTY = 1.0
FATIGUE = 0.85            # attend probability x FATIGUE^(alerts already raised in the stay)
N_DECISIONS = len(DECISION_HOURS)


class ICUAlertEnv:
    """One episode = one ICU stay of ``indices``; observation = [risk, trajectory, context, z]."""

    def __init__(self, states: dict[str, np.ndarray], indices: np.ndarray, seed: int = 0,
                 clinician=None) -> None:
        """``clinician``: None = static clinician (fixed attend probability with alarm
        fatigue, wfinal "static" customer); an ``icu_clinician.AgentClinician`` = the
        trained clinician agent decides (wfinal "agent" customer)."""
        self.s = states
        self.clinician = clinician
        self.indices = np.asarray(indices)
        self.rng = np.random.default_rng(seed)
        self.z_dim = states["z"].shape[2]
        self.n_observation = 9 + self.z_dim
        self.n_actions = len(ALERT_ACTIONS)
        self.stay: int = -1

    # -- episode ----------------------------------------------------------------
    def reset(self, stay: int | None = None, rng_seed: int | None = None) -> np.ndarray:
        """Start a stay (random from ``indices`` if None). ``rng_seed`` fixes the clinician's
        responses, so two policies can be compared on the same draws."""
        self.stay = int(self.rng.choice(self.indices)) if stay is None else int(stay)
        self.ep_rng = self.rng if rng_seed is None else np.random.default_rng(rng_seed)
        self.k = 0
        self.best_level = 0
        self.n_alerts = 0
        self.last_attended = 0.0
        self.first_detect_hour: float | None = None
        self.n_attended = 0
        self.actions: list[int] = []
        return self._observation()

    def valid_actions(self) -> list[int]:
        return list(range(self.n_actions))

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        a = ALERT_ACTIONS[action]
        i, hour = self.stay, DECISION_HOURS[self.k]
        died = bool(self.s["y"][i])
        alive_now = hour <= self.s["deadline"][i]
        reward = -a.cost
        attended = False
        if action != WAIT:
            if self.clinician is None:
                p_attend = a.attend * FATIGUE ** self.n_alerts
            else:
                p_attend = self.clinician.attend_probability(self.s, i, self.k, action, self.n_alerts)
            attended = bool(self.ep_rng.random() < p_attend)
            self.n_alerts += 1
            self.n_attended += int(attended)
        if attended and a.level > self.best_level:
            if died and alive_now:
                prev = 0.0 if self.best_level == 0 else _benefit_of_level(self.best_level)
                reward += (a.benefit - prev) * (1.0 - self.k / N_DECISIONS)
            self.best_level = a.level
            if a.level >= DETECT_LEVEL and self.first_detect_hour is None:
                self.first_detect_hour = float(hour)
        self.last_attended = float(attended)
        self.actions.append(action)
        self.k += 1

        terminated = (self.k >= N_DECISIONS
                      or (attended and action == RAPID_RESPONSE)
                      or (died and self.k < N_DECISIONS and DECISION_HOURS[self.k] > self.s["deadline"][i]))
        if terminated and died and self.first_detect_hour is None:
            reward -= MISS_PENALTY
        info = {"attended": attended, "hour": hour}
        obs = np.zeros(self.n_observation, np.float32) if terminated else self._observation()
        return obs, float(reward), terminated, info

    def outcome(self) -> dict:
        """Clinical summary of the finished episode."""
        i = self.stay
        died = bool(self.s["y"][i])
        detected = self.first_detect_hour is not None
        return {
            "record_id": int(self.s["record_id"][i]), "died": int(died), "detected": int(detected),
            "detect_hour": self.first_detect_hour if detected else np.nan,
            "lead_hours": (float(self.s["deadline"][i]) - self.first_detect_hour) if died and detected else np.nan,
            "n_alerts": self.n_alerts, "n_attended": self.n_attended, "best_level": self.best_level, "n_steps": len(self.actions),
            "actions": "".join(str(x) for x in self.actions),
        }

    # -- observation ----------------------------------------------------------------
    def _observation(self) -> np.ndarray:
        i, k = self.stay, self.k
        # risks as log-odds / 4 (about [-2, 1]): most stays have p < 0.1, where raw
        # probabilities are too compressed for the threshold around 0.2 that matters
        p_xgb, p_gru = _logit(self.s["p_xgb"][i]) / 4.0, _logit(self.s["p_gru"][i]) / 4.0
        prev = max(k - 1, 0)
        obs = [
            p_xgb[k],                          # judge risk (as p_churn)
            p_gru[k], p_gru[k] - p_gru[prev],  # W2 trajectory: level + direction
            p_xgb[k] - p_xgb[prev],
            DECISION_HOURS[k] / 48.0,          # context of the episode
            self.best_level / 5.0,
            self.n_alerts / N_DECISIONS,
            self.last_attended,
            float(self.n_alerts > 0),
        ]
        return np.concatenate([np.asarray(obs, np.float32), self.s["z"][i, k]]).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _benefit_of_level(level: int) -> float:
    return next(a.benefit for a in ALERT_ACTIONS if a.level == level)
