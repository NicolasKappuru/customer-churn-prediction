"""Clinician agent of the ICU multi-agent system: the wfinal *customer agent* moved to the ICU.

wfinal (KKBox)                               ICU
--------------------------------------------------------------------------------------
customer decides accept / reject an offer   clinician decides attend / ignore an alert
is_favorable(offer, customer): rules on      is_justified(alert, patient): rules on the
  the customer's logs                          risk the clinician sees and the patient
utility: accept favorable +GAIN,             same utility and same constants: attend a
  accept unfavorable -LOSS, reject            justified alert +GAIN, an unjustified one
  favorable -REJECT_PENALTY, reject           -LOSS (wasted time), ignore a justified one
  unfavorable +REJECT_BONUS, noise 0.1        -REJECT_PENALTY, ignore an unjustified one
                                              +REJECT_BONUS, noise 0.1
observation 58 = 48 customer features +      observation 58 = 48 patient values + 5 alert
  5 offer one-hot + 5 context                 one-hot + 5 context  (same layout, so the
                                              wfinal CustomerPPOAgent is reused unchanged)

The clinician never sees the outcome: "justified" is a clinical judgement on the data
available at the decision hour (model risk, its trend, lactate recency, GCS).
"""
from __future__ import annotations

import os

import numpy as np

from icu_state import CLIN_COLS, DECISION_HOURS

N_ALERTS = 5                    # alert actions 0..4 (5 = wait is never sent to the clinician)
PATIENT_BLOCK = 48              # = wfinal _CUSTOMER_FEAT_END
OBS_SIZE = PATIENT_BLOCK + 10   # = wfinal CUSTOMER_OBS_SIZE

# wfinal environment/constants.py, unchanged (the utility is part of what is transferred)
CUSTOMER_GAIN = (0.3, 0.4, 0.4, 0.3, 0.3)
CUSTOMER_LOSS = (0.1, 0.2, 0.2, 0.1, 0.1)
REJECT_PENALTY = 0.10
REJECT_BONUS = 0.01
NOISE_STD = 0.10

# Ablation: WFINAL_CLIN_NOFLAG=1 zeroes the "justified" indicator in the observation, so
# the clinician must infer it from the patient values (tests whether the transfer is
# only the KKBox habit of reading is_favorable at the same input position).
HIDE_JUSTIFIED = os.environ.get("WFINAL_CLIN_NOFLAG", "0") == "1"

_LACT_HSL = CLIN_COLS.index("Lactate_hours_since_last")
_GCS = CLIN_COLS.index("GCS_last")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def is_justified(states: dict, i: int, k: int, alert: int) -> bool:
    """Clinical rule for each alert (the analogue of ActionsManager.is_favorable)."""
    p = float(states["p_xgb"][i, k])
    rising = k > 0 and p > float(states["p_xgb"][i, k - 1])
    if alert == 0:      # passive chart flag: risk is rising
        return rising and p >= 0.05
    if alert == 1:      # more frequent vital signs: moderate risk
        return p >= 0.10
    if alert == 2:      # extra labs: risk and no lactate in the last 12 h
        return p >= 0.15 and float(states["clin"][i, k, _LACT_HSL]) >= 12
    if alert == 3:      # attending physician review
        return p >= 0.20
    if alert == 4:      # rapid response: high risk or coma
        gcs = float(states["clin"][i, k, _GCS])
        return p >= 0.40 or (not np.isnan(gcs) and gcs <= 8)
    return False


def observation(states: dict, i: int, k: int, alert: int, n_alerts: int) -> np.ndarray:
    prev = max(k - 1, 0)
    lx, lg = _logit(states["p_xgb"][i]) / 4.0, _logit(states["p_gru"][i]) / 4.0
    patient = np.concatenate([
        [lx[k], lg[k], lg[k] - lg[prev], lx[k] - lx[prev], DECISION_HOURS[k] / 48.0],  # 5
        states["z"][i, k],                                                             # 16
        states["clin_norm"][i, k],                                                     # 26
        [n_alerts / len(DECISION_HOURS)],                                              # 1
    ])
    one_hot = np.zeros(N_ALERTS, np.float32)
    one_hot[alert] = 1.0
    context = [
        0.0 if HIDE_JUSTIFIED else float(is_justified(states, i, k, alert)),  # is_favorable
        min(float(states["clin"][i, k, _LACT_HSL]) / 48.0, 1.0),        # days_since_last_log
        float(states["lab_recent"][i, k]),                              # has_jan_activity
        float(k > 0 and states["p_xgb"][i, k] > states["p_xgb"][i, prev]),  # is_declining
        DECISION_HOURS[k] / 48.0,                                       # tenure
    ]
    obs = np.concatenate([patient, one_hot, context]).astype(np.float32)
    assert obs.shape == (OBS_SIZE,), obs.shape
    return obs


def utility(justified: bool, alert: int, attend: bool) -> float:
    """Noise-free clinician utility (wfinal CustomerUtility + reject penalty/bonus)."""
    if attend:
        return CUSTOMER_GAIN[alert] if justified else -CUSTOMER_LOSS[alert]
    return -REJECT_PENALTY if justified else REJECT_BONUS


class ClinicianEnv:
    """One episode = one (stay, decision hour, alert) and one attend / ignore decision
    (wfinal CustomerEnv: one customer, one offer, one accept / reject)."""

    def __init__(self, states: dict, indices: np.ndarray, seed: int = 0) -> None:
        self.s, self.indices = states, np.asarray(indices)
        self.rng = np.random.default_rng(seed)

    def sample(self, rng=None) -> tuple[int, int, int, int]:
        rng = rng or self.rng
        return (int(rng.choice(self.indices)), int(rng.integers(len(DECISION_HOURS))),
                int(rng.integers(N_ALERTS)), int(rng.integers(4)))

    def reset(self) -> np.ndarray:
        self.case = self.sample()
        return observation(self.s, *self.case)

    def step(self, action: int) -> float:
        i, k, alert, _ = self.case
        return utility(is_justified(self.s, i, k, alert), alert, action == 1) + float(
            self.rng.normal(0.0, NOISE_STD))


class AgentClinician:
    """Plugs a trained clinician agent into ICUAlertEnv (wfinal CustomerAgentAcceptance)."""

    def __init__(self, agent) -> None:
        self.agent = agent

    def attend_probability(self, states: dict, i: int, k: int, alert: int, n_alerts: int) -> float:
        return self.agent.accept_probability(observation(states, i, k, alert, n_alerts))
