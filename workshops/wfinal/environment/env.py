"""Gymnasium environment for KKBox customer retention."""

from __future__ import annotations

import io
import os
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import pandas as pd

from constants import ACTION_DEFINITIONS, N_OBSERVATION, DO_NOTHING_ACTION, DEEP_FEATURES, RAW_MODE
from actions_manager import ActionsManager
from supervised_model.customer_selector import CustomerSelector
from supervised_model.preprocessor_customer_data import PreprocessorCustomerData
from supervised_model.supervised_model import SupervisedModel
from acceptance import StaticAcceptance, CustomerAgentAcceptance
from customer_utility import CustomerUtility


class KKBoxRetentionEnv(gym.Env):
    """Gymnasium environment for KKBox customer retention.

    Each episode corresponds to up to 3 turns with one churned customer.
    The agent selects retention actions; the reward per turn is the reduction in
    predicted churn probability, discounted by action cost.

    Action space:  Discrete(7)
        0 — Send auto-renewal reminder
        1 — Offer loyalty renewal with discount
        2 — Send content re-engagement
        3 — Offer downgrade to 99 NTD plan
        4 — Recover cancelled subscription
        5 — Win-back inactive listener
        6 — Do nothing

    Observation space: Box(shape=(N_OBSERVATION,), dtype=float32)
        [raw block] + [churn probability] + [deep blocks], set by constants.py:
        - raw block (WFINAL_RAW): the 48 XGBoost features as computed (raw,
          default: 48 + 1 = 49), after the W4 preprocessing (norm), or absent (none).
        - "trajectory" (WFINAL_DEEP): W2 weekly-LSTM trajectory of the week
          after the cutoff, level (exp_active_days, exp_log_secs, exp_log_songs)
          and direction (delta_active_days, delta_log_secs vs the last week).
        - "latent" (WFINAL_DEEP): mu of the W4 customer VAE.
        Deep blocks are recomputed after an accepted action, so the next state
        shows how the action moved the customer. ``info`` adds the trajectory
        and its shape (trajectory_group) and the VAE segment, before and after.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        render_mode: str | None = None,
        render_delay: float = 2.0,
        customer_mode: str = "static",
        customer_checkpoint: str | Path = "checkpoints/customer_agent_ppo.pt",
        pool_size: int = 1500,
    ) -> None:
        super().__init__()
        self.customer_selector = CustomerSelector(sample_size=pool_size)
        self.preprocessor_customer_data = PreprocessorCustomerData()
        self.supervised_model = SupervisedModel()
        self.action_manager = ActionsManager()

        # W2: weekly trajectory forecaster (only when enabled via WFINAL_DEEP).
        self.trajectory_forecaster = None
        if "trajectory" in DEEP_FEATURES:
            from neural_network.trajectory_forecaster import TrajectoryForecaster, trajectory_group
            # WFINAL_TRAJ_CKPT swaps the forecaster checkpoint (W5 ablation: LSTM trained with GAN users).
            traj_ckpt = os.environ.get("WFINAL_TRAJ_CKPT")
            self.trajectory_forecaster = TrajectoryForecaster(traj_ckpt) if traj_ckpt else TrajectoryForecaster()
            self._trajectory_group = trajectory_group
        # W4: customer VAE (mu for "latent", W4 preprocessing for WFINAL_RAW=norm).
        self.customer_encoder = None
        if "latent" in DEEP_FEATURES or RAW_MODE == "norm":
            from neural_network.customer_encoder import CustomerEncoder
            self.customer_encoder = CustomerEncoder()
        # Per pool customer: {"trajectory": array | None, "encoding": dict | None}.
        self._deep_cache: list[dict] | None = None
        self.deep_before: dict = {"trajectory": None, "encoding": None}
        self.deep_after: dict = {"trajectory": None, "encoding": None}
        self.trajectory_before: np.ndarray | None = None
        self.trajectory_after: np.ndarray | None = None

        self.customer_data: dict | None = None
        self.probability_churn_before: float = 0.0
        self.probability_churn_after: float = 0.0
        self.turn: int = 0
        self.accepted_actions: set[int] = set()
        self.n_rejections: int = 0

        # Observation cache: list of (observation, churn_probability) per pool index.
        # Auto-rebuilt whenever the pool size changes (e.g. after train/val split).
        self._obs_cache: list[tuple[np.ndarray, float]] | None = None
        # Features cache: pd.Series per pool customer — avoids re-preprocessing on every step.
        self._features_series_cache: list | None = None
        self._current_pool_idx: int = 0

        self._rng = np.random.default_rng()
        self._customer_utility = CustomerUtility(self.action_manager)

        if customer_mode == "static":
            self._acceptance_policy = StaticAcceptance(self.action_manager)
        elif customer_mode == "agent":
            self._acceptance_policy = CustomerAgentAcceptance(customer_checkpoint, self.action_manager)
        else:
            raise ValueError(f"customer_mode must be 'static' or 'agent', got '{customer_mode}'.")

        self.render_mode = render_mode
        self._render_delay = render_delay
        self._bridge = None
        if render_mode == "human" and not self._display_available():
            warnings.warn(
                "render_mode='human' requested but no display found "
                "(DISPLAY/WAYLAND_DISPLAY not set). Rendering disabled. "
                "Use 'export DISPLAY=:0' or 'ssh -X' to enable it.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.action_space = spaces.Discrete(len(ACTION_DEFINITIONS))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(N_OBSERVATION,),
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        pool = self.customer_selector._pool
        if self._obs_cache is None or len(self._obs_cache) != len(pool):
            self._build_obs_cache()

        # Open window only after cache is ready — avoids a frozen black screen
        # during the multi-minute preprocessing step that builds the cache.
        if self._bridge is None and self.render_mode == "human" and self._display_available():
            from render.bridge import KKBoxRenderBridge
            self._bridge = KKBoxRenderBridge(render_delay=self._render_delay)

        idx = int(self.np_random.integers(0, len(pool)))
        self._current_pool_idx = idx
        self.customer_data = pool[idx]
        observation, self.probability_churn_before = self._obs_cache[idx]
        self.deep_before = self._deep_cache[idx]
        self.trajectory_before = self.deep_before["trajectory"]
        self.turn = 0
        self.accepted_actions = set()
        self.n_rejections = 0

        if self._bridge is not None:
            with redirect_stdout(io.StringIO()):
                features_df = self.preprocessor_customer_data.preprocess_customer(self.customer_data)
            self._bridge.on_reset(
                features=dict(features_df.iloc[0]),
                churn_prob=self.probability_churn_before,
            )

        return observation, {}

    def _build_obs_cache(self) -> None:
        pool = self.customer_selector._pool
        frames, probs = [], []
        for customer in pool:
            with redirect_stdout(io.StringIO()):
                features = self.preprocessor_customer_data.preprocess_customer(customer)
                probs.append(float(self.supervised_model.predict_probability(features)))
            frames.append(features)
        # Deep models run once on the whole pool (batched).
        trajectories = self._forecast_pool(pool)
        encodings = self._encode(pd.concat(frames, ignore_index=True))
        deep = [{"trajectory": None if trajectories is None else trajectories[i],
                 "encoding": None if encodings is None else {k: v[i] for k, v in encodings.items()}}
                for i in range(len(pool))]
        self._obs_cache = [(self._make_observation(f, p, d), p) for f, p, d in zip(frames, probs, deep)]
        self._features_series_cache = [f.iloc[0] for f in frames]
        self._deep_cache = deep

    # ------------------------------------------------------------------
    # Observation assembly (XGBoost features + churn prob + deep features)
    # ------------------------------------------------------------------

    def _forecast_pool(self, pool: list[dict]) -> np.ndarray | None:
        """Batch W2 forecasts for the whole pool, or None when disabled."""
        if self.trajectory_forecaster is None:
            return None
        sequences = np.stack([self.trajectory_forecaster.build_sequence(c) for c in pool])
        return self.trajectory_forecaster.forecast_from_sequences(sequences)

    def _forecast(self, customer: dict) -> np.ndarray | None:
        if self.trajectory_forecaster is None:
            return None
        return self.trajectory_forecaster.forecast(customer)

    def _encode(self, features_df) -> dict | None:
        """W4 VAE on a DataFrame of 48-feature rows: mu, norm, segment (or None when disabled)."""
        if self.customer_encoder is None:
            return None
        return self.customer_encoder.encode(features_df)

    def _deep_state(self, customer: dict, features_df) -> dict:
        enc = self._encode(features_df)
        return {"trajectory": self._forecast(customer),
                "encoding": None if enc is None else {k: v[0] for k, v in enc.items()}}

    @staticmethod
    def _make_observation(features, churn_probability: float, deep: dict) -> np.ndarray:
        """[raw block] + [p_churn] + [deep blocks in WFINAL_DEEP order]."""
        parts = []
        if RAW_MODE == "raw":
            parts.append(features.to_numpy(dtype=np.float32).flatten())
        elif RAW_MODE == "norm":
            parts.append(np.asarray(deep["encoding"]["norm"], dtype=np.float32))
        parts.append(np.array([churn_probability], dtype=np.float32))
        for block in DEEP_FEATURES:
            if block == "trajectory":
                parts.append(np.asarray(deep["trajectory"], dtype=np.float32))
            elif block == "latent":
                parts.append(np.asarray(deep["encoding"]["mu"], dtype=np.float32))
        return np.concatenate(parts)

    def get_valid_actions(self) -> list[int]:
        """Return valid actions for the current customer state."""
        return self.action_manager.get_valid_actions(self.customer_data)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if action == DO_NOTHING_ACTION:
            accepted = False
        else:
            if self._features_series_cache is not None:
                features_row = self._features_series_cache[self._current_pool_idx]
            else:
                with redirect_stdout(io.StringIO()):
                    features_row = self.preprocessor_customer_data.preprocess_customer(
                        self.customer_data
                    ).iloc[0]
            accepted = self._acceptance_policy.decide(
                self.customer_data,
                features_row,
                action,
                self.turn,
                self.n_rejections,
                self._rng,
                customer_data=self.customer_data,
            )

        return self.step_with_decision(action, accepted)

    def step_with_decision(self, action: int, accepted: bool) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute a step given a pre-determined accept/reject decision."""
        customer_before = self.customer_data

        if action == DO_NOTHING_ACTION or not accepted:
            action_cost = 0.0
        else:
            self.customer_data, action_cost = self.action_manager.apply_effect(
                self.customer_data, action
            )

        if self.customer_data is customer_before:
            # No state change — reuse cached observation and churn probability
            self.probability_churn_after = self.probability_churn_before
            self.deep_after = self.deep_before
            observation = self._obs_cache[self._current_pool_idx][0]
            new_features_for_bridge = None
        else:
            with redirect_stdout(io.StringIO()):
                customer_features = self.preprocessor_customer_data.preprocess_customer(
                    self.customer_data
                )
            self.probability_churn_after = float(
                self.supervised_model.predict_probability(customer_features)
            )
            self.deep_after = self._deep_state(self.customer_data, customer_features)
            observation = self._make_observation(
                customer_features, self.probability_churn_after, self.deep_after
            )
            new_features_for_bridge = customer_features

        prob_before_this_step = self.probability_churn_before
        churn_disminution = self.probability_churn_before - self.probability_churn_after
        reward = churn_disminution * (1 - action_cost)
        self.probability_churn_before = self.probability_churn_after

        # Customer reward: utility if accepted, else 0.0
        if accepted and action != DO_NOTHING_ACTION:
            customer_reward = self._customer_utility.utility(action, customer_before)
        else:
            customer_reward = 0.0

        self.turn += 1
        terminated = True
        truncated = False

        info = {
            "probability_before": prob_before_this_step,
            "probability_after": self.probability_churn_after,
            "action": action,
            "action_cost": action_cost,
            "accepted": accepted,
            "turn": self.turn,
            "valid_actions": [],
            "customer_reward": customer_reward,
        }
        self.trajectory_after = self.deep_after["trajectory"]
        if self.trajectory_forecaster is not None:
            info["trajectory_before"] = self.trajectory_before
            info["trajectory_after"] = self.trajectory_after
            info["trajectory_group_before"] = self._trajectory_group(self.trajectory_before)
            info["trajectory_group_after"] = self._trajectory_group(self.trajectory_after)
        if self.customer_encoder is not None:
            info["segment_before"] = int(self.deep_before["encoding"]["segment"])
            info["segment_after"] = int(self.deep_after["encoding"]["segment"])
        self.deep_before = self.deep_after
        self.trajectory_before = self.trajectory_after

        if self._bridge is not None:
            if new_features_for_bridge is not None:
                display_features = dict(new_features_for_bridge.iloc[0])
            elif self._features_series_cache is not None:
                display_features = self._features_series_cache[self._current_pool_idx].to_dict()
            else:
                display_features = {}
            self._bridge.on_step(
                new_features=display_features,
                new_churn=float(self.probability_churn_after),
                action=action,
                reward=float(reward),
                accepted=accepted,
            )

        return observation, reward, terminated, truncated, info

    def render(self) -> bool:
        """Pump pygame events and redraw. Returns False when the window is closed."""
        if self._bridge is not None:
            return self._bridge.tick()
        return True

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
        super().close()

    @staticmethod
    def _display_available() -> bool:
        if sys.platform == "win32":
            return True
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False
        import subprocess
        try:
            result = subprocess.run(
                ["xdpyinfo"],
                capture_output=True,
                timeout=2,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
