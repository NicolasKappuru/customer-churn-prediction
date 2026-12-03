"""Agents of the final project (re-exported from workshops/wfinal/agent).

    RetentionDQNAgent   retention agent, Double DQN with valid-action masking
    RetentionPPOAgent   retention agent, PPO actor-critic with valid-action masking
    CustomerPPOAgent    customer agent, two-branch PPO with an acceptance floor

Example (from the repository root):
    import sys; sys.path.insert(0, "src")
    from agents import RetentionPPOAgent
    agent, meta = RetentionPPOAgent.load_checkpoint(
        "workshops/wfinal/checkpoints/retention_agent_ppo_none_trajectory_latent_s110_customer.pt")

Set WFINAL_RAW / WFINAL_DEEP before importing (see src/_wfinal.py VARIANTS) so the
observation size matches the checkpoint's variant.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _wfinal import add_wfinal_to_path  # noqa: E402

add_wfinal_to_path()

from agent.retention_agent_dqn import RetentionDQNAgent, RetentionDQNConfig  # noqa: E402
from agent.retention_agent_ppo import RetentionPPOAgent, RetentionPPOConfig  # noqa: E402
from agent.customer_agent_ppo import CustomerPPOAgent, CustomerPPOConfig  # noqa: E402

__all__ = ["RetentionDQNAgent", "RetentionDQNConfig", "RetentionPPOAgent", "RetentionPPOConfig",
           "CustomerPPOAgent", "CustomerPPOConfig"]
