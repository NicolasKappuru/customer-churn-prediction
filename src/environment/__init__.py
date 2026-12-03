"""Environments of the final project (re-exported from workshops/wfinal/environment).

    KKBoxRetentionEnv   the two-agent game: the retention agent acts, the acceptance
                        policy (static customer or customer agent) answers, the
                        Workshop 1 judge scores the customer before and after
    CustomerEnv         the customer agent's training environment (one offer per episode)
    StaticAcceptance, CustomerAgentAcceptance   the two interchangeable customers

Example (from the repository root, variant 6 = W2 trajectory + W4 code):
    import os, sys
    os.environ["WFINAL_RAW"], os.environ["WFINAL_DEEP"] = "none", "trajectory,latent"
    sys.path.insert(0, "src")
    from environment import KKBoxRetentionEnv
    env = KKBoxRetentionEnv(customer_mode="agent")
    obs, _ = env.reset(seed=0)

The KKBox data and the customer pool must be prepared first (README.md, "Data").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _wfinal import WFINAL, add_wfinal_to_path  # noqa: E402

add_wfinal_to_path()

# This package and workshops/wfinal/environment share the name "environment", and the
# wfinal code imports "environment.constants", "environment.env", ... Pointing this
# package at the wfinal folder makes both resolve to the same modules.
__path__.append(str(WFINAL / "environment"))  # noqa: F821

from .env import KKBoxRetentionEnv  # noqa: E402
from .customer_env import CustomerEnv  # noqa: E402
from .acceptance import AcceptancePolicy, CustomerAgentAcceptance, StaticAcceptance  # noqa: E402

__all__ = ["KKBoxRetentionEnv", "CustomerEnv", "AcceptancePolicy", "StaticAcceptance", "CustomerAgentAcceptance"]
