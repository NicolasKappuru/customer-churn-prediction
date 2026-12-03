"""Shared helpers for the src/ entry points of the final project.

The code of the final project lives in workshops/wfinal (its scripts load the
checkpoints of workshops w1-w6 by relative path). The src/ layer required by the
project brief (src/agents, src/environment, src/train.py, src/evaluate.py) is a
thin front-end over that folder: it sets the observation variant through the
WFINAL_* environment variables and calls the scripts from workshops/wfinal.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WFINAL = REPO / "workshops" / "wfinal"

# Observation variants of the retention agent (same table as experiments/run_ablation.py).
VARIANTS: dict[str, tuple[str, str]] = {
    "1_baseline":      ("raw", ""),
    "2_baseline_norm": ("norm", ""),
    "3_baseline_traj": ("raw", "trajectory"),
    "4_baseline_vae":  ("raw", "latent"),
    "5_baseline_dl":   ("raw", "trajectory,latent"),
    "6_dl_only":       ("none", "trajectory,latent"),
    "7_norm_dl":       ("norm", "trajectory,latent"),
    "8_dl_only_w5":    ("none", "trajectory,latent"),
}


def add_wfinal_to_path() -> None:
    """Make the wfinal packages importable the way its own scripts import them."""
    for path in (WFINAL, WFINAL / "environment", WFINAL / "agent", WFINAL / "train"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def variant_env(variant: str | None, seed: int | None = None, extra_tag: str = "") -> dict:
    """Environment variables that select an observation variant and tag its checkpoints."""
    env = dict(os.environ, MPLBACKEND=os.environ.get("MPLBACKEND", "Agg"), PYTHONUNBUFFERED="1")
    if variant is not None:
        raw, deep = VARIANTS[variant]
        env["WFINAL_RAW"], env["WFINAL_DEEP"] = raw, deep
        tag = "_w5" if variant == "8_dl_only_w5" else ""
        env["WFINAL_TAG_SUFFIX"] = tag + extra_tag + (f"_s{seed}" if seed is not None else "")
        env.pop("WFINAL_TRAJ_CKPT", None)
        if variant == "8_dl_only_w5":
            env["WFINAL_TRAJ_CKPT"] = str(WFINAL / "deep_models" / "artifacts" / "weekly_trajectory"
                                          / "weekly_lstm_w5.pt")
    return env


def retention_checkpoint(algo: str, customer: str, variant: str, seed: int) -> Path:
    """Checkpoint path written by train/retention_train_<algo>.py for this run."""
    raw, deep = VARIANTS[variant]
    tag = "" if raw == "raw" else f"_{raw}"
    tag += "".join(f"_{d}" for d in deep.split(",") if d)
    tag += ("_w5" if variant == "8_dl_only_w5" else "") + f"_s{seed}"
    mode = "customer" if customer == "agent" else "static"
    return WFINAL / "checkpoints" / f"retention_agent_{algo}{tag}_{mode}.pt"


def run(script: str | list[str], args: list[str], env: dict | None = None) -> int:
    """Run a wfinal script (path relative to workshops/wfinal) or module (['-m', name])."""
    target = script if isinstance(script, list) else [script]
    cmd = [sys.executable, *target, *args]
    print("$ (workshops/wfinal)", " ".join(cmd[1:]), flush=True)
    return subprocess.call(cmd, cwd=WFINAL, env=env or dict(os.environ))
