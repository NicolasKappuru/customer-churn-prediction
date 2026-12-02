"""Cross-play: do retention agents trained against the customer agent exploit it?

Every retention checkpoint of the ablation (variants 6 and 7, DQN and PPO, seeds
110-114) is evaluated against BOTH customers, so each policy is seen with the
customer it was trained with (already in results/ablation) and with the other one:

    trained with \\ evaluated with     static              agent
    static                            (ablation)          cross-play
    agent                             cross-play          (ablation)

If the agent-trained policy gets the customer agent to accept more unfavourable
offers than the static-trained policy does against the SAME customer agent, the
retention agent learned to exploit the customer agent: emergent behaviour that
no rule encodes. A random policy against each customer gives the customer
agent's base error rate under uniform offers.

Run from workshops/wfinal (resumable; reuses no training, only evaluations):
    python experiments/run_crossplay.py
    python reports/crossplay_analysis.py
Outputs: evaluations/results/crossplay/<variant>/<algo>_train-<c>_eval-<c>_s<seed>{.json,_episodes.csv}
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ablation import VARIANTS, checkpoint_path  # noqa: E402

W3_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
OUT = W3_ROOT / "evaluations" / "results" / "crossplay"
LOGS = W3_ROOT / "experiments" / "logs" / "crossplay"
OTHER = {"static": "agent", "agent": "static"}


def _run(cmd: list[str], env: dict, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as fh:
        return subprocess.call(cmd, cwd=W3_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["6_dl_only", "7_norm_dl"], choices=list(VARIANTS))
    ap.add_argument("--algos", nargs="+", default=["dqn", "ppo"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[110, 111, 112, 113, 114])
    args = ap.parse_args()

    jobs = []
    for variant in args.variants:
        raw, deep = VARIANTS[variant]
        for algo in args.algos:
            for seed in args.seeds:
                for trained in ("static", "agent"):
                    jobs.append((variant, raw, deep, seed, algo, trained, OTHER[trained]))
    # random policy (no checkpoint): base acceptance errors of each customer
    raw, deep = VARIANTS[args.variants[0]]
    random_jobs = [("random", raw, deep, None, "random", "none", c) for c in ("static", "agent")]

    for i, (variant, raw, deep, seed, algo, trained, evaluated) in enumerate(random_jobs + jobs, 1):
        stem = f"{algo}_train-{trained}_eval-{evaluated}" + (f"_s{seed}" if seed is not None else "")
        out = OUT / variant / stem
        if Path(str(out) + ".json").exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)   # the permutation test writes there first
        env = dict(os.environ, WFINAL_RAW=raw, WFINAL_DEEP=deep, MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
                   WFINAL_TAG_SUFFIX=f"_s{seed}" if seed is not None else "")
        cmd = [PYTHON, "evaluations/ablation_evaluate.py", "--policy", algo, "--customer", evaluated,
               "--out", str(out)]
        if algo != "random":
            ckpt = checkpoint_path(algo, trained, raw, deep, seed)
            if not ckpt.exists():
                print(f"[{i}] missing {ckpt.name}, skipped", flush=True)
                continue
            cmd += ["--checkpoint", str(ckpt)]
        print(f"[{i}/{len(jobs) + len(random_jobs)}] {variant} {stem}", flush=True)
        if _run(cmd, env, LOGS / f"{variant}_{stem}.log") != 0:
            print(f"    FAILED (see {LOGS / f'{variant}_{stem}.log'})", flush=True)


if __name__ == "__main__":
    main()
