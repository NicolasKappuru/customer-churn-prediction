"""Check that the env builds the same W2 inputs as the v6 export.

For pool customers that are also in the W2 February export (manual segment,
cutoff 2017-01-31) compare, channel by channel, the 90-day tensor built by
``TrajectoryForecaster.build_sequence`` from the raw customer dict with the
exported row, then compare the forecasts made from both.

Run:  python workshops/wfinal/environment/neural_network/check_trajectory_inputs.py
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ENV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV_DIR))

from neural_network.trajectory_forecaster import (  # noqa: E402
    TrajectoryForecaster, weekly_features, _V6_CHANNELS, TRAJECTORY_NAMES, trajectory_group,
)
from supervised_model.customer_selector import CustomerSelector  # noqa: E402

EXPORT = ENV_DIR.parents[1] / "w2" / "export-sequential-v6-manual"


def main() -> None:
    with redirect_stdout(io.StringIO()):
        pool = CustomerSelector()._pool
    if "msno" not in pool[0]:
        raise SystemExit("Pool has no 'msno' key: rebuild it (delete wfinal/data/pool_users/*.pkl).")

    labels = pd.read_parquet(EXPORT / "labels_train_feb.parquet")
    row_of = dict(zip(labels["msno"], labels["row"]))
    matched = [(c, row_of[c["msno"]]) for c in pool if c["msno"] in row_of]
    print(f"Pool customers: {len(pool)} | in W2 Feb manual export: {len(matched)}")
    if not matched:
        raise SystemExit("No overlap with the export; nothing to compare.")

    export = np.load(EXPORT / "seq_lstm_train_feb.npy", mmap_mode="r")
    fc = TrajectoryForecaster()
    env_seq = np.stack([fc.build_sequence(c) for c, _ in matched])
    exp_seq = np.stack([np.asarray(export[r], dtype=np.float32) for _, r in matched])

    # The export is float16: allow its rounding error.
    tol = 2e-2
    print("\nMax |env - export| per channel (day level):")
    ok = True
    for i, name in enumerate(_V6_CHANNELS):
        diff = np.abs(env_seq[:, :, i] - exp_seq[:, :, i])
        bad_users = int((diff.max(axis=1) > tol * np.maximum(1.0, np.abs(exp_seq[:, :, i]).max(axis=1))).sum())
        ok &= bad_users == 0
        print(f"  {name:20s} max={diff.max():.4f}  users off={bad_users}/{len(matched)}")

    wf_env, wf_exp = weekly_features(env_seq), weekly_features(exp_seq)
    print(f"\nWeekly features: max |diff| = {np.abs(wf_env - wf_exp).max():.4f}")

    f_env = fc.forecast_from_sequences(env_seq)
    f_exp = fc.forecast_from_sequences(exp_seq)
    print("Forecast max |diff|: " + ", ".join(
        f"{n}={np.abs(f_env[:, k] - f_exp[:, k]).max():.4f}" for k, n in enumerate(TRAJECTORY_NAMES)))
    print("\nForecast summary over the pool (env inputs):")
    all_f = fc.forecast_from_sequences(np.stack([fc.build_sequence(c) for c in pool]))
    print(pd.DataFrame(all_f, columns=TRAJECTORY_NAMES).describe().round(3).to_string())
    groups = pd.Series([trajectory_group(t) for t in all_f]).value_counts()
    print("\nTrajectory shapes over the pool:\n" + groups.to_string())
    print("\nRESULT:", "OK" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
