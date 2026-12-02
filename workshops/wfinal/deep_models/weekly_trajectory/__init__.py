"""Weekly trajectory LSTM (approach 3b): 8 weeks -> next week of listening.

Same export, split and architecture as ``trajectory_models`` (approach 3); the
input is aggregated to weeks and the target is one week (active days, log1p
listening seconds, log1p songs). Payments are not predicted.

Inputs (export, split, daily model) are read from workshops/w2; outputs go to
``wfinal/deep_models/artifacts/weekly_trajectory``.

Public API (used by wfinal/notebooks/w2_weekly_trajectory.ipynb and by
environment/neural_network/trajectory_forecaster.py):

    data = load_data()
    study, best_params = tune(data)
    models = fit_pipeline(data, best_params)

Run everything from workshops/wfinal:  python -m deep_models.weekly_trajectory
"""

from .config import *  # noqa: F401,F403
from .data import load_data, weekly, windows
from .evaluation import baselines, bootstrap_diff, daily_model_weekly, head_ablation, metrics
from .model import WeeklyLSTM
from .train import Scaler, decode, eval_loss, fit_pipeline, load_checkpoint, predict, save_checkpoint, train
from .tune import tune
