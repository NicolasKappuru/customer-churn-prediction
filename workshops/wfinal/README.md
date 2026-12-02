# wfinal: two-agent retention system and ICU transfer

Run every command from this folder (`workshops/wfinal`). Workshops `w2`, `w4`, `w5` and `w6` are only read.

| Folder | Contents |
|---|---|
| `environment/` | KKBox retention environment, customer environment, acceptance models, judge (XGBoost) |
| `agent/` | Retention agents (DQN, PPO) and customer agent (PPO) |
| `train/` | Training scripts and the shared early-stopping rule (`stopping.py`) |
| `baselines/` | Heuristic, random and oracle policies for both agents |
| `deep_models/` | W2 weekly LSTM (`weekly_trajectory/`, incl. `augment_w5.py`) and W4 VAE (`customer_vae/`) |
| `evaluations/` | Evaluation scripts; `results/` holds ablation, cross-play, robustness and report CSVs |
| `experiments/` | Experiment runners: `run_ablation.py`, `run_crossplay.py`, `run_robustness.py`; `logs/` per run |
| `reports/` | Scripts that turn results into the report's tables and figures (`docs/final/tables`, `docs/final/figures`) |
| `medical/` | ICU domain: environment, state, clinician agent; `w3/` single-agent transfer, `multiagent/` full system |
| `checkpoints/` | Trained networks (`*.pt`) with their training metadata |
| `runs/` | Training curves: `csv/`, `logs/`, `plots/` |
| `notebooks/` | W2 and W4 exploration notebooks |
| `_archive/` | Results from before the customer-agent fix, kept for reference only |

## Reproducing the report

```bash
python -m deep_models.weekly_trajectory.augment_w5   # W5-augmented LSTM (variant 8)
python experiments/run_ablation.py          # variants 1-8, seeds 110-114
python experiments/run_crossplay.py
python experiments/run_robustness.py
python reports/report_learning.py
python reports/report_multiagent.py
python reports/report_tables.py
python medical/w3/run_transfer.py           # ICU, alert agent alone
python medical/multiagent/run_multiagent.py # ICU, both agents
python reports/report_icu_figure.py
```
