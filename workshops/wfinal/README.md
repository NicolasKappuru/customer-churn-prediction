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
| `experiments/` | Experiment runners: `run_ablation.py`, `run_crossplay.py`, `run_robustness.py`, `run_coevolution.py`; `logs/` per run |
| `reports/` | Scripts that turn results into the report's tables and figures (`docs/final/tables`, `docs/final/figures`) |
| `medical/` | ICU domain: environment, state, clinician agent; `w3/` single-agent transfer, `multiagent/` full system |
| `checkpoints/` | Trained networks (`*.pt`) with their training metadata |
| `runs/` | Training curves: `csv/`, `logs/`, `plots/` |
| `notebooks/` | W2 and W4 exploration notebooks |

## Reproducing the report

```bash
python -m deep_models.weekly_trajectory.augment_w5   # W5-augmented LSTM (variant 8)
python experiments/run_ablation.py          # variants 1-8, seeds 110-114
python experiments/run_crossplay.py
python experiments/run_robustness.py --variant 6_dl_only
python experiments/run_robustness.py --variant 7_norm_dl
python reports/report_learning.py
python reports/report_multiagent.py
python reports/report_tables.py
python medical/w3/run_transfer.py           # ICU, alert agent alone
python medical/multiagent/run_multiagent.py # ICU, both agents
python reports/report_icu_figure.py

# co-evolution: iterated best responses, rounds 1-3 after the main system (round 0)
python experiments/run_coevolution.py --smoke     # ~15 min check under separate file names
python experiments/run_coevolution.py --dry-run
python experiments/run_coevolution.py
python reports/report_coevolution.py      # adds the co-evolution subsection to the report
```

The same commands are available from the repository root through `src/train.py` and `src/evaluate.py`
(the layout required by the project brief); see the root `README.md` for data preparation.

**Data and pools.** The KKBox Parquet files go in `workshops/data/parquet/` and the cached customer
pools in `wfinal/data/pool_users/` (both git-ignored). The training pool is sampled without a fixed
seed, so use the cached pools of the report to reproduce its numbers exactly.
