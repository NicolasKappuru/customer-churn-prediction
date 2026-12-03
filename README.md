# Customer Churn Prediction — Multi-Agent Customer Retention Learning Game

Machine Learning, semester 2026-III, Universidad Distrital Francisco José de Caldas — **Group 2**
(Nelson David Posso Suarez, Javier Alejandro Penagos Hernandez, Nicolas Castro Rivera).

This repository holds the six workshops of the course and the final project on the
[KKBox churn data](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge).
The final project is a **two-agent learning system for customer retention**:

* a **retention agent** (DQN or PPO) chooses, for each manual-renewal subscriber, one of five
  listening-based campaigns or no action;
* a **customer agent** (PPO) decides whether to accept the offer;
* the Workshop 1 **XGBoost judge** scores the customer's churn probability before and after an
  accepted offer, and the drop (net of the offer's cost) is the retention agent's reward;
* the Workshop 2 **weekly LSTM** and the Workshop 4 **VAE** are the retention agent's perception,
  the Workshop 5 **WGAN-GP** generates synthetic customers for the LSTM, and the whole game is
  moved to the Workshop 6 **ICU** domain (PhysioNet 2012) as an alert agent and a clinician agent.

The report is [`docs/final/group2_final_project.pdf`](docs/final/group2_final_project.pdf)
(LaTeX sources in `docs/final/`).

## Repository layout

| Path | Contents |
|---|---|
| `src/train.py`, `src/evaluate.py` | Entry points of the final project (see below) |
| `src/agents/`, `src/environment/` | The agents and environments of the final project, re-exported from `workshops/wfinal` |
| `workshops/wfinal/` | Final project code: environment, agents, training, experiments, reports, ICU ([README](workshops/wfinal/README.md)) |
| `workshops/w1` … `workshops/w6` | Workshops 1–6 (tabular models, sequence models, RL, autoencoders, GANs, medical domain) |
| `docs/` | LaTeX reports of every workshop and of the final project |
| `src/w1_supervized_learning`, `src/w3_reinforcement_leraning` | Early versions of Workshops 1 and 3 (Telco data), kept for history |

The code of the final project stays in `workshops/wfinal` because it loads the models of the earlier
workshops by relative path; `src/` is a thin layer over it with the structure the project brief asks for.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. Everything runs on CPU; a GPU only speeds up the deep models of W2/W4/W5.

## Data

The KKBox data cannot be redistributed, so they are not in the repository.

1. Download the competition files from Kaggle (`members_v3`, `transactions`, `transactions_v2`,
   `user_logs`, `user_logs_v2`, `train`, `train_v2`, all as `*.csv.7z`) into `workshops/data/`.
2. Convert them to Parquet (needs the `7z` command):
   ```bash
   cd workshops
   python -c "from w1.src.data_processing.utils import convert_raw_to_parquet; convert_raw_to_parquet('data')"
   ```
   This writes `workshops/data/parquet/*.parquet`.
3. **Customer pools.** The first run of the environment samples the training pool of churned
   manual-renewal customers and the five test pools, and caches them in
   `workshops/wfinal/data/pool_users/`. The training pool is sampled **without a fixed seed**, so a
   pool built from scratch contains other customers than the one of the report, and the numbers
   differ by sampling noise. To reproduce the report exactly, copy the cached pools delivered with
   the project (`.rl_pool_1500.pkl`, `.rl_pool_10000.pkl` and `pool_mixed_90c_10nc_*_ex.pkl`) into
   that folder before running anything.

The ICU experiments use [PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/)
(sets A, B and C) in `workshops/data/physionet2012/`; the cache of ICU states that the agents read
(`workshops/wfinal/medical/cache/states.npz`) is already in the repository.

## Reproducing the final project

All trained checkpoints are in `workshops/wfinal/checkpoints/` and all results in
`workshops/wfinal/evaluations/results/`, so the report can be rebuilt without training anything:

```bash
python src/evaluate.py reports                         # every table and figure of the report
cd docs/final && latexmk -pdf group2_final_project.tex  # the PDF
```

To train and evaluate from scratch (seeds 110–114; all runners are resumable):

```bash
# perception (W2, W4, W5)
python src/train.py deep lstm
python src/train.py deep vae
python src/train.py deep lstm-w5

# stage 1: customer agent; stage 2: one retention run (3 configurations, early stopping)
python src/train.py customer
python src/train.py retention --algo ppo --customer agent --variant 6_dl_only --seed 110
python src/evaluate.py retention --algo ppo --variant 6_dl_only --seed 110 --trained-with agent --customer agent

# the experiment grids of the report
python src/train.py experiment ablation --seeds 110 111 112 113 114
python src/train.py experiment crossplay
python src/train.py experiment robustness --variant 6_dl_only
python src/train.py experiment robustness --variant 7_norm_dl
python src/train.py experiment coevolution          # iterated best responses (report: "Co-evolution")
python src/train.py experiment icu-transfer
python src/train.py experiment icu-multiagent
python src/evaluate.py reports
```

Observation variants (`--variant`): `1_baseline` (48 raw features), `2_baseline_norm`,
`3_baseline_traj`, `4_baseline_vae`, `5_baseline_dl`, `6_dl_only` (W2 + W4 only, the best),
`7_norm_dl`, `8_dl_only_w5` (LSTM trained with W5 synthetic customers). Hyper-parameters, seeds and
the stopping rule are listed in the report, Section 4 (Implementation).

Approximate cost on a CPU laptop: one retention run 2–8 minutes, the full ablation (124 runs) 3.7 hours,
an evaluation of 500 test episodes about 12 seconds.

## Workshops

| Workshop | Topic | Folder |
|---|---|---|
| W1 | Tabular churn classifiers; manual-renewal segment; XGBoost judge | `workshops/w1` |
| W2 | Sequence models (LSTM/GRU) of 90-day customer histories | `workshops/w2` |
| W3 | Retention as an MDP: DQN and PPO agents | `workshops/w3` |
| W4 | Autoencoders and VAE customer representations | `workshops/w4` |
| W5 | Synthetic customers with TimeGAN and WGAN-GP | `workshops/w5` |
| W6 | Medical domain: ICU mortality (PhysioNet 2012) | `workshops/w6` |
| Final | Multi-agent retention game and ICU transfer | `workshops/wfinal` |
