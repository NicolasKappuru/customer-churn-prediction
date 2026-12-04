# Workshop 6 — Medical Domain Adaptation (PhysioNet/CinC Challenge 2012)

Workshops 1–5 built churn models for KKBox: a customer with 90 days of daily logs either
renews or churns. Workshop 6 transfers those techniques to a clinical problem with the
same shape: an ICU patient with **48 hours of irregularly sampled measurements** either
survives the hospital stay or dies (*patient churn*). The team decided not to work with
images, so the medical task is tabular and sequential.

| KKBox (W1–W5) | PhysioNet 2012 (W6) |
|---|---|
| Customer `msno` | ICU stay `RecordID` |
| 90 daily steps × 14 channels | 48 hourly steps × 112 channels |
| `is_churn` | `In-hospital_death` (14.2 %) |
| Recency / frequency of listening | Hours since last measurement / number of measurements |
| Business rule baseline | Clinical scores SAPS-I and SOFA |

## Data

PhysioNet/Computing in Cardiology Challenge 2012, *Predicting Mortality of ICU Patients*
(Silva et al., 2012), Open Data Commons Attribution License v1.0:
<https://physionet.org/content/challenge-2012/1.0.0/>.

The dataset is **included in the repository** as one compressed file,
`workshops/w6/dataset/physionet2012.zip` (23 MB, 12,003 files: `set-a/`, `set-b/`, `set-c/`
and `Outcomes-a/b/c.txt`). Nothing has to be downloaded:

- On the first run, `01_prepare_data.py` extracts it automatically into
  `workshops/data/physionet2012/` (not versioned, `**/data/` is in `.gitignore`), so
  `git status` stays clean. Later runs reuse the extracted folder.
- To extract it by hand: unzip it into `workshops/data/physionet2012/` so that this folder
  contains `set-a/`, `set-b/`, `set-c/` and the three outcome files.
- Another location can be given with the environment variable `W6_DATA_DIR`.

See `dataset/README.md` for the source, license (ODC-By 1.0) and required citations.

| Set | Stays | Deaths | Use |
|---|---|---|---|
| A + B | 8,000 | 1,122 (14.0 %) | `fit` 70 % / `stop` 15 % / `tune` 15 %, stratified, seed 110 |
| C | 4,000 | 585 (14.6 %) | `test`, used once (official Challenge test set) |

`Length_of_stay` and `Survival` determine the label and are never features; SAPS-I and
SOFA are only clinical baselines.

## How to run

From `workshops/w6` (Python ≥ 3.10, `requirements.txt` of the repository; the GAN step
also imports `workshops/w5/models`):

```bash
python 01_prepare_data.py        # cleaning, hourly tensor, tabular features, EDA      (~1 min)
python 02_tabular_baselines.py   # W1 models + SAPS-I/SOFA + XGBoost ablations          (~15 min)
python 03_sequence_transfer.py   # W2 GRU/LSTM, transfer T0/T1/T2, ablations A2/A3     (~20 min)
python 04_autoencoders.py        # W4 AE/VAE anomaly detection                           (~10 min)
python 05_gan_augmentation.py    # W5 WTimeGAN-TCN synthetic deaths + augmentation       (~1 h CPU)
python 06_evaluate_medical.py    # clinical metrics, master table, DCA, fairness
python 07_interpretability.py    # TreeSHAP, Integrated Gradients, 15 cases, failure modes
```

Times are for a 2-core CPU without GPU. Each step writes its outputs and later steps
read them; finished sequence runs are skipped, so steps 3 and 5 can be resumed.

## Structure

```
w6/
├── 01_prepare_data.py … 07_interpretability.py   # pipeline, one script per step
├── src/
│   ├── constants.py              # paths, splits, series, physiological ranges
│   ├── medical_preprocessing.py  # unit fixes, ranges, BP merge, hourly grid, masks, Δt, aggregates
│   ├── medical_metrics.py        # Se/Sp/PPV/NPV, Event 1, Event 2 (Hosmer-Lemeshow H), DCA, DeLong
│   ├── transfer.py               # KKBox → ICU transfer strategies and training loops
│   ├── models.py                 # W2 recurrent classifier/forecaster, W4 AE/VAE
│   ├── interpretability.py       # TreeSHAP, Integrated Gradients, SAPS-I agreement
│   ├── evaluate_medical.py       # master table, ablations, calibration, fairness
│   ├── data.py, plotting.py
├── artifacts/
│   ├── eda/                      # cohort, cleaning report, coverage, mortality by group
│   ├── predictions/              # one CSV per run (RecordID, split, y, proba) + JSON metadata
│   ├── sequence/, autoencoders/, gan/
│   ├── evaluation/               # master_table, ablations, delong, fairness, thresholds, calibration
│   ├── interpretability/         # SHAP / IG importance, 15 cases, failure modes
│   └── figures/                  # PNG figures for the report
├── checkpoints/                  # tabular (.joblib), sequence (.pt), autoencoders, gan
└── cache/                        # prepared tensors (not versioned, rebuilt by step 1)
```

## What each workshop contributes

| Workshop | Technique reused | W6 experiment |
|---|---|---|
| W1 | Tabular features + LR / RF / XGBoost + Optuna | KKBox-style aggregates per series (last, min, max, mean, trend, count, recency) |
| W2 | GRU/LSTM classifier and behaviour forecaster | Same architecture (2 × 64); transfer of the KKBox checkpoints; forecaster as pretext task |
| W3 | Retention MDP | Not retrained; discussed as an alert policy in the report |
| W4 | AE / VAE on the negative class | Survivors-only AE/VAE, death as anomaly; latent code + LR |
| W5 | Wasserstein TimeGAN with TCN critic | Synthetic deaths for class balancing (+50 %, +100 %, synthetic only) |

## Transfer strategies (ablation A1)

| Arm | Initialisation | Trained weights |
|---|---|---|
| T0 | random | all |
| T0 frozen | random (control) | input projection, BatchNorm, head |
| T1 frozen | KKBox W2 GRU/LSTM (`sherlock_w2_v6_manual`) | input projection, BatchNorm, head |
| T1 fine-tune | KKBox W2 | warm-up as T1 frozen, then all weights at lr / 10 |
| T2 | in-domain forecaster (hours 0–35 → 36–47, no labels) | all |

The KKBox first-layer input weights cannot be reused (14 KKBox channels vs 112 ICU
channels); every other recurrent weight is copied.

## Main results (test set C, 4,000 stays, 585 deaths)

Operating points are chosen on `tune`; the selected seed of each arm is the one with the
lowest `stop` log-loss. Full tables: `artifacts/evaluation/master_table.csv`,
`ablations.csv`, `fairness.csv`, `delong.json`; explanations in `artifacts/interpretability/`.

| Model | AUROC [95% CI] | AUPRC | Event 1 | Event 2 (H), raw → Platt |
|---|---|---|---|---|
| W1 XGBoost | 0.873 [0.860, 0.886] | 0.582 | 0.504 | 82.5 → 17.4 |
| W1 Logistic regression | 0.872 [0.858, 0.884] | 0.553 | 0.526 | 47.6 → 39.9 |
| W2 GRU T1 fine-tuned (KKBox init) | 0.866 [0.851, 0.879] | 0.545 | 0.515 | 29.5 → 22.6 |
| W2 GRU T0 (from scratch) | 0.862 [0.847, 0.875] | 0.547 | 0.511 | 135.1 → 126.4 |
| W4 AE latent code + LR | 0.780 [0.761, 0.799] | 0.387 | 0.386 | 46.9 → 55.1 |
| W4 AE anomaly score | 0.685 [0.660, 0.707] | 0.294 | 0.303 | 232.5 → 34.0 |
| SAPS-I (clinical score) | 0.638 [0.614, 0.661] | 0.246 | 0.268 | 141.5 → 143.7 |
| Challenge 2012 winners (official top ten) | — | — | 0.531 | 12.82 |
| GRU-D (Horn et al., 2020, other split) | 0.863 | 0.537 | — | — |

Ablations (mean ± std over 3 seeds, AUROC):

- **A1 transfer**: GRU T0 0.857 ± 0.005; T0 frozen (random) 0.862 ± 0.005; T1 frozen (KKBox)
  0.859 ± 0.005; T1 fine-tuned 0.862 ± 0.004; T2 forecaster 0.848 ± 0.011. The KKBox
  weights give no significant gain over training from scratch (DeLong p = 0.31) and no gain
  over a frozen *random* recurrent layer: what helps is the regularisation of freezing,
  not the churn knowledge. In-domain forecaster pretraining hurts (p = 0.005).
- **A2 medical preprocessing**: GRU 0.857 (medical) vs 0.860 (naive); XGBoost 0.870 vs 0.869.
  Cleaning, masks and recency channels do not change discrimination.
- **A3 class balancing**: `pos_weight` +0.007 AUROC but breaks calibration (H 1,236);
  W5 synthetic deaths add nothing (0.859) and training with synthetic deaths only drops to
  0.666: the reduced-budget WTimeGAN does not capture the mortality signal.
- **A4 representation**: aggregated tabular features ≥ hourly sequences, as in W2 for KKBox.

Interpretability and failure modes:

- 9 of the 10 series with most XGBoost SHAP attribution are SAPS-I variables (GCS, urine,
  BUN, HR, temperature, glucose, age, WBC, systolic pressure); signs agree with clinical
  knowledge. The GRU puts 60 % of its attribution on the measurement process (masks,
  recency) and 92 % on the last 12 hours.
- Sensitivity at the max-Event-1 threshold falls from 0.75 for deaths within 2 days to
  0.35 for deaths after 15–30 days; 51 % of false positives died after discharge
  (28 % of true negatives); sensitivity is lowest in cardiac-surgery recovery (0.33).
- Fairness (XGBoost): AUROC 0.879 under 65 vs 0.838 over 80; 0.868 women vs 0.877 men;
  risk is underestimated in every subgroup, most in patients over 80 (−4.2 points).
