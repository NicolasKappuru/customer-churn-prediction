"""Fixed values shared by the w6 modules (PhysioNet/CinC Challenge 2012)."""

import os
from pathlib import Path

W6_DIR = Path(__file__).resolve().parents[1]          # workshops/w6
WORKSHOPS_DIR = W6_DIR.parent                          # workshops/
DATA_DIR = Path(os.environ.get("W6_DATA_DIR", WORKSHOPS_DIR / "data" / "physionet2012"))
# Versioned copy of the dataset (ODC-By 1.0); extracted into DATA_DIR on first run.
DATASET_ZIP = W6_DIR / "dataset" / "physionet2012.zip"
ARTIFACTS_DIR = W6_DIR / "artifacts"
CHECKPOINT_DIR = W6_DIR / "checkpoints"
CACHE_DIR = W6_DIR / "cache"                           # gitignored, rebuilt by 01_prepare_data
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# Workshop 2 (KKBox) checkpoints used for transfer T1.
W2_RUN_DIR = WORKSHOPS_DIR / "w2" / "artifacts" / "sherlock_w2_v6_manual"
W2_CHECKPOINTS = {
    "gru": W2_RUN_DIR / "gru" / "checkpoints" / "gru.pt",
    "lstm": W2_RUN_DIR / "lstm" / "checkpoints" / "lstm.pt",
}
W5_MODELS_DIR = WORKSHOPS_DIR / "w5" / "models"

SEED = 110                     # same seed as w1-w5
SEEDS = (0, 1, 2, 3, 4)        # repeated runs, as in the w5 robustness study
EPS = 1e-7

# Development sets A + B, test set C (official Challenge protocol).
DEV_SETS = ("a", "b")
TEST_SET = "c"
SPLIT_SHARES = {"fit": 0.70, "stop": 0.15, "tune": 0.15}

N_HOURS = 48
TARGET = "In-hospital_death"
# Outcome columns that determine the label or are clinical scores: never features.
LEAKY_COLUMNS = ("Length_of_stay", "Survival")
CLINICAL_SCORES = ("SAPS-I", "SOFA")

STATIC = ("Age", "Gender", "Height", "ICUType")
ICU_TYPES = {1: "Coronary care", 2: "Cardiac surgery recovery", 3: "Medical", 4: "Surgical"}

# 37 time series of the raw records (Weight is both a descriptor and a series).
RAW_SERIES = (
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol", "Creatinine",
    "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "MAP",
    "MechVent", "Mg", "NIDiasABP", "NIMAP", "NISysABP", "Na", "PaCO2", "PaO2",
    "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT",
    "Urine", "WBC", "Weight", "pH",
)

# Invasive and non-invasive blood pressure are merged into one channel each
# (invasive preferred); the invasive line itself is kept as a flag.
BP_PAIRS = {"SysABP": "NISysABP", "DiasABP": "NIDiasABP", "MAP": "NIMAP"}

# Series after the medical preprocessing (34 = 37 - 3 merged NI channels).
SERIES = tuple(v for v in RAW_SERIES if v not in BP_PAIRS.values())

# Physiologically plausible ranges. Values outside are treated as missing after
# the unit fixes in medical_preprocessing.fix_units (documented in the report).
VALID_RANGES = {
    "ALP": (1, 3000), "ALT": (1, 15000), "AST": (1, 15000), "Albumin": (0.5, 7),
    "BUN": (1, 250), "Bilirubin": (0.1, 60), "Cholesterol": (20, 600),
    "Creatinine": (0.1, 25), "DiasABP": (5, 200), "FiO2": (0.21, 1.0), "GCS": (3, 15),
    "Glucose": (10, 1500), "HCO3": (2, 60), "HCT": (5, 75), "HR": (10, 300),
    "K": (1, 12), "Lactate": (0.1, 40), "MAP": (10, 250), "MechVent": (0, 1),
    "Mg": (0.3, 10), "NIDiasABP": (5, 200), "NIMAP": (10, 250), "NISysABP": (20, 300),
    "Na": (90, 200), "PaCO2": (5, 200), "PaO2": (10, 800), "Platelets": (1, 2000),
    "RespRate": (1, 80), "SaO2": (20, 100), "SysABP": (20, 300), "Temp": (25, 45),
    "TroponinI": (0, 100), "TroponinT": (0, 50), "Urine": (0, 3000), "WBC": (0.1, 200),
    "Weight": (20, 300), "pH": (6.5, 8.0),
    # descriptors
    "Age": (15, 100), "Height": (100, 250),
}

# Right-skewed series that are log1p-transformed before standardisation.
LOG_SERIES = (
    "ALP", "ALT", "AST", "BUN", "Bilirubin", "Creatinine", "Glucose", "Lactate",
    "PaO2", "Platelets", "TroponinI", "TroponinT", "Urine", "WBC",
)
# Series summed within an hour (volumes); the rest keep the last value of the hour.
SUM_SERIES = ("Urine",)

AGE_BANDS = ((0, 65, "<65"), (65, 80, "65-80"), (80, 200, ">80"))
