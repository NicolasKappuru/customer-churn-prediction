"""Customer VAE (W4 architecture): segment representation of manual-renewal customers.

Same encoder/decoder, loss and KL warm-up as W4, with two changes for the
multi-agent system: the 48 features of the environment's XGBoost judge, and
training on ALL manual customers (churners included; W4 trained on non-churners
only because its goal was anomaly detection). beta and z are chosen by segment
quality (silhouette, stability across seeds, reconstruction), not by the ELBO.

Run everything from workshops/wfinal:  python -m deep_models.customer_vae
"""

from .config import *  # noqa: F401,F403
from .data import add_trends, export_dir, load_data
from .evaluation import linear_probe, run_sweep, select, summarize
from .model import VAE, VAEConfig, elbo
from .preprocess import TabularPreprocessor
from .segments import choose_k, fit_kmeans, k_table, profile, stability, standardized_profile
from .train import active_units, encode, evaluate, load_checkpoint, prepare, reconstruction, save_checkpoint, train_model
