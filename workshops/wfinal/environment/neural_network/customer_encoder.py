"""W4 customer VAE in the environment: who the customer is.

Loads ``deep_models/artifacts/customer_vae/customer_vae.pt`` (notebook
``wfinal/notebooks/w4_customer_vae.ipynb``) and turns the 48 judge features the
environment already computes into:

    mu        the VAE mean (z values): the customer's representation (WFINAL_DEEP=latent)
    norm      the same 48 features after the W4 preprocessing (log, clip,
              standardise, one-hot): the "normalised baseline" (WFINAL_RAW=norm)
    segment   nearest KMeans centre of mu (analysis only, never an input or reward)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

WFINAL_ROOT = Path(__file__).resolve().parents[2]
if str(WFINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(WFINAL_ROOT))

from deep_models.customer_vae.train import load_checkpoint  # noqa: E402

DEFAULT_CHECKPOINT = WFINAL_ROOT / "deep_models" / "artifacts" / "customer_vae" / "customer_vae.pt"


class CustomerEncoder:
    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Customer VAE checkpoint not found: {checkpoint_path}. "
                                    "Run wfinal/notebooks/w4_customer_vae.ipynb.")
        self.model, self.prep, ck = load_checkpoint(checkpoint_path, device="cpu")
        self.features = list(ck["features"])
        self.centers = np.asarray(ck["segments"]["centers"], dtype=np.float32)
        self.selected = ck.get("selected")

    def _tensors(self, features_df):
        return self.prep.transform(features_df[self.features])

    def encode(self, features_df) -> dict[str, np.ndarray]:
        """Batch of customers (DataFrame with the 48 features) -> mu, norm, segment."""
        x_num, x_cat = self._tensors(features_df)
        with torch.no_grad():
            mu = self.model.encode(x_num, x_cat)[0].numpy().astype(np.float32)
        onehot = torch.cat([torch.nn.functional.one_hot(x_cat[:, i], c).float()
                            for i, c in enumerate(self.prep.cat_cardinalities)], 1)
        norm = torch.cat([x_num, onehot], 1).numpy().astype(np.float32)
        dist = ((mu[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
        return {"mu": mu, "norm": norm, "segment": dist.argmin(1)}
