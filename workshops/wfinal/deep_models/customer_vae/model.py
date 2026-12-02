"""W4 VAE (w4/src/autoencoder/autoencoder_vae.py + autoencoder_ae.Decoder).

Encoder: concat(x_num, one_hot(x_cat)) -> 64 -> 32 -> (mu, logvar) heads.
Decoder: z -> 32 -> 64 -> numeric head + one categorical head per column.
``variational=False`` gives the deterministic AE of the same size (no logvar, no KL).
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import HIDDEN_DIMS, LOGVAR_CLAMP


@dataclass(frozen=True)
class VAEConfig:
    numeric_dim: int
    cat_cardinalities: tuple
    z_dim: int = 16
    beta: float = 1.0
    hidden_dims: tuple = HIDDEN_DIMS
    variational: bool = True

    def to_dict(self):
        return asdict(self)


class VAE(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.cards = tuple(config.cat_cardinalities)
        layers, prev = [], config.numeric_dim + sum(self.cards)
        for h in config.hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, config.z_dim)
        self.logvar_head = nn.Linear(prev, config.z_dim) if config.variational else None
        dec, prev = [], config.z_dim
        for h in reversed(config.hidden_dims):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.dec_trunk = nn.Sequential(*dec)
        self.num_head = nn.Linear(prev, config.numeric_dim)
        self.cat_heads = nn.ModuleList([nn.Linear(prev, c) for c in self.cards])

    def encode(self, x_num, x_cat):
        onehot = torch.cat([F.one_hot(x_cat[:, i], num_classes=c).float() for i, c in enumerate(self.cards)], dim=-1)
        h = self.trunk(torch.cat([x_num, onehot], dim=-1))
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(*LOGVAR_CLAMP) if self.logvar_head is not None else None
        return mu, logvar

    def decode(self, z):
        h = self.dec_trunk(z)
        return self.num_head(h), [head(h) for head in self.cat_heads]

    def forward(self, x_num, x_cat):
        mu, logvar = self.encode(x_num, x_cat)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu) if (self.training and logvar is not None) else mu
        num_out, cat_logits = self.decode(z)
        return mu, logvar, num_out, cat_logits


def elbo(num_out, x_num, cat_logits, x_cat, mu, logvar, beta, per_sample=False):
    """W4 ELBO: reconstruction summed over features (MSE + CE) + beta * KL. Returns (total, recon, kl)."""
    recon = F.mse_loss(num_out, x_num, reduction="none").sum(-1)
    recon = recon + torch.stack([F.cross_entropy(l, x_cat[:, i], reduction="none")
                                 for i, l in enumerate(cat_logits)], 1).sum(1)
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)) if logvar is not None else torch.zeros_like(recon)
    total = recon + beta * kl
    if per_sample:
        return total, recon, kl
    return total.mean(), recon.mean(), kl.mean()
