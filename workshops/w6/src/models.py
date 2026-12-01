"""Neural models of Workshop 6.

``RecurrentClassifier`` is the Workshop 2 architecture unchanged
(``w2/src/models/recurrent_models/recurrent_classifier.py``): stacked LSTM/GRU
-> last hidden state -> BatchNorm1d -> Linear. Keeping it identical is what
makes the KKBox checkpoints loadable for transfer T1.

``RecurrentForecaster`` mirrors the W2 behaviour forecaster: the same encoder
reads the first hours and a linear head emits the next hours at once (direct
multi-horizon). Here it is the self-supervised pretext task of transfer T2.

``TabularAE`` / ``TabularVAE`` follow the W4 dense autoencoders (trained on the
negative class, reconstruction error as anomaly score).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecurrentClassifier(nn.Module):
    rnn_cls: type[nn.Module]

    def __init__(self, input_dim, hidden_dim=64, layer_dim=2, output_dim=1):
        super().__init__()
        self.rnn = self.rnn_cls(input_dim, hidden_dim, layer_dim, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def encode(self, x):
        out, _ = self.rnn(x)
        return out[:, -1, :]

    def forward(self, x):
        return self.fc(self.bn(self.encode(x)))


class LSTMModel(RecurrentClassifier):
    rnn_cls = nn.LSTM


class GRUModel(RecurrentClassifier):
    rnn_cls = nn.GRU


CELLS = {"gru": GRUModel, "lstm": LSTMModel}


class RecurrentForecaster(nn.Module):
    """Encoder reads hours [0, t_in); head predicts ``n_targets`` channels for the
    next ``horizon`` hours (W2 forecaster: 83 days -> next 7 days)."""

    def __init__(self, cell, input_dim, n_targets, horizon, hidden_dim=64, layer_dim=2):
        super().__init__()
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(input_dim, hidden_dim, layer_dim, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.head = nn.Linear(hidden_dim, horizon * n_targets)
        self.horizon, self.n_targets = horizon, n_targets

    def forward(self, x):
        out, _ = self.rnn(x)
        y = self.head(self.bn(out[:, -1, :]))
        return y.view(-1, self.horizon, self.n_targets)


# ---------------------------------------------------------------------------
# W4 autoencoders (dense, on the standardised tabular features)
# ---------------------------------------------------------------------------

def _mlp(dims, last_act=False):
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class TabularAE(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), z_dim=16):
        super().__init__()
        self.encoder = _mlp([input_dim, *hidden_dims, z_dim])
        self.decoder = _mlp([z_dim, *reversed(hidden_dims), input_dim])

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class TabularVAE(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), z_dim=16):
        super().__init__()
        self.trunk = _mlp([input_dim, *hidden_dims], last_act=True)
        self.mu = nn.Linear(hidden_dims[-1], z_dim)
        self.logvar = nn.Linear(hidden_dims[-1], z_dim)
        self.decoder = _mlp([z_dim, *reversed(hidden_dims), input_dim])

    def forward(self, x):
        h = self.trunk(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        return self.decoder(z), mu, logvar

    @staticmethod
    def kl(mu, logvar):
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def masked_mse(pred, target, mask):
    return (F.mse_loss(pred, target, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
