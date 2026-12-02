"""W2 recurrent encoder (as in w2/src/models/trajectory_models/model.py) with a one-week head."""

import torch.nn as nn

from .config import HEAD


class WeeklyLSTM(nn.Module):
    """Stacked LSTM over the weekly steps -> last hidden state -> head -> 3 outputs.

    ``head="w2"``: BatchNorm -> Linear(H, 3), the head of the W2 models.
    ``head="mlp"``: Linear-ReLU-Linear with LSTM dropout 0.1 (ablation only).
    Outputs: logit of the active fraction, standardised log1p seconds and songs.
    """

    def __init__(self, n_in=14, hidden=64, layers=2, head=HEAD):
        super().__init__()
        self.hidden, self.layers, self.head_type = hidden, layers, head
        if head == "w2":
            self.rnn = nn.LSTM(n_in, hidden, layers, batch_first=True)
            self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.Linear(hidden, 3))
        elif head == "mlp":
            self.rnn = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        else:
            raise ValueError(f"unknown head {head!r}")

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])
