# model.py
"""
Model definitions for Assignment Q2 (Sequence prediction).

Exports:
 - LinearAR: simple linear autoregressive regressor (weights for p-history).
 - MLPRegressor: small MLP that takes flattened history vector (p,) -> scalar.
 - LSTMRegressor: LSTM-based regressor that consumes (seq_len=p, input_size=1) and outputs a scalar.

Designed to be imported by train.py.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearAR(nn.Module):
    """
    Linear autoregressive model:
      y = w^T x_history + b
    where x_history shape = (batch, p)
    """
    def __init__(self, history_len: int):
        super().__init__()
        self.history_len = history_len
        self.linear = nn.Linear(history_len, 1)

    def forward(self, x):
        # x shape: (B, p) or (B, p, 1)
        if x.dim() == 3:
            x = x.squeeze(-1)
        out = self.linear(x)  # (B, 1)
        return out.squeeze(-1)


class MLPRegressor(nn.Module):
    """
    MLP that maps flattened history -> scalar.
    hidden_sizes: list of integers for hidden layers
    activation: activation function usable in torch.nn.functional (e.g., F.relu)
    """
    def __init__(self, history_len: int, hidden_sizes: Optional[list] = None, dropout: float = 0.0):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [64, 32]
        layers = []
        in_dim = history_len
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, p) or (B, p, 1)
        if x.dim() == 3:
            x = x.squeeze(-1)
        out = self.net(x).squeeze(-1)
        return out


class LSTMRegressor(nn.Module):
    """
    LSTM regressor that consumes x shaped (B, seq_len, 1) and outputs a scalar per sequence.
    - hidden_size: LSTM hidden dimension
    - num_layers: stacked LSTM layers
    - bidirectional: use bidirectional LSTM (output dimension doubles if True)
    """
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        fc_in = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(fc_in, 1)

    def forward(self, x):
        # x: (B, seq_len, input_size)
        out, _ = self.lstm(x)           # out: (B, seq_len, hidden*dirs)
        last = out[:, -1, :]            # take last timestep
        y = self.fc(last)               # (B, 1)
        return y.squeeze(-1)
