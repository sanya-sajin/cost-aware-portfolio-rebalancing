"""Neural networks: three allocation policies and the rebalancing gate.

All policies end in a softmax, so weights are non-negative and sum to one
(long-only, fully invested), as the proposal specifies.

Prior tilts: if a ``log_prior`` (log of a baseline portfolio such as 1/N or
minimum variance) is passed, the policy outputs softmax(log_prior + f(x)).
With ``zero_init`` the last layer starts at zero, so an untrained policy is
exactly the prior and training learns tilts away from it (shrinkage toward
a sensible portfolio; see docs/RESEARCH_LOG.md). The MLP is a deeper,
regularised version of the 65-32-10 network in Soumya Mehta's notebook.
Written with AI assistance (Claude).
"""
from __future__ import annotations

import torch
from torch import nn


def _out(logits, log_prior):
    if log_prior is not None:
        logits = logits + log_prior
    return torch.softmax(logits, dim=-1)


def _zero(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)


class LinearPolicy(nn.Module):
    """features -> softmax. The 'is a hidden layer needed at all?' baseline."""

    def __init__(self, n_features: int, n_assets: int, zero_init=False, **_):
        super().__init__()
        self.net = nn.Linear(n_features, n_assets)
        if zero_init:
            _zero(self.net)

    def forward(self, x, seq=None, log_prior=None):
        return _out(self.net(x), log_prior)


class MLPPolicy(nn.Module):
    """features -> hidden layers (ReLU, dropout) -> softmax."""

    def __init__(self, n_features: int, n_assets: int, hidden=(64, 32), dropout=0.1,
                 zero_init=False, **_):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_assets))
        if zero_init:
            _zero(layers[-1])
        self.net = nn.Sequential(*layers)

    def forward(self, x, seq=None, log_prior=None):
        return _out(self.net(x), log_prior)


class LSTMPolicy(nn.Module):
    """LSTM over the last ``window`` days of raw industry returns, concatenated
    with the summary features, then a linear layer and softmax."""

    def __init__(self, n_features: int, n_assets: int, lstm_hidden=32, dropout=0.1,
                 zero_init=False, **_):
        super().__init__()
        self.lstm = nn.LSTM(n_assets, lstm_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(lstm_hidden + n_features, 32), nn.ReLU(),
                                  nn.Linear(32, n_assets))
        if zero_init:
            _zero(self.head[-1])

    def forward(self, x, seq=None, log_prior=None):
        # returns are ~1e-2; scale so the LSTM sees unit-ish inputs
        _, (h, _) = self.lstm(seq * 50.0)
        return _out(self.head(torch.cat([h[-1], x], dim=-1)), log_prior)


class ConstantPolicy(nn.Module):
    """Ten learned logits and nothing else: the same weights every day, whatever
    the inputs. Starts at 1/N (or at the prior). Used as an ablation to check
    whether the other policies actually use their features."""

    def __init__(self, n_features: int, n_assets: int, **_):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_assets))

    def forward(self, x, seq=None, log_prior=None):
        logits = self.logits.expand(*x.shape[:-1], -1)
        return _out(logits, log_prior)


POLICIES = {"linear": LinearPolicy, "mlp": MLPPolicy, "lstm": LSTMPolicy,
            "constant": ConstantPolicy}


class RebalanceGate(nn.Module):
    """Chooses the fraction f in [0, 1] of the gap (target - holdings) to trade.

    Inputs: current holdings, target, total gap sum|target - holdings|, and a
    few market-state features (e.g. recent market volatility, average
    correlation). The bias is initialised so f starts near ``init_fraction``.
    """

    def __init__(self, n_assets: int, n_state: int, hidden=16, init_fraction=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * n_assets + 1 + n_state, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.net[-1].bias.fill_(torch.logit(torch.tensor(init_fraction)).item())

    def forward(self, holdings, target, state):
        gap = (target - holdings).abs().sum(dim=-1, keepdim=True)
        # scale weights so inputs are O(1) regardless of the number of assets
        n = holdings.shape[-1]
        z = torch.cat([holdings * n, target * n, gap * 10.0, state], dim=-1)
        return torch.sigmoid(self.net(z)).squeeze(-1)
