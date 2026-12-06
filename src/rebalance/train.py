"""Training loops for the allocation policies and the rebalancing gate.

The objective is the one from Soumya Mehta's notebook: annualised
mean - risk_penalty * variance of daily *net* returns, where net returns
charge ``cost`` per dollar traded when moving from yesterday's drifted
weights to today's target. It is differentiable, so the network is trained
directly on the portfolio outcome ("end to end").

Changes from the notebook (AI-assisted, Claude): mini-batches of contiguous
one-year chunks instead of a single 25-year batch, weight decay, dropout,
early stopping with patience, gradient clipping, seeds, and support for the
LSTM's sequence input.
"""
from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import torch

from .models import POLICIES, RebalanceGate

TRADING_DAYS = 252


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def net_returns_full_trade(weights: torch.Tensor, rets: torch.Tensor, cost: float) -> torch.Tensor:
    """Daily net returns when the portfolio is moved fully to ``weights`` every
    day. Shapes (..., L, N) -> (..., L). The first day of each sequence is
    treated as already invested (no cost)."""
    gross = (weights * rets).sum(-1)
    drifted = weights[..., :-1, :] * (1 + rets[..., :-1, :])
    drifted = drifted / drifted.sum(-1, keepdim=True)
    traded = (weights[..., 1:, :] - drifted).abs().sum(-1)
    traded = torch.cat([torch.zeros_like(traded[..., :1]), traded], dim=-1)
    return (1 - cost * traded) * (1 + gross) - 1


def score(net: torch.Tensor, risk_penalty: float) -> torch.Tensor:
    net = net.reshape(-1)
    return TRADING_DAYS * (net.mean() - risk_penalty * net.var(unbiased=False))


@dataclass
class PolicyConfig:
    arch: str = "mlp"
    hidden: tuple = (64, 32)
    lstm_hidden: int = 32
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 200
    patience: int = 25
    chunk_len: int = 252
    batch_chunks: int = 8
    risk_penalty: float = 5.0
    train_cost_bps: float = 10.0
    eval_cost_bps: float | None = None   # defaults to train cost
    prior: str = "none"                  # "none", "ew" or "minvar": learn tilts around it
    smooth_penalty: float = 0.0          # extra penalty on squared day-to-day target changes
    seed: int = 0


@dataclass
class TrainResult:
    model: torch.nn.Module
    history: list = field(default_factory=list)  # (epoch, train_score, val_score)
    best_epoch: int = 0
    best_val: float = -np.inf


def _chunks(T: int, L: int) -> list[slice]:
    starts = list(range(0, T - L + 1, L))
    return [slice(s, s + L) for s in starts] or [slice(0, T)]


def build_policy(cfg: PolicyConfig, n_feat: int, n_assets: int):
    return POLICIES[cfg.arch](n_feat, n_assets, hidden=tuple(cfg.hidden),
                              lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout,
                              zero_init=cfg.prior != "none")


def train_policy(cfg: PolicyConfig, x_tr, r_tr, x_va, r_va, seq_tr=None, seq_va=None,
                 lp_tr=None, lp_va=None, verbose: bool = False) -> TrainResult:
    """Train one allocation policy; keep the epoch with the best validation score.

    ``lp_tr``/``lp_va`` are optional log-prior weights (T, N) to tilt around."""
    set_seed(cfg.seed)
    n_feat, n_assets = x_tr.shape[1], r_tr.shape[1]
    model = build_policy(cfg, n_feat, n_assets)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    c_tr = cfg.train_cost_bps / 1e4
    c_va = (cfg.eval_cost_bps if cfg.eval_cost_bps is not None else cfg.train_cost_bps) / 1e4
    chunks = _chunks(len(x_tr), cfg.chunk_len)
    res = TrainResult(model)
    best_state, since_best = deepcopy(model.state_dict()), 0
    g = torch.Generator().manual_seed(cfg.seed)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(len(chunks), generator=g).tolist()
        tr_scores = []
        for b in range(0, len(order), cfg.batch_chunks):
            idx = [chunks[i] for i in order[b:b + cfg.batch_chunks]]
            L = min(s.stop - s.start for s in idx)
            xb = torch.stack([x_tr[s][:L] for s in idx])
            rb = torch.stack([r_tr[s][:L] for s in idx])
            sb = torch.stack([seq_tr[s][:L] for s in idx]) if seq_tr is not None else None
            pb = torch.stack([lp_tr[s][:L] for s in idx]) if lp_tr is not None else None
            if sb is None:
                w = model(xb, None, pb)
            else:
                w = model(xb.flatten(0, 1), sb.flatten(0, 1),
                          None if pb is None else pb.flatten(0, 1)).view(*xb.shape[:2], -1)
            sc = score(net_returns_full_trade(w, rb, c_tr), cfg.risk_penalty)
            loss = -sc
            if cfg.smooth_penalty > 0:
                change = (w[..., 1:, :] - w[..., :-1, :]).pow(2).sum(-1).mean()
                loss = loss + cfg.smooth_penalty * TRADING_DAYS * change
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tr_scores.append(sc.item())
        model.eval()
        with torch.no_grad():
            val = score(net_returns_full_trade(model(x_va, seq_va, lp_va), r_va, c_va),
                        cfg.risk_penalty).item()
        res.history.append((epoch, float(np.mean(tr_scores)), val))
        if val > res.best_val:
            res.best_val, res.best_epoch, since_best = val, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            since_best += 1
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"epoch {epoch:3d}  train {res.history[-1][1]:+.4f}  val {val:+.4f}")
        if since_best >= cfg.patience:
            break
    model.load_state_dict(best_state); model.eval()
    return res


# ------------------------------------------------------------------ gate
def simulate_gate(gate: RebalanceGate | None, targets, rets, state, holdings, cost: float,
                  fixed_fraction: float | None = None):
    """Differentiable day-by-day simulation of partial rebalancing.

    Returns (net returns, turnover, fractions, final holdings)."""
    nets, turns, fracs = [], [], []
    h = holdings
    for t in range(len(targets)):
        if fixed_fraction is None:
            f = gate(h.unsqueeze(0), targets[t].unsqueeze(0), state[t].unsqueeze(0))[0]
        else:
            f = targets.new_tensor(fixed_fraction)
        w = h + f * (targets[t] - h)
        tr = (w - h).abs().sum()
        g = (w * rets[t]).sum()
        nets.append((1 - cost * tr) * (1 + g) - 1); turns.append(tr); fracs.append(f)
        h = w * (1 + rets[t]) / (1 + g)
    return torch.stack(nets), torch.stack(turns), torch.stack(fracs), h


@dataclass
class GateConfig:
    hidden: int = 16
    lr: float = 3e-3
    epochs: int = 15
    patience: int = 5
    block: int = 126
    risk_penalty: float = 5.0
    cost_bps: float = 10.0
    init_fraction: float = 0.5
    seed: int = 0


def train_gate(cfg: GateConfig, tgt_tr, r_tr, s_tr, tgt_va, r_va, s_va,
               verbose: bool = False) -> TrainResult:
    """Train the gate by backpropagating through the simulated portfolio in
    chronological blocks (truncated backpropagation through time); holdings
    carry over between blocks. Early-stop on validation score."""
    set_seed(cfg.seed)
    gate = RebalanceGate(tgt_tr.shape[1], s_tr.shape[1], cfg.hidden, cfg.init_fraction)
    opt = torch.optim.Adam(gate.parameters(), lr=cfg.lr)
    c = cfg.cost_bps / 1e4
    res = TrainResult(gate)
    best_state, since_best = deepcopy(gate.state_dict()), 0
    for epoch in range(1, cfg.epochs + 1):
        gate.train(); h = tgt_tr[0]; scores = []
        for s in range(0, len(tgt_tr), cfg.block):
            sl = slice(s, s + cfg.block)
            net, _, _, h = simulate_gate(gate, tgt_tr[sl], r_tr[sl], s_tr[sl], h.detach(), c)
            sc = score(net, cfg.risk_penalty)
            opt.zero_grad(); (-sc).backward(); opt.step(); scores.append(sc.item())
        gate.eval()
        with torch.no_grad():
            net, _, _, _ = simulate_gate(gate, tgt_va, r_va, s_va, tgt_va[0], c)
            val = score(net, cfg.risk_penalty).item()
        res.history.append((epoch, float(np.mean(scores)), val))
        if val > res.best_val:
            res.best_val, res.best_epoch, since_best = val, epoch, 0
            best_state = deepcopy(gate.state_dict())
        else:
            since_best += 1
        if verbose:
            print(f"gate epoch {epoch:2d}  train {np.mean(scores):+.4f}  val {val:+.4f}")
        if since_best >= cfg.patience:
            break
    gate.load_state_dict(best_state); gate.eval()
    return res
