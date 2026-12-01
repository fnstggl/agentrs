"""Numerical critic over Ornith's contextual representation (N5; CAM-original, small).

Q_theta(s, a) = V(z) + <W z, k(e_a)> / sqrt(d),   z = MLP(LayerNorm-per-layer(h_s)),   k = MLP(e_a)

* h_s: Ornith's last-prompt-token hidden states at several layers for the decision context (objective + full
  episode history + latest observation), from ``OrnithScorer``.
* e_a: a frozen representation of the candidate's semantics (Ornith embedding of the canonical action text, the
  ``act`` row of ``reps_v2/full.npz``) — candidates are scored by meaning, not by index.
* Trained by regression on real Monte Carlo returns (gamma 0.9, LC's measure) of the behaviour policy (Ornith's
  candidate prior mixed with uniform exploration): Q^beta, no bootstrapping, so it cannot run above the returns it
  saw (the failure of Path B's imagined values). The policy that uses it is a one-step improvement of Ornith's prior:
  pi(a|s) ~ p_O(a|s) exp(beta * A(s, a)),  A = Q - E_{a ~ p_O}[Q].
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from . import HOME


class OrnithCritic(nn.Module):
    def __init__(self, n_layers: int, d_model: int, act_table: torch.Tensor, d: int = 256, hidden: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.state = nn.Sequential(nn.Linear(n_layers * d_model, hidden), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, d), nn.GELU())
        self.register_buffer("act_table", act_table.float())
        self.act_norm = nn.LayerNorm(act_table.shape[1], elementwise_affine=False)
        self.keys = nn.Sequential(nn.Linear(act_table.shape[1], 256), nn.GELU(), nn.Linear(256, d))
        self.q = nn.Linear(d, d)
        self.v = nn.Linear(d, 1)
        self.d = d

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden [B, L, D] -> Q [B, A]"""
        x = torch.cat([n(hidden[:, i]) for i, n in enumerate(self.norms)], -1)
        z = self.state(x)
        k = self.keys(self.act_norm(self.act_table))                     # [A, d]
        return self.v(z) + (self.q(z) @ k.T) / math.sqrt(self.d)

    @torch.no_grad()
    def advantage(self, hidden: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        """A(s, a) = Q(s, a) - E_{a ~ p_O(.|s)} Q(s, a)   (p_O = softmax of Ornith's candidate log-probabilities)"""
        self.eval()
        q = self(hidden)
        p = torch.softmax(logp.float(), -1)
        return q - (p * q).sum(-1, keepdim=True)


def act_table(path: Optional[Path] = None) -> torch.Tensor:
    path = path or HOME / "data" / "reps_v2" / "full.npz"
    return torch.from_numpy(np.asarray(np.load(path, allow_pickle=True)["act"], np.float32))


def save_critic(model: OrnithCritic, path: Path, meta: Dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_critic(path: str, device: str = "cuda") -> OrnithCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    model = OrnithCritic(m["n_layers"], m["d_model"], act_table(), d=m.get("d", 256), hidden=m.get("hidden", 512))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()
