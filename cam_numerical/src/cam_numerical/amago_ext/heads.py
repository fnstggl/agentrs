"""Semantic action heads for AMAGO (CAM-original glue; AMAGO is unmodified).

AMAGO's discrete heads (``amago.nets.actor_critic.Actor`` / ``NCritics``) emit one output unit per action index, so
a learner must discover from scratch which index the text "installing cache (redis) failed" is about. Here every
action is represented by its *semantics* — a frozen row of the same representation family the observations use
(``reps.py``: ``act`` table; PCA / Ornith embedding of the canonical action text, or the parsed (op, component,
variant)) — and scored against the trajectory state, as DRRN does for text-game actions (He et al. 2016,
Q(s, a) = f(s) . g(a)):

* actor:  logits_i[g] = <q_g(h), k(e_i)> / sqrt(d)
* critic: Q_i[c, g]   = V_{c,g}(h) + <q_{c,g}(h), k_c(e_i)> / sqrt(d)   (dueling form, per ensemble member c)

Both subclass AMAGO's ``BaseActorHead`` / ``BaseCriticHead`` and keep their input / output contracts (shapes,
multi-gamma outputs, one-hot action selection), so AMAGO's losses, filters, target networks and PopArt are used
unchanged. The action set is ServiceLab's fixed 32 actions here; a state-dependent candidate set only changes where
``e_i`` comes from (a per-step candidate table in the observation, passed through ``straight_from_obs``).
"""
from __future__ import annotations

import math
from typing import Optional, Type

import gin
import numpy as np
import torch
from einops import rearrange
from torch import nn

from amago.nets.actor_critic import BaseActorHead, BaseCriticHead, _EinMixEnsemble
from amago.nets.ff import MLP
from amago.nets.policy_dists import Discrete, PolicyOutput, TanhGaussian


def _action_table(path: str) -> torch.Tensor:
    t = np.load(path, allow_pickle=True)["act"]
    return torch.from_numpy(np.asarray(t, np.float32))


class _ActionKeys(nn.Module):
    def __init__(self, table_path: str, d: int, d_hidden: int = 128):
        super().__init__()
        tab = _action_table(table_path)
        self.register_buffer("table", tab)
        self.norm = nn.LayerNorm(tab.shape[1], elementwise_affine=False) if tab.shape[1] > 1 else nn.Identity()
        self.net = nn.Sequential(nn.Linear(tab.shape[1], d_hidden), nn.LeakyReLU(), nn.Linear(d_hidden, d))

    def forward(self) -> torch.Tensor:          # [A, d]
        return self.net(self.norm(self.table))


@gin.configurable
class SemanticActor(BaseActorHead):
    def __init__(self, state_dim: int, action_dim: int, discrete: bool, gammas: torch.Tensor,
                 table_path: str = gin.REQUIRED, d_key: int = 64, n_layers: int = 2, d_hidden: int = 256,
                 activation: str = "leaky_relu", dropout_p: float = 0.0,
                 continuous_dist_type: Type[PolicyOutput] = TanhGaussian,
                 discrete_dist_type: Type[PolicyOutput] = Discrete):
        super().__init__(state_dim=state_dim, action_dim=action_dim, discrete=discrete, gammas=gammas,
                         continuous_dist_type=continuous_dist_type, discrete_dist_type=discrete_dist_type)
        assert discrete, "semantic heads score a discrete candidate set"
        self.keys = _ActionKeys(table_path, d_key)
        assert self.keys.table.shape[0] == action_dim, "action table rows must match the action space"
        self.query = MLP(d_inp=state_dim, d_hidden=d_hidden, n_layers=n_layers, d_output=d_key * self.num_gammas,
                         dropout_p=dropout_p, activation=activation)
        self.d_key = d_key

    def actor_network_forward(self, state, log_dict: Optional[dict] = None, straight_from_obs=None):
        q = rearrange(self.query(state), "b l (g d) -> b l g d", g=self.num_gammas)
        k = self.keys()                                       # [A, d]
        return torch.einsum("blgd,ad->blga", q, k) / math.sqrt(self.d_key)


@gin.configurable
class SemanticCritics(BaseCriticHead):
    def __init__(self, state_dim: int, action_dim: int, discrete: bool, gammas: torch.Tensor, num_critics: int,
                 table_path: str = gin.REQUIRED, d_key: int = 64, d_hidden: int = 256, n_layers: int = 2,
                 dropout_p: float = 0.0, activation: str = "leaky_relu"):
        super().__init__(state_dim=state_dim, action_dim=action_dim, discrete=discrete, gammas=gammas,
                         num_critics=num_critics)
        assert discrete
        self.d_key = d_key
        self.keys = nn.ModuleList([_ActionKeys(table_path, d_key) for _ in range(num_critics)])
        self.net = _EinMixEnsemble(ensemble_size=num_critics, inp_dim=state_dim, d_hidden=d_hidden,
                                   n_layers=n_layers, out_dim=self.num_gammas * (d_key + 1), dropout_p=dropout_p,
                                   activation=activation)

    def __len__(self):
        return self.num_critics

    def critic_network_forward(self, state, action, log_dict: Optional[dict] = None):
        K, B, L, G, D = action.shape
        assert K == 1
        out, _ = self.net(state)                                            # [B, L, C, G*(d+1)]
        out = rearrange(out, "b l c (g e) -> b l c g e", g=self.num_gammas)
        v, q = out[..., :1], out[..., 1:]                                    # [B,L,C,G,1], [B,L,C,G,d]
        k = torch.stack([kk() for kk in self.keys])                         # [C, A, d]
        adv = torch.einsum("blcgd,cad->blcga", q, k) / math.sqrt(self.d_key)
        qa = v + adv                                                         # [B, L, C, G, A]
        qa = rearrange(qa, "b l c g a -> 1 b l c g a")
        return (qa * action.unsqueeze(3)).sum(-1, keepdims=True)             # [1, B, L, C, G, 1]
