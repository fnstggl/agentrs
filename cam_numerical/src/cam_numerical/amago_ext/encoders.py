"""AMAGO timestep encoder over frozen text-representation tables (CAM-original glue; AMAGO itself is unmodified).

Subclasses AMAGO's ``TstepEncoder`` (``amago/nets/tstep_encoders.py``) and follows its ``FFTstepEncoder``
pattern (project observation, concatenate the previous action / reward features, MLP, layer norm). The only
addition is a frozen lookup: ``obs_id`` / ``goal_id`` (rows written by ``envs.servicelab_meta``) are mapped to the
vectors of one representation table (``cam_numerical.reps``), followed by a *trainable* linear projection of the
same output width for every table, so representation arms differ only in the frozen table.
"""
from __future__ import annotations

from typing import Optional

import gin
import numpy as np
import torch
from torch import nn

from amago.nets.tstep_encoders import TstepEncoder, register_tstep_encoder
from amago.nets import ff
from amago.nets.utils import symlog


@gin.configurable
@register_tstep_encoder("cam_text_table")
class TextTableTstepEncoder(TstepEncoder):
    def __init__(self, obs_space, rl2_space, table_path: str = gin.REQUIRED, d_obs: int = 128, d_goal: int = 64,
                 d_hidden: int = 256, d_output: int = 256, n_layers: int = 2, input_norm: bool = True,
                 hide_rl2s: bool = False, hide_rewards: bool = False, activation: str = "leaky_relu"):
        super().__init__(obs_space=obs_space, rl2_space=rl2_space, hide_rl2s=hide_rl2s, hide_rewards=hide_rewards)
        tab = np.load(table_path, allow_pickle=True)
        obs_t = torch.from_numpy(np.asarray(tab["obs"], np.float32))
        goal_t = torch.from_numpy(np.asarray(tab["goal"], np.float32))
        self.obs_table = nn.Embedding.from_pretrained(obs_t, freeze=True)
        self.goal_table = nn.Embedding.from_pretrained(goal_t, freeze=True)
        # input normalisation: standardise each frozen table once (statistics of the table, not of outcomes)
        self.obs_norm = nn.LayerNorm(obs_t.shape[1], elementwise_affine=False) if input_norm and obs_t.shape[1] > 1 \
            else nn.Identity()
        self.goal_norm = nn.LayerNorm(goal_t.shape[1], elementwise_affine=False) if input_norm and goal_t.shape[1] > 1 \
            else nn.Identity()
        self.obs_proj = nn.Linear(obs_t.shape[1], d_obs)          # trainable: representation C for the full table
        self.goal_proj = nn.Linear(goal_t.shape[1], d_goal)
        aux_dim = obs_space["aux"].shape[-1]
        in_dim = d_obs + d_goal + aux_dim + rl2_space.shape[-1]
        self.base = ff.MLP(d_inp=in_dim, d_hidden=d_hidden, n_layers=n_layers, d_output=d_output,
                           activation=activation)
        self.out_norm = nn.LayerNorm(d_output)
        self._emb_dim = d_output

    def inner_forward(self, obs, rl2s, log_dict: Optional[dict] = None):
        oid = obs["obs_id"][..., 0].long()
        gid = obs["goal_id"][..., 0].long()
        o = self.obs_proj(self.obs_norm(self.obs_table(oid)))
        g = self.goal_proj(self.goal_norm(self.goal_table(gid)))
        x = torch.cat([o, g, obs["aux"].float(), symlog(rl2s.float())], dim=-1)
        return self.out_norm(self.base(x))

    @property
    def emb_dim(self) -> int:
        return self._emb_dim
