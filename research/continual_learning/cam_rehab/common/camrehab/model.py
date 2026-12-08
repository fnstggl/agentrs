"""CamResearchModel: CAM Live's experiential learning stack at CPU size (research copy, never deployed).

CAM modules (imported unmodified from the research copy of c8db8c48a): ExperientialCore, DecisionTrunk, FeatureMap,
CandidateAttention, GoalValueHead, OutcomeHead, LatentTransition, FastPrior / FastBeliefState.
Non-CAM parts (documented simplifications, see cam_rehab/A/RESULTS.md "simplifications"):
  * FrozenProxy  — fixed random tanh features of the raw item / action / goal vectors. Stands in for the frozen 9B
                   backbone embedding followed by the detached ``sem_proj`` (both frozen in live CAM). Buffers only.
  * VectorTokenizer — trainable content, kind and exact-value channels (live: ExperienceTokenizer's trainable parts).
  * act_enc / goal_enc / q_emb — trainable linear encoders (live: Action / Goal / Query encoders).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from camlive_c8db8c48a.contracts import OutcomeKind
from camlive_c8db8c48a.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS, TokenBatch
from camlive_c8db8c48a.nn.core import ExperientialCore
from camlive_c8db8c48a.nn.decision import DecisionTrunk, FeatureMap
from camlive_c8db8c48a.nn.fast import FastBeliefState, FastPrior
from camlive_c8db8c48a.predict.lc import CandidateAttention, GoalValueHead, OutcomeHead
from camlive_c8db8c48a.predict.world import LatentTransition, transition_nll  # noqa: F401  (re-exported)

KIND_OBS, KIND_ACT, KIND_OUT = 0, 1, 2
N_KINDS = 3


@dataclass
class ModelConfig:
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    n_slots: int = 4
    n_features: int = 16
    head_hidden: int = 64
    n_members: int = 3
    d_sem: int = 48               # width of the frozen proxy features
    fast_forgetting: float = 0.999   # live nn.fast_forgetting (audit §3)
    fast_change_h: float = 12.0
    activation_checkpoint: bool = False   # CAM's core recomputes activations in backward; identical values, slower
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class FrozenProxy(nn.Module):
    """y = tanh(W x + c) with fixed random W, c (buffers: never trained, never in an optimizer, never in
    ``parameters()``). Proxy for the frozen backbone's semantic embedding + detached sem_proj."""

    def __init__(self, d_in: int, d_out: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.register_buffer("W", torch.randn(d_in, d_out, generator=g) * (1.5 / math.sqrt(max(1, d_in))))
        self.register_buffer("c", torch.randn(d_out, generator=g) * 0.3)

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(x @ self.W + self.c)


class VectorTokenizer(nn.Module):
    """x = content(proxy(raw)) + kind embedding + value(raw): the trainable channels of CAM's ExperienceTokenizer."""

    def __init__(self, d_raw: int, d_sem: int, d: int):
        super().__init__()
        self.content = nn.Linear(d_sem, d)
        self.kind = nn.Embedding(N_KINDS, d)
        self.value = nn.Linear(d_raw, d, bias=False)
        nn.init.normal_(self.kind.weight, std=0.02)
        nn.init.normal_(self.value.weight, std=0.02)

    def forward(self, sem: Tensor, raw: Tensor, kinds: Tensor) -> Tensor:
        return self.content(sem) + self.kind(kinds) + self.value(raw)


@dataclass
class DecisionInputs:
    items: Tensor        # [B, T, d_item] float32 raw item vectors
    kinds: Tensor        # [B, T] long
    time: Tensor         # [B, T] float64 seconds
    pad: Tensor          # [B, T] bool (True = real)
    cands: Tensor        # [B, N, d_act]
    cand_mask: Tensor    # [B, N] bool
    goal: Tensor         # [B, d_goal]

    def take(self, idx) -> "DecisionInputs":
        return DecisionInputs(*(getattr(self, f)[idx] for f in ("items", "kinds", "time", "pad", "cands", "cand_mask",
                                                                 "goal")))


@dataclass
class DecisionOut:
    b: Tensor
    h: Tensor
    pad: Tensor
    e_a: Tensor
    e_g: Tensor
    z: Tensor            # [B, N, D]
    phi: Tensor          # [B, N, 1, F]
    q_logit: Tensor      # [B, N, M]
    ver_logit: Tensor    # [B, N]


class CamResearchModel(nn.Module):
    """See module docstring. ``raw_dims`` = {"item": d_item, "act": d_act, "goal": d_goal, "obs": n_obs}."""

    def __init__(self, cfg: ModelConfig, raw_dims: Dict[str, int]):
        super().__init__()
        self.cfg, self.raw_dims = cfg, dict(raw_dims)
        d, s = cfg.d_model, cfg.seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(s)
            self.proxy_item = FrozenProxy(raw_dims["item"], cfg.d_sem, 1000 + s)
            self.proxy_act = FrozenProxy(raw_dims["act"], cfg.d_sem, 2000 + s)
            self.proxy_goal = FrozenProxy(raw_dims["goal"], cfg.d_sem, 3000 + s)
            self.tok = VectorTokenizer(raw_dims["item"], cfg.d_sem, d)
            self.core = ExperientialCore(d, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.n_slots, state_every=2,
                                         gate_bias=-2.0)
            self.core.activation_checkpoint = bool(cfg.activation_checkpoint)
            self.act_enc = nn.Linear(cfg.d_sem, d)
            self.goal_enc = nn.Linear(cfg.d_sem, d)
            self.q_emb = nn.Parameter(torch.randn(1, 1, d) * 0.5)        # one outcome query: verified progress
            self.trunk = DecisionTrunk(d, cfg.d_ff)
            self.attend = CandidateAttention(d)
            self.feature_map = FeatureMap(d, max(8, d // 2), cfg.n_features)
            self.fast_prior = FastPrior(cfg.n_features, prior_var=1.0, noise=0.5, noise_mode="nig")
            self.heads = nn.ModuleDict({
                "lcl_value": GoalValueHead(d, cfg.head_hidden, cfg.n_members, s + 101),
                "lcl_verified": OutcomeHead(d, 1, cfg.head_hidden),
                "world": OutcomeHead(d, 2 * raw_dims["obs"], cfg.head_hidden),
                "transition": LatentTransition(d, hidden=cfg.head_hidden, n_members=3, d_time=16, seed=s + 11),
            })
        self._init_state = copy.deepcopy(self.state_dict())
        self.removed: set = set()            # research ablation switches ("remove"); empty = faithful

    # ------------------------------------------------------------------------------------------------ groups
    EXP_MODULES = ("tok", "core", "act_enc", "goal_enc", "q_emb", "trunk", "attend", "feature_map", "fast_prior")

    def param_groups(self) -> Dict[str, List[nn.Parameter]]:
        """The two live learner groups (``experiential``, ``heads``); the proxy has buffers only."""
        exp, heads = [], []
        for n, p in self.named_parameters():
            (heads if n.startswith("heads.") else exp).append(p)
        return {GROUP_EXPERIENTIAL: exp, GROUP_HEADS: heads}

    CORE_STATE = ("slot_init", "slot_read_norm", "elapsed_proj", "fresh_emb", "write_q_norm", "write_attn", "cand_norm",
                  "gate_slot", "gate_cand", "persist_rho", "direct_norm", "direct", "state_read", "out_norm")

    @staticmethod
    def module_group_of(name: str) -> str:
        if name.startswith("heads."):
            return name.split(".")[1]
        top = name.split(".")[0]
        if top == "tok":
            return "tokenizer"
        if top == "core":
            sub = name.split(".")[1]
            return "core_state" if sub in CamResearchModel.CORE_STATE else "core_blocks"
        if top in ("act_enc", "goal_enc", "q_emb"):
            return "encoders"
        if top == "attend":
            return "lcl_attend"
        return top          # trunk, feature_map, fast_prior

    def module_groups(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for n, _ in self.named_parameters():
            out.setdefault(self.module_group_of(n), []).append(n)
        return out

    def frozen_parameter_names(self) -> List[str]:
        return [n for n, _ in self.named_buffers() if n.startswith("proxy_")]

    def init_state(self) -> Dict[str, Tensor]:
        return self._init_state

    # ------------------------------------------------------------------------------------------------ forward
    def encode_context(self, x: DecisionInputs):
        sem = self.proxy_item(x.items)
        emb = self.tok(sem, x.items, x.kinds) * x.pad.unsqueeze(-1).to(sem.dtype)
        B, T = x.pad.shape
        tb = TokenBatch(x=emb, pad_mask=x.pad, time=x.time, kind_ids=x.kinds,
                        values=torch.zeros(B, T, 1, dtype=torch.float64),
                        value_mask=torch.zeros(B, T, 1, dtype=torch.bool))
        return self.core(tb, None)          # persistent state disabled, as live (persist.enabled False)

    def encode_actions(self, cands: Tensor) -> Tensor:
        return self.act_enc(self.proxy_act(cands))

    def encode_goal(self, goal: Tensor) -> Tensor:
        return self.goal_enc(self.proxy_goal(goal))

    def latent(self, b: Tensor, h: Tensor, pad: Tensor, e_a: Tensor, e_g: Tensor) -> Tensor:
        """LCLLoss._z: z = DecisionTrunk(b, e_a, e_g) + CandidateAttention(e_a, h, pad). Ablation "remove" (research
        only): ``trunk`` -> z = RMS-normalised e_a + b + e_g (no trunk parameters); ``lcl_attend`` -> no attention."""
        rm = self.removed
        if "trunk" in rm:
            u = e_a + (b + e_g).unsqueeze(1)
            z = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-6)
        else:
            z = self.trunk(b, e_a, e_g)
        if "lcl_attend" not in rm:
            z = z + self.attend(e_a, h, pad)
        return z

    def features(self, z: Tensor) -> Tensor:
        B = z.shape[0]
        return self.feature_map(z, self.q_emb.expand(B, 1, -1))

    def decide_forward(self, x: DecisionInputs, with_phi: bool = True) -> DecisionOut:
        out = self.encode_context(x)
        e_a, e_g = self.encode_actions(x.cands), self.encode_goal(x.goal)
        z = self.latent(out.b, out.h, x.pad, e_a, e_g)
        phi = self.features(z) if with_phi else None
        q = self.heads["lcl_value"](z)
        v = self.heads["lcl_verified"](z)[..., 0]
        return DecisionOut(out.b, out.h, x.pad, e_a, e_g, z, phi, q, v)

    def world_pred(self, z: Tensor):
        o = self.heads["world"](z)
        n = self.raw_dims["obs"]
        return o[..., :n], o[..., n:].clamp(-8.0, 4.0)

    def new_fast_state(self, **kw) -> FastBeliefState:
        kw.setdefault("forgetting", self.cfg.fast_forgetting)
        kw.setdefault("change_h", self.cfg.fast_change_h)
        return FastBeliefState(self.fast_prior, **kw)

    def count(self) -> Dict[str, int]:
        g = {}
        for n, p in self.named_parameters():
            k = self.module_group_of(n)
            g[k] = g.get(k, 0) + p.numel()
        g["_experiential_total"] = sum(p.numel() for p in self.param_groups()[GROUP_EXPERIENTIAL])
        g["_heads_total"] = sum(p.numel() for p in self.param_groups()[GROUP_HEADS])
        g["_frozen_proxy_buffers"] = sum(b.numel() for n, b in self.named_buffers() if n.startswith("proxy_"))
        return g


FAST_KIND = OutcomeKind.REAL
