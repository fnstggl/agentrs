"""Path B: ARROW (Cerenaut/ARROW @ cb05e7d, DreamerV3 + continual replay) as CAM's numerical experiential core.

Upstream code is imported unchanged from ``cam_reuse/third_party/arrow`` (rssm.py, wm.py, ac.py, replay.py, vae.py;
sha256 in SHA256SUMS):

* ``rssm.Rssm`` - recurrent state-space model (GRU deterministic state, 32x32 / configurable categorical latent,
  straight-through, 1 % unimix), representation and transition networks;
* ``wm.WorldModel.compute_loss`` - DreamerV3 KL balancing (dyn 0.5 / rep 0.1, free bits 1), reconstruction,
  symlog reward, continue BCE;
* ``ac.ActorCritic`` - twohot symlog critic (255 bins, zero-initialised output), ``compute_loss`` (REINFORCE with a
  value baseline and percentile return normalisation, entropy), ``ac.train_ac_from_wm`` (the training loop: return
  scale EMA, entropy coefficient 3e-4, grad clip 100);
* ``replay.FifoReplay`` / ``LongTermReplay`` / ``MultiTypeReplay`` - ARROW's recent FIFO + reservoir long-term
  (distribution-matching) replay and their 50/50 mixture.

Compatibility changes (each the smallest that makes the upstream code accept CAM's interface; listed in
CAM_REUSE.md section 6 with what they change):

C1  Observations are vectors, not 64x64 images: the encoder/decoder modules are replaced after construction by MLPs
    (DreamerV3's vector path: symlog input). Observations are stored as [D, 1, 1] so rssm.py / wm.py run unchanged.
    The observation is [P_o e(observation text), P_g e(objective text)], e = Ornith embedding, P = fixed PCA.
C2  Actions are semantic: the RSSM's action input is the action's embedding P_a e(action text) instead of a one-hot
    (rssm.Recurrent takes any a_dim-vector). The actor is a candidate scorer, logits_k = <f(s), g(e_k)> / sqrt(d)
    over the state's candidate set (masked), replacing the fixed-size softmax head. ``ActorCritic.compute_loss`` is
    unchanged (actions are one-hot over the candidate set, which is exactly what it expects).
C3  ``ac.dream_rollout`` is replaced by :func:`dream_rollout` (``train_ac_from_wm`` looks it up as a module global):
    the image-shape assert is dropped, the goal is appended to the actor-critic state, the candidate set of the last
    real context state is held fixed over the imagined horizon (ServiceLab's candidate set is state-independent, so
    this is exact there; in general it is an approximation, see CAM_REUSE.md), the sampled candidate's embedding is
    fed to the RSSM, and the final bootstrap uses V(s_H) instead of upstream's V(s_{H-1}) (ac.py:171).
C4  Replay stores a dictionary of fields (plus candidate ids, mask) with the same FIFO / reservoir / mixture rules.

Everything else - losses, optimisers, schedules inside ``train_ac_from_wm``, the latent, the critic - is upstream's.
"""
from __future__ import annotations

import copy
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributions as td
import torch.nn as nn
from torch.optim import Adam

import cam_reuse
from ..embed import EmbeddingCache, Projection

# ------------------------------------------------------------------------------------------------ upstream import
_ARROW = str(cam_reuse.THIRD_PARTY / "arrow")
if _ARROW not in sys.path:
    sys.path.insert(0, _ARROW)
import rssm as arrow_rssm  # noqa: E402  (upstream, unchanged)
import wm as arrow_wm  # noqa: E402
import ac as arrow_ac  # noqa: E402
import replay as arrow_replay  # noqa: E402
from sortedcontainers import SortedList  # noqa: E402

get_mlp_layers = arrow_rssm.get_mlp_layers
symlog, symexp = arrow_wm.symlog, arrow_wm.symexp


# ------------------------------------------------------------------------------------------------ configuration
@dataclass
class ArrowConfig:
    d_obs: int = 128              # PCA dims of the observation-text embedding
    d_goal: int = 32              # PCA dims of the objective-text embedding
    d_act: int = 64               # PCA dims of the action-text embedding
    latent: Tuple[int, int] = (16, 16)
    h_dim: int = 256
    mlp_features: int = 256
    mlp_layers: int = 2
    enc_hidden: int = 256
    scorer_d: int = 128
    k_max: int = 32
    chunk_t: int = 32             # replay chunk length (ARROW data_t; 512 upstream for Atari)
    fifo_chunks: int = 64
    ltdm_chunks: int = 64
    mb_t: int = 16
    mb_n: int = 16
    wm_lr: float = 1e-4           # upstream config wm_lr
    ac_lr: float = 3e-5           # upstream train_ac_from_wm default
    wm_steps: int = 8             # world-model steps per training phase
    ac_steps: int = 8             # actor-critic steps per training phase
    dream_steps: int = 15
    ac_n_sync: int = 32
    train_every: int = 1          # env steps between training phases
    warmup_steps: int = 20        # env steps before the first training phase
    reward_head: str = "mse"      # "mse" (ARROW wm.py) | "twohot" (DreamerV3: symlog twohot, zero-init output; C9)
    # observational learning (CAM Reuse, not upstream): a third replay buffer of other agents' experience from the
    # common store (e.g. Ornith's), sampled with weight obs_weight next to ARROW's FIFO / LTDM, and an optional
    # behaviour-cloning term on the actor for its actions (bc_coef; 0 = world-model / imagination learning only)
    obs_chunks: int = 0
    obs_weight: float = 0.2
    bc_coef: float = 0.0
    ac_start_wm_updates: int = 0  # world-model updates before actor-critic training starts (ARROW train.py
                                  # pretrains the world model before the first actor-critic phase)
    # Plan2Explore (dreamerv3-torch exploration.py, MIT; defaults there: 10 models, 4x400, target stoch, log)
    expl_intr_scale: float = 0.0  # 0 = off (pure ARROW)
    expl_extr_scale: float = 1.0
    disag_models: int = 5
    disag_layers: int = 3
    disag_units: int = 256
    disag_log: bool = True
    seed: int = 0
    device: str = "cuda"


# ------------------------------------------------------------------------------------------------ C1: vector obs
class VecEncoder(nn.Module):
    def __init__(self, d_in: int, out: int, hidden: int):
        super().__init__()
        self.output_size = out
        self.net = nn.Sequential(*get_mlp_layers(d_in, out, hidden_features=hidden, layers=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(symlog(x.flatten(1)))


class VecDecoder(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int):
        super().__init__()
        self.d_out = d_out
        self.net = nn.Sequential(*get_mlp_layers(d_in, d_out, final_activation=None, hidden_features=hidden))

    def forward(self, zh: torch.Tensor) -> torch.Tensor:
        return self.net(zh.flatten(1)).view(-1, self.d_out, 1, 1)


# ------------------------------------------------------------------------------------------------ C9: reward head
class TwohotWorldModel(arrow_wm.WorldModel):
    """ARROW's ``WorldModel`` with DreamerV3's reward head: 255 symlog twohot bins (ARROW's own ``ac.rew_symlog_to_2hot``
    and bin layout), output layer zero-initialised, cross-entropy loss; the expected reward is
    ``symexp(softmax(logits) @ bins)``. ``compute_loss`` is upstream's line for line except the two reward lines.
    Why: ARROW regresses symlog reward with MSE from a randomly initialised output layer; with rare rewards its
    predictions on imagined (prior) states drift positive and the actor exploits them (dev runs: imagined
    lambda-return 1.46 > the maximum achievable 1.0). DreamerV3's head predicts exactly 0 until reward is observed."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        fcs = get_mlp_layers(self.zh_transform.out_features, arrow_ac.N_CRITIC_BINS, final_activation=None,
                             hidden_features=kw.get("mlp_features", 512), layers=kw.get("mlp_layers", 2))
        torch.nn.init.constant_(fcs[-1].weight, 0)
        torch.nn.init.constant_(fcs[-1].bias, 0)
        self.reward_fc = nn.Sequential(*fcs)
        self.register_buffer("symlog_bins", torch.linspace(-20, 20, arrow_ac.N_CRITIC_BINS).float().unsqueeze(1))

    def reward_value(self, zh: torch.Tensor) -> torch.Tensor:
        return symexp(self.reward_fc(zh).softmax(-1) @ self.symlog_bins)

    def compute_loss(self, actions, xs, rews, conts, resets):
        if len(actions.shape) == 2:
            raise ValueError("Time dimension required")
        _, n, _ = actions.shape
        init_z, init_h = self.rssm.initial_state(n)
        z_posts, z_samples, hiddens = self.rssm(init_z, actions, init_h, xs, resets)
        z_priors = self.rssm.transition(hiddens)
        dyn_loss_scale = 0.5
        rep_loss_scale = 0.1
        posts_dist = td.Categorical(logits=z_posts)
        posts_dist_sg = td.Categorical(logits=z_posts.detach())
        priors_dist = td.Categorical(logits=z_priors)
        priors_dist_sg = td.Categorical(logits=z_priors.detach())
        one = torch.tensor(1, device=z_posts.device)
        dyn_loss = td.kl_divergence(posts_dist_sg, priors_dist).sum(-1).maximum(one).mean()
        rep_losses = td.kl_divergence(posts_dist, priors_dist_sg).sum(-1).maximum(one)
        rep_loss = rep_losses.mean()
        z_repr_loss = dyn_loss_scale * dyn_loss + rep_loss_scale * rep_loss
        zhs = self.zh_transform(z_samples, hiddens)
        t, n, x = zhs.shape
        recon = self.decoder(zhs.view(-1, x)).view(t, n, *xs.shape[-3:])
        recon_losses = (recon - xs).square().sum([2, 3, 4])
        recon_loss = recon_losses.mean()
        rew_logp = self.reward_fc(zhs).log_softmax(-1)                                   # C9 (was: MSE)
        rews_loss = -(rew_logp * arrow_ac.rew_symlog_to_2hot(symlog(rews))).sum(-1).mean()  # C9
        conts_pred = self.continue_fc(zhs)
        conts_loss = torch.nn.functional.binary_cross_entropy(conts_pred, conts, reduction="mean")
        with torch.no_grad():
            low_kl = rep_losses < 1 + 1e-3
            metrics = {"Loss/kl": z_repr_loss, "Loss/recon": recon_loss, "Loss/rew": rews_loss, "Loss/cont": conts_loss,
                       "Metric/neg_cont_mean": conts_pred[conts == 0].mean(), "Metric/low_kl": low_kl.float().mean(),
                       "Metric/low_kl_recon_loss": recon_losses[low_kl].mean()}
        return z_repr_loss + recon_loss + rews_loss + conts_loss, metrics


# ------------------------------------------------------------------------------------------------ C2: scorer
class CandidateScorer(nn.Module):
    """logits_k = <f(s), g(e_k)> / sqrt(d) over the bound candidate set; masked entries get -1e9 (finite)."""

    def __init__(self, s_dim: int, a_dim: int, d: int):
        super().__init__()
        self.d = d
        self.fs = nn.Sequential(*get_mlp_layers(s_dim, d, final_activation=None))
        self.fa = nn.Sequential(*get_mlp_layers(a_dim, d, final_activation=None))
        self._c: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def bind(self, cand_emb: torch.Tensor, cand_mask: torch.Tensor) -> "CandidateScorer":
        self._c = (cand_emb, cand_mask)
        return self

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        e, m = self._c
        logits = (self.fs(s).unsqueeze(-2) * self.fa(e)).sum(-1) / math.sqrt(self.d)
        return logits.masked_fill(~m, -1e9).log_softmax(-1)


# ------------------------------------------------------------------------------------------------ exploration
class Plan2ExploreDisag(nn.Module):
    """The ensemble-disagreement part of dreamerv3-torch's ``exploration.Plan2Explore`` (third_party/dreamerv3_torch,
    MIT, @ 6ef8646): K MLP heads predict the next posterior stochastic state from the model feature
    (``disag_target = "stoch"``, ``disag_offset = 1``, ``disag_action_cond = False``); each head is a unit-variance
    Gaussian, so ``-log_prob`` is the squared error up to a constant (``_train_ensemble``); the intrinsic reward is
    ``log(mean_dims(std_over_heads(pred)))`` (``_intrinsic_reward``). Only the network class (ARROW's MLP layers
    instead of dreamerv3-torch's ``networks.MLP``) and the time axis (ARROW is [T, N], dreamerv3-torch [N, T])
    differ."""

    def __init__(self, feat: int, target: int, models: int, layers: int, units: int, log: bool, lr: float):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(*get_mlp_layers(feat, target, final_activation=None,
                                                                  hidden_features=units, layers=layers))
                                    for _ in range(models)])
        self.log = log
        self.opt = Adam(self.parameters(), lr=lr)

    def train_step(self, feat: torch.Tensor, stoch: torch.Tensor) -> float:
        inputs, targets = feat[:-1].detach(), stoch[1:].detach()          # disag_offset = 1 on the time axis
        preds = [h(inputs) for h in self.heads]
        likes = torch.stack([td.Normal(p, 1.0).log_prob(targets).mean() for p in preds])
        loss = -likes.mean()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 100)
        self.opt.step()
        return float(loss.detach())

    @torch.no_grad()
    def intrinsic(self, feat: torch.Tensor) -> torch.Tensor:
        preds = torch.stack([h(feat) for h in self.heads], 0)
        disag = preds.std(0).mean(-1, keepdim=True)
        return disag.log() if self.log else disag


# ------------------------------------------------------------------------------------------------ C4: replay
class _Fields:
    def _alloc(self, t: int, n: int, spec: Dict[str, Tuple[tuple, torch.dtype]], device="cpu") -> None:
        self.t, self.n, self.spec = t, n, spec
        self.f = {k: torch.zeros(t, n, *s, dtype=dt, device=device) for k, (s, dt) in spec.items()}

    def minibatch(self, mb_t: int, mb_n: int, mb_device: str = "cpu") -> Dict[str, torch.Tensor]:
        # == replay.Replay.minibatch (same window and slot sampling), for every field (gather instead of stack)
        t_size = min(mb_t, self.t)
        t0 = np.random.randint(0, self.t - t_size + 1, size=mb_n)
        ns = np.random.randint(0, self.n_valid, size=mb_n)
        dev = next(iter(self.f.values())).device
        ti = torch.as_tensor(t0, device=dev)[None, :] + torch.arange(t_size, device=dev)[:, None]   # [t, n]
        ni = torch.as_tensor(ns, device=dev)[None, :].expand(t_size, mb_n)
        return {k: v[ti, ni].to(mb_device) for k, v in self.f.items()}


class FieldFifo(_Fields, arrow_replay.FifoReplay):
    def __init__(self, t: int, n: int, spec, device="cpu"):
        arrow_replay.Replay.__init__(self)
        self._alloc(t, n, spec, device)
        self.n_idx = 0

    def add(self, **b: torch.Tensor) -> None:                   # == FifoReplay.add
        dn = next(iter(b.values())).shape[1]
        idx = (self.n_idx + torch.arange(dn)) % self.n
        for k, v in b.items():
            self.f[k][:, idx] = v.to(self.f[k].device)
        self.n_idx = int((self.n_idx + dn) % self.n)
        self.n_valid = min(self.n_valid + dn, self.n)


class FieldLTDM(_Fields, arrow_replay.LongTermReplay):
    def __init__(self, t: int, n: int, spec, device="cpu"):
        arrow_replay.Replay.__init__(self)
        self._alloc(t, n, spec, device)
        self.collection = SortedList([(float("-inf"), i) for i in range(n)])
        self.n_valid = 0

    def add(self, **b: torch.Tensor) -> None:                   # == LongTermReplay.add (random-priority reservoir)
        for j in range(next(iter(b.values())).shape[1]):
            lp, li = self.collection[0]
            rp = float(np.random.randn())
            if rp > lp:
                del self.collection[0]
                self.collection.add((rp, li))
                self.n_valid = min(self.n, self.n_valid + 1)
                for k, v in b.items():
                    self.f[k][:, li] = v[:, j].to(self.f[k].device)


class FieldMulti(arrow_replay.MultiTypeReplay):
    def add(self, **b: torch.Tensor) -> None:
        # own experience goes to ARROW's two buffers (FIFO, LTDM); a third (observational) buffer is written only by
        # ArrowLearner.load_observational
        for r in self.replays[:2]:
            r.add(**b)

    def minibatch(self, mb_t: int, mb_n: int, mb_device: str = "cpu"):
        # == MultiTypeReplay.minibatch, restricted to sub-buffers that hold data
        ok = [(r, w) for r, w in zip(self.replays, self.sampling_weights) if r.n_valid > 0]
        r = random.choices([x for x, _ in ok], weights=[w for _, w in ok])[0]
        return r.minibatch(mb_t, mb_n, mb_device)

    @property
    def n_valid_total(self) -> int:
        return sum(r.n_valid for r in self.replays)


# ------------------------------------------------------------------------------------------------ C3: imagination
_BANK: Dict[int, torch.Tensor] = {}


@torch.no_grad()
def dream_rollout(wm, ac, data, n_sync: int = 1, n_steps: int = 16, discount: float = 0.997, lam: float = 0.95,
                  temperature: float = 1.0, n_ctx_frames: int = 4):
    """``ac.dream_rollout`` with the C3 changes; the lambda-return recursion is upstream's."""
    z, h = wm.rssm.initial_state(n_sync)
    dev = z.device
    no_reset = torch.zeros(n_sync, 1, device=dev)
    ctx = data.minibatch(n_ctx_frames, n_sync, mb_device=dev)
    _, z, h = wm.rssm(z, ctx["acts"], h, ctx["obss"], ctx["resets"], temperature=temperature)
    z, h = z[-1], h[-1]
    goal = ctx["obss"][-1, :, -ac.d_goal:, 0, 0]
    bank = _BANK[id(ac)]
    cids, cmask = ctx["cand_ids"][-1], ctx["cand_mask"][-1]
    cemb = bank[cids]
    ac.actor.bind(cemb, cmask)
    states, actions, rewards, returns_preds, conts = [], [], [], [], []
    for _ in range(n_steps):
        state = torch.cat([arrow_ac.zh_to_ac_state(z, h), goal], -1)
        zh = wm.zh_transform(z, h)
        reward = wm.reward_value(zh) if hasattr(wm, "reward_value") else symexp(wm.reward_fc(zh))
        expl = getattr(ac, "explorer", None)
        if expl is not None:                  # Plan2Explore: expl_extr_scale * r_ext + expl_intr_scale * r_int
            reward = ac.expl_extr_scale * reward + ac.expl_intr_scale * expl.intrinsic(zh)
        cont = wm.continue_fc(zh)
        action_log, returns_pred = ac(state)
        action = td.OneHotCategorical(logits=action_log).sample()
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        returns_preds.append(returns_pred)
        conts.append(cont)
        a_emb = (action.unsqueeze(-1) * cemb).sum(-2)
        _, z, h = wm.rssm(z, a_emb, h, None, no_reset, temperature=temperature)
    final_state = torch.cat([arrow_ac.zh_to_ac_state(z, h), goal], -1)
    states = torch.stack(states)
    actions = torch.stack(actions)
    rewards = torch.stack(rewards)
    returns_preds = torch.stack(returns_preds)
    lam_returns = torch.zeros_like(returns_preds)
    for t in reversed(range(n_steps)):
        if t == n_steps - 1:
            _, final_returns_pred = ac(final_state)              # V(s_H) (upstream: V(s_{H-1}))
            next_returns_pred = final_returns_pred
            next_r = final_returns_pred
        else:
            next_returns_pred = returns_preds[t + 1]
            next_r = lam_returns[t + 1]
        lam_returns[t] = rewards[t] + discount * conts[t] * ((1 - lam) * next_returns_pred + lam * next_r)
    return states, actions, rewards, lam_returns


arrow_ac.dream_rollout = dream_rollout          # C3: the one module-global train_ac_from_wm calls


# ------------------------------------------------------------------------------------------------ the learner
class ArrowLearner:
    """ARROW world model + candidate-scoring actor-critic over CAM's text interface, with ARROW's continual replay.

    Persistent lifetime state: both networks, both optimisers, both replay buffers, the projection, RNG and counters
    (:meth:`state` / :meth:`load_state`, written with CAM Live's checkpoint module)."""

    def __init__(self, cfg: ArrowConfig, emb: EmbeddingCache, proj: Dict[str, Projection], learn: bool = True):
        self.cfg, self.emb, self.proj, self.learn = cfg, emb, proj, learn
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        self.dev = torch.device(cfg.device)
        d_x = cfg.d_obs + cfg.d_goal
        self.d_x = d_x
        WM = TwohotWorldModel if cfg.reward_head == "twohot" else arrow_wm.WorldModel
        self.wm = WM(1, tuple(cfg.latent), cfg.d_act, cfg.h_dim, cnn_depth=8,
                     mlp_features=cfg.mlp_features, mlp_layers=cfg.mlp_layers)
        self.wm.rssm.image_embedder = VecEncoder(d_x, self.wm.rssm.image_embedder.output_size, cfg.enc_hidden)
        self.wm.decoder = VecDecoder(self.wm.zh_transform.out_features, d_x, cfg.enc_hidden)
        self.wm.to(self.dev)
        self.wm_opt = Adam(self.wm.parameters(), lr=cfg.wm_lr)
        s_dim = int(np.prod(cfg.latent)) + cfg.h_dim + cfg.d_goal
        self.ac = arrow_ac.ActorCritic(s_dim, 1)                 # upstream critic; actor replaced (C2)
        self.ac.actor = CandidateScorer(s_dim, cfg.d_act, cfg.scorer_d)
        self.ac.d_goal = cfg.d_goal
        self.ac.to(self.dev)
        self.aco = arrow_ac.ActorCriticOpt(self.ac, Adam(self.ac.parameters(), lr=cfg.ac_lr))
        spec = {"acts": ((cfg.d_act,), torch.float32), "obss": ((d_x, 1, 1), torch.float32),
                "rews": ((1,), torch.float32), "conts": ((1,), torch.float32), "resets": ((1,), torch.float32),
                "cand_ids": ((cfg.k_max,), torch.long), "cand_mask": ((cfg.k_max,), torch.bool),
                "next_idx": ((1,), torch.long)}
        self.spec = spec
        bufs = [FieldFifo(cfg.chunk_t, cfg.fifo_chunks, spec, self.dev),
                FieldLTDM(cfg.chunk_t, cfg.ltdm_chunks, spec, self.dev)]
        weights = [0.5, 0.5]
        if cfg.obs_chunks > 0:                       # observational buffer (filled once by load_observational)
            bufs.append(FieldFifo(cfg.chunk_t, cfg.obs_chunks, spec, self.dev))
            weights = [(1 - cfg.obs_weight) / 2, (1 - cfg.obs_weight) / 2, cfg.obs_weight]
        self.replay = FieldMulti(*bufs, sampling_weights=tuple(weights))
        self.explorer = None
        if cfg.expl_intr_scale > 0:
            self.explorer = Plan2ExploreDisag(self.wm.zh_transform.out_features, int(np.prod(cfg.latent)),
                                              cfg.disag_models, cfg.disag_layers, cfg.disag_units, cfg.disag_log,
                                              cfg.wm_lr).to(self.dev)
        self.ac.explorer = self.explorer
        self.ac.expl_intr_scale, self.ac.expl_extr_scale = cfg.expl_intr_scale, cfg.expl_extr_scale
        self.n_wm_updates = 0
        # action bank: id -> projected embedding of the action text (ids are stable per text)
        self.action_ids: Dict[str, int] = {}
        self.bank = torch.zeros(0, cfg.d_act, device=self.dev)
        _BANK[id(self.ac)] = self.bank
        self.stream: List[Dict[str, torch.Tensor]] = []        # current (incomplete) chunk
        self.n_env_steps = 0
        self.n_updates = 0
        self.metrics: Dict[str, float] = {}
        # acting state (filtered posterior of the current episode)
        self._z = self._h = None
        self._goal_text = ""

    # ---------------------------------------------------------------- representations
    def _pv(self, kind: str, text: str) -> np.ndarray:
        """Projected embedding of a text (memoised; the projection is fixed for the learner's life)."""
        c = self.__dict__.setdefault("_pcache", {})
        k = (kind, text)
        if k not in c:
            c[k] = self.proj[kind](self.emb.get([text]))[0].astype(np.float32)
        return c[k]

    def _x(self, obs_text: str, goal_text: str) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([self._pv("obs", obs_text), self._pv("goal", goal_text)]))

    # ---------------------------------------------------------------- vectorised acting (many envs, one learner)
    @torch.no_grad()
    def vec_observe(self, slots: Sequence[int], a_embs: torch.Tensor, obs_texts: Sequence[str],
                    goal_texts: Sequence[str], rews: Sequence[float], conts: Sequence[float],
                    resets: Sequence[bool], cand_texts: Sequence[Sequence[str]]) -> None:
        """One filtering step for N parallel episodes (slot i keeps its own posterior and replay stream). Same
        entry convention as :meth:`_observe`: (a_{t-1}, o_t, r_t, c_t, reset_t)."""
        n = len(slots)
        X = torch.stack([self._x(o, g) for o, g in zip(obs_texts, goal_texts)])            # [n, d_x]
        R = torch.tensor([[1.0 if r else 0.0] for r in resets])
        cands = [self._cands(c) for c in cand_texts]
        z, h = self._vz[list(slots)], self._vh[list(slots)]
        _, z2, h2 = self.wm.rssm(z, a_embs.to(self.dev).view(1, n, -1), h, X.to(self.dev).view(1, n, -1, 1, 1),
                                 R.to(self.dev).view(1, n, 1))
        self._vz[list(slots)], self._vh[list(slots)] = z2[-1], h2[-1]
        for j, i in enumerate(slots):
            st = self._vstreams[i]
            st.append({"acts": a_embs[j].cpu().float(), "obss": X[j].view(-1, 1, 1), "rews": torch.tensor([rews[j]]),
                       "conts": torch.tensor([conts[j]]), "resets": R[j], "cand_ids": cands[j][0],
                       "cand_mask": cands[j][1], "next_idx": torch.tensor([-1])})
            if len(st) == self.cfg.chunk_t:
                b = {k: torch.stack([s[k] for s in st]).unsqueeze(1) for k in st[0]}
                self.replay.add(**b)
                self._vstreams[i] = []

    def vec_init(self, n: int) -> None:
        self._vz, self._vh = self.wm.rssm.initial_state(n)
        self._vstreams = [[] for _ in range(n)]

    @torch.no_grad()
    def vec_policy(self, slots: Sequence[int], goal_texts: Sequence[str], cand_texts: Sequence[Sequence[str]]
                   ) -> torch.Tensor:
        """Action probabilities [n, k_max] (masked) for the given slots."""
        cands = [self._cands(c) for c in cand_texts]
        ids = torch.stack([c[0] for c in cands]).to(self.dev)
        mask = torch.stack([c[1] for c in cands]).to(self.dev)
        G = torch.from_numpy(np.stack([self._pv("goal", g) for g in goal_texts])).to(self.dev)
        s = torch.cat([arrow_ac.zh_to_ac_state(self._vz[list(slots)], self._vh[list(slots)]), G], -1)
        self.ac.actor.bind(self.bank[ids], mask)
        return self.ac.actor(s).exp()

    def _ids(self, texts: Sequence[str]) -> torch.Tensor:
        new = [t for t in texts if t not in self.action_ids]
        if new:
            e = torch.tensor(self.proj["act"](self.emb.get(new)), dtype=torch.float32, device=self.dev)
            for t in new:
                self.action_ids[t] = len(self.action_ids)
            self.bank = torch.cat([self.bank, e], 0)
            _BANK[id(self.ac)] = self.bank
        return torch.tensor([self.action_ids[t] for t in texts], dtype=torch.long)

    def _cands(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        k = len(texts)
        if k > self.cfg.k_max:
            raise ValueError(f"{k} candidates > k_max {self.cfg.k_max}")
        ids = torch.zeros(self.cfg.k_max, dtype=torch.long)
        mask = torch.zeros(self.cfg.k_max, dtype=torch.bool)
        ids[:k] = self._ids(texts)
        mask[:k] = True
        return ids, mask

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def begin_episode(self, goal_text: str, obs_text: str, cand_texts: Sequence[str]) -> None:
        self._goal_text = goal_text
        z, h = self.wm.rssm.initial_state(1)
        self._z, self._h = z, h
        self._observe(torch.zeros(self.cfg.d_act), obs_text, 0.0, 1.0, reset=True, cand_texts=cand_texts)

    @torch.no_grad()
    def _observe(self, a_emb: torch.Tensor, obs_text: str, rew: float, cont: float, reset: bool,
                 cand_texts: Sequence[str]) -> None:
        x = self._x(obs_text, self._goal_text)
        ids, mask = self._cands(cand_texts)
        a = a_emb.to(self.dev).view(1, 1, -1)
        _, z, h = self.wm.rssm(self._z, a, self._h, x.to(self.dev).view(1, 1, -1, 1, 1),
                               torch.tensor([[[1.0 if reset else 0.0]]], device=self.dev))
        self._z, self._h = z[-1], h[-1]
        self.stream.append({"acts": a_emb.cpu().float(), "obss": x.view(-1, 1, 1), "rews": torch.tensor([rew]),
                            "conts": torch.tensor([cont]), "resets": torch.tensor([1.0 if reset else 0.0]),
                            "cand_ids": ids, "cand_mask": mask, "next_idx": torch.tensor([-1])})
        if len(self.stream) == self.cfg.chunk_t:
            self._push_chunk()

    def _push_chunk(self) -> None:
        b = {k: torch.stack([s[k] for s in self.stream]).unsqueeze(1) for k in self.stream[0]}
        self.replay.add(**b)
        self.stream = []

    @torch.no_grad()
    def policy(self, cand_texts: Sequence[str]) -> np.ndarray:
        ids, mask = self._cands(cand_texts)
        s = torch.cat([arrow_ac.zh_to_ac_state(self._z, self._h), self._goal_vec()], -1)
        self.ac.actor.bind(self.bank[ids.to(self.dev)].unsqueeze(0), mask.to(self.dev).unsqueeze(0))
        logp = self.ac.actor(s)[0, :len(cand_texts)]
        return logp.exp().cpu().numpy()

    def _goal_vec(self) -> torch.Tensor:
        return torch.from_numpy(self._pv("goal", self._goal_text)).to(self.dev).view(1, -1)

    @torch.no_grad()
    def value(self) -> float:
        s = torch.cat([arrow_ac.zh_to_ac_state(self._z, self._h), self._goal_vec()], -1)
        return float(symexp(self.ac.critic(s).exp() @ self.ac.symlog_bins).item())

    def observe(self, action_text: str, obs_text: str, rew: float, achieved: bool,
                next_cand_texts: Sequence[str]) -> None:
        a_emb = self.bank[self.action_ids[action_text]].cpu()
        self._observe(a_emb, obs_text, rew, 0.0 if achieved else 1.0, reset=False, cand_texts=next_cand_texts)
        self.n_env_steps += 1
        if self.learn and self.n_env_steps >= self.cfg.warmup_steps and self.n_env_steps % self.cfg.train_every == 0:
            self.train_phase()

    # ---------------------------------------------------------------- learning
    def _ensure_data(self) -> bool:
        # the incomplete current chunk is trainable as soon as it is long enough for a minibatch window: copy it
        # into the FIFO only at chunk boundaries (upstream semantics); before the first full chunk, train on a
        # zero-padded snapshot is NOT done - training waits for a full chunk.
        return self.replay.n_valid_total > 0

    def train_phase(self) -> None:
        if not self._ensure_data():
            return
        cfg = self.cfg
        self.wm.train()
        for _ in range(cfg.wm_steps):
            mb = self.replay.minibatch(cfg.mb_t, cfg.mb_n, mb_device=self.dev)
            loss, m = self.wm.compute_loss(mb["acts"], mb["obss"], mb["rews"], mb["conts"], mb["resets"])
            self.wm_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1000)     # upstream train.py clip
            self.wm_opt.step()
            self.n_wm_updates += 1
            if self.explorer is not None:
                with torch.no_grad():
                    z0, h0 = self.wm.rssm.initial_state(mb["acts"].shape[1])
                    _, zs, hs = self.wm.rssm(z0, mb["acts"], h0, mb["obss"], mb["resets"])
                    feat = self.wm.zh_transform(zs, hs)
                self.metrics["expl/loss"] = self.explorer.train_step(feat, zs.flatten(-2))
        self.metrics.update({k: float(v.detach()) for k, v in m.items()})
        if cfg.bc_coef > 0 and len(self.replay.replays) > 2 and self.replay.replays[2].n_valid > 0:
            self.metrics["bc/nll"] = self._bc_step()
        if self.n_wm_updates < cfg.ac_start_wm_updates:
            return
        self.aco, perf = arrow_ac.train_ac_from_wm(self.wm, self.replay, cfg.ac_steps, n_sync=cfg.ac_n_sync,
                                                   dream_steps=cfg.dream_steps, aco=self.aco, lr=cfg.ac_lr)
        self.metrics["ac/lam_return_ema"] = float(perf)
        self.n_updates += 1

    # ---------------------------------------------------------------- observational learning (not upstream)
    def load_observational(self, episodes) -> int:
        """Write other agents' episodes (lists of common-contract ``Step``s, e.g. Ornith's) into the observational
        buffer with the same entry convention as the learner's own experience: (a_{t-1}, o_t, r_t, c_t, reset_t),
        plus ``next_idx`` = the index of the action that agent took at o_t (behaviour cloning target). Invalid
        generated actions (not actions of the environment) change nothing in the environment and are skipped."""
        buf = self.replay.replays[2]
        stream: List[Dict[str, torch.Tensor]] = []
        n = 0

        def push():
            nonlocal stream
            if len(stream) == self.cfg.chunk_t:
                b = {k: torch.stack([e[k] for e in stream]).unsqueeze(1) for k in stream[0]}
                buf.add(**b)
                stream = []

        for ep in episodes:
            steps = [s for s in ep if s.executed.op != "invalid"]
            if not steps:
                continue
            goal = steps[0].objective
            for k, st in enumerate(steps):
                texts = [c.text for c in st.candidates if c.op != "invalid"]
                ids, mask = self._cands(texts)
                nxt = texts.index(st.executed.text)
                if k == 0:
                    a = torch.zeros(self.cfg.d_act)
                    obs, r, c, reset = st.obs, 0.0, 1.0, 1.0
                else:
                    prev = steps[k - 1]
                    a = self.bank[self.action_ids[prev.executed.text]].cpu()
                    obs, r, c, reset = prev.next_obs, prev.reward, 0.0 if prev.achieved else 1.0, 0.0
                stream.append({"acts": a.float(), "obss": self._x(obs, goal).view(-1, 1, 1), "rews": torch.tensor([r]),
                               "conts": torch.tensor([c]), "resets": torch.tensor([reset]), "cand_ids": ids,
                               "cand_mask": mask, "next_idx": torch.tensor([nxt])})
                push()
                n += 1
            last = steps[-1]
            ids, mask = self._cands([c.text for c in last.candidates if c.op != "invalid"])
            stream.append({"acts": self.bank[self.action_ids[last.executed.text]].cpu().float(),
                           "obss": self._x(last.next_obs, goal).view(-1, 1, 1), "rews": torch.tensor([last.reward]),
                           "conts": torch.tensor([0.0 if last.achieved else 1.0]), "resets": torch.tensor([0.0]),
                           "cand_ids": ids, "cand_mask": mask, "next_idx": torch.tensor([-1])})
            push()
        return n

    def _bc_step(self) -> float:
        """Behaviour cloning of the observed agent's actions on the posterior states of observational sequences."""
        cfg = self.cfg
        mb = self.replay.replays[2].minibatch(cfg.mb_t, cfg.mb_n, mb_device=self.dev)
        with torch.no_grad():
            z0, h0 = self.wm.rssm.initial_state(mb["acts"].shape[1])
            _, zs, hs = self.wm.rssm(z0, mb["acts"], h0, mb["obss"], mb["resets"])
            goal = mb["obss"][:, :, -cfg.d_goal:, 0, 0]
            states = torch.cat([arrow_ac.zh_to_ac_state(zs, hs), goal], -1)
        self.ac.actor.bind(self.bank[mb["cand_ids"]], mb["cand_mask"])
        logp = self.ac.actor(states)                                         # [T, N, K]
        tgt = mb["next_idx"][..., 0]
        ok = tgt >= 0
        if not ok.any():
            return float("nan")
        nll = -logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)[ok].mean()
        self.aco.opt.zero_grad()
        (cfg.bc_coef * nll).backward()
        torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 100)
        self.aco.opt.step()
        return float(nll.detach())

    # ---------------------------------------------------------------- persistence
    def state(self):
        from cam_live.credit.checkpoint import CheckpointState, capture_rng, optimizer_state
        rep = {}
        names = [("fifo", self.replay.replays[0]), ("ltdm", self.replay.replays[1])] + \
            ([("obs", self.replay.replays[2])] if len(self.replay.replays) > 2 else [])
        for name, r in names:
            rep[name] = {"f": {k: v.detach().cpu().clone() for k, v in r.f.items()}, "n_valid": r.n_valid}
            if name in ("fifo", "obs"):
                rep[name]["n_idx"] = r.n_idx
            else:
                rep[name]["collection"] = list(r.collection)
        aux = {"replay": rep, "stream": self.stream, "bank": self.bank.cpu(), "proj":
               {k: p.state() for k, p in self.proj.items()}, "np_rng": np.random.get_state(),
               "py_rng": random.getstate()}
        return CheckpointState(
            weights={"wm": dict(self.wm.state_dict()), "ac": {k: v for k, v in self.ac.state_dict().items()
                                                           if not k.startswith("explorer.")},
                     **({"expl": dict(self.explorer.state_dict())} if self.explorer is not None else {})},
            optimizers={"wm": optimizer_state(self.wm_opt, self.wm), "ac": optimizer_state(self.aco.opt, self.ac)},
            rng=capture_rng(), aux_state=aux, model_version=f"arrow-cam@{self.n_updates}",
            arch_signature={"arch": "arrow_cam", **{k: (list(v) if isinstance(v, tuple) else v)
                                                    for k, v in asdict(self.cfg).items() if k != "device"}},
            extra={"n_env_steps": self.n_env_steps, "n_updates": self.n_updates, "n_wm_updates": self.n_wm_updates,
                   "action_ids": self.action_ids},
            schedules={"n_env_steps": self.n_env_steps, "n_updates": self.n_updates})

    def save(self, root: str, notes: str = "") -> str:
        from cam_live.credit.checkpoint import save_checkpoint
        info = save_checkpoint(root, self.state(), notes=notes)
        return info.path

    def load(self, path: str, weights_only: bool = False) -> None:
        """Load a checkpoint. ``weights_only``: networks only - fresh optimisers, empty replay, fresh RNG (the
        weights-only transfer condition: no prior trajectories, no optimiser moments)."""
        import os
        from safetensors.torch import load_file
        from cam_live.credit.checkpoint import load_optimizer_state, restore_rng, verify_checkpoint
        bad = verify_checkpoint(path)
        if bad:
            raise RuntimeError(f"checkpoint {path} failed verification: {bad[:3]}")
        self.wm.load_state_dict(load_file(os.path.join(path, "weights", "wm.safetensors")))
        self.ac.load_state_dict(load_file(os.path.join(path, "weights", "ac.safetensors")), strict=False)
        if self.explorer is not None and os.path.exists(os.path.join(path, "weights", "expl.safetensors")):
            self.explorer.load_state_dict(load_file(os.path.join(path, "weights", "expl.safetensors")))
        aux = torch.load(os.path.join(path, "aux.pt"), map_location="cpu", weights_only=False)["aux_state"]
        self.proj = {k: Projection.from_state(v) for k, v in aux["proj"].items()}
        import json
        st = json.load(open(os.path.join(path, "state.json")))
        self.action_ids = dict(st["extra"]["action_ids"])
        self.bank = aux["bank"].to(self.dev)
        _BANK[id(self.ac)] = self.bank
        if weights_only:
            return
        load_optimizer_state(self.wm_opt, self.wm, torch.load(os.path.join(path, "optim", "wm.pt"),
                                                               map_location="cpu", weights_only=False))
        load_optimizer_state(self.aco.opt, self.ac, torch.load(os.path.join(path, "optim", "ac.pt"),
                                                               map_location="cpu", weights_only=False))
        names = [("fifo", self.replay.replays[0]), ("ltdm", self.replay.replays[1])] + \
            ([("obs", self.replay.replays[2])] if len(self.replay.replays) > 2 else [])
        for name, r in names:
            if name not in aux["replay"]:
                continue
            d = aux["replay"][name]
            r.f = {k: v.clone().to(self.dev) for k, v in d["f"].items()}
            r.n_valid = d["n_valid"]
            if name in ("fifo", "obs"):
                r.n_idx = d["n_idx"]
            else:
                r.collection = SortedList([tuple(x) for x in d["collection"]])
        self.stream = aux["stream"]
        np.random.set_state(aux["np_rng"])
        random.setstate(aux["py_rng"])
        restore_rng(torch.load(os.path.join(path, "rng.pt"), map_location="cpu", weights_only=False))
        self.n_env_steps = st["extra"]["n_env_steps"]
        self.n_updates = st["extra"]["n_updates"]
        self.n_wm_updates = st["extra"].get("n_wm_updates", 0)
