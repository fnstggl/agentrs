"""Dreamer-style recurrent world-model learner (`wm_dreamer`) and its model-predictive variant (`wm_mpc`), Track A.

Algorithm (after DreamerV3, Hafner et al. 2023; reduced for CPU, see `DreamerHParams`):

1. Acting: the RSSM posterior filters the agent's own observations (h_t, z_t); the actor samples a_t from pi(.|s_t).
   The recurrent carry of an actor is [h_t, z_t, onehot(a_t)], reset to zeros at an episode start.
2. Replay: every rollout handed to `update` ([T, N] valid-masked transitions + the carry every actor held at the
   rollout's start) is written into a ring buffer of the last `replay_rollouts` rollouts (observations stored as
   float16). Each update then runs `train_steps` iterations of:
   a. world-model step on `seq_batch` sequences (one actor's whole rollout of T steps, from its stored start carry)
      sampled uniformly from the buffer: reconstruction + reward + continuation + KL (dyn 0.5 / rep 0.1, free bits);
   b. imagination: `imag_starts` posterior states of that batch (sampled among valid steps) rolled `horizon` steps
      through the prior with the actor; lambda-returns from predicted rewards, continuations and a slow critic;
   c. actor step (REINFORCE with returns normalised by max(1, EMA of the 5-95 percentile range) and an entropy
      bonus) and critic step (two-hot regression to the lambda-returns plus a slow-critic regulariser).
3. Accounting (`common` module docstring): real transitions, replayed transitions and imagined transitions are
   separate exact counters in the learner state; replay, imagination and planning are counted in compute.

`wm_mpc` acts by a cross-entropy-method planner over the learned model (actor-guided first iteration, then refitted
per-step categorical action distributions; score = predicted discounted reward to the planning horizon + critic
bootstrap) and learns exactly like `wm_dreamer`; planner model steps are counted as planning compute.

Inputs: only the observation (env.observe output: egocentric grid + internal vector), the declared environment signal,
`done` and the `valid` mask (which rows are experience) of the trainer's batch. No intrinsic reward. `predict_future`
(declared optional capability) answers predict(observation_history, candidate_action_sequence) with predicted
observations, effects and uncertainty (spread over latent samples and the prior's entropy).
"""
from __future__ import annotations

import dataclasses
import functools
import json
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .. import nets
from ..base import TRACK_A_COMMON, LearnerBase, to_numpy_tree, tree_param_count
from . import common as C
from .model import Actor, Critic, WorldModel

F32 = jnp.float32
F16 = jnp.float16


@dataclass(frozen=True)
class DreamerHParams:
    """Defaults: DreamerV3 structure at CPU scale. Learning rates, entropy coefficient and train_steps were chosen
    on development pilots (level-0 training pool, intake signal, 1.23M agent-steps, seed 0; pilots P1-P6 and the
    selection rule recorded under /workspace/crucible6-runs/wm/pilots); norm_targets on, rew_event_weight 0."""
    # world model
    deter: int = 128                # GRU state size
    groups: int = 8                 # categorical latents
    classes: int = 8                # classes per latent
    hidden: int = 128               # MLP width (dynamics, heads, actor, critic)
    embed: int = 128                # observation embedding
    conv_channels: int = 16         # as the L1 PPO-RNN encoder
    vec_hidden: int = 64
    dec_hidden: int = 256           # grid decoder width
    n_bins: int = 41                # two-hot bins (symlog space) for reward and value
    bin_lim: float = 8.0
    unimix: float = 0.01
    kl_dyn: float = 0.5
    kl_rep: float = 0.1
    free_nats: float = 1.0
    grid_coef: float = 1.0
    vec_coef: float = 1.0
    rew_coef: float = 1.0
    rew_event_weight: float = 0.0   # reward-loss weight 1 + w on transitions whose environment signal is non-zero
    head_input: str = "current"     # reward / continuation heads of transition t on (s_t, a_t) ("current"), on the
    #                                 model's predicted next state (h_{t+1}, z_{t+1} ~ prior) and a_t ("next"), or on
    #                                 both ("both")
    norm_targets: bool = True       # reconstruction targets standardised by running stats of the learner's own obs
    norm_floor: float = 0.01        # std floor of the standardisation
    cont_coef: float = 1.0
    # replay and training schedule (per update = per rollout of n_steps x actors)
    n_steps: int = 64               # rollout length (trainer) = replay sequence length
    replay_rollouts: int = 8        # ring-buffer capacity in rollouts
    seq_batch: int = 32             # sequences per world-model step
    train_steps: int = 8            # (model, actor, critic) steps per update
    # imagination / actor-critic
    imag_starts: int = 1024
    horizon: int = 15
    gamma: float = 0.99
    lam: float = 0.95
    ent_coef: float = 3e-3
    retnorm_decay: float = 0.99
    slow_tau: float = 0.02
    slow_reg: float = 1.0
    repval_coef: float = 0.0        # critic also regressed on lambda-returns of the REPLAYED REAL sequences (posterior
    #                                 states, real rewards, slow-critic bootstrap; DreamerV3's replay value loss)
    head_gain: float = 0.01
    # optimisation
    wm_lr: float = 1e-3
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    max_grad_norm: float = 100.0
    adam_eps: float = 1e-8
    # planner (wm_mpc only)
    plan_horizon: int = 5
    plan_candidates: int = 16
    plan_iters: int = 2
    plan_elites: int = 4
    plan_mix: float = 0.05
    plan_act: str = "sample"        # "sample" from the refitted first-step distribution, or "best"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_HEAD_INPUT = {"current": "(s_t, a_t)",
               "next": "(the model's own predicted next state h_{t+1}, z_{t+1} ~ prior, and a_t)",
               "both": "(s_t, a_t and the model's own predicted next state h_{t+1}, z_{t+1} ~ prior)"}
LEGACY_HPARAMS = {"head_input": "current", "repval_coef": 0.0}     # hyperparameters added later: their value in older checkpoints


def legacy_hparams(hp: dict) -> dict:
    """Hyperparameters of a checkpoint header, completed with the behaviour older checkpoints had."""
    return dict(LEGACY_HPARAMS, **hp)


# The configuration WS-WM proposes for Phase 2 arms (learners.world_model_adapter.make_wm_learner): the c0138fd20
# pilot-selected defaults plus the R1 changes ("R2": reward / continuation heads on (s_t, a_t) and the model's own
# predicted next state, internal-vector reconstruction weighted to the grid's size, DreamerV3's replay value loss,
# sparse-event reward weighting); evidence and its limits in docs/WM_LEARNERS.md (development data only).
PHASE2_HP = DreamerHParams(head_input="both", vec_coef=25.0, repval_coef=0.3, rew_event_weight=30.0)


@dataclass(frozen=True)
class _Core:
    wm: WorldModel
    actor: Actor
    critic: Critic
    hp: DreamerHParams
    n_actions: int
    grid_shape: tuple
    vec_dim: int

    @property
    def zdim(self):
        return self.hp.groups * self.hp.classes

    @property
    def carry_dim(self):
        return self.hp.deter + self.zdim + self.n_actions

    def bins(self):
        return C.bins(self.hp.n_bins, self.hp.bin_lim)

    def tx(self, which: str):
        lr = {"wm": self.hp.wm_lr, "actor": self.hp.actor_lr, "critic": self.hp.critic_lr}[which]
        return optax.chain(optax.clip_by_global_norm(self.hp.max_grad_norm), optax.adam(lr, eps=self.hp.adam_eps))


def _make_core(n_actions, grid_shape, vec_dim, hp: DreamerHParams) -> _Core:
    if hp.head_input not in _HEAD_INPUT:
        raise ValueError(f"head_input must be one of {sorted(_HEAD_INPUT)}, not {hp.head_input!r}")
    wm = WorldModel(n_actions=n_actions, grid_shape=tuple(grid_shape), vec_dim=int(vec_dim), deter=hp.deter,
                    groups=hp.groups, classes=hp.classes, hidden=hp.hidden, embed=hp.embed,
                    conv_channels=hp.conv_channels, vec_hidden=hp.vec_hidden, dec_hidden=hp.dec_hidden,
                    n_bins=hp.n_bins, head_in=2 if hp.head_input == "both" else 1)
    return _Core(wm, Actor(n_actions, hp.hidden, hp.head_gain), Critic(hp.hidden, hp.n_bins), hp, int(n_actions),
                 tuple(int(x) for x in grid_shape), int(vec_dim))


# ---------------------------------------------------------------------------------------------- carry
def _unpack(core: _Core, carry):
    D, Z = core.hp.deter, core.zdim
    return carry[..., :D], carry[..., D:D + Z], carry[..., D + Z:]


def _pack(h, z, a1):
    return jnp.concatenate([h, z, a1], -1).astype(F32)


def _onehot(a, n):
    return jax.nn.one_hot(a, n, dtype=F32)


# ---------------------------------------------------------------------------------------------- acting
def _posterior(core: _Core, pwm, carry, grid, vec, first, key, sample=True):
    """One filtering step on flat [B, ...] observations -> h [B, deter], z [B, G*C] (one-hot)."""
    carry = jnp.where(first[:, None], 0.0, carry)
    h, z, a1 = _unpack(core, carry)
    e = core.wm.apply(pwm, grid, vec, method=WorldModel.encode)
    h, _ = core.wm.apply(pwm, h, z, a1, method=WorldModel.img_step)
    logits = core.wm.apply(pwm, h, e, method=WorldModel.post_logits)
    p = C.latent_probs(logits, core.hp.unimix)
    if sample:
        idx = jax.random.categorical(key, jnp.log(p), axis=-1)
    else:
        idx = jnp.argmax(p, -1)
    z = jax.nn.one_hot(idx, core.hp.classes, dtype=F32).reshape(h.shape[0], -1)
    return h, z


def _policy_step(core: _Core, params, carry, obs, first, key):
    k1, k2 = jax.random.split(key)
    h, z = _posterior(core, params["wm"], carry, obs["grid"], obs["vec"], first, k1)
    feat = jnp.concatenate([h, z], -1)
    logits = core.actor.apply(params["actor"], feat)
    a = nets.categorical_sample(k2, logits)
    value = C.twohot_mean(core.critic.apply(params["critic"], feat), core.bins())
    return _pack(h, z, _onehot(a, core.n_actions)), a, nets.categorical_logp(logits, a), value


def _policy_value(core: _Core, params, carry, obs, first):
    h, z = _posterior(core, params["wm"], carry, obs["grid"], obs["vec"], first, None, sample=False)
    return C.twohot_mean(core.critic.apply(params["critic"], jnp.concatenate([h, z], -1)), core.bins())


# ---------------------------------------------------------------------------------------------- model rollouts
def _model_step(core: _Core, params, h, z, a1, key):
    """Prior step with action a1 from s = [h, z]: -> reward, continuation probability, h', z' (sampled). The reward
    and continuation of the transition are read from (s, a1) (head_input "current") or from the predicted next
    state (h', z') and a1 ("next")."""
    h2, prior = core.wm.apply(params["wm"], h, z, a1, method=WorldModel.img_step)
    p = C.latent_probs(prior, core.hp.unimix)
    z2 = jax.nn.one_hot(jax.random.categorical(key, jnp.log(p), axis=-1), core.hp.classes, dtype=F32)
    z2 = z2.reshape(h.shape[0], -1)
    feat = jnp.concatenate({"current": [h, z], "next": [h2, z2], "both": [h, z, h2, z2]}[core.hp.head_input], -1)
    rl, cl = core.wm.apply(params["wm"], feat, a1, method=WorldModel.heads)
    return C.twohot_mean(rl, core.bins()), jax.nn.sigmoid(cl), h2, z2, p


def _imag_step(core: _Core, params, h, z, key):
    """Actor-driven imagination step (loop-free; also the FLOP unit of imagination)."""
    ka, kz = jax.random.split(key)
    logits = core.actor.apply(params["actor"], jnp.concatenate([h, z], -1))
    a = nets.categorical_sample(ka, logits)
    r, c, h2, z2, _ = _model_step(core, params, h, z, _onehot(a, core.n_actions), kz)
    return a, r, c, h2, z2


def _imagine(core: _Core, params, slow, h, z, key):
    """-> feats [H+1, S, F], actions [H, S], rewards [H, S], continuations [H, S], slow values [H+1, S]."""
    def step(carry, k):
        h, z = carry
        a, r, c, h2, z2 = _imag_step(core, params, h, z, k)
        return (h2, z2), (jnp.concatenate([h, z], -1), a, r, c)

    (hH, zH), (feats, acts, rews, conts) = jax.lax.scan(step, (h, z), jax.random.split(key, core.hp.horizon))
    feats = jnp.concatenate([feats, jnp.concatenate([hH, zH], -1)[None]], 0)
    v = C.twohot_mean(core.critic.apply(slow, feats), core.bins())
    return feats, acts, rews, conts, v


def lambda_returns(r, c, v, gamma, lam):
    """r, c [H, S]; v [H+1, S] -> R [H, S]: R_k = r_k + gamma c_k ((1 - lam) v_{k+1} + lam R_{k+1}), R_H = v_H."""
    def step(nxt, x):
        rk, ck, vk1 = x
        R = rk + gamma * ck * ((1.0 - lam) * vk1 + lam * nxt)
        return R, R

    _, R = jax.lax.scan(step, v[-1], (r, c, v[1:]), reverse=True)
    return R


# ---------------------------------------------------------------------------------------------- target statistics
def _rms_init(core: _Core):
    C_ = core.grid_shape[-1]
    return {"g_mean": jnp.zeros((C_,), F32), "g_var": jnp.ones((C_,), F32), "v_mean": jnp.zeros((core.vec_dim,), F32),
            "v_var": jnp.ones((core.vec_dim,), F32), "count": jnp.zeros((), F32)}


def _rms_update(rms, batch, axis_name=None):
    """Running per-channel (grid) / per-dimension (vec) mean and variance over the valid rows of a rollout (the
    learner's own observations only)."""
    m = batch["valid"].astype(F32)
    n_cells = batch["grid"].shape[-3] * batch["grid"].shape[-2]
    g, v = batch["grid"].astype(F32), batch["vec"].astype(F32)
    sums = {"n": jnp.sum(m), "g1": jnp.sum(g * m[..., None, None, None], axis=(0, 1, 2, 3)),
            "g2": jnp.sum(jnp.square(g) * m[..., None, None, None], axis=(0, 1, 2, 3)),
            "v1": jnp.sum(v * m[..., None], axis=(0, 1)), "v2": jnp.sum(jnp.square(v) * m[..., None], axis=(0, 1))}
    if axis_name is not None:
        sums = jax.lax.psum(sums, axis_name)
    n = sums["n"]
    out = dict(rms)
    for pre, k1, k2, w in (("g", "g1", "g2", n * n_cells), ("v", "v1", "v2", n)):
        bm = sums[k1] / jnp.maximum(w, 1.0)
        bv = jnp.maximum(sums[k2] / jnp.maximum(w, 1.0) - jnp.square(bm), 0.0)
        c0 = rms["count"]
        tot = c0 + n
        delta = bm - rms[pre + "_mean"]
        mean = rms[pre + "_mean"] + delta * n / jnp.maximum(tot, 1.0)
        m2 = rms[pre + "_var"] * c0 + bv * n + jnp.square(delta) * c0 * n / jnp.maximum(tot, 1.0)
        var = m2 / jnp.maximum(tot, 1.0)
        out[pre + "_mean"] = jnp.where(n > 0, mean, rms[pre + "_mean"])
        out[pre + "_var"] = jnp.where(n > 0, var, rms[pre + "_var"])
    out["count"] = rms["count"] + n
    return out


def _targets(core: _Core, rms, grid, vec):
    """Reconstruction targets: standardised observations (norm_targets) or DreamerV3's (grid, symlog vec)."""
    if not core.hp.norm_targets:
        return grid, C.symlog(vec)
    fl = core.hp.norm_floor
    return ((grid - rms["g_mean"]) / jnp.maximum(jnp.sqrt(rms["g_var"]), fl),
            (vec - rms["v_mean"]) / jnp.maximum(jnp.sqrt(rms["v_var"]), fl))


def _untargets(core: _Core, rms, gp, vp):
    if not core.hp.norm_targets:
        return gp, C.symexp(vp)
    fl = core.hp.norm_floor
    return (gp * jnp.maximum(jnp.sqrt(rms["g_var"]), fl) + rms["g_mean"],
            vp * jnp.maximum(jnp.sqrt(rms["v_var"]), fl) + rms["v_mean"])


# ---------------------------------------------------------------------------------------------- losses
def _wm_loss(core: _Core, pwm, seq, carry0, key, rms):
    """World-model loss on sequences seq [T, B, ...] from start carries carry0 [B, carry_dim]."""
    hp = core.hp
    T, B = seq["first"].shape
    e = core.wm.apply(pwm, seq["grid"].reshape((T * B,) + core.grid_shape), seq["vec"].reshape(T * B, -1),
                      method=WorldModel.encode).reshape(T, B, -1)
    a1 = _onehot(seq["action"], core.n_actions)
    h, z, ap = _unpack(core, carry0)

    def step(carry, x):
        h, z, ap = carry
        e_t, f_t, a_t, k = x
        m = f_t[:, None]
        h, z, ap = jnp.where(m, 0.0, h), jnp.where(m, 0.0, z), jnp.where(m, 0.0, ap)
        h, prior = core.wm.apply(pwm, h, z, ap, method=WorldModel.img_step)
        post = core.wm.apply(pwm, h, e_t, method=WorldModel.post_logits)
        z = C.latent_sample(k, C.latent_probs(post, hp.unimix)).reshape(B, -1)
        return (h, z, a_t), (h, z, prior, post)

    def step_next(carry, x):
        """As `step`, and also the model's own prediction of the next state from (s_t, a_t) without o_{t+1}:
        h_{t+1} = GRU(h_t, z_t, a_t) and z_{t+1} ~ prior(h_{t+1}) (straight-through), the input of the reward and
        continuation heads of transition t (head_input "next"). Valid at episode ends too (no o_{t+1} is used)."""
        hn, prn = carry
        e_t, f_t, a_t, k = x
        k1, k2 = jax.random.split(k)
        m = f_t[:, None]
        h_t = jnp.where(m, h_start, hn)
        prior = jnp.where(m[..., None], prior_start, prn)
        post = core.wm.apply(pwm, h_t, e_t, method=WorldModel.post_logits)
        z_t = C.latent_sample(k1, C.latent_probs(post, hp.unimix)).reshape(B, -1)
        hn2, prn2 = core.wm.apply(pwm, h_t, z_t, a_t, method=WorldModel.img_step)
        zn = C.latent_sample(k2, C.latent_probs(prn2, hp.unimix)).reshape(B, -1)
        return (hn2, prn2), (h_t, z_t, prior, post, jnp.concatenate([hn2, zn], -1))

    if hp.head_input in ("next", "both"):
        zeros = (jnp.zeros_like(h), jnp.zeros_like(z), jnp.zeros_like(ap))
        h_start, prior_start = core.wm.apply(pwm, *zeros, method=WorldModel.img_step)     # the episode-start state
        c0 = core.wm.apply(pwm, h, z, ap, method=WorldModel.img_step)
        _, (hs, zs, priors, posts, feat_next) = jax.lax.scan(step_next, c0, (e, seq["first"], a1,
                                                                            jax.random.split(key, T)))
    else:
        _, (hs, zs, priors, posts) = jax.lax.scan(step, (h, z, ap), (e, seq["first"], a1, jax.random.split(key, T)))
    feat = jnp.concatenate([hs, zs], -1)
    F = feat.shape[-1]
    gp, vp = core.wm.apply(pwm, feat.reshape(T * B, F), method=WorldModel.decode)
    if hp.head_input == "current":
        hfeat = feat
    elif hp.head_input == "next":
        hfeat = feat_next
    else:
        hfeat = jnp.concatenate([feat, feat_next], -1)
    rl, cl = core.wm.apply(pwm, hfeat.reshape(T * B, hfeat.shape[-1]), a1.reshape(T * B, -1),
                           method=WorldModel.heads)
    gp, vp = gp.reshape(seq["grid"].shape), vp.reshape(seq["vec"].shape)
    rl, cl = rl.reshape(T, B, -1), cl.reshape(T, B)
    m = seq["valid"]
    gt, vt = _targets(core, rms, seq["grid"], seq["vec"])
    grid_l = jnp.sum(jnp.square(gp - gt), axis=(-3, -2, -1))
    vec_l = jnp.sum(jnp.square(vp - vt), -1)
    rew_l = C.twohot_loss(rl, seq["reward"], core.bins())
    rew_w = 1.0 + hp.rew_event_weight * (seq["reward"] != 0).astype(F32)
    cont_t = 1.0 - seq["done"].astype(F32)
    cont_l = optax.sigmoid_binary_cross_entropy(cl, cont_t)
    pq, pp = C.latent_probs(priors, hp.unimix), C.latent_probs(posts, hp.unimix)
    dyn = C.latent_kl(jax.lax.stop_gradient(pp), pq)
    rep = C.latent_kl(pp, jax.lax.stop_gradient(pq))
    per = (hp.grid_coef * grid_l + hp.vec_coef * vec_l + hp.rew_coef * rew_w * rew_l + hp.cont_coef * cont_l
           + hp.kl_dyn * jnp.maximum(dyn, hp.free_nats) + hp.kl_rep * jnp.maximum(rep, hp.free_nats))
    total = C.masked_mean(per, m)
    r_pred = C.twohot_mean(rl, core.bins())
    nz = m & (seq["reward"] != 0)
    aux = {"wm_loss": total, "recon_grid": C.masked_mean(grid_l, m), "recon_vec": C.masked_mean(vec_l, m),
           "rew_loss": C.masked_mean(rew_l, m), "cont_loss": C.masked_mean(cont_l, m), "kl": C.masked_mean(dyn, m),
           "prior_entropy": C.masked_mean(C.latent_entropy(pq), m),
           "rew_abs_err": C.masked_mean(jnp.abs(r_pred - seq["reward"]), m),
           "rew_abs_err_nonzero": C.masked_mean(jnp.abs(r_pred - seq["reward"]), nz),
           "rew_pred_nonzero": C.masked_mean(r_pred, nz), "rew_true_nonzero": C.masked_mean(seq["reward"], nz),
           "rew_nonzero_frac": C.masked_mean(nz.astype(F32), m),
           "cont_acc": C.masked_mean(((cl > 0) == (cont_t > 0.5)).astype(F32), m)}
    return total, (aux, jax.lax.stop_gradient(hs), jax.lax.stop_gradient(zs))


def _ac_loss(core: _Core, pa, pc, feats, acts, R, v, w, scale, rep=None):
    hp = core.hp
    f = feats[:-1]
    logits = core.actor.apply(pa, f)
    logp = nets.categorical_logp(logits, acts)
    ent = nets.categorical_entropy(logits)
    adv = jax.lax.stop_gradient((R - v[:-1]) / scale)
    wsum = jnp.maximum(jnp.sum(w), 1e-8)
    actor_l = -jnp.sum(w * (logp * adv + hp.ent_coef * ent)) / wsum
    cl = core.critic.apply(pc, f)
    critic_l = jnp.sum(w * (C.twohot_loss(cl, R, core.bins())
                            + hp.slow_reg * C.twohot_loss(cl, v[:-1], core.bins()))) / wsum
    aux = {"actor_loss": actor_l, "critic_loss": critic_l, "actor_entropy": jnp.sum(w * ent) / wsum,
           "imag_return": jnp.sum(w * R) / wsum}
    if rep is not None:                       # replay value loss on real sequences (repval_coef > 0)
        rf, rR, rw = rep
        rl = core.critic.apply(pc, rf)
        rsum = jnp.maximum(jnp.sum(rw), 1e-8)
        rep_l = jnp.sum(rw * C.twohot_loss(rl, rR, core.bins())) / rsum
        critic_l = critic_l + hp.repval_coef * rep_l
        aux.update(repval_loss=rep_l, repval_return=jnp.sum(rw * rR) / rsum)
    return actor_l + critic_l, aux


def _replay_returns(core: _Core, slow, hs, zs, seq):
    """lambda-returns of the replayed REAL sequences [T, B] (real rewards and episode ends; slow-critic values of the
    model's posterior states as bootstrap) -> (features [T-1, B, F], returns [T-1, B], weights [T-1, B]). The last row
    has no successor state in the sequence and gets no weight; rows that are not real transitions get none either."""
    hp = core.hp
    feat = jax.lax.stop_gradient(jnp.concatenate([hs, zs], -1))
    v = C.twohot_mean(core.critic.apply(slow, feat), core.bins())                    # [T, B]
    r = seq["reward"].astype(F32)
    cont = 1.0 - seq["done"].astype(F32)

    def step(nxt, x):
        rk, ck, vk1 = x
        Rk = rk + hp.gamma * ck * ((1.0 - hp.lam) * vk1 + hp.lam * nxt)
        return Rk, Rk

    _, R = jax.lax.scan(step, v[-1], (r[:-1], cont[:-1], v[1:]), reverse=True)
    w = seq["valid"][:-1].astype(F32)
    return feat[:-1], jax.lax.stop_gradient(R), w


# ---------------------------------------------------------------------------------------------- replay
def _rb_init(core: _Core, n_actors: int):
    K, T, N = core.hp.replay_rollouts, core.hp.n_steps, int(n_actors)
    return {"grid": jnp.zeros((K, T, N) + core.grid_shape, F16), "vec": jnp.zeros((K, T, N, core.vec_dim), F16),
            "action": jnp.zeros((K, T, N), jnp.int32), "reward": jnp.zeros((K, T, N), F32),
            "done": jnp.zeros((K, T, N), bool), "valid": jnp.zeros((K, T, N), bool),
            "first": jnp.zeros((K, T, N), bool), "carry0": jnp.zeros((K, N, core.carry_dim), F32),
            "uses": jnp.zeros((K, N), jnp.int32), "ptr": jnp.zeros((), jnp.int32), "size": jnp.zeros((), jnp.int32)}


def _rb_insert(core: _Core, rb, batch):
    p = rb["ptr"]
    out = dict(rb)
    for k in ("grid", "vec", "action", "reward", "done", "valid", "first"):
        out[k] = jax.lax.dynamic_update_index_in_dim(rb[k], batch[k].astype(rb[k].dtype), p, 0)
    out["carry0"] = jax.lax.dynamic_update_index_in_dim(rb["carry0"], batch["init_hidden"].astype(F32), p, 0)
    out["uses"] = jax.lax.dynamic_update_index_in_dim(rb["uses"], jnp.zeros(rb["uses"].shape[1:], jnp.int32), p, 0)
    K = core.hp.replay_rollouts
    out["ptr"] = ((p + 1) % K).astype(jnp.int32)
    out["size"] = jnp.minimum(rb["size"] + 1, K).astype(jnp.int32)
    return out


def _rb_sample(core: _Core, rb, uses, key, B: int):
    """B sequences (one actor's stored rollout each) -> (seq [T, B, ...], start carries [B, ...], uses', counts).
    counts: consumed = valid rows sampled; replayed = valid rows of sequences already used by an earlier update step
    (re-presentations beyond the first use, contract v5 section 6)."""
    k1, k2 = jax.random.split(key)
    N = rb["action"].shape[2]
    ki = jax.random.randint(k1, (B,), 0, jnp.maximum(rb["size"], 1), dtype=jnp.int32)
    ni = jax.random.randint(k2, (B,), 0, N, dtype=jnp.int32)

    def take(x):                                   # [K, T, N, ...] -> [T, B, ...]
        return jnp.swapaxes(x[ki, :, ni], 0, 1)

    seq = {k: take(rb[k]) for k in ("grid", "vec", "action", "reward", "done", "valid", "first")}
    seq["grid"], seq["vec"] = seq["grid"].astype(F32), seq["vec"].astype(F32)
    same = (ki[:, None] == ki[None, :]) & (ni[:, None] == ni[None, :])
    earlier = jnp.sum(jnp.tril(same, -1).astype(jnp.int32), axis=1)          # same sequence earlier in this batch
    first_use = (uses[ki, ni] + earlier) == 0
    n_valid = jnp.sum(seq["valid"].astype(jnp.int32), axis=0)                # [B]
    counts = {"consumed": jnp.sum(n_valid), "replayed": jnp.sum(jnp.where(first_use, 0, n_valid))}
    return seq, rb["carry0"][ki, ni], uses.at[ki, ni].add(1), counts


# ---------------------------------------------------------------------------------------------- update
def _update_ex(core: _Core, params, opt_state, extra, batch, rng, axis_name=None):
    hp = core.hp
    T, N = batch["first"].shape
    if T != hp.n_steps:
        raise ValueError(f"rollout length {T} != hp.n_steps {hp.n_steps} (the replay sequence length)")
    rb = _rb_insert(core, extra["rb"], batch)
    rms = _rms_update(extra["obs_rms"], batch, axis_name)
    rng, k0 = jax.random.split(rng)
    txw, txa, txc = core.tx("wm"), core.tx("actor"), core.tx("critic")
    S = hp.imag_starts

    def pm(g):
        return jax.lax.pmean(g, axis_name) if axis_name is not None else g

    def train_step(carry, key):
        params, opt_state, slow, retnorm, uses = carry
        ks, kw, kst, ki = jax.random.split(key, 4)
        seq, carry0, uses, cnt = _rb_sample(core, rb, uses, ks, hp.seq_batch)
        (_, (aux, hs, zs)), g = jax.value_and_grad(_wm_loss, argnums=1, has_aux=True)(core, params["wm"], seq,
                                                                                     carry0, kw, rms)
        u, ow = txw.update(pm(g), opt_state["wm"], params["wm"])
        pwm = optax.apply_updates(params["wm"], u)
        # imagination from posterior states of the batch (valid steps only carry weight)
        Tb = hs.shape[0] * hs.shape[1]
        fv = seq["valid"].reshape(Tb)
        p = fv.astype(F32) + 1e-6
        idx = jax.random.choice(kst, Tb, (S,), replace=True, p=p / jnp.sum(p))
        h0, z0, w0 = hs.reshape(Tb, -1)[idx], zs.reshape(Tb, -1)[idx], fv[idx].astype(F32)
        sg = jax.lax.stop_gradient
        feats, acts, rews, conts, v = _imagine(core, sg({"wm": pwm, "actor": params["actor"]}), slow, h0, z0, ki)
        R = lambda_returns(rews, conts, v, hp.gamma, hp.lam)
        w = w0[None] * jnp.concatenate([jnp.ones((1, S), F32), jnp.cumprod(conts, 0)[:-1]], 0)
        Rm = jnp.where(w > 0, R, jnp.nan)
        span = jnp.nan_to_num(jnp.nanpercentile(Rm, 95.0) - jnp.nanpercentile(Rm, 5.0))
        span = pm(span)
        retnorm = hp.retnorm_decay * retnorm + (1.0 - hp.retnorm_decay) * span
        scale = jnp.maximum(1.0, retnorm)
        rep = _replay_returns(core, slow, hs, zs, seq) if hp.repval_coef > 0 else None
        (_, aaux), (ga, gc) = jax.value_and_grad(_ac_loss, argnums=(1, 2), has_aux=True)(
            core, params["actor"], params["critic"], feats, acts, R, v, w, scale, rep)
        ua, oa = txa.update(pm(ga), opt_state["actor"], params["actor"])
        uc, oc = txc.update(pm(gc), opt_state["critic"], params["critic"])
        params = {"wm": pwm, "actor": optax.apply_updates(params["actor"], ua),
                  "critic": optax.apply_updates(params["critic"], uc)}
        slow = jax.tree_util.tree_map(lambda s, c: (1.0 - hp.slow_tau) * s + hp.slow_tau * c, slow, params["critic"])
        aaux = dict(aaux, imag_reward=jnp.sum(w * rews) / jnp.maximum(jnp.sum(w), 1e-8), ret_scale=scale,
                    imag_cont=jnp.sum(w * conts) / jnp.maximum(jnp.sum(w), 1e-8))
        return (params, {"wm": ow, "actor": oa, "critic": oc}, slow, retnorm, uses), (dict(aux, **aaux), cnt)

    (params, opt_state, slow, retnorm, uses), (aux, cnt) = jax.lax.scan(
        train_step, (params, opt_state, extra["slow_critic"], extra["retnorm"], rb["uses"]),
        jax.random.split(k0, hp.train_steps))
    rb = dict(rb, uses=uses)
    metrics = {k: jnp.mean(v) for k, v in aux.items()}
    inc = {"agent_environment_transitions": jnp.sum(batch["valid"].astype(jnp.int32)),
           "consumed_transitions": jnp.sum(cnt["consumed"]), "replayed_transitions": jnp.sum(cnt["replayed"]),
           "imagined_model_transitions": jnp.asarray(hp.train_steps * S * hp.horizon, jnp.int32),
           "policy_steps": jnp.asarray(T * N, jnp.int32),
           "train_rows": jnp.asarray(hp.train_steps * hp.seq_batch * T, jnp.int32),
           "gradient_updates": jnp.asarray(3 * hp.train_steps, jnp.int32)}
    inc = _extra_counts(core, inc, T, N)
    inc = C.psum_counts(inc, axis_name)
    if axis_name is not None:
        metrics = jax.lax.pmean(metrics, axis_name)
    for k in ("agent_environment_transitions", "consumed_transitions", "replayed_transitions",
              "imagined_model_transitions", "planning_model_steps", "gradient_updates"):
        if k in inc:
            metrics["n_" + k] = inc[k].astype(F32)
    extra = dict(extra, rb=rb, slow_critic=slow, retnorm=retnorm, obs_rms=rms,
                 counters=C.add_counters(extra["counters"], inc))
    return params, opt_state, extra, rng, metrics


@functools.partial(jax.jit, static_argnums=0, static_argnames=("axis_name",))
def _update_ex_jit(core, params, opt_state, extra, batch, rng, axis_name=None):
    return _update_ex(core, params, opt_state, extra, batch, rng, axis_name)


@functools.lru_cache(maxsize=None)
def _jit_policy_step(core):
    return jax.jit(functools.partial(_policy_step, core))


@functools.lru_cache(maxsize=None)
def _jit_policy_value(core):
    return jax.jit(functools.partial(_policy_value, core))


@functools.lru_cache(maxsize=None)
def _jit_init(core, seed):
    k = jax.random.PRNGKey(seed)
    g = jnp.zeros((1,) + core.grid_shape, F32)
    v = jnp.zeros((1, core.vec_dim), F32)
    h = jnp.zeros((1, core.hp.deter), F32)
    z = jnp.zeros((1, core.zdim), F32)
    a = jnp.zeros((1, core.n_actions), F32)
    f = jnp.zeros((1, core.hp.deter + core.zdim), F32)

    def init():
        return {"wm": core.wm.init(jax.random.fold_in(k, 1), g, v, h, z, a, method=WorldModel.init_all),
                "actor": core.actor.init(jax.random.fold_in(k, 2), f),
                "critic": core.critic.init(jax.random.fold_in(k, 3), f)}
    return jax.jit(init)()


# ---------------------------------------------------------------------------------------------- prediction
def _filter_history(core: _Core, params, grid, vec, actions, key, n_samples):
    """grid [T, M, ...], vec [T, M, D], actions [T-1, M] (taken after each of the first T-1 observations) ->
    h, z [M * n_samples, ...] after the last observation (episode assumed to start at t = 0)."""
    T, M = grid.shape[:2]
    Sm = n_samples
    rep = lambda x: jnp.repeat(x, Sm, axis=1)  # noqa: E731   [T, M, ...] -> [T, M*S, ...]
    g, v = rep(grid), rep(vec)
    a_prev = jnp.concatenate([jnp.zeros((1, M), jnp.int32), actions.astype(jnp.int32)], 0)
    a1 = _onehot(rep(a_prev), core.n_actions)
    first = jnp.zeros((T, M * Sm), bool).at[0].set(True)
    carry = jnp.zeros((M * Sm, core.carry_dim), F32)

    def step(carry, x):
        gt, vt, at, ft, k = x
        h, z, _ = _unpack(core, carry)
        carry = _pack(h, z, at)
        h, z = _posterior(core, params["wm"], carry, gt, vt, ft, k)
        return _pack(h, z, at), None

    carry, _ = jax.lax.scan(step, carry, (g, v, a1, first, jax.random.split(key, T)))
    h, z, _ = _unpack(core, carry)
    return h, z


def _predict(core: _Core, params, rms, grid, vec, actions, cand, key, n_samples):
    """cand [K, M] -> dict of predictions (see DreamerLite.predict_future)."""
    T, M = grid.shape[:2]
    K = cand.shape[0]
    Sm = n_samples
    k1, k2 = jax.random.split(key)
    h, z = _filter_history(core, params, grid, vec, actions, k1, Sm)
    ca = jnp.repeat(cand.astype(jnp.int32), Sm, axis=1)          # [K, M*S]

    def step(carry, x):
        h, z = carry
        a, k = x
        r, c, h2, z2, prior_p = _model_step(core, params, h, z, _onehot(a, core.n_actions), k)
        gp, vp = core.wm.apply(params["wm"], jnp.concatenate([h2, z2], -1), method=WorldModel.decode)
        gp, vp = _untargets(core, rms, gp, vp)
        return (h2, z2), (gp, vp, r, c, C.latent_entropy(prior_p))

    _, (gp, vp, r, c, ent) = jax.lax.scan(step, (h, z), (ca, jax.random.split(k2, K)))
    sh = lambda x: x.reshape((K, M, Sm) + x.shape[2:])  # noqa: E731
    gp, vp, r, c, ent = sh(gp), sh(vp), sh(r), sh(c), sh(ent)
    out = {"obs_mean": {"grid": gp.mean(2), "vec": vp.mean(2)}, "obs_std": {"grid": gp.std(2), "vec": vp.std(2)},
           "reward_mean": r.mean(2), "reward_std": r.std(2), "continue_prob": c.mean(2),
           "latent_entropy": ent.mean(2)}
    out["effect"] = {"grid": out["obs_mean"]["grid"] - grid[-1][None], "vec": out["obs_mean"]["vec"] - vec[-1][None],
                     "reward": out["reward_mean"]}
    out["uncertainty"] = (jnp.mean(out["obs_std"]["grid"], axis=(-3, -2, -1)) * 0.5
                          + jnp.mean(out["obs_std"]["vec"], -1) * 0.5)
    return out


@functools.lru_cache(maxsize=None)
def _jit_predict(core, n_samples):
    return jax.jit(lambda params, rms, g, v, a, cand, key: _predict(core, params, rms, g, v, a, cand, key, n_samples))


# ---------------------------------------------------------------------------------------------- planning (CEM)
def _plan_rollout(core: _Core, params, h, z, acts, key):
    """h, z [B, ...]; acts [Hp, B] (or None: actor-sampled) -> (actions [Hp, B], score [B])."""
    hp = core.hp
    Hp = hp.plan_horizon
    use_actor = acts is None

    def step(carry, x):
        h, z, disc, ret = carry
        k = x[0] if use_actor else x[1]
        ka, kz = jax.random.split(k)
        if use_actor:
            a = nets.categorical_sample(ka, core.actor.apply(params["actor"], jnp.concatenate([h, z], -1)))
        else:
            a = x[0]
        r, c, h2, z2, _ = _model_step(core, params, h, z, _onehot(a, core.n_actions), kz)
        return (h2, z2, disc * hp.gamma * c, ret + disc * r), a

    B = h.shape[0]
    keys = jax.random.split(key, Hp)
    xs = (keys,) if use_actor else (acts, keys)
    (hH, zH, disc, ret), a = jax.lax.scan(step, (h, z, jnp.ones((B,), F32), jnp.zeros((B,), F32)), xs)
    v = C.twohot_mean(core.critic.apply(params["critic"], jnp.concatenate([hH, zH], -1)), core.bins())
    return a, ret + disc * v


def _cem(core: _Core, params, h, z, key):
    """h, z [N, ...] -> best action sequence [Hp, N], its score [N], refitted first-step probabilities [N, A]."""
    hp = core.hp
    N, Cn, E, A, Hp = h.shape[0], hp.plan_candidates, hp.plan_elites, core.n_actions, hp.plan_horizon
    hc, zc = jnp.repeat(h, Cn, 0), jnp.repeat(z, Cn, 0)
    best_a = jnp.zeros((Hp, N), jnp.int32)
    best_s = jnp.full((N,), -jnp.inf, F32)
    probs = None
    for it in range(hp.plan_iters):
        key, ks, kr = jax.random.split(key, 3)
        if it == 0:
            acts, score = _plan_rollout(core, params, hc, zc, None, kr)
        else:
            pc = jnp.repeat(probs, Cn, 1)                                 # [Hp, N*C, A]
            acts = jax.random.categorical(ks, jnp.log(pc), axis=-1).astype(jnp.int32)
            acts, score = _plan_rollout(core, params, hc, zc, acts, kr)
        acts, score = acts.reshape(Hp, N, Cn), score.reshape(N, Cn)
        top_s, top_i = jax.lax.top_k(score, E)                             # [N, E]
        elite = jnp.take_along_axis(acts, top_i[None], axis=2)              # [Hp, N, E]
        probs = (1.0 - hp.plan_mix) * jnp.mean(_onehot(elite, A), 2) + hp.plan_mix / A
        better = top_s[:, 0] > best_s
        best_s = jnp.where(better, top_s[:, 0], best_s)
        best_a = jnp.where(better[None], elite[:, :, 0], best_a)
    return best_a, best_s, probs[0]


def _mpc_policy_step(core: _Core, params, carry, obs, first, key):
    k1, k2, k3 = jax.random.split(key, 3)
    h, z = _posterior(core, params["wm"], carry, obs["grid"], obs["vec"], first, k1)
    best_a, _, p0 = _cem(core, params, h, z, k2)
    if core.hp.plan_act == "best":
        a = best_a[0]
    else:
        a = jax.random.categorical(k3, jnp.log(p0), axis=-1).astype(jnp.int32)
    logp = jnp.log(jnp.take_along_axis(p0, a[:, None], -1)[:, 0])
    value = C.twohot_mean(core.critic.apply(params["critic"], jnp.concatenate([h, z], -1)), core.bins())
    return _pack(h, z, _onehot(a, core.n_actions)), a, logp, value


@functools.lru_cache(maxsize=None)
def _jit_mpc_policy_step(core):
    return jax.jit(functools.partial(_mpc_policy_step, core))


@functools.lru_cache(maxsize=None)
def _jit_plan(core):
    def plan(params, g, v, a, key):
        k1, k2 = jax.random.split(key)
        h, z = _filter_history(core, params, g, v, a, k1, 1)
        return _cem(core, params, h, z, k2)
    return jax.jit(plan)


# ---------------------------------------------------------------------------------------------- FLOP units
@functools.lru_cache(maxsize=None)
def flop_units(core: _Core, seed: int = 0) -> dict:
    """FLOPs per unit of work, by XLA HLO cost analysis of loop-free single-sample graphs (common.xla_flops)."""
    params = _jit_init(core, seed)
    key = jax.random.PRNGKey(0)
    g = jnp.zeros((1,) + core.grid_shape, F32)
    v = jnp.zeros((1, core.vec_dim), F32)
    carry = jnp.zeros((1, core.carry_dim), F32)
    f1 = jnp.ones((1,), bool)
    h = jnp.zeros((1, core.hp.deter), F32)
    z = jnp.zeros((1, core.zdim), F32)
    seq = {"grid": g[None], "vec": v[None], "action": jnp.zeros((1, 1), jnp.int32), "reward": jnp.zeros((1, 1), F32),
           "done": jnp.zeros((1, 1), bool), "valid": jnp.ones((1, 1), bool), "first": jnp.zeros((1, 1), bool)}
    feats = jnp.zeros((2, 1, core.hp.deter + core.zdim), F32)
    one = jnp.ones((1, 1), F32)
    u = {
        "policy_step": C.xla_flops(lambda p, c, gg, vv, ff, k: _policy_step(core, p, c, {"grid": gg, "vec": vv}, ff, k),
                                   params, carry, g, v, f1, key),
        "wm_row_forward": C.xla_flops(lambda p, s, c, k, r: _wm_loss(core, p, s, c, k, r)[0], params["wm"], seq, carry,
                                      key, _rms_init(core)),
        "imag_step": C.xla_flops(lambda p, hh, zz, k: _imag_step(core, p, hh, zz, k), params, h, z, key),
        "value": C.xla_flops(lambda p, f: C.twohot_mean(core.critic.apply(p, f), core.bins()), params["critic"],
                             feats[0]),
        "ac_row_forward": C.xla_flops(lambda pa, pc, f, a, R, vv, w: _ac_loss(core, pa, pc, f, a, R, vv, w, 1.0)[0],
                                      params["actor"], params["critic"], feats, jnp.zeros((1, 1), jnp.int32), one,
                                      jnp.ones((2, 1), F32), one),
        "plan_model_step": C.xla_flops(
            lambda p, hh, zz, k: _model_step(core, p, hh, zz, jnp.zeros((1, core.n_actions), F32), k)[:4]
            + (core.actor.apply(p["actor"], jnp.concatenate([hh, zz], -1)),), params, h, z, key),
    }
    u["wm_train_row"] = 3 * u["wm_row_forward"]
    u["ac_train_row"] = 3 * u["ac_row_forward"]
    u["repval_row"] = u["value"] + 3 * u["value"]     # slow-critic bootstrap + critic regression (fwd + bwd)
    return u


def compute_from_counters(core: _Core, counts: dict, units: dict) -> dict:
    hp = core.hp
    starts = counts["imagined_model_transitions"] // max(hp.horizon, 1)
    training = (counts["train_rows"] * units["wm_train_row"]
                + counts["imagined_model_transitions"] * (units["imag_step"] + units["ac_train_row"])
                + starts * (hp.horizon + 1) * units["value"]
                + (counts["train_rows"] * units["repval_row"] if hp.repval_coef > 0 else 0))
    return {"training_flops": int(training),
            "planning_flops": int(counts["planning_model_steps"] * units["plan_model_step"]
                                  + counts["planning_value_evals"] * units["value"]),
            "inference_flops": int(counts["policy_steps"] * units["policy_step"]),
            "flops_method": "XLA HLO cost analysis of loop-free single-sample forward graphs x exact counters; a "
                            "gradient step = 3 x forward"}


# ---------------------------------------------------------------------------------------------- learner
class DreamerLite(LearnerBase):
    """`learn.wm.dreamer`: recurrent world model (RSSM-lite) + actor-critic trained in imagination + replay."""

    name = "wm_dreamer"
    version = 1
    trains = True
    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates", "extra")

    def __init__(self, cfg, seed: int, hp: DreamerHParams | None = None, n_actors: int | None = None):
        super().__init__(cfg, seed, n_actors)
        self.hp = hp or DreamerHParams()
        self.core = _make_core(self.n_actions, self.obs_shapes["grid"], self.obs_shapes["vec"][0], self.hp)
        self._psj = _jit_policy_step(self.core)
        self._param_count = None

    # ---------------------------------------------------------------- state
    def init_params(self):
        return _jit_init(self.core, self.seed)

    def _opt_init(self, params):
        return {k: self.core.tx(k).init(params[k]) for k in ("wm", "actor", "critic")}

    def init(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt_state": self._opt_init(params), "hidden": self.initial_hidden(self.n_actors),
                "rng": jax.random.fold_in(jax.random.PRNGKey(self.seed), 9), "n_updates": jnp.zeros((), jnp.int32),
                "extra": self._fresh_extra(params, self.n_actors)}

    def _fresh_extra(self, params, n_actors):
        return {"rb": _rb_init(self.core, n_actors), "slow_critic": params["critic"], "obs_rms": _rms_init(self.core),
                "retnorm": jnp.zeros((), F32), "counters": C.zero_counters()}

    def init_extra(self, ls, n_actors: int):
        if ls is None or "extra" not in ls:
            return self._fresh_extra(self.init_params(), n_actors)
        ex = ls["extra"]
        if ex["rb"]["action"].shape[2] != n_actors:       # a new set of actors: fresh replay, lifetime state kept
            ex = dict(ex, rb=_rb_init(self.core, n_actors))
        return ex

    def store_extra(self, ls, extra):
        return dict(ls, extra=extra)

    def initial_hidden(self, n: int):
        return jnp.zeros((n, self.core.carry_dim), F32)

    def policy_params(self, ls):
        return ls["params"]

    # ---------------------------------------------------------------- acting
    def policy_step(self, params, hidden, obs, first, key):
        return self._psj(params, hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        return _jit_policy_value(self.core)(params, hidden, obs, first)

    # ---------------------------------------------------------------- learning
    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        return _update_ex(self.core, params, opt_state, extra, batch, rng, axis_name)

    def update(self, ls, batch):
        extra = self.init_extra(ls, batch["first"].shape[1])
        params, opt_state, extra, rng, metrics = _update_ex_jit(self.core, ls["params"], ls["opt_state"], extra,
                                                                batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, extra=extra, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    # ---------------------------------------------------------------- optional capabilities
    def capabilities(self) -> dict:
        return C.capability_set({
            "predict_future": {"inputs": "observation_history (grid [T, M, ...], vec [T, M, D]), action_history "
                                         "[T-1, M], candidate_action_sequence [K, M]",
                               "outputs": "predicted observations (mean, std), effects (obs change vs last "
                                          "observation, reward), continuation probability, uncertainty (std over "
                                          "latent samples; prior entropy)"},
            "predict_action_effect": {"outputs": "predict_future for each single action"},
            "plan": {"method": "CEM over the learned model (actor-guided first iteration)",
                     "horizon": self.hp.plan_horizon, "candidates": self.hp.plan_candidates,
                     "iterations": self.hp.plan_iters}})

    def _hist(self, obs_history, action_history):
        g = jnp.asarray(obs_history["grid"], F32)
        v = jnp.asarray(obs_history["vec"], F32)
        if g.ndim == len(self.obs_shapes["grid"]) + 1:      # [T, ...] -> one history
            g, v = g[:, None], v[:, None]
            a = jnp.asarray(action_history, jnp.int32).reshape(-1, 1)
        else:
            a = jnp.asarray(action_history, jnp.int32)
        if a.shape[0] != g.shape[0] - 1:
            raise ValueError("action_history must hold the T-1 actions taken between the T observations")
        return g, v, a

    def predict_future(self, ls, obs_history, action_history, candidate_actions, key=None, n_samples: int = 8):
        """Predicted consequences of a candidate action sequence after an observation history.

        obs_history: {"grid": [T, (M,) V, V, C], "vec": [T, (M,) D]} (the episode starts at t = 0);
        action_history: [T-1, (M)] own actions between them; candidate_actions: [K] or [K, M].
        Returns (shapes [K, M, ...], step k = after the k-th candidate action):
        obs_mean / obs_std {grid, vec}: predicted observation and its spread over `n_samples` latent samples;
        effect {grid, vec, reward}: predicted change against the last observation, predicted reward;
        reward_mean / reward_std, continue_prob, latent_entropy (prior entropy), uncertainty (mean obs std)."""
        g, v, a = self._hist(obs_history, action_history)
        cand = jnp.asarray(candidate_actions, jnp.int32)
        if cand.ndim == 1:
            cand = jnp.broadcast_to(cand[:, None], (cand.shape[0], g.shape[1]))
        key = jax.random.PRNGKey(0) if key is None else key
        return _jit_predict(self.core, int(n_samples))(ls["params"], ls["extra"]["obs_rms"], g, v, a, cand, key)

    def predict_action_effect(self, ls, obs_history, action_history, key=None, n_samples: int = 8):
        """predict_future with each single action: shapes [A, M, ...] (index = action id)."""
        g, v, a = self._hist(obs_history, action_history)
        M = g.shape[1]
        acts = jnp.arange(self.n_actions, dtype=jnp.int32)
        out = []
        key = jax.random.PRNGKey(0) if key is None else key
        for i in range(self.n_actions):
            o = self.predict_future(ls, {"grid": g, "vec": v}, a, jnp.full((1, M), acts[i]), key, n_samples)
            out.append(jax.tree_util.tree_map(lambda x: x[0], o))
        return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *out)

    def plan(self, ls, obs_history, action_history, key=None):
        """CEM plan from the state after a single observation history -> {actions [Hp], score}."""
        g, v, a = self._hist(obs_history, action_history)
        key = jax.random.PRNGKey(0) if key is None else key
        best_a, best_s, p0 = _jit_plan(self.core)(ls["params"], g[:, :1], v[:, :1], a[:, :1], key)
        return {"actions": best_a[:, 0], "score": best_s[0], "first_step_probs": p0[0]}

    # ---------------------------------------------------------------- accounting
    def flop_units(self) -> dict:
        return flop_units(self.core, self.seed)

    def accounting(self, ls) -> dict:
        """Lifetime counters (exact integers) and the compute derived from them."""
        counts = C.read_counters(ls["extra"]["counters"])
        return dict(counts, **compute_from_counters(self.core, counts, self.flop_units()))

    # ---------------------------------------------------------------- checkpoints
    def header(self) -> dict:
        return dict(super().header(), carry_dim=self.core.carry_dim)

    def save(self, ls, include_replay: bool = True) -> bytes:
        st = {k: ls[k] for k in self.STATE_KEYS}
        if not include_replay:
            st = dict(st, extra={k: v for k, v in st["extra"].items() if k != "rb"})
        hdr = dict(self.header(), replay_included=bool(include_replay))
        payload = {"header": json.dumps(hdr, sort_keys=True), "ls": serialization.to_state_dict(to_numpy_tree(st))}
        return serialization.msgpack_serialize(payload)

    def load(self, data: bytes):
        payload = serialization.msgpack_restore(data)
        header = json.loads(payload["header"])
        header["hparams"] = legacy_hparams(header.get("hparams", {}))
        mine = self.header()
        for k in ("learner", "version", "obs_shapes", "n_actions", "hparams", "carry_dim"):
            if header.get(k) != mine[k]:
                raise ValueError(f"checkpoint {k}={header.get(k)!r} does not match this learner ({mine[k]!r})")
        n = int(np.asarray(payload["ls"]["hidden"]).shape[0])
        template = self.init()
        template["hidden"] = self.initial_hidden(n)
        template["extra"]["rb"] = _rb_init(self.core, n)
        if not header["replay_included"]:
            fresh_rb = template["extra"]["rb"]
            template["extra"] = {k: v for k, v in template["extra"].items() if k != "rb"}
        restored = serialization.from_state_dict(template, payload["ls"])
        out = jax.tree_util.tree_map(lambda t, x: jnp.asarray(x, dtype=jnp.asarray(t).dtype), template, restored)
        if not header["replay_included"]:
            out["extra"] = dict(out["extra"], rb=fresh_rb)
        return out

    # ---------------------------------------------------------------- declarations
    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = tree_param_count(self.init_params())
        return self._param_count

    def param_counts(self) -> dict:
        p = self.init_params()
        out = {k: tree_param_count(p[k]) for k in ("wm", "actor", "critic")}
        return dict(out, total_trained=self.param_count(), slow_critic_copy=tree_param_count(p["critic"]))

    def hparams(self) -> dict:
        return self.hp.to_dict()

    def replay_bytes(self, n_actors: int) -> int:
        rb = jax.eval_shape(lambda: _rb_init(self.core, n_actors))
        return int(sum(np.prod(x.shape) * np.dtype(x.dtype).itemsize for x in jax.tree_util.tree_leaves(rb)))

    def architecture(self) -> dict:
        hp = self.hp
        pc = self.param_counts()
        return {"encoder": f"grid: 2 x PatchConv3x3({hp.conv_channels}) SiLU -> Dense({hp.embed}) LN SiLU; vec: symlog "
                           f"-> Dense({hp.vec_hidden}) LN SiLU; merge Dense({hp.embed}) LN SiLU",
                "dynamics": f"RSSM-lite: GRUCell({hp.deter}) over Dense({hp.hidden})([z, a]); {hp.groups} categorical "
                            f"latents x {hp.classes} classes (unimix {hp.unimix}); prior MLP(h), posterior MLP(h, e)",
                "heads": f"grid decoder MLP({hp.dec_hidden}) (MSE), vector decoder MLP({hp.hidden}) (symlog MSE), "
                         f"reward MLP({hp.hidden}) two-hot {hp.n_bins} bins and continuation MLP({hp.hidden}) "
                         f"Bernoulli of transition t on {_HEAD_INPUT[hp.head_input]}",
                "actor": f"MLP 2 x {hp.hidden} -> {self.n_actions} logits (head gain {hp.head_gain})",
                "critic": f"MLP 2 x {hp.hidden} -> two-hot {hp.n_bins} bins; slow copy (EMA {hp.slow_tau})",
                "policy_carry": f"[h ({hp.deter}), z ({self.core.zdim}), onehot(a_prev) ({self.n_actions})], "
                                "zeros at episode start",
                "param_counts": pc, "param_count": self.param_count(),
                "external_memory": {"replay_rollouts": hp.replay_rollouts, "replay_transitions_per_actor":
                                    hp.replay_rollouts * hp.n_steps,
                                    "bytes_for_n_actors": {str(self.n_actors): self.replay_bytes(self.n_actors)}}}

    def declared_priors(self) -> dict:
        hp = self.hp
        return dict(TRACK_A_COMMON, learner=self.name, updates_weights=True, architecture=self.architecture(),
                    rewards="only the environment signal declared by the experiment; no intrinsic reward",
                    algorithm=("Dreamer-style: RSSM-lite world model on replayed real sequences; actor-critic on "
                               f"imagined rollouts (horizon {hp.horizon}, lambda-returns, REINFORCE + entropy "
                               f"{hp.ent_coef}, return normalisation, slow critic"
                               + (f"; critic also regressed on lambda-returns of the replayed real sequences, "
                                  f"weight {hp.repval_coef}" if hp.repval_coef > 0 else "")
                               + "); the actor learns only in imagination; Adam per component"),
                    architectural_priors=["symlog transform of the internal vector (inputs)",
                                          ("reconstruction targets standardised per grid channel / vector dimension by "
                                           "running statistics of the learner's own observations (std floor "
                                           f"{hp.norm_floor})" if hp.norm_targets else
                                           "reconstruction targets: grid, symlog(vector) (DreamerV3)"),
                                          "two-hot symlog regression of reward and value",
                                          f"reward-loss weight 1 + {hp.rew_event_weight} on transitions with a "
                                          "non-zero "
                                          "environment signal (sparse-event emphasis; 0 = DreamerV3)",
                                          "categorical latent state with 1% uniform mix", "reward and continuation of a "
                                          f"transition read from {_HEAD_INPUT[hp.head_input]}", "episode-start reset "
                                          "of the recurrent carry (as PPO-RNN)"],
                    hyperparameters=self.hparams(), capabilities=self.capabilities(),
                    accounting=("real, replayed and imagined transitions are separate exact counters "
                                "(learn.wm.common); imagination and replay are included in training compute"),
                    references=["Hafner et al. 2023, Mastering diverse domains through world models (DreamerV3)",
                                "Hafner et al. 2020, Mastering Atari with discrete world models (DreamerV2)"])

    def describe_architecture(self) -> dict:
        return self.declared_priors()


class DreamerMPC(DreamerLite):
    """`learn.wm.mpc`: DreamerLite acting by CEM planning over its learned model (learning unchanged)."""

    name = "wm_mpc"

    def __init__(self, cfg, seed: int, hp: DreamerHParams | None = None, n_actors: int | None = None):
        super().__init__(cfg, seed, hp=hp, n_actors=n_actors)
        self.core = _mpc_core(self.core)
        self._psj = _jit_mpc_policy_step(self.core)

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        hp = self.hp
        d.update(learner=self.name,
                 algorithm=d["algorithm"] + (f"; acts by CEM planning over the learned model (horizon "
                                             f"{hp.plan_horizon}, {hp.plan_candidates} candidates, {hp.plan_iters} "
                                             f"iterations, {hp.plan_elites} elites, act={hp.plan_act})"))
        return d


@dataclass(frozen=True)
class _MPCCore(_Core):
    pass


def _mpc_core(core: _Core) -> _MPCCore:
    return _MPCCore(core.wm, core.actor, core.critic, core.hp, core.n_actions, core.grid_shape, core.vec_dim)


def _mpc_counts(core, inc, T, N):
    hp = core.hp
    inc = dict(inc)
    inc["planning_model_steps"] = jnp.asarray(T * N * hp.plan_iters * hp.plan_candidates * hp.plan_horizon, jnp.int32)
    inc["planning_value_evals"] = jnp.asarray(T * N * hp.plan_iters * hp.plan_candidates, jnp.int32)
    return inc


def _extra_counts(core: _Core, inc, T, N):
    """Planner work of the rollout that produced the batch (wm_mpc only; the core type is static under jit)."""
    if isinstance(core, _MPCCore):
        return _mpc_counts(core, inc, T, N)
    return inc


def wm_dreamer(cfg, seed: int, **kw) -> DreamerLite:
    return DreamerLite(cfg, seed, **kw)


def wm_mpc(cfg, seed: int, **kw) -> DreamerMPC:
    return DreamerMPC(cfg, seed, **kw)
