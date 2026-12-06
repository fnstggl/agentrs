"""Recurrent PPO from random initialisation (Track A), and its frozen-weight control.

Algorithm as in purejaxrl `ppo_rnn.py` (C. Lu et al., "Discovered policy optimisation", 2022;
https://github.com/luchris429/purejaxrl) and Craftax_Baselines `ppo_rnn.py` (M. Matthews et al., 2024): rollouts of
T steps over N actors, GAE(lambda) with the episode-end flag of each step, `update_epochs` passes over
`n_minibatches` minibatches that split the ACTORS (whole sequences, recurrent state re-run from the rollout's
initial hidden state), clipped surrogate + clipped value loss + entropy bonus, Adam with global-norm clipping.

Multi-agent changes (ours): agent slots are independent actors of one shared policy; steps of agents that died
before the world reset are invalid (`valid` mask) and are excluded from every loss term, from advantage
normalisation and from the statistics. The episode-end flag cuts GAE at death, so invalid steps never leak into
valid advantages.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import nets
from .base import TRACK_A_COMMON, LearnerBase, tree_param_count

F32 = jnp.float32


@dataclass(frozen=True)
class PPOHParams:
    lr: float = 3e-4
    anneal_lr: bool = False
    anneal_updates: int = 0          # total updates for linear annealing (when anneal_lr)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    n_minibatches: int = 4
    n_steps: int = 64                # rollout length used by the trainers
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def compute_gae(reward, value, done, last_value, gamma, lam):
    """Generalised advantage estimation over [T, N] (done_t = episode ended on step t)."""
    def step(carry, x):
        gae, next_value = carry
        r, v, d = x
        nd = 1.0 - d.astype(F32)
        delta = r + gamma * next_value * nd - v
        gae = delta + gamma * lam * nd * gae
        return (gae, v), gae

    _, adv = jax.lax.scan(step, (jnp.zeros_like(last_value), last_value), (reward, value, done), reverse=True)
    return adv, adv + value


def _masked_mean(x, m, msum):
    return jnp.sum(x * m) / msum


def ppo_loss(params, apply_fn, hp: PPOHParams, init_hidden, mb, adv, targets):
    _, logits, value = apply_fn(params, init_hidden, mb["grid"], mb["vec"], mb["first"])
    m = mb["valid"].astype(F32)
    msum = jnp.maximum(jnp.sum(m), 1.0)
    logp = nets.categorical_logp(logits, mb["action"])
    v_clip = mb["value"] + jnp.clip(value - mb["value"], -hp.clip_eps, hp.clip_eps)
    v_loss = 0.5 * _masked_mean(jnp.maximum(jnp.square(value - targets), jnp.square(v_clip - targets)), m, msum)
    a_mean = _masked_mean(adv, m, msum)
    a_std = jnp.sqrt(_masked_mean(jnp.square(adv - a_mean), m, msum))
    advn = (adv - a_mean) / (a_std + 1e-8)
    log_ratio = logp - mb["logp"]
    ratio = jnp.exp(log_ratio)
    pg = -jnp.minimum(ratio * advn, jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps) * advn)
    pg_loss = _masked_mean(pg, m, msum)
    entropy = _masked_mean(nets.categorical_entropy(logits), m, msum)
    total = pg_loss + hp.vf_coef * v_loss - hp.ent_coef * entropy
    aux = {"loss": total, "pg_loss": pg_loss, "v_loss": v_loss, "entropy": entropy,
           "approx_kl": _masked_mean((ratio - 1.0) - log_ratio, m, msum),
           "clip_frac": _masked_mean((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(F32), m, msum)}
    return total, aux


def make_optimizer(hp: PPOHParams):
    if hp.anneal_lr and hp.anneal_updates > 0:
        per_update = hp.update_epochs * hp.n_minibatches

        def lr(count):
            return hp.lr * jnp.maximum(1.0 - (count // per_update) / hp.anneal_updates, 0.0)
    else:
        lr = hp.lr
    return optax.chain(optax.clip_by_global_norm(hp.max_grad_norm), optax.adam(learning_rate=lr, eps=1e-5))


def ppo_update(params, opt_state, batch, rng, *, apply_fn, tx, hp: PPOHParams, axis_name=None):
    """One PPO update on a rollout batch. batch: grid/vec [T,N,...], first/action/logp/value/reward/done/valid [T,N],
    init_hidden [N,H], last_value [N]. Returns params, opt_state, rng, metrics (means over epochs and minibatches).
    With `axis_name` (inside pmap over XLA host devices) every minibatch gradient is averaged across devices
    (lax.pmean), so replicated params stay identical; each device holds its own actors."""
    adv, targets = compute_gae(batch["reward"].astype(F32), batch["value"], batch["done"], batch["last_value"],
                               hp.gamma, hp.gae_lambda)
    N = batch["first"].shape[1]
    nmb = hp.n_minibatches
    assert N % nmb == 0, f"actors ({N}) must be divisible by n_minibatches ({nmb})"
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "logp", "value", "valid")}
    grad_fn = jax.value_and_grad(ppo_loss, has_aux=True)

    def epoch(carry, _):
        params, opt_state, rng = carry
        rng, k = jax.random.split(rng)
        perm = jax.random.permutation(k, N)

        def split(x, axis):   # [.., N, ..] -> [nmb, .., N/nmb, ..]
            x = jnp.take(x, perm, axis=axis)
            x = jnp.reshape(x, x.shape[:axis] + (nmb, N // nmb) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (jax.tree_util.tree_map(lambda x: split(x, 1), seq), split(batch["init_hidden"], 0),
               split(adv, 1), split(targets, 1))

        def minibatch(carry, xs):
            params, opt_state = carry
            mb, h0, a, t = xs
            (_, aux), grads = grad_fn(params, apply_fn, hp, h0, mb, a, t)
            if axis_name is not None:
                grads = jax.lax.pmean(grads, axis_name)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return (params, opt_state), aux

        (params, opt_state), aux = jax.lax.scan(minibatch, (params, opt_state), mbs)
        return (params, opt_state, rng), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    metrics = {k: jnp.mean(v) for k, v in aux.items()}
    m = batch["valid"].astype(F32)
    msum = jnp.maximum(jnp.sum(m), 1.0)
    metrics["value_mean"] = jnp.sum(batch["value"] * m) / msum
    metrics["adv_mean"] = jnp.sum(adv * m) / msum
    tmean = jnp.sum(targets * m) / msum
    var_t = jnp.sum(jnp.square(targets - tmean) * m) / msum
    var_e = jnp.sum(jnp.square(targets - batch["value"]) * m) / msum
    metrics["explained_var"] = 1.0 - var_e / jnp.maximum(var_t, 1e-8)     # critic quality on this batch (pre-update)
    if axis_name is not None:
        metrics = jax.lax.pmean(metrics, axis_name)
    return params, opt_state, rng, metrics


@functools.lru_cache(maxsize=None)
def _jit_init(net):
    return jax.jit(net.init)


@functools.lru_cache(maxsize=None)
def _jit_update(net, hp: PPOHParams):
    """Compiled update shared by every learner instance with the same architecture and hyperparameters."""
    return jax.jit(functools.partial(ppo_update, apply_fn=net.apply, tx=make_optimizer(hp), hp=hp))


@functools.lru_cache(maxsize=None)
def _jit_policy_step(net):
    def step(params, hidden, obs, first, key):
        h, logits, value = net.apply(params, hidden, obs["grid"][None], obs["vec"][None], first[None])
        action = nets.categorical_sample(key, logits[0])
        return h, action, nets.categorical_logp(logits[0], action), value[0]
    return jax.jit(step)


@functools.lru_cache(maxsize=None)
def _jit_value(net):
    return jax.jit(lambda params, hidden, obs, first: net.apply(params, hidden, obs["grid"][None], obs["vec"][None],
                                                                first[None])[2][0])


class PPORNN(LearnerBase):
    """`learn.ppo_rnn`: conv + MLP encoder, GRU core, actor and critic heads; trained with PPO."""

    name = "ppo_rnn"
    trains = True

    def __init__(self, cfg, seed: int, hp: PPOHParams | None = None, n_actors: int | None = None):
        super().__init__(cfg, seed, n_actors)
        self.hp = hp or PPOHParams()
        self.net = nets.ActorCriticGRU(n_actions=self.n_actions, hidden=self.hp.hidden,
                                       conv_channels=self.hp.conv_channels, vec_hidden=self.hp.vec_hidden,
                                       head_gain=self.hp.head_gain)
        self.tx = make_optimizer(self.hp)
        self._update_jit = _jit_update(self.net, self.hp)
        self._psj = _jit_policy_step(self.net)
        self._param_count = None

    # ---------------------------------------------------------------- state
    def init_params(self):
        k = jax.random.PRNGKey(self.seed)
        g = jnp.zeros((1, 1) + tuple(self.obs_shapes["grid"]), F32)
        v = jnp.zeros((1, 1) + tuple(self.obs_shapes["vec"]), F32)
        return _jit_init(self.net)(k, self.initial_hidden(1), g, v, jnp.zeros((1, 1), bool))

    def init(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt_state": self.tx.init(params), "hidden": self.initial_hidden(self.n_actors),
                "rng": jax.random.fold_in(jax.random.PRNGKey(self.seed), 1), "n_updates": jnp.zeros((), jnp.int32)}

    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates")

    def initial_hidden(self, n: int):
        return jnp.zeros((n, self.hp.hidden), F32)

    def policy_params(self, ls):
        return ls["params"]

    # ---------------------------------------------------------------- acting
    def apply(self, params, hidden, obs, first):
        """Single step on flat obs [N, ...] -> hidden, logits [N, A], value [N]."""
        h, logits, value = self.net.apply(params, hidden, obs["grid"][None], obs["vec"][None], first[None])
        return h, logits[0], value[0]

    def policy_step(self, params, hidden, obs, first, key):
        return self._psj(params, hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        return _jit_value(self.net)(params, hidden, obs, first)

    # ---------------------------------------------------------------- learning
    def update_pure(self, params, opt_state, batch, rng, axis_name=None):
        return ppo_update(params, opt_state, batch, rng, apply_fn=self.net.apply, tx=self.tx, hp=self.hp,
                          axis_name=axis_name)

    def update(self, ls, batch):
        params, opt_state, rng, metrics = self._update_jit(ls["params"], ls["opt_state"], batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    # ---------------------------------------------------------------- declarations
    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = tree_param_count(self.init_params())
        return self._param_count

    def hparams(self) -> dict:
        return self.hp.to_dict()

    def architecture(self) -> dict:
        hp = self.hp
        return {"encoder_grid": f"2 x Conv(3x3, {hp.conv_channels}, SAME, relu) -> Dense({hp.hidden}, relu)",
                "encoder_vec": f"Dense({hp.vec_hidden}, relu)", "merge": f"Dense({hp.hidden}, relu)",
                "core": f"GRUCell({hp.hidden}), reset to zeros at episode start",
                "heads": f"actor Dense({hp.hidden}, relu) -> Dense(n_actions); critic Dense({hp.hidden}, relu) -> Dense(1)",
                "init": f"orthogonal: sqrt(2) hidden, {hp.head_gain} policy head, 1.0 value head; zero biases; "
                        f"PRNGKey(learner seed)",
                "param_count": self.param_count()}

    def declared_priors(self) -> dict:
        return dict(TRACK_A_COMMON, learner=self.name, updates_weights=True, architecture=self.architecture(),
                    algorithm="PPO (clipped surrogate, clipped value loss, entropy bonus, GAE), Adam",
                    hyperparameters=self.hparams(),
                    references=["purejaxrl ppo_rnn.py (Lu et al. 2022)", "Craftax_Baselines ppo_rnn.py (Matthews et "
                                "al. 2024)"])


class Frozen(PPORNN):
    """`learn.frozen(init_seed)`: the PPO-RNN network at its random initialisation, never updated (control).

    Frozen(cfg, s) has exactly the initial weights of PPORNN(cfg, s) (same architecture, hyperparameters and init
    key), so each trained seed has a matched frozen control. It acts by sampling from its (untrained) policy."""

    name = "frozen"
    trains = False

    def init(self) -> dict:
        return {"params": self.init_params(), "hidden": self.initial_hidden(self.n_actors),
                "n_updates": jnp.zeros((), jnp.int32)}

    STATE_KEYS = ("params", "hidden", "n_updates")

    def update(self, ls, batch):
        return ls, {}

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        d.update(learner=self.name, updates_weights=False,
                 algorithm="none: randomly initialised network, weights never updated (matched control)")
        return d


def frozen(cfg, init_seed: int, **kw) -> Frozen:
    return Frozen(cfg, init_seed, **kw)


def ppo_rnn(cfg, seed: int, **kw) -> PPORNN:
    return PPORNN(cfg, seed, **kw)

