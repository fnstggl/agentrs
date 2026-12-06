"""Recurrent PPO + Random Network Distillation (Track A; the intrinsic reward is computed by the LEARNER).

Follows Burda, Edwards, Storkey, Klimov, "Exploration by Random Network Distillation" (ICLR 2019) and the
Craftax_Baselines `ppo_rnd.py` / `models/rnd.py` implementation (Copyright (c) 2024 Michael Matthews, MIT License;
itself adapted from purejaxrl, Copyright (c) 2022 Chris Lu, MIT License). Written for this code base, not copied:

* a fixed, randomly initialised TARGET network f and a trained PREDICTOR g, both MLPs over the learner's own
  observation (flattened egocentric grid + internal vector, normalised by running mean/std and clipped to [-5, 5]);
* intrinsic reward of a transition t = mean_j (f(o_{t+1}) - g(o_{t+1}))_j^2, computed inside `update_ex` from the
  observations the learner itself received (the environment never sees it), 0 when o_{t+1} starts a new episode or the
  agent was dead; divided by a running std of the discounted intrinsic return (Burda's reward forward filter);
* two value heads (extrinsic, intrinsic); extrinsic GAE uses the environment signal exactly as plain PPO; intrinsic
  GAE uses gamma_int and is EPISODIC (cut at agent death / episode end; documented deviation from Burda's
  non-episodic default, chosen because a dead agent's later observations are not experience);
* policy advantage A = A_ext + int_coef * A_int (normalised over valid steps); the predictor is trained on the same
  minibatches (loss weight rnd_loss_coef) with the same optimizer.

Logs keep the signals apart: `reward_mean` (trainer) is the environment signal; this learner adds `reward_int_raw`,
`reward_int` (normalised), `adv_ext_std`, `adv_int_std`, `rnd_loss`.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from . import nets
from .base import tree_param_count
from .ppo_rnn import F32, PPOHParams, PPORNN, compute_gae, make_optimizer


@dataclass(frozen=True)
class RNDHParams:
    int_coef: float = 1.0          # weight of the intrinsic advantage (extrinsic weight 1); Burda used 2:1 ext:int
    int_gamma: float = 0.99
    feat: int = 128                # embedding size of target / predictor
    hidden: int = 256
    rnd_loss_coef: float = 1.0
    obs_clip: float = 5.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class RNDTarget(nn.Module):
    hidden: int
    feat: int

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        return nn.Dense(self.feat, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)


class RNDPredictor(nn.Module):
    """One layer deeper than the target (as in Burda et al.)."""
    hidden: int
    feat: int

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        x = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        return nn.Dense(self.feat, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)


def rnd_input(grid, vec):
    """[..., V, V, C] + [..., D] -> [..., V*V*C + D] (the learner's own observation, nothing else)."""
    lead = vec.shape[:-1]
    return jnp.concatenate([jnp.reshape(grid, lead + (-1,)), vec], axis=-1).astype(F32)


def _rms_update(rms, x, w, axis_name=None):
    """Running mean/var (parallel algorithm) over rows of x [M, D] (or [M]) weighted by mask w [M]."""
    n = jnp.sum(w)
    s1 = jnp.sum(x * w[..., None] if x.ndim > 1 else x * w, axis=0)
    s2 = jnp.sum(jnp.square(x) * w[..., None] if x.ndim > 1 else jnp.square(x) * w, axis=0)
    if axis_name is not None:
        n, s1, s2 = jax.lax.psum((n, s1, s2), axis_name)
    bm = s1 / jnp.maximum(n, 1.0)
    bv = jnp.maximum(s2 / jnp.maximum(n, 1.0) - jnp.square(bm), 0.0)
    tot = rms["count"] + n
    delta = bm - rms["mean"]
    mean = rms["mean"] + delta * n / jnp.maximum(tot, 1.0)
    m2 = rms["var"] * rms["count"] + bv * n + jnp.square(delta) * rms["count"] * n / jnp.maximum(tot, 1.0)
    var = m2 / jnp.maximum(tot, 1.0)
    keep = n > 0
    return {"mean": jnp.where(keep, mean, rms["mean"]), "var": jnp.where(keep, var, rms["var"]),
            "count": jnp.where(keep, tot, rms["count"])}


@dataclass(frozen=True)
class _Core:
    """Hashable bundle of everything the RND update needs (static under jit, so compiled functions are shared by
    every learner instance with the same architecture and hyperparameters)."""
    net: nn.Module
    target: nn.Module
    predictor: nn.Module
    hp: PPOHParams
    rnd: RNDHParams


def _intrinsic(core: _Core, params, extra, batch, axis_name=None):
    """Raw and normalised intrinsic rewards [T, N] for a rollout batch, plus updated statistics."""
    rnd = core.rnd
    nxt_g = jnp.concatenate([batch["grid"][1:], batch["last_grid"][None]], 0)
    nxt_v = jnp.concatenate([batch["vec"][1:], batch["last_vec"][None]], 0)
    x = rnd_input(nxt_g, nxt_v)                                              # [T, N, D]
    # o_{t+1} belongs to the same agent-episode only if the agent was alive and the episode did not end at t
    mask = (batch["valid"] & ~batch["done"]).astype(F32)
    T, N = mask.shape
    obs_rms = _rms_update(extra["obs_rms"], x.reshape(T * N, -1), mask.reshape(-1), axis_name)
    xn = jnp.clip((x - obs_rms["mean"]) / jnp.sqrt(obs_rms["var"] + 1e-8), -rnd.obs_clip, rnd.obs_clip)
    err = jnp.mean(jnp.square(core.target.apply(extra["target"], xn) - core.predictor.apply(params["rnd_pred"], xn)), -1)
    raw = jax.lax.stop_gradient(err) * mask

    def filt(ret, xs):                                                       # Burda's reward forward filter
        r, d = xs
        ret = ret * rnd.int_gamma + r
        return jnp.where(d, 0.0, ret), ret

    ret0 = extra["ret"] if extra["ret"].shape[0] == N else jnp.zeros((N,), F32)   # new set of actors
    ret_last, rets = jax.lax.scan(filt, ret0, (raw, batch["done"] | ~batch["valid"]))
    ret_rms = _rms_update(extra["ret_rms"], rets.reshape(-1), batch["valid"].astype(F32).reshape(-1), axis_name)
    r_int = raw / jnp.sqrt(ret_rms["var"] + 1e-8)
    extra = dict(extra, obs_rms=obs_rms, ret_rms=ret_rms, ret=ret_last)
    return raw, r_int, xn, mask, extra


def _update_ex(core: _Core, params, opt_state, extra, batch, rng, axis_name=None):
    hp, rnd = core.hp, core.rnd
    tx = make_optimizer(hp)
    raw, r_int, xn, nmask, extra = _intrinsic(core, params, extra, batch, axis_name)
    ve, vi = batch["value"][..., 0], batch["value"][..., 1]
    adv_e, tgt_e = compute_gae(batch["reward"].astype(F32), ve, batch["done"], batch["last_value"][..., 0],
                               hp.gamma, hp.gae_lambda)
    adv_i, tgt_i = compute_gae(r_int, vi, batch["done"], batch["last_value"][..., 1], rnd.int_gamma, hp.gae_lambda)
    adv = adv_e + rnd.int_coef * adv_i
    N = batch["first"].shape[1]
    nmb = hp.n_minibatches
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "logp", "valid")}
    seq.update(ve=ve, vi=vi, xn=xn, nmask=nmask, adv=adv, tgt_e=tgt_e, tgt_i=tgt_i)
    tparams = extra["target"]

    def loss_fn(p, h0, mb):
        _, logits, value = core.net.apply(p["ac"], h0, mb["grid"], mb["vec"], mb["first"])
        m = mb["valid"].astype(F32)
        msum = jnp.maximum(jnp.sum(m), 1.0)
        mean = lambda z: jnp.sum(z * m) / msum  # noqa: E731
        logp = nets.categorical_logp(logits, mb["action"])
        vl = 0.0
        for j, (old, tgt) in enumerate(((mb["ve"], mb["tgt_e"]), (mb["vi"], mb["tgt_i"]))):
            v = value[..., j]
            vc = old + jnp.clip(v - old, -hp.clip_eps, hp.clip_eps)
            vl = vl + 0.5 * mean(jnp.maximum(jnp.square(v - tgt), jnp.square(vc - tgt)))
        a_mean = mean(mb["adv"])
        advn = (mb["adv"] - a_mean) / (jnp.sqrt(mean(jnp.square(mb["adv"] - a_mean))) + 1e-8)
        log_ratio = logp - mb["logp"]
        ratio = jnp.exp(log_ratio)
        pg = mean(-jnp.minimum(ratio * advn, jnp.clip(ratio, 1 - hp.clip_eps, 1 + hp.clip_eps) * advn))
        ent = mean(nets.categorical_entropy(logits))
        nm = mb["nmask"]
        err = jnp.mean(jnp.square(jax.lax.stop_gradient(core.target.apply(tparams, mb["xn"]))
                                  - core.predictor.apply(p["rnd_pred"], mb["xn"])), -1)
        rnd_loss = jnp.sum(err * nm) / jnp.maximum(jnp.sum(nm), 1.0)
        total = pg + hp.vf_coef * vl - hp.ent_coef * ent + rnd.rnd_loss_coef * rnd_loss
        return total, {"loss": total, "pg_loss": pg, "v_loss": vl, "entropy": ent, "rnd_loss": rnd_loss,
                       "approx_kl": mean((ratio - 1.0) - log_ratio),
                       "clip_frac": mean((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(F32))}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def epoch(carry, _):
        p, o, r = carry
        r, k = jax.random.split(r)
        perm = jax.random.permutation(k, N)

        def split(x, axis):
            x = jnp.take(x, perm, axis=axis)
            x = jnp.reshape(x, x.shape[:axis] + (nmb, N // nmb) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (split(batch["init_hidden"], 0), jax.tree_util.tree_map(lambda z: split(z, 1), seq))

        def minibatch(c, xs):
            p, o = c
            h0, mb = xs
            (_, aux), g = grad_fn(p, h0, mb)
            if axis_name is not None:
                g = jax.lax.pmean(g, axis_name)
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), aux

        (p, o), aux = jax.lax.scan(minibatch, (p, o), mbs)
        return (p, o, r), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    metrics = {k: jnp.mean(v) for k, v in aux.items()}
    vm = batch["valid"].astype(F32)
    vs = jnp.maximum(jnp.sum(vm), 1.0)
    nms = jnp.maximum(jnp.sum(nmask), 1.0)
    metrics.update(reward_int_raw=jnp.sum(raw) / nms, reward_int=jnp.sum(r_int * nmask) / nms,
                   adv_ext_std=jnp.sqrt(jnp.sum(jnp.square(adv_e - jnp.sum(adv_e * vm) / vs) * vm) / vs),
                   adv_int_std=jnp.sqrt(jnp.sum(jnp.square(adv_i - jnp.sum(adv_i * vm) / vs) * vm) / vs),
                   value_ext_mean=jnp.sum(ve * vm) / vs, value_int_mean=jnp.sum(vi * vm) / vs,
                   int_ret_std=jnp.sqrt(extra["ret_rms"]["var"]),
                   explained_var=1.0 - (jnp.sum(jnp.square(tgt_e - ve) * vm) / vs) /
                   jnp.maximum(jnp.sum(jnp.square(tgt_e - jnp.sum(tgt_e * vm) / vs) * vm) / vs, 1e-8))
    if axis_name is not None:
        metrics = jax.lax.pmean(metrics, axis_name)
    return params, opt_state, extra, rng, metrics


_intrinsic_jit = jax.jit(_intrinsic, static_argnums=0, static_argnames=("axis_name",))
_update_ex_jit = jax.jit(_update_ex, static_argnums=0, static_argnames=("axis_name",))


def _init_all(core: _Core, seed, d_in, grid_shape, vec_shape):
    k = jax.random.PRNGKey(seed)
    g = jnp.zeros((1, 1) + tuple(grid_shape), F32)
    v = jnp.zeros((1, 1) + tuple(vec_shape), F32)
    ac = core.net.init(k, jnp.zeros((1, core.hp.hidden), F32), g, v, jnp.zeros((1, 1), bool))
    pred = core.predictor.init(jax.random.fold_in(k, 7), jnp.zeros((1, d_in), F32))
    tgt = core.target.init(jax.random.fold_in(jax.random.PRNGKey(seed), 11), jnp.zeros((1, d_in), F32))
    return {"ac": ac, "rnd_pred": pred}, tgt


_init_all_jit = jax.jit(_init_all, static_argnums=(0, 2, 3, 4))


class PPORND(PPORNN):
    """`learn.ppo_rnd`: PPORNN with an RND intrinsic bonus computed by the learner."""

    name = "ppo_rnd"
    trains = True
    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates", "extra")

    def __init__(self, cfg, seed: int, hp: PPOHParams | None = None, rnd: RNDHParams | None = None,
                 n_actors: int | None = None):
        self.rnd = rnd or RNDHParams()
        super().__init__(cfg, seed, hp=hp, n_actors=n_actors)
        self.net = nets.ActorCriticGRU(n_actions=self.n_actions, hidden=self.hp.hidden,
                                       conv_channels=self.hp.conv_channels, vec_hidden=self.hp.vec_hidden,
                                       head_gain=self.hp.head_gain, n_values=2)
        self.target = RNDTarget(self.rnd.hidden, self.rnd.feat)
        self.predictor = RNDPredictor(self.rnd.hidden, self.rnd.feat)
        self.d_in = int(np.prod(self.obs_shapes["grid"])) + int(self.obs_shapes["vec"][0])
        self._psj = _jit_policy_step2(self.net)
        self._value_jit = _jit_value2(self.net)
        self.core = _Core(self.net, self.target, self.predictor, self.hp, self.rnd)

    # ---------------------------------------------------------------- state
    def _init_all(self):
        return _init_all_jit(self.core, self.seed, self.d_in, tuple(self.obs_shapes["grid"]),
                             tuple(self.obs_shapes["vec"]))

    def init_params(self):
        return self._init_all()[0]

    def init(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt_state": self.tx.init(params), "hidden": self.initial_hidden(self.n_actors),
                "rng": jax.random.fold_in(jax.random.PRNGKey(self.seed), 1), "n_updates": jnp.zeros((), jnp.int32),
                "extra": self.init_extra(None, self.n_actors)}

    def init_extra(self, ls, n_actors: int):
        if ls is not None and "extra" in ls and ls["extra"]["ret"].shape[0] == n_actors:
            return ls["extra"]
        tgt = self._init_all()[1]
        return {"target": tgt,
                "obs_rms": {"mean": jnp.zeros((self.d_in,), F32), "var": jnp.ones((self.d_in,), F32),
                            "count": jnp.asarray(1e-4, F32)},
                "ret_rms": {"mean": jnp.zeros((), F32), "var": jnp.ones((), F32), "count": jnp.asarray(1e-4, F32)},
                "ret": jnp.zeros((n_actors,), F32)}

    def store_extra(self, ls, extra):
        return dict(ls, extra=extra)

    # ---------------------------------------------------------------- acting (policy uses the actor-critic only)
    def policy_params(self, ls):
        return ls["params"]

    def policy_step(self, params, hidden, obs, first, key):
        return self._psj(params["ac"], hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        return self._value_jit(params["ac"], hidden, obs, first)

    # ---------------------------------------------------------------- intrinsic reward and learning
    def intrinsic(self, params, extra, batch, axis_name=None):
        return _intrinsic(self.core, params, extra, batch, axis_name)

    def intrinsic_jit(self, params, extra, batch):
        return _intrinsic_jit(self.core, params, extra, batch)

    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        return _update_ex(self.core, params, opt_state, extra, batch, rng, axis_name)

    def update(self, ls, batch):
        extra = self.init_extra(ls, batch["first"].shape[1])
        params, opt_state, extra, rng, metrics = _update_ex_jit(self.core, ls["params"], ls["opt_state"], extra,
                                                                batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, extra=extra, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    # ---------------------------------------------------------------- declarations
    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = tree_param_count(self.init_params())
        return self._param_count

    def hparams(self) -> dict:
        return dict(self.hp.to_dict(), rnd=self.rnd.to_dict())

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        arch = self.architecture()
        arch.update(value_heads="2 (extrinsic, intrinsic)",
                    rnd_target=f"fixed random MLP {self.d_in}->{self.rnd.hidden}->{self.rnd.feat} (never trained)",
                    rnd_predictor=f"MLP {self.d_in}->{self.rnd.hidden}->{self.rnd.hidden}->{self.rnd.feat}",
                    param_count_trained=self.param_count())
        d.update(learner=self.name, architecture=arch, hyperparameters=self.hparams(),
                 rewards=("environment signal mode declared by the experiment (extrinsic) + an RND novelty bonus "
                          "computed by the learner from its own observations (intrinsic, never seen by the "
                          f"environment); advantage = A_ext + {self.rnd.int_coef} * A_int"),
                 algorithm="PPO-RNN + random network distillation (Burda et al. 2019)",
                 references=d["references"] + ["Burda et al. 2019, Exploration by Random Network Distillation",
                                               "Craftax_Baselines ppo_rnd.py / models/rnd.py (MIT, M. Matthews 2024)"])
        return d


@functools.lru_cache(maxsize=None)
def _jit_policy_step2(net):
    def step(params, hidden, obs, first, key):
        h, logits, value = net.apply(params, hidden, obs["grid"][None], obs["vec"][None], first[None])
        action = nets.categorical_sample(key, logits[0])
        return h, action, nets.categorical_logp(logits[0], action), value[0]
    return jax.jit(step)


@functools.lru_cache(maxsize=None)
def _jit_value2(net):
    return jax.jit(lambda params, hidden, obs, first: net.apply(params, hidden, obs["grid"][None], obs["vec"][None],
                                                                first[None])[2][0])


def ppo_rnd(cfg, seed: int, **kw) -> PPORND:
    return PPORND(cfg, seed, **kw)
