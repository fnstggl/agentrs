"""Accounting wrapper for the PPO-family learners (learn.base): PPO-RNN, PPO + RND (the existing `learn.rnd`), PPO +
ICM (`learn.wm.icm`), PPO + count bonus.

`Accounted(inner)` changes NO numerics: acting, the update, the RNG stream and the inner learner's state are exactly
the inner learner's (tested bit for bit). It adds, in the learner state under "acct", the exact counters of
`learn.wm.common` (real transitions; consumed = the on-policy batch x `update_epochs` passes, replayed = the
`update_epochs - 1` re-presentations beyond the first use (contract v5 section 6); policy steps;
rows through gradient steps; optimiser steps), the FLOPs derived from them (XLA cost analysis of the single-sample
graphs; intrinsic-reward modules included), the optional-capability declaration (all unavailable: these learners have
no observation-space model), and the separation of signals in the metrics: `reward_ext_mean` (the environment
signal, valid steps) next to the inner learner's intrinsic keys (`reward_int_raw`, `reward_int`).

    curiosity_rnd(cfg, seed, hp=..., rnd=...)    # wrapper over learn.rnd.PPORND
    curiosity_icm(cfg, seed, hp=..., icm=...)    # wrapper over learn.wm.icm.PPOICM
"""
from __future__ import annotations

import functools
import json

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ..base import LearnerBase, to_numpy_tree
from ..ppo_rnn import F32, PPORNN
from ..rnd import PPORND
from . import common as C
from .icm import ICM, PPOICM


def _counts(hp, batch):
    T, N = batch["first"].shape
    real = jnp.sum(batch["valid"].astype(jnp.int32))
    return {"agent_environment_transitions": real, "consumed_transitions": real * hp.update_epochs,
            "replayed_transitions": real * (hp.update_epochs - 1),
            "policy_steps": jnp.asarray(T * N, jnp.int32),
            "train_rows": jnp.asarray(T * N * hp.update_epochs, jnp.int32),
            "gradient_updates": jnp.asarray(hp.update_epochs * hp.n_minibatches, jnp.int32)}


@functools.lru_cache(maxsize=None)
def _counts_jit(hp):
    return jax.jit(functools.partial(_counts, hp))


def _ext_mean(batch):
    m = batch["valid"].astype(F32)
    return jnp.sum(batch["reward"].astype(F32) * m) / jnp.maximum(jnp.sum(m), 1.0)


class Accounted(LearnerBase):
    """Numerics-preserving wrapper adding exact experience / compute accounting to a PPO-family learner."""

    version = 1

    def __init__(self, inner: PPORNN):
        self.inner = inner
        self.cfg, self.seed = inner.cfg, inner.seed
        self.obs_shapes, self.n_actions, self.n_actors = inner.obs_shapes, inner.n_actions, inner.n_actors
        self.hp = inner.hp
        self.name = "acct:" + inner.name
        self.trains = inner.trains
        self.STATE_KEYS = tuple(inner.STATE_KEYS) + ("acct",)

    # ---------------------------------------------------------------- state (delegated)
    def init(self) -> dict:
        return dict(self.inner.init(), acct=C.zero_counters())

    def initial_hidden(self, n: int):
        return self.inner.initial_hidden(n)

    def policy_params(self, ls):
        return self.inner.policy_params(ls)

    def policy_step(self, params, hidden, obs, first, key):
        return self.inner.policy_step(params, hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        return self.inner.policy_value(params, hidden, obs, first)

    def init_extra(self, ls, n_actors: int):
        inner_ls = None if ls is None else {k: v for k, v in ls.items() if k != "acct"}
        acct = C.zero_counters() if ls is None or "acct" not in ls else ls["acct"]
        return {"inner": self.inner.init_extra(inner_ls, n_actors), "acct": acct}

    def store_extra(self, ls, extra):
        return dict(self.inner.store_extra(ls, extra["inner"]), acct=extra["acct"])

    # ---------------------------------------------------------------- learning (inner numerics, plus counters)
    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        params, opt_state, inner_extra, rng, metrics = self.inner.update_ex(params, opt_state, extra["inner"], batch,
                                                                            rng, axis_name=axis_name)
        inc = C.psum_counts(_counts(self.hp, batch), axis_name)
        ext = _ext_mean(batch)
        if axis_name is not None:
            ext = jax.lax.pmean(ext, axis_name)
        metrics = dict(metrics, reward_ext_mean=ext,
                       n_agent_environment_transitions=inc["agent_environment_transitions"].astype(F32),
                       n_replayed_transitions=inc["replayed_transitions"].astype(F32),
                       n_consumed_transitions=inc["consumed_transitions"].astype(F32),
                       n_gradient_updates=inc["gradient_updates"].astype(F32))
        return params, opt_state, {"inner": inner_extra, "acct": C.add_counters(extra["acct"], inc)}, rng, metrics

    def update(self, ls, batch):
        inner_ls = {k: v for k, v in ls.items() if k != "acct"}
        inner_ls, metrics = self.inner.update(inner_ls, batch)
        acct = C.add_counters(ls["acct"], _counts_jit(self.hp)(batch))
        metrics = dict(metrics, reward_ext_mean=float(_ext_mean(batch)))
        return dict(inner_ls, acct=acct), metrics

    # ---------------------------------------------------------------- accounting
    def flop_units(self) -> dict:
        return _flop_units(self.inner)

    def accounting(self, ls) -> dict:
        counts = C.read_counters(ls["acct"])
        u = self.flop_units()
        training = counts["train_rows"] * (u["ac_train_row"] + u["aux_train_row"]) + counts["policy_steps"] * u[
            "intrinsic_row"]
        return dict(counts, training_flops=int(training), planning_flops=0,
                    inference_flops=int(counts["policy_steps"] * u["policy_step"]),
                    flops_method="XLA HLO cost analysis of single-sample graphs x exact counters; a gradient step "
                                 "= 3 x "
                                 "forward; replayed_transitions = on-policy batch x (update_epochs - 1)")

    def capabilities(self) -> dict:
        return C.capability_set({})

    # ---------------------------------------------------------------- checkpoints
    def header(self) -> dict:
        return dict(self.inner.header(), learner=self.name, version=self.version, inner_version=self.inner.version)

    def save(self, ls) -> bytes:
        st = {k: ls[k] for k in self.STATE_KEYS}
        payload = {"header": json.dumps(self.header(), sort_keys=True),
                   "ls": serialization.to_state_dict(to_numpy_tree(st))}
        return serialization.msgpack_serialize(payload)

    def load(self, data: bytes):
        payload = serialization.msgpack_restore(data)
        header = json.loads(payload["header"])
        mine = self.header()
        for k in ("learner", "version", "obs_shapes", "n_actions", "hparams"):
            if header[k] != mine[k]:
                raise ValueError(f"checkpoint {k}={header[k]!r} does not match this learner ({mine[k]!r})")
        template = {k: v for k, v in self.init().items() if k in self.STATE_KEYS}
        restored = serialization.from_state_dict(template, payload["ls"])
        return jax.tree_util.tree_map(lambda t, x: jnp.asarray(x, dtype=jnp.asarray(t).dtype), template, restored)

    # ---------------------------------------------------------------- declarations
    def param_count(self) -> int:
        return self.inner.param_count()

    def hparams(self) -> dict:
        return self.inner.hparams()

    def declared_priors(self) -> dict:
        d = dict(self.inner.declared_priors())
        d.update(learner=self.name, wrapped_learner=self.inner.name, capabilities=self.capabilities(),
                 accounting=("exact counters (learn.wm.common): real transitions; replayed = on-policy batch x "
                             "(update_epochs - 1); no imagination or planning; numerics identical to the wrapped "
                             "learner"))
        return d

    def describe_architecture(self) -> dict:
        return self.declared_priors()


@functools.lru_cache(maxsize=None)
def _flop_units_cached(kind, net, aux, n_actions, grid_shape, vec_dim, seed, n_values):
    k = jax.random.PRNGKey(seed)
    g = jnp.zeros((1, 1) + grid_shape, F32)
    v = jnp.zeros((1, 1, vec_dim), F32)
    hid = net.hidden
    h = jnp.zeros((1, hid), F32)
    f = jnp.ones((1, 1), bool)
    pac = net.init(k, h, g, v, f)
    u = {"policy_step": C.xla_flops(lambda p, hh, gg, vv, ff, kk: net.apply(p, hh, gg, vv, ff), pac, h, g, v, f, k)}
    u["ac_train_row"] = 3 * u["policy_step"]
    d_in = int(np.prod(grid_shape)) + vec_dim
    x = jnp.zeros((1, d_in), F32)
    if kind == "rnd":
        target, predictor = aux
        pt, pp = target.init(k, x), predictor.init(k, x)
        tgt = C.xla_flops(lambda p, xx: target.apply(p, xx), pt, x)
        prd = C.xla_flops(lambda p, xx: predictor.apply(p, xx), pp, x)
        u["intrinsic_row"] = tgt + prd
        u["aux_train_row"] = tgt + 3 * prd
    elif kind == "icm":
        icm = aux
        a1 = jnp.zeros((1, n_actions), F32)
        pi = icm.init(k, x, x, a1)
        phi = C.xla_flops(lambda p, xx: icm.apply(p, xx, method=ICM.phi), pi, x)
        both = C.xla_flops(lambda p, x0, x1, aa: icm.apply(p, x0, x1, aa), pi, x, x, a1)
        fwd = both - 2 * phi
        u["intrinsic_row"] = 2 * phi + fwd
        u["aux_train_row"] = 3 * both
    else:
        u["intrinsic_row"] = 0
        u["aux_train_row"] = 0
    return u


def _flop_units(inner) -> dict:
    gs, vd = tuple(int(x) for x in inner.obs_shapes["grid"]), int(inner.obs_shapes["vec"][0])
    if isinstance(inner, PPORND):
        kind, aux = "rnd", (inner.target, inner.predictor)
    elif isinstance(inner, PPOICM):
        kind, aux = "icm", inner.icm
    else:
        kind, aux = "none", None
    return _flop_units_cached(kind, inner.net, aux, inner.n_actions, gs, vd, inner.seed, 1)


def curiosity_rnd(cfg, seed: int, **kw) -> Accounted:
    return Accounted(PPORND(cfg, seed, **kw))


def curiosity_icm(cfg, seed: int, **kw) -> Accounted:
    return Accounted(PPOICM(cfg, seed, **kw))


def accounted_ppo(cfg, seed: int, **kw) -> Accounted:
    return Accounted(PPORNN(cfg, seed, **kw))
