"""Recurrent PPO + an EPISODIC count-based exploration bonus (Track A; computed by the learner).

Motivation (docs/status/EL_ladder.md): RND's novelty decays over training, after which the inaction trap returns.
An episodic count bonus does not decay across training: counts restart at every episode, so visiting new states
within an episode stays rewarding for the whole run (cf. the episodic novelty of NGU, Badia et al. 2020, and SimHash
counting, Tang et al. 2017, "#Exploration"). Written for this code base.

* state abstraction: SimHash of the learner's OWN observation (flattened grid + vector, centred by a running mean):
  h(o) = bits of sign(P^T (o - mean)), P a fixed Gaussian matrix [D, n_bits] drawn from the learner seed;
* per actor and episode: n(h) counts (reset when an episode ends); bonus of a transition = beta / sqrt(n(h(o_{t+1})))
  after counting o_{t+1}; 0 when o_{t+1} starts a new episode or the agent was dead;
* the learner adds the bonus to the environment signal inside its own update (single critic); the environment never
  sees it, and logs keep them apart (`reward_mean` = environment, `bonus_mean` = this learner's bonus).
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .ppo_rnn import F32, PPOHParams, PPORNN, ppo_update, make_optimizer
from .rnd import _rms_update, rnd_input


@dataclass(frozen=True)
class CountHParams:
    beta: float = 0.05
    n_bits: int = 12

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _hash(xc, proj):
    bits = (xc @ proj > 0).astype(jnp.int32)                                 # [..., n_bits]
    return jnp.sum(bits * (2 ** jnp.arange(proj.shape[1], dtype=jnp.int32)), axis=-1)


def _bonus(chp: CountHParams, extra, batch, axis_name=None):
    nxt_g = jnp.concatenate([batch["grid"][1:], batch["last_grid"][None]], 0)
    nxt_v = jnp.concatenate([batch["vec"][1:], batch["last_vec"][None]], 0)
    x = rnd_input(nxt_g, nxt_v)                                              # [T, N, D]
    T, N = batch["first"].shape
    mask = (batch["valid"] & ~batch["done"])
    rms = _rms_update(extra["obs_rms"], x.reshape(T * N, -1), mask.astype(F32).reshape(-1), axis_name)
    h = _hash(x - rms["mean"], extra["proj"])                                # [T, N]
    counts0 = extra["counts"] if extra["counts"].shape[0] == N else jnp.zeros((N, 2 ** chp.n_bits), jnp.int32)
    idx = jnp.arange(N)

    def step(counts, xs):
        ht, mt, dt = xs
        counts = counts.at[idx, ht].add(mt.astype(jnp.int32))
        n = counts[idx, ht]
        b = jnp.where(mt, chp.beta / jnp.sqrt(jnp.maximum(n, 1).astype(F32)), 0.0)
        counts = jnp.where(dt[:, None], 0, counts)                            # a new episode starts after done
        return counts, b

    counts, bonus = jax.lax.scan(step, counts0, (h, mask, batch["done"]))
    return bonus, dict(extra, obs_rms=rms, counts=counts)


@functools.lru_cache(maxsize=None)
def _jit_update_ex(net, hp: PPOHParams, chp: CountHParams):
    def f(params, opt_state, extra, batch, rng):
        return _update_ex(net, hp, chp, params, opt_state, extra, batch, rng, None)
    return jax.jit(f)


def _update_ex(net, hp, chp, params, opt_state, extra, batch, rng, axis_name):
    bonus, extra = _bonus(chp, extra, batch, axis_name)
    b2 = dict(batch, reward=batch["reward"].astype(F32) + bonus)            # the learner's own training reward
    params, opt_state, rng, metrics = ppo_update(params, opt_state, b2, rng, apply_fn=net.apply,
                                                 tx=make_optimizer(hp), hp=hp, axis_name=axis_name)
    m = batch["valid"].astype(F32)
    bm = jnp.sum(bonus * m) / jnp.maximum(jnp.sum(m), 1.0)
    if axis_name is not None:
        bm = jax.lax.pmean(bm, axis_name)
    metrics["bonus_mean"] = bm
    return params, opt_state, extra, rng, metrics


class PPOCount(PPORNN):
    """`learn.ppo_count`: PPORNN + episodic SimHash count bonus computed by the learner."""

    name = "ppo_count"
    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates", "extra")

    def __init__(self, cfg, seed: int, hp: PPOHParams | None = None, count: CountHParams | None = None,
                 n_actors: int | None = None):
        self.chp = count or CountHParams()
        super().__init__(cfg, seed, hp=hp, n_actors=n_actors)
        self.d_in = int(np.prod(self.obs_shapes["grid"])) + int(self.obs_shapes["vec"][0])

    def init(self) -> dict:
        ls = super().init()
        ls["extra"] = self.init_extra(None, self.n_actors)
        return ls

    def init_extra(self, ls, n_actors: int):
        if ls is not None and "extra" in ls and ls["extra"]["counts"].shape[0] == n_actors:
            return ls["extra"]
        proj = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(self.seed), 23), (self.d_in, self.chp.n_bits),
                                 F32)
        return {"proj": proj, "counts": jnp.zeros((n_actors, 2 ** self.chp.n_bits), jnp.int32),
                "obs_rms": {"mean": jnp.zeros((self.d_in,), F32), "var": jnp.ones((self.d_in,), F32),
                            "count": jnp.asarray(1e-4, F32)}}

    def store_extra(self, ls, extra):
        return dict(ls, extra=extra)

    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        return _update_ex(self.net, self.hp, self.chp, params, opt_state, extra, batch, rng, axis_name)

    def bonus(self, extra, batch):
        return _bonus(self.chp, extra, batch)

    def update(self, ls, batch):
        extra = self.init_extra(ls, batch["first"].shape[1])
        params, opt_state, extra, rng, metrics = _jit_update_ex(self.net, self.hp, self.chp)(
            ls["params"], ls["opt_state"], extra, batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, extra=extra, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    def hparams(self) -> dict:
        return dict(self.hp.to_dict(), count=self.chp.to_dict())

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        d.update(learner=self.name, hyperparameters=self.hparams(),
                 rewards=("environment signal declared by the experiment + an episodic count bonus beta/sqrt(n) over "
                          f"a {self.chp.n_bits}-bit SimHash of the learner's own observation, computed by the learner "
                          "(never seen by the environment)"),
                 algorithm="PPO-RNN + episodic SimHash count bonus (Tang et al. 2017; episodic as in NGU)",
                 references=d["references"] + ["Tang et al. 2017 #Exploration (SimHash counts)",
                                               "Badia et al. 2020 Never Give Up (episodic novelty)"])
        d["architecture"] = dict(self.architecture(), count_bonus=f"fixed Gaussian projection {self.d_in}x"
                                 f"{self.chp.n_bits}, per-actor episodic counts over {2 ** self.chp.n_bits} buckets")
        return d


def ppo_count(cfg, seed: int, **kw) -> PPOCount:
    return PPOCount(cfg, seed, **kw)
