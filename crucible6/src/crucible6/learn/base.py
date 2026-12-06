"""Learner interface (INTERFACE_CONTRACTS section 6) and shared helpers.

    L = Learner(cfg, seed); ls = L.init(); a, ls = L.act(ls, obs, key); ls, metrics = L.update(ls, batch)
    L.save(ls) -> bytes ; L.load(bytes) -> ls ; L.param_count() ; L.declared_priors() -> dict

Additions (compatible extensions, documented):
* `act(ls, obs, key, first=None)`: `first` (bool, one per actor) marks actors whose observation starts a new episode;
  their recurrent state is reset before acting (the VecEnv `done` of the previous step).
* obs may carry any leading axes (e.g. [B, A, ...] from VecEnv or [N, ...]); actions come back with the same leading
  axes. Every leading index is an independent actor with its own recurrent state; one shared policy acts for all of
  them and never sees another actor's observation.
* functional policy API used by jitted rollouts: `initial_hidden(n)`, `policy_params(ls)`,
  `policy_step(params, hidden, obs, first, key) -> (hidden, action, logp, value)` on flat [N, ...] observations.
* `cfg` may be a WorldConfig (observation layout from crucible6.schema) or any object with `obs_shapes` and
  `n_actions` (e.g. a FunctionalEnv; used for the toy tasks in the tests).
"""
from __future__ import annotations

import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from .. import schema
from ..config import WorldConfig

TRACK_A_COMMON = {
    "track": "A",
    "pretrained_weights": None,
    "pretrained_encoders": None,
    "demonstrations": None,
    "language": None,
    "observation_interface": "crucible6.env.observe v1 (INTERFACE_CONTRACTS 5): egocentric window + internal vector",
    "action_interface": "flat elementary action ids (crucible6.schema, v1)",
    "rewards": "only the environment signal mode declared by the experiment; no intrinsic reward in M1",
    "multi_agent": "one shared policy; every agent slot is an independent actor with its own recurrent state; "
                   "no access to other agents' observations",
}


def spec_of(cfg) -> tuple[dict, int]:
    """(obs_shapes, n_actions) of a WorldConfig or of an object exposing them (FunctionalEnv, VecEnv)."""
    if isinstance(cfg, WorldConfig):
        from ..env.observe import shapes
        return shapes(cfg), schema.n_actions(cfg)            # v1/v2: schema.obs_shapes; v3: env layout (EL-V3-1)
    return {k: tuple(v) for k, v in cfg.obs_shapes.items()}, int(cfg.n_actions)


def flatten_obs(obs: dict, obs_shapes: dict):
    """obs with leading axes L... -> (flat obs [N, ...], leading shape)."""
    lead = tuple(obs["grid"].shape[: obs["grid"].ndim - len(obs_shapes["grid"])])
    n = int(np.prod(lead)) if lead else 1
    flat = {k: jnp.reshape(jnp.asarray(obs[k], dtype=jnp.float32), (n,) + tuple(obs_shapes[k])) for k in ("grid", "vec")}
    return flat, lead


def to_numpy_tree(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


class LearnerBase:
    """Shared plumbing: save/load with a validated header, act() over arbitrary leading axes."""

    name = "base"
    version = 1

    def __init__(self, cfg, seed: int, n_actors: int | None = None):
        self.cfg = cfg
        self.seed = int(seed)
        self.obs_shapes, self.n_actions = spec_of(cfg)
        self.n_actors = int(n_actors if n_actors is not None else getattr(cfg, "n_agents", 1))

    # ------------------------------------------------------------------ to implement
    def init(self) -> dict:
        raise NotImplementedError

    def initial_hidden(self, n: int):
        raise NotImplementedError

    def policy_params(self, ls):
        raise NotImplementedError

    def policy_step(self, params, hidden, obs, first, key):
        raise NotImplementedError

    def update(self, ls, batch):
        return ls, {}

    # learner-side state that the fused trainer carries besides params/optimizer (e.g. RND target network and running
    # normalisation statistics); empty for plain PPO
    def init_extra(self, ls, n_actors: int):
        return {}

    def store_extra(self, ls, extra):
        return ls

    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        params, opt_state, rng, metrics = self.update_pure(params, opt_state, batch, rng, axis_name=axis_name)
        return params, opt_state, extra, rng, metrics

    def param_count(self) -> int:
        return 0

    def hparams(self) -> dict:
        return {}

    def declared_priors(self) -> dict:
        raise NotImplementedError

    # ------------------------------------------------------------------ shared
    def act(self, ls, obs, key, first=None):
        flat, lead = flatten_obs(obs, self.obs_shapes)
        n = flat["grid"].shape[0]
        hidden = ls["hidden"]
        if hidden.shape[0] != n:                     # a new batch of actors: fresh recurrent state
            hidden = self.initial_hidden(n)
        f = jnp.zeros((n,), bool) if first is None else jnp.reshape(jnp.asarray(first, bool), (n,))
        hidden, action, logp, value = self._policy_step_jit(self.policy_params(ls), hidden, flat, f, key)
        ls = dict(ls, hidden=hidden, last_logp=logp, last_value=value)
        return jnp.reshape(action, lead), ls

    @property
    def _policy_step_jit(self):
        if not hasattr(self, "_psj"):
            self._psj = jax.jit(self.policy_step)
        return self._psj

    def header(self) -> dict:
        return {"learner": self.name, "version": self.version, "seed": self.seed,
                "obs_shapes": {k: list(v) for k, v in self.obs_shapes.items()}, "n_actions": self.n_actions,
                "hparams": self.hparams()}

    STATE_KEYS: tuple = ()

    def save(self, ls) -> bytes:
        ls = {k: ls[k] for k in self.STATE_KEYS} if self.STATE_KEYS else ls
        payload = {"header": json.dumps(self.header(), sort_keys=True),
                   "ls": serialization.to_state_dict(to_numpy_tree(ls))}
        return serialization.msgpack_serialize(payload)

    def load(self, data: bytes):
        payload = serialization.msgpack_restore(data)
        header = json.loads(payload["header"])
        mine = self.header()
        for k in ("learner", "version", "obs_shapes", "n_actions", "hparams"):
            if header[k] != mine[k]:
                raise ValueError(f"checkpoint {k}={header[k]!r} does not match this learner ({mine[k]!r})")
        template = self.init()
        restored = serialization.from_state_dict(template, payload["ls"])
        return jax.tree_util.tree_map(lambda t, x: jnp.asarray(x, dtype=jnp.asarray(t).dtype), template, restored)


def tree_param_count(params: Any) -> int:
    return int(sum(np.prod(np.shape(x)) for x in jax.tree_util.tree_leaves(params)))
