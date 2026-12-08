"""Packed joint action code and the kernel step function of a Mode B world (docs/UNIVERSE_MODE_B.md 7.1).

The kernel store logs int32[T, A] actions. A v3 parallel-channel world takes (a[A], u[A, B]) per tick, a in [0, N),
u in [0, S]. The packed code

    packed = a + N * sum_b u[b] * (S + 1)^b

is a bijection onto [0, N (S + 1)^B) (refused unless that range fits int32), so the store's replay / verify / fork
cover utterances too, with no change to the world or the store. Emit-mode and v1 / v2 worlds have B = 0 and log `a`.

    codec = ActionCodec(cfg); packed = codec.encode(a, u); a, u = codec.decode(packed)
    step = make_step(cfg, backend="ref")         # (cfg, params, state, packed) -> (state, events), kernel StepFn
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..config import WorldConfig


class ActionCodec:
    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        self.A = int(cfg.n_agents)
        self.N = int(schema.n_actions(cfg))
        self.B = int(schema.utter_bandwidth(cfg))
        self.S = int(cfg.n_symbols)
        self.base = self.S + 1
        self.size = self.N * self.base ** self.B
        if self.size >= 2 ** 31:
            raise ValueError(f"packed action range {self.size} does not fit int32")
        self.weights = (self.base ** np.arange(self.B, dtype=np.int64)).astype(np.int64)

    def encode(self, actions, utter=None) -> np.ndarray:
        a = np.asarray(actions, np.int64).reshape(self.A)
        if (a < 0).any() or (a >= self.N).any():
            raise ValueError(f"action ids must be in [0, {self.N})")
        if self.B == 0:
            if utter is not None and np.size(utter):
                raise ValueError("this world has no parallel utterance channel")
            return a.astype(np.int32)
        u = np.zeros((self.A, self.B), np.int64) if utter is None else np.asarray(utter, np.int64)
        if u.shape != (self.A, self.B):
            raise ValueError(f"utter must be int[{self.A}, {self.B}], got {u.shape}")
        if (u < 0).any() or (u > self.S).any():
            raise ValueError(f"symbols must be in [0, {self.S}]")
        return (a + self.N * (u @ self.weights)).astype(np.int32)

    def decode(self, packed):
        p = np.asarray(packed, np.int64)
        if (p < 0).any() or (p >= self.size).any():
            raise ValueError(f"packed actions must be in [0, {self.size})")
        a = (p % self.N).astype(np.int32)
        if self.B == 0:
            return a, None
        code = p // self.N
        u = np.stack([(code // int(w)) % self.base for w in self.weights], axis=-1).astype(np.int32)
        return a, u


def make_step(cfg: WorldConfig, backend: str = "ref"):
    """A kernel StepFn (cfg, params, state, packed[A]) -> (state, events) over the reference or the bit-identical
    batched backend. Pure; the store's replay calls it with the recorded packed actions."""
    codec = ActionCodec(cfg)
    if backend == "ref":
        from .. import ref

        def step(cfg_, params, state, packed):
            a, u = codec.decode(packed)
            return ref.step(cfg_, params, state, a, u) if u is not None else ref.step(cfg_, params, state, a)
        return step
    if backend == "jaxb":
        from .. import jaxb
        cache: dict = {}

        import jax
        from ..jaxb.layout import state_to_numpy_checked

        def step(cfg_, params, state, packed):
            a, u = codec.decode(packed)
            key = (id(params), cfg_)
            if cache.get("key") != key:
                cache.update(key=key, jp=jaxb.params_to_jax(cfg_, params))
            # schema-checked numpy in, one jitted call, one device_get out (no per-field eager dispatch)
            s, e = jax.device_get(jaxb.step(cfg_, cache["jp"], state_to_numpy_checked(cfg_, state), a, u))
            R = int(np.shape(params["rx_reactants"])[0])
            for k in ("rx_cell_count", "rx_agent_count"):        # padded reactions never fire: canonical R
                if k in e and e[k].shape[-1] > R and not e[k][..., R:].any():
                    e[k] = e[k][..., :R]
            return {k: np.asarray(v) for k, v in s.items()}, e
        return step
    raise ValueError(f"unknown backend {backend!r}")


__all__ = ["ActionCodec", "make_step"]
