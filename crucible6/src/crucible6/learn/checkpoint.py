"""Atomic, resumable training checkpoints for the fused trainer (review finding R-K-4).

A checkpoint is the WHOLE training carry of `FusedTrainer` (learner params, optimiser state, learner extra state such
as RND statistics, update RNG, environment state of every world slot, last observations, episode-start flags,
recurrent state, rollout RNG), the per-update curve so far and the number of completed updates. Resuming from it
continues the exact computation: a run killed after any checkpoint and resumed produces bit-identical parameters and
curve rows to an uninterrupted run (tests/test_learn_checkpoint.py).

Files: <dir>/ckpt-<updates:08d>.msgpack (+ .sha256). Written to a temporary file, fsynced, then renamed (atomic on
POSIX); the newest file whose checksum verifies is loaded; the last `keep` checkpoints are kept. The constant world
pool inside the environment state (keys `pool_p`, `pool_s`) is not stored: it is re-attached from the freshly built
carry on load, and its sha256 must match the one recorded at save time.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import jax
import numpy as np
from flax import serialization

POOL_KEYS = ("pool_p", "pool_s")


def _strip_pool(carry):
    env_state = carry[_env_index(carry)]
    if isinstance(env_state, dict) and "pool_p" in env_state:
        env_state = {k: v for k, v in env_state.items() if k not in POOL_KEYS}
    out = list(carry)
    out[_env_index(carry)] = env_state
    return tuple(out)


def _env_index(carry) -> int:
    return 4                       # (params, opt_state, extra, urng, env_state, obs, first, hidden, key)


def pool_hash(carry) -> str:
    env_state = carry[_env_index(carry)]
    h = hashlib.sha256()
    if isinstance(env_state, dict) and "pool_p" in env_state:
        for k in POOL_KEYS:
            for name in sorted(env_state[k]):
                h.update(name.encode())
                h.update(np.ascontiguousarray(np.asarray(env_state[k][name])).tobytes())
    return h.hexdigest()


def save(ckpt_dir, carry, curve: list, n_updates: int, meta: dict | None = None, keep: int = 2,
         pool_sha: str | None = None) -> Path:
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    tree = jax.tree_util.tree_map(np.asarray, jax.device_get(_strip_pool(carry)))
    payload = {"carry": serialization.to_state_dict(tree), "n_updates": int(n_updates),
               "curve": json.dumps(curve), "meta": json.dumps(meta or {}, sort_keys=True),
               "pool_sha256": pool_sha or pool_hash(carry)}
    data = serialization.msgpack_serialize(payload)
    final = d / f"ckpt-{int(n_updates):08d}.msgpack"
    tmp = d / f".{final.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    (d / (final.name + ".sha256")).write_text(hashlib.sha256(data).hexdigest() + "\n")
    for old in sorted(d.glob("ckpt-*.msgpack"))[:-keep]:
        old.unlink(missing_ok=True)
        (d / (old.name + ".sha256")).unlink(missing_ok=True)
    return final


def latest(ckpt_dir):
    """Newest checkpoint file whose sha256 verifies, or None."""
    d = Path(ckpt_dir)
    if not d.exists():
        return None
    for f in sorted(d.glob("ckpt-*.msgpack"), reverse=True):
        s = d / (f.name + ".sha256")
        if s.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == s.read_text().strip():
            return f
    return None


def load(ckpt_dir, template_carry):
    """(carry, curve, n_updates, meta) from the newest valid checkpoint, restored into `template_carry`'s structure
    (with the template's world pool re-attached); None if there is none."""
    f = latest(ckpt_dir)
    if f is None:
        return None
    payload = serialization.msgpack_restore(f.read_bytes())
    if payload["pool_sha256"] != pool_hash(template_carry):
        raise ValueError(f"{f}: the world pool differs from the one this checkpoint was trained on")
    stripped = _strip_pool(template_carry)
    tree = serialization.from_state_dict(jax.tree_util.tree_map(np.asarray, jax.device_get(stripped)),
                                         payload["carry"])
    tree = jax.tree_util.tree_map(lambda t, x: np.asarray(x, dtype=np.asarray(t).dtype), stripped, tree)
    out = list(tree)
    i = _env_index(template_carry)
    if isinstance(template_carry[i], dict) and "pool_p" in template_carry[i]:
        out[i] = dict(out[i], **{k: template_carry[i][k] for k in POOL_KEYS})
    return tuple(out), json.loads(payload["curve"]), int(payload["n_updates"]), json.loads(payload["meta"])
