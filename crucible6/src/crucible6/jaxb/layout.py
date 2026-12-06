"""Params/state layout of the batched backend and numpy <-> JAX conversion (INTERFACE_CONTRACTS 3, schema v1).

State: identical field names, dtypes and shapes as `schema.state_fields(cfg)` (v2 worlds: + cell_bond, cell_excite,
cell_mark, see m2spec); batched trees add one leading world
axis to every field.

Params: the `schema.param_fields` fields, with the variable-length tables padded to cfg-derived maxima so that
every world of a config has the same array shapes (and batches of worlds with different chemistries vmap):

* reactions (`rx_*`, leading axis R) are padded to `R_max = cfg.chemistry.n_reactions` with INERT entries
  (reactants = products = 0, activation = INT32_MAX, catalyst = -1, delta_e = 0) and a mask `rx_valid` (int32[R_max],
  1 for the generated reactions, which form a prefix, 0 for padding). Padded entries never fire (the mask is
  checked) and, by their values, would change nothing if they did.
* sources (`src_*`, leading axis S) are padded to `S_max = cfg.n_sources` with (species 0, y 0, x 0, period 1,
  phase 0) and a mask `src_valid` (int32[S_max]); padded sources never emit (the mask is checked).

`to_numpy` strips the padding again (using the masks), so `to_numpy(cfg, to_jax(cfg, p))` equals `p` field for field.
"""
from __future__ import annotations

import numpy as np

from ..config import WorldConfig
from . import m2spec

INT32_MAX = np.iinfo(np.int32).max

RX_FIELDS = ("rx_reactants", "rx_products", "rx_activation", "rx_catalyst", "rx_delta_e", "rx_ex_drop")
SRC_FIELDS = ("src_species", "src_y", "src_x", "src_period", "src_phase")
EXTRA_PARAM_FIELDS = ("rx_valid", "src_valid")
RX_PAD_VALUE = {"rx_reactants": 0, "rx_products": 0, "rx_activation": INT32_MAX, "rx_catalyst": -1,
                "rx_delta_e": 0, "rx_ex_drop": 0}
SRC_PAD_VALUE = {"src_species": 0, "src_y": 0, "src_x": 0, "src_period": 1, "src_phase": 0}
EVENT_RX_FIELDS = ("rx_cell_count", "rx_agent_count")


def r_max(cfg: WorldConfig) -> int:
    return int(cfg.chemistry.n_reactions)


def s_max(cfg: WorldConfig) -> int:
    return int(cfg.n_sources)


def _jnp():
    import jax.numpy as jnp
    return jnp


def _check(name, a, dtype, shape):
    if a.dtype != np.dtype(dtype) or tuple(a.shape) != tuple(shape):
        raise ValueError(f"field {name}: expected {dtype}{tuple(shape)}, got {a.dtype}{tuple(a.shape)}")


# ---------------------------------------------------------------- params
def pad_params(cfg: WorldConfig, params: dict, rmax: int | None = None, smax: int | None = None) -> dict:
    """numpy params (schema order, unpadded) -> numpy params padded to (rmax, smax) plus rx_valid/src_valid."""
    rmax = r_max(cfg) if rmax is None else int(rmax)
    smax = s_max(cfg) if smax is None else int(smax)
    R = int(np.asarray(params["rx_reactants"]).shape[0])
    S = int(np.asarray(params["src_species"]).shape[0])
    code = params.get(m2spec.COND_PARAM)
    law = None
    if code is not None:
        try:
            from .. import law                       # workstream D2 (contract amendment v2.1)
        except ImportError:
            if np.any(np.asarray(code) != 0):
                raise NotImplementedError("params carry L15 condition programs (rx_cond) but crucible6.law is not "
                                          "available; refusing to ignore them silently")
    if R > rmax or S > smax:
        raise ValueError(f"params have R={R}, S={S}; layout maxima are R_max={rmax}, S_max={smax}")
    out = {}
    for name, dt, shape in m2spec.param_fields(cfg, R, S):
        a = np.asarray(params[name])
        _check(name, a, dt, shape)
        if name in RX_FIELDS:
            pad = np.full((rmax - R,) + a.shape[1:], RX_PAD_VALUE[name], dtype=a.dtype)
            a = np.concatenate([a, pad], axis=0)
        elif name in SRC_FIELDS:
            pad = np.full((smax - S,) + a.shape[1:], SRC_PAD_VALUE[name], dtype=a.dtype)
            a = np.concatenate([a, pad], axis=0)
        out[name] = np.asarray(a, order="C")
    if code is not None and law is not None:          # L15 programs: padded with all-NOP rows (always true)
        code = np.asarray(code, np.int32)
        out[m2spec.COND_PARAM] = np.concatenate([code, np.asarray(law.empty(rmax - R, code.shape[1]), np.int32)])
    out["rx_valid"] = (np.arange(rmax) < R).astype(np.int32)
    out["src_valid"] = (np.arange(smax) < S).astype(np.int32)
    return out


def unpad_params(cfg: WorldConfig, padded: dict) -> dict:
    """Inverse of pad_params for ONE world (numpy in, numpy out, schema order, no masks)."""
    rv = np.asarray(padded["rx_valid"])
    sv = np.asarray(padded["src_valid"])
    R, S = int(rv.sum()), int(sv.sum())
    if not (rv[:R].all() and sv[:S].all()):
        raise ValueError("rx_valid/src_valid must mark a prefix")
    out = {}
    if m2spec.COND_PARAM in padded:
        out_cond = np.asarray(padded[m2spec.COND_PARAM])[:R]
    for name, dt, shape in m2spec.param_fields(cfg, R, S):
        a = np.asarray(padded[name])
        if name in RX_FIELDS:
            a = a[:R]
        elif name in SRC_FIELDS:
            a = a[:S]
        a = np.asarray(a.astype(dt, copy=False), order="C")
        _check(name, a, dt, shape)
        out[name] = a
    if m2spec.COND_PARAM in padded:
        out[m2spec.COND_PARAM] = np.asarray(out_cond, np.int32)
    return out


def params_to_jax(cfg: WorldConfig, params: dict, rmax: int | None = None, smax: int | None = None) -> dict:
    jnp = _jnp()
    return {k: jnp.asarray(v) for k, v in pad_params(cfg, params, rmax, smax).items()}


# ---------------------------------------------------------------- state
def state_to_numpy_checked(cfg: WorldConfig, state: dict) -> dict:
    out = {}
    for name, dt, shape in m2spec.state_fields(cfg):
        a = np.asarray(np.asarray(state[name]), order="C")
        _check(name, a, dt, shape)
        out[name] = a
    return out


def state_to_jax(cfg: WorldConfig, state: dict) -> dict:
    jnp = _jnp()
    return {k: jnp.asarray(v) for k, v in state_to_numpy_checked(cfg, state).items()}


# ---------------------------------------------------------------- generic helpers
def is_params(tree: dict) -> bool:
    return "species_comp" in tree


def is_state(tree: dict) -> bool:
    return "cell_heat" in tree


def is_events(tree: dict) -> bool:
    return "rx_cell_count" in tree


def to_jax(cfg: WorldConfig, tree: dict, rmax: int | None = None, smax: int | None = None) -> dict:
    """ONE world's numpy params or state -> the jaxb layout (params padded + masks; state unchanged)."""
    if is_params(tree):
        if "rx_valid" in tree:      # already padded: just move to device
            jnp = _jnp()
            return {k: jnp.asarray(v) for k, v in tree.items()}
        return params_to_jax(cfg, tree, rmax, smax)
    if is_state(tree):
        return state_to_jax(cfg, tree)
    raise ValueError("to_jax: tree is neither params nor state")


def batch_size(tree: dict) -> int | None:
    """Leading world-axis length of a jaxb tree, or None for an unbatched tree."""
    if is_params(tree):
        nd = np.ndim(tree["seed"])
    elif is_state(tree):
        nd = np.ndim(tree["tick"])
    elif is_events(tree):
        nd = np.ndim(tree["energy_in"])
        return None if nd == 0 else int(np.shape(tree["energy_in"])[0])
    else:
        raise ValueError("unknown tree")
    if nd == 0:
        return None
    key = "seed" if is_params(tree) else "tick"
    return int(np.shape(tree[key])[0])


def to_numpy(cfg: WorldConfig, tree: dict, n_reactions=None):
    """jaxb tree -> numpy. Params are unpadded (schema order, masks dropped). Unbatched trees give a dict, batched
    trees (leading world axis) give a list of per-world dicts. Events keep the R_max padding unless `n_reactions`
    (int, or a per-world sequence) is given, in which case rx_* counts are truncated to it."""
    np_tree = {k: np.asarray(v) for k, v in tree.items()}
    B = batch_size(np_tree)
    worlds = [np_tree] if B is None else [{k: v[b] for k, v in np_tree.items()} for b in range(B)]
    out = []
    for b, w in enumerate(worlds):
        if is_params(w):
            out.append(unpad_params(cfg, w))
        elif is_state(w):
            out.append({name: np.asarray(w[name], order="C") for name, _, _ in m2spec.state_fields(cfg)})
        else:
            ev = dict(w)
            if n_reactions is not None:
                R = int(n_reactions if np.ndim(n_reactions) == 0 else n_reactions[b])
                for f in EVENT_RX_FIELDS:
                    ev[f] = ev[f][:R]
            out.append(ev)
    return out[0] if B is None else out


def stack(trees: list) -> dict:
    """List of same-layout jaxb trees -> one tree with a leading world axis."""
    jnp = _jnp()
    return {k: jnp.stack([jnp.asarray(t[k]) for t in trees]) for k in trees[0]}


def unstack(tree: dict) -> list:
    B = int(np.shape(next(iter(tree.values())))[0])
    return [{k: v[b] for k, v in tree.items()} for b in range(B)]


def broadcast(tree: dict, n_worlds: int) -> dict:
    """Repeat one world's tree along a new leading axis (e.g. shared params for a batch)."""
    jnp = _jnp()
    return {k: jnp.broadcast_to(jnp.asarray(v), (n_worlds,) + np.shape(v)) for k, v in tree.items()}
