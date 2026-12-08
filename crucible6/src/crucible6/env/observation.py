"""v5 observation fields over the env.observe layout (docs/INTERFACE_CONTRACTS_v5.md section 2).

    layout = ObservationLayout(cfg)                 # field -> channel / entry indices, shapes from the WorldConfig
    o5 = layout.split(obs)                          # obs = env.observe output {"grid": [..., V, V, C], "vec": [..., D]}
    obs == layout.merge(o5)                         # exact inverse (gathers only), bit for bit
    o5 = observe_v5(xp, cfg, params, state, ...)    # WORLD SIDE convenience: env.observe on public params + split

The v5 observation is a lossless RE-LABELLING of what env.observe already computes, never new data: every grid
channel (schema.obs_grid_channels) and every vec entry (schema.obs_vec_fields) belongs to exactly one of the seven
fields, by channel name (FIELD_RULES below; an unclassified name is an error, so a layout change forces a contract
change). A field with no channel and no entry in a configuration is ABSENT: `None` in the Observation, with the reason
in `layout.absent`. Mixed fields carry a spatial part `grid` [..., V, V, c] and a non-spatial part `vec` [..., d];
either part may be None.

The packed form {"grid", "vec"} is the canonical wire format of the v5 observation (it is what jitted rollouts and
learn.base learners consume); `split` / `merge` convert between the two without arithmetic. Nothing here reads world
state, params, seeds or evaluator information: `split` / `merge` see only the packed observation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from .. import schema
from ..config import WorldConfig

FIELDS = ("sensory_grid", "internal_state", "previous_action", "previous_action_success", "received_symbols",
          "instrument_readings", "visible_artifact_state")

# (regex over channel names, field). Order of rules does not matter: the patterns are disjoint (checked in tests).
GRID_RULES = (
    (r"terrain_\d+|matter_\d+|heat|blocked|agent|out_of_bounds", "sensory_grid"),           # v1 5
    (r"excited|refractory", "sensory_grid"),                                                  # v2 5
    (r"unseen", "sensory_grid"),                                                              # v3 4.2
    (r"signal_\d+", "received_symbols"),                                                      # v1 5 / v3 4.2
    (r"msg_\d+_\d+", "received_symbols"),                                                     # v3 4.2 (parallel)
    (r"bond_fwd|bond_right|mark_\d+", "visible_artifact_state"),                              # v2 5, v2 6.1
    (r"record", "visible_artifact_state"),                                                    # v4 3.6, 3.8
    (r"assay", "instrument_readings"),                                                        # v3 4.3
)
VEC_RULES = (
    (r"energy|denergy|heat_here|carry_total|carry_\d+", "internal_state"),                    # v1 5
    (r"compass_\d+|recv_energy|recv_units|profile_\d+", "internal_state"),                    # v3 4.2
    (r"last_action_\d+", "previous_action"),                                                  # v1 5
    (r"own_utter_\d+_\d+", "previous_action"),                                                # v3 4.2
    (r"last_ok", "previous_action_success"),                                                  # v1 5
    (r"heard_(ahead|right|behind|left)_\d+_\d+", "received_symbols"),                         # v3 4.2 (hear_far)
    (r"reading_q_\d+|reading_neg|reading_bit_\d+", "instrument_readings"),                   # v4 3.6
    (r"read_\d+_\d+", "visible_artifact_state"),                                              # v4 3.6 (record read)
)


class FieldValue(NamedTuple):
    grid: Any = None      # [..., V, V, c] or None
    vec: Any = None       # [..., d] or None


class Observation(NamedTuple):
    """v5 observation (contract v5 2). Every field is a FieldValue or None (ABSENT in this configuration)."""
    sensory_grid: Any = None
    internal_state: Any = None
    previous_action: Any = None
    previous_action_success: Any = None
    received_symbols: Any = None
    instrument_readings: Any = None
    visible_artifact_state: Any = None


class LayoutError(ValueError):
    pass


def _classify(name: str, rules) -> str:
    hits = [f for pat, f in rules if re.fullmatch(pat, name)]
    if len(hits) != 1:
        raise LayoutError(f"observation channel {name!r} matches {len(hits)} v5 field rules (need exactly 1): "
                          "a layout change needs a contract v5 amendment")
    return hits[0]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    grid_index: tuple          # indices into the packed grid channel axis
    vec_index: tuple           # indices into the packed vec axis
    grid_names: tuple
    vec_names: tuple
    grid_shape: tuple | None   # (V, V, c) or None
    vec_shape: tuple | None    # (d,) or None

    @property
    def present(self) -> bool:
        return bool(self.grid_index or self.vec_index)


def _absent_reason(cfg, field: str) -> str:
    """Why a field has no channel in this configuration (only called for absent fields)."""
    if not isinstance(cfg, WorldConfig):
        return "not a WorldConfig: only the packed grid / vec of the object's obs_shapes"
    if field == "instrument_readings":
        return "no instrument in this configuration (assay channel: v3 worlds, cfg.m3; MEASURE readings: v4, cfg.m4)"
    if field == "visible_artifact_state":
        return "no artifact channels (bonds and marks: v2 worlds, cfg.m2; records: v4, cfg.m4)"
    if field == "received_symbols":
        return "no communication channel (cfg.n_symbols == 0 and no v3 message channel)"
    return "no channel in this configuration's layout"


# (field, channel name pattern, condition(cfg) -> reason or None): channels that exist in the layout but are 0 by
# construction in this configuration (they are mapped, never removed; reported in describe())
def _constant_zero(cfg: WorldConfig) -> dict:
    out = {}
    m3 = getattr(cfg, "m3", None)
    if m3 is not None:
        if m3.channel == "parallel":
            for s in range(cfg.n_symbols):
                out[f"signal_{s}"] = "v3 parallel mode: speech arrives in msg_b_s; signal_s is 0 (v3 4.2)"
        if not any(bool(p.assay) for p in m3.profiles):
            out["assay"] = "no sensor profile has the assay sensor (v3 4.3)"
        if not any(bool(p.compass) for p in m3.profiles):
            for d in range(4):
                out[f"compass_{d}"] = "no sensor profile has the compass sensor (v3 4.1)"
    return out


class ObservationLayout:
    """The v5 field map of one configuration (a WorldConfig; or any object with `obs_shapes`, whose whole grid is
    sensory_grid and whole vec is internal_state, e.g. the toy tasks of learn.toy)."""

    def __init__(self, cfg):
        self.cfg = cfg
        if isinstance(cfg, WorldConfig):
            self.grid_names = tuple(schema.obs_grid_channels(cfg))
            self.vec_names = tuple(schema.obs_vec_fields(cfg))
            shapes = schema.obs_shapes(cfg)
            g_field = [_classify(n, GRID_RULES) for n in self.grid_names]
            v_field = [_classify(n, VEC_RULES) for n in self.vec_names]
            self.constant_zero = _constant_zero(cfg)
        else:
            shapes = {k: tuple(v) for k, v in cfg.obs_shapes.items()}
            self.grid_names = tuple(f"grid_{i}" for i in range(shapes["grid"][-1]))
            self.vec_names = tuple(f"vec_{i}" for i in range(shapes["vec"][-1]))
            g_field = ["sensory_grid"] * len(self.grid_names)
            v_field = ["internal_state"] * len(self.vec_names)
            self.constant_zero = {}
        self.obs_shapes = {"grid": tuple(shapes["grid"]), "vec": tuple(shapes["vec"])}
        V = self.obs_shapes["grid"][0]
        specs = {}
        for f in FIELDS:
            gi = tuple(i for i, x in enumerate(g_field) if x == f)
            vi = tuple(i for i, x in enumerate(v_field) if x == f)
            specs[f] = FieldSpec(f, gi, vi, tuple(self.grid_names[i] for i in gi), tuple(self.vec_names[i] for i in vi),
                                 (V, V, len(gi)) if gi else None, (len(vi),) if vi else None)
        self.fields = specs
        self.absent = {f: _absent_reason(cfg, f) for f, s in specs.items() if not s.present}
        g_order = [i for f in FIELDS for i in specs[f].grid_index]
        v_order = [i for f in FIELDS for i in specs[f].vec_index]
        if sorted(g_order) != list(range(len(self.grid_names))) or sorted(v_order) != list(range(len(self.vec_names))):
            raise LayoutError("v5 fields must partition the packed observation")         # cannot happen; guard
        self._g_inv = np.argsort(np.asarray(g_order, np.int64)).astype(np.int32)        # field order -> canonical
        self._v_inv = np.argsort(np.asarray(v_order, np.int64)).astype(np.int32)

    # ------------------------------------------------------------------ packed form
    def check_packed(self, obs) -> None:
        """The packed observation is exactly {"grid", "vec"} with this layout's trailing shapes."""
        if not isinstance(obs, dict) or set(obs) != {"grid", "vec"}:
            raise LayoutError(f"a packed v5 observation has exactly the keys grid, vec; got "
                              f"{sorted(obs) if isinstance(obs, dict) else type(obs).__name__}")
        for k in ("grid", "vec"):
            tail = tuple(np.shape(obs[k])[np.ndim(obs[k]) - len(self.obs_shapes[k]):])
            if tail != self.obs_shapes[k]:
                raise LayoutError(f"obs[{k!r}] trailing shape {tail} != {self.obs_shapes[k]}")

    @staticmethod
    def _xp(x):
        if isinstance(x, np.ndarray) or np.isscalar(x):
            return np
        import jax.numpy as jnp
        return jnp

    def split(self, obs) -> Observation:
        """Packed {"grid", "vec"} (any leading axes) -> Observation. Gathers only (numpy or jax arrays, jittable)."""
        self.check_packed(obs)
        g, v = obs["grid"], obs["vec"]
        xp = self._xp(g)
        out = {}
        for f, s in self.fields.items():
            if not s.present:
                out[f] = None
                continue
            out[f] = FieldValue(xp.take(g, np.asarray(s.grid_index, np.int32), axis=-1) if s.grid_index else None,
                                xp.take(v, np.asarray(s.vec_index, np.int32), axis=-1) if s.vec_index else None)
        return Observation(**out)

    def merge(self, o: Observation) -> dict:
        """Observation -> packed {"grid", "vec"} in the canonical env.observe order (exact inverse of split)."""
        gparts, vparts = [], []
        for f, s in self.fields.items():
            val = getattr(o, f)
            if not s.present:
                if val is not None:
                    raise LayoutError(f"field {f} is ABSENT in this configuration ({self.absent[f]}) but was given")
                continue
            if val is None:
                raise LayoutError(f"field {f} is present in this configuration but missing")
            if bool(s.grid_index) != (val.grid is not None) or bool(s.vec_index) != (val.vec is not None):
                raise LayoutError(f"field {f}: parts do not match the layout")
            if val.grid is not None:
                gparts.append(val.grid)
            if val.vec is not None:
                vparts.append(val.vec)
        ref = (gparts or vparts)[0]
        xp = self._xp(ref)
        g = xp.take(xp.concatenate(gparts, axis=-1), self._g_inv, axis=-1)
        v = xp.take(xp.concatenate(vparts, axis=-1), self._v_inv, axis=-1)
        return {"grid": g, "vec": v}

    # ------------------------------------------------------------------ description
    def describe(self) -> dict:
        """Field -> channel / entry names and shapes (the table of contract v5 section 2 for this configuration)."""
        out = {}
        for f, s in self.fields.items():
            if not s.present:
                out[f] = {"status": "ABSENT", "reason": self.absent[f]}
                continue
            out[f] = {"status": "PRESENT", "grid_channels": list(s.grid_names), "grid_index": list(s.grid_index),
                      "grid_shape": list(s.grid_shape) if s.grid_shape else None, "vec_entries": list(s.vec_names),
                      "vec_index": list(s.vec_index), "vec_shape": list(s.vec_shape) if s.vec_shape else None,
                      "constant_zero": {n: r for n, r in self.constant_zero.items()
                                        if n in s.grid_names or n in s.vec_names}}
        return out


def observe_v5(xp, cfg: WorldConfig, params: dict, state: dict, sensing=None) -> Observation:
    """WORLD-SIDE helper (needs the full params for the physical solidity map, as VecEnv does): the v5 observation of
    every agent slot of one world = split(env.observe(xp, cfg, public_params(params), state, solid=cell_solid(...))).
    v3 worlds need `sensing` (env.public.sensing_v3 / sensing_v3_jax). The learner never receives params."""
    from .observe import observe
    from .public import cell_solid, public_params
    obs = observe(xp, cfg, public_params(params), state, solid=cell_solid(xp, cfg, params, state), sensing=sensing)
    return ObservationLayout(cfg).split(obs)
