"""Action space and communication bandwidth of a world configuration (contract v5 section 3; docs/ACTION_SPACES.md).

    space = action_space(cfg)              # ActionSpace resolved from the WorldConfig (never a hard-coded count)
    space.n_physical, space.names[a], space.kinds[a] == (type, argument)
    space.communication_bandwidth          # symbols per tick in the v5 `communication_symbols` field (0 = ABSENT)
    space.validate(action)                 # InvalidAction unless every id / symbol is valid for this configuration
    action = space.sample(key, lead_shape) # uniform over the valid physical ids (and symbols 0..S when present)

Everything is read from `crucible6.schema` (the single source of action ids for v1 - v4 worlds): physical ids are
0 .. schema.n_actions(cfg) - 1 and `schema.decode_action` names them; the parallel utterance channel of v3 worlds has
`schema.utter_bandwidth(cfg)` symbol positions over 0 .. cfg.n_symbols (0 = silent). In v1 / v2 worlds and in v3
emit mode the channel is the EMIT(s) physical action (action-exclusive), so `communication_symbols` is ABSENT there.

An object that is not a WorldConfig (a FunctionalEnv or toy task exposing `n_actions`, as learn.base.spec_of
accepts) resolves to an action space of `n_actions` unnamed ids and no communication field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from .. import schema
from ..config import WorldConfig

# capability classes of docs/ACTION_SPACES.md (Part II: finite, parameterized, compositional, dynamically created)
FINITE, PARAMETERIZED, COMPOSITIONAL, DYNAMIC = "finite", "parameterized", "compositional", "dynamically_created"

# per action type: (capability class, parameter name, contract section)
ACTION_TYPE_INFO = {
    "WAIT": (FINITE, None, "v1 3.1"), "MOVE": (FINITE, None, "v1 3.1"), "TURN_L": (FINITE, None, "v1 3.1"),
    "TURN_R": (FINITE, None, "v1 3.1"), "GRASP": (PARAMETERIZED, "species k", "v1 3.1"),
    "RELEASE": (PARAMETERIZED, "species k", "v1 3.1"), "REACT": (FINITE, None, "v1 3.1"),
    "APPLY_HEAT": (FINITE, None, "v1 3.1"), "EMIT": (PARAMETERIZED, "symbol s", "v1 3.1"),
    "ATTACH": (PARAMETERIZED, "rel (0 left, 1 ahead, 2 right of the front cell)", "v2 3.5.1"),
    "DETACH": (PARAMETERIZED, "rel (0 left, 1 ahead, 2 right of the front cell)", "v2 3.5.2"),
    "PUSH": (FINITE, None, "v2 3.5.3"), "ACTIVATE": (FINITE, None, "v2 3.5.4"),
    "MARK": (PARAMETERIZED, "mark v (0 = erase)", "v2 3.5.5"), "EXEC": (COMPOSITIONAL, None, "v2 7"),
    "TRANSFER_M": (PARAMETERIZED, "species k", "v3 3.7"), "TRANSFER_E": (FINITE, None, "v3 3.7"),
    "MEASURE": (PARAMETERIZED, "quantity q", "v4 3.4"), "INSCRIBE": (COMPOSITIONAL, None, "v4 3.5"),
    "READ": (FINITE, None, "v4 3.5"), "VERIFY": (FINITE, None, "v4 5.8"),
}


class InvalidAction(ValueError):
    """An action id or communication symbol outside what the configuration defines."""


class Action(NamedTuple):
    """v5 action (contract v5 section 3), batched over any leading actor axes.

    physical_action_id    int32[...]: one id in 0 .. n_physical - 1.
    communication_symbols int32[..., Bw] over 0 .. n_symbols (0 = silent), or None (ABSENT) when Bw == 0."""
    physical_action_id: Any
    communication_symbols: Any = None


@dataclass(frozen=True)
class ActionSpace:
    n_physical: int
    names: tuple                       # display name per physical id, e.g. "GRASP(2)"
    kinds: tuple                       # (action type, argument) per physical id; () for non-world specs
    communication_bandwidth: int       # Bw: symbol positions per tick of `communication_symbols` (0 = ABSENT)
    n_symbols: int                     # S: symbols 1..S (0 = silent); also the EMIT(s) alphabet
    channel: str                       # "none" | "emit" (EMIT(s) physical ids) | "parallel" (communication_symbols)
    schema_version: int | None
    action_costs: tuple = ()           # declared energy cost per id (schema.action_cost_table), world configs only

    # ------------------------------------------------------------------ ids
    def valid_ids(self) -> np.ndarray:
        return np.arange(self.n_physical, dtype=np.int32)

    def ids_of(self, action_type: str) -> list[int]:
        return [a for a, (t, _) in enumerate(self.kinds) if t == action_type]

    def emit_ids(self) -> list[int]:
        return self.ids_of("EMIT")

    # ------------------------------------------------------------------ validation
    def is_valid_physical(self, ids) -> np.ndarray:
        a = np.asarray(ids)
        if not np.issubdtype(a.dtype, np.integer):
            return np.zeros(a.shape, bool)
        return (a >= 0) & (a < self.n_physical)

    def validate(self, action: Action) -> None:
        """Raise InvalidAction unless every physical id is in [0, n_physical) and the communication field matches the
        configuration (ABSENT when Bw == 0; int symbols in [0, n_symbols] with trailing axis Bw otherwise)."""
        a = np.asarray(action.physical_action_id)
        if not np.issubdtype(a.dtype, np.integer):
            raise InvalidAction(f"physical_action_id must be integer, got {a.dtype}")
        bad = ~self.is_valid_physical(a)
        if bad.any():
            raise InvalidAction(f"physical_action_id outside [0, {self.n_physical}): {np.unique(a[bad])[:8].tolist()}")
        sym = action.communication_symbols
        if self.communication_bandwidth == 0:
            if sym is not None and np.size(sym):
                raise InvalidAction("communication_symbols is ABSENT in this configuration (bandwidth 0); "
                                    "symbols are sent with the EMIT(s) physical actions" if self.channel == "emit"
                                    else "communication_symbols is ABSENT in this configuration")
            return
        if sym is None:
            raise InvalidAction(f"communication_symbols required: int32[..., {self.communication_bandwidth}]")
        s = np.asarray(sym)
        if not np.issubdtype(s.dtype, np.integer):
            raise InvalidAction(f"communication_symbols must be integer, got {s.dtype}")
        if s.shape != a.shape + (self.communication_bandwidth,):
            raise InvalidAction(f"communication_symbols shape {s.shape} != {a.shape + (self.communication_bandwidth,)}")
        if (s < 0).any() or (s > self.n_symbols).any():
            raise InvalidAction(f"communication symbols must be in [0, {self.n_symbols}] (0 = silent)")

    # ------------------------------------------------------------------ sampling
    def sample(self, key, lead_shape=()) -> Action:
        """Uniform over the valid physical ids (and, when Bw > 0, each symbol position uniform over 0..S)."""
        import jax
        import jax.numpy as jnp
        lead = tuple(int(x) for x in lead_shape)
        k1, k2 = jax.random.split(key)
        a = jax.random.randint(k1, lead, 0, self.n_physical, dtype=jnp.int32)
        if self.communication_bandwidth == 0:
            return Action(a, None)
        s = jax.random.randint(k2, lead + (self.communication_bandwidth,), 0, self.n_symbols + 1, dtype=jnp.int32)
        return Action(a, s)

    def to_dict(self) -> dict:
        return {"n_physical": self.n_physical, "names": list(self.names), "channel": self.channel,
                "communication_bandwidth": self.communication_bandwidth, "n_symbols": self.n_symbols,
                "schema_version": self.schema_version, "action_costs": list(self.action_costs)}


def _name(kind: tuple) -> str:
    t, arg = kind
    return t if ACTION_TYPE_INFO[t][1] is None else f"{t}({arg})"


def channel_of(cfg: WorldConfig) -> str:
    m3 = getattr(cfg, "m3", None)
    if m3 is not None and m3.channel == "parallel":
        return "parallel"
    return "emit" if cfg.n_symbols > 0 else "none"


def action_space(cfg) -> ActionSpace:
    """The action space of a WorldConfig (from crucible6.schema), or of any object exposing `n_actions`."""
    if isinstance(cfg, WorldConfig):
        kinds = tuple(schema.action_factors(cfg))
        return ActionSpace(n_physical=schema.n_actions(cfg), names=tuple(_name(k) for k in kinds), kinds=kinds,
                           communication_bandwidth=schema.utter_bandwidth(cfg), n_symbols=int(cfg.n_symbols),
                           channel=channel_of(cfg), schema_version=int(cfg.schema_version),
                           action_costs=tuple(schema.action_cost_table(cfg)))
    n = int(cfg.n_actions)
    bw = int(getattr(cfg, "utter_bandwidth", 0) or 0)
    return ActionSpace(n_physical=n, names=tuple(f"a{i}" for i in range(n)), kinds=(), communication_bandwidth=bw,
                       n_symbols=int(getattr(cfg, "n_symbols", 0) or 0), channel="parallel" if bw else "none",
                       schema_version=None)


def symbol_bandwidth(cfg) -> dict:
    """Symbols an agent can send and sense per tick (contract v3 3.5 / 4.2, M15)."""
    if not isinstance(cfg, WorldConfig):
        bw = int(getattr(cfg, "utter_bandwidth", 0) or 0)
        return {"channel": "parallel" if bw else "none", "send_per_tick": bw, "n_symbols": 0, "observed_positions": 0}
    ch = channel_of(cfg)
    send = schema.utter_bandwidth(cfg) if ch == "parallel" else (1 if ch == "emit" else 0)
    return {"channel": ch, "send_per_tick": send, "n_symbols": int(cfg.n_symbols),
            "observed_positions": schema.obs_bandwidth(cfg) if getattr(cfg, "m3", None) is not None else
            (1 if cfg.n_symbols else 0),
            "send_via": "communication_symbols" if ch == "parallel" else ("EMIT(s) physical ids" if ch == "emit"
                                                                         else None)}


def capability_table(cfg: WorldConfig) -> list[dict]:
    """One row per action type present in the configuration: id range, parameter range, cost, capability class."""
    space = action_space(cfg)
    rows: dict[str, dict] = {}
    for a, (t, arg) in enumerate(space.kinds):
        r = rows.setdefault(t, {"type": t, "ids": [], "args": [], "costs": set(),
                                "class": ACTION_TYPE_INFO[t][0], "parameter": ACTION_TYPE_INFO[t][1],
                                "contract": ACTION_TYPE_INFO[t][2]})
        r["ids"].append(a)
        r["args"].append(arg)
        r["costs"].add(space.action_costs[a])
    out = []
    for r in rows.values():
        ids = r.pop("ids")
        args = r.pop("args")
        out.append(dict(r, id_first=ids[0], id_last=ids[-1], count=len(ids),
                        arg_range=None if r["parameter"] is None else [min(args), max(args)],
                        costs=sorted(r["costs"])))
    return out
