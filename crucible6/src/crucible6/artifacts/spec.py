"""World facts the artifact system needs, extracted once from a world config (INTERFACE_CONTRACTS_v2 3.3, 6).

The artifact system is evaluator-side (ruling L4): it reads world states and events, never writes them, and nothing
it computes is observable by learners. It needs only a few static facts about the world:

* grid and population sizes (H, W, A) and the chemistry sizes (K species, NA atoms);
* the action-id layout of contract v2 3.3 (to attribute successful actions to artifacts, 6.3 step 6);
* ``bond_energy`` (per bond strength unit, a config constant) for the removal probe's explicit sink (6.4).

``ArtifactSpec.from_config`` accepts a ``crucible6.config.WorldConfig`` (v1 worlds have no v2 actions and no
bonds; v2 worlds carry ``cfg.m2``) or any object with the prototype's attribute names (``H``, ``W``, ``A``, ``K``,
``NA``, ``n_symbols``, ``n_marks``, ``bond_energy``), which keeps the code independent of the backend that produced
the states.
"""
from __future__ import annotations

from dataclasses import dataclass

DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))     # N, E, S, W (schema.DIRS)
REL_OFF = (3, 0, 1)                           # ATTACH/DETACH rel 0 left, 1 ahead, 2 right (contract v2 3.3)

# action kinds (contract v1.1 3.1 + v2 3.3); names only, the simulator has no artifact-specific action
WAIT, MOVE, TURN_L, TURN_R, GRASP, RELEASE, REACT, APPLY_HEAT, EMIT = (
    "WAIT", "MOVE", "TURN_L", "TURN_R", "GRASP", "RELEASE", "REACT", "APPLY_HEAT", "EMIT")
ATTACH, DETACH, PUSH, ACTIVATE, MARK, EXEC = "ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "EXEC"
MEASURE, INSCRIBE, READ, VERIFY = "MEASURE", "INSCRIBE", "READ", "VERIFY"     # contract v4 3.2

# 6.3 step 6 attribution (v4 3.8: INSCRIBE is `build`, READ is `use`)
BUILD_KINDS = frozenset({ATTACH, DETACH, RELEASE, GRASP, MARK, INSCRIBE})
USE_KINDS = frozenset({ACTIVATE, EXEC, PUSH, READ})


@dataclass(frozen=True)
class ArtifactSpec:
    H: int
    W: int
    A: int
    K: int
    NA: int
    n_symbols: int
    v2: bool                  # False for a v1 world (no v2 action ids, no bonds/marks)
    n_marks: int = 4
    bond_energy: int = 4
    bond_max: int = 4
    push_max_cells: int = 8
    factors: tuple = ()       # schema.action_factors(cfg) when available (v3/v4 ids); () = contract v2 arithmetic
    record_len: int = 0       # v4 L_rec (0: no records)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg) -> "ArtifactSpec":
        if hasattr(cfg, "height"):                       # crucible6.config.WorldConfig
            chem = cfg.chemistry
            m2 = getattr(cfg, "m2", None)
            base = dict(H=int(cfg.height), W=int(cfg.width), A=int(cfg.n_agents), K=int(chem.n_species),
                        NA=int(chem.n_atoms), n_symbols=int(cfg.n_symbols), v2=m2 is not None)
            if m2 is not None:
                base.update(n_marks=int(m2.n_marks), bond_energy=int(m2.bond_energy), bond_max=int(m2.bond_max),
                            push_max_cells=int(m2.push_max_cells))
            table = schema_action_factors(cfg)
            if table is not None and (getattr(cfg, "m3", None) is not None or getattr(cfg, "m4", None) is not None):
                base["factors"] = tuple((str(k), int(a)) for k, a in table)   # v3/v4 ids: the lead's schema decides
            if getattr(cfg, "m4", None) is not None:
                from .. import schema
                base["record_len"] = int(schema.record_len(cfg))
            return cls(**base)
        return cls(H=int(cfg.H), W=int(cfg.W), A=int(cfg.A), K=int(cfg.K), NA=int(cfg.NA),
                   n_symbols=int(cfg.n_symbols), v2=True, n_marks=int(cfg.n_marks), bond_energy=int(cfg.bond_energy),
                   bond_max=int(cfg.bond_max), push_max_cells=int(cfg.push_max_cells))

    # ------------------------------------------------------------------ action layout (contract v2 3.3)
    @property
    def v1_n_actions(self) -> int:
        return 6 + 2 * self.K + self.n_symbols

    @property
    def n_actions(self) -> int:
        if self.factors:
            return len(self.factors)
        return self.v1_n_actions + (10 + self.n_marks if self.v2 else 0)

    def a_grasp(self, k: int) -> int:
        return 4 + int(k)

    def a_release(self, k: int) -> int:
        return 4 + self.K + int(k)

    @property
    def a_react(self) -> int:
        return 4 + 2 * self.K

    @property
    def a_heat(self) -> int:
        return 5 + 2 * self.K

    def a_emit(self, s: int) -> int:
        return 6 + 2 * self.K + int(s)

    def _v2(self, off: int) -> int:
        if not self.v2:
            raise ValueError("v1 world: no v2 action ids")
        return self.v1_n_actions + off

    def a_attach(self, rel: int) -> int:
        return self._v2(int(rel))

    def a_detach(self, rel: int) -> int:
        return self._v2(3 + int(rel))

    @property
    def a_push(self) -> int:
        return self._v2(6)

    @property
    def a_activate(self) -> int:
        return self._v2(7)

    def a_mark(self, v: int) -> int:
        if not 0 <= int(v) <= self.n_marks:
            raise ValueError(f"mark value {v} outside [0, {self.n_marks}]")
        return self._v2(8 + int(v))

    @property
    def a_exec(self) -> int:
        return self._v2(9 + self.n_marks)

    def decode(self, a: int) -> tuple[str, int]:
        """(kind, argument) of action id ``a`` (contract v1.1 3.1 / v2 3.3)."""
        if self.factors:
            a = int(a)
            if not 0 <= a < len(self.factors):
                raise ValueError(f"action id {a} outside [0, {len(self.factors)})")
            return self.factors[a]
        a = int(a)
        K, S, b = self.K, self.n_symbols, self.v1_n_actions
        if a == 0:
            return WAIT, 0
        if a == 1:
            return MOVE, 0
        if a == 2:
            return TURN_L, 0
        if a == 3:
            return TURN_R, 0
        if 4 <= a < 4 + K:
            return GRASP, a - 4
        if 4 + K <= a < 4 + 2 * K:
            return RELEASE, a - 4 - K
        if a == 4 + 2 * K:
            return REACT, 0
        if a == 5 + 2 * K:
            return APPLY_HEAT, 0
        if 6 + 2 * K <= a < b:
            return EMIT, a - 6 - 2 * K
        if self.v2:
            if b <= a < b + 3:
                return ATTACH, a - b
            if b + 3 <= a < b + 6:
                return DETACH, a - b - 3
            if a == b + 6:
                return PUSH, 0
            if a == b + 7:
                return ACTIVATE, 0
            if b + 8 <= a <= b + 8 + self.n_marks:
                return MARK, a - b - 8
            if a == b + 9 + self.n_marks:
                return EXEC, 0
        raise ValueError(f"action id {a} outside [0, {self.n_actions})")

    def action_id(self, kind: str, arg: int = 0) -> int:
        """The flat id of (kind, arg) from the schema table (v3/v4 worlds), e.g. ("INSCRIBE", 0), ("READ", 0)."""
        key = (str(kind), int(arg))
        if self.factors:
            try:
                return self.factors.index(key)
            except ValueError:
                raise ValueError(f"no action {key} in this world") from None
        for a in range(self.n_actions):
            if self.decode(a) == key:
                return a
        raise ValueError(f"no action {key} in this world")

    # ------------------------------------------------------------------ geometry
    def in_bounds(self, y: int, x: int) -> bool:
        return 0 <= y < self.H and 0 <= x < self.W

    @staticmethod
    def edge_target(f: tuple[int, int], d: int, rel: int) -> tuple[int, int]:
        """g of the target edge (f, g) of ATTACH/DETACH(rel) for an agent facing d (contract v2 3.3)."""
        gd = (int(d) + REL_OFF[int(rel)]) % 4
        return int(f[0]) + DIRS[gd][0], int(f[1]) + DIRS[gd][1]


def schema_action_factors(cfg):
    """``action_factors(cfg)`` (ruling L13) from the lead's schema, else CD's staged ``gen.schema2``, else None."""
    from .. import schema
    fac = getattr(schema, "action_factors", None)
    if fac is None:
        try:
            from ..gen import schema2
            fac = schema2.action_factors
        except ImportError:                               # pragma: no cover
            return None
    return fac(cfg)


def check_codec_against_schema(spec: ArtifactSpec, cfg) -> int:
    """Cross-check the contract arithmetic against the schema's ``action_factors`` table. Raises AssertionError on
    the first mismatch; returns the number of ids compared (0 when no table exists)."""
    table = schema_action_factors(cfg)
    if table is None:
        return 0
    assert len(table) == spec.n_actions, (len(table), spec.n_actions)
    for a, entry in enumerate(table):
        assert (str(entry[0]), int(entry[1])) == spec.decode(a), (a, entry, spec.decode(a))
    return len(table)
