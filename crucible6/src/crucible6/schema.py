"""State, parameter, action, event and observation schema (v1, v2 for worlds with ``cfg.m2`` set, v3 for worlds with
``cfg.m3`` set) shared by every backend and tool. v2 fields, params, action ids and observation channels are APPENDED
after the v1 ones (INTERFACE_CONTRACTS_v2 section 0), and v3 ones after the base (v1 or v2) ones (INTERFACE_CONTRACTS_v3
section 0), so every v1 / v2 name, position and action id keeps its meaning; a world with ``cfg.m3 is None`` sees
exactly the v1 / v2 schema.

A world STATE is a flat dict of named arrays (numpy on the reference backend, jax.numpy on the batched backend;
the batched backend adds one leading world axis to every field). World PARAMS (the generated laws and fixed maps)
are a separate dict and never change during a run. Field order below is canonical: serialisation and hashing
iterate fields in this order (crucible6.kernel.canon).

Integer dtypes only. Grid arrays are int32 and indexed [y, x]; agent arrays are indexed by agent slot.
"""
from __future__ import annotations

from .config import SCHEMA_VERSION, WorldConfig

# ---------------------------------------------------------------- terrain
TERRAIN_FLOOR = 0
TERRAIN_ROCK = 1       # impassable, conducts heat poorly, cannot hold matter
TERRAIN_SOIL = 2       # passable, holds matter, conducts heat well
N_TERRAIN = 3

# ---------------------------------------------------------------- directions (dy, dx); dir index = (0 N, 1 E, 2 S, 3 W)
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))

# ---------------------------------------------------------------- actions (flat discrete encoding per agent)
A_WAIT = 0
A_MOVE = 1
A_TURN_L = 2
A_TURN_R = 3
# then GRASP(k) for k < K, RELEASE(k) for k < K, REACT, APPLY_HEAT, EMIT(s) for s < n_symbols (v1);
# v2 worlds append ATTACH(rel) rel < 3, DETACH(rel) rel < 3, PUSH, ACTIVATE, MARK(v) v <= n_marks, EXEC
# (INTERFACE_CONTRACTS_v2 3.3; rel: 0 left, 1 ahead, 2 right of the front cell); v3 worlds append TRANSFER_M(k)
# k < K, TRANSFER_E after the base ids c = base_n_actions (INTERFACE_CONTRACTS_v3 3.3). Reserved for later
# milestones: RECORD_READ, RECORD_WRITE, MEASURE (instrument read).
ACTION_TYPES = ("WAIT", "MOVE", "TURN_L", "TURN_R", "GRASP", "RELEASE", "REACT", "APPLY_HEAT", "EMIT",
                "ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "EXEC", "TRANSFER_M", "TRANSFER_E",
                "MEASURE", "INSCRIBE", "READ", "VERIFY")
V2_ACTION_TYPES = ("ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "EXEC")
V3_ACTION_TYPES = ("TRANSFER_M", "TRANSFER_E")
V4_ACTION_TYPES = ("MEASURE", "INSCRIBE", "READ", "VERIFY")   # contract v4 3.2: after d = v3_n_actions

# ---------------------------------------------------------------- v2 transition constants (contract v2)
EX_FIRE_COST = 1          # L5: every firing radiates 1 energy unit (cell heat -> ledger_energy_out)
VM_STATUS = {"none": 0, "halt": 1, "end": 2, "fuel": 3, "limit": 4, "error": 5}   # events["vm_status"] codes


def a_grasp(cfg: WorldConfig, k: int) -> int:
    return 4 + k


def a_release(cfg: WorldConfig, k: int) -> int:
    return 4 + cfg.chemistry.n_species + k


def a_react(cfg: WorldConfig) -> int:
    return 4 + 2 * cfg.chemistry.n_species


def a_heat(cfg: WorldConfig) -> int:
    return 5 + 2 * cfg.chemistry.n_species


def a_emit(cfg: WorldConfig, s: int) -> int:
    return 6 + 2 * cfg.chemistry.n_species + s


def v1_n_actions(cfg: WorldConfig) -> int:
    """Number of v1 action ids (b in INTERFACE_CONTRACTS_v2 3.3)."""
    return 6 + 2 * cfg.chemistry.n_species + cfg.n_symbols


def base_n_actions(cfg: WorldConfig) -> int:
    """The v1 or v2 action count (c in INTERFACE_CONTRACTS_v3 3.3; the v3 TRANSFER ids follow)."""
    m2 = getattr(cfg, "m2", None)
    return v1_n_actions(cfg) if m2 is None else v1_n_actions(cfg) + 10 + m2.n_marks


def v3_n_actions(cfg: WorldConfig) -> int:
    """The v1 / v2 / v3 action count (d in INTERFACE_CONTRACTS_v4 3.2; the v4 ids follow)."""
    c = base_n_actions(cfg)
    return c if getattr(cfg, "m3", None) is None else c + cfg.chemistry.n_species + 1


def n_quantities(cfg: WorldConfig) -> int:
    """Q = K + 4 MEASURE quantities (contract v4 3.4: heat, matter_k, excite, deg, mass)."""
    return cfg.chemistry.n_species + 4


def n_actions(cfg: WorldConfig) -> int:
    d = v3_n_actions(cfg)
    return d if getattr(cfg, "m4", None) is None else d + n_quantities(cfg) + 3


def _require_m4(cfg: WorldConfig):
    m4 = getattr(cfg, "m4", None)
    if m4 is None:
        raise ValueError("v4 action ids exist only in v4 worlds (cfg.m4 set)")
    return m4


def check_v4_config(cfg: WorldConfig) -> None:
    """Contract v4 section 0: a v4 world needs m2 and m3; records need m2.marks; formal_bridge is not part of M4
    (N10)."""
    m4 = getattr(cfg, "m4", None)
    if m4 is None:
        return
    if getattr(cfg, "m2", None) is None or getattr(cfg, "m3", None) is None:
        raise ValueError("a v4 world needs m2 and m3 (contract v4 section 0)")
    if m4.records and not cfg.m2.marks:
        raise ValueError("records need m2.marks = True (contract v4 section 0)")
    if m4.formal_bridge:
        raise NotImplementedError("formal_bridge / VERIFY is dropped from M4 (ruling N10)")
    if m4.records and int(m4.record_len) < speech_bandwidth(cfg):
        raise ValueError("record_len must be >= the speech bandwidth B_s (M-V4-1: the speech FIFO holds no frame)")


def a_measure(cfg: WorldConfig, q: int) -> int:
    _require_m4(cfg)
    return v3_n_actions(cfg) + q


def a_inscribe(cfg: WorldConfig) -> int:
    _require_m4(cfg)
    return v3_n_actions(cfg) + n_quantities(cfg)


def a_read(cfg: WorldConfig) -> int:
    _require_m4(cfg)
    return v3_n_actions(cfg) + n_quantities(cfg) + 1


def a_verify(cfg: WorldConfig) -> int:
    _require_m4(cfg)
    return v3_n_actions(cfg) + n_quantities(cfg) + 2


def record_len(cfg: WorldConfig) -> int:
    """L_rec (contract v4 section 2, N3)."""
    return int(_require_m4(cfg).record_len)


def speech_bandwidth(cfg: WorldConfig) -> int:
    """B_s of the v4 speech FIFO: the v3 bandwidth, or 1 symbol per frame in emit mode."""
    return max(1, utter_bandwidth(cfg))


def _require_m3(cfg: WorldConfig):
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        raise ValueError("v3 action ids exist only in v3 worlds (cfg.m3 set)")
    return m3


def a_transfer_m(cfg: WorldConfig, k: int) -> int:
    _require_m3(cfg)
    return base_n_actions(cfg) + k


def a_transfer_e(cfg: WorldConfig) -> int:
    _require_m3(cfg)
    return base_n_actions(cfg) + cfg.chemistry.n_species


def utter_bandwidth(cfg: WorldConfig) -> int:
    """B of the v3 utterance layout (agent_utter, events utter): 0 unless a v3 world with the parallel channel."""
    m3 = getattr(cfg, "m3", None)
    return 0 if m3 is None or m3.channel == "emit" else int(m3.bandwidth)


def _require_m2(cfg: WorldConfig):
    m2 = getattr(cfg, "m2", None)
    if m2 is None:
        raise ValueError("v2 action ids exist only in v2 worlds (cfg.m2 set)")
    return m2


def a_attach(cfg: WorldConfig, rel: int) -> int:
    _require_m2(cfg)
    return v1_n_actions(cfg) + rel


def a_detach(cfg: WorldConfig, rel: int) -> int:
    _require_m2(cfg)
    return v1_n_actions(cfg) + 3 + rel


def a_push(cfg: WorldConfig) -> int:
    _require_m2(cfg)
    return v1_n_actions(cfg) + 6


def a_activate(cfg: WorldConfig) -> int:
    _require_m2(cfg)
    return v1_n_actions(cfg) + 7


def a_mark(cfg: WorldConfig, v: int) -> int:
    _require_m2(cfg)
    return v1_n_actions(cfg) + 8 + v


def a_exec(cfg: WorldConfig) -> int:
    return v1_n_actions(cfg) + 9 + _require_m2(cfg).n_marks


def decode_action(cfg: WorldConfig, a: int) -> tuple[str, int]:
    """Flat action id -> (action type, argument) for v1 - v4 worlds; ValueError outside [0, n_actions)."""
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    b = v1_n_actions(cfg)
    m2 = getattr(cfg, "m2", None)
    if a == A_WAIT:
        return "WAIT", 0
    if a == A_MOVE:
        return "MOVE", 0
    if a == A_TURN_L:
        return "TURN_L", 0
    if a == A_TURN_R:
        return "TURN_R", 0
    if 4 <= a < 4 + K:
        return "GRASP", a - 4
    if 4 + K <= a < 4 + 2 * K:
        return "RELEASE", a - 4 - K
    if a == a_react(cfg):
        return "REACT", 0
    if a == a_heat(cfg):
        return "APPLY_HEAT", 0
    if a_emit(cfg, 0) <= a < a_emit(cfg, 0) + S:
        return "EMIT", a - a_emit(cfg, 0)
    if m2 is not None:
        if b <= a < b + 3:
            return "ATTACH", a - b
        if b + 3 <= a < b + 6:
            return "DETACH", a - b - 3
        if a == b + 6:
            return "PUSH", 0
        if a == b + 7:
            return "ACTIVATE", 0
        if b + 8 <= a <= b + 8 + m2.n_marks:
            return "MARK", a - b - 8
        if a == b + 9 + m2.n_marks:
            return "EXEC", 0
    if getattr(cfg, "m3", None) is not None:
        c = base_n_actions(cfg)
        if c <= a < c + K:
            return "TRANSFER_M", a - c
        if a == c + K:
            return "TRANSFER_E", 0
    if getattr(cfg, "m4", None) is not None:
        d, Q = v3_n_actions(cfg), n_quantities(cfg)
        if d <= a < d + Q:
            return "MEASURE", a - d
        if a == d + Q:
            return "INSCRIBE", 0
        if a == d + Q + 1:
            return "READ", 0
        if a == d + Q + 2:
            return "VERIFY", 0
    raise ValueError(f"action id {a} outside [0, {n_actions(cfg)})")


def action_factors(cfg: WorldConfig) -> list[tuple[str, int]]:
    """L13: per flat action id, its (action type, argument), for learners with factorised heads."""
    return [decode_action(cfg, a) for a in range(n_actions(cfg))]


def action_cost(cfg: WorldConfig, a: int) -> int:
    K = cfg.chemistry.n_species
    m2 = getattr(cfg, "m2", None)
    m3 = getattr(cfg, "m3", None)
    m4 = getattr(cfg, "m4", None)
    if m4 is not None:
        kind, _ = decode_action(cfg, a)
        if kind in V4_ACTION_TYPES:              # contract v4 section 2 (VERIFY: verify_step_cost)
            return {"MEASURE": m4.measure_cost, "INSCRIBE": m4.inscribe_cost, "READ": m4.read_cost,
                    "VERIFY": m4.verify_step_cost}[kind]
    if m3 is not None:
        kind, _ = decode_action(cfg, a)
        if kind in V3_ACTION_TYPES:
            return m3.transfer_cost
        if kind == "EMIT" and m3.channel == "emit":
            return m3.utter_cost                 # v3 3.5: the emit control mode charges utter_cost for EMIT
    if m2 is not None and a >= v1_n_actions(cfg):
        kind, _ = decode_action(cfg, a)
        return {"ATTACH": m2.attach_cost, "DETACH": m2.detach_cost, "PUSH": m2.push_cost,
                "ACTIVATE": m2.activate_cost, "MARK": m2.mark_cost, "EXEC": m2.exec_cost}[kind]
    if a == A_WAIT:
        return 0
    if a == A_MOVE:
        return cfg.move_cost
    if a in (A_TURN_L, A_TURN_R):
        return cfg.turn_cost
    if 4 <= a < 4 + K:
        return cfg.grasp_cost
    if 4 + K <= a < 4 + 2 * K:
        return cfg.release_cost
    if a == a_react(cfg):
        return cfg.react_cost
    if a == a_heat(cfg):
        return cfg.heat_cost
    return cfg.emit_cost


def action_cost_table(cfg: WorldConfig) -> list[int]:
    return [action_cost(cfg, a) for a in range(n_actions(cfg))]


# ---------------------------------------------------------------- state fields: name -> (dtype, shape function)
def state_fields(cfg: WorldConfig) -> list[tuple[str, str, tuple]]:
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, NA = cfg.chemistry.n_species, cfg.chemistry.n_atoms
    return [
        ("tick", "int64", ()),
        ("cell_terrain", "int32", (H, W)),
        ("cell_matter", "int32", (H, W, K)),
        ("cell_heat", "int32", (H, W)),
        ("agent_alive", "int32", (A,)),
        ("agent_pos", "int32", (A, 2)),          # (y, x)
        ("agent_dir", "int32", (A,)),
        ("agent_energy", "int32", (A,)),
        ("agent_carry", "int32", (A, K)),
        ("agent_signal", "int32", (A,)),         # symbol + 1 emitted during the last tick, 0 = silent
        ("agent_last_action", "int32", (A,)),
        ("agent_last_ok", "int32", (A,)),        # 1 if the last action had its effect, 0 if it failed
        ("agent_last_denergy", "int32", (A,)),   # agent energy change over the last tick (consequence signal)
        ("agent_age", "int32", (A,)),
        ("ledger_energy_in", "int64", ()),       # explicit external sources (sunlight)
        ("ledger_energy_out", "int64", ()),      # explicit sinks (radiation)
        ("ledger_atoms_in", "int64", (NA,)),     # explicit matter sources (atom units)
        ("ledger_atoms_out", "int64", (NA,)),    # explicit matter sinks (none in M1; kept for the invariant)
    ] + _v2_state_fields(cfg) + _v3_state_fields(cfg) + _v4_state_fields(cfg)


def _v2_state_fields(cfg: WorldConfig) -> list[tuple[str, str, tuple]]:
    """INTERFACE_CONTRACTS_v2 3.1 (appended; empty for v1 worlds)."""
    if getattr(cfg, "m2", None) is None:
        return []
    H, W = cfg.height, cfg.width
    return [
        ("cell_bond", "int32", (H, W, 2)),       # [y,x,0] bond (y,x)-(y,x+1) east; [y,x,1] bond (y,x)-(y+1,x) south
        ("cell_excite", "int32", (H, W)),        # 1 excited, 0 rest, -r..-1 refractory
        ("cell_mark", "int32", (H, W)),          # 0 blank, 1..n_marks (only on cells holding matter)
    ]


def _v3_state_fields(cfg: WorldConfig) -> list[tuple[str, str, tuple]]:
    """INTERFACE_CONTRACTS_v3 3.1 (appended after the base fields; empty unless cfg.m3 is set)."""
    if getattr(cfg, "m3", None) is None:
        return []
    A, B = cfg.n_agents, utter_bandwidth(cfg)
    return [
        ("agent_utter", "int32", (A, B)),       # the utterance sent during the last tick (0 = silent, s + 1)
        ("agent_recv_energy", "int32", (A,)),   # energy received by TRANSFER_E during the last tick
        ("agent_recv_units", "int32", (A,)),    # matter units received by TRANSFER_M during the last tick
        ("agent_respawn", "int32", (A,)),       # ticks until a dead slot respawns (0 otherwise)
    ]


def _v4_state_fields(cfg: WorldConfig) -> list[tuple[str, str, tuple]]:
    """INTERFACE_CONTRACTS_v4 3.1 (appended after the v3 fields; empty unless cfg.m4 is set). v4 adds no params."""
    if getattr(cfg, "m4", None) is None:
        return []
    A, H, W, L = cfg.n_agents, cfg.height, cfg.width, record_len(cfg)
    return [
        ("agent_reading", "int32", (A, 2)),      # last MEASURE: (q + 1, value); (0, 0) if none succeeded last tick
        ("agent_speech", "int32", (A, L)),       # own last L // B_s speech frames, oldest first; silence = 0
        ("agent_read", "int32", (A, L)),         # record read by READ last tick (0 otherwise)
        ("cell_record", "int32", (H, W, L)),     # record symbols 0..S; non-blank only on cells holding matter
    ]


# ---------------------------------------------------------------- params fields (generated, fixed during a run)
def param_fields(cfg: WorldConfig, n_reactions: int, n_sources: int) -> list[tuple[str, str, tuple]]:
    H, W = cfg.height, cfg.width
    K, NA = cfg.chemistry.n_species, cfg.chemistry.n_atoms
    R, S = n_reactions, n_sources
    return [
        ("seed", "uint32", ()),
        ("species_comp", "int32", (K, NA)),      # atom composition of each species
        ("species_mu", "int32", (K,)),           # chemical potential (energy units per unit of species)
        ("species_mass", "int32", (K,)),         # = sum of atom masses in the composition
        ("species_cond", "int32", (K,)),         # heat-conductance contribution in [0, 4]
        ("species_mobility", "int32", (K,)),     # 0 = immobile, >0 diffuses (permeability of loose matter)
        ("rx_reactants", "int32", (R, K)),
        ("rx_products", "int32", (R, K)),
        ("rx_activation", "int32", (R,)),        # heat threshold for spontaneous reaction in a cell
        ("rx_catalyst", "int32", (R,)),          # species that must be present (>= 1, not consumed); -1 = none
        ("rx_delta_e", "int32", (R,)),           # mu . reactants - mu . products (energy released, may be < 0)
        ("terrain_cond", "int32", (N_TERRAIN,)),
        ("sun", "int32", (H, W)),                # external heat input per tick (explicit source)
        ("src_species", "int32", (S,)),          # renewable matter sources (explicit world processes)
        ("src_y", "int32", (S,)),
        ("src_x", "int32", (S,)),
        ("src_period", "int32", (S,)),
        ("src_phase", "int32", (S,)),
    ] + _v2_param_fields(cfg, R) + _v3_param_fields(cfg)


V2_SPECIES_PARAMS = ("species_bond_aff", "species_excit", "species_inhib", "species_econd", "species_excitability")
V2_SCALAR_PARAMS = ("bond_threshold", "bond_melt_heat", "ex_min", "ih_min", "ex_threshold_base", "ex_refractory",
                    "ex_energy", "ex_fire_heat", "econd_min", "vm_material")
V2_PARAMS = V2_SPECIES_PARAMS + ("rx_ex_drop", "rx_cond") + V2_SCALAR_PARAMS   # rx_cond: L15 / amendment v2.1


def _v2_param_fields(cfg: WorldConfig, R: int) -> list[tuple[str, str, tuple]]:
    """INTERFACE_CONTRACTS_v2 3.2 with L6/L16 (appended; empty for v1 worlds), all hidden."""
    if getattr(cfg, "m2", None) is None:
        return []
    K = cfg.chemistry.n_species
    L = int(cfg.m2.law.size_max)                 # condition bytecode length (amendment v2.1 section 5)
    return ([(name, "int32", (K,)) for name in V2_SPECIES_PARAMS] + [("rx_ex_drop", "int32", (R,)),
            ("rx_cond", "int32", (R, L))] +
            [(name, "int32", ()) for name in V2_SCALAR_PARAMS])


V3_PARAMS = ("profile_species_mask",)                                           # hidden (v3 3.2)


def _v3_param_fields(cfg: WorldConfig) -> list[tuple[str, str, tuple]]:
    """INTERFACE_CONTRACTS_v3 3.2 (appended; empty unless cfg.m3 is set). agent_profile is public (a body knows its
    own profile); profile_species_mask is hidden."""
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        return []
    return [("profile_species_mask", "int32", (len(m3.profiles), cfg.chemistry.n_species)),
            ("agent_profile", "int32", (cfg.n_agents,))]


LAYOUT_PARAMS = ("rx_valid", "src_valid")
"""Batched-layout masks (INTERFACE_CONTRACTS v1.1 params layouts): they reveal reaction/source counts (D6-14, EL-C2)."""

HIDDEN_PARAMS = ("species_comp", "species_mu", "species_mass", "species_cond", "species_mobility", "rx_reactants",
                 "rx_products", "rx_activation", "rx_catalyst", "rx_delta_e", "terrain_cond", "src_period",
                 "src_phase", "seed") + V2_PARAMS + LAYOUT_PARAMS + V3_PARAMS
"""Params a learner must never receive (evaluator / world side only). Observations are physical measurements of
the local neighbourhood (crucible6.env.observe); laws are only knowable through their consequences. Includes the v2
laws (absent from v1 params) and the batched layout masks (D6-14)."""


# ---------------------------------------------------------------- events (fixed shapes, v1.1 3.2, v2 3.10, v3 3.10, v4 3.9)
def event_fields(cfg: WorldConfig, n_reactions: int) -> list[tuple[str, str, tuple]]:
    A, NA, H, W = cfg.n_agents, cfg.chemistry.n_atoms, cfg.height, cfg.width
    out = [("actions", "int32", (A,)), ("ok", "int32", (A,)), ("died", "int32", (A,)),
           ("rx_cell_count", "int32", (n_reactions,)), ("rx_agent_count", "int32", (n_reactions,)),
           ("energy_in", "int64", ()), ("energy_out", "int64", ()), ("atoms_in", "int64", (NA,))]
    if getattr(cfg, "m2", None) is not None:
        out += [("act_front", "int32", (A, 2)), ("act_dir", "int32", (A,)), ("origin", "int32", (H, W)),
                ("ex_fired", "int32", ()), ("bond_units_made", "int32", ()), ("bond_units_broken", "int32", ()),
                ("push_mass", "int32", (A,)), ("vm_steps", "int32", (A,)), ("vm_status", "int32", (A,))]
    if getattr(cfg, "m3", None) is not None:
        B = utter_bandwidth(cfg)
        out += [("utter", "int32", (A, B)), ("heard_count", "int32", (A,)), ("transfer_e", "int32", (A,)),
                ("transfer_units", "int32", (A,)), ("push_group", "int32", (A,)), ("born", "int32", (A,))]
    if getattr(cfg, "m4", None) is not None:     # verify_* are always present (all zero without the bridge)
        out += [("measure_q", "int32", (A,)), ("inscribed", "int32", (A,)), ("read_ok", "int32", (A,)),
                ("verify_status", "int32", (A,)), ("verify_steps", "int32", (A,))]
    return out


# ---------------------------------------------------------------- observation layout (elementary interface, Track A)
def obs_grid_channels(cfg: WorldConfig) -> list[str]:
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    out = ([f"terrain_{t}" for t in range(N_TERRAIN)] + [f"matter_{k}" for k in range(K)] +
           ["heat", "blocked", "agent", "out_of_bounds"] + [f"signal_{s}" for s in range(S)])
    m2 = getattr(cfg, "m2", None)
    if m2 is not None:                           # INTERFACE_CONTRACTS_v2 section 5 (appended)
        out += ["bond_fwd", "bond_right", "excited", "refractory"] + [f"mark_{v}" for v in range(1, m2.n_marks + 1)]
    m3 = getattr(cfg, "m3", None)
    if m3 is not None:                           # INTERFACE_CONTRACTS_v3 section 4.2 (appended; EL-V3-1, M15)
        msg = ([f"msg_{b}_{s}" for b in range(int(m3.bandwidth)) for s in range(S)] if m3.channel == "parallel"
               else [])
        out += ["unseen"] + msg + ["assay"]
    if getattr(cfg, "m4", None) is not None:     # INTERFACE_CONTRACTS_v4 3.6 (appended)
        out += ["record"]
    return out


OBS_QUADRANTS = ("ahead", "right", "behind", "left")
READING_BITS = 24                                          # contract v4 3.6 reading_bit_{0..23}       # contract v3 4.2 heard_{q}_{b}_{s}


def obs_hear_far(cfg: WorldConfig) -> bool:
    """M3Config.hear_far (a world setting, M14 erratum): "auto" -> on iff comm_range == -1 or > view // 2."""
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        return False
    h = m3.hear_far
    if h == "auto":
        return m3.comm_range == -1 or m3.comm_range > cfg.view // 2
    if h in ("on", True):
        return True
    if h in ("off", False):
        return False
    raise ValueError(f"M3Config.hear_far must be 'auto', 'on' or 'off', got {h!r}")


def obs_bandwidth(cfg: WorldConfig) -> int:
    """B_obs of the v3 vec fields heard_* / own_utter_*: the parallel bandwidth B, or 1 in emit mode (M15)."""
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        return 0
    return int(m3.bandwidth) if m3.channel == "parallel" else 1


def obs_vec_fields(cfg: WorldConfig) -> list[str]:
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    out = (["energy", "denergy", "last_ok", "heat_here", "carry_total"] + [f"carry_{k}" for k in range(K)] +
           [f"last_action_{a}" for a in range(n_actions(cfg))])
    m3 = getattr(cfg, "m3", None)
    if m3 is not None:                           # INTERFACE_CONTRACTS_v3 section 4.2 (appended; EL-V3-1, M15)
        Bo = obs_bandwidth(cfg)
        out += [f"compass_{d}" for d in range(4)]
        if obs_hear_far(cfg):
            out += [f"heard_{q}_{b}_{s}" for q in OBS_QUADRANTS for b in range(Bo) for s in range(S)]
        out += [f"own_utter_{b}_{s}" for b in range(Bo) for s in range(S)] + ["recv_energy", "recv_units"]
        if m3.obs_profile_id:
            out += [f"profile_{p}" for p in range(len(m3.profiles))]
    if getattr(cfg, "m4", None) is not None:     # INTERFACE_CONTRACTS_v4 3.6 (appended)
        Q, L = n_quantities(cfg), record_len(cfg)
        out += ([f"reading_q_{q}" for q in range(Q + 2)] + ["reading_neg"] +
                [f"reading_bit_{b}" for b in range(READING_BITS)] + [f"read_{l}_{s}" for l in range(L) for s in range(S)])
    return out


def obs_shapes(cfg: WorldConfig) -> dict:
    return {"grid": (cfg.view, cfg.view, len(obs_grid_channels(cfg))), "vec": (len(obs_vec_fields(cfg)),)}


__all__ = [n for n in dir() if not n.startswith("_")] + ["SCHEMA_VERSION"]
