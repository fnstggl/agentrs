"""State, parameter, action and observation schema (v1) shared by every backend and tool.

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
# then GRASP(k) for k < K, RELEASE(k) for k < K, REACT, APPLY_HEAT, EMIT(s) for s < n_symbols
# Reserved action TYPES for later milestones (not in the M1 encoding): ATTACH, DETACH, ACTIVATE, RECORD_READ,
# RECORD_WRITE, TRANSFER (to another agent), MEASURE (instrument read). They will be appended after EMIT so that
# M1 action ids stay valid (schema v2 adds them; v1 worlds reject them).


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


def n_actions(cfg: WorldConfig) -> int:
    return 6 + 2 * cfg.chemistry.n_species + cfg.n_symbols


def action_cost(cfg: WorldConfig, a: int) -> int:
    K = cfg.chemistry.n_species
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
    ]


HIDDEN_PARAMS = ("species_comp", "species_mu", "species_mass", "species_cond", "species_mobility", "rx_reactants",
                 "rx_products", "rx_activation", "rx_catalyst", "rx_delta_e", "terrain_cond", "src_period",
                 "src_phase", "seed")
"""Params a learner must never receive (evaluator / world side only). Observations are physical measurements of
the local neighbourhood (crucible6.env.observe); laws are only knowable through their consequences."""


# ---------------------------------------------------------------- observation layout (elementary interface, Track A)
def obs_grid_channels(cfg: WorldConfig) -> list[str]:
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    return ([f"terrain_{t}" for t in range(N_TERRAIN)] + [f"matter_{k}" for k in range(K)] +
            ["heat", "blocked", "agent", "out_of_bounds"] + [f"signal_{s}" for s in range(S)])


def obs_vec_fields(cfg: WorldConfig) -> list[str]:
    K = cfg.chemistry.n_species
    return (["energy", "denergy", "last_ok", "heat_here", "carry_total"] + [f"carry_{k}" for k in range(K)] +
            [f"last_action_{a}" for a in range(n_actions(cfg))])


def obs_shapes(cfg: WorldConfig) -> dict:
    return {"grid": (cfg.view, cfg.view, len(obs_grid_channels(cfg))), "vec": (len(obs_vec_fields(cfg)),)}


__all__ = [n for n in dir() if not n.startswith("_")] + ["SCHEMA_VERSION"]
