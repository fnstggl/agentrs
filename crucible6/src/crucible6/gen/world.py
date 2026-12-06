"""generate / initial_state / public_params (INTERFACE_CONTRACTS section 2).

Params hold the laws and fixed maps (chemistry, sun, sources). Terrain and deposits are STATE fields in the schema
(cell_terrain, cell_matter), so ``initial_state`` re-derives them from ``params["seed"]`` with STREAM_GEN; the
``seed`` argument of ``initial_state`` only drives agent placement and headings (STREAM_INIT).
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from ..config import WorldConfig
from ..schema import A_WAIT, TERRAIN_ROCK
from .chemistry import generate_chemistry
from .draws import PHASE_PLACEMENT, Draws
from . import schema3, schema4
from .m2gen import generate_m2
from .m3gen import add_boulders, generate_m3, split_placement
from .terrain import TERRAIN_COND, make_deposits, make_sources, make_sun, make_terrain


def _ordered(fields: list, values: dict) -> dict:
    out = {}
    for name, dtype, shape in fields:
        arr = np.asarray(values[name]).astype(dtype)
        if arr.shape != tuple(shape):
            raise AssertionError(f"{name}: shape {arr.shape} != schema {tuple(shape)}")
        out[name] = arr
    return out


def generate(cfg: WorldConfig, seed: int) -> dict:
    """World params, deterministic in (cfg, seed), in schema.param_fields order (v2 worlds: v1 params identical to
    the v1 world's, then the v2 params)."""
    seed = int(seed) & 0xFFFFFFFF
    chem = generate_chemistry(cfg, seed)
    terrain = make_terrain(cfg, seed)
    sources = make_sources(cfg, seed, terrain)
    values = {
        "seed": np.uint32(seed),
        **{k: v for k, v in chem.items() if k.startswith(("species_", "rx_"))},
        "terrain_cond": np.array(TERRAIN_COND, dtype=np.int32),
        "sun": make_sun(cfg, seed),
        **sources,
    }
    R, S = chem["rx_reactants"].shape[0], sources["src_species"].shape[0]
    if cfg.m2 is not None:                           # v2 world: hidden v2 laws appended (contract v2 section 4)
        values.update(generate_m2(cfg, seed, chem))
    if schema3.m3_of(cfg) is not None:                # v3 world: profile masks and agent profiles appended
        values.update(generate_m3(cfg, seed))
    schema4.check_config(cfg)                         # v4 worlds add no params (conditions may follow a MechSplit)
    return _ordered(schema4.param_fields(cfg, R, S), values)


def generation_info(cfg: WorldConfig, seed: int) -> dict:
    """Generator-side facts not stored in params (hidden atom properties, candidate-set size)."""
    chem = generate_chemistry(cfg, seed)
    return {"atom_e": chem["atom_e"].tolist(), "atom_m": chem["atom_m"].tolist(),
            "n_candidates": int(chem["n_candidates"]), "n_reactions": int(chem["rx_reactants"].shape[0])}


def initial_state(cfg: WorldConfig, params: dict, seed: int) -> dict:
    """Initial state in schema.state_fields order. Terrain and deposits come from params["seed"] (STREAM_GEN);
    agents are placed on distinct passable non-solid cells with headings drawn from STREAM_INIT under `seed`."""
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, NA = cfg.chemistry.n_species, cfg.chemistry.n_atoms
    wseed = int(params["seed"])
    terrain = make_terrain(cfg, wseed)
    matter = make_deposits(cfg, wseed, terrain)
    mass = params["species_mass"].astype(np.int64)
    m3 = schema3.m3_of(cfg)
    if m3 is not None:
        matter = add_boulders(cfg, wseed, terrain, matter, mass)
    solid = (terrain == TERRAIN_ROCK) | ((matter.astype(np.int64) @ mass) >= cfg.solid_mass)
    free = np.flatnonzero(~solid.reshape(-1))
    if len(free) < A:
        raise ValueError(f"only {len(free)} passable non-solid cells for {A} agents")
    d = Draws(seed, rng.STREAM_INIT, PHASE_PLACEMENT)
    cells = [int(free[j]) for j in d.sample(len(free), A)]
    pos = np.array([(c // W, c % W) for c in cells], dtype=np.int32).reshape(A, 2)
    dirs = np.array([d.below(4) for _ in range(A)], dtype=np.int32)
    if m3 is not None and m3.placement == "split":
        pos, dirs = split_placement(cfg, seed, free)
    values = {
        "tick": np.int64(0),
        "cell_terrain": terrain,
        "cell_matter": matter,
        "cell_heat": np.zeros((H, W), dtype=np.int32),
        "agent_alive": np.ones(A, dtype=np.int32),
        "agent_pos": pos,
        "agent_dir": dirs,
        "agent_energy": np.full(A, cfg.agent_energy_init, dtype=np.int32),
        "agent_carry": np.zeros((A, K), dtype=np.int32),
        "agent_signal": np.zeros(A, dtype=np.int32),
        "agent_last_action": np.full(A, A_WAIT, dtype=np.int32),
        "agent_last_ok": np.ones(A, dtype=np.int32),
        "agent_last_denergy": np.zeros(A, dtype=np.int32),
        "agent_age": np.zeros(A, dtype=np.int32),
        "ledger_energy_in": np.int64(0),
        "ledger_energy_out": np.int64(0),
        "ledger_atoms_in": np.zeros(NA, dtype=np.int64),
        "ledger_atoms_out": np.zeros(NA, dtype=np.int64),
    }
    if cfg.m2 is not None:                           # v2: no bonds, excitation or marks at the start
        values["cell_bond"] = np.zeros((H, W, 2), dtype=np.int32)
        values["cell_excite"] = np.zeros((H, W), dtype=np.int32)
        values["cell_mark"] = np.zeros((H, W), dtype=np.int32)
    if m3 is not None:                               # v3: silent, no gifts received, no respawn countdown
        values["agent_utter"] = np.zeros((A, schema3.bandwidth(cfg)), dtype=np.int32)
        values["agent_recv_energy"] = np.zeros(A, dtype=np.int32)
        values["agent_recv_units"] = np.zeros(A, dtype=np.int32)
        values["agent_respawn"] = np.zeros(A, dtype=np.int32)
    if schema4.m4_of(cfg) is not None:               # v4: no readings, empty speech FIFO, no records
        L = schema4.record_len(cfg)
        values["agent_reading"] = np.zeros((A, 2), dtype=np.int32)
        values["agent_speech"] = np.zeros((A, L), dtype=np.int32)
        values["agent_read"] = np.zeros((A, L), dtype=np.int32)
        values["cell_record"] = np.zeros((H, W, L), dtype=np.int32)
    return _ordered(schema4.state_fields(cfg), values)


def public_params(params: dict) -> dict:
    """params without any hidden key (schema.HIDDEN_PARAMS: v1 and v2 laws, batched layout masks; v3: the profile
    species mask)."""
    return {k: v for k, v in params.items() if k not in schema4.HIDDEN_PARAMS_V4}
