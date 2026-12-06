"""Hand-built tiny worlds (params + state that follow the schema exactly) for targeted unit tests of the transition
semantics and for edge-case equivalence tests of other backends.

    cfg = tiny_config(H=5, W=5)                         # no diffusion/radiation side effects by default
    params = tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], mu=[10, 10, 30],
                         reactions=[{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "catalyst": -1}])
    state = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import schema
from ..config import ChemistryBudget, M2Config, WorldConfig
from ..schema import A_WAIT
from . import schema3, schema4

# defaults of the v2 hidden params of hand-made worlds (the prototype circuit laws, docs/research/M2_PROTOTYPES)
V2_SCALAR_DEFAULTS = {"bond_threshold": 4, "bond_melt_heat": 300, "ex_min": 3, "ih_min": 3, "ex_threshold_base": 2,
                      "ex_refractory": 2, "ex_energy": 2, "ex_fire_heat": 250, "econd_min": 99, "vm_material": -1}


def tiny_config(H: int = 5, W: int = 5, n_agents: int = 2, n_species: int = 3, n_atoms: int = 2, n_symbols: int = 2,
                m2: M2Config | None = None, m3=None, m4=None, **overrides) -> WorldConfig:
    """A small WorldConfig (a v2 world when ``m2`` is given). rad_shift defaults to 30 (no radiative loss at
    small heat) so heat bookkeeping in unit tests is exact; pass rad_shift=... to change it."""
    chem = ChemistryBudget(n_atoms=n_atoms, n_species=n_species)
    base = dict(height=H, width=W, n_agents=n_agents, n_symbols=n_symbols, chemistry=chem, rad_shift=30,
                n_sources=0)
    base.update(overrides)
    if m4 is not None:                                 # v4 world (staged config, gen.schema4)
        return schema4.WorldConfigV4(m2=m2, m3=m3, m4=m4, **base)
    if m3 is not None:                                 # v3 world (staged config, gen.schema3)
        return schema3.WorldConfigV3(m2=m2, m3=m3, **base)
    return WorldConfig(m2=m2, **base)


def _counts(d: dict, K: int) -> np.ndarray:
    v = np.zeros(K, dtype=np.int32)
    for k, c in d.items():
        v[int(k)] = int(c)
    return v


def tiny_params(cfg: WorldConfig, comp, mu=None, mass=None, cond=None, mobility=None, reactions=(), sun=None,
                sources=(), terrain_cond=(0, 0, 0), seed: int = 0, check_conservation: bool = True,
                v2: dict | None = None) -> dict:
    """Params dict in schema order. reactions: dicts with "reactants"/"products" ({species: coeff}), optional
    "activation" (default 0) and "catalyst" (default -1); rx_delta_e is derived from mu. sources: dicts with
    species, y, x, period, phase. terrain_cond defaults to zeros (no heat diffusion) for exact unit tests.
    v2 worlds: ``v2`` overrides the v2 hidden params (species_* arrays and scalars; defaults: all species inert,
    V2_SCALAR_DEFAULTS); a reaction dict may carry "ex_drop" (rx_ex_drop, default 0), "cond" (rx_cond row: postfix
    crucible6.law words, NOP-padded; default no condition) and "act_offset" (staged G1 offset)."""
    K, NA, H, W = cfg.chemistry.n_species, cfg.chemistry.n_atoms, cfg.height, cfg.width
    comp = np.asarray(comp, dtype=np.int32).reshape(K, NA)
    mu = np.asarray(mu if mu is not None else comp.sum(axis=1) * 10, dtype=np.int32)
    mass = np.asarray(mass if mass is not None else comp.sum(axis=1), dtype=np.int32)
    cond = np.asarray(cond if cond is not None else np.zeros(K), dtype=np.int32)
    mobility = np.asarray(mobility if mobility is not None else np.zeros(K), dtype=np.int32)
    R = len(reactions)
    reac = np.zeros((R, K), dtype=np.int32)
    prod = np.zeros((R, K), dtype=np.int32)
    act = np.zeros(R, dtype=np.int32)
    cat = np.full(R, -1, dtype=np.int32)
    for r, rx in enumerate(reactions):
        reac[r] = _counts(rx["reactants"], K)
        prod[r] = _counts(rx["products"], K)
        act[r] = int(rx.get("activation", 0))
        cat[r] = int(rx.get("catalyst", -1))
        if check_conservation and not np.array_equal(reac[r] @ comp, prod[r] @ comp):
            raise ValueError(f"reaction {r} does not conserve atoms")
    delta = (reac.astype(np.int64) @ mu - prod.astype(np.int64) @ mu).astype(np.int32)
    S = len(sources)
    src = {f: np.array([int(s[f]) for s in sources], dtype=np.int32).reshape(S)
           for f in ("species", "y", "x", "period", "phase")}
    values = {
        "seed": np.uint32(seed), "species_comp": comp, "species_mu": mu, "species_mass": mass,
        "species_cond": cond, "species_mobility": mobility, "rx_reactants": reac, "rx_products": prod,
        "rx_activation": act, "rx_catalyst": cat, "rx_delta_e": delta,
        "terrain_cond": np.asarray(terrain_cond, dtype=np.int32),
        "sun": np.zeros((H, W), dtype=np.int32) if sun is None else np.asarray(sun, dtype=np.int32),
        "src_species": src["species"], "src_y": src["y"], "src_x": src["x"], "src_period": src["period"],
        "src_phase": src["phase"],
    }
    if cfg.m2 is not None:
        v2 = dict(v2 or {})
        for name in schema.V2_SPECIES_PARAMS:
            values[name] = np.asarray(v2.pop(name, np.zeros(K)), dtype=np.int32)
        values["rx_ex_drop"] = np.array([int(rx.get("ex_drop", 0)) for rx in reactions], dtype=np.int32).reshape(R)
        # L15 conditions: a reaction dict may carry "cond" (postfix words, see crucible6.law); default no condition
        L = int(cfg.m2.law.size_max)
        cond = np.zeros((R, L), dtype=np.int32)
        for r, rx in enumerate(reactions):
            words = list(rx.get("cond", ()))
            cond[r, :len(words)] = words
        values["rx_cond"] = cond
        # G1 / proposed L17: kept only once the schema has the rx_act_offset param
        values["rx_act_offset"] = np.array([int(rx.get("act_offset", 0)) for rx in reactions],
                                           dtype=np.int32).reshape(R)
        for name in schema.V2_SCALAR_PARAMS:
            values[name] = np.int32(v2.pop(name, V2_SCALAR_DEFAULTS[name]))
        if v2:
            raise ValueError(f"unknown v2 params {sorted(v2)}")
    if schema3.m3_of(cfg) is not None:
        from .m3gen import generate_m3
        values.update(generate_m3(cfg, seed))
    return {name: np.asarray(values[name]).astype(dt).reshape(shape)
            for name, dt, shape in schema4.param_fields(cfg, R, S) if name in values}


def tiny_state(cfg: WorldConfig, terrain=None, matter=None, heat=None, agents=(), tick: int = 0, bond=None,
               excite=None, mark=None, record=None) -> dict:
    """State dict in schema order. agents: up to n_agents dicts with pos (y, x), dir, energy, optional carry
    ({species: units}), alive (default 1), signal, age; unlisted slots are dead with zero energy at (0, 0)."""
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, NA = cfg.chemistry.n_species, cfg.chemistry.n_atoms
    st = {
        "tick": np.int64(tick),
        "cell_terrain": np.zeros((H, W), dtype=np.int32) if terrain is None else np.asarray(terrain, np.int32),
        "cell_matter": np.zeros((H, W, K), dtype=np.int32) if matter is None else np.asarray(matter, np.int32),
        "cell_heat": np.zeros((H, W), dtype=np.int32) if heat is None else np.asarray(heat, np.int32),
        "agent_alive": np.zeros(A, dtype=np.int32),
        "agent_pos": np.zeros((A, 2), dtype=np.int32),
        "agent_dir": np.zeros(A, dtype=np.int32),
        "agent_energy": np.zeros(A, dtype=np.int32),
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
    for i, ag in enumerate(agents):
        st["agent_alive"][i] = int(ag.get("alive", 1))
        st["agent_pos"][i] = ag["pos"]
        st["agent_dir"][i] = int(ag.get("dir", 0))
        st["agent_energy"][i] = int(ag.get("energy", 100))
        st["agent_carry"][i] = _counts(ag.get("carry", {}), K)
        st["agent_signal"][i] = int(ag.get("signal", 0))
        st["agent_age"][i] = int(ag.get("age", 0))
    if cfg.m2 is not None:
        st["cell_bond"] = np.zeros((H, W, 2), np.int32) if bond is None else np.asarray(bond, np.int32)
        st["cell_excite"] = np.zeros((H, W), np.int32) if excite is None else np.asarray(excite, np.int32)
        st["cell_mark"] = np.zeros((H, W), np.int32) if mark is None else np.asarray(mark, np.int32)
    if schema3.m3_of(cfg) is not None:
        A_, B_ = cfg.n_agents, schema3.bandwidth(cfg)
        st.setdefault("agent_utter", np.zeros((A_, B_), np.int32))
        st.setdefault("agent_recv_energy", np.zeros(A_, np.int32))
        st.setdefault("agent_recv_units", np.zeros(A_, np.int32))
        st.setdefault("agent_respawn", np.zeros(A_, np.int32))
    if schema4.m4_of(cfg) is not None:
        L = schema4.record_len(cfg)
        st.setdefault("agent_reading", np.zeros((A, 2), np.int32))
        st.setdefault("agent_speech", np.zeros((A, L), np.int32))
        st.setdefault("agent_read", np.zeros((A, L), np.int32))
        st["cell_record"] = np.zeros((H, W, L), np.int32) if record is None else np.asarray(record, np.int32)
    return {name: np.asarray(st[name]).astype(dt).reshape(shape) for name, dt, shape in schema4.state_fields(cfg)}


def set_bond(state: dict, a: tuple, b: tuple, strength: int) -> None:
    """Set the bond between 4-neighbours a and b in a (v2) state, in place."""
    (ay, ax), (by, bx) = a, b
    if (by, bx) == (ay, ax + 1):
        state["cell_bond"][ay, ax, 0] = strength
    elif (by, bx) == (ay, ax - 1):
        state["cell_bond"][by, bx, 0] = strength
    elif (by, bx) == (ay + 1, ax):
        state["cell_bond"][ay, ax, 1] = strength
    elif (by, bx) == (ay - 1, ax):
        state["cell_bond"][by, bx, 1] = strength
    else:
        raise ValueError((a, b))


def with_overrides(cfg: WorldConfig, **kw) -> WorldConfig:
    return dataclasses.replace(cfg, **kw)
