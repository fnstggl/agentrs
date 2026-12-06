"""Schema-valid STRESS worlds for equivalence tests and benchmarks (not the world generator: that is `crucible6.gen`).

`stress_world(cfg, seed)` draws params + an initial state that satisfy the schema and conserve atoms in every
reaction, but are biased towards the contract's edge cases: solid cells (heavy matter, rock), agents clustered so
moves conflict, low-energy agents that die, energies near the cap, carried reactants and catalysts so REACT fires,
catalysed and endothermic reactions, hot cells so activation thresholds are crossed, sources on rock, a large start
tick (exercises the high word of the tick in rng.agent_order and int64 source periods), dead agents in the world
and fewer reactions/sources than the layout maxima (exercises padding).

Draws use numpy's PCG64 seeded from `seed` (test fixtures only; worlds of record come from `crucible6.gen`).
"""
from __future__ import annotations

import itertools

import numpy as np

from .. import schema
from ..config import WorldConfig


def _chemistry(cfg: WorldConfig, g: np.random.Generator, n_reactions: int):
    ch = cfg.chemistry
    NA, K = ch.n_atoms, ch.n_species
    atom_e = g.integers(1, ch.atom_energy_max + 1, NA)
    atom_m = g.integers(1, 11, NA)
    comps = []
    for _ in range(10_000):
        if len(comps) == K:
            break
        size = int(g.integers(1, ch.max_atoms_per_species + 1))
        c = tuple(np.bincount(g.integers(0, NA, size), minlength=NA))
        if c not in comps:
            comps.append(c)
    if len(comps) < K:
        raise ValueError("cannot draw K distinct compositions for this budget")
    comp = np.asarray(comps, dtype=np.int64)
    bond = g.integers(-ch.bond_energy_max, ch.bond_energy_max + 1, K)
    mu = comp @ atom_e + bond
    mu = mu - min(0, int(mu.min()) - 1)
    mass = comp @ atom_m
    # sides: 1..2 distinct species, coefficients 1..max_coeff
    sides = []
    for n in (1, 2):
        for ks in itertools.combinations(range(K), n):
            for cs in itertools.product(range(1, ch.max_coeff + 1), repeat=n):
                v = np.zeros(K, dtype=np.int64)
                v[list(ks)] = cs
                sides.append(v)
    cand = [(r, p) for r in sides for p in sides
            if not np.array_equal(r, p) and np.array_equal(r @ comp, p @ comp)]
    pick = g.permutation(len(cand))[:n_reactions] if cand else []
    rx = [cand[i] for i in pick]
    R = len(rx)
    reac = np.asarray([r for r, _ in rx], dtype=np.int32).reshape(R, K)
    prod = np.asarray([p for _, p in rx], dtype=np.int32).reshape(R, K)
    catalyst = np.full(R, -1, dtype=np.int32)
    for r in range(R):
        free = [k for k in range(K) if reac[r, k] == 0 and prod[r, k] == 0]
        if free and g.random() < 0.5:
            catalyst[r] = free[int(g.integers(len(free)))]
    delta_e = (reac.astype(np.int64) @ mu - prod.astype(np.int64) @ mu).astype(np.int32)
    return {
        "species_comp": comp.astype(np.int32),
        "species_mu": mu.astype(np.int32),
        "species_mass": mass.astype(np.int32),
        "species_cond": g.integers(0, 5, K).astype(np.int32),
        "species_mobility": g.choice(np.array([0, 0, 1, 2]), K).astype(np.int32),
        "rx_reactants": reac,
        "rx_products": prod,
        "rx_activation": g.integers(0, ch.activation_max + 1, R).astype(np.int32),
        "rx_catalyst": catalyst,
        "rx_delta_e": delta_e,
    }


def stress_world(cfg: WorldConfig, seed: int, full: bool = False):
    """(params, state0) for a stress world. full=True uses exactly the layout maxima for R and S."""
    g = np.random.default_rng([0xC6, 0x4A, int(seed)])
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, NA = cfg.chemistry.n_species, cfg.chemistry.n_atoms
    Rm, Sm = cfg.chemistry.n_reactions, cfg.n_sources
    R_req = Rm if (full or Rm == 0) else int(g.integers(max(1, Rm // 2), Rm + 1))
    p = {"seed": np.uint32(g.integers(0, 2**32))}
    p.update(_chemistry(cfg, g, R_req))
    p["terrain_cond"] = np.asarray([8, 1, 12], dtype=np.int32)

    terrain = np.where(g.random((H, W)) < 0.6, schema.TERRAIN_SOIL, schema.TERRAIN_FLOOR).astype(np.int32)
    terrain[g.random((H, W)) < cfg.rock_fraction] = schema.TERRAIN_ROCK
    band = (np.arange(H)[:, None] + np.arange(W)[None, :] * 0 + int(g.integers(H))) % H < max(1, H // 3)
    p["sun"] = np.where(band, g.integers(1, cfg.sun_max + 1, (H, W)), 0).astype(np.int32)

    S = Sm if (full or Sm == 0) else int(g.integers(max(1, Sm // 2), Sm + 1))
    ys, xs = g.integers(0, H, S), g.integers(0, W, S)
    p["src_species"] = g.integers(0, K, S).astype(np.int32)
    p["src_y"], p["src_x"] = ys.astype(np.int32), xs.astype(np.int32)
    hi = cfg.source_period_range[1]
    p["src_period"] = g.integers(1, hi + 1, S).astype(np.int32)
    p["src_phase"] = g.integers(0, hi, S).astype(np.int32)

    matter = np.zeros((H, W, K), dtype=np.int32)
    dep = (g.random((H, W)) < 0.35) & (terrain != schema.TERRAIN_ROCK)
    matter[dep] = g.integers(0, cfg.deposit_max + 1, (int(dep.sum()), K))
    # heavy (solid) cells
    heavy = (g.random((H, W)) < 0.06) & (terrain != schema.TERRAIN_ROCK)
    mass = p["species_mass"].astype(np.int64)
    k_heavy = int(np.argmax(mass))
    matter[heavy, k_heavy] += int(-(-cfg.solid_mass // int(mass[k_heavy]))) + g.integers(0, 3, int(heavy.sum()))
    # near-solid cells (one RELEASE away from solid)
    near = (g.random((H, W)) < 0.04) & (terrain != schema.TERRAIN_ROCK) & ~heavy
    k_light = int(np.argmin(mass))
    base = matter[near].astype(np.int64) @ mass
    need = np.maximum(0, (cfg.solid_mass - 1 - base) // int(mass[k_light]))
    matter[near, k_light] += need.astype(np.int32)
    heat = g.integers(0, 120, (H, W)).astype(np.int32)
    hot = g.random((H, W)) < 0.1
    heat[hot] += g.integers(100, 2000, int(hot.sum())).astype(np.int32)

    # agents: clustered on passable non-solid distinct cells (movement conflicts), a few dead
    solid = (terrain == schema.TERRAIN_ROCK) | (matter.astype(np.int64) @ mass >= cfg.solid_mass)
    box = max(3, int(np.ceil(np.sqrt(A * 2.5))))
    cy, cx = int(g.integers(0, max(1, H - box))), int(g.integers(0, max(1, W - box)))
    cells = [(y, x) for y in range(cy, min(H, cy + box)) for x in range(cx, min(W, cx + box)) if not solid[y, x]]
    if len(cells) < A:
        cells = [(y, x) for y in range(H) for x in range(W) if not solid[y, x]]
    pick = g.permutation(len(cells))[:A]
    pos = np.asarray([cells[i] for i in pick], dtype=np.int32).reshape(A, 2)
    alive = np.ones(A, dtype=np.int32)
    energy = np.empty(A, dtype=np.int32)
    for i in range(A):
        u = g.random()
        energy[i] = (g.integers(1, 25) if u < 0.35 else
                     g.integers(cfg.agent_energy_cap - 40, cfg.agent_energy_cap + 1) if u < 0.55 else
                     g.integers(50, 600))
    n_dead = int(g.integers(0, max(1, A // 4) + 1))
    for i in g.permutation(A)[:n_dead]:
        alive[i] = 0
        energy[i] = 0
        if g.random() < 0.5:            # a dead body may share a cell with someone (dead agents do not occupy)
            pos[i] = pos[int(g.integers(A))]
    carry = np.zeros((A, K), dtype=np.int32)
    for i in range(A):
        if alive[i] and p["rx_reactants"].shape[0]:
            r = int(g.integers(p["rx_reactants"].shape[0]))
            carry[i] += p["rx_reactants"][r] * int(g.integers(1, 3))
            if p["rx_catalyst"][r] >= 0:
                carry[i, p["rx_catalyst"][r]] += 1
            extra = g.integers(0, 3, K)
            carry[i] += extra.astype(np.int32)
            while carry[i].sum() > cfg.carry_cap:
                carry[i, int(np.argmax(carry[i]))] -= 1
    tick = np.int64(int(g.choice([0, 7, 2**32 - 3, 2**33 + 11])))
    st = {
        "tick": tick,
        "cell_terrain": terrain,
        "cell_matter": matter,
        "cell_heat": heat,
        "agent_alive": alive,
        "agent_pos": pos,
        "agent_dir": g.integers(0, 4, A).astype(np.int32),
        "agent_energy": energy,
        "agent_carry": carry,
        "agent_signal": np.zeros(A, dtype=np.int32),
        "agent_last_action": np.zeros(A, dtype=np.int32),
        "agent_last_ok": np.ones(A, dtype=np.int32),
        "agent_last_denergy": np.zeros(A, dtype=np.int32),
        "agent_age": g.integers(0, 50, A).astype(np.int32),
        "ledger_energy_in": np.int64(g.integers(0, 10**6)),
        "ledger_energy_out": np.int64(g.integers(0, 10**6)),
        "ledger_atoms_in": g.integers(0, 1000, NA).astype(np.int64),
        "ledger_atoms_out": np.zeros(NA, dtype=np.int64),
    }
    R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
    from .m2spec import v1_cfg
    params = {name: np.asarray(np.asarray(p[name]).astype(dt), order="C") for name, dt, _ in
              schema.param_fields(v1_cfg(cfg), R, S)}              # v1 fields (stress_world_v2 adds the v2 ones)
    return params, st


def stress_actions(cfg: WorldConfig, g: np.random.Generator, n_ticks: int) -> np.ndarray:
    """int32[T, A] random v1 actions weighted towards interacting types (MOVE, GRASP/RELEASE, REACT, APPLY_HEAT)."""
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    n = schema.v1_n_actions(cfg)
    w = np.ones(n)
    w[schema.A_MOVE] = 6.0
    w[schema.A_TURN_L] = w[schema.A_TURN_R] = 2.0
    w[4:4 + 2 * K] = 0.8
    w[schema.a_react(cfg)] = 4.0
    w[schema.a_heat(cfg)] = 1.5
    w[schema.a_emit(cfg, 0):] = 0.5
    w /= w.sum()
    return g.choice(n, size=(n_ticks, cfg.n_agents), p=w).astype(np.int32)


def crowd(cfg: WorldConfig, params: dict, state: dict, seed: int) -> dict:
    """Copy of `state` with the alive agents packed into the most compact window of passable non-solid cells (so
    MOVEs conflict within a tick) and a third of them given little energy (so they die). Keeps the state valid:
    distinct cells, never on ROCK or solid matter."""
    g = np.random.default_rng([0xC6, 0xC0, int(seed)])
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    mass = params["species_mass"].astype(np.int64)
    free = (s["cell_terrain"] != schema.TERRAIN_ROCK) & ((s["cell_matter"].astype(np.int64) @ mass) < cfg.solid_mass)
    alive = np.flatnonzero(s["agent_alive"] == 1)
    for box in range(int(np.ceil(np.sqrt(len(alive) * 1.6))), max(H, W) + 1):
        starts = [(y, x) for y in range(0, H - box + 1) for x in range(0, W - box + 1)
                  if free[y:y + box, x:x + box].sum() >= len(alive)]
        if starts:
            y0, x0 = starts[int(g.integers(len(starts)))]
            cells = [(y, x) for y in range(y0, y0 + box) for x in range(x0, x0 + box) if free[y, x]]
            break
    pick = g.permutation(len(cells))[:len(alive)]
    for j, i in enumerate(alive):
        s["agent_pos"][i] = cells[pick[j]]
        if g.random() < 0.33:
            s["agent_energy"][i] = int(g.integers(1, 30))
    return s


# ---------------------------------------------------------------- v2 stress worlds (contract v2; see m2spec)
def stress_world_v2(cfg, seed: int, full: bool = False):
    """(params, state0) for a v2 world: the v1 stress world plus v2 params (drawn in the contract's ranges, biased so
    that bonding, excitation, contact conduction, inhibition, ex-coupled reactions and melting occur) and a v2 state
    with pre-built bonded structures, excited/refractory cells and marks near the agents. Matter is lighter than in
    v1 stress worlds so that components are pushable (push_force)."""
    from . import m2spec
    m2 = m2spec.m2_of(cfg)
    base_cfg = cfg
    p, s = stress_world(base_cfg, seed, full=full)
    g = np.random.default_rng([0xC6, 0x42, int(seed)])
    H, W = cfg.height, cfg.width
    K = cfg.chemistry.n_species
    R = p["rx_reactants"].shape[0]
    terrain = s["cell_terrain"]
    # lighter matter: most deposit cells hold 1-6 units in total
    m = s["cell_matter"].copy()
    light = (g.random((H, W)) < 0.8) & (terrain != schema.TERRAIN_ROCK)
    m[light] = np.minimum(m[light], g.integers(0, 3, (int(light.sum()), K)))
    extra = (g.random((H, W)) < 0.25) & (terrain != schema.TERRAIN_ROCK)
    m[extra, g.integers(0, K)] += g.integers(1, 4, int(extra.sum())).astype(np.int32)
    s["cell_matter"] = m.astype(np.int32)

    def pick(prob, lo, hi, size):
        v = g.integers(lo, hi + 1, size)
        return np.where(g.random(size) < prob, v, 0).astype(np.int32)

    p["species_bond_aff"] = pick(0.75, 1, 3, K)
    p["species_excit"] = pick(0.6, 1, 3, K)
    p["species_inhib"] = pick(0.34, 1, 3, K)
    p["species_econd"] = pick(0.5, 1, 3, K)
    p["species_excitability"] = g.integers(-2, 3, K).astype(np.int32)
    p["rx_ex_drop"] = pick(0.5, 1, cfg.chemistry.activation_max, R)
    from .. import law                                    # L15: generated conditions (all-NOP rows when off)
    p["rx_cond"] = (law.generate(cfg, int(seed), R) if law.conditions_enabled(cfg)
                    else law.empty(R, law.budget_of(cfg).length)).astype(np.int32)
    scal = {"bond_threshold": (2, 6), "bond_melt_heat": (150, 400), "ex_min": (1, 4), "ih_min": (2, 5),
            "ex_threshold_base": (2, 3), "ex_refractory": (1, 3), "ex_energy": (1, 4), "ex_fire_heat": (128, 320),
            "econd_min": (1, 4)}
    for k, (lo, hi) in scal.items():
        p[k] = np.int32(g.integers(lo, hi + 1))
    p["vm_material"] = np.int32(-1)

    # pre-built bonds between valid neighbouring cells (no border bonds), excitation and marks
    hold = s["cell_matter"].sum(-1) > 0
    aff = (np.minimum(s["cell_matter"], 3).astype(np.int64) @ p["species_bond_aff"].astype(np.int64))
    bond = np.zeros((H, W, 2), np.int32)
    for ch, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
        nb_hold = np.zeros((H, W), bool)
        nb_aff = np.zeros((H, W), np.int64)
        nb_hold[:H - dy, :W - dx] = hold[dy:, dx:]
        nb_aff[:H - dy, :W - dx] = aff[dy:, dx:]
        ok = hold & nb_hold & (aff + nb_aff >= int(p["bond_threshold"])) & (g.random((H, W)) < 0.3)
        bond[..., ch] = np.where(ok, g.integers(1, m2.bond_max + 1, (H, W)), 0)
    bond[:, W - 1, 0] = 0
    bond[H - 1, :, 1] = 0
    s["cell_bond"] = bond if m2.bonds else np.zeros_like(bond)
    exv = np.minimum(s["cell_matter"], 3).astype(np.int64) @ p["species_excit"].astype(np.int64)
    excitable = (terrain != schema.TERRAIN_ROCK) & (exv >= int(p["ex_min"])) & hold
    e = np.zeros((H, W), np.int32)
    u = g.random((H, W))
    e[excitable & (u < 0.15)] = 1
    e[excitable & (u >= 0.15) & (u < 0.25)] = -int(g.integers(1, int(p["ex_refractory"]) + 1))
    s["cell_excite"] = e if m2.excitation else np.zeros_like(e)
    mk = np.where(hold & (g.random((H, W)) < 0.1), g.integers(1, m2.n_marks + 1, (H, W)), 0).astype(np.int32)
    s["cell_mark"] = mk if m2.marks else np.zeros_like(mk)
    s["cell_heat"] = (s["cell_heat"] + np.where(g.random((H, W)) < 0.15, g.integers(100, 400, (H, W)), 0)
                      ).astype(np.int32)
    base = m2spec.v2_cfg(cfg)                      # v2 fields only (stress_world_v3 adds the v3 ones)
    fields = [n for n, _, _ in m2spec.param_fields(base, R, p["src_y"].shape[0])]
    return {k: p[k] for k in fields}, {k: s[k] for k, _, _ in m2spec.state_fields(base)}


def stress_actions_v2(cfg, g: np.random.Generator, n_ticks: int) -> np.ndarray:
    """int32[T, A] construction-biased random actions for v2 worlds (random actions rarely build)."""
    from . import m2spec
    n = m2spec.n_actions(m2spec.v2_cfg(cfg))                # v2 ids only
    b = m2spec.v1_n_actions(cfg)
    K = cfg.chemistry.n_species
    w = np.ones(n)
    w[schema.A_MOVE] = 4.0
    w[schema.A_TURN_L] = w[schema.A_TURN_R] = 2.0
    w[4:4 + 2 * K] = 0.5
    w[schema.a_react(cfg)] = 2.0
    w[schema.a_emit(cfg, 0):b] = 0.2
    w[m2spec.a_attach(cfg, 0):m2spec.a_attach(cfg, 0) + 3] = 4.0
    w[m2spec.a_detach(cfg, 0):m2spec.a_detach(cfg, 0) + 3] = 1.5
    w[m2spec.a_push(cfg)] = 5.0
    w[m2spec.a_activate(cfg)] = 4.0
    w[m2spec.a_mark(cfg, 0):m2spec.a_mark(cfg, 0) + m2spec.m2_of(cfg).n_marks + 1] = 0.6
    w[m2spec.a_exec(cfg)] = 0.3
    w /= w.sum()
    return g.choice(n, size=(n_ticks, cfg.n_agents), p=w).astype(np.int32)


# ---------------------------------------------------------------- v3 stress worlds (contract v3; see m3spec)
def stress_world_v3(cfg, seed: int, full: bool = False):
    """(params, state0) for a v3-on-v2 world: the v2 stress world (bonded structures, excitation, conditions) plus
    v3 params (profiles per slot, profile species masks) and v3 state; agents clustered (TRANSFER needs an agent on
    the front cell, pooled PUSH needs several agents behind one structure) and some heavy bonded blocks that need
    pooled force (> push_force)."""
    from . import m2spec, m3spec
    m3 = m3spec.m3_of(cfg)
    p, s = stress_world_v2(cfg, seed, full=full)
    g = np.random.default_rng([0xC6, 0x43, int(seed)])
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    nP = len(m3.profiles)
    p["agent_profile"] = (np.asarray(m3.agent_profile, np.int32) if m3.agent_profile is not None
                          else g.integers(0, nP, A).astype(np.int32))
    mask = np.ones((nP, K), np.int32)                     # 4.1: None = all species, tuple = those, "draw" = drawn
    for q, pr in enumerate(m3.profiles):
        sv = pr.species_visible
        if isinstance(sv, (tuple, list)):
            mask[q] = np.isin(np.arange(K), sv).astype(np.int32)
        elif sv == "draw":
            mask[q] = (g.random(K) < 0.6).astype(np.int32)
    p["profile_species_mask"] = mask
    # heavy bonded 2-cell blocks (mass > push_force, <= 2 * push_force): pooled pushes needed
    m2 = m2spec.m2_of(cfg)
    mass = p["species_mass"].astype(np.int64)
    kh = int(np.argmax(mass))
    blocks = []
    for _ in range(max(1, (H * W) // 128)):
        y, x = int(g.integers(2, H - 3)), int(g.integers(1, W - 3))
        if (s["cell_terrain"][y - 1:y + 2, x:x + 2] == schema.TERRAIN_ROCK).any():
            continue
        per_cell = int(g.integers(m2.push_force // 2 + 1, m2.push_force + 1))      # block mass in (F, 2F]
        units = max(1, -(-per_cell // int(mass[kh])))
        s["cell_matter"][y, x:x + 2] = 0
        s["cell_matter"][y, x:x + 2, kh] = units
        s["cell_bond"][y, x, 0] = 1 if m2.bonds else 0
        s["cell_bond"][y - 1:y + 2, x - 1:x + 2, :] = np.where(
            (np.arange(3)[:, None, None] == 1) & (np.arange(3)[None, :, None] == 1) & (np.arange(2) == 0),
            s["cell_bond"][y - 1:y + 2, x - 1:x + 2, :], 0)                        # isolate the block
        s["cell_bond"][y, x + 1, :] = 0
        s["cell_bond"][y, x, 1] = 0
        s["cell_excite"][y, x:x + 2] = 0
        s["cell_mark"][y, x:x + 2] = 0
        for cy in (y - 1, y + 1):                                                  # pushers' and destination row
            s["cell_matter"][cy, x:x + 2] = 0
            s["cell_bond"][cy, x:x + 2] = 0
            s["cell_excite"][cy, x:x + 2] = 0
            s["cell_mark"][cy, x:x + 2] = 0
        s["cell_bond"][y - 1, x - 1, 0] = 0
        s["cell_bond"][y + 1, x - 1, 0] = 0
        s["cell_bond"][y, x - 1, 0] = 0
        blocks.append((y, x))
    if blocks and A >= 2 and m2.push:                       # two agents side by side, both facing one block
        y, x = blocks[0]
        occupied = {tuple(v) for v in s["agent_pos"][2:]}
        if (y - 1, x) not in occupied and (y - 1, x + 1) not in occupied:
            s["agent_pos"][0] = (y - 1, x)
            s["agent_pos"][1] = (y - 1, x + 1)
            s["agent_dir"][0:2] = 2
            s["agent_alive"][0:2] = 1
            s["agent_energy"][0:2] = np.maximum(s["agent_energy"][0:2], 200)
    st = dict(s)
    st["agent_utter"] = np.zeros((A, m3spec.bandwidth(cfg)), np.int32)
    st["agent_recv_energy"] = np.zeros(A, np.int32)
    st["agent_recv_units"] = np.zeros(A, np.int32)
    st["agent_respawn"] = np.zeros(A, np.int32)
    R, S = p["rx_reactants"].shape[0], p["src_y"].shape[0]
    return ({k: p[k] for k, _, _ in m3spec.param_fields(cfg, R, S)},
            {k: st[k] for k, _, _ in m3spec.state_fields(cfg)})


def stress_actions_v3(cfg, g: np.random.Generator, n_ticks: int):
    """(actions int32[T, A], utter int32[T, A, Bw] or None): communication- and interaction-heavy random actions
    (TRANSFER_M/E, PUSH, MOVE/TURN weighted up; v2 construction actions kept) and random utterances (about half the
    symbols silent) for parallel-channel worlds."""
    from . import m3spec
    n = m3spec.n_actions(cfg)
    base = m3spec.base_n_actions(cfg)
    K = cfg.chemistry.n_species
    w = np.zeros(n)
    w[:base] = _v2_weights(cfg)
    w[base:base + K] = 1.2
    w[base + K] = 2.5
    w /= w.sum()
    A = cfg.n_agents
    acts = g.choice(n, size=(n_ticks, A), p=w).astype(np.int32)
    joint = g.random(n_ticks)                               # coordination bias: everyone does the same thing
    from . import m2spec
    joint[0] = 0.0                                          # tick 0: joint PUSH (the placed pusher pair)
    acts[joint < 0.12] = m2spec.a_push(cfg)
    acts[(joint >= 0.12) & (joint < 0.18)] = base + K       # TRANSFER_E
    B = m3spec.bandwidth(cfg)
    if B == 0:
        return acts, None
    utter = g.integers(1, cfg.n_symbols + 1, (n_ticks, A, B)).astype(np.int32)
    utter[g.random((n_ticks, A, B)) < 0.5] = 0
    return acts, utter


def _v2_weights(cfg) -> np.ndarray:
    """The v2 construction-biased action weights over the base ids (unnormalised)."""
    from . import m2spec
    n = m2spec.n_actions(m2spec.v2_cfg(cfg))                # v2 ids only (schema counts v3 ids on v3 configs)
    b = m2spec.v1_n_actions(cfg)
    K = cfg.chemistry.n_species
    w = np.ones(n)
    w[schema.A_MOVE] = 4.0
    w[schema.A_TURN_L] = w[schema.A_TURN_R] = 2.0
    w[4:4 + 2 * K] = 0.5
    w[schema.a_react(cfg)] = 2.0
    w[schema.a_emit(cfg, 0):b] = 0.2
    w[m2spec.a_attach(cfg, 0):m2spec.a_attach(cfg, 0) + 3] = 3.0
    w[m2spec.a_detach(cfg, 0):m2spec.a_detach(cfg, 0) + 3] = 1.0
    w[m2spec.a_push(cfg)] = 6.0
    w[m2spec.a_activate(cfg)] = 3.0
    w[m2spec.a_mark(cfg, 0):m2spec.a_mark(cfg, 0) + m2spec.m2_of(cfg).n_marks + 1] = 0.6
    w[m2spec.a_exec(cfg)] = 0.3
    return w


# ---------------------------------------------------------------- v4 stress worlds (contract v4; see m4spec)
def stress_world_v4(cfg, seed: int, full: bool = False):
    """(params, state0) for a v4 world: the v3 stress world of the v3 base (bonded structures and heavy blocks with a
    pusher pair, so pooled and single PUSH move records; excitation, marks, conditions) plus v4 state that exercises
    the contract from tick 0: records on about 60% of the non-ROCK matter cells (every bonded cell carries one) and
    on single units next to alive agents (a GRASP empties them, so 5.7 clears records), partly filled speech buffers
    for alive agents (so INSCRIBE writes symbols), and stale readings / reads (the transition must reset them). v4
    adds no params."""
    from . import m4spec
    base = m4spec.v3_cfg(cfg)
    p, s = stress_world_v3(base, seed, full=full)
    g = np.random.default_rng([0xC6, 0x44, int(seed)])
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    S, L, Q = cfg.n_symbols, m4spec.record_len(cfg), m4spec.n_quantities(cfg)
    FB = m4spec.speech_frames(cfg) * m4spec.speech_bandwidth(cfg)
    # fragile records: single units on free unbonded cells next to alive agents (a GRASP empties the cell and 5.7
    # clears its record)
    deg0 = s["cell_bond"].sum(axis=-1).copy()
    deg0[:, 1:] += s["cell_bond"][:, :-1, 0]
    deg0[1:, :] += s["cell_bond"][:-1, :, 1]
    for i in np.flatnonzero(s["agent_alive"] == 1):
        y0, x0 = (int(v) for v in s["agent_pos"][i])
        for dy, dx in schema.DIRS:
            y, x = y0 + dy, x0 + dx
            if (0 <= y < H and 0 <= x < W and s["cell_terrain"][y, x] != schema.TERRAIN_ROCK and deg0[y, x] == 0
                    and s["cell_excite"][y, x] == 0 and g.random() < 0.5):
                s["cell_matter"][y, x] = 0
                s["cell_matter"][y, x, int(g.integers(0, cfg.chemistry.n_species))] = 1
    hold = (s["cell_matter"].sum(axis=-1) > 0) & (s["cell_terrain"] != schema.TERRAIN_ROCK)
    deg = s["cell_bond"].sum(axis=-1).copy()
    deg[:, 1:] += s["cell_bond"][:, :-1, 0]
    deg[1:, :] += s["cell_bond"][:-1, :, 1]
    sym = g.integers(1, S + 1, (H, W, L))
    sym[g.random((H, W, L)) < 0.35] = 0
    on = hold & ((g.random((H, W)) < 0.6) | (deg > 0))
    rec = np.where(on[:, :, None], sym, 0).astype(np.int32)
    speech = g.integers(1, S + 1, (A, L))
    speech[g.random((A, L)) < 0.4] = 0
    speech[:, FB:] = 0
    speech[s["agent_alive"] == 0] = 0
    reading = np.stack([g.integers(0, Q + 2, A), g.integers(-50, 500, A)], axis=1)
    read = g.integers(0, S + 1, (A, L))
    st = dict(s)
    st["agent_reading"] = reading.astype(np.int32)
    st["agent_speech"] = speech.astype(np.int32)
    st["agent_read"] = read.astype(np.int32)
    st["cell_record"] = rec
    return p, {k: st[k] for k, _, _ in m4spec.state_fields(cfg)}


def stress_actions_v4(cfg, g: np.random.Generator, n_ticks: int):
    """(actions int32[T, A], utter int32[T, A, Bw] or None): the v3 stress actions of the v3 base (joint PUSH ticks,
    TRANSFER, construction, utterances) with about 30% of the slots replaced by v4 actions (MEASURE(q) for every q,
    INSCRIBE, READ, VERIFY) and 8% by GRASP, joint INSCRIBE / READ ticks, and in emit mode extra EMITs (the FIFO's
    frames)."""
    from . import m2spec, m4spec
    acts, utter = stress_actions_v3(m4spec.v3_cfg(cfg), g, n_ticks)
    T, A = acts.shape
    d, Q = m4spec.v3_n_actions(cfg), m4spec.n_quantities(cfg)
    u = g.random((T, A))
    v4 = np.where(u < 0.15, d + g.integers(0, Q, (T, A)),                       # MEASURE(q)
                  np.where(u < 0.23, d + Q, np.where(u < 0.29, d + Q + 1, d + Q + 2)))   # INSCRIBE, READ, VERIFY
    pick = (u < 0.30) & (acts != m2spec.a_push(cfg))
    acts = np.where(pick, v4, acts)
    K = cfg.chemistry.n_species
    grasp = (u >= 0.30) & (u < 0.38) & (acts != m2spec.a_push(cfg))     # GRASP empties fragile record cells
    acts = np.where(grasp, 4 + g.integers(0, K, (T, A)), acts)
    joint = g.random(T)
    joint[0] = 1.0                                          # keep tick 0's joint PUSH (the placed pusher pair)
    acts[(joint < 0.04)] = d + Q                            # joint INSCRIBE
    acts[(joint >= 0.04) & (joint < 0.08)] = d + Q + 1      # joint READ
    if utter is None:                                       # emit mode: frames are EMIT symbols
        e0 = schema.a_emit(cfg, 0)
        em = (g.random((T, A)) < 0.15) & (acts < d) & (acts != m2spec.a_push(cfg))
        acts = np.where(em, e0 + g.integers(0, cfg.n_symbols, (T, A)), acts)
    return acts.astype(np.int32), utter
