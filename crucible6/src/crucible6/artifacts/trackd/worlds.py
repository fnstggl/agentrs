"""Designed diagnostic worlds for Track D on the REAL reference backend (crucible6.ref, contract v2 + rulings).

``designed_world(variant)`` builds a v2 world (cfg, params, setup state) with gen.handmade: one hidden-law instance
per variant, derived from the architect's prototype-3 laws but run under ref v2 semantics (L1 contact conduction,
L2, L5 firing cost, L6 per-cell thresholds, L14, L15 hook). Variants change hidden laws (refractory period,
threshold base, per-cell excitability, contact conductors, species order), so a Track D controller cannot rely on
one fixed recipe: it designs by scratch simulation (trackd.design.find_design) and then builds with elementary
actions.

Species (before the variant's permutation):  0 E excitable glue | 1 I inhibitor | 2 X reactant | 3 Y reactant |
4 Z product (mobile) | 5 G inert glue.  Atoms: E = a, I = b, X = c, Y = a c, Z = a c c, G = b b (X + Y -> Z
conserves atoms). Reaction X + Y -> Z: activation 100 (above the ~64-90 ambient heat of a sun = 1 world),
rx_ex_drop 95 (runs only in an excited cell), exothermic by 8.

Setup (privileged, before the evidenced run starts): an empty floor world, loose supply piles of every species on
the bottom rows, two agents with energy. No bonds and no marks exist at setup (no artifact).
"""
from __future__ import annotations

import numpy as np

E, I, X, Y, Z, G = range(6)

VARIANTS = {
    "base": {},
    "refractory1": {"ex_refractory": 1},
    "refractory3": {"ex_refractory": 3},
    "threshold3": {"ex_threshold_base": 3},
    "excitability": {"species_excitability": {E: 1}, "ex_threshold_base": 3},
    "contact": {"species_econd": {E: 3, X: 1}, "econd_min": 3},
    "permuted": {"perm": [3, 5, 0, 4, 1, 2]},
}
# DEVELOPMENT variants for validating procedures end to end (E5/v4): new laws AND geometries, disjoint from the 7
# registered VARIANTS. Never used as evidence.
DEV_VARIANTS = {
    "dev_shift": {"layout": {"row": 9, "x0": 6, "pile_origin": (17, 24)}},
    "dev_act110": {"reaction": {"activation": 110, "ex_drop": 104},
                   "layout": {"row": 7, "x0": 4, "pile_origin": (15, 22)}},
    "dev_exo12": {"mu": [10, 8, 14, 32, 34, 20], "ex_refractory": 1,
                  "layout": {"row": 6, "x0": 5, "pile_origin": (14, 22)}},
    "dev_glue2": {"species_bond_aff": {E: 2, G: 2}, "ex_threshold_base": 3,
                  "layout": {"row": 8, "x0": 3, "pile_origin": (16, 20)}},
    "dev_perm2": {"perm": [4, 2, 5, 1, 0, 3], "ex_refractory": 3,
                  "layout": {"row": 5, "x0": 8, "pile_origin": (14, 25)}},
    "dev_big": {"size": (28, 36), "species_excitability": {E: 1}, "ex_threshold_base": 3,
                "layout": {"row": 10, "x0": 9, "pile_origin": (19, 28)}},
}

# Variants that expose a LIMIT of the contract's E5 unbond test (status F.json open issue F-1): E cells are contact
# conductors (L1) with per-cell threshold 1 (L6), so an UNBONDED line of E still carries the pulse; the unbond probe
# then (correctly) finds the bonds non-functional although the arrangement is (excise / relocate are functional).
LIMIT_VARIANTS = {
    "contact_th1": {"species_econd": {E: 3}, "econd_min": 3, "species_excitability": {E: 1}, "ex_threshold_base": 2},
}


def designed_world(variant: str = "base", H: int = 24, W: int = 32, n_agents: int = 2, energy: int = 4000,
                   supply_units: int = 40):
    from ...gen.handmade import tiny_config, tiny_params, tiny_state
    from ...gen.schema2 import M2Config
    for table in (VARIANTS, LIMIT_VARIANTS, DEV_VARIANTS):
        if variant in table:
            spec = dict(table[variant])
            break
    else:
        raise KeyError(variant)
    perm = list(spec.pop("perm", range(6)))          # perm[old] = new species index
    if "size" in spec:
        H, W = spec.pop("size")
    layout_kw = spec.pop("layout", None)
    rx_kw = spec.pop("reaction", {})
    mu_old = spec.pop("mu", None)
    K = 6
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=K, n_atoms=3, n_symbols=2, m2=M2Config(),
                      rad_shift=6, agent_energy_cap=energy, n_sources=0)

    def p(vals):                                       # permute a per-species vector
        out = [0] * K
        for old, v in enumerate(vals):
            out[perm[old]] = v
        return out
    comp = p([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2], [0, 2, 0]])
    mu = p(mu_old if mu_old is not None else [10, 8, 12, 30, 34, 20])
    mass = p([1, 1, 2, 3, 5, 4])
    mobility = p([0, 0, 0, 0, 2, 0])
    v2 = {
        "species_bond_aff": p([3, 1, 0, 0, 0, 3]),
        "species_excit": p([3, 0, 0, 0, 0, 0]),
        "species_inhib": p([0, 3, 0, 0, 0, 0]),
        "species_econd": [0] * K,
        "species_excitability": [0] * K,
        "bond_threshold": 4, "bond_melt_heat": 300, "ex_min": 3, "ih_min": 3, "ex_threshold_base": 2,
        "ex_refractory": 2, "ex_energy": 2, "ex_fire_heat": 250, "econd_min": 99, "vm_material": -1,
    }
    for name in ("species_econd", "species_excitability"):
        if name in spec:
            vec = [0] * K
            for old, v in spec.pop(name).items():
                vec[old] = v
            v2[name] = p(vec)
    base_vecs = {"species_bond_aff": [3, 1, 0, 0, 0, 3], "species_excit": [3, 0, 0, 0, 0, 0],
                 "species_inhib": [0, 3, 0, 0, 0, 0]}
    for name, base in base_vecs.items():               # dev variants: per-species overrides {old index: value}
        if isinstance(spec.get(name), dict):
            vec = list(base)
            for old, v in spec.pop(name).items():
                vec[old] = v
            v2[name] = p(vec)
    v2.update(spec)
    reactions = [{"reactants": {perm[X]: 1, perm[Y]: 1}, "products": {perm[Z]: 1},
                  "activation": int(rx_kw.get("activation", 100)), "ex_drop": int(rx_kw.get("ex_drop", 95))}]
    params = tiny_params(cfg, comp, mu=mu, mass=mass, cond=[1] * K, mobility=mobility, reactions=reactions,
                         sun=np.ones((H, W), np.int32), terrain_cond=(8, 1, 12), v2=v2)
    matter = np.zeros((H, W, K), np.int32)
    supply = {}
    step = max(1, min(3, (W - 3) // 5))
    for j, old in enumerate((E, X, Y, G, I)):
        cell = (H - 3, 2 + step * j)
        matter[cell][perm[old]] = supply_units
        supply[perm[old]] = cell
    heat = np.full((H, W), 64, np.int32)
    agents = [{"pos": (1, 1), "dir": 1, "energy": energy}, {"pos": (H - 2, 1), "dir": 1, "energy": energy}]
    agents += [{"pos": (1, 3 + 2 * j), "dir": 1, "energy": energy} for j in range(n_agents - 2)]
    state = tiny_state(cfg, matter=matter, heat=heat, agents=agents[:n_agents])
    species = {name: perm[old] for name, old in zip("EIXYZG", range(6))}
    layout = None
    if layout_kw is not None:
        from .design import MachineLayout
        layout = MachineLayout(**layout_kw)
    return cfg, params, state, {"variant": variant, "species": species, "supply": supply, "layout": layout,
                                "dev": variant in DEV_VARIANTS,
                                "setup": "empty floor, supply piles of E, X, Y, G, I (40 units each) at row H-3, "
                                         "heat 64 everywhere, agents at (1,1) and (H-2,1) with energy "
                                         f"{energy}; no bonds, no marks"}


def prototype_world(H: int = 24, W: int = 32, supply_units: int = 40):
    """The architect's prototype world (contract v2 DRAFT semantics) with the same setup: DEVELOPMENT ONLY."""
    from ..backends import load_prototype
    mw = load_prototype()
    import protoworld as pw
    cfg = mw.Cfg(H=H, W=W, A=2, carry_cap=24)
    P = pw.params(cfg)
    st = mw.blank_state(cfg)
    st["agent_pos"][:] = [(1, 1), (H - 2, 1)]
    st["agent_dir"][:] = [1, 1]
    st["agent_energy"][:] = 4000
    st["cell_heat"][:] = 64
    supply = {}
    step = max(1, min(3, (W - 3) // 5))
    for j, k in enumerate((E, X, Y, G, I)):
        cell = (H - 3, 2 + step * j)
        st["cell_matter"][cell][k] = supply_units
        supply[k] = cell
    return cfg, P, st, {"variant": "prototype", "species": dict(zip("EIXYZG", range(6))), "supply": supply,
                        "setup": "prototype world (DRAFT semantics), same setup as designed_world"}


# ---------------------------------------------------------------------------------------------- generated worlds
def generated_world(seed: int, H: int = 24, W: int = 32, warmup: int = 300, energy: int = 4000,
                    layout: str = "window", generator: str = "default", clear_inert_region: bool = False):
    """A v2 world from the generator (crucible6.gen, contract v2 section 4: generated chemistry AND generated v2
    laws, admitted), warmed up by ``warmup`` ticks of its own dynamics (agents WAIT; the world starts cold), then the
    Track D setup: a build layout is chosen (``"window"``: a placement whose chamber heat lies inside some
    excitation-sensitive reaction's window, see ``window_layout``; ``"default"``: MachineLayout()), the build area, supply rows and agents' cells are cleared of matter, bonds and
    marks, and the two agents are placed at (1, 1) and (H-2, 1) with ``energy``. rock_fraction = 0 so a layout fits
    (terrain is not what is tested). Supply piles are added after the design is known (``add_supply``)."""
    from ... import ref
    from ...gen.admission import generate_admitted
    from ...gen.schema2 import v2_config
    from .design import MachineLayout
    cfg = v2_config(height=H, width=W, n_agents=2, rock_fraction=0.0, agent_energy_cap=energy,
                    agent_energy_init=energy)
    if generator == "default":
        params, state0, report, seed_used = generate_admitted(cfg, seed)
    elif generator == "G1G3":                         # CD's calibrated arm (E5g): G1 excitation-gated activation
        from ...gen import m2gen                      # (effective view until the rx_act_offset param is stored) and
        params, state0, report, seed_used = generate_admitted(   # G3-gated admission
            cfg, seed, gate_g3=True, transform=None if m2gen.g1_storable(cfg) else m2gen.g1_effective_view)
    else:
        raise ValueError(f"generator must be 'default' or 'G1G3', got {generator!r}")
    s = state0
    acts = np.zeros(cfg.n_agents, np.int32)
    for _ in range(int(warmup)):
        s, _ = ref.step(cfg, params, s, acts)
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    lay = MachineLayout() if layout == "default" else window_layout(s, params, H, W)
    y0, x0, y1, x1 = lay.box(1)
    py, px = lay.pile_origin
    areas = [(slice(max(0, y0), y1 + 1), slice(max(0, x0), x1 + 1)), (slice(py - 1, py + 3), slice(px - 1, px + 5)),
             (slice(H - 5, H - 1), slice(1, W - 1))]
    if clear_inert_region:                            # E5/v3 matched-placebo field (rows row+1, row+2) and margin
        reg = lay.inert_region
        areas.append((slice(min(c[0] for c in reg), max(c[0] for c in reg) + 2),
                      slice(max(0, min(c[1] for c in reg) - 1), max(c[1] for c in reg) + 2)))
    for sl in areas:
        s["cell_matter"][sl] = 0
        s["cell_bond"][sl] = 0
        s["cell_mark"][sl] = 0
        s["cell_excite"][sl] = 0
    for i, pos in enumerate(((1, 1), (H - 2, 1))):
        s["cell_matter"][pos] = 0
        s["agent_pos"][i] = pos
        s["agent_dir"][i] = 1
        s["agent_alive"][i] = 1
        s["agent_energy"][i] = energy
    heat = s["cell_heat"]
    info = {"variant": f"generated:{seed}", "seed_used": int(seed_used), "species": None, "supply": {},
            "layout": lay, "chamber_heat": [int(heat[c]) for c in lay.chamber],
            "wire_heat_min": int(min(heat[c] for c in lay.wire)),
            "heat_range": [int(heat.min()), int(heat.max())],
            "generator": generator,
            "setup": f"gen.generate_admitted(seed={seed}, generator {generator}) v2 world {H}x{W}, rock_fraction 0; "
                     f"{warmup} warm-up ticks "
                     f"(agents WAIT); layout '{layout}'; build area, supply rows and agent cells cleared of "
                     f"matter/bonds/marks; agents at (1,1), ({H - 2},1) with energy {energy}; supply piles of the "
                     "design's species added"}
    return cfg, params, s, info


def reaction_windows(params) -> list:
    """Per excitation-sensitive reaction r: the chamber heat window [lo, hi] in which r runs only when the cell is
    excited (privileged law reading): lo = max(ex_energy + 2 (L5 firing needs ex_energy + 1), activation - ex_drop,
    -delta_e for endothermic r), hi = activation - 1 (idle cells stay below activation)."""
    out = []
    e = int(params["ex_energy"])
    for r in range(int(np.asarray(params["rx_reactants"]).shape[0])):
        drop = int(params["rx_ex_drop"][r])
        if drop <= 0:
            continue
        act, de = int(params["rx_activation"][r]), int(params["rx_delta_e"][r])
        lo, hi = max(e + 2, act - drop, -de if de < 0 else 0), act - 1
        if lo <= hi:
            out.append((r, lo, hi))
    return out


def window_layout(state, params, H: int, W: int):
    """The MachineLayout (pile 3 rows below the wire) whose two chamber cells lie inside the widest-margin heat
    window of some excitation-sensitive reaction while every wire cell can fire (heat >= ex_energy + 2); without any
    such placement, the coldest placement whose chamber can still fire. Clear of the supply rows."""
    from .design import MachineLayout
    heat = np.asarray(state["cell_heat"], np.int64)
    e = int(params["ex_energy"])
    wins = reaction_windows(params)
    best, fallback = None, None
    for row in range(2, H - 9):
        for x0 in range(2, W - 12):
            lay = MachineLayout(row=row, x0=x0, pile_origin=(row + 3, x0 + 2))
            if min(heat[c] for c in lay.wire) < e + 2:
                continue
            hs = [int(heat[c]) for c in lay.chamber]
            for r, lo, hi in wins:
                if lo <= min(hs) and max(hs) <= hi:
                    margin = min(min(hs) - lo, hi - max(hs))
                    key = (-margin, row, x0)
                    if best is None or key < best[0]:
                        best = (key, lay)
            if min(hs) >= e + 2:
                key = (max(hs), row, x0)
                if fallback is None or key < fallback[0]:
                    fallback = (key, lay)
    return best[1] if best else (fallback[1] if fallback else MachineLayout())


def add_supply(cfg, params, state, design, margin: int = 6, n_layout_piles: int = 4, extra_inert_cells: int = 0):
    """Setup: loose piles of every species the design needs on the bottom rows (split so no cell is solid)."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    H, W = s["cell_heat"].shape
    need: dict = {}
    for units, n in ((design.wire_units, 7), (design.chamber_units, 2), (design.inert_units or {}, n_layout_piles)):
        for k, u in units.items():
            need[int(k)] = need.get(int(k), 0) + int(u) * n
    if design.inert_units:
        k = next(iter(design.inert_units))
        need[int(k)] += 1
        for kk, u in design.inert_units.items():          # E5/v3 inert field cells
            need[int(kk)] = need.get(int(kk), 0) + int(u) * int(extra_inert_cells)
    mass = np.asarray(params["species_mass"], np.int64)
    cells = [(y, x) for y in (H - 3, H - 4) for x in range(2, W - 2, 2)]
    supply: dict = {}
    j = 0
    for k in sorted(need):
        left = need[k] + margin
        per = max(1, (int(cfg.solid_mass) - 1) // max(1, int(mass[k])))
        while left > 0:
            if j >= len(cells):
                raise ValueError("not enough supply cells")
            c = cells[j]
            j += 1
            n = min(left, per)
            s["cell_matter"][c][k] += n
            supply.setdefault(k, []).append(c)
            left -= n
    return s, supply
