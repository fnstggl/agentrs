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
    spec = dict(VARIANTS[variant] if variant in VARIANTS else LIMIT_VARIANTS[variant])
    perm = list(spec.pop("perm", range(6)))          # perm[old] = new species index
    K = 6
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=K, n_atoms=3, n_symbols=2, m2=M2Config(),
                      rad_shift=6, agent_energy_cap=energy, n_sources=0)

    def p(vals):                                       # permute a per-species vector
        out = [0] * K
        for old, v in enumerate(vals):
            out[perm[old]] = v
        return out
    comp = p([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2], [0, 2, 0]])
    mu = p([10, 8, 12, 30, 34, 20])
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
    v2.update(spec)
    reactions = [{"reactants": {perm[X]: 1, perm[Y]: 1}, "products": {perm[Z]: 1}, "activation": 100,
                  "ex_drop": 95}]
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
    return cfg, params, state, {"variant": variant, "species": species, "supply": supply,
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
