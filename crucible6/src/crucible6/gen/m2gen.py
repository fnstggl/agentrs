"""Generation of the v2 hidden params (INTERFACE_CONTRACTS_v2 sections 3.2 and 4, rulings L1 and L6).

New draws use new phases (PHASE_M2_*), so every v1 param of a v2 world equals the v1 world's with the same seed.
Each species / reaction consumes a fixed number of draws whatever the toggles, so toggling a layer never shifts
another layer's laws.
"""
from __future__ import annotations

import numpy as np

from .. import rng
from .draws import PHASE_M2_REACTIONS, PHASE_M2_SCALARS, PHASE_M2_SPECIES, PHASE_M2_VM, Draws
from .schema2 import m2_of


def _maybe(d: Draws, p: float, lo: int, hi: int) -> int:
    """lo..hi with probability p, else 0 (always two draws)."""
    hit = d.chance(p)
    v = d.between(lo, hi)
    return v if hit else 0


def generate_m2(cfg, seed: int, chem: dict) -> dict:
    """v2 hidden params of a world: per-species bond affinity, excitability gate, inhibition, contact conductance and
    threshold modifier (L6); per-reaction excitation drop; scalar laws; vm_material."""
    m2 = m2_of(cfg)
    K = cfg.chemistry.n_species
    R = int(chem["rx_reactants"].shape[0])
    d = Draws(seed, rng.STREAM_GEN, PHASE_M2_SPECIES)
    aff, excit, inhib, econd, xab = [], [], [], [], []
    for _ in range(K):
        aff.append(_maybe(d, m2.p_bondable, 1, m2.bond_aff_max))
        excit.append(_maybe(d, m2.p_excitable, 1, 3))
        inhib.append(_maybe(d, m2.p_inhibitor, 1, 3))
        ec = _maybe(d, m2.p_econd, 1, 3)
        econd.append(ec if m2.contact_conduction else 0)
        xab.append(_maybe(d, m2.p_excitability, *m2.excitability_range))
    d = Draws(seed, rng.STREAM_GEN, PHASE_M2_REACTIONS)
    drop = [_maybe(d, m2.p_ex_sensitive, 1, max(1, cfg.chemistry.activation_max)) for _ in range(R)]
    d = Draws(seed, rng.STREAM_GEN, PHASE_M2_SCALARS)
    scalars = {
        "bond_threshold": d.between(*m2.bond_threshold_range),
        "bond_melt_heat": d.between(*m2.bond_melt_range),
        "ex_min": d.between(*m2.ex_min_range),
        "ih_min": d.between(*m2.ih_min_range),
        "ex_threshold_base": d.between(*m2.ex_threshold_base_range),
        "ex_refractory": d.between(*m2.ex_refractory_range),
        "ex_energy": d.between(*m2.ex_energy_range),
        "ex_fire_heat": d.between(*m2.ex_fire_heat_range),
        "econd_min": d.between(*m2.econd_min_range),
    }
    d = Draws(seed, rng.STREAM_GEN, PHASE_M2_VM)
    vm_material = -1
    if m2.vm and m2.vm_bootstrap == "material":
        products = sorted({int(k) for k in np.flatnonzero(chem["rx_products"].sum(axis=0))})
        pool = products if products else list(range(K))
        vm_material = pool[d.below(len(pool))]
    as32 = lambda v: np.asarray(v, dtype=np.int32)
    out = {"species_bond_aff": as32(aff), "species_excit": as32(excit), "species_inhib": as32(inhib),
           "species_econd": as32(econd), "species_excitability": as32(xab), "rx_ex_drop": as32(drop).reshape(R)}
    out.update({k: np.int32(v) for k, v in scalars.items()})
    out["vm_material"] = np.int32(vm_material)
    return out


def cell_compositions(species: list[int], max_units: int = 3, max_species: int = 2):
    """Every composition over `species` with at most `max_species` distinct species of 1..max_units units each, as
    count vectors {species: units} (section 4 admission (m2))."""
    out = []
    for i, a in enumerate(species):
        for na in range(1, max_units + 1):
            out.append({a: na})
            if max_species >= 2:
                for b in species[i + 1:]:
                    for nb in range(1, max_units + 1):
                        out.append({a: na, b: nb})
    return out


def composition_props(params: dict, comp: dict) -> dict:
    """Saturated composition sums of one cell content (aff, exv, ihv, ecv, xab) and its L6 firing threshold."""
    def tot(name):
        return sum(int(params[name][k]) * min(n, 3) for k, n in comp.items())
    props = {"aff": tot("species_bond_aff"), "exv": tot("species_excit"), "ihv": tot("species_inhib"),
             "ecv": tot("species_econd"), "xab": tot("species_excitability")}
    props["th"] = max(1, int(params["ex_threshold_base"]) - props["xab"])
    props["excitable"] = props["exv"] >= int(params["ex_min"])
    props["inhibitory"] = props["ihv"] >= int(params["ih_min"])
    return props
