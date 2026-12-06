"""Generation of the v2 hidden params (INTERFACE_CONTRACTS_v2 sections 3.2 and 4, rulings L1 and L6), and the G1
excitation-gated activation calibration (proposed ruling L17, D6-19 target E5g).

New draws use new phases (PHASE_M2_*), so every v1 param of a v2 world equals the v1 world's with the same seed.
Each species / reaction consumes a fixed number of draws whatever the toggles, so toggling a layer never shifts
another layer's laws.
"""
from __future__ import annotations

import numpy as np

from .. import law, rng, schema
from .draws import PHASE_L17, PHASE_M2_REACTIONS, PHASE_M2_SCALARS, PHASE_M2_SPECIES, PHASE_M2_VM, Draws

# G1 (proposed L17). Until the lead adds the M2Config fields (ex_gating, gated_activation_range,
# excited_activation_range) and the schema param rx_act_offset, generate() cannot store the offset and G1 stays off;
# ``g1_settings`` reads the config fields when they exist and these staged defaults otherwise.
G1_STAGED = {"ex_gating": True, "gated_activation_range": (200, 260), "excited_activation_range": (40, 100)}
OFFSET_PARAM = "rx_act_offset"


def g1_settings(m2) -> dict:
    return {k: getattr(m2, k, v) for k, v in G1_STAGED.items()}


def g1_storable(cfg) -> bool:
    """True once the schema has the rx_act_offset param (and the config the ex_gating field)."""
    return (OFFSET_PARAM in {n for n, _, _ in schema.param_fields(cfg, 1, 0)} and
            hasattr(cfg.m2, "ex_gating"))


def draw_gate(seed: int, activation, drop: list, gated_range: tuple, excited_range: tuple) -> tuple[list, list]:
    """G1 draws: per reaction two more draws in PHASE_M2_REACTIONS after the 2R excitation-drop draws (so the drop
    draws, and every other param, are unchanged). An excitation-sensitive reaction (drop > 0) gets the additive
    offset ``gated - rx_activation`` (effective activation ``gated`` in gated_range, above the lit ambient heat) and
    the drop ``gated - excited`` (excited activation ``excited`` in excited_range); others get offset 0 and keep
    their drop. Returns (offset, drop)."""
    R = len(drop)
    d = Draws(seed, rng.STREAM_GEN, PHASE_M2_REACTIONS)
    d.counter = 2 * R
    offset, new_drop = [0] * R, list(drop)
    for r in range(R):
        gated = d.between(*gated_range)
        excited = d.between(*excited_range)
        if drop[r] > 0:
            offset[r] = gated - int(activation[r])
            new_drop[r] = max(1, gated - excited)
    return offset, new_drop


def effective_activation(params: dict) -> np.ndarray:
    """A cell reaction's idle activation in a v2 world: rx_activation + rx_act_offset (offset 0 when absent)."""
    act = np.asarray(params["rx_activation"], dtype=np.int64)
    off = params.get(OFFSET_PARAM)
    return act if off is None else act + np.asarray(off, dtype=np.int64)


# G5 (proposed L17): species properties correlated with v1 facts instead of drawn independently. Bondable matter is
# mostly immobile (glue-able matter is solid; mobile species are fluids/products), and excitability is more common in
# species that take part in reactions than in reaction-free ones (so reaction-free bondable species tend to be inert
# structural material). Marginals stay near the draft's (p_bondable 0.5 at half mobile species).
G5_STAGED = {"p_bondable_immobile": 0.9, "p_bondable_mobile": 0.1, "p_excitable_reactive": 0.6,
             "p_excitable_inert": 0.3}
# G1b (proposed L17, found by the E5/v4 measurement): thermal (spontaneous) firing must not open the gate. A cell whose
# heat reaches ex_fire_heat fires by itself, and an excited cell runs a gated reaction at its excited activation, so a
# gated reaction is ambient-blocked only where heat < ex_fire_heat. G1b draws ex_fire_heat above the gated range:
# uniform in [gated_hi + 1, gated_hi + ex_fire_span].
G1B_STAGED = {"ex_fire_span": 128}


def draw_g5(cfg, seed: int, params: dict, settings: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """G5 draws (PHASE_L17, four draws per species, always consumed): species_bond_aff nonzero w.p.
    p_bondable_immobile / p_bondable_mobile by species_mobility == 0 / > 0, value in [1, bond_aff_max];
    species_excit nonzero w.p. p_excitable_reactive / p_excitable_inert by whether the species is a reactant or
    catalyst of some reaction, value in [1, 3]. Returns (species_bond_aff, species_excit)."""
    st = dict(G5_STAGED, **(settings or {}))
    K = cfg.chemistry.n_species
    mob = np.asarray(params["species_mobility"]) > 0
    reac = np.asarray(params["rx_reactants"])
    cat = np.asarray(params["rx_catalyst"])
    involved = set(int(k) for k in np.flatnonzero(reac.sum(axis=0))) | {int(c) for c in cat if c >= 0}
    d = Draws(seed, rng.STREAM_GEN, PHASE_L17)
    aff, ex = [], []
    for k in range(K):
        aff.append(_maybe(d, st["p_bondable_mobile"] if mob[k] else st["p_bondable_immobile"], 1,
                          cfg.m2.bond_aff_max))
        ex.append(_maybe(d, st["p_excitable_reactive"] if k in involved else st["p_excitable_inert"], 1, 3))
    return np.asarray(aff, np.int32), np.asarray(ex, np.int32)


def draw_g1b(seed: int, settings: dict | None = None) -> int:
    """G1b: ex_fire_heat uniform in [gated_hi + 1, gated_hi + ex_fire_span] (PHASE_L17, after the 4K G5 draws:
    counter base + 4096)."""
    st = dict(G1_STAGED, **G1B_STAGED, **(settings or {}))
    hi = int(st["gated_activation_range"][1])
    d = Draws(seed, rng.STREAM_GEN, PHASE_L17)
    d.counter = 4096
    return d.between(hi + 1, hi + int(st["ex_fire_span"]))


def l17_view(cfg, params: dict, settings: dict | None = None, g1b: bool = True) -> dict:
    """MEASUREMENT / STAGING: G1 (effective-activation representation) + G5 correlated species properties
    (+ G1b ex_fire_heat above the gated range)."""
    out = g1_effective_view(cfg, params, settings)
    aff, ex = draw_g5(cfg, int(params["seed"]), params, settings)
    out["species_bond_aff"], out["species_excit"] = aff, ex
    if g1b:
        out["ex_fire_heat"] = np.int32(draw_g1b(int(params["seed"]), settings))
    return out


def g1_effective_view(cfg, params: dict, settings: dict | None = None) -> dict:
    """MEASUREMENT / STAGING helper: the params of a generated v2 world with G1 applied, in the effective-activation
    representation (rx_activation := rx_activation + offset, rx_ex_drop := G1 drop). Semantically identical under
    ref.step to storing rx_act_offset; used to measure E5g before the schema can store the offset. Do not use it to
    produce stored worlds (it rewrites a v1 param)."""
    st = dict(G1_STAGED, **{k: v for k, v in (settings or {}).items() if k in G1_STAGED})
    out = {k: np.array(v, copy=True) for k, v in params.items()}
    offset, drop = draw_gate(int(params["seed"]), params["rx_activation"], [int(x) for x in params["rx_ex_drop"]],
                             st["gated_activation_range"], st["excited_activation_range"])
    out["rx_activation"] = (np.asarray(params["rx_activation"], np.int64) + np.asarray(offset, np.int64)).astype(np.int32)
    out["rx_ex_drop"] = np.asarray(drop, dtype=np.int32).reshape(out["rx_ex_drop"].shape)
    return out


def _maybe(d: Draws, p: float, lo: int, hi: int) -> int:
    """lo..hi with probability p, else 0 (always two draws)."""
    hit = d.chance(p)
    v = d.between(lo, hi)
    return v if hit else 0


def generate_m2(cfg, seed: int, chem: dict) -> dict:
    """v2 hidden params of a world: per-species bond affinity, excitability gate, inhibition, contact conductance and
    threshold modifier (L6); per-reaction excitation drop; scalar laws; vm_material."""
    m2 = cfg.m2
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
    offset = [0] * R
    if g1_storable(cfg):                                     # G1 (proposed L17): additive v2 activation offset
        g1 = g1_settings(m2)
        if g1["ex_gating"]:
            offset, drop = draw_gate(seed, chem["rx_activation"], drop, g1["gated_activation_range"],
                                     g1["excited_activation_range"])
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
    # L15 / amendment v2.1: one condition program per reaction (law.generate draws in the reserved phase 18 with
    # tick 1 + r, so no other param depends on it); all-NOP rows (no condition) when law_conditions is off.
    m4 = getattr(cfg, "m4", None)
    if law.conditions_enabled(cfg) and m4 is not None and m4.mech_split:     # v4 4.2: registered structural split
        from .mechsplit import generate_conditions
        out["rx_cond"] = generate_conditions(cfg, seed, chem)[0].astype(np.int32)
    else:
        out["rx_cond"] = (law.generate(cfg, seed, R) if law.conditions_enabled(cfg)
                          else law.empty(R, law.budget_of(cfg).length)).astype(np.int32)
    if g1_storable(cfg):
        out[OFFSET_PARAM] = as32(offset).reshape(R)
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
