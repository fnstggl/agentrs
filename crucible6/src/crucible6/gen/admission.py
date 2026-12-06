"""World admission (INTERFACE_CONTRACTS section 2, "Admission"). No scripted solution is required.

(a) well-formed  (b) stable  (c) nondegenerate  (d) intervention opportunity  (e) observable consequence.

The stability run uses the reference backend; ``crucible6.ref`` sits to the right of ``gen`` in the dependency
order, so it is imported lazily inside ``admit`` (recorded as a contract issue).
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from ..config import WorldConfig
from ..schema import TERRAIN_ROCK
from . import schema2
from .draws import PHASE_SEED_WALK, counter_base
from .m2gen import cell_compositions, composition_props
from .schema2 import m2_of
from .world import generate, initial_state

STABILITY_TICKS = 2000
FIELD_LIMIT = 2 ** 30
CLOSURE_STEPS = 2


def _schema_ok(fields: list, values: dict) -> list[str]:
    errs = []
    names = [f[0] for f in fields]
    if list(values.keys()) != names:
        errs.append(f"field names/order {list(values.keys())} != {names}")
    for name, dtype, shape in fields:
        if name not in values:
            continue
        arr = np.asarray(values[name])
        if arr.dtype != np.dtype(dtype) or arr.shape != tuple(shape):
            errs.append(f"{name}: {arr.dtype}{arr.shape} != {dtype}{tuple(shape)}")
    return errs


def obtainable_species(cfg: WorldConfig, params: dict, state0: dict, steps: int = CLOSURE_STEPS) -> np.ndarray:
    """bool[K]: species present in deposits or emitted by a source on a non-rock cell, closed `steps` times under
    reactions whose reactants (and catalyst, if any) are already obtainable."""
    K = cfg.chemistry.n_species
    have = state0["cell_matter"].reshape(-1, K).sum(axis=0) > 0
    for s in range(params["src_species"].shape[0]):
        if state0["cell_terrain"][params["src_y"][s], params["src_x"][s]] != TERRAIN_ROCK:
            have[params["src_species"][s]] = True
    for _ in range(steps):
        new = have.copy()
        for r in range(params["rx_reactants"].shape[0]):
            needs = params["rx_reactants"][r] > 0
            c = int(params["rx_catalyst"][r])
            if np.all(have[needs]) and (c == -1 or have[c]):
                new |= params["rx_products"][r] > 0
        have = new
    return have


def admit(cfg: WorldConfig, params: dict, state0: dict, ticks: int = STABILITY_TICKS) -> dict:
    """Admission report {"admitted": bool, "checks": {name: bool}, "details": {...}, "reasons": [...]}."""
    from .. import ref  # lazy: ref is downstream of gen in the dependency order

    checks, details, reasons = {}, {}, []
    R = int(params["rx_reactants"].shape[0])
    S = int(params["src_species"].shape[0])

    # (a) well-formed
    comp = params["species_comp"].astype(np.int64)
    conserving = [bool(np.array_equal(params["rx_reactants"][r].astype(np.int64) @ comp,
                                      params["rx_products"][r].astype(np.int64) @ comp)) for r in range(R)]
    mu = params["species_mu"].astype(np.int64)
    delta_ok = bool(np.array_equal(params["rx_delta_e"].astype(np.int64),
                                   params["rx_reactants"].astype(np.int64) @ mu -
                                   params["rx_products"].astype(np.int64) @ mu))
    schema_errs = (_schema_ok(schema2.param_fields(cfg, R, S), params) +
                   _schema_ok(schema2.state_fields(cfg), state0))
    checks["well_formed"] = all(conserving) and delta_ok and not schema_errs and R > 0
    details["well_formed"] = {"n_reactions": R, "all_conserve_atoms": all(conserving), "delta_e_consistent": delta_ok,
                              "schema_errors": schema_errs}
    if R == 0:
        reasons.append("no reactions")

    # (b) stable + (c) nondegenerate: a no-agent run on the reference backend (skipped for malformed worlds)
    if not checks["well_formed"]:
        checks["stable"] = checks["nondegenerate"] = False
        details["stable"] = details["nondegenerate"] = {"skipped": "not well-formed"}
        checks["intervention_opportunity"] = checks["observable_consequence"] = False
        details["intervention"] = {"skipped": "not well-formed"}
        reasons += [n for n, ok in checks.items() if not ok]
        return {"admitted": False, "checks": checks, "details": details, "reasons": reasons}
    s0 = {k: np.array(v, copy=True) for k, v in state0.items()}
    s0["agent_alive"][:] = 0
    s0["agent_energy"][:] = 0
    s0["agent_carry"][:] = 0
    s = s0
    wait = np.zeros(cfg.n_agents, dtype=np.int32)
    max_field = 0
    conserved = True
    nonneg = True
    first_violation = None
    fired = np.zeros(R, dtype=np.int64)
    ex_ticks = 0
    heat_changed = False
    for _ in range(int(ticks)):
        prev_heat = s["cell_heat"]
        try:
            s, ev = ref.step(cfg, params, s, wait)
        except OverflowError:
            max_field = max(max_field, FIELD_LIMIT + 1)
            first_violation = int(s["tick"]) + 1
            break
        fired += ev["rx_cell_count"]
        ex_ticks += int(int(ev.get("ex_fired", 0)) > 0)
        heat_changed |= not np.array_equal(prev_heat, s["cell_heat"])
        max_field = max(max_field, int(s["cell_heat"].max()), int(s["cell_matter"].max()))
        inv = ref.invariants(cfg, params, s0, s)
        if not (inv["energy_ok"] and inv["atoms_ok"]):
            conserved = False
        if not inv["nonnegative_ok"]:
            nonneg = False
        if (not conserved or not nonneg or max_field > FIELD_LIMIT) and first_violation is None:
            first_violation = int(s["tick"])
        if first_violation is not None:
            break
    checks["stable"] = conserved and nonneg and max_field <= FIELD_LIMIT
    details["stable"] = {"ticks": int(s["tick"]), "max_cell_field": max_field, "conserved": conserved,
                         "nonnegative": nonneg, "first_violation_tick": first_violation}
    heat_spatial = bool(s["cell_heat"].min() != s["cell_heat"].max())
    checks["nondegenerate"] = bool(fired.sum() > 0) and heat_spatial and heat_changed
    details["nondegenerate"] = {"spontaneous_firings": fired.tolist(), "heat_spatially_varied": heat_spatial,
                                "heat_changed_over_time": bool(heat_changed)}

    # (d) intervention opportunity + (e) observable consequence
    have = obtainable_species(cfg, params, state0)
    de = params["rx_delta_e"].astype(np.int64)
    opportunities, observable = [], []
    for r in range(R):
        needs = params["rx_reactants"][r] > 0
        c = int(params["rx_catalyst"][r])
        reachable = bool(np.all(have[needs])) and (c == -1 or bool(have[c]))
        if reachable and de[r] > cfg.react_cost:
            opportunities.append(r)
            if de[r] > cfg.react_cost + cfg.basal_cost:
                observable.append(r)
    checks["intervention_opportunity"] = bool(opportunities)
    checks["observable_consequence"] = bool(observable)
    details["intervention"] = {"obtainable_species": np.flatnonzero(have).tolist(),
                               "exothermic_obtainable_reactions": opportunities,
                               "observable_reactions": observable}

    if m2_of(cfg) is not None:
        m2_checks, m2_details = admit_m2(cfg, params, have)
        checks.update(m2_checks)
        m2_details["fraction_ticks_with_firing"] = ex_ticks / max(1, int(s["tick"]))
        details["m2"] = m2_details

    for name, ok in checks.items():
        if not ok:
            reasons.append(name)
    return {"admitted": all(checks.values()), "checks": checks, "details": details, "reasons": reasons}


def admit_m2(cfg, params: dict, have: np.ndarray) -> tuple[dict, dict]:
    """Contract v2 section 4 admission additions, only for enabled toggles (Omega = obtainable species):
    (m1) bonds: some k in Omega has 6 * species_bond_aff[k] >= bond_threshold;
    (m2) excitation: some composition over Omega (<= 3 units each of <= 2 species) is excitable, not inhibitory,
         and forms a wire: bondable to a copy of itself with its L6 threshold <= bond_max (bonds on), or contact-
         conductive with threshold 1 (contact_conduction on);
    (m3) ex_chem: some reaction with rx_ex_drop > 0 has all reactants in Omega.
    (m4) stability (E_v2 conserved in the no-agent run) is part of check (b). Reported, not gated: whether an
    inhibitory excitable composition exists, and the fraction of no-agent ticks with a firing."""
    m2 = m2_of(cfg)
    omega = [int(k) for k in np.flatnonzero(have)]
    thr = int(params["bond_threshold"])
    checks, details = {}, {"omega": omega}
    if m2.bonds:
        bondable = [k for k in omega if 6 * int(params["species_bond_aff"][k]) >= thr]
        checks["m1_bondable"] = bool(bondable)
        details["bondable_species"] = bondable
    comps = cell_compositions(omega)
    props = [composition_props(params, c) for c in comps]
    if m2.excitation:
        wires = []
        for c, pr in zip(comps, props):
            if not pr["excitable"] or pr["inhibitory"]:
                continue
            bond_wire = m2.bonds and 2 * pr["aff"] >= thr and pr["th"] <= m2.bond_max
            contact_wire = (m2.contact_conduction and pr["ecv"] >= int(params["econd_min"]) and pr["th"] <= 1)
            if bond_wire or contact_wire:
                wires.append(c)
        checks["m2_wire_constructible"] = bool(wires)
        details["wire_compositions"] = len(wires)
        details["inhibitory_excitable_exists"] = any(pr["excitable"] and pr["inhibitory"] for pr in props)
    if m2.ex_chem:
        sens = [r for r in range(params["rx_reactants"].shape[0]) if int(params["rx_ex_drop"][r]) > 0 and
                bool(np.all(have[params["rx_reactants"][r] > 0]))]
        checks["m3_ex_chem_reaction"] = bool(sens)
        details["ex_sensitive_obtainable_reactions"] = sens
    return checks, details


def seed_walk(seed: int, i: int) -> int:
    """i-th seed tried by generate_admitted: the seed itself, then hash-derived successors."""
    seed = int(seed) & 0xFFFFFFFF
    if i == 0:
        return seed
    return int(rng.hash4(np, np.uint32(seed), np.int64(i), rng.STREAM_GEN, np.uint32(counter_base(PHASE_SEED_WALK))))


def generate_admitted(cfg: WorldConfig, seed: int, max_tries: int = 64, ticks: int = STABILITY_TICKS):
    """Walk seeds deterministically until a world is admitted. Returns (params, state0, report, seed_used); the
    report carries "rejections": [{"seed", "reasons"}] for every rejected seed. Raises RuntimeError if none of
    max_tries seeds is admitted."""
    rejections = []
    for i in range(int(max_tries)):
        s = seed_walk(seed, i)
        try:
            params = generate(cfg, s)
            state0 = initial_state(cfg, params, s)
        except ValueError as e:
            rejections.append({"seed": s, "reasons": [f"generation_error: {e}"]})
            continue
        rep = admit(cfg, params, state0, ticks=ticks)
        if rep["admitted"]:
            rep["rejections"] = rejections
            rep["tries"] = i + 1
            return params, state0, rep, s
        rejections.append({"seed": s, "reasons": rep["reasons"]})
    raise RuntimeError(f"no admitted world in {max_tries} seeds from {seed}: {rejections}")
