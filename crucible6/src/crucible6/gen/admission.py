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
from .draws import PHASE_SEED_WALK, counter_base
from .m2gen import OFFSET_PARAM, cell_compositions, composition_props, effective_activation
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


def admit(cfg: WorldConfig, params: dict, state0: dict, ticks: int = STABILITY_TICKS,
          gate_g3: bool | None = None, gate_capability: bool = False) -> dict:
    """Admission report {"admitted": bool, "checks": {name: bool}, "details": {...}, "reasons": [...]}.

    v2 worlds also get check G3 (proposed ruling L17): reported always, gating when ``gate_g3`` is True; the default
    (None) gates exactly when G1 is in force (cfg.m2.ex_gating and params carry rx_act_offset, i.e. after L17)."""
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
    from . import schema4
    schema_errs = (_schema_ok(schema4.param_fields(cfg, R, S), params) +
                   _schema_ok(schema4.state_fields(cfg), state0))
    cond_errs = []
    if cfg.m2 is not None and "rx_cond" in params and not schema_errs:      # amendment v2.1 9.1: (a) validates rx_cond
        from .. import law
        b = law.budget_of(cfg)
        try:
            law.validate(np.asarray(params["rx_cond"]), cfg.chemistry.n_species, b.size_max, b.depth_max,
                         b.stack_max)
        except law.InvalidProgram as e:
            cond_errs.append(str(e))
    checks["well_formed"] = all(conserving) and delta_ok and not schema_errs and not cond_errs and R > 0
    details["well_formed"] = {"n_reactions": R, "all_conserve_atoms": all(conserving), "delta_e_consistent": delta_ok,
                              "schema_errors": schema_errs, "condition_errors": cond_errs}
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
    import importlib
    step2 = importlib.import_module("crucible6.ref.step2")
    diag = {"tested": np.zeros(R, np.int64), "held": np.zeros(R, np.int64)} if cfg.m2 is not None else None
    step2.COND_DIAG = diag                      # per-reaction condition statistics (m5); reset afterwards
    try:
        s, fired, ex_ticks, heat_changed, max_field, conserved, nonneg, first_violation = _no_agent_run(
            cfg, params, s0, ticks, R, ref)
    finally:
        step2.COND_DIAG = None
    checks["stable"] = conserved and nonneg and max_field <= FIELD_LIMIT
    if diag is not None:                                       # (m5, reported): amendment v2.1 9.1
        tested, held = diag["tested"], diag["held"]
        details["conditions_m5"] = {
            "held_fraction": [None if t == 0 else round(float(h) / float(t), 4) for t, h in zip(tested, held)],
            "never_held": int(((tested > 0) & (held == 0)).sum()), "always_held": int(((tested > 0) &
                                                                                      (held == tested)).sum()),
            "never_tested": int((tested == 0).sum()), "fired_spontaneously": int((fired > 0).sum())}
    details["stable"] = {"ticks": int(s["tick"]), "max_cell_field": max_field, "conserved": conserved,
                         "nonnegative": nonneg, "first_violation_tick": first_violation}
    heat_spatial = bool(s["cell_heat"].min() != s["cell_heat"].max())
    # (c) with L15 conditions (CD reading, amendment v2.1 9.1): a reaction whose condition reads bonds or excitation
    # and that reached its condition gate in the no-agent run (every other test passed somewhere) is live chemistry
    # waiting for a structure, not degeneracy: it satisfies the "some reaction" part like a spontaneous firing.
    live = []
    if diag is not None and "rx_cond" in params:
        live = [r for r in range(R) if diag["tested"][r] > 0 and structure_dependent(params["rx_cond"][r],
                                                                                        cfg.chemistry.n_species)]
    spontaneous = bool(fired.sum() > 0)
    checks["nondegenerate"] = (spontaneous or bool(live)) and heat_spatial and heat_changed
    details["nondegenerate"] = {"spontaneous_firings": fired.tolist(), "heat_spatially_varied": heat_spatial,
                                "heat_changed_over_time": bool(heat_changed),
                                "strict_spontaneous": spontaneous and heat_spatial and heat_changed,
                                "structure_gated_live_reactions": live}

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

    if cfg.m2 is not None:
        m2_checks, m2_details = admit_m2(cfg, params, have)
        checks.update(m2_checks)
        m2_details["fraction_ticks_with_firing"] = ex_ticks / max(1, int(s["tick"]))
        cap = capability_report(cfg, params)
        m2_details["capability"] = cap
        if gate_capability:                                   # N3 (proposed L17): construction-capable worlds
            checks["capability_wci"] = cap["W"] and cap["C"] and cap["I"]
        if cfg.m2.excitation and cfg.m2.ex_chem:
            g3 = g3_report(cfg, params, have, s["cell_heat"], state0["cell_terrain"])
            m2_details["g3"] = g3
            auto = bool(getattr(cfg.m2, "ex_gating", False)) and OFFSET_PARAM in params   # once L17 is applied
            if gate_g3 if gate_g3 is not None else auto:
                checks["g3_gated_reaction"] = g3["ok"]
        details["m2"] = m2_details

    m4 = getattr(cfg, "m4", None)
    if m4 is not None:                                        # contract v4 4.2 / 4.3 (N13)
        from . import identify, mechsplit
        if m4.mech_split:
            bad = mechsplit.violations(cfg, params)
            checks["mech_split"] = not bad
            details["mech_split"] = {"violations": len(bad)}
        if m4.ident_k > 0:
            if all(checks.values()):                          # the expensive gate runs only on otherwise-admitted worlds
                rep = identify.identifiable(cfg, params, state0)
                checks["identifiable"] = bool(rep["ok"])
                details["identifiability"] = rep
            else:
                details["identifiability"] = {"skipped": "other checks failed"}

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
    m2 = cfg.m2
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


def _no_agent_run(cfg, params, s0, ticks, R, ref):
    """The admission run: ``ticks`` no-agent ticks on the reference backend with exact invariants every tick."""
    s = s0
    wait = np.zeros(cfg.n_agents, dtype=np.int32)
    max_field, conserved, nonneg, first_violation = 0, True, True, None
    from . import schema3
    B = schema3.bandwidth(cfg)
    silence = np.zeros((cfg.n_agents, B), np.int32) if B > 0 else None     # v3 parallel channel: all silent
    fired = np.zeros(R, dtype=np.int64)
    ex_ticks, heat_changed = 0, False
    for _ in range(int(ticks)):
        prev_heat = s["cell_heat"]
        try:
            s, ev = ref.step(cfg, params, s, wait, utter=silence)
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
    return s, fired, ex_ticks, heat_changed, max_field, conserved, nonneg, first_violation


def _props(params: dict, comp: dict) -> dict:
    tot = lambda name: sum(int(params[name][k]) * min(n, 3) for k, n in comp.items())   # noqa: E731
    return {"aff": tot("species_bond_aff"), "exv": tot("species_excit"), "ihv": tot("species_inhib"),
            "th": max(1, int(params["ex_threshold_base"]) - tot("species_excitability"))}


def _comps(species, max_units: int = 3, max_species: int = 2):
    import itertools
    for n in range(1, max_species + 1):
        for ks in itertools.combinations(species, n):
            for us in itertools.product(range(1, max_units + 1), repeat=n):
                yield dict(zip(ks, us))


def capability_report(cfg, params: dict) -> dict:
    """Law-level construction capability (workstream F's Track D designer requirements, F.json notes_for_CD_E5g;
    proposed N3 for L17): W an immobile wire composition (<= 2 immobile species, 1-3 units: bondable to a copy of
    itself, excitable, not inhibitory, per-cell threshold <= bond_max); C an excitation-gated reaction whose reactants
    and catalyst are immobile and whose chamber (a W composition + 6 reactant sets + 1 catalyst) is bondable to itself
    and to the wire, excitable, with threshold <= bond_max; I an inert structural species: immobile, bondable alone,
    not excitable at that size, and neither reactant nor catalyst of any reaction. Obtainability is not required
    (Track D setup supplies matter)."""
    K = cfg.chemistry.n_species
    thr, exmin, ihmin, bmax = (int(params["bond_threshold"]), int(params["ex_min"]), int(params["ih_min"]),
                               cfg.m2.bond_max)
    mob = np.asarray(params["species_mobility"]) > 0
    immobile = [k for k in range(K) if not mob[k]]
    reac = np.asarray(params["rx_reactants"])
    cat = np.asarray(params["rx_catalyst"])
    drop = np.asarray(params["rx_ex_drop"])
    involved = {int(k) for k in np.flatnonzero(reac.sum(0))} | {int(c) for c in cat if c >= 0}

    def wire_ok(c):
        p = _props(params, c)
        return 2 * p["aff"] >= thr and p["exv"] >= exmin and p["ihv"] < ihmin and p["th"] <= bmax
    wires = [c for c in _comps(immobile) if wire_ok(c)]
    inert = [k for k in immobile if k not in involved and any(
        2 * _props(params, {k: u})["aff"] >= thr and _props(params, {k: u})["exv"] < exmin for u in (1, 2, 3))]
    gated = [r for r in range(len(drop)) if drop[r] > 0 and all(not mob[k] for k in np.flatnonzero(reac[r])) and
             (cat[r] < 0 or not mob[cat[r]])]
    chamber = []
    for r in gated:
        for w in wires:
            cu = dict(w)
            for k in np.flatnonzero(reac[r]):
                cu[int(k)] = cu.get(int(k), 0) + 6 * int(reac[r, k])
            if cat[r] >= 0:
                cu[int(cat[r])] = cu.get(int(cat[r]), 0) + 1
            pc, pw = _props(params, cu), _props(params, w)
            if 2 * pc["aff"] >= thr and pc["aff"] + pw["aff"] >= thr and pc["exv"] >= exmin and pc["th"] <= bmax:
                chamber.append(r)
                break
    return {"W": bool(wires), "C": bool(chamber), "I": bool(inert), "wire_compositions": len(wires),
            "chamber_reactions": chamber, "inert_species": inert, "n_mobile": int(mob.sum()),
            "reaction_free_species": K - len(involved)}


def structure_dependent(program, K: int) -> bool:
    """True if a condition program reads a bond or excitation field (its own cell's or a neighbour sum)."""
    from .. import law
    from ..law import lang
    t = law.decode(np.asarray(program, np.int32), K)
    if t is None:
        return False
    return any(op == lang.READ and lang.field_info(arg, K)[0] in ("bond", "excite") for op, arg, _ in lang.iter_nodes(t))


def gated_window(params: dict, r: int) -> tuple[int, int] | None:
    """Heat window [lo, hi] in which cell reaction r runs only when the cell is excited (privileged law reading):
    lo = max(ex_energy + 2 (an L5 firing needs ex_energy + 1 heat and leaves the rest), effective activation -
    rx_ex_drop, -delta_e for an endothermic r); hi = effective activation - 1. None if r is not excitation-sensitive
    or the window is empty."""
    drop = int(params["rx_ex_drop"][r])
    if drop <= 0:
        return None
    act = int(effective_activation(params)[r])
    de = int(params["rx_delta_e"][r])
    lo = max(int(params["ex_energy"]) + 2, act - drop, -de if de < 0 else 0)
    hi = act - 1
    return (lo, hi) if lo <= hi else None


def g3_report(cfg, params: dict, have: np.ndarray, heat: np.ndarray, terrain: np.ndarray) -> dict:
    """G3 (proposed L17): some excitation-gated reaction r (rx_ex_drop > 0) with obtainable reactants (and catalyst)
    whose gated heat window contains the heat of >= 2 edge-adjacent non-ROCK cells of the warmed field (the end of
    the no-agent admission run) such that no other reaction can consume r's charge there while the cell is idle:
    an ambient consumer is any r' != r applicable to a cell holding only r's reactants and catalyst (its reactant
    species and catalyst lie in that set) with effective activation <= max(heat of the pair) and
    heat + delta_e(r') >= 0."""
    heat = np.asarray(heat, dtype=np.int64)
    ok_cell = np.asarray(terrain) != TERRAIN_ROCK
    reac = np.asarray(params["rx_reactants"]) > 0
    act = effective_activation(params)
    de = np.asarray(params["rx_delta_e"], dtype=np.int64)
    R = reac.shape[0]
    gated, reachable, passing = [], [], []
    for r in range(R):
        win = gated_window(params, r)
        if win is None:
            continue
        gated.append(r)
        c = int(params["rx_catalyst"][r])
        if not (bool(np.all(have[reac[r]])) and (c == -1 or bool(have[c]))):
            continue
        lo, hi = win
        inwin = ok_cell & (heat >= lo) & (heat <= hi)
        pair_heat = []                                     # max heat of each adjacent in-window pair
        for a, b in ((inwin[:, :-1] & inwin[:, 1:], np.maximum(heat[:, :-1], heat[:, 1:])),
                     (inwin[:-1, :] & inwin[1:, :], np.maximum(heat[:-1, :], heat[1:, :]))):
            pair_heat.extend(int(h) for h in b[a])
        if not pair_heat:
            continue
        reachable.append(r)
        charge = reac[r].copy()
        if c != -1:
            charge[c] = True
        consumers = [q for q in range(R) if q != r and not bool(np.any(reac[q] & ~charge)) and
                     (int(params["rx_catalyst"][q]) == -1 or bool(charge[int(params["rx_catalyst"][q])]))]
        for h in sorted(set(pair_heat)):
            if not any(act[q] <= h and h + de[q] >= 0 for q in consumers):
                passing.append(r)
                break
    return {"ok": bool(passing), "gated_reactions": gated, "window_reachable": reachable,
            "no_ambient_consumer": passing,
            "fraction_passing": (len(passing) / len(gated)) if gated else 0.0}


def seed_walk(seed: int, i: int) -> int:
    """i-th seed tried by generate_admitted: the seed itself, then hash-derived successors."""
    seed = int(seed) & 0xFFFFFFFF
    if i == 0:
        return seed
    return int(rng.hash4(np, np.uint32(seed), np.int64(i), rng.STREAM_GEN, np.uint32(counter_base(PHASE_SEED_WALK))))


def generate_admitted(cfg: WorldConfig, seed: int, max_tries: int = 64, ticks: int = STABILITY_TICKS,
                      gate_g3: bool | None = None, transform=None, gate_capability: bool = False):
    """Walk seeds deterministically until a world is admitted. Returns (params, state0, report, seed_used); the
    report carries "rejections": [{"seed", "reasons"}] for every rejected seed. Raises RuntimeError if none of
    max_tries seeds is admitted. ``transform(cfg, params) -> params`` (measurement/staging only, e.g.
    m2gen.g1_effective_view) is applied to each generated world before admission."""
    rejections = []
    for i in range(int(max_tries)):
        s = seed_walk(seed, i)
        try:
            params = generate(cfg, s)
            if transform is not None:
                params = transform(cfg, params)
            state0 = initial_state(cfg, params, s)
        except ValueError as e:
            rejections.append({"seed": s, "reasons": [f"generation_error: {e}"]})
            continue
        if gate_capability and cfg.m2 is not None:            # static N3 check first: skip the run when it fails
            cap = capability_report(cfg, params)
            if not (cap["W"] and cap["C"] and cap["I"]):
                rejections.append({"seed": s, "reasons": ["capability_wci"],
                                   "capability": {k: cap[k] for k in ("W", "C", "I")}})
                continue
        rep = admit(cfg, params, state0, ticks=ticks, gate_g3=gate_g3, gate_capability=gate_capability)
        if rep["admitted"]:
            rep["rejections"] = rejections
            rep["tries"] = i + 1
            return params, state0, rep, s
        rejections.append({"seed": s, "reasons": rep["reasons"]})
    raise RuntimeError(f"no admitted world in {max_tries} seeds from {seed}: {rejections}")
