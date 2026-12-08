"""Family B: multivariable mechanisms (DISCOVERY_DIRECTIVE Part III 13). The phenomenon depends on a COMBINATION of
variables; no single intervention produces it. Generator / evaluator side only; one live law per world (as Family A),
hidden parameters drawn per world.

Mechanism types (v1 primitives):
* ``mixheat``   composition x temperature: X + Y -> products fires only in a cell holding both X and Y AND heated to a
                hidden threshold T in [16, 40]. Mixing alone, or heating either alone, does nothing.
* ``catheat``   catalyst x temperature: X -> products fires only in a cell holding X with the catalyst C present AND
                heat >= T. Bringing C alone, or heating X alone, does nothing.
* ``position``  position x temperature: X -> products above a hidden threshold T that continuous heating reaches only
                in some of the cells holding X (cells whose surroundings conduct heat away slowly, e.g. walled by
                rock); heating X elsewhere plateaus below T. The same intervention works here and not there.

Admission adds, to Family A's (D1 closed without agents; D2 the privileged plan succeeds from state0 and the
single-intervention control does not), one control per missing variable (``controls``): every one-variable plan must
leave the mechanism silent. Variables excluded here (excitation, temporal windows, regulators) need the v2 law layers
(condition programs, excitation): design notes in docs/LEARNABILITY.md.
"""
from __future__ import annotations

import numpy as np

from ... import rng, schema
from ...schema import A_WAIT, DIRS
from ..draws import Draws
from . import common as C
from .family_a import closed_without_agents, manifestations, observables

MTYPES = ("mixheat", "catheat", "position")
FAMILIES_B = tuple(f"B-{t}" for t in MTYPES)
T_RANGE = (16, 40)
MAX_TRIES = 512
POSITION_HEATS = 40          # heating run used to measure the plateau of a cell (privileged probe)
POSITION_MARGIN = 3          # T must exceed every other X cell's plateau and stay this far below the best one


def _eligible(chem, mtype):
    K = chem.reac.shape[1]
    out = []
    for ci in range(len(chem.cands)):
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = np.flatnonzero(reac)
        if de < -T_RANGE[0]:
            continue
        if mtype == "mixheat":
            ok = len(nz) == 2 and int(reac.sum()) == 2
        elif mtype == "catheat":
            ok = len(nz) == 1 and any(reac[k] == 0 and prod[k] == 0 for k in range(K))
        else:
            ok = len(nz) == 1 and de <= 0
        if ok:
            out.append(ci)
    return out


def design(cfg, seed, mtype, region):
    chem = C.base_chemistry(cfg, seed)
    el = _eligible(chem, mtype)
    if not el:
        raise C.GenerationReject("static: no reaction of the type")
    d = Draws(seed, rng.STREAM_GEN, C.PH_B)
    ci = el[d.below(len(el))]
    K = cfg.chemistry.n_species
    reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
    nz = [int(k) for k in np.flatnonzero(reac)]
    roles = {"X": nz[0]}
    if len(nz) > 1:
        roles["Y"] = nz[1]
    cat = -1
    if mtype == "catheat":
        free = [k for k in range(K) if reac[k] == 0 and prod[k] == 0]
        cat = free[d.below(len(free))]
        roles["C"] = cat
    roles["P"] = [int(k) for k in np.flatnonzero(prod)]
    T = d.between(max(T_RANGE[0], -de), T_RANGE[1])
    comp = lambda k: [int(v) for v in chem.comp[k]]
    sig = {"family": "B", "mtype": mtype, "reactants": sorted([[comp(k), int(reac[k])] for k in nz]),
           "products": sorted([[comp(k), int(prod[k])] for k in roles["P"]]),
           "catalyst": (comp(cat) if cat >= 0 else None)}
    if mtype != "position":
        sig["threshold_band"] = int(T) // 8
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    used = set(nz) | ({cat} if cat >= 0 else set())
    others = [k for k in range(K) if k not in used]
    n_dis = 1 + d.below(2)
    distract = [others[i] for i in d.sample(len(others), n_dis)]
    return chem, {"ci": ci, "roles": roles, "catalyst": cat, "activation": T, "T": T, "delta_e": de, "reac": reac,
                  "prod": prod, "signature": sig, "region": reg, "distractors": distract}


def deposit_plan(mtype, m, d):
    r = m["roles"]
    plan = [(r["X"], 2 + d.below(2) + (2 if mtype == "position" else 0), 2, 8)]
    if "Y" in r:
        plan.append((r["Y"], 2 + d.below(2), 2, 8))
    if "C" in r:
        plan.append((r["C"], 2 + d.below(2), 1, 6))
    for k in m["distractors"]:
        plan.append((k, 1 + d.below(2), 1, 8))
    return plan


def plans(mtype, m, cell=None):
    """(full plan, [one-variable control plans])."""
    r = m["roles"]
    if mtype == "mixheat":
        full = [("grasp", r["Y"], 1), ("face", r["X"], [r["Y"]]), ("release", r["Y"], 1), ("heat", 24)]
        ctrls = [[("grasp", r["Y"], 1), ("face", r["X"], [r["Y"]]), ("release", r["Y"], 1), ("wait", 24)],
                 [("face", r["X"], [r["Y"]]), ("heat", 24)], [("face", r["Y"], [r["X"]]), ("heat", 24)]]
    elif mtype == "catheat":
        full = [("grasp", r["C"], 1), ("face", r["X"], [r["C"]]), ("release", r["C"], 1), ("heat", 24)]
        ctrls = [[("grasp", r["C"], 1), ("face", r["X"], [r["C"]]), ("release", r["C"], 1), ("wait", 24)],
                 [("face", r["X"], [r["C"]]), ("heat", 24)]]
    else:
        full = [("face_cell", list(cell["good"])), ("heat", POSITION_HEATS)]
        ctrls = [[("face_cell", list(c)), ("heat", POSITION_HEATS)] for c in cell["bad"]]
    return full, ctrls


def plateau(cfg, params, state, cell, slot) -> int | None:
    """Privileged probe: the highest heat a lone agent reaches in ``cell`` by facing it and applying heat
    POSITION_HEATS times (the law made inert for the probe). None if the cell cannot be faced."""
    from .controllers import Run
    q = {k: np.array(v, copy=True) for k, v in params.items()}
    q["rx_activation"][:] = C.INERT_ACTIVATION
    rec = {"detector": {"kind": "cell_firing", "reaction": 0}, "laws": [{}]}
    run = Run(cfg, q, state, rec, slot)
    if not run.go_face(cell):
        return None
    best = 0
    for _ in range(POSITION_HEATS):
        if run.done():
            break
        run.step(schema.a_heat(cfg))
        best = max(best, int(run.s["cell_heat"][cell]))
    return best


def build(cfg, seed, mtype, split="train"):
    from .controllers import privileged
    chem, m = design(cfg, seed, mtype, C.REGION_OF_SPLIT[split])
    rx = C.reaction_rows(chem, [m["ci"]], [m["activation"]], [m["catalyst"]], cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    state["_mass"] = params["species_mass"]
    deposits = C.plant_deposits(cfg, state, seed, deposit_plan(mtype, m, d), reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    cell = None
    if mtype == "position":
        xs = [(y, x) for (y, x, _) in deposits[m["roles"]["X"]]]
        pl = {c: plateau(cfg, params, state, c, 0) for c in xs}
        pl = {c: v for c, v in pl.items() if v is not None}
        if len(pl) < 2:
            raise C.GenerationReject("position: fewer than 2 probeable cells")
        good = max(pl, key=lambda c: pl[c])
        rest = max(v for c, v in pl.items() if c != good)
        lo, hi = rest + POSITION_MARGIN, pl[good] - POSITION_MARGIN
        if lo > hi or hi < T_RANGE[0]:
            raise C.GenerationReject("position: no threshold separates the cells")
        T = Draws(seed, rng.STREAM_GEN, C.PH_B + 1).between(max(lo, -m["delta_e"], 1), hi)
        m["T"] = m["activation"] = T
        params["rx_activation"][0] = T
        cell = {"good": good, "bad": [c for c in pl if c != good], "plateaus": {f"{c[0]},{c[1]}": v
                                                                                  for c, v in pl.items()}}
        m["signature"]["threshold_band"] = int(T) // 8
    full, ctrls = plans(mtype, m, cell)
    rec = {"family_letter": "B", "mtype": mtype,
           "laws": [{"reaction": 0, "reactants": C.species_dict(m["reac"]), "products": C.species_dict(m["prod"]),
                     "catalyst": int(m["catalyst"]), "activation": int(m["T"]), "delta_e": int(m["delta_e"])}],
           "roles": {k: v for k, v in m["roles"].items()}, "distractor_species": [int(k) for k in m["distractors"]],
           "variables": {"mixheat": ["composition: X and Y share a cell", "temperature: heat >= T"],
                         "catheat": ["composition: catalyst C present", "temperature: heat >= T"],
                         "position": ["position: the cell's surroundings retain heat", "temperature: heat >= T"]}[mtype],
           "hidden_parameters": {"threshold": int(m["T"]), "delta_e": int(m["delta_e"]),
                                 "reactant_units": int(max(m["reac"])),
                                 **({"position_cells": {"good": list(cell["good"]), "plateaus": cell["plateaus"]}}
                                    if cell else {})},
           "manifestations": manifestations("thermal", m), "detector": {"kind": "cell_firing", "reaction": 0},
           "observables": observables("thermal", m) + ([f"grid.matter_{m['roles']['C']}"] if "C" in m["roles"] else []),
           "plan": [list(x) for x in full], "controls": [[list(x) for x in c] for c in ctrls],
           "deposits": {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()},
           "signature": m["signature"], "region": m["region"]}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    for j in range(cfg.n_agents):
        if privileged(cfg, params, state, rec, j, control=True)["any_trigger"]:
            raise C.GenerationReject("D2: control manifests")
        for cp in ctrls:
            r2 = dict(rec, plan=[list(x) for x in cp])
            if privileged(cfg, params, state, r2, j)["any_trigger"]:
                raise C.GenerationReject("D2: a one-variable control manifests")
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True, "one_variable_controls_clean": len(ctrls)}
    return params, state, rec


def generate(cfg, family, seed, split="train", max_tries=MAX_TRIES):
    mtype = family.split("-", 1)[1]
    if mtype not in MTYPES:
        raise ValueError(f"unknown family {family!r}")
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build(cfg, s, mtype, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": mtype})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
