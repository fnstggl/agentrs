"""Family A: elementary causality (DISCOVERY_DIRECTIVE Part III 13). Short causal horizons, readily observable
consequences, several distinct mechanism types. Every world has exactly one live law (one reaction of the seed's
own atom-conserving candidate set); its species roles, compositions, energy and threshold are hidden and vary per
world. Generator / evaluator side only.

Mechanism types (``MTYPES``; the learner never receives the type, the family name or the record):

* ``intake``     one species X is a fuel: an agent carrying c (1-2) units of X that REACTs is credited delta_e > 0.
                 The reaction never fires in cells (inert activation). Consequence: own energy rises; carry changes.
* ``thermal``    X transforms (X -> products, endothermic or neutral) in a cell whose heat reaches a hidden
                 threshold T in [16, 40]. No sunlight: only agents heat cells. Consequence: the heated cell's
                 matter changes while it is kept hot (each firing cools it by |delta_e|).
* ``ignition``   X decomposes exothermically above a hidden threshold T in [16, 40]: once ignited, a deposit can keep
                 burning on its own heat. Consequence: the cell's matter changes and its heat rises beyond what was
                 applied. (Agent REACT of carried X is also credited delta_e > 0: recorded as a second manifestation.)
* ``mixing``     X + Y -> products when X and Y share a cell (activation 0, delta_e >= 0). X and Y lie in separate
                 deposits. Consequence: products appear in the cell the moment one is RELEASEd onto the other.
* ``catalysis``  X -> products in a cell that also holds a catalyst C (C is not consumed; activation 0, delta_e >=
                 0). X and C lie in separate deposits. Consequence: X keeps converting while C is present.

World admission (each requested seed walks deterministically to the first admitted world):
  (S) static: the seed's candidate set has a reaction of the type (and the split's mechanism region);
  (L) layout: deposits of the role species (and distractor species) in the agents' connected region;
  (D1) closed without acting: in the no-agent world (agents removed) the mechanism never manifests in ``horizon``
       ticks;
  (D2) reachable from the real start: the privileged plan succeeds for at least one agent slot from state0 (own
       position, empty carry, initial energy) and its control (the causal intervention replaced by WAIT) does not.
"""
from __future__ import annotations

import numpy as np

from ... import rng
from ..draws import Draws
from . import common as C

MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
FAMILIES_A = tuple(f"A-{t}" for t in MTYPES) + ("A-mixed",)

DE_INTAKE_MIN = 8          # intake: credited energy per REACT at least this (clearly above the REACT cost)
DE_ENDO_MAX = 12           # thermal: endothermic by at most this
DE_IGN_MIN = 4             # ignition: exothermic by at least this
T_RANGE = (16, 40)         # thermal / ignition hidden thresholds (2-5 consecutive APPLY_HEATs of 8 units)
MAX_TRIES = 256


def _single_reactant(chem, ci):
    nz = np.flatnonzero(chem.reac[ci])
    return int(nz[0]) if len(nz) == 1 else None


def eligible(cfg, chem, mtype: str) -> list[int]:
    """Candidate indices whose structure and energy fit the mechanism type."""
    out = []
    for ci in range(len(chem.cands)):
        reac, de = chem.reac[ci], int(chem.delta_e[ci])
        nz = np.flatnonzero(reac)
        if mtype == "intake":
            ok = len(nz) == 1 and de >= DE_INTAKE_MIN
        elif mtype == "thermal":
            ok = len(nz) == 1 and -DE_ENDO_MAX <= de <= 0
        elif mtype == "ignition":
            ok = len(nz) == 1 and de >= DE_IGN_MIN
        elif mtype == "mixing":
            ok = len(nz) == 2 and int(reac.sum()) == 2 and de >= 0
        elif mtype == "catalysis":
            ok = len(nz) == 1 and de >= 0 and any(chem.reac[ci, k] == 0 and chem.prod[ci, k] == 0
                                                  for k in range(reac.shape[0]))
        else:
            raise ValueError(mtype)
        if ok:
            out.append(ci)
    return out


def _comp(chem, k):
    return [int(v) for v in chem.comp[k]]


def signature(chem, mtype, ci, cat, T) -> dict:
    """The mechanism's structural signature (compositions, not species indices) for regions and fingerprints."""
    reac = [[_comp(chem, int(k)), int(chem.reac[ci, k])] for k in np.flatnonzero(chem.reac[ci])]
    prod = [[_comp(chem, int(k)), int(chem.prod[ci, k])] for k in np.flatnonzero(chem.prod[ci])]
    sig = {"family": "A", "mtype": mtype, "reactants": sorted(reac), "products": sorted(prod),
           "catalyst": (_comp(chem, cat) if cat >= 0 else None)}
    if T is not None:
        sig["threshold_band"] = int(T) // 8
    return sig


def design(cfg, seed: int, mtype: str, region: str | None = "A"):
    """Static part: (chem, mechanism dict) or raise GenerationReject."""
    chem = C.base_chemistry(cfg, seed)
    el = eligible(cfg, chem, mtype)
    if not el:
        raise C.GenerationReject("static: no reaction of the type")
    d = Draws(seed, rng.STREAM_GEN, C.PH_MECH)
    ci = el[d.below(len(el))]
    K = cfg.chemistry.n_species
    reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
    roles, cat, T = {}, -1, None
    nz = [int(k) for k in np.flatnonzero(reac)]
    if mtype in ("intake", "thermal", "ignition", "catalysis"):
        roles["X"] = nz[0]
    else:
        roles["X"], roles["Y"] = nz[0], nz[1]
    if mtype == "catalysis":
        free = [k for k in range(K) if reac[k] == 0 and prod[k] == 0]
        cat = free[d.below(len(free))]
        roles["C"] = cat
    roles["P"] = [int(k) for k in np.flatnonzero(prod)]
    if mtype in ("thermal", "ignition"):
        lo = max(T_RANGE[0], -de)
        T = d.between(lo, T_RANGE[1])
        act = T
    elif mtype == "intake":
        act = C.INERT_ACTIVATION
    else:
        act = 0
    sig = signature(chem, mtype, ci, cat, T)
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    used = set(nz) | ({cat} if cat >= 0 else set())
    others = [k for k in range(K) if k not in used]
    n_dis = 1 + d.below(3)
    distract = [others[i] for i in d.sample(len(others), n_dis)]
    return chem, {"ci": ci, "roles": roles, "catalyst": cat, "activation": act, "T": T, "delta_e": de,
                  "reac": reac, "prod": prod, "signature": sig, "region": reg, "distractors": distract}


def deposit_plan(mtype, m, d: Draws) -> list:
    roles = m["roles"]
    c = int(max(m["reac"]))
    plan = []
    if mtype in ("intake", "thermal", "ignition"):
        plan.append((roles["X"], 2 + d.below(3), max(2, c), 8))
    elif mtype == "mixing":
        plan.append((roles["X"], 2 + d.below(2), 2, 8))
        plan.append((roles["Y"], 2 + d.below(2), 2, 8))
    elif mtype == "catalysis":
        plan.append((roles["X"], 2 + d.below(2), max(2, c), 8))
        plan.append((roles["C"], 2 + d.below(2), 1, 6))
    for k in m["distractors"]:
        plan.append((k, 1 + d.below(2), 1, 8))
    return plan


def privileged_plan(mtype, m) -> list:
    r = m["roles"]
    c = int(m["reac"][r["X"]])
    if mtype == "intake":
        return [("grasp", r["X"], c), ("react",)]
    if mtype in ("thermal", "ignition"):
        return [("face", r["X"]), ("heat", 24)]
    if mtype == "mixing":
        return [("grasp", r["X"], 1), ("face", r["Y"], [r["X"]]), ("release", r["X"], 1), ("wait", 2)]
    if mtype == "catalysis":
        return [("grasp", r["C"], 1), ("face", r["X"], [r["C"]]), ("release", r["C"], 1), ("wait", 4)]
    raise ValueError(mtype)


def manifestations(mtype, m) -> list:
    out = []
    de = m["delta_e"]
    if mtype != "intake":
        cond = {"cell_holds": C.species_dict(m["reac"])}
        if m["catalyst"] >= 0:
            cond["catalyst_in_cell"] = int(m["catalyst"])
        if m["T"] is not None:
            cond["heat_at_least"] = int(m["T"])
        if de < 0:
            cond["heat_plus_delta_e_nonnegative"] = True
        out.append({"kind": "cell_firing", "reaction": 0, "condition": cond, "primary": True})
    out.append({"kind": "agent_react", "reaction": 0, "credit": int(de), "primary": mtype == "intake",
                "condition": {"carry_holds": C.species_dict(m["reac"]),
                              **({"carry_catalyst": int(m["catalyst"])} if m["catalyst"] >= 0 else {})}})
    return out


def observables(mtype, m) -> list:
    r = m["roles"]
    sp = sorted({r["X"], *r["P"], *([r["Y"]] if "Y" in r else []), *([r["C"]] if "C" in r else [])})
    if mtype == "intake":
        return ["vec.energy", "vec.denergy"] + [f"vec.carry_{k}" for k in sp]
    out = [f"grid.matter_{k}" for k in sp]
    if mtype in ("thermal", "ignition"):
        out.append("grid.heat")
    return out


def no_agent_state(state0: dict) -> dict:
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    s["agent_alive"][:] = 0
    s["agent_energy"][:] = 0
    return s


def closed_without_agents(cfg, params, state0, record, ticks: int) -> bool:
    from ... import ref
    from .detect import detect
    from .detect import new_mem
    s = no_agent_state(state0)
    mem = new_mem(cfg)
    for _ in range(int(ticks)):
        prev = s
        s, ev = ref.step(cfg, params, prev, np.zeros(cfg.n_agents, np.int32))
        d = detect(cfg, params, record, prev, s, ev, mem)
        if d["trigger"] or d["stage"] or int(np.asarray(ev["rx_cell_count"]).sum()) > 0:
            return False
    return True


def build(cfg, seed: int, mtype: str, split: str = "train"):
    """One try: (params, state0, record body, summary) or raise GenerationReject."""
    from .controllers import privileged
    region = C.REGION_OF_SPLIT[split]
    chem, m = design(cfg, seed, mtype, region)
    rx = C.reaction_rows(chem, [m["ci"]], [m["activation"]], [m["catalyst"]], cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    plan = deposit_plan(mtype, m, d)
    state["_mass"] = params["species_mass"]
    deposits = C.plant_deposits(cfg, state, seed, plan, reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    rec = {"family_letter": "A", "mtype": mtype,
           "laws": [{"reaction": 0, "reactants": C.species_dict(m["reac"]), "products": C.species_dict(m["prod"]),
                     "catalyst": int(m["catalyst"]), "activation": int(m["activation"]),
                     "delta_e": int(m["delta_e"])}],
           "roles": {k: v for k, v in m["roles"].items()},
           "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"threshold": m["T"], "delta_e": int(m["delta_e"]),
                                 "reactant_units": int(max(m["reac"]))},
           "manifestations": manifestations(mtype, m),
           "detector": {"kind": "agent_react" if mtype == "intake" else "cell_firing", "reaction": 0,
                        "credit_positive": mtype == "intake"},
           "observables": observables(mtype, m),
           "plan": [list(x) for x in privileged_plan(mtype, m)],
           "deposits": {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()},
           "signature": m["signature"], "region": m["region"]}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    ctrl = [privileged(cfg, params, state, rec, j, control=True) for j in range(cfg.n_agents)]
    if any(r["success"] or r["any_trigger"] for r in ctrl):
        raise C.GenerationReject("D2: control manifests")
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True}
    return params, state, rec


def generate(cfg, family: str, seed: int, split: str = "train", max_tries: int = MAX_TRIES) -> C.DiscWorld:
    if family == "A-mixed":
        mtype = MTYPES[int(seed) % len(MTYPES)]
    else:
        mtype = family.split("-", 1)[1]
        if mtype not in MTYPES:
            raise ValueError(f"unknown family {family!r}")
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build(cfg, s, mtype, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0] if str(e).startswith(("static", "D1", "D2", "deposits")) else str(e)
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": mtype})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
