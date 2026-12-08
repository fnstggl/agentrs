"""Family C: sequential mechanisms (DISCOVERY_DIRECTIVE Part III 13; Part I 12). Graded chain lengths from 2
elementary actions up to the L2 reference challenge (gen.l2, M4-thermal-L2, about 37 actions; kept as the reference,
not rebuilt here). Generator / evaluator side only.

The useful effect of every rung is the same as L2's: positive credited chemical intake (signals.intake_energy, the
Track A intake signal), obtained by burning a FUEL that only a gated CELL reaction makes. The rungs differ in what the
gate needs, so the chain grows stage by stage and every intermediate stage has its own physical, observable
consequence (matter moved into a cell, heat rising in it, new species appearing in it, energy credited):

  rung              gate of the cell reaction r* (reactants -> fuel)          privileged chain (elementary actions)
  C-fuel-front      none: the fuel lies in a deposit in front of each agent   GRASP xc, REACT                   (2-3)
  C-fuel            none: fuel deposits somewhere near (= Family A intake)    walk, GRASP xc, REACT             (~4-10)
  C-heat            heat >= T on a cell holding X                             walk, HEAT xk, GRASP fuel, REACT  (~8-16)
  C-mixheat         X and Y in one cell, heat >= T                            GRASP Y, walk, RELEASE, HEAT xk,
                                                                              GRASP fuel, REACT                 (~14-24)
  C-catmixheat      X, Y and catalyst C in one cell, heat >= T                + GRASP C, RELEASE C              (~18-32)
  C-L2 (reference)  gen.l2: gather reactants + catalyst + co-reactants,
                    load a lab cell, heat x~7, grasp fuel, REACT a gated q      (~37; CD_L2_diagnosis Q1)

Laws of a gated rung (C-heat .. C-catmixheat): r* = the seed's endothermic candidate (delta_e = -D < 0) with the
rung's reactant structure and catalyst, activation T in [16, 40], and the fuel reaction q = r*'s exact reverse
(products of r* -> reactants of r*, delta_e = +D, inert in cells, no catalyst), listed FIRST so that REACT burns fuel
when the agent carries it. No deposit holds a fuel species. Hence (the L2 property, exactly): without r*'s cell
firing, fuel exists only after the agent's own REACT of r* (credit -D), so every ungated combination of REACTs has
total credit <= 0 (a REACT cycle nets 0 and costs 2 react_cost); positive credited intake needs the gate. The thermal
energy the agent pours into the cell is what the fuel stores.

Detection (record detector kind ``chain_credit``): an agent's cumulative credited chemistry over REACTs of {q, r*}
in the episode becomes positive (the L2 I-event, D6-74 ruling 3). Stage manifestations (``stages``) are reported:
fuel made in a cell (r* cell firing), fuel carried, fuel burnt.
"""
from __future__ import annotations

import numpy as np

from ... import rng, schema
from ...schema import DIRS, TERRAIN_ROCK
from ..draws import Draws
from . import common as C
from .family_a import DE_INTAKE_MIN, closed_without_agents

RUNGS = ("fuel-front", "fuel", "heat", "mixheat", "catmixheat")
FAMILIES_C = tuple(f"C-{r}" for r in RUNGS)
T_RANGE = (16, 40)
D_RANGE = (4, 40)          # |delta_e| of r* (= the credit of burning one fuel set)
MAX_TRIES = 512


def rung_config(cfg):
    return cfg


def _eligible(chem, rung):
    K = chem.reac.shape[1]
    out = []
    for ci in range(len(chem.cands)):
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = np.flatnonzero(reac)
        if rung in ("fuel-front", "fuel"):
            ok = len(nz) == 1 and de >= DE_INTAKE_MIN
        else:
            if not (D_RANGE[0] <= -de <= D_RANGE[1]):
                continue
            if rung == "heat":
                ok = len(nz) == 1
            else:
                ok = len(nz) == 2 and int(reac.sum()) == 2
            if ok and rung == "catmixheat":
                ok = any(reac[k] == 0 and prod[k] == 0 for k in range(K))
        if ok:
            out.append(ci)
    return out


def _reverse_index(chem, ci):
    for cj in range(len(chem.cands)):
        if np.array_equal(chem.reac[cj], chem.prod[ci]) and np.array_equal(chem.prod[cj], chem.reac[ci]):
            return cj
    return None


def design(cfg, seed, rung, region):
    chem = C.base_chemistry(cfg, seed)
    el = _eligible(chem, rung)
    if not el:
        raise C.GenerationReject("static: no reaction of the rung")
    d = Draws(seed, rng.STREAM_GEN, C.PH_CHAIN)
    ci = el[d.below(len(el))]
    K = cfg.chemistry.n_species
    reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
    nz = [int(k) for k in np.flatnonzero(reac)]
    roles = {"X": nz[0]}
    if len(nz) > 1:
        roles["Y"] = nz[1]
    cat, T = -1, None
    fuel = [int(k) for k in np.flatnonzero(prod)]
    if rung in ("fuel-front", "fuel"):
        picks, acts, cats = [ci], [C.INERT_ACTIVATION], [-1]
        roles["F"] = [roles["X"]]
        sig = {"family": "C", "rung": rung, "fuel": sorted([[list(map(int, chem.comp[k])), int(reac[k])] for k in nz])}
    else:
        cj = _reverse_index(chem, ci)
        if cj is None:
            raise C.GenerationReject("static: no reverse")
        if rung == "catmixheat":
            free = [k for k in range(K) if reac[k] == 0 and prod[k] == 0]
            cat = free[d.below(len(free))]
            roles["C"] = cat
        T = d.between(max(T_RANGE[0], -de), T_RANGE[1])
        roles["F"] = fuel
        # q (fuel burnt by REACT) first, then the gated cell reaction r*
        picks, acts, cats = [cj, ci], [C.INERT_ACTIVATION, T], [-1, cat]
        sig = {"family": "C", "rung": rung,
               "reactants": sorted([[list(map(int, chem.comp[k])), int(reac[k])] for k in nz]),
               "fuel": sorted([[list(map(int, chem.comp[k])), int(prod[k])] for k in fuel]),
               "catalyst": (list(map(int, chem.comp[cat])) if cat >= 0 else None), "threshold_band": int(T) // 8}
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    used = set(nz) | set(fuel) | ({cat} if cat >= 0 else set())
    others = [k for k in range(K) if k not in used]
    n_dis = min(len(others), 1 + d.below(2))
    distract = [others[i] for i in d.sample(len(others), n_dis)] if others else []
    return chem, {"picks": picks, "acts": acts, "cats": cats, "ci": ci, "roles": roles, "T": T, "D": -de if rung not in ("fuel-front", "fuel") else de,
                  "reac": reac, "prod": prod, "signature": sig, "region": reg, "distractors": distract}


def deposit_plan(rung, m, d):
    r = m["roles"]
    c = int(max(m["reac"]))
    plan = []
    if rung in ("fuel-front", "fuel"):
        plan.append((r["X"], 2 + d.below(3), max(2, c), 8))
    else:
        plan.append((r["X"], 2 + d.below(2), max(2, c), 8))
        if "Y" in r:
            plan.append((r["Y"], 2 + d.below(2), 2, 8))
        if "C" in r:
            plan.append((r["C"], 2 + d.below(2), 1, 6))
    for k in m["distractors"]:
        plan.append((k, 1 + d.below(2), 1, 8))
    return plan


def privileged_plan(rung, m) -> list:
    r = m["roles"]
    c = int(m["reac"][r["X"]])
    if rung == "fuel-front":
        return [("grasp_front", r["X"], c), ("react",)]
    if rung == "fuel":
        return [("grasp", r["X"], c), ("react",)]
    fuel = [[int(k), int(m["prod"][k])] for k in r["F"]]
    plan = []
    if rung == "heat":
        plan.append(("face", r["X"]))
    else:
        plan.append(("grasp", r["Y"], 1))
        if rung == "catmixheat":
            plan.append(("grasp", r["C"], 1))
        excl = [r["Y"]] + ([r["C"]] if rung == "catmixheat" else [])
        plan.append(("face", r["X"], excl))
        plan.append(("release", r["Y"], 1))
        if rung == "catmixheat":
            plan.append(("release", r["C"], 1))
    plan.append(("heat_until", [k for k, _ in fuel], 32))
    for k, n in fuel:
        plan.append(("grasp_front", k, n))
    plan.append(("react",))
    return plan


def plant_front(cfg, state, seed, k, lo, hi, mass):
    """C-fuel-front: turn each agent to face a non-ROCK, unoccupied neighbour and put a deposit of k there."""
    d = Draws(seed, rng.STREAM_GEN, C.PH_DEPOSITS)
    H, W = cfg.height, cfg.width
    occ = {tuple(int(v) for v in p) for p in state["agent_pos"]}
    out = []
    for j in range(cfg.n_agents):
        y, x = (int(v) for v in state["agent_pos"][j])
        dirs = [dd for dd in range(4) if 0 <= y + DIRS[dd][0] < H and 0 <= x + DIRS[dd][1] < W and
                state["cell_terrain"][y + DIRS[dd][0], x + DIRS[dd][1]] != TERRAIN_ROCK and
                (y + DIRS[dd][0], x + DIRS[dd][1]) not in occ]
        if not dirs:
            raise C.GenerationReject("deposits: no free front cell")
        dd = int(state["agent_dir"][j]) if int(state["agent_dir"][j]) in dirs else dirs[d.below(len(dirs))]
        state["agent_dir"][j] = dd
        fy, fx = y + DIRS[dd][0], x + DIRS[dd][1]
        u = d.between(lo, hi)
        state["cell_matter"][fy, fx, k] += u
        occ.add((fy, fx))
        out.append((fy, fx, u))
    if np.any((state["cell_matter"].astype(np.int64) @ np.asarray(mass).astype(np.int64)) >= cfg.solid_mass):
        raise C.GenerationReject("deposits: a deposit cell is solid")
    return out


def build(cfg, seed, rung, split="train"):
    from .controllers import privileged
    chem, m = design(cfg, seed, rung, C.REGION_OF_SPLIT[split])
    rx = C.reaction_rows(chem, m["picks"], m["acts"], m["cats"], cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    state["_mass"] = params["species_mass"]
    deposits = {}
    if rung == "fuel-front":
        deposits[m["roles"]["X"]] = plant_front(cfg, state, seed, m["roles"]["X"], max(2, int(max(m["reac"]))), 8,
                                                params["species_mass"])
        plan = [(k, 1 + d.below(2), 1, 8) for k in m["distractors"]]
        reach2 = reach.copy()
        for k, cells in deposits.items():
            for (y, x, _) in cells:
                reach2[y, x] = False
        for k, v in C.plant_deposits(cfg, state, seed + 1, plan, reach2).items():
            deposits.setdefault(k, []).extend(v)
    else:
        deposits = C.plant_deposits(cfg, state, seed, deposit_plan(rung, m, d), reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    gated = rung not in ("fuel-front", "fuel")
    qi, ri = (0, 1) if gated else (0, 0)
    laws = []
    for idx in range(len(m["picks"])):
        laws.append({"reaction": idx, "reactants": C.species_dict(rx["rx_reactants"][idx]),
                     "products": C.species_dict(rx["rx_products"][idx]), "catalyst": int(rx["rx_catalyst"][idx]),
                     "activation": int(rx["rx_activation"][idx]), "delta_e": int(rx["rx_delta_e"][idx]),
                     "role": ("fuel_reaction" if idx == qi else "gated_cell_reaction") if gated else "fuel_reaction"})
    stages = (["fuel_carried", "fuel_burnt"] if not gated else
              (["reagent_loaded"] if rung != "heat" else []) + ["fuel_made", "fuel_carried", "fuel_burnt"])
    rec = {"family_letter": "C", "mtype": rung, "laws": laws, "n_reactions": len(laws),
           "roles": {k: v for k, v in m["roles"].items()}, "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"threshold": m["T"], "fuel_credit": int(m["D"]),
                                 "reactant_units": int(max(m["reac"]))},
           "detector": {"kind": "chain_credit", "reaction": ri, "fuel_reaction": qi,
                        "credit_reactions": sorted({qi, ri})},
           "stages": stages,
           "manifestations": ([{"kind": "cell_firing", "reaction": ri, "stage": "fuel_made",
                                "condition": {"cell_holds": C.species_dict(m["reac"]), "heat_at_least": int(m["T"]),
                                              **({"catalyst_in_cell": int(m["roles"]["C"])} if "C" in m["roles"] else {})}}]
                              if gated else []) +
                             [{"kind": "agent_react", "reaction": qi, "stage": "fuel_burnt", "credit": int(m["D"]),
                               "primary": True}],
           "observables": ["vec.energy", "vec.denergy"] + [f"vec.carry_{k}" for k in m["roles"]["F"]] +
                          ([f"grid.matter_{k}" for k in sorted({*m["roles"]["F"], m["roles"]["X"]})] + ["grid.heat"]
                           if gated else []),
           "plan": [list(x) for x in privileged_plan(rung, m)],
           "deposits": {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()},
           "signature": m["signature"], "region": m["region"]}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    ctrl = [privileged(cfg, params, state, rec, j, control=True) for j in range(cfg.n_agents)]
    if any(r["success"] for r in ctrl):
        raise C.GenerationReject("D2: control manifests")
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True}
    return params, state, rec


def generate(cfg, family, seed, split="train", max_tries=MAX_TRIES):
    rung = family.split("-", 1)[1]
    if rung not in RUNGS:
        raise ValueError(f"unknown family {family!r}")
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build(cfg, s, rung, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": rung})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
