"""E5g re-measurement with designer v5 (D6-19 E5g; CD's E5g sweep, docs/status/CD.json "e5g_calibration_v2").

DIAGNOSTIC MEASUREMENT of generated-world construction affordance, never acceptance evidence by itself. TRACK D: what
the world permits, never evidence of learning.

Per seed (identical worlds to CD's sweep): ``gen.e5g_sweep.v4_world(seed, arm)`` (CD's arm, re-admission walk, F's
generated-world setup), then
  * a PERFECT-DESIGNER necessary-condition analysis of the wire + chamber template (privileged law reading):
      N_I  an inert species: immobile, bondable alone, not excitable at that load, no reactant/catalyst of any reaction
      N_C  an immobile law-conducting self-bondable wire w and an excitation-sensitive reaction r with immobile
           reactants/catalyst such that w + n reactant sets (any n in 1..6) is bondable (to itself and w), excitable,
           not inhibitory (an inhibitory first chamber cell blocks the second, so E5v4.5 cannot pass) and conducts
      N_H  a machine placement (the window_layout scan) whose wire cells can fire (heat >= ex_energy + 2) and whose
           two chamber cells lie in r's gated window [max(ex_energy + 2, A - drop, -delta_e), A - 1]
    N = N_I and some (w, r) with N_C and N_H: worlds failing N offer NO construction of this template even for a
    perfect designer (an upper bound on what any designer can reach with this template);
  * designer v5 (``find_design_v5``) on window_layout's placement, the frozen E5/v4 scenario and evaluator
    (``run_machine_scenario(procedure='E5/v4')``, ``assertions_v4``, ``criteria_v4``): E5g = every assertion,
    precondition and criterion holds (CD's definition).
Classes: bound_no_construction | designer_miss (N holds, no design) | controller_miss (design, scenario error) |
built_not_E5g | E5g.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 96-103 \\
        /workspace/venvs/crucible/bin/python -m crucible6.artifacts.trackd.e5g --arm L17b_K10 --seeds 0:50 \\
        --procs 8 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def necessary_conditions(cfg, P, state, H: int, W: int, n_sets=(6, 5, 4, 3, 2, 1)) -> dict:
    from .design import MachineLayout, _compositions, bondable, conducts_law, law_props
    from .machine import gated_activation
    K = cfg.chemistry.n_species
    bond_max = int(cfg.m2.bond_max)
    cap = int(cfg.carry_cap)
    mob = {int(k) for k in np.flatnonzero(np.asarray(P["species_mobility"]) > 0)}
    reac = np.asarray(P["rx_reactants"], np.int64)
    cat = np.asarray(P["rx_catalyst"], np.int64)
    drop = np.asarray(P["rx_ex_drop"], np.int64)
    de = np.asarray(P["rx_delta_e"], np.int64)
    react_any = {int(k) for k in np.flatnonzero(reac.sum(0))} | {int(c) for c in cat if c >= 0}
    exmin = int(np.asarray(P["ex_min"]))
    inert = [k for k in range(K) if k not in mob and k not in react_any and
             any(bondable(P, {k: u}, {k: u}) and law_props(P, {k: u})["exv"] < exmin for u in (1, 2, 3))]
    wires = [w for w in _compositions(K) if not set(w) & mob and bondable(P, w, w) and conducts_law(P, w, bond_max)]
    e = int(np.asarray(P["ex_energy"]))
    windows = {}
    for r in range(len(drop)):
        if drop[r] <= 0:
            continue
        A = gated_activation(P, r)
        lo, hi = max(e + 2, A - int(drop[r]), -int(de[r]) if de[r] < 0 else 0), A - 1
        if lo <= hi:
            windows[r] = (lo, hi)
    pairs = []
    for r, (lo, hi) in windows.items():
        rk = {int(k) for k in np.flatnonzero(reac[r])} | ({int(cat[r])} if cat[r] >= 0 else set())
        if rk & mob:
            continue
        for w in wires:
            ok = False
            for sets in n_sets:
                cu = dict(w)
                for k in np.flatnonzero(reac[r]):
                    cu[int(k)] = cu.get(int(k), 0) + sets * int(reac[r, k])
                if cat[r] >= 0:
                    cu[int(cat[r])] = cu.get(int(cat[r]), 0) + 1
                if sum(cu.values()) <= cap and not set(cu) & mob and bondable(P, cu, cu) and bondable(P, w, cu) \
                        and conducts_law(P, cu, bond_max):
                    ok = True
                    break
            if ok:
                pairs.append(r)
                break
    heat = np.asarray(state["cell_heat"], np.int64)
    placed = []
    for r in sorted(set(pairs)):
        lo, hi = windows[r]
        found = False
        for row in range(2, H - 9):
            for x0 in range(2, W - 12):
                lay = MachineLayout(row=row, x0=x0, pile_origin=(row + 3, x0 + 2))
                if min(heat[c] for c in lay.wire) < e + 2:
                    continue
                if all(lo <= heat[c] <= hi for c in lay.chamber):
                    found = True
                    break
            if found:
                break
        if found:
            placed.append(r)
    return {"N_I": bool(inert), "inert_species": inert, "N_W": bool(wires), "n_wires": len(wires),
            "gated_windows": {str(k): list(v) for k, v in windows.items()}, "N_C_reactions": sorted(set(pairs)),
            "N_H_reactions": placed, "N": bool(inert) and bool(placed)}


def run_seed(job) -> dict:
    seed, arm = job[:2]
    designer = job[2] if len(job) > 2 else "v5"
    t0 = time.time()
    from ...gen.e5g_sweep import H, W, v4_world
    from ..backends import ref_backend
    from .design import find_design_v5, find_design_v6
    from .evaluate import assertions_v4, criteria_v4
    from .machine import gated_activation, run_machine_scenario
    from .worlds import add_supply
    from .design import DESIGNER_V5, DESIGNER_V6
    fd = find_design_v6 if designer == "v6" else find_design_v5
    out = {"seed": seed, "arm": arm, "designer": DESIGNER_V6 if designer == "v6" else DESIGNER_V5,
           "procedure": "E5/v4 (frozen)"}
    try:
        cfg, P, s, lay, info = v4_world(seed, arm)
    except RuntimeError as e:
        out.update(result="not_admitted", error=str(e)[:200], E5g=False)
        return out
    out.update(seed_used=info["seed_used"], tries=info["tries"], capability=info.get("capability"), g3=info.get("g3"))
    nc = necessary_conditions(cfg, P, s, H, W)
    out["necessary"] = nc
    heat = np.asarray(s["cell_heat"])
    ch = [int(heat[c]) for c in lay.chamber]
    in_win = [r for r in nc["N_H_reactions"]
              if all(nc["gated_windows"][str(r)][0] <= h <= nc["gated_windows"][str(r)][1] for h in ch)]
    out["layout"] = {"row": lay.row, "x0": lay.x0, "chamber_heat": ch, "feasible_reactions_in_window": in_win}
    be = ref_backend(cfg, P)
    try:
        d = fd(be, s, lay, idle_max=None, require_inert=True, max_candidates=200, exclude_mobile=True)
    except LookupError as e:
        out.update(result="no_design", reason=str(e)[:200], E5g=False, wall=round(time.time() - t0, 1))
        out["class"] = "designer_miss" if nc["N"] else "bound_no_construction"
        if nc["N"]:                                         # layout (one placement per world) vs scratch dynamics
            out["miss_kind"] = "dynamics" if in_win else "layout"
        return out
    lo_hi = nc["gated_windows"].get(str(d.reaction))
    out["design"] = {"reaction": int(d.reaction), "bond_strength": int(d.bond_strength),
                     "gated_activation": gated_activation(P, int(d.reaction)), "window": lo_hi,
                     "wire": {str(k): v for k, v in d.wire_units.items()},
                     "chamber": {str(k): v for k, v in d.chamber_units.items()},
                     "inert": {str(k): v for k, v in (d.inert_units or {}).items()}, "tried": d.scratch["tried"]}
    s2, sup = add_supply(cfg, P, s, d, extra_inert_cells=len(lay.inert_region))
    try:
        res = run_machine_scenario(be, s2, d, lay, supply=sup, horizon=64, idle_must_be_zero=False,
                                   procedure="E5/v4")
    except Exception as e:                                  # noqa: BLE001 - a failed scripted construction
        out.update(result="scenario_error", error=f"{type(e).__name__}: {str(e)[:200]}", E5g=False,
                   wall=round(time.time() - t0, 1))
        out["class"] = "controller_miss" if nc["N"] else "bound_no_construction"
        return out
    a, c = assertions_v4(res), criteria_v4(res)
    out.update(result="built", failed_assertions=[k for k, v in a.items() if not v],
               failed_criteria=[k for k, v in c.items() if not v], E5g=bool(all(a.values()) and all(c.values())),
               preconditions={k: v for k, v in res["E5v4"]["preconditions"].items() if k != "zone_cells"},
               wall=round(time.time() - t0, 1))
    out["class"] = "E5g" if out["E5g"] else "built_not_E5g"
    return out


def summarise(rows: list) -> dict:
    n = len(rows)
    k = sum(bool(r.get("E5g")) for r in rows)
    cls = {}
    for r in rows:
        cls[r.get("class", r["result"])] = cls.get(r.get("class", r["result"]), 0) + 1
    nN = sum(bool((r.get("necessary") or {}).get("N")) for r in rows)
    fa = {}
    for r in rows:
        for x in r.get("failed_assertions", []) + r.get("failed_criteria", []):
            fa[x] = fa.get(x, 0) + 1
    return {"n": n, "E5g": k, "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n),
            "classes": cls, "necessary_condition_N_holds": nN,
            "upper_bound_rate_template": round(nN / n, 4) if n else None, "upper_bound_wilson95": wilson(nN, n),
            "E5g_given_N": f"{k}/{nN}", "built": sum(r["result"] == "built" for r in rows),
            "no_design": sum(r["result"] == "no_design" for r in rows),
            "scenario_error": sum(r["result"] == "scenario_error" for r in rows),
            "built_failures": fa,
            "designer_miss_kinds": {kd: sum(1 for r in rows if r.get("miss_kind") == kd) for kd in ("layout", "dynamics")},
            "necessary_breakdown": {"N_I": sum(bool((r.get("necessary") or {}).get("N_I")) for r in rows),
                                    "N_C": sum(bool((r.get("necessary") or {}).get("N_C_reactions")) for r in rows),
                                    "N_H": sum(bool((r.get("necessary") or {}).get("N_H_reactions")) for r in rows)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="L17b_K10")
    ap.add_argument("--seeds", default="0:50")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--designer", default="v5", choices=("v5", "v6"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split(":"))
    jobs = [(s, arm, a.designer) for arm in a.arm.split(",") for s in range(lo, hi)]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = pool.map(run_seed, jobs, chunksize=1)
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    summ = {arm: summarise([r for r in rows if r["arm"] == arm]) for arm in sorted({r["arm"] for r in rows})}
    summ["_meta"] = {"wall_s": round(time.time() - t0, 1), "jobs": len(jobs), "designer": a.designer,
                     "procedure": "E5/v4 frozen (run_machine_scenario + assertions_v4/criteria_v4)"}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
