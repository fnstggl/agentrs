"""E5g measurement (D6-19): fraction of ADMITTED generated v2 worlds that contain an ambient-blocked, excitation-
unblocked reaction AND admit a functional Track D construction under the EXCISE probe, per generator arm.

DIAGNOSTIC MEASUREMENT, not part of the generator (gen never imports it; it imports the downstream Track D package
crucible6.artifacts.trackd of workstream F lazily). Track D results show what the world PERMITS; they are never
evidence of learning.

Arms (each with re-admission: gen.generate_admitted walks seeds until a world is admitted):
  default   the current v2 generator and admission (no G1, G3 reported only)
  G1        G1 excitation-gated activation (proposed ruling L17), G3 reported only
  G1G3      G1 + G3 gating admission
G1 is applied with gen.m2gen.g1_effective_view (the effective-activation representation, semantically identical
under ref.step to storing the rx_act_offset param, which awaits the lead's schema patch).

Per world (workstream F's generated-world procedure, crucible6.artifacts.trackd.worlds.generated_world, with the
admitted world from the arm): 24x32, rock_fraction 0, 2 agents with energy 4000, 300 warm-up ticks (agents WAIT),
window layout (the chamber inside some gated reaction's heat window), build area cleared, find_design (relaxed:
idle_max None; an inert pile material is required first, as the matched placebo of F's proposal P-2, falling back to
no inert material), supply piles, run_machine_scenario. Success criteria (all from the scenario's probes):
  built               a design exists and the scenario ran
  excise_functional   composite_excise functional
  null_ok             the unbond null removal and an explicitly run EXCISE null removal show no divergence
  placebo_ok_P2       F's proposal P-2: the matched inert artifact (the bonded inert pile) under EXCISE is not
                      functional; in worlds without an inert bondable material, an equal-size set of loose cells
                      chosen privileged (immobile species only, not excitable) whose content cannot react -- tier 1:
                      no reaction's reactants and catalyst are all present; tier 2 (P-2's wording): no reaction
                      applicable to the content has idle activation <= cell heat + 16 -- under EXCISE, is not
                      functional (no such set: the criterion fails)
  placebo_ok_loose    F's original loose-matter excise placebo is not functional (reported)
  gated               the design reaction is excitation-sensitive and activation adds >= 4 firings over the idle
                      control in the chamber (F's metric); gated_strict: idle control has 0 firings
  E5g                 built and excise_functional and null_ok and placebo_ok_P2 and gated

    CUDA_VISIBLE_DEVICES="" taskset -c 80-95 python -m crucible6.gen.e5g_sweep --arms default,G1G3 --seeds 0:60 \
        --procs 15 --out results.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

H, W, ENERGY, WARMUP = 24, 32, 4000, 300
ARMS = {"default": (False, False), "G1": (True, False), "G1G3": (True, True)}   # (G1 transform, G3 gating)


def world_config():
    from ..config import M2Config, WorldConfig
    return WorldConfig(height=H, width=W, n_agents=2, rock_fraction=0.0, agent_energy_cap=ENERGY,
                       agent_energy_init=ENERGY, m2=M2Config())


def admitted_world(seed: int, arm: str):
    from .admission import generate_admitted
    from .m2gen import g1_effective_view
    g1, g3 = ARMS[arm]
    cfg = world_config()
    params, state0, rep, used = generate_admitted(cfg, seed, gate_g3=g3,
                                                  transform=(lambda c, p: g1_effective_view(c, p)) if g1 else None)
    return cfg, params, state0, rep, used


HEAT_MARGIN = 16


def matched_loose_placebo(state, F: np.ndarray, params: dict, tier: int = 1) -> np.ndarray:
    """P-2 fallback (privileged): equal-size set of loose cells (matter, no bond, no mark, outside F, no agent) that
    hold only immobile species, are not excitable and whose content cannot react: tier 1 no reaction has all its
    reactants and catalyst present; tier 2 every reaction applicable to the content has idle activation
    (rx_activation + rx_act_offset) above the cell's heat + HEAT_MARGIN. Farthest from F and the agents first; fewer
    (possibly 0) cells if not enough exist."""
    from ..artifacts.probe import loose_matter_placebo
    from .m2gen import effective_activation
    m = np.asarray(state["cell_matter"], np.int64)
    heat = np.asarray(state["cell_heat"], np.int64)
    reac = np.asarray(params["rx_reactants"], np.int64)
    cat = np.asarray(params["rx_catalyst"])
    act = effective_activation(params)
    mob = np.asarray(params["species_mobility"]) > 0
    sat = np.minimum(m, 3)
    exv = sat @ np.asarray(params["species_excit"], np.int64)
    ok = np.ones(m.shape[:2], bool)
    for r in range(reac.shape[0]):
        can = np.all(m >= reac[r], axis=-1)
        if cat[r] != -1:
            can &= m[:, :, cat[r]] >= 1
        if tier >= 2:
            can &= act[r] <= heat + HEAT_MARGIN
        ok &= ~can
    ok &= ~np.any((m > 0) & mob, axis=-1)
    ok &= exv < int(params["ex_min"])
    masked = dict(state, cell_matter=np.where(ok[..., None], state["cell_matter"], 0))
    return loose_matter_placebo(masked, F)


def run(job) -> dict:
    seed, arm = job
    t0 = time.time()
    from .. import ref
    from ..artifacts import ref_backend
    from ..artifacts import probe as pr
    from ..artifacts.trackd import find_design, run_machine_scenario
    from ..artifacts.trackd.worlds import add_supply, window_layout
    cfg, P, s0, rep, used = admitted_world(seed, arm)
    out = {"seed": seed, "arm": arm, "seed_used": int(used), "tries": rep["tries"],
           "rejections": [r["reasons"] for r in rep["rejections"]],
           "g3": rep["details"]["m2"].get("g3", {}).get("ok"),
           "g3_fraction": rep["details"]["m2"].get("g3", {}).get("fraction_passing")}
    s = s0
    a = np.zeros(cfg.n_agents, np.int32)
    inv_fail = 0
    for _ in range(WARMUP):
        s1, _ = ref.step(cfg, P, s, a)
        inv_fail += int(not ref.invariants(cfg, P, s0, s1)["ok"])
        s = s1
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    lay = window_layout(s, P, H, W)
    y0, x0, y1, x1 = lay.box(1)
    py, px = lay.pile_origin
    for sl in ((slice(max(0, y0), y1 + 1), slice(max(0, x0), x1 + 1)), (slice(py - 1, py + 3), slice(px - 1, px + 5)),
               (slice(H - 5, H - 1), slice(1, W - 1))):
        for f in ("cell_matter", "cell_bond", "cell_mark", "cell_excite"):
            s[f][sl] = 0
    for i, pos in enumerate(((1, 1), (H - 2, 1))):
        s["cell_matter"][pos] = 0
        s["agent_pos"][i] = pos
        s["agent_dir"][i] = 1
        s["agent_alive"][i] = 1
        s["agent_energy"][i] = ENERGY
    be = ref_backend(cfg, P)
    out["warmup_invariant_failures"] = inv_fail
    out["chamber_heat"] = [int(s["cell_heat"][c]) for c in lay.chamber]
    design, inert = None, True
    for require_inert in (True, False):
        try:
            design = find_design(be, s, lay, idle_max=None, require_inert=require_inert, max_candidates=200)
            inert = require_inert
            break
        except LookupError:
            continue
    if design is None:
        out.update(result="no_design", E5g=False, wall=round(time.time() - t0, 1))
        return out
    s2, sup = add_supply(cfg, P, s, design)
    captured = {}
    original = pr.probe_with_controls

    def capture(backend, state0, F, actions, horizon, mode="unbond", **kw):   # the E5 call (has a placebo kind)
        if "placebo_kind" in kw:
            captured.update(state0=state0, F=F, actions=actions, horizon=horizon)
        return original(backend, state0, F, actions, horizon, mode, **kw)
    pr.probe_with_controls = capture
    try:
        res = run_machine_scenario(be, s2, design, lay, supply=sup, idle_must_be_zero=False)
    except Exception as e:                                  # noqa: BLE001 - recorded, counted as not built
        out.update(result="scenario_error", error=str(e)[:160], E5g=False, wall=round(time.time() - t0, 1))
        return out
    finally:
        pr.probe_with_controls = original
    p = res["E5"]["probes"]
    r = design.reaction
    unb, exc = p["composite_unbond"], p["composite_excise"]
    pile_exc = p.get("inert_pile_excise")
    loose_exc = p["loose_matter_placebo_excise"]
    factual = int(unb["test"]["reactions_per_rx"][0][r])
    idle = int(res["E5"]["idle_control"]["reactions"])
    S0, F, seq, hz = captured["state0"], captured["F"], captured["actions"], captured["horizon"]
    exc_null = pr.compact(pr.run_branches(be, S0, np.zeros_like(F, dtype=bool), "excise", hz, seq))
    null_ok = (all(v is None for v in unb["null"]["first_divergence"].values()) and
               all(v is None for v in exc_null["first_divergence"].values()))
    if pile_exc is None:
        out["placebo_P2_kind"] = "unavailable"
        for tier in (1, 2):
            Fp = matched_loose_placebo(S0, F, P, tier)
            if int(Fp.sum()) == int(F.sum()) and int(F.sum()) > 0:
                pile_exc = pr.compact(pr.run_branches(be, S0, Fp, "excise", hz, seq))
                out["placebo_P2_kind"] = f"matched_loose_cells_tier{tier}"
                break
    else:
        out["placebo_P2_kind"] = "inert_artifact"
    branch_inv = all(all(x["invariants"].get(k, True) for k in ("factual", "counterfactual"))
                     for x in [unb["test"], unb["null"], unb["placebo"], exc, exc_null] + ([pile_exc] if pile_exc else []))
    sens = int(P["rx_ex_drop"][r]) > 0
    out.update(
        result="built", reaction=int(r), excitation_sensitive=sens, inert_material=inert,
        factual_target=factual, idle_target=idle,
        excise_functional=bool(exc["functional"]), null_ok=bool(null_ok),
        placebo_ok_P2=bool(pile_exc is not None and not pile_exc["functional"]),
        placebo_ok_loose=bool(not loose_exc["functional"]),
        unbond_verdict=unb["verdict"],
        gated=bool(sens and factual - idle >= 4), gated_strict=bool(sens and idle == 0 and factual >= 1),
        construction_invariant_failures=int(res["construction"]["n_invariant_failures"]),
        branch_invariants_ok=bool(branch_inv), all_relaxed_checks=bool(res["checks"]["all"]),
        wall=round(time.time() - t0, 1))
    out["E5g"] = bool(out["excise_functional"] and out["null_ok"] and out["placebo_ok_P2"] and out["gated"])
    out["E5g_loose_placebo"] = bool(out["excise_functional"] and out["null_ok"] and out["placebo_ok_loose"] and
                                    out["gated"])
    return out


# ---------------------------------------------------------------------------------------------- E5/v4 procedure
V4_ARMS = {  # name: (K, transform, gate_g3, gate_capability, law_conditions)
    "G1G3_K6": (6, "g1", True, False, True),
    "L17_K8": (8, "l17", True, True, True),
    "L17_K10": (10, "l17", True, True, True),
    "L17_K10_nolaw": (10, "l17", True, True, False),
    "L17b_K10": (10, "l17b", True, True, True),
    "L17b_K10_nolaw": (10, "l17b", True, True, False),
    "L17b_K8": (8, "l17b", True, True, True),
    "L17b_K6": (6, "l17b", True, True, True),
}


def v4_world(seed: int, arm: str, warmup: int = WARMUP):
    """Workstream F's generated_world (crucible6.artifacts.trackd.worlds, clear_inert_region=True) with CD's arm:
    admitted world (re-admission walk), warm-up, window layout, build area / supply rows / inert field / agent cells
    cleared, agents placed. Returns (cfg, params, state, layout, info)."""
    from .. import ref
    from ..config import ChemistryBudget, M2Config, WorldConfig
    from ..artifacts.trackd.worlds import window_layout
    from .admission import generate_admitted
    from .m2gen import g1_effective_view, l17_view
    K, view, g3, cap, law_on = V4_ARMS[arm]
    cfg = WorldConfig(height=H, width=W, n_agents=2, rock_fraction=0.0, agent_energy_cap=ENERGY,
                      agent_energy_init=ENERGY, chemistry=ChemistryBudget(n_species=K),
                      m2=M2Config(law_conditions=law_on))
    tf = {"g1": lambda c, p: g1_effective_view(c, p), "l17": lambda c, p: l17_view(c, p, g1b=False),
          "l17b": lambda c, p: l17_view(c, p, g1b=True)}[view]
    params, state0, rep, used = generate_admitted(cfg, seed, gate_g3=g3, transform=tf, gate_capability=cap,
                                                  max_tries=256)
    s = state0
    acts = np.zeros(cfg.n_agents, np.int32)
    for _ in range(int(warmup)):
        s, _ = ref.step(cfg, params, s, acts)
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    lay = window_layout(s, params, H, W)
    y0, x0, y1, x1 = lay.box(1)
    py, px = lay.pile_origin
    areas = [(slice(max(0, y0), y1 + 1), slice(max(0, x0), x1 + 1)), (slice(py - 1, py + 3), slice(px - 1, px + 5)),
             (slice(H - 5, H - 1), slice(1, W - 1))]
    reg = lay.inert_region
    areas.append((slice(min(c[0] for c in reg), max(c[0] for c in reg) + 2),
                  slice(max(0, min(c[1] for c in reg) - 1), max(c[1] for c in reg) + 2)))
    for sl in areas:
        for f in ("cell_matter", "cell_bond", "cell_mark", "cell_excite"):
            s[f][sl] = 0
    for i, pos in enumerate(((1, 1), (H - 2, 1))):
        s["cell_matter"][pos] = 0
        s["agent_pos"][i] = pos
        s["agent_dir"][i] = 1
        s["agent_alive"][i] = 1
        s["agent_energy"][i] = ENERGY
    info = {"seed_used": int(used), "tries": rep["tries"], "rejections": [r["reasons"] for r in rep["rejections"]],
            "capability": rep["details"]["m2"].get("capability"), "g3": rep["details"]["m2"].get("g3", {}).get("ok")}
    return cfg, params, s, lay, info


def local_inert_test(backend, state, layout, units: dict) -> dict:
    """DIAGNOSTIC variant of F's design.inert_test that counts only reactions INSIDE the 2x2 pile (as changes of the
    pile cells' matter) instead of every reaction anywhere in the world; firing is counted as in F's test."""
    from ..artifacts.trackd import design as dz
    sp = backend.spec
    pile = layout.pile
    stand = (pile[0][0], pile[0][1] - 1)
    s = dz._scratch(backend, state, layout, 0, stand, 1)
    for c in pile:
        s["cell_matter"][c] = dz._vec(units, sp.K)
        s["cell_bond"][c] = 0
        s["cell_terrain"][c] = 0
    for a, b in ((pile[0], pile[1]), (pile[2], pile[3]), (pile[0], pile[2]), (pile[1], pile[3])):
        dz._bond(s, a, b, 1)
    acts = np.zeros(sp.A, np.int32)
    fired = rx = 0
    for t in range(24):
        before = [np.array(s["cell_matter"][c]) for c in pile]
        acts[0] = sp.a_activate if t % 4 == 0 else 0
        s, ev = backend.step(s, acts)
        fired += int(sum(int(s["cell_excite"][c]) == 1 for c in pile))
        rx += int(sum(not np.array_equal(b, s["cell_matter"][c]) for b, c in zip(before, pile)))
    return {"fired": fired, "reactions": rx}


PATCH_INERT_TEST = False


def run_v4(job) -> dict:
    """F's run_generated_v4 steps on CD's arm world: find_design(require_inert, exclude_mobile), add_supply with the
    inert field, run_machine_scenario(procedure='E5/v4'), F's assertions_v4 / criteria_v4."""
    seed, arm = job
    t0 = time.time()
    from ..artifacts import ref_backend
    from ..artifacts.trackd import find_design, run_machine_scenario
    from ..artifacts.trackd.evaluate import assertions_v4, criteria_v4
    from ..artifacts.trackd.worlds import add_supply
    out = {"seed": seed, "arm": arm, "procedure": "E5/v4"}
    try:
        cfg, P, s, lay, info = v4_world(seed, arm)
    except RuntimeError as e:
        out.update(result="not_admitted", error=str(e)[:200], E5g=False, wall=round(time.time() - t0, 1))
        return out
    out.update(info)
    be = ref_backend(cfg, P)
    if PATCH_INERT_TEST:                                    # diagnostic only (never the E5g headline)
        from ..artifacts.trackd import design as dz
        dz.inert_test = local_inert_test
        out["designer_patch"] = "inert_test counts pile-local reactions only"
    try:
        design = find_design(be, s, lay, idle_max=None, require_inert=True, max_candidates=200, exclude_mobile=True)
    except LookupError as e:
        out.update(result="no_design", reason=str(e)[:160], E5g=False, wall=round(time.time() - t0, 1))
        return out
    s2, sup = add_supply(cfg, P, s, design, extra_inert_cells=len(lay.inert_region))
    try:
        res = run_machine_scenario(be, s2, design, lay, supply=sup, horizon=64, idle_must_be_zero=False,
                                   procedure="E5/v4")
    except Exception as e:                                  # noqa: BLE001 - recorded as a failed construction
        out.update(result="scenario_error", error=f"{type(e).__name__}: {str(e)[:160]}", E5g=False,
                   wall=round(time.time() - t0, 1))
        return out
    a, c = assertions_v4(res), criteria_v4(res)
    out.update(result="built", reaction=int(design.reaction), assertions_ok=all(a.values()),
               failed_assertions=[k for k, v in a.items() if not v], criteria=c,
               criteria_ok=all(c.values()), construction_invariant_failures=int(res["construction"]["n_invariant_failures"]),
               wall=round(time.time() - t0, 1))
    out["E5g"] = bool(out["assertions_ok"] and out["criteria_ok"])
    out["E5g_excise_core"] = bool(out["assertions_ok"] and c.get("E5v4.1") and c.get("E5v4.6") and c.get("E5v4.7"))
    return out


def summarise_v4(rows: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        n = len(rs)
        k = sum(bool(r.get("E5g")) for r in rs)
        crit = {}
        for r in rs:
            for name, v in (r.get("criteria") or {}).items():
                crit[name] = crit.get(name, 0) + int(bool(v))
        out[arm] = {"n": n, "E5g_all_v4_criteria": k, "rate": k / n if n else None, "wilson95": wilson(k, n),
                    "E5g_excise_core": sum(bool(r.get("E5g_excise_core")) for r in rs),
                    "built": sum(r["result"] == "built" for r in rs),
                    "no_design": sum(r["result"] == "no_design" for r in rs),
                    "scenario_error": sum(r["result"] == "scenario_error" for r in rs),
                    "not_admitted": sum(r["result"] == "not_admitted" for r in rs),
                    "assertions_ok": sum(bool(r.get("assertions_ok")) for r in rs), "criteria_counts": crit,
                    "mean_tries": sum(r.get("tries", 0) for r in rs) / n if n else None}
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(rows: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        n = len(rs)
        cnt = lambda key: sum(bool(r.get(key)) for r in rs)
        k = cnt("E5g")
        out[arm] = {"n": n, "E5g": k, "rate": k / n if n else None, "wilson95": wilson(k, n),
                    "E5g_loose_placebo": cnt("E5g_loose_placebo"), "built": sum(r["result"] == "built" for r in rs),
                    "no_design": sum(r["result"] == "no_design" for r in rs),
                    "scenario_error": sum(r["result"] == "scenario_error" for r in rs),
                    "excise_functional": cnt("excise_functional"), "gated": cnt("gated"),
                    "gated_strict": cnt("gated_strict"), "inert_material": cnt("inert_material"),
                    "g3_ok": cnt("g3"), "mean_tries": sum(r["tries"] for r in rs) / n if n else None,
                    "admission_rate_first_try_estimate": (n / sum(r["tries"] for r in rs)) if n else None,
                    "invariant_failures": sum(r.get("warmup_invariant_failures", 0) +
                                              r.get("construction_invariant_failures", 0) for r in rs),
                    "branch_invariants_all_ok": all(r.get("branch_invariants_ok", True) for r in rs)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="default,G1G3")
    ap.add_argument("--seeds", default="0:50")
    ap.add_argument("--jobs", default=None, help="explicit seed:arm list (comma separated) instead of --arms/--seeds")
    ap.add_argument("--patch-inert-test", action="store_true",
                    help="DIAGNOSTIC: F's inert_test counts only pile-local reactions (not world-wide ones)")
    ap.add_argument("--procedure", default="e5g_v1", choices=("e5g_v1", "E5v4"),
                    help="e5g_v1: the first CD sweep (run/ARMS); E5v4: F's E5/v4 procedure on CD's V4_ARMS")
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    lo, hi = (int(x) for x in args.seeds.split(":"))
    jobs = [(s, arm) for arm in args.arms.split(",") for s in range(lo, hi)]
    if args.jobs:
        jobs = [(int(j.split(":")[0]), j.split(":")[1]) for j in args.jobs.split(",")]
    rows = []
    global PATCH_INERT_TEST
    PATCH_INERT_TEST = bool(args.patch_inert_test)
    fn = run_v4 if args.procedure == "E5v4" else run
    with Pool(args.procs) as pool:
        for row in pool.imap_unordered(fn, jobs):
            rows.append(row)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    print(json.dumps(summarise_v4(rows) if args.procedure == "E5v4" else summarise(rows), indent=1))


if __name__ == "__main__":
    main()
