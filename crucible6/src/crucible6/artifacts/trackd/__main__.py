"""Track D E3/E4/E5 procedure runner (docs/status/F.json "evidence_procedure").

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 PYTHONPATH=src taskset -c 96-103 \\
        /workspace/venvs/crucible/bin/python -m crucible6.artifacts.trackd --variants all --kind pilot --out x.json

``--kind evidence`` is refused unless the backend is evidence-grade (the reference backend on v2 worlds) and the
simulator and artifact sources are committed (clean tree), so an evidence file always names a reproducible commit.
TRACK D output shows the world permits construction; it is never evidence of learning.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..backends import prototype_backend, ref_backend
from .design import MachineLayout, find_design
from .machine import SIM_SOURCES_V2, run_machine_scenario, simulator_hashes
from .worlds import (DEV_VARIANTS, LIMIT_VARIANTS, VARIANTS, add_supply, designed_world, generated_world,
                     prototype_world)

SCHEMA = "crucible6.trackd.e345/1"
SCHEMA_E5V2 = "crucible6.trackd.e5v2/1"
SCHEMA_E5V3 = "crucible6.trackd.e5v3/1"
SCHEMA_E5V4 = "crucible6.trackd.e5v4/1"


def _git() -> dict:
    root = Path(__file__).resolve().parents[4]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "src"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return {"commit": commit, "src_dirty": bool(dirty)}
    except Exception as e:                                    # pragma: no cover
        return {"commit": None, "src_dirty": None, "error": str(e)}


def summarize(res: dict) -> dict:
    e3, e4, e5 = res["E3"], res["E4"], res["E5"]
    main = e5["probes"]["composite_unbond"]
    return {
        "checks": res["checks"],
        "design": {k: res["design"][k] for k in ("wire_units", "chamber_units", "inert_units", "bond_strength",
                                                  "reaction", "product")},
        "construction": {"ticks": res["construction"]["ticks"],
                         "attach_ok": res["construction"]["actions"].get("ATTACH", {}).get("ok", 0),
                         "invariant_failures": res["construction"]["n_invariant_failures"],
                         "state_edits_after_setup": res["construction"]["state_edits_after_setup"]},
        "E3": {"chamber_create": e3["create_record"], "chamber_builders": e3["builders"],
               "chamber_alone": {"verdict": e3["probe_chamber_alone"]["verdict"],
                                 "reactions": e3["probe_chamber_alone"]["test"]["reactions"],
                                 "first_divergence": e3["probe_chamber_alone"]["test"]["first_divergence"]},
               "wire_builders": e3["wire_builders"],
               "wire_alone_functional": e3["probe_wire_alone"]["functional"]},
        "E4": {k: e4[k] for k in ("composite_id", "older_id_survives", "absorbed", "incorporating_agents",
                                  "composite_parts")},
        "E5": {"verdict": main["verdict"], "first_divergence": main["test"]["first_divergence"],
               "reactions": main["test"]["reactions"],
               "target_reactions": [main["test"]["reactions_per_rx"][0][res["design"]["reaction"]],
                                    main["test"]["reactions_per_rx"][1][res["design"]["reaction"]]],
               "null": main["null"]["first_divergence"],
               "inert_placebo": main["placebo"]["first_divergence"],
               "loose_placebo_functional": e5["probes"]["loose_matter_placebo_unbond"]["functional"],
               "idle_reactions": e5["idle_control"]["reactions"],
               "harvested_product": e5["factual"]["agent1_carry_product"],
               "excise_functional": e5["probes"]["composite_excise"]["functional"],
               "placebo_kind": main["placebo"]["kind"],
               "relocate_functional": e5["probes"]["composite_relocate"]["functional"],
               "dependency_depth": e5["dependency"]["depth"], "probe_sink": e5["main_probe_sink"]},
        "reuse": res["lineage"]["reuse"],
        "push": res["push"],
        "wall_s": res["wall_s"],
    }


def run_variant(variant: str, backend_name: str, horizon: int, procedure: str = "E5/v1") -> dict:
    """One world: a designed variant, ``generated:<seed>`` (gen v2 world, coldest layout, relaxed designer:
    activation must add >= 4 reactions over idle; inert placebo optional), or the prototype."""
    t = time.time()
    if variant.startswith("generated:"):
        cfg, params, state, info = generated_world(int(variant.split(":", 1)[1]))
        be = ref_backend(cfg, params)
        lay = info["layout"]
        try:
            design = find_design(be, state, lay, idle_max=None, require_inert=False, max_candidates=200)
        except LookupError as e:
            return {"no_design": str(e), "world": {"variant": variant, "setup": info["setup"],
                                                   "chamber_heat": info["chamber_heat"],
                                                   "heat_range": info["heat_range"]}}
        state, supply = add_supply(cfg, params, state, design)
        res = run_machine_scenario(be, state, design, lay, supply=supply, horizon=horizon, idle_must_be_zero=False,
                                   procedure=procedure)
        res["design_wall_s"] = round(time.time() - t - res["wall_s"], 2)
        res["world"] = {"variant": variant, "setup": info["setup"], "seed_used": info["seed_used"],
                        "chamber_heat": info["chamber_heat"], "heat_range": info["heat_range"],
                        "cfg_json": cfg.to_json()}
        return res
    if backend_name == "prototype":
        cfg, params, state, info = prototype_world()
        be = prototype_backend(cfg, params)
    else:
        cfg, params, state, info = designed_world(variant)
        be = ref_backend(cfg, params)
    lay = MachineLayout()
    design = find_design(be, state, lay)
    res = run_machine_scenario(be, state, design, lay, supply=info["supply"], horizon=horizon, procedure=procedure)
    res["design_wall_s"] = round(time.time() - t - res["wall_s"], 2)
    res["world"] = {"variant": variant, "setup": info["setup"], "species": info["species"],
                    "cfg_json": cfg.to_json() if hasattr(cfg, "to_json") else repr(cfg)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all", help="comma list of designed-world variants, 'all', or 'limits'")
    ap.add_argument("--generated", default="", help="comma list of generator seeds (gen v2 worlds; replaces --variants)")
    ap.add_argument("--backend", default="ref", choices=("ref", "prototype"))
    ap.add_argument("--horizon", type=int, default=64, help="probe horizon N (fixed in the registry, ruling L10)")
    ap.add_argument("--kind", default="pilot", choices=("pilot", "evidence"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true", help="also write the full per-variant results")
    ap.add_argument("--procedure", default="E5v1", choices=("E5v1", "E5v2", "E5v3", "E5v4"),
                    help="E5v1: the registered v1 procedure; E5v2: docs/status/F.json section E5/v2 (designed variants "
                         "gate; --generated worlds are REPORTED only)")
    ap.add_argument("--generated-reported", default="", help="E5v2/E5v3: comma list of generator seeds run as a "
                    "REPORTED, non-gating section (only once CD's calibrated generator has landed)")
    ap.add_argument("--generator", default="G1G3", choices=("default", "G1G3"),
                    help="E5v3 generated section: CD's calibrated arm G1G3 (default) or the uncalibrated generator")
    a = ap.parse_args(argv)
    names = (list(VARIANTS) if a.variants == "all" else list(LIMIT_VARIANTS) if a.variants == "limits"
             else list(DEV_VARIANTS) if a.variants == "dev" else a.variants.split(","))
    if a.generated:
        names = [f"generated:{x}" for x in a.generated.split(",")]
    if a.backend == "prototype":
        names = ["prototype"]
    if a.procedure == "E5v2":
        return main_e5v2(a, names)
    if a.procedure == "E5v3":
        return main_e5v3(a, names)
    if a.procedure == "E5v4":
        return main_e5v4(a, names)
    git = _git()
    if a.kind == "evidence":
        if a.backend != "ref":
            print("refused: evidence requires the reference backend on v2 worlds", file=sys.stderr)
            return 2
        if git.get("src_dirty") is not False:
            print("refused: evidence requires a clean, committed src tree", file=sys.stderr)
            return 2
    out = {"schema": SCHEMA, "track": "D", "kind": a.kind, "backend": a.backend, "horizon": a.horizon,
           "note": "TRACK D: shows the world permits construction; never evidence that a learner invents",
           "git": git, "simulator_hashes": simulator_hashes(),
           "host": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
           "variants": {}, "full": {} if a.full else None}
    t0 = time.time()
    for v in names:
        res = run_variant(v, a.backend, a.horizon)
        if "no_design" in res:
            out["variants"][v] = {"checks": {"all": False}, "no_design": res["no_design"], "world": res["world"]}
            print(f"{v}: no machine found ({res['no_design'][:80]})", file=sys.stderr)
            continue
        out["variants"][v] = summarize(res)
        out["variants"][v]["world"] = {k: res["world"][k] for k in res["world"] if k != "cfg_json"}
        if a.full:
            out["full"][v] = res
        print(f"{v}: all={res['checks']['all']} E5={res['E5']['verdict']} "
              f"reactions={res['E5']['probes']['composite_unbond']['test']['reactions']} "
              f"ticks={res['construction']['ticks']} wall={res['wall_s']}s", file=sys.stderr)
    out["passed"] = sum(1 for v in out["variants"].values() if v["checks"]["all"])
    out["total"] = len(out["variants"])
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=lambda o: o.tolist()
                                      if hasattr(o, "tolist") else str(o)))
    print(f"{out['passed']}/{out['total']} variants meet every proposed criterion -> {a.out}", file=sys.stderr)
    return 0


def run_generated_v3(seed: str, horizon: int, generator: str) -> dict:
    """E5/v3 on one generated world (REPORTED only): CD's calibrated generator arm, inert field cleared, relaxed
    designer that REQUIRES an inert bondable material (the matched-placebo field needs one)."""
    cfg, params, state, info = generated_world(int(seed), generator=generator, clear_inert_region=True)
    be = ref_backend(cfg, params)
    lay = info["layout"]
    try:
        design = find_design(be, state, lay, idle_max=None, require_inert=True, max_candidates=200)
    except LookupError as e:
        return {"no_design": str(e), "world": {k: info[k] for k in ("variant", "setup", "generator", "chamber_heat")}}
    state, supply = add_supply(cfg, params, state, design, extra_inert_cells=len(lay.inert_region))
    res = run_machine_scenario(be, state, design, lay, supply=supply, horizon=horizon, idle_must_be_zero=False,
                               procedure="E5/v3")
    res["world"] = {k: info[k] for k in ("variant", "setup", "generator", "seed_used", "chamber_heat")}
    return res


def run_generated_v4(seed: str, horizon: int, generator: str) -> dict:
    """E5/v4 on one generated world (REPORTED only); as run_generated_v3 with procedure E5/v4."""
    cfg, params, state, info = generated_world(int(seed), generator=generator, clear_inert_region=True)
    be = ref_backend(cfg, params)
    lay = info["layout"]
    try:
        design = find_design(be, state, lay, idle_max=None, require_inert=True, max_candidates=200,
                             exclude_mobile=True)
    except LookupError as e:
        return {"no_design": str(e), "world": {k: info[k] for k in ("variant", "setup", "generator", "chamber_heat")}}
    state, supply = add_supply(cfg, params, state, design, extra_inert_cells=len(lay.inert_region))
    res = run_machine_scenario(be, state, design, lay, supply=supply, horizon=horizon, idle_must_be_zero=False,
                               procedure="E5/v4")
    res["world"] = {k: info[k] for k in ("variant", "setup", "generator", "seed_used", "chamber_heat")}
    return res


def main_e5v4(a, names) -> int:
    """E5/v4: the registered 7 designed variants gate; ``--variants dev`` runs the DEVELOPMENT set (never evidence:
    --kind evidence is refused for dev variants)."""
    from .evaluate import assertions_v4, criteria_v4, verdict_v4
    git = _git()
    designed = [v for v in names if not v.startswith("generated:")]
    dev = any(v in DEV_VARIANTS for v in designed)
    if a.kind == "evidence" and (a.backend != "ref" or git.get("src_dirty") is not False or dev):
        print("refused: evidence requires the reference backend, a clean committed src tree and no dev variant",
              file=sys.stderr)
        return 2
    out = {"schema": SCHEMA_E5V4, "procedure": "E5/v4", "definition": "D6-21 + E5/v4 preconditions", "track": "D",
           "kind": "development" if dev else a.kind, "backend": a.backend, "horizon": a.horizon,
           "generator_for_reported_section": a.generator,
           "note": "TRACK D: shows the world permits construction; never evidence of learning" +
                   ("; DEVELOPMENT variants: never evidence" if dev else ""),
           "git": git, "simulator_hashes_v2": simulator_hashes(SIM_SOURCES_V2),
           "host": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
           "full": {}, "generated_reported": {}}
    t0 = time.time()
    for v in designed:
        cfg, params, state, info = designed_world(v)
        be = ref_backend(cfg, params)
        lay = info.get("layout") or MachineLayout()
        design = find_design(be, state, lay, exclude_mobile=True)
        res = run_machine_scenario(be, state, design, lay, supply=info["supply"], horizon=a.horizon,
                                   procedure="E5/v4")
        res["world"] = {"variant": v, "dev": bool(info.get("dev")), "setup": info["setup"],
                        "species": info["species"], "layout": lay.to_json(), "cfg_json": cfg.to_json()}
        out["full"][v] = res
        print(f"{v}: done ({res['wall_s']}s)", file=sys.stderr)
    out["evaluation"] = verdict_v4(out["full"]) if out["full"] else None
    for sd in [x for x in a.generated_reported.split(",") if x]:
        name = f"generated:{sd}"
        try:
            res = run_generated_v4(sd, a.horizon, a.generator)
        except Exception as e:                            # reported section: record, never gate
            out["generated_reported"][name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        if "no_design" in res:
            out["generated_reported"][name] = res
            continue
        out["generated_reported"][name] = {"assertions": assertions_v4(res), "criteria": criteria_v4(res),
                                           "world": res["world"], "design": res["design"], "E5v4": res["E5v4"]}
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=lambda o: o.tolist()
                                      if hasattr(o, "tolist") else str(o)))
    print(f"E5/v4 -> {a.out}", file=sys.stderr)
    return 0


def main_e5v3(a, names) -> int:
    from .evaluate import assertions_v3, criteria_v3, verdict_v3
    git = _git()
    if a.kind == "evidence" and (a.backend != "ref" or git.get("src_dirty") is not False):
        print("refused: evidence requires the reference backend and a clean, committed src tree", file=sys.stderr)
        return 2
    designed = [v for v in names if not v.startswith("generated:")]
    out = {"schema": SCHEMA_E5V3, "procedure": "E5/v3", "definition": "D6-21", "track": "D", "kind": a.kind,
           "backend": a.backend, "horizon": a.horizon, "generator_for_reported_section": a.generator,
           "note": "TRACK D: shows the world permits construction; never evidence of learning",
           "git": git, "simulator_hashes_v2": simulator_hashes(SIM_SOURCES_V2),
           "host": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
           "full": {}, "generated_reported": {}}
    t0 = time.time()
    for v in designed:
        cfg, params, state, info = designed_world(v)
        be = ref_backend(cfg, params)
        lay = MachineLayout()
        design = find_design(be, state, lay)
        res = run_machine_scenario(be, state, design, lay, supply=info["supply"], horizon=a.horizon,
                                   procedure="E5/v3")
        res["world"] = {"variant": v, "setup": info["setup"], "species": info["species"], "cfg_json": cfg.to_json()}
        out["full"][v] = res
        print(f"{v}: done ({res['wall_s']}s)", file=sys.stderr)
    out["evaluation"] = verdict_v3(out["full"]) if out["full"] else None
    for sd in [x for x in a.generated_reported.split(",") if x]:
        name = f"generated:{sd}"
        try:
            res = run_generated_v3(sd, a.horizon, a.generator)
        except Exception as e:                            # reported section: record, never gate
            out["generated_reported"][name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        if "no_design" in res:
            out["generated_reported"][name] = res
            continue
        out["generated_reported"][name] = {"assertions": assertions_v3(res), "criteria": criteria_v3(res),
                                           "world": res["world"], "design": res["design"], "E5v3": res["E5v3"]}
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=lambda o: o.tolist()
                                      if hasattr(o, "tolist") else str(o)))
    print(f"E5/v3 -> {a.out}", file=sys.stderr)
    return 0


def main_e5v2(a, names) -> int:
    from .evaluate import assertions, criteria, verdict
    git = _git()
    if a.kind == "evidence" and (a.backend != "ref" or git.get("src_dirty") is not False):
        print("refused: evidence requires the reference backend and a clean, committed src tree", file=sys.stderr)
        return 2
    designed = [v for v in names if not v.startswith("generated:")]
    out = {"schema": SCHEMA_E5V2, "procedure": "E5/v2", "track": "D", "kind": a.kind, "backend": a.backend,
           "horizon": a.horizon, "note": "TRACK D: shows the world permits construction; never evidence of learning",
           "git": git, "simulator_hashes_v2": simulator_hashes(SIM_SOURCES_V2),
           "host": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
           "full": {}, "generated_reported": {}}
    t0 = time.time()
    for v in designed:
        out["full"][v] = run_variant(v, a.backend, a.horizon, procedure="E5/v2")
        print(f"{v}: done ({out['full'][v]['wall_s']}s)", file=sys.stderr)
    out["evaluation"] = verdict(out["full"]) if out["full"] else None
    for sd in [x for x in a.generated_reported.split(",") if x]:
        name = f"generated:{sd}"
        try:
            res = run_variant(name, "ref", a.horizon, procedure="E5/v2")
        except Exception as e:                            # reported section: record, never gate
            out["generated_reported"][name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        if "no_design" in res:
            out["generated_reported"][name] = res
            continue
        out["generated_reported"][name] = {"assertions": assertions(res), "criteria": criteria(res),
                                           "world": res["world"], "design": res["design"]}
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=lambda o: o.tolist()
                                      if hasattr(o, "tolist") else str(o)))
    ev = out["evaluation"]
    print(f"E5/v2 -> {a.out}" + (f" (evaluation written; verdict field: {ev['verdict']})" if ev else ""),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
