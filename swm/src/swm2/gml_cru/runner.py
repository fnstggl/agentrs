"""Orchestration: one episode in one world (data under the fixed design -> agent -> experimenter metrics), and one
step of the training phase (episode with the library so far -> transfer records -> consolidation)."""
from __future__ import annotations

import time
from typing import Any

from . import experimenter as X
from .agent import EpisodeConfig, Facility, final_perf, run_episode, summarise_calls
from .schemas import Library, consolidate
from .worlds import World, collect, decouple, design, design_seed

FINAL_OK = 1.0      # a model version must beat persistence on a block it predicted to be consolidated


def world_data(world: World, spec: dict, ticks: int, decoupled: bool = False) -> tuple[list[dict], list[dict]]:
    """(main history under the fixed design, held-out probe trajectory). ``decoupled``: the irrelevant-source
    control -- readings shown with the settings of an independent design (levers unrelated to gauges)."""
    hist = collect(world, design(spec, design_seed(world), ticks))
    probe = X.probe_trajectory(world, spec)
    if decoupled:
        hist = decouple(hist, design(spec, design_seed(world, "decoy"), ticks))
        probe = decouple(probe, design(spec, design_seed(world, "probe-decoy"), len(probe)))
    return hist, probe


def run_world(world: World, llm: Any, library: Library | None, arm: str, cfg: EpisodeConfig | None = None, *,
              decoupled: bool = False, control: bool = True) -> dict:
    cfg = cfg or EpisodeConfig()
    t0 = time.time()
    spec = world.public_spec()
    hist, probe = world_data(world, spec, cfg.ticks, decoupled)
    fac = Facility(spec, hist)
    lib = library if library is not None and len(library) else None
    ep = run_episode(fac, llm, lib, cfg, purpose=f"{arm}:{world.wid}")
    preq = X.preq_eval(ep, spec, hist, probe, cfg)
    probe_res = X.probe_eval(ep, spec, hist, probe, cfg, lib)
    rec: dict = {"world": world.wid, "family": world.family, "transfer": world.transfer, "split": world.split,
                 "arm": arm, "library_size": len(library) if library is not None else 0,
                 "decoupled": decoupled, "n_levers": len(spec["levers"]), "n_gauges": len(spec["gauges"]),
                 "preq": preq, "probe": probe_res, "ticks_to_threshold": X.ticks_to_threshold(probe_res),
                 "calls": ep.calls, "cost": summarise_calls(ep),
                 "versions": [{"start": v.start, "call": v.call, "program": v.program} for v in ep.versions],
                 "final_perf": final_perf(ep, spec, hist, max(c for c in cfg.calls if c < cfg.ticks), cfg.ticks)}
    if control and not decoupled:
        ch = X.choose_settings(ep.versions[-1].program, world, spec, hist, lib)
        sc = X.control_score(world, ch["settings"])
        bo = X.control_score(world, X.best_observed(spec, hist))
        rec["control"] = {"choice": {k: v for k, v in ch.items() if k != "settings"},
                          "score": None if sc is None else sc["score"], "net": None if sc is None else sc["net"],
                          "best_observed_score": None if bo is None else bo["score"]}
    rec["wall_s"] = time.time() - t0
    rec["_ep"] = ep
    rec["_hist"] = hist
    rec["_spec"] = spec
    return rec


def verified_version(ep, spec: dict, hist: list[dict], cfg: EpisodeConfig) -> tuple[Any, dict | None, list[dict]]:
    """The latest model version that beat persistence prospectively on a block it predicted (agent-side scales over
    the data up to the end of that block). (Amendment 2: version 1 required the FINAL model to do so on ticks 28-35.)"""
    bounds = [c for c in cfg.calls if c < cfg.ticks] + [cfg.ticks]
    rows, best = [], (None, None)
    for a, b in zip(bounds, bounds[1:]):
        v = ep.program_at(a)
        if v.call == 0:
            continue
        perf = final_perf(ep, spec, hist[:b], a, b)
        rows.append({"from": a, "to": b, "call": v.call, "ratio": perf["ratio"]})
        if perf["ratio"] < FINAL_OK:
            best = (v, perf)
    return best[0], best[1], rows


def train_step(k: int, world: World, sibling: World, llm: Any, lib: Library, cfg: EpisodeConfig | None = None, *,
               decoupled: bool = False) -> dict:
    """Training world number k (1-based): an episode with the library of the first k-1 worlds, then transfer
    records for every schema grounded at the last call, then consolidation of the latest verified model."""
    cfg = cfg or EpisodeConfig()
    arm = "train_ctrl" if decoupled else "train_exp"
    rec = run_world(world, llm, lib, arm, cfg, decoupled=decoupled, control=False)
    ep, hist, spec = rec.pop("_ep"), rec.pop("_hist"), rec.pop("_spec")
    last = ep.calls[-1] if ep.calls else {}
    for row in ((last.get("grounding") or {}).get("ranking") or []):
        lib.get(row["id"]).transfers.append({"world_index": k, "ratio": row["ratio"]})
    v, perf, rows = verified_version(ep, spec, hist, cfg)
    rec["block_verification"] = rows
    rec["final_verified"] = v is not None
    rec["consolidated_version"] = None if v is None else v.call
    rec["consolidation"] = None
    if v is not None:
        sspec = sibling.public_spec()
        shist, _ = world_data(sibling, sspec, cfg.ticks, decoupled)
        c = consolidate(llm, lib, spec, hist, v.program, perf, world.wid, k, ("unseen sibling", sspec, shist),
                        purpose=f"consolidate:{world.wid}", written_at=v.start)
        rec["consolidation"] = c
        rec["cost"]["usd"] += sum(x["usd"] for x in c["calls"])
        rec["cost"]["n_calls"] += len(c["calls"])
    else:
        lib.log.append({"origin": world.wid, "world_index": k, "calls": [], "admitted": None,
                        "skipped": "no model version beat persistence on a block it predicted"})
    rec["library_after"] = len(lib)
    return rec


def strip_private(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


__all__ = ["world_data", "run_world", "train_step", "verified_version", "strip_private", "FINAL_OK"]
