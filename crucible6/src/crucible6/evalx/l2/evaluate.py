"""EVALUATOR-SIDE orchestration of the L2 evaluator over a pool of worlds, streamed world by world (a world's queries,
with their observation histories, are dropped once every predictor has scored them).

    res = evaluate_P(cfg, params_list, states_list, aliases, predictors, select_seed)
    res["summary"]     scoring.summarise over every world (P discriminating / unfiltered, counts, per world)
    res["records"]     one record per query (evaluator-only: gate, kind, plan, verdict, every predictor's LL and
                       LL_entries)
    res["timing"]      query generation and per-predictor seconds and queries per second

    ires = evaluate_I(cfg, params_list, states_list, actors, T)   # actors: {name: f(world_index) -> actor}

`select_seed` must come from the evaluator's sealed material (e.g. `seed_from_salt`), never from a learner.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from . import intake as IN
from . import queries as Q
from . import scoring as S
from .spec import DEFAULT_SPEC, QuerySpec


def seed_from_salt(salt: bytes, label: str) -> int:
    return int.from_bytes(hashlib.sha256(bytes(salt) + f"|crucible6/L2/select/{label}".encode()).digest()[:8],
                          "little") >> 2


def evaluate_P(cfg, params_list, states_list, aliases, predictors: dict, select_seed: int,
               spec: QuerySpec = DEFAULT_SPEC, quota: Q.ForkQuota = Q.ForkQuota(), sources: Q.Sources = Q.Sources(),
               batch_size: int = 128, log=None, sealed_seeds=None) -> dict:
    """``sealed_seeds``: the evaluation worlds' seeds (requested and used); every store-based predictor's store is
    checked against them (store.assert_training_only) before anything is scored."""
    if sealed_seeds is not None:
        from .store import assert_training_only
        for pr in predictors.values():
            if getattr(pr, "store", None) is not None:
                assert_training_only(pr.store, sealed_seeds)
    lls, light, records = [], [], []
    timing = {"query_generation_s": 0.0, "n_queries": 0, "predictors": {}}
    pt: dict = {}
    for wi, (p, s0, alias) in enumerate(zip(params_list, states_list, aliases)):
        t0 = time.perf_counter()
        wq = Q.world_queries(cfg, p, s0, alias, select_seed + wi, spec, quota, sources)
        timing["query_generation_s"] += time.perf_counter() - t0
        timing["n_queries"] += wq.n_queries
        ll = S.score_world(cfg, wq, predictors, spec, batch_size=batch_size, timing=pt)
        for rec, (fi, p_) in zip(Q.query_records(wq), [(f, q) for f in range(len(wq.forks))
                                                        for q in range(len(wq.plans))]):
            rec["ll"] = {n: float(ll[n][fi, p_]) for n in predictors}
            rec["ll_entries"] = {n: (float(ll[n + S.ENTRIES][fi, p_]) if np.isfinite(ll[n + S.ENTRIES][fi, p_])
                                     else None) for n in predictors}
            records.append(rec)
        wq.obs = []                                   # drop the histories (memory); records and verdicts stay
        light.append(wq)
        lls.append(ll)
        if log:
            log(f"world {alias}: {wq.n_queries} queries, {int(wq.discriminating.sum())} discriminating, "
                f"{time.perf_counter() - t0:.1f} s")
    timing["predictors"] = {n: {"seconds": v[0], "queries": v[1], "queries_per_s": v[1] / max(v[0], 1e-9)}
                            for n, v in pt.items()}
    timing["generation_queries_per_s"] = timing["n_queries"] / max(timing["query_generation_s"], 1e-9)
    return {"summary": S.summarise(light, lls), "records": records, "timing": timing}


def evaluate_I(cfg, params_list, states_list, actors: dict, T: int, targets=None, gated=None) -> dict:
    """``gated``: None = G from gen.l2.gated_reactions per world (an L2 family); () for a family without the L2
    variant (G empty); or a list per world."""
    out = {}
    for name, make in actors.items():
        per = []
        for wi, (p, s0) in enumerate(zip(params_list, states_list)):
            g = None if gated is None else (gated[wi] if gated and isinstance(gated[0], (list, tuple)) else gated)
            per.append(IN.episode(cfg, p, s0, make(wi), T, targets, gated=g))
        out[name] = IN.summarise(per)
        out[name]["per_world_I"] = [float(np.mean(a["I"][a["alive0"] > 0])) if (a["alive0"] > 0).any() else None
                                    for a in per]
    return out
