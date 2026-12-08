"""Batched P scoring (contract v4 7.2; D6-72; D6-74 ruling 4).

A query is (fork f, plan p, horizon h). Its ENTRIES are the registered (cell c, channel ch) pairs of the queried slot;
b[c, ch] is the realised bin, and a predictor's log-likelihood of an entry is

    l(f, p, c, ch) = log max(q[slot, c, ch, b[c, ch]], spec.ll_floor).

An entry is DISCRIMINATING when some identifiability alternative's realised bin differs from the true program's there
(a query is discriminating iff it has such an entry).

* PRIMARY P (D6-74 ruling 4), "P_primary": the mean of l over the discriminating entries of the discriminating queries
  of the PRIMARY query set (protocol.PRIMARY_SOURCES: the lab source, common to every predictor, so comparisons are
  paired; ruling 5). Pooled over entries; per world, the same pooled mean over that world's entries (the unit of the
  hierarchical bootstrap, l2.stats).
* Reported: "P_entries" (the same per-entry mean for any group of queries, e.g. random-policy or learner-actor forks),
  "P_discriminating" (the mean over discriminating queries of LL(f, p) = the mean of l over ALL registered entries of
  the query) and "P_unfiltered" (the mean of LL over every query).

score_world returns, per predictor, LL [F, P] and, under name + ENTRIES, the per-query mean of l over the query's
discriminating entries (NaN where there is none); summarise pools them with the entry counts.

Batching: queries of one world are grouped by h, ordered by history length, cut into chunks of `batch_size` (the last
chunk is padded with repeats so every predictor call has the same batch shape) and left-padded in time to a multiple of
`t_bucket` (isolation.make_batch; first = True at each history's start). A predictor sees only the LearnerQueryBatch.
"""
from __future__ import annotations

import time

import numpy as np

from .isolation import check_probs, make_batch
from .queries import WorldQueries
from .spec import DEFAULT_SPEC, QuerySpec

ENTRIES = "@entries"          # suffix of the per-entry diagnostic in score_world's output


def _history(wq: WorldQueries, fi: int):
    fk = wq.forks[fi]
    o = wq.obs[fk.traj]
    return o["grid"][:fk.t + 1], o["vec"][:fk.t + 1]


def _plan_array(cfg, wq: WorldQueries, fi: int, p: int, spec: QuerySpec | None = None):
    from ... import schema
    pl = wq.plans[p]
    a = np.full((cfg.n_agents, pl.h), schema.A_WAIT, np.int32)
    a[wq.forks[fi].slot] = pl.actions
    return a


def disc_entries(wq: WorldQueries) -> np.ndarray:
    """bool [F, P, n_cells, n_ch]: entries where some alternative's realised bin differs from the truth."""
    if wq.n_alt == 0:
        return np.zeros(wq.truth.shape, bool)
    return np.any(wq.alt != wq.truth[:, None], axis=1)


def score_world(cfg, wq: WorldQueries, predictors: dict, spec: QuerySpec = DEFAULT_SPEC, batch_size: int = 128,
                t_bucket: int = 32, timing: dict | None = None) -> dict:
    """{name: float64 [F, P] LL} for every predictor on every query of the world, and {name + ENTRIES: [F, P]
    LL_entries} (the reported diagnostic)."""
    F, P = len(wq.forks), len(wq.plans)
    out = {name: np.full((F, P), np.nan) for name in predictors}
    out.update({name + ENTRIES: np.full((F, P), np.nan) for name in predictors})
    for name, pr in predictors.items():
        if not pr.covers(wq.cells):
            raise ValueError(f"predictor {name} does not cover the registered cells")
    ci = np.asarray([c[0] for c in wq.cells])
    cj = np.asarray([c[1] for c in wq.cells])
    ch = np.asarray(wq.channels)
    dmask = disc_entries(wq)
    for h in sorted({pl.h for pl in wq.plans}):
        pairs = [(fi, p) for fi in range(F) for p, pl in enumerate(wq.plans) if pl.h == h]
        pairs.sort(key=lambda q: wq.forks[q[0]].t)
        for s in range(0, len(pairs), batch_size):
            chunk = pairs[s:s + batch_size]
            n_real = len(chunk)
            chunk = chunk + [chunk[-1]] * (batch_size - n_real)
            hist = [_history(wq, fi) for fi, _ in chunk]
            T = max(g.shape[0] for g, _ in hist)
            T = int(np.ceil(T / t_bucket) * t_bucket)
            plans = np.stack([_plan_array(cfg, wq, fi, p) for fi, p in chunk])
            batch = make_batch(cfg, hist, plans, h, T)
            slots = np.asarray([wq.forks[fi].slot for fi, _ in chunk])
            truth = np.stack([wq.truth[fi, p] for fi, p in chunk]).astype(np.int64)      # [B, n_c, n_ch]
            dm = np.stack([dmask[fi, p] for fi, p in chunk])                              # [B, n_c, n_ch]
            for name, pr in predictors.items():
                t0 = time.perf_counter()
                probs = check_probs(cfg, batch, pr.predict(batch), spec.n_bins)
                if timing is not None:
                    timing.setdefault(name, [0.0, 0])
                    timing[name][0] += time.perf_counter() - t0
                    timing[name][1] += n_real
                q = probs[np.arange(len(chunk))[:, None, None], slots[:, None, None], ci[None, :, None],
                          cj[None, :, None], ch[None, None, :]]                              # [B, n_c, n_ch, nb]
                pt = np.take_along_axis(q, truth[..., None], -1)[..., 0]
                lp = np.log(np.maximum(pt, spec.ll_floor))
                ll = lp.mean(axis=(1, 2))
                nd = dm.sum(axis=(1, 2))
                lle = np.where(nd > 0, (lp * dm).sum(axis=(1, 2)) / np.maximum(nd, 1), np.nan)
                for (fi, p), v, ve in zip(chunk[:n_real], ll[:n_real], lle[:n_real]):
                    out[name][fi, p] = v
                    out[name + ENTRIES][fi, p] = ve
    return out


def _mean(x) -> float | None:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def _pooled(rows, n) -> float | None:
    """Entry-weighted mean of predictor n's per-query entry means over rows with discriminating entries."""
    w = sum(r["n_entries"] for r in rows)
    return float(sum(r["entries"][n] * r["n_entries"] for r in rows if r["n_entries"]) / w) if w else None


def summarise(wqs: list, lls: list, primary_sources=None) -> dict:
    """P per predictor over the worlds (see the module docstring): the primary block, reported groups (all, kind,
    source/kind, h) and per-world values. wqs: WorldQueries list; lls: matching list of score_world outputs."""
    from .protocol import PRIMARY_P, PRIMARY_P_DEFINITION, PRIMARY_SOURCES
    prim = tuple(PRIMARY_SOURCES if primary_sources is None else primary_sources)
    names = [n for n in (lls[0] if lls else {}) if not n.endswith(ENTRIES)]
    rows = []
    for wi, (wq, ll) in enumerate(zip(wqs, lls)):
        ne = disc_entries(wq).sum(axis=(2, 3))                                       # [F, P]
        for fi, fk in enumerate(wq.forks):
            for p, pl in enumerate(wq.plans):
                k = int(ne[fi, p])
                rows.append({"w": wi, "source": fk.source, "kind": fk.kind, "h": pl.h,
                             "disc": bool(wq.discriminating[fi, p]), "n_entries": k,
                             "ll": {n: float(ll[n][fi, p]) for n in names},
                             "entries": {n: (float(ll[n + ENTRIES][fi, p]) if k and n + ENTRIES in ll else 0.0)
                                         for n in names}})
    groups = {"all": lambda r: True}
    for kind in ("near_gate", "random"):
        groups[f"kind={kind}"] = (lambda k: (lambda r: r["kind"] == k))(kind)
    for src in sorted({r["source"] for r in rows}):
        for kind in ("near_gate", "random"):
            groups[f"{src}/{kind}"] = (lambda s, k: (lambda r: r["source"] == s and r["kind"] == k))(src, kind)
    for h in sorted({r["h"] for r in rows}):
        groups[f"h={h}"] = (lambda hh: (lambda r: r["h"] == hh))(h)
    in_prim = (lambda r: r["source"] in prim)
    out = {"n_queries": len(rows), "n_discriminating": sum(r["disc"] for r in rows)}
    prows = [r for r in rows if in_prim(r)]
    per_world = {}
    for wi, wq in enumerate(wqs):
        wr = [r for r in rows if r["w"] == wi]
        wp = [r for r in wr if in_prim(r)]
        per_world[wq.world] = {"n_primary_entries": sum(r["n_entries"] for r in wp),
                               "n_primary_queries": sum(1 for r in wp if r["disc"])}
        for n in names:
            per_world[wq.world][n] = {PRIMARY_P: _pooled(wp, n),
                                      "P_discriminating": _mean([r["ll"][n] for r in wr if r["disc"]]),
                                      "P_unfiltered": _mean([r["ll"][n] for r in wr])}
    out["primary"] = {"name": PRIMARY_P, "definition": PRIMARY_P_DEFINITION, "sources": list(prim),
                      "n_entries": sum(r["n_entries"] for r in prows),
                      "n_queries": sum(1 for r in prows if r["disc"]), "n_worlds": len(wqs),
                      "predictors": {n: {PRIMARY_P: _pooled(prows, n),
                                         "world_mean": _mean([per_world[wq.world][n][PRIMARY_P]
                                                              if per_world[wq.world][n][PRIMARY_P] is not None
                                                              else np.nan for wq in wqs])}
                                     for n in names}}
    out["counts"] = {g: {"n": sum(1 for r in rows if f(r)),
                         "discriminating": sum(1 for r in rows if f(r) and r["disc"]),
                         "discriminating_entries": sum(r["n_entries"] for r in rows if f(r))}
                     for g, f in groups.items()}
    out["predictors"] = {}
    for n in names:
        e = {}
        for g, f in groups.items():
            sel = [r for r in rows if f(r)]
            e[g] = {"P_entries": _pooled(sel, n), "P_discriminating": _mean([r["ll"][n] for r in sel if r["disc"]]),
                    "P_unfiltered": _mean([r["ll"][n] for r in sel])}
        out["predictors"][n] = e
    out["per_world"] = per_world
    return out
