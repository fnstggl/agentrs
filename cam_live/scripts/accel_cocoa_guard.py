"""ACCEL-COCOA: controlled cases for the slow guard's held-out evidence of unit-level providers (COCOA, RUDDER) on the
debug lab (CPU; docs/ACCELERATION.md section 8).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=cam_live/src python cam_live/scripts/accel_cocoa_guard.py \\
        --work DIR --out OUT.json [--parts stats,draws,harm,fallback] [--reps 400] [--lr 1e-2 --fb-steps 3]

Parts
  stats     the guard's statistics on a unit-level loss with a known adapter effect per credit unit (UnitEffect: the
            loss of a chunk is the mean over its distinct units of base_u + s_u x(theta), as COCOA's is a function of
            its chunk's units). Held-out samples with duplicated units (one unit, several records; 2 units of 2 + 16
            records as live run 9; 3 x 6) and independent units (16 x 1, 16 x 2, 8 x 4). Unit effects s_u ~ N(mu, 1)
            are redrawn in every replication; mu = 0 (no degradation of the population of units: any "significant"
            rise is a false claim about new units), 1 and 3 (harmful). Record chunks (the live guard) vs unit chunks
            (slow_guard_unit_chunks), legacy rule, z = 2; the evidence record (slow_guard_evidence) on.
  draws     the real COCOA on the lab with max_pairs below its pair count: two validation passes with unchanged
            weights, without and with slow_guard_paired_draws.
  harm      the real COCOA, a deliberately harmful adapter change (along its own sensitivity gradient on its
            training units) and a random one of the same norm: held-out change, verdict and evidence under record vs
            unit chunks.
  fallback  slow_reader_fallback: slow steps whose batch holds only immature units (real, unmatured lifetimes) while
            matured training units exist; COCOA's held-out change and the other providers' first-order and held-out
            changes, fallback off vs on, from the same state.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import zlib

import numpy as np
import torch

from cam_live.config import CamLiveConfig
from cam_live.credit.labkit import build_lab, collect_family
from cam_live.credit.learner import LearnerSettings
from cam_live.diagnostics.world import LabConfig
from cam_live.learning_api import TIMESCALE_FREQUENT, TIMESCALE_SLOW, UpdatePlan
from cam_live.nn.api import GROUP_ADAPTERS


class UnitEffect:
    """Judged, records-only, unit-level held-out loss with a known adapter effect per credit unit. Eligible on
    ``allowed`` records only (the experiment fixes units and records per unit); never trains anything."""
    timescale = TIMESCALE_FREQUENT
    adapter_grad = False
    needs_latents = False
    uses_batch = False
    weight = 1.0

    def __init__(self, model, allowed, name="unit_effect", mu=0.0, sigma=1.0, max_units=8):
        self.name, self.allowed, self.mu, self.sigma, self.max_units = name, set(allowed), mu, sigma, max_units
        self.pop = 0
        self.p0 = [p.detach().clone() for p in model.param_groups()[GROUP_ADAPTERS]]
        self.n = sum(p.numel() for p in self.p0)

    def loss_unit_of(self, record):
        return record.objective_id

    def eligible(self, record):
        return record.exp_id in self.allowed

    def _unit(self, u):
        rng = np.random.default_rng([self.pop, zlib.crc32(u.encode())])
        return 1.0 + 0.1 * rng.standard_normal(), self.mu + self.sigma * rng.standard_normal()

    def loss(self, model, batch, store):
        units = list(dict.fromkeys(r.objective_id for r in batch.records))[:self.max_units]
        if not units:
            return None, {}
        ps = model.param_groups()[GROUP_ADAPTERS]
        x = sum(float((p.detach() - q).double().sum()) for p, q in zip(ps, self.p0)) / math.sqrt(self.n)
        vals = []
        for u in units:
            base, s = self._unit(u)
            vals.append(base + s * x)
        return torch.tensor(sum(vals) / len(vals), dtype=torch.float64), {}


LR = {"adapters": 1e-3}


def _cfg(lr=None):
    lr = LR["adapters"] if lr is None else lr
    cfg = CamLiveConfig.debug()
    cfg.optim.lr_adapters = lr
    cfg.backbone.embed_cache_dedup = False
    cfg.backbone.embed_grad_only_in_grad_mode = False
    return cfg


def _lab(work, name, *, n_worlds, n_decisions, settings, seed=3, **kw):
    path = os.path.join(work, name)
    os.makedirs(path, exist_ok=True)
    cfg = _cfg()
    torch.manual_seed(0)
    lab = build_lab(os.path.join(path, "store.sqlite"), cfg=cfg, settings=LearnerSettings.from_cfg(cfg, **settings),
                    **kw)
    collect_family(lab.store, lab.linker, LabConfig(n_channels=4, family="lab/base"), n_worlds, n_decisions, seed=seed,
                   clock=lab.clock)
    return lab


def _perturb(model, eps):
    ps = model.param_groups()[GROUP_ADAPTERS]
    n = sum(p.numel() for p in ps)
    with torch.no_grad():
        for p in ps:
            p.add_(eps / math.sqrt(n))
    if hasattr(model, "mark_adapters_updated"):
        model.mark_adapters_updated()


def _summ(rows):
    k = len(rows)

    def rate(f):
        return round(sum(1 for r in rows if f(r)) / k, 4)
    return {"reps": k, "n_chunks": statistics.mean(r["n"] for r in rows),
            "veto": rate(lambda r: not r["accepted"]),
            "se_zero": rate(lambda r: r["n"] >= 2 and r["se"] == 0.0),
            "naive_d_gt_2se": rate(lambda r: r["n"] >= 2 and math.isfinite(r["se"]) and r["d"] > 2 * r["se"]),
            "t_significant": rate(lambda r: r["ev"]["significant"]),
            "veto_demonstrated": rate(lambda r: r["ev"]["veto_basis"] == "demonstrated_degradation"),
            "veto_insufficient": rate(lambda r: r["ev"]["veto_basis"] == "insufficient_independent_evidence"),
            "veto_rise_not_significant": rate(lambda r: r["ev"]["veto_basis"] == "rise_not_significant"),
            "noise_estimate": sorted({r["ev"]["noise_estimate"] for r in rows}),
            "mean_d": statistics.mean(r["d"] for r in rows),
            # calibration of the reported SE: the spread of d over replications (unit effects redrawn: the real
            # uncertainty of the mean change for new units) against the SE the guard reported
            "sd_d": statistics.pstdev(r["d"] for r in rows),
            "rms_se": (math.sqrt(statistics.mean(r["se"] ** 2 for r in rows))
                       if all(math.isfinite(r["se"]) for r in rows) else None)}


def part_stats(work, reps, log):
    """Guard statistics with known unit effects; returns {scenario: {hypothesis: {chunking: summary}}}."""
    settings = dict(slow_guard=True, val_split="objective", val_fraction=0.4, val_batch=32, slow_guard_chunks=8,
                    warmup_steps=0, slow_guard_evidence=True)
    lab = _lab(work, "stats", n_worlds=60, n_decisions=16, settings=settings, world=False, policy=False, credit=False)
    L, m, st = lab.learner, lab.model, lab.store
    held = {}
    for r in st.iter_records(since_seq=0):
        if r.objective_id and L.is_validation(r):
            held.setdefault(r.objective_id, []).append(r)
    objs = sorted(held, key=lambda o: zlib.crc32(o.encode()))
    log(f"held-out objectives: {len(objs)} (records each: {sorted({len(v) for v in held.values()})})")
    scenarios = {"1 unit x 2 records (live COCOA n=2)": [2], "1 unit x 8": [8],
                 "2 units: 2 + 16 records (live run 9-10 pools)": [2, 16], "3 units x 6": [6, 6, 6],
                 "8 units x 4": [4] * 8, "16 units x 2": [2] * 16, "16 units x 1 (independent records)": [1] * 16}
    eps = 1e-3
    out = {}
    for sname, sizes in scenarios.items():
        assert len(sizes) <= len(objs) and max(sizes) <= min(len(held[o]) for o in objs[:len(sizes)]), sname
        allowed = [r.exp_id for o, k in zip(objs, sizes) for r in sorted(held[o], key=lambda r: r.seq)[:k]]
        L.providers = []
        prov = L.register(UnitEffect(m, allowed))
        L.refresh_eligibility(full=True)
        out[sname] = {}
        for hyp, mu in (("H0 mu=0", 0.0), ("H1 mu=+1 sd", 1.0), ("H1 mu=+3 sd", 3.0)):
            prov.mu = mu
            res = {}
            for chunking in ("record", "unit"):
                L.settings.slow_guard_unit_chunks = chunking == "unit"
                rows = []
                for rep in range(reps):
                    prov.pop = rep
                    before = L._validation_cells()
                    _perturb(m, eps)
                    after = L._validation_cells()
                    _perturb(m, -eps)
                    v = L._guard_verdict(before, after)["by_provider"][prov.name]
                    rows.append({"accepted": v["accepted"], "d": v["paired_change"], "se": v["paired_se"],
                                 "n": v["n_chunks"], "ev": v["evidence"]})
                res[chunking] = _summ(rows)
                ev = rows[0]["ev"]
                res[chunking]["units"] = ev.get("units")
                res[chunking]["chunks_share_units"] = ev.get("chunks_share_units")
                res[chunking]["distinct_chunk_unit_sets"] = ev.get("distinct_chunk_unit_sets")
            out[sname][hyp] = res
            log(json.dumps({"scenario": sname, "hyp": hyp, **{c: {k: res[c][k] for k in (
                "n_chunks", "veto", "se_zero", "t_significant", "veto_demonstrated", "veto_insufficient",
                "veto_rise_not_significant", "sd_d", "rms_se")} for c in res}}))
    L.settings.slow_guard_unit_chunks = False
    lab.close()
    return out


# ------------------------------------------------------------------------------------------------ real COCOA
def _cocoa_lab(work, name, *, n_worlds=24, n_decisions=6, val_split="objective", extra=None, **st):
    settings = dict(slow_guard=True, val_split=val_split, val_fraction=0.3, slow_batch_size=4, warmup_steps=0,
                    val_batch=32, slow_guard_chunks=8, slow_guard_evidence=True, slow_reader_dedup=False,
                    slow_cache_restore=False, slow_validation_reuse=False, eligibility_return_memo=True)
    settings.update(st)
    lab = _lab(work, name, n_worlds=n_worlds, n_decisions=n_decisions, settings=settings, world=True, policy=False,
               credit=True, bridge=True)
    if extra:
        extra(lab)
    lab.learner.refresh_eligibility(full=True)
    torch.manual_seed(1)
    for _ in range(3):                      # a trained hindsight model (COCOA reads the representation)
        lab.learner.learn(UpdatePlan(trigger="t", timescales=(TIMESCALE_FREQUENT,), max_steps=2))
    return lab


def part_draws(work, log):
    lab = _cocoa_lab(work, "draws")
    L, cocoa = lab.learner, lab.cocoa
    out = {}
    for mp in (512, 16):
        cocoa.max_pairs = mp
        for paired in (False, True):
            L.settings.slow_guard_paired_draws = paired
            res = []
            for unit in (False, True):
                L.settings.slow_guard_unit_chunks = unit
                torch.manual_seed(5)
                b = L._validation_cells()
                rng = torch.get_rng_state()
                a = L._validation_cells()                    # unchanged weights
                v = L._guard_verdict(b, a)["by_provider"]["cocoa"]
                res.append({"chunks": "unit" if unit else "record", "d": v["paired_change"], "se": v["paired_se"],
                            "n": v["n_chunks"], "accepted": v["accepted"], "tolerance": v["tolerance"],
                            "veto_basis": v["evidence"]["veto_basis"],
                            "global_rng_untouched": bool(torch.equal(rng, torch.get_rng_state()))})
            out[f"max_pairs={mp} paired_draws={paired}"] = res
            log(json.dumps({"max_pairs": mp, "paired": paired, "res": res}))
    L.settings.slow_guard_paired_draws = L.settings.slow_guard_unit_chunks = False
    lab.close()
    return out


def _sensitivity_direction(L, cocoa, held_out=False):
    """COCOA's adapter-sensitivity gradient: on its newest matured training units (training data only), or - an
    oracle that makes the change harmful on the held-out units by construction - on the guard's own held-out units
    (used only to build the perturbation; nothing is trained)."""
    from cam_live.credit.learner import records_only_batch
    params = L.model.param_groups()[GROUP_ADAPTERS]
    if held_out:
        recs = L.store.sample(L.settings.val_batch, loss="val:cocoa", seed=L.settings.seed, strata={"family": 1.0})
        recs = list({r.objective_id: r for r in recs}.values())
        ok = None
        if held_out == "per_unit":          # every held-out unit harmed: the sum of the units' normalised gradients
            tot = None
            for r in recs:
                g1, _ = _sensitivity_direction_on(L, cocoa, [r], None)
                n1 = math.sqrt(sum(float(x.double().pow(2).sum()) for x in g1)) or 1.0
                tot = [x / n1 for x in g1] if tot is None else [a + x / n1 for a, x in zip(tot, g1)]
            return tot, [r.exp_id for r in recs]
    else:
        recs = L._reader_fallback_records(cocoa, max_units=4)
        ok = (lambda e: bool(L.store.get(e).eligible.get(cocoa.name)))
    return _sensitivity_direction_on(L, cocoa, recs, ok)


def _sensitivity_direction_on(L, cocoa, recs, ok):
    from cam_live.credit.learner import records_only_batch
    params = L.model.param_groups()[GROUP_ADAPTERS]
    L.model.eval()
    with torch.enable_grad():
        loss = cocoa.adapter_sensitivity_loss(L.model, records_only_batch(L.model, recs), L.store, train_ok=ok,
                                              max_trajectories=len(recs))
        g = torch.autograd.grad(loss, params, allow_unused=True)
    L.model.train()
    return [torch.zeros_like(p) if x is None else x.detach() for p, x in zip(params, g)], [r.exp_id for r in recs]


def part_harm(work, log, norms=(0.03, 0.3, 3.0, 30.0)):
    lab = _cocoa_lab(work, "harm", n_worlds=30)
    L, m, cocoa = lab.learner, lab.model, lab.cocoa
    params = m.param_groups()[GROUP_ADAPTERS]
    g, src = _sensitivity_direction(L, cocoa)
    gn = math.sqrt(sum(float(x.double().pow(2).sum()) for x in g))
    gv, _ = _sensitivity_direction(L, cocoa, held_out=True)
    gvn = math.sqrt(sum(float(x.double().pow(2).sum()) for x in gv))
    gu, _ = _sensitivity_direction(L, cocoa, held_out="per_unit")
    gun = math.sqrt(sum(float(x.double().pow(2).sum()) for x in gu))
    gen = torch.Generator().manual_seed(7)
    rnd = [torch.randn(p.shape, generator=gen) for p in params]
    rn = math.sqrt(sum(float(x.double().pow(2).sum()) for x in rnd))
    w0 = [p.detach().clone() for p in params]
    held = {r.objective_id for r in lab.store.iter_records(since_seq=0) if r.eligible.get("val:cocoa")}
    tr = {r.objective_id for r in lab.store.iter_records(since_seq=0) if r.eligible.get("cocoa")}
    out = {"sensitivity_from_training_records": src, "held_out_units": len(held), "training_units": len(tr),
           "held_out_and_training_overlap": len(held & tr), "rows": []}
    cos = sum(float((x.double() * y.double()).sum()) for x, y in zip(g, gv)) / max(gn * gvn, 1e-30)
    out["cosine_training_vs_held_out_gradient"] = cos
    for kind, dvec, dn in (("harmful: +COCOA sensitivity gradient on training units", g, gn),
                           ("harmful on held-out units by construction (oracle)", gv, gvn),
                           ("harmful on every held-out unit (oracle, per-unit normalised)", gu, gun),
                           ("random", rnd, rn),
                           ("helpful: -gradient on training units", [-x for x in g], gn)):
        for norm in norms:
            row = {"direction": kind, "norm": norm}
            for unit in (False, True):
                L.settings.slow_guard_unit_chunks = unit
                b = L._validation_cells()
                with torch.no_grad():
                    for p, w, x in zip(params, w0, dvec):
                        p.copy_(w + (norm / dn) * x)
                m.mark_adapters_updated()
                a = L._validation_cells()
                with torch.no_grad():
                    for p, w in zip(params, w0):
                        p.copy_(w)
                m.mark_adapters_updated()
                v = L._guard_verdict(b, a)["by_provider"]["cocoa"]
                ev = v["evidence"]
                row["unit" if unit else "record"] = {
                    "d": v["paired_change"], "se": v["paired_se"], "n": v["n_chunks"], "tol": v["tolerance"],
                    "accepted": v["accepted"], "rel": v["paired_change"] / abs(v["validation_before"]),
                    "veto_basis": ev["veto_basis"], "t": ev["t"], "t_crit": ev["t_critical"],
                    "units": ev.get("units"), "chunks_share_units": ev.get("chunks_share_units"),
                    "units_trained_on": ev.get("units_trained_on")}
            out["rows"].append(row)
            log(json.dumps(row, default=str))
    L.settings.slow_guard_unit_chunks = False
    lab.close()
    return out


def part_fallback(work, log, seeds=(11, 12, 13, 14, 15, 16), val_split="objective", steps=1):
    """Twin labs (bitwise the same state); slow steps whose batch holds only records of immature lifetimes (outcomes
    not matured, not closed: COCOA's sensitivity on them is None), fallback off vs on. ``val_split`` "objective":
    COCOA's held-out units are lifetimes nothing trains on; "record": held-out records inside units COCOA trains on
    (live: the record-split first segment, seg00000)."""
    def extra(lab):                          # immature lifetimes: training records whose units have not matured
        collect_family(lab.store, lab.linker, LabConfig(n_channels=4, family="lab/base"), 6, 6, seed=77,
                       clock=lab.clock, mature=False, close=False)
    rows = []
    for seed in seeds:
        res = {}
        for fb in (False, True):
            lab = _cocoa_lab(work, f"fb_{val_split}_{seed}_{int(fb)}", n_worlds=24, extra=extra, val_split=val_split,
                             slow_guard_unit_chunks=True, slow_guard_paired_draws=True, slow_micro_batch=1,
                             slow_reader_fallback=fb, slow_backoff=1.0, slow_guard_abs_tol=1e9, slow_guard_tol=1e9,
                             slow_guard_max_drift=1e9, slow_guard_max_drift_rel=1e9, slow_guard_min_rel_tol=1e9)
            L, cocoa = lab.learner, lab.cocoa
            immature = [r for r in lab.store.iter_records(since_seq=0)
                        if r.objective_id.endswith(tuple(f"_{77000 + i}" for i in range(6))) and not L.is_validation(r)]
            assert immature and not any(r.eligible.get(cocoa.name) for r in immature)
            rng = np.random.default_rng(seed)
            pick = [immature[i] for i in rng.choice(len(immature), size=4, replace=False)]
            L._sample = lambda providers, n, fresh_ids=(), _p=pick: (list(_p), {"controlled": len(_p)})
            torch.manual_seed(seed)
            v0 = L._validation_cells()             # COCOA's held-out loss over the whole run of steps
            for _ in range(steps):                 # (the guard accepts every step here: tolerances out of the way,
                rec = L.learn(UpdatePlan(trigger="t", timescales=(TIMESCALE_SLOW,)))[-1]   # measurement only)
            v1 = L._validation_cells()
            tot = L._guard_verdict(v0, v1)["by_provider"]
            n = json.loads(rec.notes or "{}")
            g = n.get("guard") or {}
            up = n.get("update_projection") or {}
            res["on" if fb else "off"] = {
                "total_held_out_d": {k: v["paired_change"] for k, v in tot.items()},
                "total_held_out_rel": {k: v["paired_change"] / abs(v["validation_before"]) for k, v in tot.items()},
                "total_held_out_se": {k: v["paired_se"] for k, v in tot.items()},
                "skipped": n.get("skipped"), "protected": sorted(n.get("protected_readers") or {}),
                "fallback_records": (n.get("reader_fallback") or {}).get("cocoa"),
                "accepted": g.get("accepted"),
                "held_out_d": {k: v["paired_change"] for k, v in (g.get("by_provider") or {}).items()},
                "held_out_se": {k: v["paired_se"] for k, v in (g.get("by_provider") or {}).items()},
                "first_order_before": up.get("first_order_change_before"),
                "first_order_after": up.get("first_order_change_after"), "update_norm": up.get("norm_after"),
                "weight_delta": rec.weight_delta, "veto_basis": g.get("veto_basis")}
            lab.close()
        rows.append({"seed": seed, **res})
        log(json.dumps(rows[-1], default=str))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="stats,draws,harm,fallback")
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fb-split", default="objective,record")
    ap.add_argument("--fb-steps", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    LR["adapters"] = a.lr

    def log(s):
        print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)
    res = {}
    parts = a.parts.split(",")
    if "stats" in parts:
        res["stats"] = part_stats(a.work, a.reps, log)
    if "draws" in parts:
        res["draws"] = part_draws(a.work, log)
    if "harm" in parts:
        res["harm"] = part_harm(a.work, log)
    if "fallback" in parts:
        res["fallback"] = {sp: part_fallback(a.work, log, val_split=sp, steps=a.fb_steps)
                           for sp in a.fb_split.split(",")}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
