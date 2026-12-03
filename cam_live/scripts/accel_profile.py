"""ACCEL: profile full-size slow adapter steps offline on a copy of a live run's learner state (docs/ACCELERATION.md).

    CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=cam_live/src .venv_ornith/bin/python cam_live/scripts/accel_profile.py \\
        --src runs/cam_live/live/<run> --ckpt ckpt_00000288 --work /workspace/agentrs-accel/<name> \\
        --variant ref --out results.jsonl [--steps 1] [--save-grads]

The source run directory is only read: its learner directory (SQLite store copied with the backup API, blobs and
ledgers copied) and the checkpoint are copied into ``--work`` once; every variant then starts in a fresh process from
that copy, so variants start from bitwise the same state (weights, optimizer moments, schedules, RNG). Before the
timed step the embedding cache is warmed with every stored record (the live process has its lifetime in cache), and
the running statistics are restored after the warm-up.

``--guard-alt unit,unit_paired`` (ACCEL-COCOA) also judges every step's own applied update under other guard settings
(unit chunks, paired draws, the evidence record) in the same process, from the same pre-step and post-step adapters
(``guard_alt`` in the output line); the live step continues unchanged.

Variants (credit.learner.LearnerSettings switches): ref (the live implementation), vjp (slow_deferred_vjp), readers
(slow_reader_dedup), cache (slow_cache_restore), all (the three). Each run appends one JSON line per slow step:
notes timing / backbone work / verdict, peak GPU memory per device, wall time; ``--save-grads`` also writes the
per-provider adapter gradients (pre-balance), the readers' gradients and the applied update to ``<work>/grads_*.pt``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time

VARIANTS = {"ref": {}, "vjp": {"slow_deferred_vjp": True}, "readers": {"slow_reader_dedup": True},
            "cache": {"slow_cache_restore": True},
            "all": {"slow_deferred_vjp": True, "slow_reader_dedup": True, "slow_cache_restore": True},
            "valreuse": {"slow_validation_reuse": True}, "dedup": {"bb.embed_cache_dedup": True},
            "all2": {"slow_deferred_vjp": True, "slow_reader_dedup": True, "slow_cache_restore": True,
                     "slow_validation_reuse": True, "bb.embed_cache_dedup": True},
            "nograd": {"bb.embed_grad_only_in_grad_mode": True},
            # the matched optimizer experiment (ACCELERATION.md section 7): the live default vs the gradient direction
            "adamw": {"slow_update_rule": "adamw"}, "gradtrust": {"slow_update_rule": "gradient_trust"},
            "overlap": {"bb.embed_pipeline_overlap": True},
            "all3": {"slow_deferred_vjp": True, "slow_reader_dedup": True, "slow_cache_restore": True,
                     "slow_validation_reuse": True, "bb.embed_cache_dedup": True,
                     "bb.embed_grad_only_in_grad_mode": True, "bb.vjp_batch_tokens": 4096}}


#: ACCEL-COCOA (docs/ACCELERATION.md section 8): alternative guard settings judged on the same applied update
GUARD_ALTS = {"evidence": {"slow_guard_evidence": True},
              "unit": {"slow_guard_unit_chunks": True, "slow_guard_evidence": True},
              "paired": {"slow_guard_paired_draws": True, "slow_guard_evidence": True},
              "unit_paired": {"slow_guard_unit_chunks": True, "slow_guard_paired_draws": True,
                              "slow_guard_evidence": True}}


def guard_alternatives(L, verdict_fn, params, w_before, pre_cache, unjudged, alts) -> dict:
    """The step's applied update judged under other guard settings, in this process (two processes' bf16 updates
    differ by ~8 %, enough to flip a verdict): the held-out cells at the pre-step adapters (``w_before``, with their
    embedding cache ``pre_cache``) and at the post-step adapters, for every alternative. Afterwards the post-step
    adapters, their embedding cache, the settings and every RNG stream are exactly as before, so the live step goes on
    unchanged. Returns {alt: {accepted, reasons, veto_basis, by_provider: {d, se, n, tol, accepted, evidence}}}."""
    import torch
    m = L.model
    post = [p.detach().clone() for p in params]
    post_cache = m.adapter_cache_state() if hasattr(m, "adapter_cache_state") else None

    def put(ws, cache):
        with torch.no_grad():
            for p, w in zip(params, ws):
                p.copy_(w.to(p.device, p.dtype))
        if cache is not None and hasattr(m, "restore_adapter_cache_state"):
            m.restore_adapter_cache_state(cache)
        elif hasattr(m, "mark_adapters_updated"):
            m.mark_adapters_updated()
    devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    out = {}
    with torch.random.fork_rng(devices=devs):
        for name, over in alts.items():
            old = {k: getattr(L.settings, k) for k in over}
            try:
                for k, v in over.items():
                    setattr(L.settings, k, v)
                put(w_before, pre_cache)
                b = L._validation_cells(info_out={})
                put(post, post_cache)
                ia: dict = {}
                a = L._validation_cells(info_out=ia)
                v = verdict_fn(b, a, unjudged, info=ia)
            finally:
                for k, val in old.items():
                    setattr(L.settings, k, val)
            out[name] = {"accepted": v["accepted"], "reasons": v["reasons"], "veto_basis": v.get("veto_basis"),
                         "by_provider": {n: {"d": x["paired_change"], "se": x["paired_se"], "n": x["n_chunks"],
                                             "tol": x["tolerance"], "accepted": x["accepted"],
                                             "evidence": x.get("evidence")} for n, x in v["by_provider"].items()}}
    put(post, post_cache)
    return out


def _copy_sqlite(src: str, dst: str) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()


def prepare(src_run: str, ckpt: str, work: str) -> None:
    """Copy (once) the learner directory and the checkpoint of ``src_run`` into ``work`` (never writes ``src_run``)."""
    done = os.path.join(work, ".prepared")
    if os.path.exists(done):
        return
    src_l = os.path.join(src_run, "learner")
    dst_l = os.path.join(work, "run", "learner")
    os.makedirs(dst_l, exist_ok=True)
    for name in sorted(os.listdir(src_l)):
        p = os.path.join(src_l, name)
        if name.startswith(".") or name.endswith((".lock", "-wal", "-shm")) or name in ("runtime.key", "promoted"):
            continue                              # promoted/: the agent's promotion store, never used offline (~1 GB)
        q = os.path.join(dst_l, name)
        if name.endswith(".sqlite"):
            _copy_sqlite(p, q)
        elif os.path.isdir(p):
            shutil.copytree(p, q, dirs_exist_ok=True)
        else:
            shutil.copy2(p, q)
    shutil.copytree(os.path.join(src_run, "checkpoints", ckpt), os.path.join(work, "ckpt"), dirs_exist_ok=True)
    with open(done, "w") as f:
        json.dump({"src": os.path.abspath(src_run), "ckpt": ckpt, "ts": time.time()}, f)


def _flat_dot(g, d) -> float:
    return float(sum(float((x.double().cpu() * y.double().cpu()).sum()) for x, y in zip(g, d) if x is not None))


def _cocoa_attached_loss(p, batch):
    """COCOA's held-out loss as ``HindsightProvider.loss`` computes it (eval: no bootstrap), with the latents attached
    (its training loss detaches them) and the first ``max_pairs`` pairs instead of a random subset."""
    import torch
    from cam_live.credit.providers import _batch_objectives
    rows = []
    for oid in _batch_objectives(batch, p.max_trajectories, p.units):
        tr = p.returns.get(oid)
        if not tr.matured:
            continue
        enc = p.encoder.encode(oid)
        if enc is None:
            continue
        pairs = [q for q in p._pairs(enc, tr) if enc.has_probs[q[0]]]
        if pairs:
            rows.append(p._rows(enc, tr, pairs, detach=False))
    if not rows:
        return None
    b, u, cand, mask, logp, taken, el = p._stack_rows(rows)
    ok = (logp.masked_fill(~mask, float("-inf")).exp().sum(1) - 1.0).abs() < 1e-3
    idx = torch.nonzero(ok).flatten()[:p.max_pairs]
    if idx.numel() == 0:
        return None
    loss, _ = p.hindsight.loss(b[idx], u[idx], cand[idx], mask[idx], taken[idx], logp[idx], el[idx], bootstrap=False)
    return loss / len(p.hindsight.members)


def diagnose(L, delta, grad_last_values, names=None, log=print):
    """First-order prediction of each judged provider's held-out change (the guard's mean over validation chunks)
    for the applied update ``delta``: <grad of the held-out loss, delta> with the adapter graph through the newest
    ``grad_last`` context items (None = every item). Diagnostic only - nothing here feeds an update."""
    import contextlib
    import torch
    from cam_live.credit.learner import _lazy_grad, encode_with_adapter_grad, records_only_batch, take
    from cam_live.nn.api import GROUP_ADAPTERS
    m, s = L.model, L.settings
    params = m.param_groups()[GROUP_ADAPTERS]
    out = {}
    was = m.training
    m.eval()
    running = L._running_state()       # losses with gradients move running statistics (world-model normaliser)
    try:
        for p in L.providers:
            if names is not None and p.name not in names:
                continue
            recs = L.store.sample(s.val_batch, loss="val:" + p.name, seed=s.seed, strata={"family": 1.0},
                                  provenance=s.provenance)
            if not recs:
                continue
            recs = L._as_validation(p, recs)
            k = max(1, min(int(s.slow_guard_chunks), len(recs)))
            res = {}
            for G in grad_last_values:
                enc_orig = getattr(getattr(p, "encoder", None), "encode", None)
                if enc_orig is not None:            # COCOA / RUDDER encode their units themselves: with the graph
                    def enc(oid, *a, _o=enc_orig, _G=G, **kw):
                        kw.setdefault("semantic", True)
                        kw.setdefault("grad_last", _G)
                        return _o(oid, *a, **kw)
                    p.encoder.encode = enc
                try:
                    lazy = None
                    vsum = 0.0
                    t0 = time.time()
                    with m.deferred_embedding_grad() as dfr, torch.enable_grad():
                        for j in range(k):
                            rows = [recs[i] for i in range(j, len(recs), k)]
                            mark = dfr.mark()
                            b = encode_with_adapter_grad(m, L.store, rows, grad_last=G, with_next=s.with_next) \
                                if getattr(p, "needs_latents", True) else records_only_batch(m, rows)
                            b.with_grad_semantic = True      # world_model_adapters: this graph, not its own
                            if hasattr(p, "hindsight"):
                                loss = _cocoa_attached_loss(p, b)
                            else:
                                loss, _ = p.loss(m, b, L.store)
                            if loss is None or not loss.requires_grad:
                                continue
                            vsum += float(loss.detach()) / k
                            g = _lazy_grad(loss / k, params, dfr.since(mark), retain_graph=False)
                            lazy = g if lazy is None else lazy.plus(g)
                            del b, loss
                    if lazy is None:
                        res[str(G)] = None
                        continue
                    grad = L._materialize({"x": lazy}, params)["x"]
                    res[str(G)] = {"first_order": _flat_dot(grad, delta), "loss": float(vsum),
                                   "grad_norm": float(sum(float(x.double().pow(2).sum()) for x in grad
                                                          if x is not None) ** 0.5), "s": round(time.time() - t0, 1)}
                except torch.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    res[str(G)] = {"error": f"OOM: {str(e)[:120]}"}
                except Exception as e:  # noqa: BLE001
                    res[str(G)] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                finally:
                    if enc_orig is not None:
                        p.encoder.encode = enc_orig
            out[p.name] = res
            log(json.dumps({"diagnose": p.name, **res}, default=str))
    finally:
        m.train(was)
        out["_running_state_restored"] = L._restore_running_state(running)
    return out


def independent_heldout(L, agent, seed_offset: int = 1000) -> dict:
    """Held-out losses on records the guard never judges by: each provider's validation pool sampled with another
    seed, minus the guard's own fixed sample; plus the agent's retention metrics (forgetting). Evaluation only."""
    import math
    import torch
    from cam_live.credit.learner import VAL_PREFIX, records_only_batch
    from cam_live.learning_api import encode_decisions
    s, m = L.settings, L.model
    out: dict = {"losses": {}, "n": {}}
    was = m.training
    m.eval()
    run = L._running_state()
    try:
        with torch.no_grad():
            for p in L.providers:
                guard = {r.exp_id for r in L.store.sample(s.val_batch, loss=VAL_PREFIX + p.name, seed=s.seed,
                                                          strata={"family": 1.0}, provenance=s.provenance)}
                recs = [r for r in L.store.sample(4 * s.val_batch, loss=VAL_PREFIX + p.name, seed=s.seed + seed_offset,
                                                  strata={"family": 1.0}, provenance=s.provenance)
                        if r.exp_id not in guard][:s.val_batch]
                if not recs:
                    continue
                recs = L._as_validation(p, recs)
                b = encode_decisions(m, L.store, recs, with_next=s.with_next, grad=False) \
                    if getattr(p, "needs_latents", True) else records_only_batch(m, recs)
                loss, _ = p.loss(m, b, L.store)
                if loss is not None and math.isfinite(float(loss)):
                    out["losses"][p.name] = float(loss)
                    out["n"][p.name] = len(recs)
        try:
            out["retention"] = {k: v.get("value") for k, v in agent.retention_metrics().items()}
        except Exception as e:  # noqa: BLE001
            out["retention_error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        m.train(was)
        L._restore_running_state(run)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs",
                                                     "cam_live_lcl_2gpu.yaml"))
    ap.add_argument("--variants", default="ref", help="comma-separated: " + ",".join(sorted(VARIANTS)) +
                    "; NAME+k=json+k2=json adds learner settings to a variant (e.g. all+grad_last=256)")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-grads", action="store_true")
    ap.add_argument("--diagnose", default="", help="comma-separated grad_last values (none = every item) for the "
                    "held-out first-order diagnosis of the step's applied update")
    ap.add_argument("--alt", default="", help="comma-separated alternative updates evaluated by the same guard against "
                    "the step's own held-out 'before' cells: half, quarter (the applied update scaled), grad (the "
                    "balanced, projected gradient direction at the applied update's norm), sign_check (statistics)")
    ap.add_argument("--diag-names", default="cocoa,world_model,world_model_adapters,fast_prior,content,bridge_grounding")
    ap.add_argument("--final-eval", action="store_true", help="independent held-out losses and retention before the "
                    "first and after the last step of every variant (the matched optimizer experiment)")
    ap.add_argument("--guard-alt", default="", help="comma-separated alternative guard settings judged on every "
                    "step's own applied update in this process (ACCEL-COCOA): " + ",".join(GUARD_ALTS))
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    prepare(a.src, a.ckpt, a.work)
    if a.prepare_only:
        return 0
    import torch
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.learning_api import TIMESCALE_SLOW, UpdatePlan, encode_decisions
    from cam_live.nn.api import GROUP_ADAPTERS

    t_start = time.time()
    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    agent = CamLiveAgent(cfg, os.path.join(a.work, "run"))
    ck = os.path.join(a.work, "ckpt")
    agent.load(ck)
    L, m = agent.learner, agent.model
    base_settings = {f: getattr(L.settings, f) for f in L.settings.__dataclass_fields__}
    base_bb = {f: getattr(m.backbone.cfg, f) for f in m.backbone.cfg.__dataclass_fields__}
    t_loaded = time.time()
    if not a.no_warm:                            # the live process has its whole lifetime in the embedding cache
        run = L._running_state()
        recs = [r for r in L.store.iter_records(since_seq=0)]
        m.eval()
        with torch.no_grad():
            for i in range(0, len(recs), 16):
                encode_decisions(m, L.store, recs[i:i + 16], with_next=True, grad=False)
            L._validation_cells()
            L.probe()
        m.train()
        L._restore_running_state(run)
    warm = m.backbone.cache_state()
    t_warm = time.time()
    print(json.dumps({"load_s": round(t_loaded - t_start, 1), "warm_s": round(t_warm - t_loaded, 1),
                      "cached_texts": len(warm["cache"])}), flush=True)
    devs = [d for d in m.backbone.devices if d.type == "cuda"]
    params = m.param_groups()[GROUP_ADAPTERS]
    saved: dict = {}
    orig_bal, orig_proj, orig_verdict = L._balance_adapter_grads, L._project_update, L._guard_verdict
    w_before: list = []

    def bal(grads):
        if a.save_grads:
            saved["provider_grads"] = {k: [None if x is None else x.detach().float().cpu() for x in g]
                                       for k, g in grads.items()}
        return orig_bal(grads)

    def proj(prms, before, protect, passes=4):
        if a.save_grads:
            saved["protect"] = {k: [None if x is None else x.detach().float().cpu() for x in g]
                                for k, g in protect.items()}
        return orig_proj(prms, before, protect, passes)

    alts = {k: GUARD_ALTS[k] for k in a.guard_alt.split(",") if k}

    def verdict(before, after, unjudged=(), info=None):
        saved["delta"] = [p.detach().float().cpu() - w for p, w in zip(params, w_before)]   # the applied update
        saved["val_before"] = dict(before)
        saved["unjudged"] = list(unjudged)
        v = orig_verdict(before, after, unjudged, info=info)
        if alts:
            saved["guard_alt"] = guard_alternatives(L, orig_verdict, params, w_before, saved.get("pre_cache"),
                                                    unjudged, alts)
        return v

    def alt_updates(kinds, row):
        """The guard's verdict on other updates from the same state and the same 'before' cells."""
        import math as _m
        d = saved["delta"]
        dn = _m.sqrt(sum(float(x.double().pow(2).sum()) for x in d))
        out = {}
        pg = saved.get("provider_grads") or {}
        lr = float((row.get("lr") or {}).get("semantic_adapters") or 0.0)
        cands = {}
        for k in kinds:
            if k == "half":
                cands[k] = [0.5 * x for x in d]
            elif k == "quarter":
                cands[k] = [0.25 * x for x in d]
            elif k == "grad" and pg:
                bal, _ = orig_bal({kk: [None if x is None else x.clone() for x in v] for kk, v in pg.items()})
                g = [None] * len(params)
                for v in bal.values():
                    for j, x in enumerate(v):
                        if x is not None:
                            g[j] = x if g[j] is None else g[j] + x
                gn = _m.sqrt(sum(float(x.double().pow(2).sum()) for x in g if x is not None)) or 1.0
                gd = [torch.zeros_like(w) if x is None else -x * (dn / gn) for x, w in zip(g, w_before)]
                prot = saved.get("protect") or {}
                if len(prot) > 1:                 # the same A-GEM projection the step applies to its update
                    for _ in range(4):
                        moved = False
                        for kk in sorted(prot):
                            gk = prot[kk]
                            sq = sum(float(x.double().pow(2).sum()) for x in gk if x is not None)
                            c = sum(float((x.double() * y.double()).sum()) for x, y in zip(gk, gd) if x is not None)
                            if sq > 0 and c > 0:
                                gd = [y if x is None else y - (c / sq) * x for x, y in zip(gk, gd)]
                                moved = True
                        if not moved:
                            break
                    gdn = _m.sqrt(sum(float(x.double().pow(2).sum()) for x in gd)) or 1.0
                    gd = [x * (dn / gdn) for x in gd]
                cands[k] = gd
            elif k == "sign_check" and pg and lr > 0:
                ad = torch.cat([x.flatten().abs() for x in d])
                out["sign_check"] = {"n": int(ad.numel()), "update_norm": dn, "lr": lr,
                                     "lr_sqrt_n": lr * _m.sqrt(ad.numel()),
                                     "frac_at_lr": float((ad > 0.9 * lr).float().mean()),
                                     "median_abs_over_lr": float(ad.median() / lr)}
        for k, dd in cands.items():
            with torch.no_grad():
                for p, w, x in zip(params, w_before, dd):
                    p.copy_((w + x).to(p.device, p.dtype))
            m.mark_adapters_updated()
            t0 = time.time()
            after = L._validation_cells()
            v = orig_verdict(saved["val_before"], after, saved.get("unjudged", ()))
            out[k] = {"accepted": v["accepted"], "reasons": v["reasons"], "s": round(time.time() - t0, 1),
                      "by_provider": {n: {"d": b["paired_change"], "se": b["paired_se"], "tol": b["tolerance"]}
                                      for n, b in v["by_provider"].items()}}
            print(json.dumps({"alt": k, "accepted": v["accepted"], "reasons": v["reasons"]}), flush=True)
        with torch.no_grad():
            for p, w in zip(params, w_before):
                p.copy_(w.to(p.device, p.dtype))
        m.backbone.restore_cache_state(warm)
        return out
    L._balance_adapter_grads, L._project_update, L._guard_verdict = bal, proj, verdict
    for vi, spec in enumerate([v for v in a.variants.split(",") if v]):
        name, *extra = spec.split("+")
        over = dict(VARIANTS[name])
        for kv in extra:
            k, v = kv.split("=", 1)
            over[k] = json.loads(v)
        for step in range(a.steps):
            if step == 0:
                t_r = time.time()
                agent.load(ck)                   # every variant from bitwise the same state
                restored = m.backbone.restore_cache_state(warm)
                for k, v in base_settings.items():
                    setattr(L.settings, k, v)
                for k, v in base_bb.items():
                    setattr(m.backbone.cfg, k, v)
                for k, v in over.items():
                    if k.startswith("bb."):             # an operational backbone option
                        if not hasattr(m.backbone.cfg, k[3:]):
                            raise KeyError(k)
                        setattr(m.backbone.cfg, k[3:], v)
                        continue
                    if not hasattr(L.settings, k):
                        raise KeyError(k)
                    setattr(L.settings, k, v)
                print(json.dumps({"variant": spec, "reload_s": round(time.time() - t_r, 1),
                                  "warm_cache_restored": restored}), flush=True)
                if a.final_eval:
                    ev = independent_heldout(L, agent)
                    with open(a.out, "a") as f:
                        f.write(json.dumps({"variant": spec, "eval": "start", **ev}, default=str) + "\n")
                    m.backbone.restore_cache_state(warm)
            for d in devs:
                torch.cuda.synchronize(d)
                torch.cuda.reset_peak_memory_stats(d)
            w_before[:] = [p.detach().float().cpu().clone() for p in params]
            saved.clear()
            saved["pre_cache"] = m.backbone.cache_state() if alts else None    # fills with the step's "before" pass
            torch.manual_seed(a.seed + step)
            t0 = time.time()
            rec = L._slow_update(UpdatePlan(trigger=f"accel_profile {spec}", timescales=(TIMESCALE_SLOW,)),
                                 forced=True)
            for d in devs:
                torch.cuda.synchronize(d)
            wall = time.time() - t0
            notes = json.loads(rec.notes or "{}")
            g = notes.get("guard") or {}
            row = {"variant": spec, "settings": over, "step": step, "wall_s": round(wall, 2),
                   "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in devs],
                   "exp_ids": rec.exp_ids, "losses": rec.losses, "skipped": notes.get("skipped"),
                   "accepted": g.get("accepted"), "reverted": bool(g.get("reverted")), "reasons": g.get("reasons"),
                   "by_provider": {k: {kk: v.get(kk) for kk in ("paired_change", "paired_se", "tolerance", "n_chunks",
                                                                  "validation_before", "accepted")}
                                   for k, v in (g.get("by_provider") or {}).items()},
                   "timing": notes.get("timing"), "collect_s": notes.get("collect_s"),
                   "readers_s": notes.get("readers_s"), "total_s": notes.get("total_s"),
                   "backbone_work": notes.get("backbone_work"),
                   "adapter_grad_norm_by_loss": notes.get("adapter_grad_norm_by_loss"),
                   "protected_readers": notes.get("protected_readers"),
                   "update_projection": notes.get("update_projection"), "weight_delta": rec.weight_delta,
                   "step_scale": notes.get("step_scale"), "lr": notes.get("lr"),
                   "embedding_cache_restored": notes.get("embedding_cache_restored"),
                   "reader_chunks_evaluated": notes.get("reader_chunks_evaluated"), "micro": notes.get("micro_batches"),
                   "guard_alt": saved.get("guard_alt"), "veto_basis": g.get("veto_basis")}
            extras = vi == 0                            # diagnosis / alternatives: the first variant's steps only
            post = None
            if extras and (a.diagnose or a.alt) and not g.get("reverted"):
                post = ([p.detach().clone() for p in params], m.backbone.cache_state())
            if extras and a.diagnose and saved.get("delta") is not None:
                reverted = bool(g.get("reverted"))
                if not reverted:                 # measure at the pre-step weights, as the guard's "before"
                    with torch.no_grad():
                        for p, w in zip(params, w_before):
                            p.copy_(w.to(p.device, p.dtype))
                    m.mark_adapters_updated()
                G = [None if x.strip().lower() == "none" else int(x) for x in a.diagnose.split(",")]
                row["diagnosis"] = diagnose(L, saved["delta"], G, names=set(a.diag_names.split(",")))
            if extras and a.alt and saved.get("delta") is not None:
                if not g.get("reverted"):
                    with torch.no_grad():
                        for p, w in zip(params, w_before):
                            p.copy_(w.to(p.device, p.dtype))
                row["alt"] = alt_updates([x for x in a.alt.split(",") if x], row)
            if post is not None:                         # the accepted step's weights and its cache, as after the step
                with torch.no_grad():
                    for p, w in zip(params, post[0]):
                        p.copy_(w)
                row["post_step_cache_restored"] = m.backbone.restore_cache_state(post[1])
            with open(a.out, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(json.dumps({k: row.get(k) for k in ("variant", "step", "wall_s", "total_s", "accepted", "reasons",
                                                       "timing", "peak_gib", "backbone_work")}, default=str), flush=True)
            if a.final_eval and step == a.steps - 1:
                ev = independent_heldout(L, agent)
                with open(a.out, "a") as f:
                    f.write(json.dumps({"variant": spec, "eval": "end", "steps": a.steps,
                                        "accepted": int(L.slow_guard_state.get("accepted", 0) or 0),
                                        "slow_counter": int(L.counters.get("slow", 0)),
                                        "reverted_counter": int(L.counters.get("slow_reverted", 0)), **ev},
                                       default=str) + "\n")
            if a.save_grads:
                keep = {k: saved[k] for k in ("provider_grads", "delta", "protect") if k in saved}
                torch.save(keep, os.path.join(a.work, f"grads_v{vi}_{spec.replace('+', '_').replace('=', '')}_{step}.pt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
