#!/usr/bin/env python
"""L1-A2 rule check on TRAINING worlds only (never the sealed set): the reviewer's react-cycling reflexes and WAIT-only
must FAIL the L1-A2 rule; L1-A's registered rule is applied to the same data for contrast; a privileged Track D
controller (scripts/l1_world_diagnostics.py `oracle_actions`, reference backend) is the positive control showing the
rule can be passed by genuine net acquisition. Nothing here is evidence about any learner.

    CUDA_VISIBLE_DEVICES="" taskset -c 104-111 python crucible6/scripts/l1a2_reflex_check.py [--n-worlds 128]
        [--oracle-worlds 16] [--out file.json]

Training worlds = the first --n-worlds of L1-A's training pool (seeds 1_000_000 + i). If the shared pool cache holds
L1-A's 512-world training pool it is READ (never written); otherwise the worlds are generated without a cache.
Controls as in L1-A2: random (seeds), frozen (exact initial weights of PPO seeds, L1-A hyperparameters), WAIT-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def training_pool(cfg, n: int, cache_dir: str | None, workers: int):
    from crucible6.env.pool import WorldPool, generator_source_hash
    seeds = [1_000_000 + i for i in range(512)]
    if cache_dir:
        h = hashlib.sha256()
        h.update(cfg.to_json().encode())
        h.update(json.dumps(seeds).encode())
        h.update(generator_source_hash().encode())
        full = WorldPool._load(cfg, Path(cache_dir), h.hexdigest()[:24])          # read-only
        if full is not None:
            log(f"training pool read from the shared cache ({cache_dir}); first {n} worlds")
            return WorldPool(cfg, full.seeds[:n], full.params[:n], full.states[:n], full.summaries[:n]), "cache-read"
    log(f"generating {n} training worlds (no cache)")
    return WorldPool.build(cfg, seeds[:n], workers=workers, cache_dir=None), "generated"


def subset(ev: dict, idx) -> dict:
    return {k: (v[:, idx] if np.asarray(v).ndim >= 3 else v) for k, v in ev.items()}


def l1a_old_rule(evals: dict, candidate: str) -> dict:
    """L1-A's registered statistics (l1_common): seed-averaged per-world scores, paired bootstrap over worlds of
    (candidate - control) for ep_energy_in and ep_len vs random and frozen, Holm over 4; PASS iff every CI lower
    bound > 0 and Holm p < 0.05."""
    import l1_common as C
    from crucible6.evalx import l1a2 as P
    pv, rows = {}, {}
    for m in ("ep_energy_in", "ep_len"):
        cand = np.mean([P.per_world_scores(ev, m) for ev in evals[candidate]], axis=0)
        for c in ("random", "frozen"):
            ctrl = np.mean([P.per_world_scores(ev, m) for ev in evals[c]], axis=0)
            bt = C.paired_bootstrap(cand - ctrl)
            rows[f"{m}_vs_{c}"] = bt
            pv[f"{m}_vs_{c}"] = bt["p_one_sided"]
    adj = C.holm(pv)
    ok = all(rows[k]["ci95"][0] > 0 and adj[k][1] for k in rows)
    return {"verdict": "PASS" if ok else "FAIL", "tests": {k: dict(v, p_holm=adj[k][0]) for k, v in rows.items()}}


def run_oracle(cfg, pool, seeds, log):
    """Privileged Track D controller on the reference backend with the L1-A2 accumulators (positive control)."""
    import l1_world_diagnostics as D
    from crucible6.evalx import l1a2_harness as H
    evs, checks = [], {}
    for s in seeds:
        t0 = time.time()
        h = H.RefHarness(cfg, pool)
        targets = []
        for p, s0 in zip(pool.params, pool.states):
            fr = D.feasible_reactions(cfg, p, s0)
            targets.append(max(fr, key=lambda t: t["gain_per_cycle"]) if fr else None)
        g = np.random.default_rng(s)

        def act(t, h, obs):
            return np.stack([D.oracle_actions(cfg, h.params()[b], h.states()[b], targets[b], g) for b in range(h.B)])

        ev, ch = H.ref_first_episodes(h, act)
        evs.append(ev)
        for k, v in ch.items():
            checks[k] = checks.get(k, 0) + v
        log(f"oracle seed {s}: net_chem {ev['ep_net_chem'].mean():.1f} len {ev['ep_len'].mean():.1f} "
            f"({time.time() - t0:.0f}s)")
    return evs, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-worlds", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--oracle-worlds", type=int, default=16)
    ap.add_argument("--pool-cache", default="/workspace/crucible6-runs/pools", help="read-only; '' to generate")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from crucible6.evalx import l1a2 as P, l1a2_harness as H
    from crucible6.evalx.l1a2_policies import Reflex, WaitOnly
    from crucible6.learn import Frozen, PPOHParams, PPORNN, RandomPolicy
    import l1_common as C

    cfg = P.CFG
    t_all = time.time()
    pool, source = training_pool(cfg, a.n_worlds, a.pool_cache or None, a.workers)
    fe = H.make_functional(cfg, pool)
    hp = PPOHParams(**C.PPO, anneal_updates=1230)          # L1-A hyperparameters (init weights do not depend on lr)
    net = PPORNN(cfg, 0, hp=hp)
    rnd, wait = RandomPolicy(cfg, 0), WaitOnly(cfg, 0)
    spam, alt = Reflex(cfg, 0, "react_spam"), Reflex(cfg, 0, "react_alternate")
    runs = [("wait_only", 0, wait, {}, 1)]
    for s in a.seeds:
        runs += [("random", s, rnd, {}, a.episodes), ("frozen", s, net, Frozen(cfg, s, hp=hp).init()["params"], a.episodes),
                 ("react_spam", s, spam, {}, a.episodes), ("react_alternate", s, alt, {}, a.episodes)]
    t0 = time.time()
    evals, _, checks = H.evaluate_arms(fe, runs, log=log)
    eval_wall = time.time() - t0
    controls = ("random", "frozen", "wait_only")
    out = {"what": "L1-A2 rule on TRAINING worlds (never the sealed set); Track D policies; not evidence about any "
                   "learner", "n_worlds": len(pool), "pool_source": source, "seeds": a.seeds, "episodes": a.episodes,
           "protocol_sha256": P.protocol_sha256(), "validity": P.validity(evals, checks),
           "means": H.arm_summary(evals), "l1a2_rule": {}, "l1a_old_rule": {}}
    for cand in ("react_spam", "react_alternate", "wait_only"):
        arms = {k: evals[k] for k in controls + (cand,)}
        dec = P.decide(P.scores_from_evals(arms), candidate=cand)
        out["l1a2_rule"][cand] = dec
        log(f"L1-A2 rule, candidate {cand}: {dec['verdict']}  " + ", ".join(
            f"{k}: d={t['delta']:.1f} ci=[{t['ci95'][0]:.1f},{t['ci95'][1]:.1f}]" for k, t in dec["tests"].items()))
        if cand != "wait_only":
            old = l1a_old_rule(arms, cand)
            out["l1a_old_rule"][cand] = old
            log(f"L1-A old rule, candidate {cand}: {old['verdict']}")
    # survival bound (exact) and churn
    out["survival_bound_holds"] = out["validity"]["survival_bound_violations"] == 0
    if a.oracle_worlds > 0:
        k = min(a.oracle_worlds, len(pool))
        from crucible6.env.pool import WorldPool
        sub = WorldPool(cfg, pool.seeds[:k], pool.params[:k], pool.states[:k], pool.summaries[:k])
        t0 = time.time()
        oev, och = run_oracle(cfg, sub, a.seeds, log)
        idx = np.arange(k)
        arms = {c: [subset(ev, idx) for ev in evals[c]] for c in controls}
        arms["oracle"] = oev
        dec = P.decide(P.scores_from_evals(arms), candidate="oracle")
        out["positive_control_oracle"] = {
            "what": "privileged scripted controller (reads hidden laws and full state; Track D) on the first "
                    f"{k} worlds, reference backend; shows the rule is passable by genuine net acquisition",
            "validity": P.validity({"oracle": oev}, och), "means": H.arm_summary({"oracle": oev}),
            "controls_means_same_worlds": H.arm_summary(arms), "l1a2_rule": dec, "wall_s": time.time() - t0}
        log(f"L1-A2 rule, positive control (oracle, {k} worlds): {dec['verdict']}")
    out["wall_s"] = {"eval": eval_wall, "total": time.time() - t_all,
                     "eval_passes": sum(r[4] for r in runs), "world_ticks_per_pass": len(pool) * P.HORIZON}
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(json.dumps({"validity": out["validity"]["valid"],
                      "l1a2_rule": {k: v["verdict"] for k, v in out["l1a2_rule"].items()},
                      "l1a_old_rule": {k: v["verdict"] for k, v in out["l1a_old_rule"].items()},
                      "positive_control_oracle": out.get("positive_control_oracle", {}).get("l1a2_rule", {}).get("verdict")},
                     indent=1))


if __name__ == "__main__":
    sys.exit(main())
