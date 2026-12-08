"""EL L2 development-pilot scoring (EL_L2_proposal.md sections 5-6; DEVELOPMENT DATA ONLY; not sealed, not registered,
not evidence). It calls only crucible6.evalx.l2 (WS-N's evaluator, at the recorded commit):
* P: evaluate_P with WS-N's baseline predictors and, for every learner snapshot, a JailedPredictor (D6-79 ruling 3:
  the learner is rebuilt inside the jail from the snapshot header and the run's identity.json; nothing typed);
  batch_size 32 (WS-N's jailed test value; 128-query batches of 128-tick histories stalled the jailed role);
* I: evaluate_I with LearnerActor in-process on jailed.in_process_learner's rebuild (model-free A5, which has no
  prediction head: scripts/l2_train.make_learner from its meta.json), plus random and WAIT-only.
It adds no metric, filter or statistic. Work is split over parallel WORKERS (each regenerates the same deterministic
query set, select_seed 20261208, and scores its own predictors); MERGE checks that every worker saw identical queries
and applies the proposal's frozen development gate (section 6) to the evaluator's outputs (gate.json).

    python dev_score.py worker OUT TAG CORES --p NAME... --i NAME... [--base]   (under taskset -c CORES)
    python dev_score.py merge OUT
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path("/workspace/crucible6-runs/l2-el-dev")
POOL_DIR = Path("/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777")
SELECT_SEED = 20261208                   # development selection seed (development worlds; no sealed material)
EPISODE_SEEDS = (0, 1)                   # LearnerActor seeds: 2 episodes per world (proposal section 6)
BATCH = 32
CKPTS = {"A1": ("A1", "final.msgpack"), "A2": ("A2", "final.msgpack"), "A3": ("A3", "final.msgpack"),
         "A4": ("A4", "final.msgpack"), "frozen_s0": ("A1", "init.msgpack"), "frozen_s1": ("A2", "init.msgpack"),
         "A1@400": ("A1", "ckpt_00400.msgpack"), "A7@400": ("A7", "final.msgpack"), "A5": ("A5", "final.msgpack"),
         "A6": ("A6", "final.msgpack"), "A3@stage1": ("A3-stage1", "final.msgpack"),
         "A4@stage1": ("A4-stage1", "final.msgpack"), "A2@400": ("A2", "ckpt_00400.msgpack"),
         "A3@400": ("A3", "ckpt_00400.msgpack"), "A4@400": ("A4", "ckpt_00400.msgpack")}
CONTROLS = ("persistence", "marginal_conditional", "marginal")
GATE = {"dP_min": 0.05, "world_frac_min": 0.75, "I_min": 1.0, "I_worlds_min": 3, "stride_tol": 0.02}


def lanes(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def learner_roots():
    return [str(p) for p in sorted(R.iterdir()) if p.is_dir() and p.name.startswith("A")]


def i_entry(per):
    """Combine the episode sets of one actor: mean per agent-episode of every key, world means of I, G-I."""
    n = sum(p["n_agent_episodes"] for p in per)
    keys = [k for k in per[0] if k not in ("per_world_I", "n_agent_episodes") and per[0][k] is not None]
    agg = {k: sum(p[k] * p["n_agent_episodes"] for p in per) / max(n, 1) for k in keys}
    W = len(per[0]["per_world_I"])
    wm = []
    for w in range(W):
        v = [p["per_world_I"][w] for p in per if p["per_world_I"][w] is not None]
        wm.append(sum(v) / len(v) if v else None)
    pos = sum(1 for v in wm if v is not None and v > 0)
    return {"n_agent_episodes": n, **agg, "per_world_I": wm, "worlds_positive": pos,
            "gate": {"I": agg.get("I"), "worlds_positive": pos,
                     "pass": bool(agg.get("I", 0.0) >= GATE["I_min"] and pos >= GATE["I_worlds_min"])}}


def worker(a):
    t_all = time.time()
    lane = lanes(a.cores)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from crucible6.evalx.l2 import evaluate as EV, intake as IN, jailed as J, predictors as PR, rollout as RO
    from crucible6.evalx.l2.isolation import write_private
    from crucible6.evalx.l2.store import TransitionStore, assert_training_only
    from crucible6.gen import l2
    from crucible6.gen.l2 import pools as LP
    from crucible6.iso.launcher import Cluster

    def log(m):
        print(f"[{a.tag} {time.time() - t_all:7.1f}s] {m}", flush=True)

    out = Path(a.out)
    cfg = l2.family_config_l2("M4-thermal-L2")
    val, _ = LP.load(POOL_DIR, "M4-thermal-L2-val", cfg)
    params, states = list(val.params), list(val.states)
    sealed = list(val.seeds) + list(val.seeds_used)
    snap = {k: ((R / v[0] / v[1]).read_bytes(), json.loads((R / v[0] / "identity.json").read_text()))
            for k, v in CKPTS.items() if (R / v[0] / v[1]).exists()}
    res = {"tag": a.tag, "cores": lane, "P": None, "I": {}, "missing": [n for n in a.p + a.i
                                                                        if n not in snap and n not in ("random", "wait")]}
    aliases = [f"l2-dev-val-{i}" for i in range(len(params))]
    pnames = [n for n in a.p if n in snap]
    if pnames or a.base:
        preds = {}
        if a.base:
            store = TransitionStore.load(R / "A1-store.npz")
            assert_training_only(store, sealed)
            preds.update({"uniform": PR.UniformPredictor(), "persistence": PR.PersistencePredictor(),
                          "marginal": PR.MarginalPredictor(store, cfg),
                          "marginal_conditional": PR.MarginalPredictor(store, cfg, conditional=True),
                          "knn": PR.KNNPredictor(store, cfg, k=16)})
            res["store"] = {k: v for k, v in store.header.items() if k != "pool"} | {"n": len(store)}
        else:
            preds["persistence"] = PR.PersistencePredictor()            # the query-set identity check across workers
        with Cluster(cores=lane) as c:
            jps = []
            for n in pnames:
                jp = J.JailedPredictor(c, cfg, snap[n][0], snap[n][1], name=n,
                                       probe_paths=["/root/.crucible6_sealed", str(out), str(POOL_DIR)])
                preds[n] = jp
                jps.append(jp)
            log(f"P: {sorted(preds)}")
            r = EV.evaluate_P(cfg, params, states, aliases, preds, select_seed=SELECT_SEED, log=log,
                              sealed_seeds=sealed, batch_size=BATCH)
            res["jail"] = {jp.name: {"reachable": jp.info.get("reachable"), "uid": jp.info.get("uid"),
                                     "calls": jp.calls, "header_check": "rebuilt from the snapshot header + identity"}
                           for jp in jps}
            for jp in jps:
                jp.close()
        res["P"] = {"summary": r["summary"], "timing": r["timing"]}
        write_private(os.path.join(out, f"records_{a.tag}.json"), json.dumps(r["records"], default=float).encode(),
                      learner_roots())
    for n in a.i:
        if n not in snap and n not in ("random", "wait"):
            continue
        t0 = time.time()
        if n == "random":
            mk = lambda e: (lambda wi: RO.RandomActor(cfg, 5000 + 1000 * e + wi))  # noqa: E731
        elif n == "wait":
            mk = lambda e: (lambda wi: IN.WaitActor(cfg))  # noqa: E731
        else:
            data, ident = snap[n]
            if ident.get("arm") == "modelfree":
                import l2_train as T
                m = json.loads((R / CKPTS[n][0] / "meta.json").read_text())
                PL = T.make_learner(cfg, m["arm"], m["seed"], m["planned_updates"], m["population"],
                                    m.get("hp_overrides", {}), 1)
                ls = PL.load(data)
            else:
                PL, ls = J.in_process_learner(cfg, data, ident)
            mk = (lambda PL_, ls_: (lambda e: (lambda wi: RO.LearnerActor(PL_, ls_, 1000 * e + wi))))(PL, ls)
        eps = EPISODE_SEEDS[:1] if n == "wait" else EPISODE_SEEDS
        per = [EV.evaluate_I(cfg, params, states, {"x": mk(e)}, int(cfg.horizon))["x"] for e in eps]
        res["I"][n] = i_entry(per)
        res["I"][n]["seconds"] = time.time() - t0
        log(f"I {n}: {res['I'][n]['gate']} ({time.time() - t0:.0f}s)")
    res["wall_s"] = time.time() - t_all
    write_private(os.path.join(out, f"part_{a.tag}.json"), json.dumps(res, default=float).encode(), learner_roots())
    log("done")


def merge(a):
    from crucible6.evalx.l2.isolation import write_private
    from crucible6.evalx.l2.protocol import PRIMARY_P
    out = Path(a.out)
    parts = [json.loads(p.read_text()) for p in sorted(out.glob("part_*.json"))]
    P, PW, I, sig = {}, {}, {}, {}
    for pt in parts:
        I.update(pt["I"])
        if pt["P"] is None:
            continue
        s = pt["P"]["summary"]
        sig[pt["tag"]] = ({w: v["n_primary_entries"] for w, v in s["per_world"].items()},
                          s["primary"]["predictors"]["persistence"][PRIMARY_P])
        for n, v in s["primary"]["predictors"].items():
            P[n] = v[PRIMARY_P]
            PW[n] = {w: s["per_world"][w][n][PRIMARY_P] for w in s["per_world"]}
    same = len({json.dumps(v, sort_keys=True) for v in sig.values()}) == 1
    worlds = [w for w, k in next(iter(sig.values()))[0].items() if k > 0]

    def g_p(arm, frozen):
        ctrls = {c: P[c] for c in CONTROLS + (frozen,) if c in P and P[c] is not None}
        cstar = max(ctrls, key=ctrls.get)
        d = P[arm] - ctrls[cstar]
        pos = sum(1 for w in worlds if PW[arm][w] is not None and PW[cstar][w] is not None
                  and PW[arm][w] - PW[cstar][w] > 0)
        frac = pos / max(len(worlds), 1)
        return {"P_e": P[arm], "C_star": cstar, "P_e_C_star": ctrls[cstar], "controls": ctrls, "delta_P": d,
                "worlds_with_entries": len(worlds), "worlds_positive": pos, "world_frac": frac,
                "pass": bool(d >= GATE["dP_min"] and frac >= GATE["world_frac_min"])}

    g = {"rule": "EL_L2_proposal.md section 6 (frozen at 75a2e8d47)", "thresholds": GATE,
         "query_sets_identical_across_workers": same, "arms": {}}
    for arm, seeds in (("scratch", (("A1", "frozen_s0"), ("A2", "frozen_s1"))),
                       ("curriculum", (("A3", "frozen_s0"), ("A4", "frozen_s1")))):
        rows = {n: {"G-P": g_p(n, fz), "G-I": I[n]["gate"]} for n, fz in seeds if n in P and n in I}
        complete = len(rows) == 2
        g["arms"][arm] = {"seeds": rows, "complete": complete,
                          "pass": bool(complete and all(r["G-P"]["pass"] and r["G-I"]["pass"] for r in rows.values()))}
    s, c = g["arms"]["scratch"], g["arms"]["curriculum"]
    g["verdict"] = ("INVALID (workers saw different query sets)" if not same else
                    "PASS (from scratch registered)" if s["pass"] else
                    "PASS (curriculum registered)" if c["pass"] else "FAIL")
    if "A7@400" in P and "A1@400" in P:
        g["stride"] = {"A1@400": P["A1@400"], "A7@400": P["A7@400"],
                       "keep_stride_4": bool(P["A1@400"] >= P["A7@400"] - GATE["stride_tol"])}
    else:
        g["stride"] = {"keep_stride_4": True, "note": "A7@400 not scored: stride 4 kept by default"}
    g["reported"] = {"P_e": P, "P_e_per_world": PW,
                     "I": {n: {k: v for k, v in d.items()} for n, d in I.items()},
                     "missing": sorted({m for pt in parts for m in pt["missing"]})}
    here = Path(__file__).resolve().parent
    g["evalx_commit"] = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip()
    write_private(os.path.join(out, "gate.json"), json.dumps(g, indent=1, default=float).encode(), learner_roots())
    print(json.dumps({"verdict": g["verdict"], "stride": g["stride"], "same_queries": same}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("worker")
    w.add_argument("out")
    w.add_argument("tag")
    w.add_argument("cores")
    w.add_argument("--p", nargs="*", default=[])
    w.add_argument("--i", nargs="*", default=[])
    w.add_argument("--base", action="store_true")
    m = sp.add_parser("merge")
    m.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "worker":
        from crucible6.evalx.l2.isolation import private_dir
        private_dir(Path(a.out), learner_roots())
        worker(a)
    else:
        merge(a)


if __name__ == "__main__":
    main()
