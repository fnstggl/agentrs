"""E1 procedure: a persistent world runs, checkpoints, restores and replays with equivalent state.

Each generated admitted world is run through ``kernel.runner`` into a ``kernel.RunStore`` (trace level 3: actions,
events and a state hash per tick) with a stateful learner (``policies.OnlineLearner``) whose state is checkpointed
beside the world; the live trajectory's per-tick state hashes and the learner state at every checkpoint are kept in
memory as the reference. Then, per world: every checkpoint is restored and compared; the whole run and a random
segment are replayed with verification; a fresh process restores a checkpoint (world + learner) and continues with
the live policy; the recorded log is replayed on the batched JAX backend; a counterfactual fork (different policy)
must diverge while the parent stays byte-identical; an identical-policy fork must reproduce the parent; and a
forged log (one action changed, hashes kept) must be rejected at the forged tick. One long run (trace level 1)
covers persistence over a longer horizon. Criteria: crucible6/evidence/PROCEDURES.md (E1).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from .. import rng, schema
from ..kernel import canon, runner
from ..kernel.store import ReplayDivergence, RunStore
from . import provenance as P
from . import worlds as W
from .common import Context, _safe_call, criterion, jsonl_write
from .policies import HashRandomPolicy, OnlineLearner

VERSION = "E1/v1"
FULL = {"counts": {"default": 6, "dense": 2, "ood_chem": 2, "large": 2}, "ticks": 2000, "checkpoint_every": 100,
        "chunk_ticks": 50, "trace_level": 3,
        "long": {"config": "default", "ticks": 20000, "checkpoint_every": 2000, "chunk_ticks": 100,
                 "trace_level": 1}}
PILOT = dict(FULL, counts={"default": 2, "dense": 1, "large": 1},
             long={"config": "default", "ticks": 4000, "checkpoint_every": 1000, "chunk_ticks": 100,
                   "trace_level": 1})
QUICK = {"counts": {"default": 1, "dense": 1}, "ticks": 120, "checkpoint_every": 40, "chunk_ticks": 20,
         "trace_level": 3,
         "long": {"config": "default", "ticks": 300, "checkpoint_every": 100, "chunk_ticks": 50, "trace_level": 1}}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}
LEARNER_SEED_OFFSET = 211
CF_SEED_XOR = 0xC0FFEE
LONG_SEED_OFFSET = 50_000


def _h(seed: int, k: int, n: int) -> int:
    """Preregistered choice: hash4(seed, 0, STREAM_LEARNER, 9_000_000 + k) % n."""
    return int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER,
                         np.uint32(9_000_000 + k))) % max(1, n)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def world_task(task: dict) -> dict:
    cfg = W.CONFIGS[task["config"]]
    w = W.generate(task["config"], task["seed"])
    params, state0, info = w["params"], w["state0"], w["info"]
    seed = info["seed_used"]
    T, ck, ch, tl = task["ticks"], task["checkpoint_every"], task["chunk_ticks"], task["trace_level"]
    root = os.path.join(task["raw_dir"], "stores", f"{task['label']}-{task['config']}-{seed}")
    lseed = (seed + LEARNER_SEED_OFFSET) & 0xFFFFFFFF
    out = {"world": info, "label": task["label"], "config": task["config"], "seed_used": seed, "ticks": T,
           "trace_level": tl, "checkpoint_every": ck, "chunk_ticks": ch, "store_root": os.path.relpath(
               root, task["raw_dir"]), "checks": {}}
    chk = out["checks"]

    # ---- live run
    learner = OnlineLearner(cfg, params, lseed)
    live = [canon.state_hash(state0, cfg)]                 # live[t] = hash of the state at tick t
    learner_at = {0: _sha(learner.save())}
    turnable = {}                                          # tick -> agent able to TURN at that tick
    need = cfg.basal_cost + cfg.turn_cost + 1

    def on_step(s, a, sn, ev):
        t = int(sn["tick"])
        live.append(canon.state_hash(sn, cfg))
        if t % ck == 0 or t == T:
            learner_at[t] = _sha(learner.save())
        ok = np.flatnonzero((s["agent_alive"] == 1) & (s["agent_energy"] >= need))
        if ok.size:
            turnable[int(s["tick"])] = int(ok[0])
    store = RunStore(root, "live")
    t0 = time.perf_counter()
    res = runner.run(cfg, seed, learner.act, T, store, checkpoint_every=ck, trace_level=tl, params=params,
                     state0=state0, chunk_ticks=ch, save_learner=learner.save, load_learner=learner.load,
                     on_step=on_step, meta={"procedure": VERSION})
    out["live"] = {"final_hash": res.sha, "tick": res.tick, "history_digest": res.history_digest,
                   "wall_s": round(time.perf_counter() - t0, 3)}
    chk["live_complete"] = res.tick == T and res.sha == live[T] and len(live) == T + 1
    head = store.head_tick

    # ---- C2 restore every checkpoint
    cks = store.checkpoints()
    rest = []
    for rec in cks:
        st = store.load(rec["state_sha"])
        h = canon.state_hash(st, cfg)
        lrn = rec.get("learner_sha")
        rest.append({"tick": rec["tick"], "state_ok": h == rec["state_sha"] == live[rec["tick"]],
                     "learner_ok": lrn is not None and _sha(store.load_learner(lrn)) == lrn == learner_at.get(
                         rec["tick"]),
                     "alive": int(st["agent_alive"].sum())})
    chk["restore"] = {"checkpoints": len(rest), "state_ok": sum(r["state_ok"] for r in rest),
                      "learner_ok": sum(r["learner_ok"] for r in rest)}

    # ---- C3 verified replay: whole run and a random segment
    first = cks[0]["state_sha"]
    st = store.replay(first, head)
    chk["replay_full"] = {"final_equal": canon.state_hash(st, cfg) == live[head], "stats": store.last_replay}
    i = _h(seed, 1, len(cks) - 1)
    a_tick = cks[i]["tick"]
    b_tick = a_tick + 1 + _h(seed, 2, head - a_tick - 1)
    st = store.replay(cks[i]["state_sha"], b_tick)
    chk["replay_segment"] = {"from": a_tick, "to": b_tick, "equal": canon.state_hash(st, cfg) == live[b_tick],
                             "stats": store.last_replay}

    # ---- C4 restore-and-continue in a fresh process (world + learner from the checkpoint, live policy)
    j = 1 + _h(seed, 3, len(cks) - 2) if len(cks) > 2 else 0      # an interior checkpoint (not the start state)
    c_tick = cks[j]["tick"]
    env = dict(os.environ, PYTHONPATH=str(P.PKG_DIR.parent))
    r = subprocess.run([sys.executable, "-m", "crucible6.evalx.proc_e1", "continue", root, "live", task["config"],
                        str(lseed), str(c_tick)], capture_output=True, text=True, env=env, timeout=3600)
    try:
        cont = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        cont = {"error": (r.stderr or "")[-2000:]}
    rec_actions = store.actions(c_tick, head)
    chk["continue_fresh_process"] = {
        "from_tick": c_tick, "returncode": r.returncode,
        "final_equal": cont.get("final_hash") == live[head],
        "actions_equal": cont.get("actions_sha256") == _sha(np.ascontiguousarray(rec_actions, np.int32).tobytes()),
        "pid_differs": cont.get("pid") not in (None, os.getpid())}

    # ---- C6 counterfactual fork + parent byte-identity, C7 identical-policy fork
    run_dir = store.run_dir()
    before = P.tree_digest(run_dir, exclude=["forks", "runner.jsonl"])
    alive_cks = [r_ for r_ in rest if r_["alive"] > 0 and r_["tick"] < head]
    early = [r_ for r_ in alive_cks if r_["tick"] <= head // 2]
    fk = (early or alive_cks or rest[:1])[-1]["tick"]
    fsha = next(c["state_sha"] for c in cks if c["tick"] == fk)
    cf_id = store.fork(fsha, "cf")
    cf_store = RunStore(root, cf_id)
    cf_hashes = []
    cf_pol = HashRandomPolicy(cfg, lseed ^ CF_SEED_XOR)
    runner.run(cfg, seed, cf_pol, head - fk, cf_store, checkpoint_every=ck, trace_level=tl, params=params,
               chunk_ticks=ch, on_step=lambda s, a, sn, ev: cf_hashes.append(canon.state_hash(sn, cfg)))
    div = [k for k, hh in enumerate(cf_hashes) if hh != live[fk + 1 + k]]
    cf_verify = cf_store.verify()
    after = P.tree_digest(run_dir, exclude=["forks", "runner.jsonl"])
    parent_verify = store.verify()
    chk["fork_counterfactual"] = {
        "fork_tick": fk, "alive_at_fork": next(r_["alive"] for r_ in rest if r_["tick"] == fk),
        "fork_point_equal": canon.state_hash(cf_store.load(fsha), cfg) == live[fk],
        "ticks": len(cf_hashes), "diverged": bool(div), "first_divergent_tick": (fk + 1 + div[0]) if div else None,
        "final_differs": bool(cf_hashes) and cf_hashes[-1] != live[head],
        "child_verify": cf_verify, "parent_unchanged": before == after, "parent_digest": before,
        "parent_reverify_ticks": parent_verify["ticks"]}
    rep_id = store.fork(fsha, "rep")
    rep_store = RunStore(root, rep_id)
    rep_hashes = []
    learner2 = OnlineLearner(cfg, params, lseed)
    runner.run(cfg, seed, learner2.act, head - fk, rep_store, checkpoint_every=ck, trace_level=tl, params=params,
               chunk_ticks=ch, save_learner=learner2.save, load_learner=learner2.load,
               on_step=lambda s, a, sn, ev: rep_hashes.append(canon.state_hash(sn, cfg)))
    chk["fork_replicate"] = {
        "fork_tick": fk, "ticks": len(rep_hashes),
        "hashes_equal": rep_hashes == live[fk + 1:head + 1],
        "actions_equal": bool(np.array_equal(rep_store.actions(fk, head), store.actions(fk, head)))}

    # ---- C8 negative control: a forged log (one action changed, recorded hashes kept) must be rejected
    target = 1 + _h(seed, 4, max(1, head - 2))
    cand = sorted(t for t in turnable if t >= target) or sorted(turnable)[-1:]      # else the last such tick
    if cand:
        tf = cand[0]
        ag = turnable[tf]
        fs = RunStore(root, "forged")
        fs.init(cfg, seed, params, {"procedure": VERSION, "negative_control": True}, trace_level=tl)
        fs.checkpoint(state0)
        orig = None
        for rec in store.chunks():
            if rec["tick0"] > tf + ch:
                break
            acts = store.chunk_actions("live", rec).copy()
            if rec["tick0"] <= tf < rec["tick0"] + rec["ticks"]:
                k = tf - rec["tick0"]
                orig = int(acts[k, ag])
                acts[k, ag] = schema.A_TURN_R if orig == schema.A_TURN_L else schema.A_TURN_L
            hs = store.chunk_hashes("live", rec)
            fs.append(rec["tick0"], acts, store.chunk_events("live", rec),
                      tick_hashes=None if hs is None else [bytes(x) for x in hs],
                      end_state_hash=rec["end_state_hash"], summary=rec["summary"], trace_level=rec["trace_level"])
        chunk_end = next(rc["tick0"] + rc["ticks"] for rc in store.chunks()
                         if rc["tick0"] <= tf < rc["tick0"] + rc["ticks"])
        expected = tf + 1 if tl >= 3 else chunk_end
        try:
            fs.replay(fs.checkpoints()[0]["state_sha"], fs.head_tick)
            caught = None
        except ReplayDivergence as e:
            caught = {"tick": e.tick, "kind": e.kind}
        chk["forged_log"] = {"forged_tick": tf, "agent": ag, "original_action": orig, "expected_detection_tick":
                             expected, "caught": caught, "exact": caught is not None and caught["tick"] == expected}
    else:
        chk["forged_log"] = {"forged_tick": None, "caught": None, "exact": False, "note": "no turnable agent"}
    store.close()
    return out


def continue_main(argv) -> int:
    """``python -m crucible6.evalx.proc_e1 continue ROOT RUN CONFIG LEARNER_SEED TICK``: restore the checkpoint at
    TICK (world + learner) in this fresh process and continue with the live policy to the run's head; print the
    final state hash and the sha256 of the generated actions."""
    from .. import ref
    root, run_id, config, lseed, tick = argv[0], argv[1], argv[2], int(argv[3]), int(argv[4])
    store = RunStore(root, run_id)
    cfg = store.cfg
    if cfg.to_json() != W.CONFIGS[config].to_json():
        raise SystemExit("config mismatch")
    rec = next(c for c in store.checkpoints() if int(c["tick"]) == tick)
    state = store.load(rec["state_sha"])
    learner = OnlineLearner(cfg, store.params, lseed)
    learner.load(store.load_learner(rec["learner_sha"]))
    head = store.head_tick
    acts = []
    for _ in range(head - tick):
        a = np.asarray(learner.act(state), dtype=np.int32)
        acts.append(a)
        state, _ = ref.step(cfg, store.params, state, a)
    blob = np.ascontiguousarray(np.stack(acts) if acts else np.zeros((0, cfg.n_agents), np.int32), np.int32)
    print(json.dumps({"final_hash": canon.state_hash(state, cfg), "actions_sha256": _sha(blob.tobytes()),
                      "pid": os.getpid()}))
    return 0


def jaxb_replays(ctx: Context, rows: list) -> None:
    """C5: replay every live run's recorded log on the batched JAX backend (one world per call), verified."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    for r in rows:
        store = RunStore(os.path.join(ctx.raw_dir, r["store_root"]), "live")
        t0 = time.time()
        try:
            first = store.checkpoints()[0]["state_sha"]
            st = store.replay(first, store.head_tick, backend="jaxb")
            r["checks"]["replay_jaxb"] = {"final_equal": canon.state_hash(st, store.cfg) == r["live"]["final_hash"],
                                          "stats": store.last_replay, "wall_s": round(time.time() - t0, 1)}
        except ReplayDivergence as e:
            r["checks"]["replay_jaxb"] = {"final_equal": False, "divergence": {"tick": e.tick, "kind": e.kind}}
        store.close()


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    seeds = W.world_seeds("E1", plan["counts"], pilot=ctx.pilot)
    base = {"raw_dir": str(ctx.raw_dir)}
    tasks = [dict(base, config=n, seed=s, label="w", ticks=plan["ticks"], checkpoint_every=plan["checkpoint_every"],
                  chunk_ticks=plan["chunk_ticks"], trace_level=plan["trace_level"]) for n, s in seeds]
    lg = plan["long"]
    tasks.insert(0, dict(base, config=lg["config"], seed=W.seed_base("E1", lg["config"], ctx.pilot) + LONG_SEED_OFFSET,
                         label="long", ticks=lg["ticks"], checkpoint_every=lg["checkpoint_every"],
                         chunk_ticks=lg["chunk_ticks"], trace_level=lg["trace_level"]))
    ctx.log(f"E1: {len(tasks) - 1} worlds x {plan['ticks']} ticks + 1 long run x {lg['ticks']} ticks")
    t0 = time.time()
    res = W.pool_map(_safe_call, [(world_task, t) for t in tasks], ctx.procs)
    ctx.log(f"E1: worker phase done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    rows = [r for r in res if "error" not in r]
    t0 = time.time()
    try:
        jaxb_replays(ctx, rows)
    except Exception:                                      # noqa: BLE001 - reported
        import traceback
        failures.append({"error": traceback.format_exc(), "arg": "jaxb_replays"})
    ctx.log(f"E1: jaxb replays done in {time.time() - t0:.0f} s")
    jsonl_write(ctx.path("worlds.jsonl"), rows)
    jsonl_write(ctx.path("failures.jsonl"), failures)

    def allc(fn):
        return sum(1 for r in rows if fn(r["checks"]))
    n = len(rows)
    expect = len(tasks)
    worlds_main = sum(1 for r in rows if r["label"] == "w")
    min_worlds = 10 if ctx.scale == "full" else len(tasks) - 1
    restore_ok = allc(lambda c: c["restore"]["state_ok"] == c["restore"]["checkpoints"] ==
                      c["restore"]["learner_ok"] and c["restore"]["checkpoints"] > 1)
    replay_ok = allc(lambda c: c["replay_full"]["final_equal"] and c["replay_segment"]["equal"])
    cont_ok = allc(lambda c: c["continue_fresh_process"]["final_equal"] and c["continue_fresh_process"]["actions_equal"]
                   and c["continue_fresh_process"]["returncode"] == 0 and c["continue_fresh_process"]["pid_differs"])
    jaxb_ok = allc(lambda c: c.get("replay_jaxb", {}).get("final_equal") is True)
    cf_ok = allc(lambda c: c["fork_counterfactual"]["diverged"] and c["fork_counterfactual"]["fork_point_equal"] and
                 c["fork_counterfactual"]["parent_unchanged"])
    rep_ok = allc(lambda c: c["fork_replicate"]["hashes_equal"] and c["fork_replicate"]["actions_equal"])
    neg_ok = allc(lambda c: c["forged_log"]["exact"])
    live_ok = allc(lambda c: c["live_complete"])
    ticks_verified = sum(r["checks"]["replay_full"]["stats"]["ticks"] for r in rows)
    hashes_verified = sum(r["checks"]["replay_full"]["stats"]["tick_hashes"] for r in rows)
    criteria = [
        criterion("E1.C1", f">= {min_worlds} worlds (+1 long run) recorded to completion with joint world+learner "
                           "checkpoints", {"worlds": min_worlds, "long_runs": 1},
                  {"worlds": worlds_main, "complete": live_ok, "units": expect, "failed_units": len(failures)},
                  worlds_main >= min_worlds and live_ok == expect and n == expect and not failures),
        criterion("E1.C2", "restore: every checkpoint loads to a state whose canonical hash equals its record and "
                           "the live state at that tick; every learner blob equals the live learner state",
                  f"{expect}/{expect}", f"{restore_ok}/{n}", restore_ok == expect),
        criterion("E1.C3", "replay: the whole recorded run and a random segment replay with every recorded check "
                           "verified and reproduce the live state", f"{expect}/{expect}", f"{replay_ok}/{n}",
                  replay_ok == expect, ticks_verified=ticks_verified, tick_hashes_verified=hashes_verified),
        criterion("E1.C4", "a fresh process restoring a checkpoint (world + learner) and continuing with the live "
                           "policy regenerates the recorded actions and the live final state", f"{expect}/{expect}",
                  f"{cont_ok}/{n}", cont_ok == expect),
        criterion("E1.C5", "the recorded log replays with verification on the batched JAX backend to the same final "
                           "state", f"{expect}/{expect}", f"{jaxb_ok}/{n}", jaxb_ok == expect),
        criterion("E1.C6", "counterfactual fork (different policy from a checkpoint with a living agent) diverges, "
                           "starts from the parent's exact state, and leaves the parent run byte-identical",
                  f"{expect}/{expect}", f"{cf_ok}/{n}", cf_ok == expect),
        criterion("E1.C7", "identical-policy fork reproduces the parent's per-tick state hashes and actions",
                  f"{expect}/{expect}", f"{rep_ok}/{n}", rep_ok == expect),
        criterion("E1.C8", "negative control: a forged log (one action changed, recorded hashes kept) is rejected "
                           "at the forged tick (trace 3) / the first verification point after it (trace 1)",
                  f"{expect}/{expect}", f"{neg_ok}/{n}", neg_ok == expect),
    ]
    metrics = {"units": n, "worlds": worlds_main, "ticks_recorded": int(sum(r["ticks"] for r in rows)),
               "ticks_replay_verified_ref": ticks_verified, "tick_hashes_verified_ref": hashes_verified,
               "checkpoints_restored": int(sum(r["checks"]["restore"]["checkpoints"] for r in rows)),
               "per_unit": [{"label": r["label"], "config": r["config"], "seed_used": r["seed_used"],
                             "ticks": r["ticks"], "trace_level": r["trace_level"],
                             "fork_tick": r["checks"]["fork_counterfactual"]["fork_tick"],
                             "first_divergent_tick": r["checks"]["fork_counterfactual"]["first_divergent_tick"],
                             "forged_tick": r["checks"]["forged_log"].get("forged_tick"),
                             "forged_caught": r["checks"]["forged_log"].get("caught"),
                             "continue_from": r["checks"]["continue_fresh_process"]["from_tick"]} for r in rows]}
    return {"version": VERSION, "plan": plan,
            "config": {nm: W.CONFIGS[nm].to_json() for nm in set(list(plan["counts"]) + [lg["config"]])},
            "seeds": {"rule": "worlds.seed_base('E1', config) + i (long run: + 50_000); gen.generate_admitted",
                      "generator_seeds": [t["seed"] for t in tasks], "seeds_used": [r["seed_used"] for r in rows],
                      "learner_seed_rule": "seed_used + 211; counterfactual policy seed = learner seed ^ 0xC0FFEE"},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "continue":
        sys.exit(continue_main(sys.argv[2:]))
    raise SystemExit("usage: python -m crucible6.evalx.proc_e1 continue ROOT RUN CONFIG LEARNER_SEED TICK")
