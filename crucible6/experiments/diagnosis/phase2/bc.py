#!/usr/bin/env python
"""WS-DIAG capacity / attainability diagnostics (DEVELOPMENT ONLY; nothing registered; never evidence of discovery).

(f) attainability: the observation-only reference experimenter (gen.disc.controllers.ObsExperimenter, label
"observation-only-reference", a FEASIBILITY REFERENCE) run TYPE-BLIND (protocols react, heat, mix; it does not know
the world's mechanism type) in ONE real life (300 energy, horizon 256), one slot acting and the other WAITing, on the
same evaluator-controlled worlds as the pilot. Reported: the D3 metric "caused" per agent-episode (the slot itself
caused the record's primary manifestation at least once; gen.disc.detect attribution).

(e) behaviour-cloning capacity check (cf. D6-63): the PPO arm's own network (learn.nets.ActorCriticGRU, the pilot's
L1_PPO architecture) trained by supervised cross-entropy on the experimenter's (observation, action) streams of
TRAINING worlds only, then evaluated frozen like any checkpoint (diag.evaluate: both agents act by the clone) on the
pilot's held-out worlds. It asks whether the network can REPRESENT a competent observation-only policy at all.
The teacher's actions are a function of its own observations only; nothing from the hidden record reaches the
clone (records are read evaluator-side, for the caused label of the teacher's episodes only).

    bc.py collect --pool exp:train --out teach-train --workers 4      # teacher episodes (obs, action, caused)
    bc.py attain --pools exp:heldout,exp:d3-fresh-intake,...           # (f) teacher caused rates per type
    bc.py train --data teach-train --run bc-s0 --epochs 30             # supervised clone
    bc.py eval --run bc-s0                                             # frozen evaluation (diag.evaluate)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag as D  # noqa: E402

ROOT = D.ROOT


_POOLS = {}


def _pool_cached(name):
    if name not in _POOLS:
        _POOLS[name] = D.any_pool(name)
    return _POOLS[name]


def _episode(job):
    """One teacher agent-episode: type-blind experimenter in slot j, the other slot WAITs; after the experimenter
    returns, the slot WAITs until death or the horizon. Returns obs/actions/caused (evaluator-side label)."""
    name, i, j = job
    from crucible6.gen.disc import controllers as CT
    from crucible6.schema import A_WAIT
    pool, ws, recs = _pool_cached(name)
    cfg = pool.cfg
    p, s0, rec = pool.params[i], pool.states[i], recs[i]
    ex = CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=("react", "heat", "mix"), stop_on_first=False)
    grids, vecs, acts, caused_t, cred = [], [], [], [], []
    orig = ex.run.step

    def step(a):
        o = ex.packed_obs()
        grids.append(o["grid"].astype(np.float16))
        vecs.append(o["vec"].astype(np.float16))
        acts.append(int(a))
        d = orig(a)
        caused_t.append(bool(d["trigger"] and (j in d["agents"])))
        return d
    ex.run.step = step
    res = ex.experiment()
    while not ex.run.done():
        ex.run.step(A_WAIT)
    return {"world": i, "slot": j, "mtype": rec["mtype"], "grid": np.stack(grids) if grids else None,
            "vec": np.stack(vecs) if vecs else None, "act": np.asarray(acts, np.int8),
            "caused": bool(any(caused_t)), "caused_first_tick": (caused_t.index(True) + 1) if any(caused_t) else None,
            "ticks": ex.run.t, "alive_end": ex.run.alive(), "confirmed": bool(res["confirmed"]),
            "claims": len(res["claims"]), "false_positive": bool(res["false_positive"])}


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def run_teacher(name, n_worlds, workers):
    pool, ws, recs = D.any_pool(name)
    n = min(n_worlds or len(pool), len(pool))
    jobs = [(name, i, j) for i in range(n) for j in range(pool.cfg.n_agents)]
    with mp.get_context("spawn").Pool(workers, initializer=_init) as P:
        eps = P.map(_episode, jobs, chunksize=4)
    return eps


def cmd_collect(a):
    out = ROOT / "bc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    eps = run_teacher(a.pool, a.n, a.workers)
    T = 256
    E = len(eps)
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    from crucible6 import schema
    sh = schema.obs_shapes(cfg)
    G = np.zeros((E, T) + tuple(sh["grid"]), np.float16)
    V = np.zeros((E, T) + tuple(sh["vec"]), np.float16)
    A = np.zeros((E, T), np.int8)
    M = np.zeros((E, T), bool)
    for e, ep in enumerate(eps):
        k = len(ep["act"])
        G[e, :k], V[e, :k], A[e, :k], M[e, :k] = ep["grid"], ep["vec"], ep["act"], True
    meta = [{k: v for k, v in ep.items() if k not in ("grid", "vec", "act")} for ep in eps]
    np.savez_compressed(out / "data.npz", grid=G, vec=V, act=A, mask=M)
    D.atomic_json(out / "meta.json", {"pool": a.pool, "episodes": meta, "wall_s": time.time() - t0,
                                      "data_sha256": D.sha256_file(out / "data.npz"),
                                      "label": "observation-only-reference (type-blind, one life): FEASIBILITY "
                                               "REFERENCE, development"})
    D.log(f"collect {a.pool}: {E} agent-episodes, {M.sum():,} steps in {time.time() - t0:.0f}s; caused "
          f"{np.mean([m['caused'] for m in meta]):.3f}")


def cmd_attain(a):
    out = {}
    for name in a.pools.split(","):
        t0 = time.time()
        eps = run_teacher(name, None, a.workers)
        by = {}
        for t in D.MTYPES:
            sel = [e for e in eps if e["mtype"] == t]
            if not sel:
                continue
            # per world: mean over its agent-episodes; then mean over worlds (the D3 unit)
            worlds = sorted({e["world"] for e in sel})
            pw = [np.mean([e["caused"] for e in sel if e["world"] == w]) for w in worlds]
            pw_any = [float(any(e["caused"] for e in sel if e["world"] == w)) for w in worlds]
            rng = np.random.default_rng(0)
            boot = [np.mean(rng.choice(pw, len(pw))) for _ in range(2000)]
            by[t] = {"n_worlds": len(worlds), "caused": float(np.mean(pw)),
                     "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "world_any_slot": float(np.mean(pw_any)),
                     "confirmed": float(np.mean([e["confirmed"] for e in sel])),
                     "false_positive": float(np.mean([e["false_positive"] for e in sel])),
                     "median_first_tick": float(np.median([e["caused_first_tick"] for e in sel
                                                           if e["caused_first_tick"]])) if any(
                         e["caused_first_tick"] for e in sel) else None,
                     "alive_end": float(np.mean([e["alive_end"] for e in sel]))}
        out[name] = {"by_mtype": by, "agent_episodes": len(eps), "wall_s": time.time() - t0}
        D.log(f"attain {name}: " + json.dumps({t: round(v["caused"], 3) for t, v in by.items()}))
    D.atomic_json(ROOT / "bc" / "attain.json", {"label": "observation-only-reference, type-blind, one life, one "
                                                         "slot acting (other WAITs); FEASIBILITY REFERENCE; "
                                                         "development", "results": out})
    return out


# ------------------------------------------------------------------------------------------------ cloning
def cmd_train(a):
    import jax
    import jax.numpy as jnp
    import optax
    from crucible6.gen import disc
    from crucible6.learn import nets
    data = np.load(ROOT / "bc" / a.data / "data.npz")
    meta = json.loads((ROOT / "bc" / a.data / "meta.json").read_text())["episodes"]
    G, V, A, M = data["grid"], data["vec"], data["act"].astype(np.int32), data["mask"]
    E = len(A)
    worlds = np.asarray([m["world"] for m in meta])
    uw = np.unique(worlds)
    rng = np.random.default_rng(a.seed)
    val_w = set(rng.choice(uw, max(1, len(uw) // 10), replace=False).tolist())
    is_val = np.asarray([w in val_w for w in worlds])
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    cfg = disc.family_config("A-mixed")
    L = D.make_learner("ppo", cfg, a.seed)
    core = L.fused_core()
    params = L.state["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt = tx.init(params)
    nA = 22

    def loss_fn(p, g, v, act, m):
        Bn = g.shape[1]
        first = jnp.zeros((g.shape[0], Bn), bool).at[0].set(True)
        _, logits, _ = core.net.apply(p, core.initial_hidden(Bn), g, v, first)
        lp = jax.nn.log_softmax(logits)
        nll = -jnp.take_along_axis(lp, act[..., None], -1)[..., 0]
        mf = m.astype(jnp.float32)
        acc = (jnp.argmax(logits, -1) == act).astype(jnp.float32)
        return jnp.sum(nll * mf) / jnp.maximum(mf.sum(), 1), jnp.sum(acc * mf) / jnp.maximum(mf.sum(), 1)

    @jax.jit
    def step(p, o, g, v, act, m):
        (l, acc), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, g, v, act, m)
        up, o = tx.update(gr, o, p)
        return optax.apply_updates(p, up), o, l, acc

    ev = jax.jit(loss_fn)

    def batch(idx):      # [T, B, ...] time-major
        return (jnp.asarray(G[idx].astype(np.float32).swapaxes(0, 1)), jnp.asarray(V[idx].astype(np.float32)
                .swapaxes(0, 1)), jnp.asarray(A[idx].swapaxes(0, 1)), jnp.asarray(M[idx].swapaxes(0, 1)))
    out = ROOT / "bc" / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        perm = rng.permutation(tr_idx)
        ls, accs = [], []
        for k in range(0, len(perm) - a.bs + 1, a.bs):
            params, opt, l, acc = step(params, opt, *batch(perm[k:k + a.bs]))
            ls.append(float(l))
            accs.append(float(acc))
        vl, vacc = [], []
        for k in range(0, len(va_idx), a.bs):
            l, acc = ev(params, *batch(va_idx[k:k + a.bs]))
            vl.append(float(l))
            vacc.append(float(acc))
        hist.append({"epoch": ep + 1, "train_nll": float(np.mean(ls)), "train_acc": float(np.mean(accs)),
                     "val_nll": float(np.mean(vl)), "val_acc": float(np.mean(vacc)), "wall_s": time.time() - t0})
        D.log(f"bc {a.run} epoch {ep + 1}: " + json.dumps(hist[-1]))
    L.state = dict(L.state, params=params)
    blob = L.save_checkpoint()
    (out / "clone.v5.msgpack").write_bytes(blob)
    init = D.make_learner("ppo", cfg, a.seed).save_checkpoint()
    (out / "init.v5.msgpack").write_bytes(init)
    D.atomic_json(out / "train.json", {"data": a.data, "episodes": int(E), "train_episodes": int(len(tr_idx)),
                                       "val_episodes": int(len(va_idx)), "history": hist, "lr": a.lr, "bs": a.bs,
                                       "clone_sha256": hashlib.sha256(blob).hexdigest(), "seed": a.seed,
                                       "label": "behaviour clone of the observation-only reference: capacity "
                                                "diagnostic, never Track A evidence"})


def cmd_eval(a):
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    out = ROOT / "bc" / "runs" / a.run
    blob = (out / "clone.v5.msgpack").read_bytes()
    init = (out / "init.v5.msgpack").read_bytes()
    seed = json.loads((out / "train.json").read_text())["seed"]
    row = {"run": a.run, "sets": {}, "development": True}
    for nm, ep in D.parse_sets(a.sets):
        _, ws, recs = D.any_pool(nm)
        res, _, _ = D.evaluate("ppo", cfg, seed, blob, init, ws, recs, ep, f"crucible6/diag/bc/{nm}/{a.run}")
        row["sets"][nm] = res
        D.log(f"bc eval {a.run} {nm}: ret {res['overall']['return']:.3f} caused {res['overall']['caused']:.3f} " +
              json.dumps({t: round(v["caused"], 3) for t, v in ((t, res["by_mtype"][t]) for t in D.MTYPES)
                          if v["caused"] is not None}))
    D.atomic_json(out / f"eval{a.tag}.json", row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--pool", required=True)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("attain")
    p.add_argument("--pools", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--sets", default="exp:heldout:4,exp:train:2")
    p.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    {"collect": cmd_collect, "attain": cmd_attain, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
