"""E12/v2 proposal: an EXPLORATORY determinism probe of the M3 PPO trainer (m3_pilot's construction) on XLA CPU.
This is not evidence.

One process runs the trainer from PRNGKey(seed) for N updates in up to three variants and hashes:
* the full trainer carry (env state, observations, first flags, rollout key, count-bonus counts, learner groups:
  parameters, optimiser state and per-group RNG, recurrent state);
* PL.save(state), which is what m3_pilot writes as ckpt_*.msgpack;
* the per-update metrics (the curve rows).

The variants are:
  U  uninterrupted: chunks of C updates;
  S  split: N/2 updates, then the full carry goes to host bytes (np.save) and back, then N/2 more updates (the
     in-process analogue of a resume from a full-carry checkpoint);
  R  re-chunked: one chunk of N updates.

Run-to-run determinism is checked by running the same arguments in separate processes and comparing the printed
hashes. Thread-count dependence is checked by running under different taskset widths.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time

import numpy as np


def leaves_hash(tree) -> str:
    import jax
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(jax.device_get(tree)):
        a = np.asarray(x)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def roundtrip(tree):
    """Full carry -> host bytes -> arrays (np.save / np.load per leaf), keeping the tree structure."""
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(jax.device_get(tree))
    out = []
    for x in leaves:
        b = io.BytesIO()
        np.save(b, np.asarray(x), allow_pickle=False)
        out.append(np.load(io.BytesIO(b.getvalue()), allow_pickle=False))
    return jax.tree_util.tree_unflatten(treedef, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--count-bonus", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="U,S,R")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import jax
    import m3_families as MF
    import m3_pilot as MP
    from crucible6.env import VecEnv
    from crucible6.learn import make_pop_train, unreplicate
    fam, lev = "F2_assay_novice", "L1i-r"
    cfg = MF.pilot_cfg(fam, lev)
    tr, _ = MP.pools(fam, lev, val=False)
    D = a.devices
    E = VecEnv(cfg, "jax", n_worlds=MP.N_WORLDS // D, mode="team_intake", pool=tr, order="shuffle",
               horizon=cfg.horizon, deliver="ablated")
    fe = E.functional()
    PL = MP.learner(cfg, "nochannel", a.seed, a.updates, 0.0, bool(a.count_bonus))
    init, train = make_pop_train(fe, PL, n_steps=MP.HP["n_steps"], n_devices=D)
    state_of = (lambda c: c["ls"]) if D == 1 else (lambda c: unreplicate(c))  # noqa: E731

    def run(carry, chunks):
        ms = []
        for k in chunks:
            carry, m = train(carry, k)
            ms.append(jax.device_get(m))
        return carry, ms

    def metrics_hash(ms):
        return leaves_hash(ms)

    out = {"tag": a.tag, "devices": D, "updates": a.updates, "chunk": a.chunk, "count_bonus": a.count_bonus,
           "jax": jax.__version__, "n_cpus_affinity": len(__import__("os").sched_getaffinity(0)), "variants": {}}
    N, C = a.updates, a.chunk
    for v in a.variants.split(","):
        t0 = time.time()
        carry = init(PL.init(), jax.random.PRNGKey(a.seed))
        if v == "U":
            carry, ms = run(carry, [C] * (N // C))
        elif v == "S":
            half = N // 2
            carry, m1 = run(carry, [C] * (half // C))
            carry = roundtrip(carry)
            carry, m2 = run(carry, [C] * ((N - half) // C))
            ms = m1 + m2
        elif v == "R":
            carry, ms = run(carry, [N])
        else:
            raise ValueError(v)
        # metrics per update: flatten the chunk axis so U / S / R are comparable
        rows = {k: np.concatenate([np.asarray(m[k])[0] if D > 1 else np.asarray(m[k]) for m in ms], axis=0)
                for k in ms[0]}
        out["variants"][v] = {"carry": leaves_hash(carry), "ckpt_state": hashlib.sha256(PL.save(state_of(carry)))
                              .hexdigest(), "metrics": leaves_hash(rows), "seconds": round(time.time() - t0, 1),
                              "reward_mean": [float(x) for x in rows["reward_mean"]]}
        print(json.dumps({v: out["variants"][v]}), flush=True)
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
