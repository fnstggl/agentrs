"""REPRO-2 item 6, extra boundary-free variant of x3_posthoc.py (same library, same 6 builder + 14 fresh tasks).

'online' in x3_posthoc.py still receives one privileged bit: the episode start is a boundary (the identification
history is reset to the episode's own transitions).  Here the agent's history starts with 15 transitions from a
different visited context (the world it was in before), and after every real step it re-identifies from a SLIDING
window of its last W transitions (W = 10), with no reset at the episode start.  Planner = the builder's CEM loop.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x3_posthoc as XP  # noqa: E402  (adds the X3 proto dir to sys.path)
from fml import MechLibrary  # noqa: E402
from mechworld import MechWorld, make_stream, rollout  # noqa: E402
from run_main import CtxData, make_task, reward_fn, unseen_combos  # noqa: E402
from baselines import cem_mpc_episode, random_episode  # noqa: E402


def slide_episode(lib, reward, s0, world, ctx, env_rng, plan_rng, prev, W=10, T=25, H=8, pop=128, elites=16, iters=3):
    hS, hA, hS2 = [list(x) for x in prev]
    s = s0.copy(); mean = np.zeros((H, 2)); R = 0.0
    assign = lib.identify(np.array(hS[-W:]), np.array(hA[-W:]), np.array(hS2[-W:]))
    for t in range(T):
        f = (lambda X, U, a=assign: lib.predict(X, U, a))
        std = np.full((H, 2), 0.7)
        for _ in range(iters):
            acts = np.clip(mean[None] + std[None] * plan_rng.standard_normal((pop, H, 2)), -1, 1)
            S = np.repeat(s[None], pop, 0); ret = np.zeros(pop)
            for h in range(H):
                S = np.clip(f(S, acts[:, h]), -3, 3)
                ret += reward(S)
            el = acts[np.argsort(-ret)[:elites]]
            mean, std = el.mean(0), el.std(0) + 0.05
        a = mean[0]
        s2 = world.step(s[None], a[None], ctx, env_rng)[0]
        hS.append(s); hA.append(a); hS2.append(s2)
        assign = lib.identify(np.array(hS[-W:]), np.array(hA[-W:]), np.array(hS2[-W:]))
        s = s2
        R += float(reward(s[None])[0])
        mean = np.concatenate([mean[1:], np.zeros((1, 2))])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_extra", type=int, default=14)
    a = ap.parse_args()
    seed, seg, t0 = a.seed, 99, time.time()
    world = MechWorld(seed)
    stream = make_stream(seed, 100)
    visited, seen_versions = [], [set() for _ in range(6)]
    for ctx in stream:
        if ctx not in visited:
            visited.append(ctx)
        for j in range(6):
            seen_versions[j].add(ctx[j])
    lib = MechLibrary.load(a.lib)
    prng = np.random.default_rng(60_000 + seed * 1000 + seg)
    combos = unseen_combos(prng, set(visited), seen_versions, 6)
    tasks = []
    for i, c in enumerate(combos):
        G, g = make_task(prng); s0 = prng.uniform(-1, 1, world.J)
        tasks.append(dict(ctx=c, G=G, g=g, s0=s0, es=70_000 + seed * 10_000 + seg * 10 + i, src="builder"))
    xr = np.random.default_rng(80_000 + seed)
    extra = unseen_combos(xr, set(visited) | set(combos), seen_versions, a.n_extra)
    for i, c in enumerate(extra):
        G, g = make_task(xr); s0 = xr.uniform(-1, 1, world.J)
        tasks.append(dict(ctx=c, G=G, g=g, s0=s0, es=880_000 + seed * 10_000 + i, src="fresh"))
    rows = []
    for tk in tasks:
        c, es = tk["ctx"], tk["es"]
        rew = reward_fn(tk["G"], tk["g"])
        vr = np.random.default_rng(92_000 + es)
        others = [o for o in visited if o != c]
        o = others[vr.integers(len(others))]
        prev = rollout(world, o, np.random.default_rng(int(vr.integers(2**31))), 15, reset_every=15)
        row = dict(ctx=list(c), src=tk["src"])
        row["oracle"] = cem_mpc_episode(lambda X, U: world.mean_next(X, U, c), rew, tk["s0"], world, c,
                                        np.random.default_rng(es), np.random.default_rng(es + 1))
        row["random"] = random_episode(rew, tk["s0"], world, c, np.random.default_rng(es), np.random.default_rng(es + 2))
        row["FML_slide10_prevctx"] = slide_episode(lib, rew, tk["s0"], world, c, np.random.default_rng(es),
                                                   np.random.default_rng(es + 1), prev)
        rows.append(row)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    out = dict(seed=seed, plan=rows, wall_s=time.time() - t0)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
