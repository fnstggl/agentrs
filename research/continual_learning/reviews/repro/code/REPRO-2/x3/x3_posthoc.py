"""REPRO-2 item 6 (X3 VFML): post-hoc evaluation of a FINAL library saved by the builder's run_main.py --save_fml.

Two purposes:
 (A) privileged-information audit of the evaluation protocol.  The builder's protocol (run_main.py CtxData) hands
     every learner a CLEAN identification window: 30 unlabelled transitions generated in the target context, i.e.
     the evaluator segments the stream for the learner.  We re-evaluate the same library with
       oracle30      : the builder's window (reproduces the builder's numbers; sanity check)
       oracle10/5    : first 10 / 5 transitions of that window
       contam15      : 15 transitions from a different (random visited) context followed by the first 15 of the target
       stale         : no identification at all; use the versions active at the end of training
       online (plan) : no free window; during the 25-step episode the agent re-identifies after every real step from
                       the transitions of the episode itself (step 0 uses the active versions)
 (B) independent implementation of the planning evaluation: our own random-shooting MPC (not the builder's CEM),
     our own random-policy baseline and normalisation, applied to the same library and to the true mean model.

Tasks: the builder's 6 planning tasks at checkpoint 100 (same RNG streams as run_main.py) PLUS n_extra fresh tasks
per seed (unseen combination x random goal, drawn from an RNG stream the builder never used) for tighter intervals.
Output: one JSON per seed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

X3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "proposals", "X3", "proto")
sys.path.insert(0, os.path.abspath(X3))
import torch  # noqa: E402

torch.set_num_threads(1)
from baselines import cem_mpc_episode, random_episode  # noqa: E402
from fml import MechLibrary  # noqa: E402
from mechworld import MechWorld, make_stream, rollout  # noqa: E402
from run_main import CtxData, make_task, nmse, reward_fn, unseen_combos  # noqa: E402


def window(variant, cdata, ctx, visited, rng, world, seed):
    (IS, IA, IS2), _ = cdata(ctx)
    if variant == "oracle30":
        return IS, IA, IS2
    if variant == "oracle10":
        return IS[:10], IA[:10], IS2[:10]
    if variant == "oracle5":
        return IS[:5], IA[:5], IS2[:5]
    if variant == "contam15":
        others = [c for c in visited if c != ctx]
        o = others[rng.integers(len(others))]
        oS, oA, oS2 = rollout(world, o, np.random.default_rng(int(rng.integers(2**31))), 15, reset_every=15)
        return (np.concatenate([oS, IS[:15]]), np.concatenate([oA, IA[:15]]), np.concatenate([oS2, IS2[:15]]))
    raise ValueError(variant)


def predictor(lib, variant, cdata, ctx, visited, rng, world, seed):
    if variant == "stale":
        assign = list(lib.active)
    else:
        assign = lib.identify(*window(variant, cdata, ctx, visited, rng, world, seed))
    return lambda X, U: lib.predict(X, U, assign), assign


def online_cem_episode(lib, reward, s0, world, ctx, env_rng, plan_rng, T=25, H=8, pop=128, elites=16, iters=3):
    """The builder's CEM-MPC (copied loop, same constants) but the model is re-identified after every real step from
    the episode's own transitions; no evaluator-provided window."""
    s = s0.copy(); mean = np.zeros((H, 2)); R = 0.0
    hist_S, hist_A, hist_S2 = [], [], []
    assign = list(lib.active)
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
        hist_S.append(s); hist_A.append(a); hist_S2.append(s2)
        assign = lib.identify(np.array(hist_S), np.array(hist_A), np.array(hist_S2))
        s = s2
        R += float(reward(s[None])[0])
        mean = np.concatenate([mean[1:], np.zeros((1, 2))])
    return R


def rs_mpc_episode(f, reward, s0, world, ctx, env_rng, plan_rng, T=25, H=8, n=600):
    """INDEPENDENT planner (REPRO-2): random-shooting MPC, uniform action sequences, best first action, re-plan
    every step; written without reference to the builder's CEM."""
    s = s0.copy(); R = 0.0
    for t in range(T):
        seqs = plan_rng.uniform(-1, 1, (n, H, 2))
        S = np.repeat(s[None], n, 0); ret = np.zeros(n)
        for h in range(H):
            S = np.clip(f(S, seqs[:, h]), -3, 3)
            ret += reward(S)
        a = seqs[int(np.argmax(ret)), 0]
        s = world.step(s[None], a[None], ctx, env_rng)[0]
        R += float(reward(s[None])[0])
    return R


def rand_episode_indep(reward, s0, world, ctx, env_rng, act_rng, T=25):
    s = s0.copy(); R = 0.0
    for t in range(T):
        s = world.step(s[None], act_rng.uniform(-1, 1, (1, 2)), ctx, env_rng)[0]
        R += float(reward(s[None])[0])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_extra", type=int, default=14)
    ap.add_argument("--nseg", type=int, default=100)
    a = ap.parse_args()
    seed = a.seed
    t0 = time.time()
    world = MechWorld(seed)
    stream = make_stream(seed, a.nseg)
    visited, seen_versions = [], [set() for _ in range(6)]
    for ctx in stream:
        if ctx not in visited:
            visited.append(ctx)
        for j in range(6):
            seen_versions[j].add(ctx[j])
    lib = MechLibrary.load(a.lib)
    cdata = CtxData(world, seed)
    seg = a.nseg - 1
    crng = np.random.default_rng(50_000 + seed * 1000 + seg)
    unseen = unseen_combos(crng, set(visited), seen_versions, 20)
    out = dict(seed=seed, n_modules=lib.n_modules(), modules_per_group=lib.modules_per_group(),
               n_past=len(visited), n_unseen=len(unseen), nmse={}, plan={})
    variants = ["oracle30", "oracle10", "oracle5", "contam15", "stale"]
    # ---- (A) NMSE on every visited context and on 20 unseen combinations, per identification variant
    for v in variants:
        vr = np.random.default_rng(90_000 + seed)
        r = {}
        for key, ctxs in (("past", visited), ("unseen", unseen)):
            vals = []
            for c in ctxs:
                f, _ = predictor(lib, v, cdata, c, visited, vr, world, seed)
                _, (PS, PA, PMU) = cdata(c)
                vals.append(nmse(f(PS, PA), PMU))
            r[key] = vals
        out["nmse"][v] = r
    # ---- planning tasks: builder's 6 (same RNG) + fresh extra tasks
    prng = np.random.default_rng(60_000 + seed * 1000 + seg)
    combos = unseen_combos(prng, set(visited), seen_versions, 6)
    tasks = []
    for i, c in enumerate(combos):
        G, g = make_task(prng)
        s0 = prng.uniform(-1, 1, world.J)
        tasks.append(dict(ctx=c, G=G, g=g, s0=s0, es=70_000 + seed * 10_000 + seg * 10 + i, src="builder"))
    xr = np.random.default_rng(80_000 + seed)
    extra = unseen_combos(xr, set(visited) | set(combos), seen_versions, a.n_extra)
    for i, c in enumerate(extra):
        G, g = make_task(xr)
        s0 = xr.uniform(-1, 1, world.J)
        tasks.append(dict(ctx=c, G=G, g=g, s0=s0, es=880_000 + seed * 10_000 + i, src="fresh"))
    rows = []
    for tk in tasks:
        c, es = tk["ctx"], tk["es"]
        rew = reward_fn(tk["G"], tk["g"])
        row = dict(ctx=list(c), goal_vars=tk["G"], goal=list(map(float, tk["g"])), src=tk["src"])
        true_f = lambda X, U, c=c: world.mean_next(X, U, c)
        row["oracle"] = cem_mpc_episode(true_f, rew, tk["s0"], world, c, np.random.default_rng(es),
                                        np.random.default_rng(es + 1))
        row["random"] = random_episode(rew, tk["s0"], world, c, np.random.default_rng(es), np.random.default_rng(es + 2))
        vr = np.random.default_rng(91_000 + es)
        for v in variants:
            f, _ = predictor(lib, v, cdata, c, visited, vr, world, seed)
            row["FML_" + v] = cem_mpc_episode(f, rew, tk["s0"], world, c, np.random.default_rng(es),
                                              np.random.default_rng(es + 1))
        row["FML_online"] = online_cem_episode(lib, rew, tk["s0"], world, c, np.random.default_rng(es),
                                               np.random.default_rng(es + 1))
        # (B) independent planner + independent random baseline
        f30, _ = predictor(lib, "oracle30", cdata, c, visited, np.random.default_rng(0), world, seed)
        row["indep_oracle"] = rs_mpc_episode(true_f, rew, tk["s0"], world, c, np.random.default_rng(es + 7),
                                             np.random.default_rng(es + 8))
        row["indep_FML_oracle30"] = rs_mpc_episode(f30, rew, tk["s0"], world, c, np.random.default_rng(es + 7),
                                                   np.random.default_rng(es + 8))
        row["indep_random"] = rand_episode_indep(rew, tk["s0"], world, c, np.random.default_rng(es + 7),
                                                 np.random.default_rng(es + 9))
        rows.append(row)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()
                          if k not in ("ctx", "goal")}), flush=True)
    out["plan"] = rows
    out["wall_s"] = time.time() - t0
    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(a.out + ".tmp", a.out)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
