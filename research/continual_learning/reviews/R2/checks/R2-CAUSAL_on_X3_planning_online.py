"""Supplement to R2-CAUSAL_on_X3_planning.py for seed 0: the 'online_observe' protocol (no window, no boundary, X3's
OWN online inference -- MechLibrary.observe with gate, change-point test, spawn/switch and commits -- running on a deep
copy of the saved library while the agent acts).  It was added after the seed-0 run of the main script had started;
this script recomputes only that protocol on exactly the same tasks, start states, CEM noise and previous-context
prefix (same rng seeds), and merges its scores with the main script's seed-0 output.
Usage: ... python R2-CAUSAL_on_X3_planning_online.py [seed]   (needs R2-CAUSAL_on_X3_planning_s<seed>.json)
"""
import sys
sys.dont_write_bytecode = True
import importlib.util, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2c_plan", os.path.join(HERE, "R2-CAUSAL_on_X3_planning.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    base = json.load(open(os.path.join(HERE, f"R2-CAUSAL_on_X3_planning_s{seed}.json")))
    world = P.MechWorld(seed)
    stream = P.make_stream(seed, P.NSEG)
    npz = os.path.join(P.X3, "results", f"fml_s{seed}_v2.npz")
    lib = P.MechLibrary.load(npz)
    prov = json.load(open(os.path.join(P.X3, "results", f"fml_s{seed}_v2_prov.json")))
    vt = P.version_truth(lib, stream, prov)
    visited = set(stream)
    seen_versions = [set(c[j] for c in stream) for j in range(world.J)]
    n_fresh = len(base["rows"]["fresh_tasks"])

    def tasks(prng, n):
        combos = P.unseen_combos(prng, visited, seen_versions, n)
        out = []
        for c in combos:
            G, g = P.make_task(prng)
            out.append((c, G, g, prng.uniform(-1, 1, world.J)))
        return out

    seg = P.NSEG - 1
    sets = {"x3_tasks": tasks(np.random.default_rng(60_000 + seed * 1000 + seg), 6),
            "fresh_tasks": tasks(np.random.default_rng(777_000 + seed), n_fresh)}
    pre = P.rollout(world, stream[-1], np.random.default_rng(880_000 + seed), 30, reset_every=30)
    res = dict(seed=seed, rows={}, scores={})
    for setname, tl in sets.items():
        rows = base["rows"][setname]
        out = []
        for i, (c, G, g, s0) in enumerate(tl):
            assert list(c) == rows[i]["ctx"], "task mismatch with the main run"
            rew = P.reward_fn(G, g)
            es = (70_000 + seed * 10_000 + seg * 10 + i) if setname == "x3_tasks" else (990_000 + seed * 1000 + i)
            R, am, al, nsp = P.observe_episode(lib, rew, s0, world, c, np.random.default_rng(es),
                                               np.random.default_rng(es + 1), vt, pre)
            r = dict(ctx=list(c), oracle=rows[i]["oracle"], random=rows[i]["random"], online_observe=R,
                     online_observe_idacc_mean=am, online_observe_idacc_last=al, online_observe_new_versions=nsp)
            out.append(r)
            print(setname, i, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        res["rows"][setname] = out
    allr = res["rows"]["x3_tasks"] + res["rows"]["fresh_tasks"]
    for name, rs in (("x3_tasks", res["rows"]["x3_tasks"]), ("fresh_tasks", res["rows"]["fresh_tasks"]), ("pooled", allr)):
        num = sum(r["online_observe"] - r["random"] for r in rs); den = sum(r["oracle"] - r["random"] for r in rs)
        per = [(r["online_observe"] - r["random"]) / (r["oracle"] - r["random"]) for r in rs]
        res["scores"][name] = dict(A=round(num / den, 3), B_median=round(float(np.median(per)), 3),
                                   idacc=round(float(np.mean([r["online_observe_idacc_mean"] for r in rs])), 3),
                                   new_versions_mean=float(np.mean([r["online_observe_new_versions"] for r in rs])))
    res["wall_s"] = time.time() - t0
    print(json.dumps(res["scores"], indent=1))
    p = os.path.join(HERE, f"R2-CAUSAL_on_X3_planning_online_s{seed}.json")
    json.dump(res, open(p + ".tmp", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
