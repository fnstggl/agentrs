"""WS-N D6-79 (c) DEVELOPMENT measurement (development data only; public salts; nothing sealed or registered).

Does the lab source reach the critical values of the target conditions of M4-thermal-L2 worlds of the NOVEL-PARAM
design (train = sealed-SAME configuration: shape A + exact A; NOVEL-PARAM test: shape A + exact B), and what are the
discriminating-entry yield and the persistence P_primary per split? Worlds: WS-CD's development builds (public salts
"public:l2:s1" / "public:l2:s2") in /workspace/crucible6-runs/l2-cd-dev/20261208T022927Z-split2-7065be243/ (15
train-configuration worlds, 16 NOVEL-PARAM worlds); no world is built here.

Per world and lab-source variant (default: preheats 0/8/20, ramps alt/none; extended: preheats 0/8/20/40/80, ramps
alt/none/fast), over every lab trajectory: states, primed states, near-gate primed states, the nearest critical
value at primed states, the lab-cell heat range; then the queries of the lab source only (forks lab/near_gate 16,
lab/random 4), scored by uniform and persistence: discriminating entries and P_primary.
"""
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time

CD = "/workspace/crucible6-runs/l2-cd-dev/20261208T022927Z-split2-7065be243"


def _cfgs():
    from crucible6.config import WorldConfig
    from crucible6.gen.schema4 import MechSplit
    np_cfg = WorldConfig.from_json(json.dumps(json.load(open(f"{CD}/novel-param-NOVEL-PARAM/pool.json"))["cfg"]))
    ms = {m.level: m for m in np_cfg.m4.mech_split}
    tr = dataclasses.replace(np_cfg, m4=dataclasses.replace(np_cfg.m4, mech_split=(
        MechSplit(ms["shape"].salt_id, "A", "shape"), MechSplit(ms["exact"].salt_id, "A", "exact"))))
    return {"SAME(train cfg)": tr, "NOVEL-PARAM": np_cfg}


def _world(split, i):
    import numpy as np
    if split == "NOVEL-PARAM":
        z = np.load(f"{CD}/novel-param-NOVEL-PARAM/pool.npz")
        p = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"p{i}/")}
        s = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{i}/")}
        t = json.load(open(f"{CD}/novel-param-NOVEL-PARAM/pool.json"))["targets"][i]
        return p, s, int(t)
    z = np.load(f"{CD}/novel-param-train/build/worlds/{i:05d}.npz")
    p = {k[2:]: z[k] for k in z.files if k.startswith("p/")}
    s = {k[2:]: z[k] for k in z.files if k.startswith("s/")}
    t = json.load(open(f"{CD}/novel-param-train/build/worlds/{i:05d}.json"))["summary"]["target"]
    return p, s, int(t)


VARIANTS = {"default": {"lab_preheats": (0, 8, 20), "lab_ramps": ("alt", "none")},
            "extended": {"lab_preheats": (0, 8, 20, 40, 80), "lab_ramps": ("alt", "none", "fast")}}


def one(args):
    split, i = args
    import numpy as np
    from crucible6.evalx.l2 import gate as G, predictors as PR, queries as Q, rollout as RO, scoring as S
    cfg = _cfgs()[split]
    p, s0, r = _world(split, i)
    out = {"split": split, "world": i, "target": r}
    for vname, v in VARIANTS.items():
        trajs = RO.lab_trajectories(cfg, p, s0, r, 64, v["lab_preheats"], v["lab_ramps"])
        n_states = n_primed = n_near = 0
        rels, crit, heat = [], [], []
        for tr in trajs:
            for st in tr.states:
                y, x = G.front_cell(cfg, st, 0)
                if not (0 <= y < cfg.height and 0 <= x < cfg.width):
                    continue
                n_states += 1
                heat.append(int(st["cell_heat"][y, x]))
                if G.primed(cfg, p, r, st, y, x):
                    n_primed += 1
                    gi = G.gate_info(cfg, p, r, st, y, x)
                    if np.isfinite(gi["rel"]):
                        rels.append(float(gi["rel"]))
                        crit.append(float(gi["critical"]))
                    n_near += int(gi["near"])
        src = Q.Sources(random=False, lab=True, T_lab=64, lab_preheats=v["lab_preheats"], lab_ramps=v["lab_ramps"])
        quota = Q.ForkQuota(random_near_gate=0, random_random=0, lab_near_gate=16, lab_random=4)
        wq = Q.world_queries(cfg, p, s0, f"{split}-{i}", 20261208 + i, quota=quota, sources=src, target=r)
        ll = S.score_world(cfg, wq, {"uniform": PR.UniformPredictor(), "persistence": PR.PersistencePredictor()})
        sm = S.summarise([wq], [ll])
        pr = sm["primary"]
        out[vname] = {"n_traj": len(trajs), "n_states": n_states, "n_primed": n_primed, "n_near_primed": n_near,
                      "min_rel_primed": min(rels) if rels else None,
                      "crit_at_primed": [min(crit), max(crit)] if crit else None,
                      "lab_heat_range": [min(heat), max(heat)] if heat else None,
                      "n_forks": len(wq.forks), "n_queries": wq.n_queries, "n_disc_queries": pr["n_queries"],
                      "n_disc_entries": pr["n_entries"],
                      "P_primary": {n: v_["P_primary"] for n, v_ in pr["predictors"].items()},
                      "P_unfiltered": {n: sm["predictors"][n]["all"]["P_unfiltered"] for n in pr["predictors"]}}
    return out


def main():
    out_path = sys.argv[1]
    t0 = time.time()
    jobs = [("SAME(train cfg)", i) for i in range(1, 16)] + [("NOVEL-PARAM", i) for i in range(16)]
    import os.path as op
    jobs = [j for j in jobs if j[0] == "NOVEL-PARAM" or op.exists(f"{CD}/novel-param-train/build/worlds/{j[1]:05d}.npz")]
    with mp.get_context("spawn").Pool(8) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    agg = {}
    for split in ("SAME(train cfg)", "NOVEL-PARAM"):
        for v in VARIANTS:
            rs = [r[v] for r in rows if r["split"] == split]
            n_e = sum(x["n_disc_entries"] for x in rs)
            pool_p = {n: (sum(x["P_primary"][n] * x["n_disc_entries"] for x in rs if x["P_primary"][n] is not None)
                          / n_e if n_e else None) for n in ("uniform", "persistence")}
            agg[f"{split}/{v}"] = {
                "n_worlds": len(rs), "worlds_with_near_primed_states": sum(1 for x in rs if x["n_near_primed"] > 0),
                "worlds_with_discriminating_entries": sum(1 for x in rs if x["n_disc_entries"] > 0),
                "n_disc_entries": n_e, "n_disc_queries": sum(x["n_disc_queries"] for x in rs),
                "n_queries": sum(x["n_queries"] for x in rs), "P_primary_pooled": pool_p,
                "persistence_P_primary_per_world": [x["P_primary"]["persistence"] for x in rs],
                "min_rel_primed_per_world": [x["min_rel_primed"] for x in rs],
                "lab_heat_max_per_world": [x["lab_heat_range"][1] if x["lab_heat_range"] else None for x in rs],
                "crit_at_primed_per_world": [x["crit_at_primed"] for x in rs]}
    res = {"note": "DEVELOPMENT DATA ONLY (public salts; WS-CD development worlds; WS-N D6-79 (c))",
           "source": CD, "variants": {k: {kk: list(vv) for kk, vv in v.items()} for k, v in VARIANTS.items()},
           "aggregate": agg, "rows": rows, "wall_s": time.time() - t0}
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("n_worlds", "worlds_with_near_primed_states",
                                                "worlds_with_discriminating_entries", "n_disc_entries",
                                                "P_primary_pooled")} for k, v in agg.items()}, indent=1))


if __name__ == "__main__":
    main()
