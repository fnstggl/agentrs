"""Task-stream feasibility: generate N worlds per M4 family (params only, no admission), record each world's
EVALUATOR-SIDE mechanism record (chemistry topology, per-reaction condition canonical forms, network fingerprint),
count distinct mechanisms and recurrences, and test a NOVEL-SKELETON split with a public salt.

usage: stream.py N WORKERS
"""
import json
import multiprocessing as mp
import sys
import time
from collections import Counter

import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
FAMS = ("M4-thermal", "M4-regulatory", "M4-mixed")


def record(args):
    cfg_json, seed = args
    from crucible6 import gen, law
    from crucible6.config import WorldConfig
    from crucible6.gen.fingerprint import topology_hash
    cfg = WorldConfig.from_json(cfg_json)
    t0 = time.perf_counter()
    p = gen.generate(cfg, seed)
    dt = time.perf_counter() - t0
    K = cfg.chemistry.n_species
    bc = np.asarray(p["rx_cond"])
    forms = {lv: list(law.fingerprint(bc, K, lv, p)) for lv in law.LEVELS}
    return {"seed": seed, "gen_s": dt, "topology": topology_hash(p), "network": law.network_fingerprint(bc, K, p),
            "forms": forms, "R": int(bc.shape[0]),
            "chem_hash": __import__("hashlib").sha256(b"".join(np.ascontiguousarray(p[k]).tobytes() for k in
                                                               ("species_comp", "rx_reactants", "rx_products",
                                                                "rx_catalyst", "rx_delta_e"))).hexdigest()[:16]}


def summarise(rows, label):
    out = {"label": label, "worlds": len(rows), "gen_ms_mean": round(1e3 * np.mean([r["gen_s"] for r in rows]), 1)}
    for lv in ("skeleton", "ops", "shape", "exact"):
        c = Counter(f for r in rows for f in r["forms"][lv] if f != "true")
        seen, recur = set(), 0
        for r in rows:                               # stream order: worlds with >= 1 previously seen mechanism
            fs = {f for f in r["forms"][lv] if f != "true"}
            if fs & seen:
                recur += 1
            seen |= fs
        out[lv] = {"distinct": len(c), "conditions": sum(c.values()), "top5_share": round(
            sum(n for _, n in c.most_common(5)) / max(1, sum(c.values())), 3), "singletons": sum(1 for n in c.values() if n == 1),
            "worlds_with_recurrence": recur}
    out["network_distinct"] = len({r["network"] for r in rows})
    out["chem_topology_distinct"] = len({r["topology"] for r in rows})
    out["chem_exact_distinct"] = len({r["chem_hash"] for r in rows})
    out["empty_conditions"] = sum(f == "true" for r in rows for f in r["forms"]["skeleton"])
    return out


if __name__ == "__main__":
    from crucible6.gen.families4 import family_config, dev_seeds
    from crucible6.gen import mechsplit
    ctx = mp.get_context("spawn")
    res = {}
    with ctx.Pool(WORKERS) as pool:
        for fam in FAMS:
            cfg = family_config(fam)
            seeds = dev_seeds(fam, N, tag="clr-stage8/v0")
            t0 = time.perf_counter()
            rows = pool.map(record, [(cfg.to_json(), s) for s in seeds], chunksize=8)
            wall = time.perf_counter() - t0
            s = summarise(rows, fam)
            s["wall_s"] = round(wall, 1)
            res[fam] = rows
            print(json.dumps(s), flush=True)
        # cross-family overlap of skeletons / shapes
        for lv in ("skeleton", "shape"):
            sets = {f: {x for r in res[f] for x in r["forms"][lv] if x != "true"} for f in FAMS}
            print(json.dumps({"cross_family_" + lv: {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(FAMS)
                                                       for b in FAMS[i + 1:]}}), flush=True)
        # chemistry is a function of (ChemistryBudget, seed) only: same seed in two families -> same chemistry
        same = sum(a["chem_hash"] == b["chem_hash"] for a, b in zip(res["M4-thermal"],
                                                                    [record((family_config("M4-mixed").to_json(), r["seed"]))
                                                                     for r in res["M4-thermal"][:50]]))
        print(json.dumps({"same_seed_same_chemistry_thermal_vs_mixed_of_50": int(same)}), flush=True)
        # NOVEL-SKELETON split with a public salt: train part A, test part B
        base = family_config("M4-thermal")
        tr, te = mechsplit.split_pair(base, "NOVEL-SKELETON", ("public:clr-stage8-s1",))
        nS = min(N, 200)
        t0 = time.perf_counter()
        rtr = pool.map(record, [(tr.to_json(), s) for s in dev_seeds("M4-thermal", nS, tag="clr-stage8/train")], chunksize=4)
        rte = pool.map(record, [(te.to_json(), s) for s in dev_seeds("M4-thermal", nS, tag="clr-stage8/test")], chunksize=4)
        wall = time.perf_counter() - t0
        sk_tr = {x for r in rtr for x in r["forms"]["skeleton"] if x != "true"}
        sk_te = {x for r in rte for x in r["forms"]["skeleton"] if x != "true"}
        print(json.dumps({"novel_skeleton_split": {"train_worlds": nS, "test_worlds": nS, "wall_s": round(wall, 1),
                                                   "train_gen_ms": round(1e3 * np.mean([r["gen_s"] for r in rtr]), 1),
                                                   "test_gen_ms": round(1e3 * np.mean([r["gen_s"] for r in rte]), 1),
                                                   "train_distinct_skeletons": len(sk_tr),
                                                   "test_distinct_skeletons": len(sk_te),
                                                   "overlap": len(sk_tr & sk_te)}}), flush=True)
    with open("stream_records.json", "w") as f:
        json.dump({k: [{kk: vv for kk, vv in r.items()} for r in v] for k, v in res.items()}, f)
