"""Admission cost per M4 family (generate_admitted with the N13 identifiability gate, k=4). usage: admit_rate.py N WORKERS"""
import json, multiprocessing as mp, sys, time
import numpy as np
N, W = int(sys.argv[1]), int(sys.argv[2])

def one(args):
    fam, seed = args
    from crucible6 import gen
    from crucible6.gen.families4 import family_config
    cfg = family_config(fam)
    t0 = time.process_time()
    try:
        p, s0, rep, used = gen.generate_admitted(cfg, seed)
        return {"fam": fam, "ok": True, "tries": rep["tries"], "cpu_s": time.process_time() - t0}
    except RuntimeError as e:
        return {"fam": fam, "ok": False, "tries": 64, "cpu_s": time.process_time() - t0}

if __name__ == "__main__":
    from crucible6.gen.families4 import dev_seeds
    jobs = [(f, s) for f in ("M4-thermal", "M4-regulatory", "M4-mixed") for s in dev_seeds(f, N, tag="clr-stage8/admit")]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    for f in ("M4-thermal", "M4-regulatory", "M4-mixed"):
        r = [x for x in rows if x["fam"] == f]
        tries = sum(x["tries"] for x in r); ok = sum(x["ok"] for x in r)
        print(json.dumps({"family": f, "requested": len(r), "admitted": ok, "seeds_tried": tries,
                          "admission_rate": round(ok / tries, 3), "cpu_s_per_admitted_mean": round(sum(x["cpu_s"] for x in r) / max(ok, 1), 1),
                          "cpu_s_max": round(max(x["cpu_s"] for x in r), 1)}))
    print(json.dumps({"wall_s": round(time.time() - t0, 1), "workers": W}))
