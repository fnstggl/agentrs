"""EU job 2: paired comparison of two backbones' embeddings for the consequence head on the SAME held-out records:
AUC(B) - AUC(A) of p(ok) / refusal / novelty for one arm, seed by seed (paired bootstrap over records, 2000 draws),
and for the seed-averaged prediction.

usage: eu_paired_backbone.py A_rotate.json B_rotate.json [--arm ro_kd_lin] [--out OUT.json]"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, open_store  # noqa: E402
from eu_replay import executed, novelty_targets, store_path  # noqa: E402


def boot_diff(pa, pb, y, n=2000, seed=0):
    idx = list(range(len(y)))
    r = random.Random(seed)
    d0 = auc(list(zip(pb, y))) - auc(list(zip(pa, y)))
    ds = []
    for _ in range(n):
        s = [r.choice(idx) for _ in idx]
        ys = [y[i] for i in s]
        if len(set(ys)) < 2:
            continue
        ds.append(auc([(pb[i], ys[k]) for k, i in enumerate(s)]) - auc([(pa[i], ys[k]) for k, i in enumerate(s)]))
    ds.sort()
    return {"diff": d0, "ci95": [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--arm", default="ro_kd_lin")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    A = [r for r in json.load(open(a.a)) if r["arm"] == a.arm]
    B = [r for r in json.load(open(a.b)) if r["arm"] == a.arm]
    out = {}
    for T in sorted({r["test"] for r in A} & {r["test"] for r in B}):
        recs = executed(sorted(open_store(store_path(T)).all(), key=lambda r: (r.decision.ts, r.exp_id)))
        nov = novelty_targets(recs)
        ys = {"ok": {r.exp_id: int(str(r.result.status) == "ok") for r in recs},
              "ref": {r.exp_id: int(str(r.result.status) == "denied") for r in recs},
              "new": {r.exp_id: int(nov[r.exp_id]) for r in recs}}
        ra = {r["seed"]: r["pred"] for r in A if r["test"] == T}
        rb = {r["seed"]: r["pred"] for r in B if r["test"] == T}
        seeds = sorted(set(ra) & set(rb))
        res = {}
        for m in ("ok", "ref", "new"):
            es = [e for e in ys[m] if all(e in ra[s] and e in rb[s] for s in seeds)]
            y = [ys[m][e] for e in es]
            per = [boot_diff([ra[s][e][m] for e in es], [rb[s][e][m] for e in es], y, seed=s) for s in seeds]
            ma = [sum(ra[s][e][m] for s in seeds) / len(seeds) for e in es]
            mb = [sum(rb[s][e][m] for s in seeds) / len(seeds) for e in es]
            res[m] = {"n": len(es), "auc_a_mean_pred": auc(list(zip(ma, y))), "auc_b_mean_pred": auc(list(zip(mb, y))),
                      "mean_pred_diff": boot_diff(ma, mb, y), "per_seed": per}
        out[T] = res
        print(T, json.dumps({m: {"a": round(v["auc_a_mean_pred"], 3), "b": round(v["auc_b_mean_pred"], 3),
                                 "diff": round(v["mean_pred_diff"]["diff"], 3),
                                 "ci95": [round(x, 3) for x in v["mean_pred_diff"]["ci95"]],
                                 "per_seed": [round(p["diff"], 3) for p in v["per_seed"]]} for m, v in res.items()}),
              flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
