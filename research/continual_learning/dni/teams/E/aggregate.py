"""Aggregate Team E result JSONs (dni/teams/E/res/*.json) into scorecards, comparison tables and LOG.jsonl records.

    PYTHONPATH=. python dni/teams/E/aggregate.py table [cifar|mnist]
    PYTHONPATH=. python dni/teams/E/aggregate.py record <decisions.json>   # {"<kind>_<method>_M<M>": [decision, reason]}

Retrieval-disabled = the learner's parametric head (its inference model). Retrieval-enabled = kNN / NCM over the
learner's store in its own features. Retrieval-only = kNN / NCM over the same (item-identical) store in raw pixel or
random-network feature space, best of {knn1, knn5, ncm} x {raw, randfeat} chosen by mean validation accuracy (this
favours the baseline). Store-only learner = GDumb (fresh net on the store), best checkpoint by validation accuracy
(also favours the baseline). beyond_store = parametric - max(retrieval-only best, GDumb best).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from dni.lab.scorecard import scorecard  # noqa: E402

RES = os.path.join(HERE, "res")


def load(res_dir=RES):
    out = {}
    for p in sorted(glob.glob(os.path.join(res_dir, "*.json"))):
        o = json.load(open(p))
        if not isinstance(o, dict) or "kind" not in o:
            continue
        tag = os.path.basename(p)[:-5]
        out[tag] = o
    return out


def _m(v):
    return float(np.mean(v)) if v is not None and len(v) else float("nan")


def unseen_grid(grid, thr=5.0):
    a = [g["acc"] for g in grid if g["dist"] >= thr]
    s = [g["acc"] for g in grid if g["dist"] < thr]
    far = [g["acc"] for g in grid if g["dist"] >= 15.0]
    return _m(a), _m(s), _m(far)


def store_refs(R, kind, M, seed, tag=None, checksum=None):
    """Best retrieval-only per-task vector and GDumb vectors for a store size. A tagged learner uses the tagged store
    if one exists, else the untagged one; when the learner's store checksum is known it must match."""
    s = None
    for key in ([f"{kind}_store_M{M}_s{seed}_{tag}"] if tag else []) + [f"{kind}_store_M{M}_s{seed}"]:
        if key in R and (checksum is None or abs(R[key].get("store_checksum", 0) - checksum) < 1e-3 * (1 + abs(checksum))):
            s = R[key]
            break
    if s is None:
        return None
    cands = {}
    for space in ("raw", "randfeat"):
        for k, v in s[space].items():
            cands[f"{k}_{space}"] = v
    best = max(cands, key=lambda k: _m(cands[k]))
    ref = {"retr_best_name": best, "retr_best": cands[best], "retr_all": {k: _m(v) for k, v in cands.items()},
           "gdumb_best": s["gdumb_best"], "gdumb_final": s["gdumb_final"], "store_classes": s["store_classes"],
           "checksum": s.get("store_checksum")}
    if "exact_stats" in s:
        ref["exact_stats"] = {k: _m(v) for k, v in s["exact_stats"].items()}
    if kind in ("cifar", "clip"):
        ref["novel_raw"] = s["novel_probe_raw"]
        ref["novel_randfeat"] = s["novel_probe_randfeat"]
        ref["novel_gdumb"] = s["novel_probe_gdumb"]
    else:
        ref["grid_knn5raw"] = unseen_grid(s["angle_grid_knn5raw"])
        ref["grid_ncmraw"] = unseen_grid(s["angle_grid_ncmraw"])
        ref["grid_gdumb"] = unseen_grid(s["angle_grid_gdumb"])
    return ref


ITEM_BYTES = {"cifar": 3072, "mnist": 784, "mnists": 784, "clip": 2048}


def store_only_curve(R, kind, seed):
    """[(M, best store-only accuracy = max(best retrieval-only, GDumb best))] over the untagged / ins1 stores."""
    pts = {}
    for t, o in R.items():
        if o["kind"] == kind and o["method"] == "store" and o["seed"] == seed and o["cfg"].get("tag") in (None, "", "ins1"):
            ref = store_refs(R, kind, o["M"], seed, o["cfg"].get("tag"), o.get("store_checksum"))
            pts[o["M"]] = max(_m(ref["retr_best"]), _m(ref["gdumb_best"]))
    return sorted(pts.items())


def bytes_matched(R, kind, seed, eq_items):
    """Store-only accuracy at a store of eq_items items (log-linear interpolation between measured store sizes;
    beyond the largest measured size: the largest, flagged)."""
    c = store_only_curve(R, kind, seed)
    if not c:
        return None, None
    Ms = np.array([m for m, _ in c], float)
    A = np.array([a for _, a in c])
    if eq_items >= Ms[-1]:
        return float(A[-1]), "capped"
    if eq_items <= Ms[0]:
        return float(A[0]), "floor"
    return float(np.interp(np.log(eq_items), np.log(Ms), A)), "interp"


def exact_best(kind, seed):
    """Best exact all-data sufficient-statistics learner (no exemplars) for cifar / mnist (res/exact/), by mean
    validation accuracy over the trained tasks: {name: mean}, best name, best value."""
    p = os.path.join(RES, "exact", f"{kind}_exactstats_s{seed}.json")
    if not os.path.exists(p):
        return None
    o = json.load(open(p))
    allv = {f"{k}_{space}": _m(v) for space in ("raw", "randfeat") for k, v in o[space].items()}
    b = max(allv, key=allv.get)
    return allv, b, allv[b]


def rf_ref(kind, seed):
    """The coordinator-required control: 2,048-d random conv features declared at t=0 + exact ridge head."""
    p = os.path.join(RES, "exact", f"{kind}_randfeat_s{seed}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def store_equivalent(R, kind, seed, acc_value):
    """Store size (items) at which the store-only system (best of retrieval-only / GDumb) reaches acc_value
    (log-linear interpolation on the measured curve; '>max' if never reached, '<min' if already reached)."""
    c = store_only_curve(R, kind, seed)
    if not c:
        return None
    for (m0, a0), (m1, a1) in zip(c[:-1], c[1:]):
        if a0 < acc_value <= a1:
            f = (acc_value - a0) / (a1 - a0)
            return float(np.exp(np.log(m0) + f * (np.log(m1) - np.log(m0))))
    if acc_value <= c[0][1]:
        return f"<={c[0][0]}"
    return f">{c[-1][0]}"


def card_for(R, tag):
    o = R[tag]
    kind, method, M, seed = o["kind"], o["method"], o["M"], o["seed"]
    rows = o["rows"]
    n_train = len(rows) if method != "joint" else (20 if kind == "mnist" else 8)
    if method == "joint":
        A = np.array([rows[0]["acc"]])
        lr = [0] * n_train + [-1] * (len(rows[0]["acc"]) - n_train)
    else:
        A = np.array([r["acc"] for r in rows])
        lr = list(range(n_train)) + [-1] * (A.shape[1] - n_train)
    ref = store_refs(R, kind, M, seed, o["cfg"].get("tag"), o.get("store_checksum")) if M > 0 else None
    retr = None
    if ref is not None:
        retr = list(ref["retr_best"]) + [np.nan] * (A.shape[1] - n_train)
    fresh = None
    fr = R.get(f"{kind}_fresh_M0_s{seed}")
    arch = dict(total_params=o["params"] * o.get("n_models", 1), active_params=o["params"],
                trainable_params_per_update=o["params"], store_items=M,
                store_bytes=M * ITEM_BYTES[kind] + (M * 400 if method == "derpp" else 0),
                train_steps=o["steps"], cpu_s=round(o.get("cpu_s", 0), 1))
    card = scorecard(A, lr, retrieval=retr, **arch)
    param_final = A[-1, :n_train]
    I = card["intelligence"]
    I["retrieval_disabled_final_avg"] = _m(param_final)
    if "retrieval_enabled" in o:
        for k, v in o["retrieval_enabled"].items():
            I[f"retrieval_enabled_{k}_final_avg"] = _m(v)
    if ref is not None:
        I["retrieval_only_best"] = _m(ref["retr_best"])
        I["retrieval_only_best_name"] = ref["retr_best_name"]
        I["store_only_gdumb_best"] = _m(ref["gdumb_best"])
        I["store_only_gdumb_final"] = _m(ref["gdumb_final"])
        if "exact_stats" in ref:
            I["exact_stats_all_data"] = ref["exact_stats"]
            I["gain_over_exact_slda"] = _m(param_final) - ref["exact_stats"]["slda"]
        I["beyond_store_param"] = _m(param_final) - max(_m(ref["retr_best"]), _m(ref["gdumb_best"]))
        # information-matched: give the store-only side the learner's whole persistent state in extra items
        state_bytes = o["params"] * 4 * o.get("n_models", 1) + (M * 400 if method == "derpp" else 0)
        eq = M + state_bytes / ITEM_BYTES[kind]
        bm, how = bytes_matched(R, kind, seed, eq)
        if bm is not None:
            I["bytes_matched_store_items"] = eq
            I["bytes_matched_store_only"] = bm
            I["beyond_store_bytes_matched"] = _m(param_final) - bm
            I["bytes_matched_how"] = how
        I["store_equivalent_items"] = store_equivalent(R, kind, seed, _m(param_final))
        if "retrieval_enabled" in o:
            be = max(_m(v) for v in o["retrieval_enabled"].values())
            I["beyond_store_best_enabled"] = be - max(_m(ref["retr_best"]), _m(ref["gdumb_best"]))
    rf = rf_ref(kind, seed)
    if rf is not None:
        I["rf2048_exact_ridge"] = rf["rf2048"]["ridge_final_avg"]
        I["gain_over_rf2048_ridge"] = _m(param_final) - rf["rf2048"]["ridge_final_avg"]
        st = rf["rf2048"]["store"].get(str(M))
        if st:
            I["rf2048_store_knn5"] = st["knn5"]
        if kind == "mnist":
            I["rf2048_unseen_angle"], I["rf2048_far_angle"] = rf["rf2048"]["unseen_angle"], rf["rf2048"]["far_angle"]
    eb = exact_best(kind, seed)
    if eb is not None:
        I["exact_stats_all_data"] = eb[0]
        I["gain_over_exact_slda"] = _m(param_final) - eb[2]   # best exact statistics learner (name in exact_stats)
    if kind in ("cifar", "clip") and method != "joint":
        last = rows[-1]
        if "stale_proto" in last:
            I["proto_stale_final_avg"] = _m(last["stale_proto"][:n_train])
        if "transported_proto" in last:
            I["proto_transported_final_avg"] = _m(last["transported_proto"][:n_train])
    if kind in ("cifar", "clip"):
        if "novel_probe" in o:
            for k, v in o["novel_probe"].items():
                I[f"novel_{k}"] = v
            if ref is not None:
                for src in ("raw", "randfeat", "gdumb"):
                    for k, v in ref[f"novel_{src}"].items():
                        I[f"novel_{k}_{src}"] = v
        if fr is not None and method != "joint":
            til_acq = [rows[t]["til"][t] for t in range(n_train)]
            fa = [fr["acc"][str(t)] for t in range(n_train) if str(t) in fr["acc"]]
            card["learning"]["acquisition_TIL"] = _m(til_acq)
            card["learning"]["fresh_TIL"] = _m(fa)
            card["learning"]["fwt_vs_fresh_TIL"] = _m(np.array(til_acq[:len(fa)]) - np.array(fa))
            card["learning"]["fwt_late_half_TIL"] = _m(np.array(til_acq[n_train // 2:len(fa)]) -
                                                       np.array(fa[n_train // 2:]))
    else:
        if "angle_grid_param" in o:
            u, s_, far = unseen_grid(o["angle_grid_param"])
            I["unseen_angle_param"], I["seen_angle_param"], I["far_angle_param"] = u, s_, far
        for k in ("knn5feat", "ncmfeat"):
            if f"angle_grid_{k}" in o:
                u, s_, far = unseen_grid(o[f"angle_grid_{k}"])
                I[f"unseen_angle_{k}"], I[f"far_angle_{k}"] = u, far
        if ref is not None:
            for k in ("knn5raw", "ncmraw", "gdumb"):
                I[f"unseen_angle_{k}"], _, I[f"far_angle_{k}"] = ref[f"grid_{k}"]
        if fr is not None and method != "joint":
            ts = [int(t) for t in fr["acc"]]
            card["learning"]["fwt_vs_fresh"] = _m([A[t, t] - fr["acc"][str(t)] for t in ts if t < n_train])
            card["learning"]["zero_shot_next_task"] = _m([A[t - 1, t] for t in range(1, n_train)])
    return card


def table(R, kind):
    keys = sorted([t for t in R if R[t]["kind"] == kind and R[t]["method"] not in ("store", "fresh")],
                  key=lambda t: (R[t]["seed"], R[t]["M"], R[t]["method"]))
    print(f"\n== {kind} ==")
    hdr = ("tag", "final", "forget", "acq", "re_ncm", "re_knn5", "retr", "gdumb", "beyond", "beyondB", "novel5",
           "novel50", "pStale", "pTransp", "gainSLDA", "gainRF")
    if kind == "mnist":
        hdr = ("tag", "final", "forget", "acq", "re_ncm", "re_knn5", "retr", "gdumb", "beyond", "beyondB", "unseenP",
               "farP", "farKraw", "farGD", "gainEx", "gainRF", "farRF")
    print(" ".join(f"{h:>8}" if i else f"{h:<34}" for i, h in enumerate(hdr)))
    for t in keys:
        c = card_for(R, t)
        I, Rt, L = c["intelligence"], c["retention"], c["learning"]

        def f(x):
            return f"{x:8.3f}" if isinstance(x, (int, float)) and x == x else f"{'-':>8}"
        vals = [Rt["final_avg"], Rt["avg_forgetting"], L["acquisition"], I.get("retrieval_enabled_ncm_final_avg"),
                I.get("retrieval_enabled_knn5_final_avg"), I.get("retrieval_only_best"), I.get("store_only_gdumb_best"),
                I.get("beyond_store_param"), I.get("beyond_store_bytes_matched")]
        if kind in ("cifar", "clip"):
            vals += [I.get("novel_ncm_5shot"), I.get("novel_ncm_50shot"), I.get("proto_stale_final_avg"),
                     I.get("proto_transported_final_avg"), I.get("gain_over_exact_slda"), I.get("gain_over_rf2048_ridge")]
        else:
            vals += [I.get("unseen_angle_param"), I.get("far_angle_param"), I.get("far_angle_knn5raw"),
                     I.get("far_angle_gdumb"), I.get("gain_over_exact_slda"), I.get("gain_over_rf2048_ridge"),
                     I.get("rf2048_far_angle")]
        print(f"{t:<34}" + " ".join(f(v) for v in vals))
    for t in sorted(t for t in R if R[t]["kind"] == kind and R[t]["method"] == "store"):
        ref = store_refs(R, kind, R[t]["M"], R[t]["seed"], R[t]["cfg"].get("tag"), R[t].get("store_checksum"))
        extra = f" exact={ref.get('exact_stats')}" if "exact_stats" in ref else ""
        if kind in ("cifar", "clip"):
            extra += f" novel raw {ref['novel_raw']} rand {ref['novel_randfeat']} gdumb {ref['novel_gdumb']}"
        print(f"{t}: classes={ref['store_classes']} retr={ {k: round(v, 3) for k, v in ref['retr_all'].items()} } "
              f"gdumb_best={_m(ref['gdumb_best']):.3f} final={_m(ref['gdumb_final']):.3f}" + extra)


def seeds_table(R, kind, keys=("final", "beyond_store_param", "beyond_store_bytes_matched", "gain_over_exact_slda",
                                    "retrieval_enabled_ncm_final_avg", "proto_transported_final_avg", "novel_ncm_5shot")):
    """mean +- sd over seeds per (method, M, tag); paired difference SA-CLS - CLS-ER per seed."""
    groups = defaultdict(dict)
    for t, o in R.items():
        if o["kind"] != kind or o["method"] in ("store", "fresh"):
            continue
        c = card_for(R, t)
        v = dict(c["intelligence"])
        v["final"] = c["retention"]["final_avg"]
        groups[(o["method"], o["M"], o["cfg"].get("tag") or "")][o["seed"]] = v
    print(f"\n== {kind}: mean +- sd over seeds ==")
    print(f"{'method':<8}{'M':>7}{'tag':>6}{'n':>3} " + " ".join(f"{k[:14]:>15}" for k in keys))
    for (m, M, tag), d in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        cells = []
        for k in keys:
            vals = [d[sd].get(k) for sd in d if isinstance(d[sd].get(k), (int, float))]
            cells.append(f"{np.mean(vals):7.3f}+-{np.std(vals):5.3f}" if vals else f"{'-':>15}")
        print(f"{m:<8}{M:>7}{tag:>6}{len(d):>3} " + " ".join(cells))
    for M in sorted({k[1] for k in groups}):
        a, b = groups.get(("sacls", M, "")), groups.get(("clser", M, ""))
        if a and b:
            diff = [a[sd]["final"] - b[sd]["final"] for sd in a if sd in b]
            print(f"SA-CLS - CLS-ER at M={M}: per-seed {np.round(diff, 3).tolist()} mean {np.mean(diff):+.3f}")
        a, b = groups.get(("erema", M, "")), groups.get(("er", M, ""))
        if a and b:
            diff = [a[sd]["final"] - b[sd]["final"] for sd in a if sd in b]
            print(f"ER+EMA - ER at M={M}: per-seed {np.round(diff, 3).tolist()} mean {np.mean(diff):+.3f}")
    return groups


def record_all(R, decisions):
    from dni.lab.record import record
    ids = {}
    for tag, (dec, reason, hyp) in decisions.items():
        o = R[tag]
        c = card_for(R, tag)
        cfg = {k: v for k, v in o["cfg"].items()}
        cfg.update(kind=o["kind"], method=o["method"], M=o["M"])
        rid = record(team="E", hypothesis=hyp, name=f"E {tag}", config=cfg, card=c, decision=dec, reason=reason,
                     split="validation", seeds=[o["seed"]], cpu_s=o.get("cpu_s"),
                     artifacts=[f"dni/teams/E/res/{tag}.json"],
                     notes="retrieval-disabled = parametric head; retrieval-enabled = kNN/NCM over store in learned "
                           "features; retrieval-only/GDumb on the item-identical store (see aggregate.py doc)")
        ids[tag] = rid
        print(tag, rid)
    return ids


if __name__ == "__main__":
    R = load()
    if sys.argv[1] == "table":
        for k in (sys.argv[2:] or ["cifar", "mnist", "clip"]):
            table(R, k)
    elif sys.argv[1] == "seeds":
        for k in (sys.argv[2:] or ["cifar", "mnist", "clip"]):
            seeds_table(R, k)
    elif sys.argv[1] == "record":
        ids = record_all(R, json.load(open(sys.argv[2])))
        with open(os.path.join(HERE, "decisions", "run_ids.jsonl"), "a") as f:
            f.write(json.dumps(ids) + "\n")
