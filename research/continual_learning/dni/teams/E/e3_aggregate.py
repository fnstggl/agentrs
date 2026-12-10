"""Aggregate E3 results (res_e3/*.json): per-head scorecards, seed tables, paired differences, LOG.jsonl records.

    PYTHONPATH=. python dni/teams/E/e3_aggregate.py table
    PYTHONPATH=. python dni/teams/E/e3_aggregate.py record     # one record per (kind, seed, head) + joint
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from dni.lab.scorecard import scorecard  # noqa: E402

RES = os.path.join(HERE, "res_e3")
HEADS = ("rf", "rfw", "cat_t", "cat_tc", "cat_s", "psi_t", "net")
NAMES = {"rf": "RF-2048 exact ridge (base)", "rfw": "RF-wide exact ridge (byte-matched control)",
         "cat_t": "CAT-T [RF-2048 || psi] transported", "cat_tc": "CAT-T + residual charge",
         "cat_s": "CAT stale (no transport)", "psi_t": "psi-only ridge (transported)",
         "net": "slow network head (ER+EMA)"}


def load():
    R = {}
    for p in glob.glob(os.path.join(RES, "*.json")):
        R[os.path.basename(p)[:-5]] = json.load(open(p))
    return R


def head_card(o, h, fresh=None):
    A = np.array(o["A"][h])
    n_train = A.shape[0]
    lr = list(range(n_train)) + [-1] * (A.shape[1] - n_train)
    b = o["bytes"]
    state = {"rf": b["rf_head"], "rfw": b["rfw_head"], "net": b["nets"] + b["store"]}.get(h, b["learned_total"])
    card = scorecard(A, lr, state_bytes=int(state), d_psi=o["d_psi"], D_base=o["D_base"], D_wide=o["D_wide"])
    At = np.array(o["A_til"][h])
    if o["kind"] == "cifar":
        fr = None
        if fresh is not None:
            fr = [fresh["til"].get(str(t), np.nan) for t in range(At.shape[1])]
        ct = scorecard(At, lr, fresh=fr)
        card["learning"]["acquisition_TIL"] = ct["learning"]["acquisition"]
        for k in ("plasticity", "late_plasticity", "fwt_vs_fresh"):
            if k in ct["learning"]:
                card["learning"][f"{k}_TIL"] = ct["learning"][k]
    elif fresh is not None:
        ts = [int(t) for t in fresh["til"]]
        pl = [A[t, t] / fresh["til"][str(t)] for t in ts if t < n_train]
        card["learning"]["plasticity"] = float(np.mean(pl))
        card["learning"]["fwt_vs_fresh"] = float(np.mean([A[t, t] - fresh["til"][str(t)] for t in ts if t < n_train]))
    I = card["intelligence"]
    if h in ("psi_t", "cat_t", "cat_tc", "net", "rf") and "retrieval_on" in o:
        I["retrieval_on"] = o["retrieval_on"]
    if "novel" in o:
        key = {"rf": "rf", "rfw": "rfw", "psi_t": "psi", "net": "psi", "cat_t": "cat", "cat_tc": "cat", "cat_s": "cat"}[h]
        I["novel_probe"] = o["novel"].get(key)
    if "angles" in o and h in o["angles"]["summary"]:
        I["unseen_angle"] = o["angles"]["summary"][h]["unseen"]
        I["far_angle"] = o["angles"]["summary"][h]["far"]
    return card


def table(R):
    for kind in ("cifar", "mnist", "mnists"):
        seeds = sorted(o["seed"] for k, o in R.items() if k.startswith(f"{kind}_main"))
        if not seeds:
            continue
        print(f"\n== {kind}: final avg accuracy over trained tasks (retrieval-off), seeds {seeds} ==")
        fin = {h: [] for h in HEADS}
        extra = {h: {"acq": [], "forg": [], "acqTIL": [], "plast": [], "far": []} for h in HEADS}
        for s in seeds:
            o = R[f"{kind}_main_s{s}"]
            fr = R.get(f"{kind}_fresh_s{s}")
            for h in HEADS:
                c = head_card(o, h, fr)
                fin[h].append(c["retention"]["final_avg"])
                extra[h]["acq"].append(c["learning"]["acquisition"])
                extra[h]["forg"].append(c["retention"]["avg_forgetting"])
                extra[h]["acqTIL"].append(c["learning"].get("acquisition_TIL", np.nan))
                extra[h]["plast"].append(c["learning"].get("plasticity_TIL", c["learning"].get("plasticity", np.nan)))
                extra[h]["far"].append(c["intelligence"].get("far_angle", np.nan))
        print(f"{'head':<8} {'final':>15} {'acq':>7} {'forget':>7} {'acqTIL':>7} {'plast':>7} {'farRot':>7}  per-seed")
        for h in HEADS:
            v = np.array(fin[h])
            e = {k: np.nanmean(x) if np.isfinite(x).any() else np.nan for k, x in
                 ((k, np.array(x, float)) for k, x in extra[h].items())}
            print(f"{h:<8} {v.mean():7.4f}+-{v.std():6.4f} {e['acq']:7.3f} {e['forg']:7.3f} {e['acqTIL']:7.3f} "
                  f"{e['plast']:7.3f} {e['far']:7.3f}  {np.round(v, 4).tolist()}")
        for a, b in (("cat_t", "rfw"), ("cat_tc", "rfw"), ("cat_t", "rf"), ("rfw", "rf"), ("cat_t", "cat_s"),
                     ("net", "rfw")):
            d = np.array(fin[a]) - np.array(fin[b])
            print(f"  {a} - {b}: per-seed {np.round(d, 4).tolist()} mean {d.mean():+.4f} ({(d > 0).sum()}/{len(d)} > 0)")
        joints = [R[f"{kind}_joint_s{s}"] for s in seeds if f"{kind}_joint_s{s}" in R]
        if joints:
            for k in ("head_net", "head_ema", "cat_exact", "psi_exact"):
                v = [np.mean(j[k]) for j in joints]
                print(f"  JOINT {k}: {np.mean(v):.4f} +- {np.std(v):.4f}  {np.round(v, 4).tolist()}")
        ret = [R[f"{kind}_main_s{s}"]["retrieval_on"] for s in seeds]
        for sp in ("psi", "rf", "cat"):
            print(f"  retrieval-on {sp}: knn5 {np.mean([r[sp]['knn5'] for r in ret]):.4f}  "
                  f"ncm {np.mean([r[sp]['ncm'] for r in ret]):.4f}")
        if kind == "cifar":
            for sp in ("rf", "rfw", "psi", "cat"):
                nv = [R[f"cifar_main_s{s}"]["novel"][sp] for s in seeds]
                print(f"  novel {sp}: " + " ".join(f"{k} {np.mean([n[k] for n in nv]):.4f}" for k in nv[0]))
            nj = [j["novel"]["psi"] for j in joints if "novel" in j]
            if nj:
                print("  novel joint-psi: " + " ".join(f"{k} {np.mean([n[k] for n in nj]):.4f}" for k in nj[0]))
        else:
            for h in ("rf", "rfw", "cat_t", "psi_t", "net"):
                sm = [R[f"{kind}_main_s{s}"]["angles"]["summary"][h] for s in seeds]
                print(f"  rotations {h}: unseen {np.mean([x['unseen'] for x in sm]):.4f} far {np.mean([x['far'] for x in sm]):.4f}")
        orc = [R[f"{kind}_main_s{s}"]["oracle_archive"] for s in seeds if "oracle_archive" in R[f"{kind}_main_s{s}"]]
        if orc:
            print(f"  ORACLE (archive, final psi, n={len(orc)}): cat {np.mean([np.mean(o_['cat']) for o_ in orc]):.4f} "
                  f"psi {np.mean([np.mean(o_['psi']) for o_ in orc]):.4f}")
        wd = [R[f"width_{kind}_s{s}"] for s in seeds if f"width_{kind}_s{s}" in R]
        if wd:
            for D in wd[0]["widths"]:
                v = [w["widths"][D] for w in wd]
                print(f"  RF width {D}: final {np.mean([x['final_avg'] for x in v]):.4f} (n={len(v)}) "
                      f"bytes {v[0]['bytes'] / 1e6:.1f} MB" + (f" unseen {np.mean([x['unseen'] for x in v]):.4f} "
                                                              f"far {np.mean([x['far'] for x in v]):.4f}" if "far" in v[0] else ""))
        b = R[f"{kind}_main_s{seeds[0]}"]["bytes"]
        print("  bytes (MB): " + " ".join(f"{k} {v / 1e6:.1f}" for k, v in b.items()))
        tr = [x["fit_r2"] for s in seeds for x in R[f"{kind}_main_s{s}"]["transport"]]
        print(f"  transport fit R2: mean {np.mean(tr):.3f} min {np.min(tr):.3f}")


def record_all(R, decision_for):
    from dni.lab.record import record
    ids = {}
    for key, o in sorted(R.items()):
        if "_main_" not in key:
            continue
        fr = R.get(f"{o['kind']}_fresh_s{o['seed']}")
        for h in HEADS:
            c = head_card(o, h, fr)
            dec, reason = decision_for(o["kind"], h, c)
            rid = record(team="E", hypothesis="H-D7", name=f"E3 {o['kind']} {h} s{o['seed']}",
                         config={**o["cfg"], "kind": o["kind"], "head": h, "head_desc": NAMES[h]}, card=c,
                         decision=dec, reason=reason, split="validation", seeds=[o["seed"]], cpu_s=o.get("cpu_s"),
                         artifacts=[f"dni/teams/E/res_e3/{key}.json"])
            ids[f"{key}:{h}"] = rid
    for key, o in sorted(R.items()):
        if "_joint_" not in key:
            continue
        card = {"joint_head_ema_final_avg": float(np.mean(o["head_ema"])), "joint_head_net_final_avg":
                float(np.mean(o["head_net"])), "joint_cat_exact_final_avg": float(np.mean(o["cat_exact"])),
                "joint_psi_exact_final_avg": float(np.mean(o["psi_exact"])), "novel": o.get("novel")}
        rid = record(team="E", hypothesis="H-D7", name=f"E3 {o['kind']} joint reference s{o['seed']}",
                     config={**o["cfg"], "kind": o["kind"], "steps": o["steps"]}, card=card, decision="keep",
                     reason="joint reference at the E3 budget", split="validation", seeds=[o["seed"]],
                     cpu_s=o.get("cpu_s"), artifacts=[f"dni/teams/E/res_e3/{key}.json"])
        ids[key] = rid
    with open(os.path.join(HERE, "decisions", "run_ids_e3.jsonl"), "a") as f:
        f.write(json.dumps(ids) + "\n")
    print(len(ids), "records")


def decision_for(kind, h, c):
    """Decisions fixed by HYPOTHESIS_CARD_E3 (filled after the full table; see RESULTS_E3.md)."""
    fin = c["retention"]["final_avg"]
    if h in ("rf", "rfw"):
        return "keep", f"exact random-feature reference, final {fin:.4f}"
    if h in ("cat_s", "psi_t"):
        return "keep", f"diagnostic arm, final {fin:.4f}"
    if h == "net":
        return "keep", f"classic continual learner (ER+EMA, M=2000) head, final {fin:.4f}"
    verdict = DECISIONS.get((kind, h))
    return verdict if verdict else ("iterate", f"final {fin:.4f}")


DECISIONS: dict = {}


if __name__ == "__main__":
    R = load()
    if sys.argv[1] == "table":
        table(R)
    elif sys.argv[1] == "record":
        DECISIONS.update({tuple(k.split("|")): tuple(v) for k, v in json.load(open(sys.argv[2])).items()})
        record_all(R, decision_for)
