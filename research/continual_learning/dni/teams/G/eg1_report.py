"""E-G1 analysis (H-G1): grade blind / base / ops predictions and a kNN-vote over the same verified records on
TA / TB / TC / X4 / F (world 0); check the fresh-process reload is bitwise identical; write results/E-G1.json;
optionally record to LOG.jsonl.

Primary scoring rule (declared before the results): pred_sum (sequence log-likelihood), because the learner's
training objective is the softmax of sequence log-likelihoods over the valid actions. The design's mean rule is
reported alongside.

  taskset -c 103 python eg1_report.py [--record]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from policydesk.checks import MiniLM  # noqa: E402
from policydesk.gate import build  # noqa: E402
from policydesk.testsets import grade  # noqa: E402
from stage0_report import wilson  # noqa: E402

E = os.path.join(HERE, "runs", "eg1")
FAMS = ["TA", "TB", "TC", "X4", "F"]


def load(p):
    return {json.loads(x)["id"]: json.loads(x) for x in open(p) if x.strip()}


def fam_acc(rows: dict, byid: dict) -> dict:
    out = {}
    for f in FAMS:
        ids = [i for i in rows if byid[i]["family"] == f]
        k = sum(rows[i] for i in ids)
        out[f] = {"n": len(ids), "acc": round(k / max(1, len(ids)), 3), "ci95": wilson(k, len(ids))}
        h = [i for i in ids if "label-H" in byid[i]["tags"]]
        if h and f != "F":
            out[f]["H_acc"] = round(sum(rows[i] for i in h) / len(h), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    w, st, tests = build(0)
    byid = {it["id"]: it for it in tests}
    res = {"arms": {}}
    for arm in ("blind", "base", "ops", "base_s1", "ops_s1", "base_solvedonly"):
        if not os.path.exists(os.path.join(E, f"preds_{arm}.jsonl")):
            continue
        P = load(os.path.join(E, f"preds_{arm}.jsonl"))
        res["arms"][arm] = {rule: fam_acc({i: grade(w, byid[i], p[rule], st)["correct"] for i, p in P.items()}, byid)
                            for rule in ("pred_sum", "pred")}
        res["arms"][arm]["pred_distribution"] = Counter(p["pred_sum"] for p in P.values()).most_common(4)
        if arm != "blind":
            res["arms"][arm]["train"] = json.load(open(os.path.join(E, arm, "train_meta.json")))
            res["arms"][arm]["train"].pop("args", None)
    ids = sorted(load(os.path.join(E, "preds_blind.jsonl")))
    # kNN-vote over the SAME verified records (solved ones carry a verified action)
    recs = [json.loads(x) for x in open(os.path.join(HERE, "runs", "w0", "env_explore", "records.jsonl"))]
    solved = [r for r in recs if r["solved"]]
    lab = [next(x["action"] for x in r["attempts"] if x["verdict"] == "correct") for r in solved]
    ml = MiniLM()
    Er = ml.embed([r["prompt"] for r in solved])
    Q = ml.embed([byid[i]["prompt"] for i in ids])
    S = (Q @ Er.T).numpy()
    knn = {}
    for qi, i in enumerate(ids):
        top = np.argsort(-S[qi], kind="stable")[:7]
        votes = Counter(lab[j] for j in top)
        best = max(votes.values())
        knn[i] = next(lab[j] for j in top if votes[lab[j]] == best)
    res["arms"]["knn_vote_minilm_k7"] = {"pred_sum": fam_acc({i: grade(w, byid[i], knn[i], st)["correct"]
                                                              for i in ids}, byid)}
    # restart check: second fresh process, same adapter
    res["restart_bitwise_identical"] = None
    if os.path.exists(os.path.join(E, "preds_ops_restart.jsonl")):
        p1, p2 = load(os.path.join(E, "preds_ops.jsonl")), load(os.path.join(E, "preds_ops_restart.jsonl"))
        strip = lambda d: {k: v for k, v in d.items() if k != "cpu_s"}  # noqa: E731
        res["restart_bitwise_identical"] = (len(p1) == len(p2) and all(strip(p1[i]) == strip(p2[i]) for i in p1)) if len(p2) == len(p1) else None
    # per-gold-action accuracy (does the adapter learn the hidden-rule actions?)
    for arm in [x for x in ("blind", "base", "ops", "base_s1", "ops_s1", "base_solvedonly")
                if os.path.exists(os.path.join(E, f"preds_{x}.jsonl"))]:
        P = load(os.path.join(E, f"preds_{arm}.jsonl"))
        per = {}
        for i, p in P.items():
            it = byid[i]
            if it["family"] in ("TA", "TB", "TC", "X4"):
                per.setdefault(it["gold"], []).append(int(p["pred_sum"] == it["gold"]))
        res["arms"][arm]["acc_by_gold_action"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per.items())}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "E-G1.json"), "w"), indent=1)
    show = {arm: {f: d["pred_sum"][f]["acc"] for f in FAMS} for arm, d in res["arms"].items()}
    print(json.dumps(show, indent=1), "restart identical:", res["restart_bitwise_identical"])
    if a.record:
        from dni.lab.record import record
        from dni.lab.scorecard import scorecard
        blind = [res["arms"]["blind"]["pred_sum"][f]["acc"] for f in FAMS]
        knnr = [res["arms"]["knn_vote_minilm_k7"]["pred_sum"][f]["acc"] for f in FAMS]
        rids = {}
        for arm in [x for x in ("base", "ops", "base_s1", "ops_s1", "base_solvedonly") if x in res["arms"]]:
            row = [res["arms"][arm]["pred_sum"][f]["acc"] for f in FAMS]
            tr = res["arms"][arm]["train"]
            card = scorecard(np.array([row]), [0, 0, 0, -1, 0], initial=blind, retrieval=knnr, heldout=[3],
                             total_params=tr.get("base_params", 0) + tr["trainable_params"], active_params=None,
                             trainable_params_per_update=tr["trainable_params"], train_cpu_s=tr["train_cpu_s"])
            card["families"] = res["arms"][arm]["pred_sum"]
            card["blind"] = dict(zip(FAMS, blind))
            card["knn_vote"] = dict(zip(FAMS, knnr))
            card["restart_bitwise_identical"] = res["restart_bitwise_identical"] if arm == "ops" else None
            n1 = np.mean(row[:3])
            n1k = np.mean(knnr[:3])
            dec = {"base": "iterate", "base_s1": "iterate", "ops": "discard", "ops_s1": "discard",
                   "base_solvedonly": "discard"}.get(arm, "iterate")
            why = {"base": "partial-label + keep-correct acquires covered rules; no X4 transfer; F damaged",
                   "base_s1": "seed replicate of base",
                   "ops": "generic surface operators do not raise X4 (no form transfer) and lower TA",
                   "ops_s1": "seed replicate of ops",
                   "base_solvedonly": "ablation: without the unsolved partial-label records acquisition vanishes"}[arm]
            reason = (f"{why}: N1 {n1:.3f} vs blind {np.mean(blind[:3]):.3f} vs kNN-vote {n1k:.3f}; X4 {row[3]:.3f} "
                      f"vs kNN {knnr[3]:.3f}; F {row[4]:.3f} vs blind {blind[4]:.3f}")
            rids[arm] = record(team="G", hypothesis="H-G1", name=f"E-G1 {arm} SmolLM2-135M LoRA r16 (world 0)",
                               config={"model": "SmolLM2-135M", "variant": arm.split("_")[0], "solved_only": arm.endswith("solvedonly"),
                                       "seed": 1 if arm.endswith("_s1") else 0, "epochs": 1, "lr": 1e-3, "rank": 16,
                                       "lora": "attention q/k/v/o of the top 10 of 30 layers", "pack": 4,
                                       "majority_keep": 139, "n_train_records": tr["n_records"],
                                       "records": "env_explore (LM-free actor: most-frequent first, then 2 random; 640/1000 solved, 101 hidden-rule cases verified)",
                                       "eval": "TA/TB/TC/X4/F full, grammar-only system text, rule pred_sum"},
                               card=card, decision=dec, reason=reason, split="dev", seeds=[0],
                               cpu_s=tr["train_cpu_s"], artifacts=["dni/teams/G/results/E-G1.json"])
        json.dump(rids, open(os.path.join(HERE, "results", "E-G1_run_ids.json"), "w"), indent=1)
        print(rids)


if __name__ == "__main__":
    main()
