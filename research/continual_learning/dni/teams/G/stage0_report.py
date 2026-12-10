"""Stage-0 gate summary for PolicyDesk (DEMO_DESIGN.md §11): grades every reader prediction file present, computes
G1-G5 verdicts, the copy baselines on the same items, and writes results/stage0_summary.json (small; committed).

  taskset -c 103 python stage0_report.py [--record]      (--record appends one LOG.jsonl line per gate / arm)

Every number in STAGE0_REPORT.md is recomputable with this script from runs/w0/ (gitignored raw files).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from policydesk.checks import BM25, MiniLM, copy_predictions  # noqa: E402
from policydesk.gate import FAMS, N1, N2, N3, build, pick  # noqa: E402
from policydesk.testsets import grade  # noqa: E402

R = os.path.join(HERE, "runs", "w0")
RULES = ["pred", "pred_sum", "pmi"]
GATE_FAMS = N1 + N2 + N3


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def score_file(w, st, byid, path: str, rule: str) -> dict:
    preds = [json.loads(x) for x in open(path) if x.strip()]
    null = json.load(open(path + ".null.json")) if os.path.exists(path + ".null.json") else {}
    rows = {}
    for p in preds:
        it = byid[p["id"]]
        rows[p["id"]] = grade(w, it, pick(p, it, rule, null), st)["correct"]
    return rows


def summarise(rows: dict, byid: dict) -> dict:
    out = {}
    for fam in FAMS:
        ids = [i for i in rows if byid[i]["family"] == fam]
        if ids:
            k = sum(rows[i] for i in ids)
            out[fam] = {"n": len(ids), "acc": round(k / len(ids), 3), "ci95": wilson(k, len(ids))}
    for name, fams in (("N1", N1), ("N2uN3", N2 + N3)):
        ids = [i for i in rows if byid[i]["family"] in fams]
        if ids:
            k = sum(rows[i] for i in ids)
            out[name] = {"n": len(ids), "acc": round(k / len(ids), 3), "ci95": wilson(k, len(ids))}
    for lab, key in (("label-H", "N1_H"), ("label-F", "F_set")):
        if key == "N1_H":
            ids = [i for i in rows if byid[i]["family"] in N1 and lab in byid[i]["tags"]]
        else:
            ids = [i for i in rows if byid[i]["family"] == "F"]
        if ids:
            k = sum(rows[i] for i in ids)
            out[key] = {"n": len(ids), "acc": round(k / len(ids), 3), "ci95": wilson(k, len(ids))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    w, st, tests = build(0)
    byid = {it["id"]: it for it in tests}
    res = {"world": 0, "arms": {}}
    files = sorted(f for f in os.listdir(R) if f.startswith("preds_") and f.endswith(".jsonl"))
    for f in files:
        arm, model = f[len("preds_"):-len(".jsonl")].split("_", 1)
        res["arms"][f"{arm}|{model}"] = {}
        for rule in RULES:
            rows = score_file(w, st, byid, os.path.join(R, f), rule)
            res["arms"][f"{arm}|{model}"][rule] = summarise(rows, byid)
            res["arms"][f"{arm}|{model}"]["ids"] = sorted(rows)
        cpu = [json.loads(x)["cpu_s"] for x in open(os.path.join(R, f)) if x.strip()]
        res["arms"][f"{arm}|{model}"]["cpu_s_per_item"] = round(float(np.mean(cpu)), 2)
    # ---------------------------------------------------------------- G1 / G2 verdicts per model and rule
    gates = {"G1": {}, "G2": {}, "G3": {}}
    for key, d in res["arms"].items():
        arm, model = key.split("|")
        for rule in RULES:
            s = d[rule]
            if arm == "oracle":
                fams = {f: s[f]["acc"] for f in GATE_FAMS if f in s}
                gates["G1"][f"{model}|{rule}"] = {
                    "pass_every_family_ge_0.6": all(v >= 0.6 for v in fams.values()),
                    "families_ge_0.6": sorted(f for f, v in fams.items() if v >= 0.6),
                    "pooled_N2uN3": s.get("N2uN3", {}).get("acc"), "stop_rule_pooled_lt_0.4":
                        (s.get("N2uN3", {}).get("acc") or 0) < 0.4, "per_family": fams}
            if arm == "blind":
                gates["G2"][f"{model}|{rule}"] = {"N1_H": s.get("N1_H"), "F": s.get("F_set"),
                                                  "pass": (s.get("N1_H", {}).get("acc", 1) <= 0.3 and
                                                           s.get("F_set", {}).get("acc", 0) >= 0.7)}
    # ---------------------------------------------------------------- G3: copy baselines on the blind-evaluated ids
    docs = [e["prompt"] for e in st]
    bm = BM25(docs)

    def nn_bm(q, subset=None):
        if subset is None:
            return bm.top(q)
        sub = BM25([docs[i] for i in subset])
        return subset[sub.top(q)]
    ml = MiniLM()
    E = ml.embed(docs)

    def nn_ml(q, subset=None):
        s = E @ ml.embed([q])[0]
        if subset is not None:
            mask = ml.torch.full_like(s, -1e9)
            mask[subset] = 0
            s = s + mask
        return int(s.argmax())
    copies = {"bm25": copy_predictions(w, st, tests, nn_bm), "minilm": copy_predictions(w, st, tests, nn_ml)}
    res["copy"] = {}
    for key, d in res["arms"].items():
        arm, model = key.split("|")
        if arm != "blind":
            continue
        ids = d["ids"]
        for cname, cp in copies.items():
            rows = {i: grade(w, byid[i], cp[i], st)["correct"] for i in ids}
            res["copy"][f"{cname}|on_{model}_blind_ids"] = summarise(rows, byid)
        x3l = {i: grade(w, byid[i], str(byid[i]["x3_L"]), st)["correct"] for i in ids if byid[i]["family"] == "X3"}
        res["copy"][f"x3_lower_bound_strategy|on_{model}_blind_ids"] = round(sum(x3l.values()) / max(1, len(x3l)), 3)
        for rule in RULES:
            b = d[rule]["N2uN3"]["acc"]
            gates["G3"][f"{model}|{rule}"] = {
                "blind_N2uN3": b,
                "nn_copy_bm25_N2uN3": res["copy"][f"bm25|on_{model}_blind_ids"]["N2uN3"]["acc"],
                "nn_copy_minilm_N2uN3": res["copy"][f"minilm|on_{model}_blind_ids"]["N2uN3"]["acc"],
                "exact_cache_N2uN3": b,      # 0 cache hits (novelty report) -> exact cache = blind
                "pass": max(res["copy"][f"bm25|on_{model}_blind_ids"]["N2uN3"]["acc"],
                            res["copy"][f"minilm|on_{model}_blind_ids"]["N2uN3"]["acc"]) <= b + 0.05}
    nov = json.load(open(os.path.join(R, "novelty_report.json")))
    aud = [json.load(open(os.path.join(R, f"env_run{i}", "audit_report.json"))) for i in (1, 2)]
    gates["G4"] = {"novelty_pass": nov["pass"], "spec_exception": nov.get("spec_exception"),
                   "byte_audit_pass": all(x["pass"] for x in aud), "messages_audited": aud[0]["messages"],
                   "x3_trivial_lower_bound_strategy": nov["x3_trivial_lower_bound_strategy"]}
    det = os.path.join(R, "determinism.json")
    gates["G5"] = json.load(open(det)) if os.path.exists(det) else {"status": "not run"}
    gates["G5"]["env_audit_logs_identical"] = aud[0]["stream"]["audit_sha256"] == aud[1]["stream"]["audit_sha256"]
    res["gates"] = gates
    for d in res["arms"].values():
        d.pop("ids", None)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "stage0_summary.json"), "w"), indent=1)
    print(json.dumps(gates, indent=1))
    if a.record:
        do_record(res)


def do_record(res: dict) -> None:
    from dni.lab.record import record
    from dni.lab.scorecard import scorecard
    ids = {}
    for key, d in res["arms"].items():
        arm, model = key.split("|")
        s = d["pred"]
        fams = [f for f in GATE_FAMS + ["F"] if f in s]
        A = np.array([[s[f]["acc"] for f in fams]])
        held = [i for i, f in enumerate(fams) if f in N2 + N3]
        card = scorecard(A, [-1] * len(fams), heldout=held, total_params=None)
        card["families"] = {f: s[f] for f in fams}
        card["other_rules"] = {r: {f: d[r][f]["acc"] for f in fams} for r in ("pred_sum", "pmi")}
        hyp = "H-J1,H-J2"
        if arm == "oracle":
            g = res["gates"]["G1"][f"{model}|pred"]
            ok = any(res["gates"]["G1"][f"{model}|{r}"]["pass_every_family_ge_0.6"] for r in RULES)
            dec = "keep" if ok else "discard"
            reason = (f"G1 A* {'PASS' if ok else 'FAIL'}: families >= 0.6 (mean rule) {g['families_ge_0.6']}, pooled "
                      f"N2uN3 {g['pooled_N2uN3']}; best other rule pooled "
                      f"{max(res['gates']['G1'][f'{model}|{r}']['pooled_N2uN3'] for r in RULES)}")
        else:
            g = res["gates"]["G2"][f"{model}|pred"]
            ok = any(res["gates"]["G2"][f"{model}|{r}"]["pass"] for r in RULES)
            dec = "keep" if ok else "iterate"
            reason = f"G2 A0 {'PASS' if ok else 'FAIL'}: N1-H {g['N1_H']['acc']}, F {g['F']['acc']} (mean rule)"
        ids[key] = record(team="G", hypothesis=hyp, name=f"PolicyDesk Stage0 {arm} {model} (world 0, {s['TA']['n']} items per family)",
                          config={"arm": arm, "model": model, "world": 0, "items_per_family": s["TA"]["n"],
                                  "decoder": "shared syntax-only; rules mean / sum / pmi",
                                  "cpu_s_per_item": d["cpu_s_per_item"]},
                          card=card, decision=dec, reason=reason, split="dev", seeds=[0],
                          artifacts=["dni/teams/G/results/stage0_summary.json", "dni/teams/G/STAGE0_REPORT.md"])
    g3, g4, g5 = res["gates"]["G3"], res["gates"]["G4"], res["gates"]["G5"]
    ids["G3"] = record(team="G", hypothesis="H-J1,H-J2", name="PolicyDesk Stage0 G3 copy baselines (world 0)",
                       config={"world": 0, "copy": "NN-copy BM25 / MiniLM, all stream cases assumed solved"},
                       card={"G3": g3, "copy": res["copy"]}, decision="iterate",
                       reason="G3 " + ("PASS" if all(v["pass"] for v in g3.values()) else "FAIL") +
                              ": NN-copy far above blind+5 on N2uN3 (forms decompose into single cases; X3 "
                              "lower-bound strategy always approved)", split="dev", seeds=[0],
                       artifacts=["dni/teams/G/results/stage0_summary.json"])
    ids["G4G5"] = record(team="G", hypothesis="H-J1,H-J2", name="PolicyDesk Stage0 G4 novelty/audit + G5 determinism",
                         config={"world": 0}, card={"G4": g4, "G5": g5},
                         decision="keep" if g4["novelty_pass"] and g4["byte_audit_pass"] else "iterate",
                         reason=f"G4 novelty {g4['novelty_pass']} (C2 answer-1 exception documented), byte audit "
                                f"{g4['byte_audit_pass']} over {g4['messages_audited']} messages; G5 "
                                f"{g5.get('reader_predictions_identical', 'n/a')} reader, env logs "
                                f"{g5.get('env_audit_logs_identical')}", split="dev", seeds=[0],
                         artifacts=["dni/teams/G/results/stage0_summary.json"])
    json.dump(ids, open(os.path.join(HERE, "results", "stage0_run_ids.json"), "w"), indent=1)
    print(json.dumps(ids, indent=1))


if __name__ == "__main__":
    main()
