"""Why does a gate fail? Diagnostics on reader predictions (world 0): predicted-action distribution per rule, X1
answers vs the true threshold / the stale manual value, C2 index distribution, single-case accuracy split by whether
the gold action is `approve`, and A* vs A0 agreement. Writes results/stage0_diagnostics.json."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policydesk.gate import build, pick  # noqa: E402
from policydesk.testsets import parse_int  # noqa: E402

R = os.path.join(HERE, "runs", "w0")


def main() -> None:
    w, st, tests = build(0)
    byid = {it["id"]: it for it in tests}
    out = {}
    files = sorted(f for f in os.listdir(R) if f.startswith("preds_") and f.endswith(".jsonl"))
    for f in files:
        key = f[len("preds_"):-len(".jsonl")]
        P = [json.loads(x) for x in open(os.path.join(R, f)) if x.strip()]
        null = json.load(open(os.path.join(R, f) + ".null.json"))
        d = {}
        for rule in ("pred", "pred_sum", "pmi"):
            single = [(byid[p["id"]], pick(p, byid[p["id"]], rule, null)) for p in P
                      if byid[p["id"]]["answer_type"] == "action"]
            d[rule] = {"action_distribution": Counter(a for _, a in single).most_common(5),
                       "acc_gold_approve": _acc([(it, a) for it, a in single if it["gold"] == "approve"]),
                       "acc_gold_not_approve": _acc([(it, a) for it, a in single if it["gold"] != "approve"]),
                       "share_gold_approve": round(sum(it["gold"] == "approve" for it, _ in single) /
                                                   max(1, len(single)), 3),
                       "c2_index_distribution": Counter(pick(p, byid[p["id"]], rule, null) for p in P
                                                        if byid[p["id"]]["family"] == "C2").most_common()}
        x1 = []
        for p in P:
            it = byid[p["id"]]
            if it["family"] != "X1":
                continue
            v = parse_int(p["pred"])
            stale = {"H1": w.M["theta1p"], "H5": w.M["theta5p"], "H8": w.M["cap8p"]}[it["x1_rule"]]
            x1.append("true" if v == it["x1_true"] else "stale_manual" if v == stale else
                      "other_policy_number" if v in _policy_numbers(w) else "other")
        d["x1_answer_source"] = Counter(x1).most_common()
        out[key] = d
    for model in ("SmolLM2-360M", "Qwen3-0.6B"):
        fo, fb = os.path.join(R, f"preds_oracle_{model}.jsonl"), os.path.join(R, f"preds_blind_{model}.jsonl")
        if os.path.exists(fo) and os.path.exists(fb):
            o = {json.loads(x)["id"]: json.loads(x).get("pred_sum") for x in open(fo)}
            b = {json.loads(x)["id"]: json.loads(x).get("pred_sum") for x in open(fb)}
            common = [i for i in o if i in b and byid[i]["answer_type"] == "action"]
            out[f"agreement_oracle_vs_blind_sum_rule|{model}"] = round(
                sum(o[i] == b[i] for i in common) / max(1, len(common)), 3)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "stage0_diagnostics.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


def _acc(pairs):
    return round(sum(a == it["gold"] for it, a in pairs) / len(pairs), 3) if pairs else None


def _policy_numbers(w):
    P, M = w.P, w.M
    return {P["theta1"], P["theta5"], P["cap8"], P["theta6"], M["theta1p"], M["theta5p"], M["cap8p"]}


if __name__ == "__main__":
    main()
