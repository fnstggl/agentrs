"""XA stage 6 on live attempt 6's repetition loop (decisions 30-53): does the consequence head's p(new) or LA's Q
distinguish a repeated action (same operation + arguments already executed in the objective) from the alternatives
offered, and does the selection follow? Recorded fields only (decisions.jsonl, read-only).

    python xa_a6_loop.py OUT.json
"""
import json
import sys

import numpy as np

A6 = "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T171241Z/decisions.jsonl"


def key(a):
    return a["operation"] + "|" + json.dumps(a.get("arguments") or {}, sort_keys=True)


def auc(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.array(pos)[:, None], np.array(neg)[None]
    return float(((p > n) + 0.5 * (p == n)).mean())


def main(out):
    rows = [json.loads(l)["data"]["decision"] for l in open(A6) if json.loads(l).get("data", {}).get("decision")]
    seen, res = {}, []
    for i, d in enumerate(rows):
        s = seen.setdefault(d["objective_id"], set())
        la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la") or {}
        cands = d["candidates"]
        rep = [key(c["action"]) in s for c in cands]
        pn = [float((c.get("extras") or {}).get("cq_p_new", np.nan)) for c in cands]
        q = la.get("Q") or [np.nan] * len(cands)
        qr = la.get("Q_raw") or [np.nan] * len(cands)
        pi0 = la.get("pi0") or [np.nan] * len(cands)
        pr = d.get("probabilities") or [np.nan] * len(cands)
        ch = d["chosen_index"]
        res.append({"i": i, "chosen_op": cands[ch]["action"]["operation"], "chosen_repeat": bool(rep[ch]),
                    "n_cands": len(cands), "n_repeat": int(sum(rep)),
                    "p_new_repeat": [p for p, r in zip(pn, rep) if r], "p_new_other": [p for p, r in zip(pn, rep) if not r],
                    "Q_repeat": [x for x, r in zip(q, rep) if r], "Q_other": [x for x, r in zip(q, rep) if not r],
                    "Qraw_repeat": [x for x, r in zip(qr, rep) if r], "Qraw_other": [x for x, r in zip(qr, rep) if not r],
                    "pi0_mass_repeat": float(sum(p for p, r in zip(pi0, rep) if r)),
                    "pi_mass_repeat": float(sum(p for p, r in zip(pr, rep) if r)),
                    "kl": la.get("kl"), "kl_budget": la.get("kl_budget"),
                    "relevance": la.get("relevance"), "validated": la.get("validated")})
        s.add(key(cands[ch]["action"]))
    loop = [r for r in res if 30 <= r["i"] <= 53]

    def pooled(rs, a, b):
        pos = [x for r in rs for x in r[a] if x == x]
        neg = [x for r in rs for x in r[b] if x == x]
        return {"auc_other_gt_repeat": auc(neg, pos), "mean_repeat": float(np.mean(pos)) if pos else None,
                "mean_other": float(np.mean(neg)) if neg else None, "n_repeat": len(pos), "n_other": len(neg)}
    summ = {}
    for tag, rs in (("loop_30_53", loop), ("all", res)):
        summ[tag] = {"decisions": len(rs), "chosen_repeat": float(np.mean([r["chosen_repeat"] for r in rs])),
                     "p_new": pooled(rs, "p_new_repeat", "p_new_other"),
                     "Q": pooled(rs, "Q_repeat", "Q_other"), "Q_raw": pooled(rs, "Qraw_repeat", "Qraw_other"),
                     "pi0_mass_on_repeats": float(np.mean([r["pi0_mass_repeat"] for r in rs])),
                     "pi_mass_on_repeats": float(np.mean([r["pi_mass_repeat"] for r in rs])),
                     "kl_used_mean": float(np.mean([r["kl"] or 0 for r in rs])),
                     "kl_budget_mean": float(np.mean([r["kl_budget"] or 0 for r in rs])),
                     "chosen_ops": {o: sum(1 for r in rs if r["chosen_op"] == o) for o in {r["chosen_op"] for r in rs}}}
    json.dump({"summary": summ, "per_decision": res}, open(out, "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
