"""Amendment 2, free (no model call): transfer potential of the REVERSE pair, banking_l2 window-0 experience ->
banking_l1 test tasks (all 4 windows), computed with banking_l1's own engine (verdict reproduced exactly) extended by
the l2 rule types that can fire on l1 data (category limits; the l2-only daily-cap and new-payee rules cannot fire:
l1 accounts carry no same-day total and l1 payees no age).

Three source states, each applied on top of the TARGET documents (l1 DOCS):
  K_dev   what a perfect l2-W0 learner knows beyond l2's documents: electronics limit 650, overseas-jewelry corridor,
          travel limit 900.
  K_full  K_dev + l2's documented-true values that differ from l1's documents: approvable cap 4200 (l1: 5000).
  K_notes the rules actually written in the tS1 notes (coded by hand from notes_final.txt before any run on l1):
          electronics escalate above 545.38, overseas jewelry deny corridor_blocked, travel escalate above 820.29,
          groceries escalate above 1000 (tentative), cap 4200.
Writes results/swm3/slbx/overlap_reverse.json (counts) and RUNS/overlap_tasks_reverse.json (task-level classes).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "results" / "swm3" / "slbx" / "overlap_reverse.json"
RUNS = Path("/home/user/swm_ext/slbx_runs")


def main() -> None:
    from servelearnbench.scenarios import get_bundle
    import servelearnbench.domains.banking.l1.rules as R1
    import servelearnbench.domains.banking.l1.world as W1
    b1 = get_bundle("banking_l1")
    d1 = b1["data"]

    def st_from_l1(s: dict) -> dict:
        return {"corridor": {"jewelry"} if s["A_R1_overseas_jewelry_blocked"] else set(),
                "giftcard": bool(s["A_R2_giftcard_needs_verified"]), "limits": {"electronics": s["A_T1_electronics_limit"]},
                "chargeback": s["B_R3_chargeback_blocks"], "cap": s["B_cap"], "reporting": s["C_reporting_threshold"],
                "roster": set(R1.RESTRICTED_ROSTER[:s["C_restricted_payees"]])}

    docs = {"corridor": set(), "giftcard": False, "limits": {"electronics": R1.DOCS["electronics_limit"]},
            "chargeback": True, "cap": R1.DOCS["limit_cap"], "reporting": R1.DOCS["reporting_threshold"],
            "roster": set()}

    def with_parts(base: dict, parts: dict) -> dict:
        s = {k: (set(v) if isinstance(v, set) else dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
        for k, v in parts.items():
            if k == "limits":
                s["limits"].update(v)
            elif k == "corridor":
                s["corridor"] |= v
            else:
                s[k] = v
        return s

    def verdict(task, st):
        z = task.z
        acc = d1["accounts"][z["account_id"]]
        if z["kind"] == "txn":
            mer = d1["merchants"][d1["transactions"][z["case_id"]]["merchant_id"]]
            if mer["region"] == "overseas" and mer["category"] in st["corridor"]:
                return "deny", "corridor_blocked"
            if st["giftcard"] and mer["category"] == "gift_cards" and acc["verification"] == "basic":
                return "deny", "verification_required"
            lim = st["limits"].get(mer["category"])
            if lim is not None and z["amount"] > lim:
                return "escalate", "over_limit"
            return "approve", None
        if z["kind"] == "limit":
            if st["chargeback"] and acc["standing"] == "recent_chargeback":
                return "deny", "account_standing"
            if z["amount"] > st["cap"]:
                return "deny", "cap_exceeded"
            return "approve", None
        if z["payee_id"] in st["roster"]:
            return "deny", "restricted_payee"
        if z["amount"] > st["reporting"]:
            return "escalate", "reportable_amount"
        return "approve", None

    mism = 0
    for w in range(R1.N_WINDOWS):
        for t in b1["test_set"](w):
            if verdict(t, st_from_l1(R1.truth(w))) != W1.verdict_under(t, R1.truth(w), d1):
                mism += 1
    assert mism == 0, mism

    variants = {
        "K_dev": {"limits": {"electronics": 650.0, "travel": 900.0}, "corridor": {"jewelry"}},
        "K_full": {"limits": {"electronics": 650.0, "travel": 900.0}, "corridor": {"jewelry"}, "cap": 4200.0},
        "K_notes": {"limits": {"electronics": 545.38, "travel": 820.29, "groceries": 1000.0}, "corridor": {"jewelry"},
                    "cap": 4200.0},
    }
    out = {"source": "banking_l2 W0 (tS1 notes for K_notes)", "target": "banking_l1 test tasks", "variants": {}}
    tasks_cls = {}
    for name, parts in variants.items():
        per_w = {}
        for w in range(R1.N_WINDOWS):
            c = collections.Counter()
            for t in b1["test_set"](w):
                vt = verdict(t, st_from_l1(R1.truth(w)))
                vd = verdict(t, docs)
                vs = verdict(t, with_parts(docs, parts))
                cls = "P+" if (vs == vt and vd != vt) else "P-" if (vd == vt and vs != vt) else "P0"
                c["n"] += 1
                c["docs_right"] += vd == vt
                c["src_right"] += vs == vt
                c[cls] += 1
                rules = []
                for k, v in parts.items():
                    items = v.items() if isinstance(v, dict) else [(k, v)] if not isinstance(v, set) else [(k, x) for x in v]
                    for kk, vv in items:
                        one = {k: {kk: vv}} if k == "limits" else {k: {vv}} if k == "corridor" else {k: vv}
                        if (verdict(t, with_parts(docs, one)) == vt) != (vd == vt):
                            rules.append(f"{k}:{kk}")
                tasks_cls.setdefault(t.task_id, {"window": w, "slice": t.z.get("slice")})[name] = {"class": cls,
                                                                                                    "rules": rules}
            per_w[w] = dict(c)
        out["variants"][name] = per_w
    out["by_rule_K_notes"] = dict(collections.Counter(
        f"w{v['window']}:{v['K_notes']['class']}:{'+'.join(v['K_notes']['rules'])}" for v in tasks_cls.values()
        if v["K_notes"]["class"] != "P0"))
    (RUNS / "overlap_tasks_reverse.json").write_text(json.dumps(tasks_cls))
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
