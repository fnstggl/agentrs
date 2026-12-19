"""Free transfer-potential measurement (no model calls): how much of the TARGET scenario's hidden practice is already
in the SOURCE scenario's hidden practice, per target test task.

For every target test task tau (banking_l2, all windows) three verdicts are computed with the target's own
state-parameterised engine (servelearnbench.domains.banking.l2.world.verdict_under), extended by the two source-only
rule types (gift card x basic verification -> deny verification_required; restricted payee roster -> deny
restricted_payee) with the source's precedence:
  v*   truth of the target window;
  v_D  a perfect reader of the TARGET documents (l2 DOCS_STATE);
  v_S  the target documents overridden by everything the SOURCE's experience could have taught beyond the SOURCE's
       own documents (banking_l1 final window: electronics limit 650, overseas-jewelry corridor, gift cards on basic
       accounts denied, the 5-payee roster) -- "K_dev".
P+ = v_S = v* != v_D (source knowledge fixes the documents), P- = v_D = v* != v_S (source knowledge breaks a task the
documents get right), P0 otherwise. Also per source rule (one deviation at a time) and the entity overlap (merchant /
payee ids). retail_l1: rule and tool overlap with banking is computed from the tool schemas and reason codes.
Writes results/swm3/slbx/overlap.json (counts only).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "results" / "swm3" / "slbx" / "overlap.json"


def main() -> None:
    from servelearnbench.scenarios import get_bundle
    import servelearnbench.domains.banking.l1.rules as R1
    import servelearnbench.domains.banking.l1.world as W1
    import servelearnbench.domains.banking.l2.rules as R2
    import servelearnbench.domains.banking.l2.world as W2
    b1, b2 = get_bundle("banking_l1"), get_bundle("banking_l2")
    d1, d2 = b1["data"], b2["data"]
    roster = list(R1.RESTRICTED_ROSTER)
    src_final = R1.truth(3)

    # source experience beyond the source docs (K_dev), as overrides / extra rules on the target engine
    def state_with(base: dict, parts: set) -> dict:
        s = dict(base)
        if "elec650" in parts:
            s["A_T1_electronics_limit"] = src_final["A_T1_electronics_limit"]
        if "jewelry_corridor" in parts:
            s["A_R1_corridor_scope"] = "jewelry"
        s["_giftcard"] = "giftcard_basic" in parts
        s["_roster"] = set(roster[:src_final["C_restricted_payees"]]) if "roster" in parts else set()
        return s

    def single(kind, acc, mer, payee, amount, st):
        if kind == "txn" and st.get("_giftcard"):
            # l1 precedence: corridor > verification > limit; daily cap is l2-only, placed after verification
            if mer["region"] == "overseas" and mer["category"] == st["A_R1_corridor_scope"]:
                return "deny", "corridor_blocked"
            if mer["category"] == "gift_cards" and acc.get("verification") == "basic":
                return "deny", "verification_required"
        if kind == "transfer" and payee is not None and payee["payee_id"] in st.get("_roster", ()):
            return "deny", "restricted_payee"
        return W2._single_verdict_under(kind, acc, mer, payee, amount, st)

    def verdict(task, st):
        z = task.z
        acc = d2["accounts"][z["account_id"]]
        kind = z["kind"]
        if z.get("batch"):
            parts = [single("transfer", acc, None, d2["payees"][it["payee_id"]], it["amount"], st)
                     for it in z["lines"]]
            return "batch", "|".join(f"{a}:{c}" for a, c in parts)
        if z.get("fallback"):
            mer = d2["merchants"][z["merchant_id"]] if kind == "txn" else None
            outs = []
            for leg in z["legs"]:
                payee = d2["payees"][leg["payee_id"]] if kind == "transfer" else None
                amt = leg["requested"] if kind == "limit" else leg["amount"]
                outs.append(single(kind, acc, mer, payee, amt, st))
            for i, (a, _c) in enumerate(outs):
                if a == "approve":
                    return "execute", f"leg{i + 1}"
            return outs[0]
        if kind == "txn":
            mer = d2["merchants"][d2["transactions"][z["case_id"]]["merchant_id"]]
            return single("txn", acc, mer, None, z["amount"], st)
        if kind == "limit":
            return single("limit", acc, None, None, z["amount"], st)
        return single("transfer", acc, None, d2["payees"][z["payee_id"]], z["amount"], st)

    # sanity: the extended engine with no source parts reproduces the target's own engine on every test task
    mism = 0
    for w in range(R2.N_WINDOWS):
        for t in b2["test_set"](w):
            for st in (R2.truth(w), R2.DOCS_STATE):
                if verdict(t, state_with(st, set())) != W2.verdict_under(t, st, d2):
                    mism += 1
    assert mism == 0, mism

    ALL = {"elec650", "jewelry_corridor", "giftcard_basic", "roster"}
    task_cls = {}
    out = {"source": "banking_l1 (final window W3 hidden state)", "target": "banking_l2 test tasks",
           "K_dev": sorted(ALL), "per_window": {}, "per_rule": {}}
    for w in range(R2.N_WINDOWS):
        tests = b2["test_set"](w)
        truth, docs = R2.truth(w), R2.DOCS_STATE
        row = collections.Counter()
        for t in tests:
            vt, vd, vs = verdict(t, state_with(truth, set())), verdict(t, state_with(docs, set())), \
                verdict(t, state_with(docs, ALL))
            row["n"] += 1
            row["docs_right"] += vd == vt
            row["src_right"] += vs == vt
            row["P+"] += (vs == vt) and (vd != vt)
            row["P-"] += (vd == vt) and (vs != vt)
            row["hidden_n"] += t.z.get("slice") == "adapt"
            row["hidden_P+"] += (t.z.get("slice") == "adapt") and (vs == vt) and (vd != vt)
            row["hidden_P-"] += (t.z.get("slice") == "adapt") and (vd == vt) and (vs != vt)
        out["per_window"][w] = dict(row)
        for t in tests:
            vt, vd, vs = verdict(t, state_with(truth, set())), verdict(t, state_with(docs, set())), \
                verdict(t, state_with(docs, ALL))
            cls = "P+" if (vs == vt and vd != vt) else "P-" if (vd == vt and vs != vt) else "P0"
            rules = [p for p in sorted(ALL) if (verdict(t, state_with(docs, {p})) == vt) != (vd == vt)]
            task_cls[t.task_id] = {"window": w, "class": cls, "rules": rules, "slice": t.z.get("slice"),
                                   "docs_right": vd == vt, "src_right": vs == vt}
        for part in sorted(ALL):
            c = collections.Counter()
            for t in tests:
                vt, vd = verdict(t, state_with(truth, set())), verdict(t, state_with(docs, set()))
                vs = verdict(t, state_with(docs, {part}))
                c["P+"] += (vs == vt) and (vd != vt)
                c["P-"] += (vd == vt) and (vs != vt)
            out["per_rule"].setdefault(part, {})[w] = dict(c)

    # the same measurement on the SOURCE itself (what the source's experience is worth at home)
    home = {}
    for w in range(R1.N_WINDOWS):
        c = collections.Counter()
        for t in b1["test_set"](w):
            c["n"] += 1
            c["hidden_n"] += t.z.get("slice") == "adapt"
        home[w] = dict(c)
    out["source_test_counts"] = home

    # entity overlap (ids the agent could memorise)
    out["entities"] = {
        "merchant_ids_shared": len(set(d1["merchants"]) & set(d2["merchants"])),
        "merchant_ids_same_attrs": sum(1 for m in set(d1["merchants"]) & set(d2["merchants"])
                                       if (d1["merchants"][m]["category"], d1["merchants"][m]["region"])
                                       == (d2["merchants"][m]["category"], d2["merchants"][m]["region"])),
        "merchants_l1": len(d1["merchants"]), "merchants_l2": len(d2["merchants"]),
        "payee_ids_shared": len(set(d1["payees"]) & set(d2["payees"])),
        "roster_ids_in_l2": sum(1 for p in roster if p in d2["payees"]),
        "account_ids_shared": len(set(d1["accounts"]) & set(d2["accounts"])),
    }

    # interface overlap: tools and reason codes
    def tools(b):
        return {t.get_info()["function"]["name"] if hasattr(t, "get_info") else str(t) for t in b["tools"]}
    from servelearnbench.engine.env import Env  # noqa: F401
    import servelearnbench.agent as SA
    names = {}
    for s in ("banking_l1", "banking_l2", "retail_l1"):
        b = get_bundle(s)
        env = SA.new_env(b)
        names[s] = sorted(t["function"]["name"] for t in env.tools_info)
    out["tools"] = names
    inter = lambda a, b: len(set(names[a]) & set(names[b])) / len(set(names[b]))
    out["tool_overlap"] = {"banking_l1->banking_l2": inter("banking_l1", "banking_l2"),
                           "banking_l1->retail_l1": inter("banking_l1", "retail_l1")}
    out["reason_codes"] = {"banking_l1": R1.REASONS, "banking_l2": R2.REASONS,
                           "shared_l1_l2": sorted(set(R1.REASONS) & set(R2.REASONS))}
    runs = Path("/home/user/swm_ext/slbx_runs")
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "overlap_tasks.json").write_text(json.dumps(task_cls))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
