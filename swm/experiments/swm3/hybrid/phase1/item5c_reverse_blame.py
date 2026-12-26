"""Item 5c: reverse blame in decompose.CHECK ($0, sandbox).

CHECK wraps selection AND action in one try block (decompose.py:390-403): if the action raises, sel_ok is set to 0
too, so the PREDICATE is charged for the action's exception. Every calibration row with sel_ok = 0 and an action
(item5_credit_rows.json) is re-checked with the action removed: sel_ok = 1 then means the predicate was blamed for an
action failure.
"""
from __future__ import annotations

import collections
import json

from p1common import OUT, alts, lib_entries, run_programs, save

from swm2.cl.decompose import CHECK
from swm2.cl.library import Library
from swm2.cl.objrule import COMBINATORS


def main() -> None:
    A = alts()  # rows carry the negation flag of each match (item56_credit_search.py credit)
    rows = json.loads((OUT / "item5_credit_rows.json").read_text())
    libs = {"final": Library([dict(e) for e in lib_entries("lib_pe_online.json")]),
            "exp": Library([dict(e) for e in lib_entries("lib_pe.json")])}
    cand = [r for r in rows if "error" not in r and r["act"] and r["sel_ok"] == 0]
    by = collections.defaultdict(list)
    for r in cand:
        by[(r["phase"] == "exp", r["task"], r["alt"])].append(r)
    flipped = []
    for (is_exp, t, ai), rs in by.items():
        lib = libs["exp" if is_exp else "final"]
        M = [[r["seg"], r["pred"], {}, r["neg"], None, {}] for r in rs]
        names = sorted({r["seg"] for r in rs} | {r["pred"] for r in rs})
        src = lib.source(names) + "\n\n" + COMBINATORS + "\n\n"
        g1, e1 = run_programs([src + CHECK.replace("__EX__", json.dumps(A[t][ai])).replace("__M__", repr(M))], [{}], wall_s=60, call_s=40)[0][0]
        for k, r in enumerate(rs):
            s1 = g1[k][0] if e1 is None and g1 else 0
            if s1:
                flipped.append({"task": t, "alt": ai, "pred": r["pred"], "act": r["act"]})
    out = {"rows_sel0_with_action": len(cand), "predicate_blamed_for_action_exception": len(flipped),
           "preds_affected": dict(collections.Counter(f["pred"] for f in flipped)),
           "acts_involved": dict(collections.Counter(f["act"] for f in flipped))}
    save("item5c_reverse_blame.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
