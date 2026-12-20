"""Item 5b: transfer coverage of the FINAL learned library, own-task parts excluded (host-only; reads the raw
uncapped enumeration of item56_credit_search.py cross and item1).

For each of the 198 tasks (EXP + stream): is there a ROBUST selection (predicate matching main + all 7 alternative
demo sets) from a part learned on ANOTHER task, a robust action (oracle selection) from another task, both?
This is the upper bound on what reuse of the existing parts could deliver if search and gating were perfect.
"""
from __future__ import annotations

import collections
import json

from p1common import OUT, jsonl, lib_entries, save, sel


def main() -> None:
    S = sel()
    raw = json.loads((OUT / "item5_cross_raw.json").read_text())
    final = lib_entries("lib_pe_online.json")
    origin = {e["name"]: e["origins"][0] for e in final}
    pe = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    rows = {}
    for t, r in raw.items():
        if r.get("error"):
            continue
        ps = {m["pred"] for m in r["matches"] if all(m["alt"])}
        acs = {o["act"] for o in r["oracle"] if all(o["alt"])}
        po = {p for p in ps if origin[p] != t}
        ao = {a for a in acs if origin[a] != t}
        rows[t] = {"sel_any": bool(ps), "act_any": bool(acs), "sel_other": bool(po), "act_other": bool(ao),
                   "both_other": bool(po) and bool(ao), "stream": t in S["stream"],
                   "path": pe[t]["path"] if t in pe else None}
    out = {}
    for name, keep in (("all_198", lambda v: True), ("stream_150", lambda v: v["stream"])):
        rs = [v for v in rows.values() if keep(v)]
        out[name] = {k: sum(v[k] for v in rs) for k in ("sel_any", "act_any", "sel_other", "act_other", "both_other")}
        out[name]["n"] = len(rs)
    st = [v for v in rows.values() if v["stream"]]
    out["stream_both_other_by_path"] = dict(collections.Counter(v["path"] for v in st if v["both_other"]))
    out["stream_sel_other_by_path"] = dict(collections.Counter(v["path"] for v in st if v["sel_other"]))
    out["stream_act_other_by_path"] = dict(collections.Counter(v["path"] for v in st if v["act_other"]))
    # decomposable stream tasks (PROBE condition holds for some segmenter, item 1): what is missing for reuse
    from item1_representation import analyse
    dec = [t for t in S["stream"] if t in rows and not analyse(t)["never"]]
    out["stream_decomposable"] = {"n": len(dec),
                                  "sel_other_and_act_other": sum(rows[t]["sel_other"] and rows[t]["act_other"] for t in dec),
                                  "sel_other_only": sum(rows[t]["sel_other"] and not rows[t]["act_other"] for t in dec),
                                  "act_other_only": sum(rows[t]["act_other"] and not rows[t]["sel_other"] for t in dec),
                                  "neither": sum(not rows[t]["sel_other"] and not rows[t]["act_other"] for t in dec)}
    save("item5b_coverage.json", {"summary": out, "rows": rows})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
