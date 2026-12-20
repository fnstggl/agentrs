"""Item 1 (REPRESENTATION): which tasks can the part decomposition (decompose.PROBE) handle at all?

PROBE proceeds with a segmenter only if, on every demonstration, input and output have the same shape, at least one
demonstration has a changed object, and NOT every object changes in every demonstration (decompose.py:31-44).
This script reproduces exactly that condition with the 3 base segmenters (the only 'objects' entries in every learned
library) and adds the quantities the condition hides:
  - shape_change       some demo output shape != input shape
  - new_cells          some changed cell lies outside every input object (a background cell is written)
  - only_new_cells     no object's own cells change in any demo, yet the output differs (pure addition)
  - all_change         every object changes in every demo for that segmenter (PROBE skips; a trivially-true
                       predicate + action would be refused)
  - usable(seg)        PROBE condition holds for that segmenter
  - never              shape_change or no segmenter usable: the part path can never be taken
The base segmenters are repository code (objrule.BASE_OBJECTS), run in-process; no generated code is run here.
Generator metadata is used only for the breakdown tables.
"""
from __future__ import annotations

import collections
import json

from p1common import jsonl, meta, save, sel, tasks

from swm2.cl.objrule import BASE_OBJECTS

NS: dict = {}
for e in BASE_OBJECTS:
    exec(e["code"], NS)
SEGS = [e["name"] for e in BASE_OBJECTS]


def analyse(tid: str) -> dict:
    t = tasks()[tid]
    pairs = t["train"]
    shape_change = any(len(x) != len(y) or len(x[0]) != len(y[0]) for x, y in pairs)
    r = {"tid": tid, "shape_change": shape_change, **meta(tid)}
    if shape_change:
        r.update(usable={s: False for s in SEGS}, never=True)
        return r
    usable, allch, nonech, new_cells, only_new, n_obj = {}, {}, {}, False, True, {}
    for s in SEGS:
        OB = [NS[s]([row[:] for row in x]) for x, _ in pairs]
        tgt = [frozenset(i for i, o in enumerate(objs) if any(y[a][b] != v for a, b, v in o)) for (x, y), objs in zip(pairs, OB)]
        allch[s] = all(len(tt) == len(o) for tt, o in zip(tgt, OB))
        nonech[s] = not any(tgt)
        usable[s] = (not nonech[s]) and not allch[s]
        n_obj[s] = [len(o) for o in OB]
    # changed cells outside every object (base segmenters cover exactly the non-background cells)
    for (x, y) in pairs:
        objs = NS["objects_multicolour"]([row[:] for row in x])
        cov = {(a, b) for o in objs for a, b, _ in o}
        ch = {(a, b) for a in range(len(x)) for b in range(len(x[0])) if x[a][b] != y[a][b]}
        if ch - cov:
            new_cells = True
        if ch & cov:
            only_new = False
    r.update(usable=usable, all_change=allch, none_change=nonech, new_cells=new_cells,
             only_new_cells=only_new, n_objects=n_obj, never=not any(usable.values()))
    return r


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    ss = [r for r in rows if not r["shape_change"]]
    f = lambda k: sum(bool(r.get(k)) for r in rows)  # noqa: E731
    out = {"n": n, "shape_change": f("shape_change"), "never": f("never"),
           "new_cells": f("new_cells"), "only_new_cells": f("only_new_cells"),
           "usable_any": sum(any(r["usable"].values()) for r in rows),
           "usable_by_seg": {s: sum(r["usable"][s] for r in rows) for s in SEGS},
           "all_change_every_seg": sum(all(r["all_change"].values()) for r in ss),
           "all_change_some_seg_and_never": sum(any(r["all_change"].values()) and r["never"] for r in ss),
           "none_change_every_seg": sum(all(r["none_change"].values()) for r in ss),
           "usable_but_new_cells": sum(any(r["usable"].values()) and r["new_cells"] for r in rows),
           "usable_and_object_local": sum(any(r["usable"].values()) and not r["new_cells"] for r in rows)}
    return out


def breakdown(rows: list[dict], key: str) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return {k: {"n": len(v), "never": sum(r["never"] for r in v), "shape_change": sum(r["shape_change"] for r in v),
                "only_new_cells": sum(bool(r.get("only_new_cells")) for r in v),
                "new_cells": sum(bool(r.get("new_cells")) for r in v),
                "all_change_all_segs": sum(bool(r.get("all_change")) and all(r["all_change"].values()) for r in v)}
            for k, v in sorted(g.items())}


def main() -> None:
    S = sel()
    sets = {"stream": S["stream"], "exp": S["exp"], "held_B": S["held_B"], "held_C": S["held_C"]}
    res = {}
    allrows = {}
    for name, ids in sets.items():
        rows = [analyse(t) for t in ids]
        for r in rows:
            allrows[r["tid"]] = r
        res[name] = {"summary": summarise(rows), "by_concept": breakdown(rows, "concept"),
                     "by_selector": breakdown(rows, "selector"), "by_action": breakdown(rows, "action")}
    # all 1591 tasks (16 concepts) for the representation ceiling beyond the 4 stream concepts
    every = [analyse(t) for t in tasks()]
    res["all_1591"] = {"summary": summarise(every), "by_concept": breakdown(every, "concept")}
    # relation to the engine's actual paths on the stream
    pe = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    cross = collections.Counter()
    for t in S["stream"]:
        a = allrows[t]
        cat = "never" if a["never"] else ("usable_object_local" if not a["new_cells"] else "usable_new_cells")
        cross[(cat, pe[t]["path"])] += 1
    res["stream_category_x_path"] = {f"{a}|{b}": v for (a, b), v in sorted(cross.items())}
    acc = collections.defaultdict(list)
    for t in S["stream"]:
        a = allrows[t]
        cat = "never" if a["never"] else "usable"
        acc[cat].append(sum(pe[t]["right"]) / 10)
        acc[cat + "_usd"].append(pe[t]["usd"])
    res["stream_by_category"] = {k: [len(v), round(sum(v) / len(v), 4)] for k, v in acc.items()}
    save("item1_representation.json", res)
    print(json.dumps({k: v["summary"] for k, v in res.items() if isinstance(v, dict) and "summary" in v}, indent=1))
    print(json.dumps(res["stream_category_x_path"], indent=1))
    print(json.dumps(res["stream_by_category"], indent=1))
    print(json.dumps(res["stream"]["by_selector"], indent=0)[:3000])


if __name__ == "__main__":
    main()
