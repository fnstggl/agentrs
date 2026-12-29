"""Round 23 by its written rule. python confirm.py ARENA USUAL  (records v3_arena_ARENA, v3_usual_USUAL on the same targets) -> v3_confirm_ARENA
C1, C2: *always* from found first graphs ahead of BOTH rivals (the plan for our purse; averaged copies of one network), t over 8 blocks, new and known apart. C3: found over old first graphs."""
import sys

import torch

from swm2.v3gpu import contract, records as RD
from evidence import pair

if __name__ == "__main__":
    contract.check()
    ours, theirs, out = RD.facts(f"v3_arena_{sys.argv[1]}"), RD.facts(f"v3_usual_{sys.argv[2]}"), {}
    assert ours["complete"] and theirs["complete"]
    for part in ("new", "known"):
        a, b = ours["results"][part], theirs["results"][part]
        assert a["families"] == b["families"], "not the same targets"
        arm = lambda w: torch.tensor(next(v for k, v in a["by_problem"].items() if k.startswith("always") and f".{w}:" in k))
        found, old, r = arm("found"), arm("old"), {k: torch.tensor(b["by_problem"][k]) for k in ("four", "copies")}
        out[part] = dict(problems=len(found), loss={"always, found": round(float(found.mean()), 4), "always, old": round(float(old.mean()), 4), "plan": round(float(r["four"].mean()), 4), "copies": round(float(r["copies"].mean()), 4)},
                         over_plan=pair(r["four"], found, 8), over_copies=pair(r["copies"], found, 8), old_over_plan=pair(r["four"], old, 8), old_over_copies=pair(r["copies"], old, 8), found_over_old=pair(old, found, 8),
                         by_family={f: {n: round(float(v[[i for i, x in enumerate(a["families"]) if x == f]].mean()), 4) for n, v in (("found", found), ("old", old), ("plan", r["four"]), ("copies", r["copies"]))} for f in sorted(set(a["families"]))})
        out[part]["ahead of both"] = out[part]["over_plan"][1] > 0 and out[part]["over_copies"][1] > 0
        for k, v in out[part].items():
            print(part, k, v)
    verdict = dict(C1=out["new"]["ahead of both"], C2=out["known"]["ahead of both"], C3={p: out[p]["found_over_old"][1] > 0 for p in out})
    print(verdict)
    RD.save(f"v3_confirm_{sys.argv[1]}", dict(arena=sys.argv[1], usual=sys.argv[2], results=out, verdict=verdict, complete=True))
