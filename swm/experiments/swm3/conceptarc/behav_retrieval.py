"""$0 diagnostic: behavioural retrieval. Run every stored episode program of a stream on each DEV task's
demonstrations; report the best per task (demos exactly reproduced, mean cell accuracy on same-shape demos)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
import common  # noqa
import data as D
from swm2.cl.library import Library
from swm2.cl.learn import used_names
from swm2.carc.sandbox import run_programs

state = json.loads(Path(sys.argv[1]).read_text())
lib = Library.load(state["library"])
eps = list(state["episodes"].values())
srcs = [lib.source(used_names(lib, e["program"])) + "\n\n" + e["program"] for e in eps]
rows = []
for h in ("GA", "GB"):
    for tid in D.ids("DEV", h):
        t = D.load(tid)
        res = run_programs(srcs, [x for x, _ in t["train"]], wall_s=120)
        best = (0, 0.0, None)
        for e, r in zip(eps, res):
            exact = sum(err is None and g == y for (g, err), (_, y) in zip(r, t["train"]))
            accs = [sum(a == b for ra, rb in zip(g, y) for a, b in zip(ra, rb)) / (len(y) * len(y[0]))
                    for (g, err), (_, y) in zip(r, t["train"]) if err is None and g and len(g) == len(y) and len(g[0]) == len(y[0])]
            acc = sum(accs) / len(t["train"]) if accs else 0.0
            x0 = [sum(a == b for ra, rb in zip(x, y) for a, b in zip(ra, rb)) / (len(y) * len(y[0])) for x, y in t["train"] if len(x) == len(y) and len(x[0]) == len(y[0])]
            base = sum(x0) / len(t["train"]) if x0 else 0.0
            if (exact, acc - base) > (best[0], best[1]):
                best = (exact, acc - base, e["key"])
        rows.append((tid, h, len(t["train"]), best[0], round(best[1], 3)))
half = state.get("half", "")
print(Path(sys.argv[1]).parent.parent.name, "episodes", len(eps))
for r in rows:
    print("  ", *r)
print("tasks with >=1 demo exactly reproduced:", sum(r[3] >= 1 for r in rows), "/", len(rows),
      "| by half:", {h: sum(r[3] >= 1 for r in rows if r[1] == h) for h in ("GA", "GB")})
