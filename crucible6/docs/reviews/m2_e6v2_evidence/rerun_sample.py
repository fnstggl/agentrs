"""Re-execute a random ~10% sample of E6/v2 worlds from a fresh clone at a64920174 and compare with the RAW rows
(world_task output must be identical, JSON for JSON). usage: rerun_sample.py RAW_worlds.jsonl OUT.json"""
import json, sys, random
from multiprocessing import get_context
import crucible6
assert "tmp-r4" in crucible6.__file__, crucible6.__file__
from crucible6.evalx import proc_e6v2 as M
raw = [json.loads(l) for l in open(sys.argv[1])]
V = sorted({f for r in raw if r["set"] == "REF" for f in r["fp"]["skeleton"]})
R = random.SystemRandom()
pick = {n: sorted(R.sample(range(c), c // 10)) for n, c in M.SCALE["full"].items()}
tasks = [{"set": n, "seed": M.SETS[n][0] + i, "inject": False, **({"vocab": V} if n != "REF" else {})} for n in pick for i in pick[n]]
def canon(x): return json.loads(json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
if __name__ == "__main__":
    ok, why = M.integration_available(); assert ok, why
    with get_context("fork").Pool(8) as p:
        res = p.map(M.world_task, tasks, chunksize=1)
    rawmap = {(r["set"], r["seed"]): r for r in raw}
    eq = [canon(r) == canon(rawmap[(r["set"], r["seed"])]) for r in res]
    bad = [(r["set"], r["seed"]) for r, e in zip(res, eq) if not e]
    out = {"picks": pick, "n": len(res), "identical": sum(eq), "mismatched": bad}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "picks"}))
