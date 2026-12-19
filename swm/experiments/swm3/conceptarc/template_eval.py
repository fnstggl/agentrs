"""$0 test of hypotheses T1/T2 (swm2.cl.templates): zero-call coverage and precision of parameterised past programs on
new tasks, by experience size and by level (B familiar group / C unfamiliar group). Experience = verified programs
written for EXP tasks only (streams v1+v2 and the memoryless EXP run). Counts only -> results/.../templates.json."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
import common  # noqa
import data as D
from swm2.cl.templates import build, match

RUNS = Path("/home/user/carc/ca")
key2tid = {D.key(t): t for t in D.SPLIT["tasks"]}
progs = []
for run, kind in (("stream_GA", "stream"), ("stream_GB", "stream"), ("stream2_GA", "stream"), ("stream2_GB", "stream"), ("exp_fresh_r0", "eval")):
    for i, l in enumerate((RUNS / run / "full.jsonl").read_text().splitlines()):
        d = json.loads(l); r = d["rec"]
        if not (r.get("verified") and r.get("program") and r.get("path") == "llm"):
            continue
        tid = key2tid[r["key"]]
        assert D.SPLIT["tasks"][tid]["role"] == "EXP"
        pos = D.stream_order(D.SPLIT["tasks"][tid]["half"]).index(tid)
        t = D.load(tid)
        cols = sorted({c for p in t["train"] for g in p for row in g for c in row})
        progs.append({"key": r["key"], "tid": tid, "half": D.SPLIT["tasks"][tid]["half"], "pos": pos, "program": r["program"], "colours": cols})
print("programs", len(progs), "distinct EXP tasks", len({p["tid"] for p in progs}))
targets = [t for t in D.ids("DEV") + D.ids("VAL")]

def run(tid):
    t = D.load(tid)
    tpl = build(progs)
    meta = {tp["key"]: tp for tp in tpl}
    res = match(tpl, t["train"], [x for x, _ in t["test"]])
    truths = [y for _, y in t["test"]]
    rows = []
    for o in res:
        src = next(p for p in progs if p["key"] == o["src_key"])
        rows.append({"src_tid": src["tid"], "src_half": src["half"], "src_pos": src["pos"], "loo": o["loo"], "nfit": o["nfit"],
                     "right": [a == b for a, b in zip(o["test"], truths)],
                     "alts_right": [[a == b for a, b in zip(al, truths)] for al in o["alts"]]})
    return tid, rows

with ThreadPoolExecutor(max_workers=8) as ex:
    R = dict(ex.map(run, targets))

def summarise(maxpos=99, level=None, need_loo=True):
    n = cov = right_all = right_inp = n_inp = 0
    for tid in targets:
        h = D.SPLIT["tasks"][tid]["half"]
        rows = [r for r in R[tid] if r["src_pos"] < maxpos and (level is None or (r["src_half"] == h) == (level == "B"))]
        rows = [r for r in rows if r["loo"] or not need_loo]
        n += 1
        if not rows:
            continue
        cov += 1
        # learner's choice: the fit corroborated by most distinct source tasks (ties: earliest source)
        from collections import Counter
        votes = Counter(tuple(r["right"]) for r in rows)
        best = max(rows, key=lambda r: (votes[tuple(r["right"])], -r["src_pos"]))
        right_all += all(best["right"]); right_inp += sum(best["right"]); n_inp += len(best["right"])
    return {"tasks": n, "covered": cov, "coverage": round(cov / n, 3), "precision_task": round(right_all / cov, 3) if cov else None,
            "precision_input": round(right_inp / n_inp, 3) if n_inp else None}

out = {"n_programs": len(progs), "levels": {}}
for need in (False, True):
    for lv in (None, "B", "C"):
        for mp in (4, 8, 16, 32):
            k = f"{'LOO' if need else 'fit'}_{lv or 'all'}_exp{mp}"
            out["levels"][k] = summarise(mp, lv, need)
            print(k, out["levels"][k])
(Path(__file__).resolve().parents[3] / "results/swm3/conceptarc/templates.json").write_text(json.dumps(out, indent=1))
