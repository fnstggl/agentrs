"""Official protocol analysis (amendment 4B; counts only): all 160 tasks / 480 inputs; memoryless vs online
continual learner (prequential). Writes results/swm3/conceptarc/official.json and the north-star chart."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D

RUNS = Path("/home/user/carc/ca")
OUTD = Path(__file__).resolve().parents[3] / "results" / "swm3" / "conceptarc"

def load(n):
    return {r["tid"]: r for r in map(json.loads, (RUNS / n / "records.jsonl").read_text().splitlines())}

def boot(d, groups, n=4000):
    by = defaultdict(list)
    for t, x in d.items():
        by[groups[t]].append(x)
    gs = sorted(by); rng = random.Random(0); ms = []
    for _ in range(n):
        pick = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]
        ms.append(sum(pick) / len(pick))
    ms.sort()
    return [round(sum(d.values()) / len(d), 4), round(ms[int(.025 * n)], 4), round(ms[int(.975 * n)], 4)]

F, O = load("off_fresh"), load("off_v3online")
tids = sorted(set(F) & set(O))
grp = {t: F[t]["group"] for t in tids}
acc = lambda r: sum(r["any3"]) / len(r["any3"])
top = lambda r: sum(r["top1"]) / len(r["top1"])
res = {"n_tasks": len(tids), "n_inputs": 3 * len(tids)}
for lab, R in (("fresh", F), ("online", O)):
    res[lab] = {"any3_inputs": sum(sum(R[t]["any3"]) for t in tids), "top1_inputs": sum(sum(R[t]["top1"]) for t in tids),
                "any3": round(sum(acc(R[t]) for t in tids) / len(tids), 4), "top1": round(sum(top(R[t]) for t in tids) / len(tids), 4),
                "usd_total": round(sum(R[t]["usd"] for t in tids), 4), "usd_per_input": round(sum(R[t]["usd"] for t in tids) / (3 * len(tids)), 6),
                "calls_per_task": round(sum(R[t]["calls"] for t in tids) / len(tids), 3),
                "paths": {p: sum(R[t]["path"] == p for t in tids) for p in ("llm", "search", "rule", "episode", "none")}}
res["diff_online_minus_fresh"] = {m: boot({t: f(O[t]) - f(F[t]) for t in tids}, grp)
                                  for m, f in (("any3", acc), ("top1", top), ("usd", lambda r: r["usd"]), ("calls", lambda r: r["calls"]))}
fin = [t for t in tids if D.SPLIT["tasks"][t]["role"] == "FINAL"]
res["FINAL_subset"] = {"n": len(fin), "fresh_any3": round(sum(acc(F[t]) for t in fin) / max(1, len(fin)), 4),
                       "online_any3": round(sum(acc(O[t]) for t in fin) / max(1, len(fin)), 4),
                       "diff": boot({t: acc(O[t]) - acc(F[t]) for t in fin}, grp) if fin else None}
# prequential curve: by position block (tasks already experienced by the online learner before this task)
blocks = []
for s in range(0, 160, 32):
    ts = [t for t in tids if s <= O[t]["pos"] < s + 32]
    if not ts:
        continue
    blocks.append({"experienced_before": f"{s}-{s + 31}", "n": len(ts),
                   "fresh_usd": round(sum(F[t]["usd"] for t in ts) / len(ts), 5), "online_usd": round(sum(O[t]["usd"] for t in ts) / len(ts), 5),
                   "fresh_calls": round(sum(F[t]["calls"] for t in ts) / len(ts), 3), "online_calls": round(sum(O[t]["calls"] for t in ts) / len(ts), 3),
                   "fresh_any3": round(sum(acc(F[t]) for t in ts) / len(ts), 4), "online_any3": round(sum(acc(O[t]) for t in ts) / len(ts), 4),
                   "d_usd": boot({t: O[t]["usd"] - F[t]["usd"] for t in ts}, grp),
                   "d_any3": boot({t: acc(O[t]) - acc(F[t]) for t in ts}, grp)})
res["prequential_blocks"] = blocks
(OUTD / "official.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "prequential_blocks"}, indent=1))
for b in blocks:
    print(b)
