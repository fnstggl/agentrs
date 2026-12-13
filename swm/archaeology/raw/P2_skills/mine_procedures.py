"""LLM-free procedure mining over the pilot's LEARNING trajectories (12 tasks) plus the smoke run's 2.

Each primitive step becomes a token: api_search -> SEARCH; api_fetch -> "METHOD service/route-template" with ids
normalised (AutomationBenchAdapter.action_key) and runs of the same token collapsed to "token*" (a loop).
We count contiguous n-grams (n = 2..4) that occur in >= 2 DIFFERENT tasks: recurring sub-procedures that a skill
could replace. Also reports the share of steps that are discovery (api_search) or failed calls.
Test-phase (held-out) trajectories are deliberately not read.

Run: python3 archaeology/raw/P2_skills/mine_procedures.py
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAJ = sorted((ROOT / "results/ab_pilot_swm_s0/trajectories").glob("learn_*.json")) + \
    sorted((ROOT / "results/ab_smoke_swm/trajectories").glob("learn_*.json"))


def key(name, args):
    if name != "api_fetch":
        return {"api_search": "SEARCH"}.get(name, name)
    url = re.sub(r"https?://", "", str(args.get("url", "")).split("?")[0])
    segs = [("{id}" if (re.search(r"\d", s) and len(s) > 3) or len(s) > 24 else s) for s in url.split("/")]
    host = segs[0].split(".")[0] if segs else ""
    host = {"www": segs[0].split(".")[1] if segs and segs[0].count(".") > 1 else "www"}.get(host, host)
    return f"{str(args.get('method', 'GET')).upper()} {host}:{'/'.join(segs[1:])[-48:]}"


tasks = {}
tot = disc = err = 0
for p in TRAJ:
    d = json.loads(p.read_text())
    seq = []
    for s in d["steps"]:
        if s["kind"] != "action":
            continue
        tot += 1
        disc += s["name"] == "api_search"
        err += not s["ok"]
        k = key(s["name"], s["args"]) + ("" if s["ok"] else " [ERR]")
        if seq and seq[-1].rstrip("*") == k:
            seq[-1] = k + "*"
        else:
            seq.append(k)
    tasks[d["task"]["id"]] = seq

print(f"trajectories: {len(tasks)}; primitive steps: {tot}; api_search: {disc} ({100 * disc / tot:.0f}%); "
      f"failed calls: {err} ({100 * err / tot:.0f}%)")
found = collections.defaultdict(set)
for t, seq in tasks.items():
    toks = [x for x in seq if x != "SEARCH" and x != "SEARCH*"]  # discovery removed: it is what a map replaces
    for n in (2, 3, 4):
        for i in range(len(toks) - n + 1):
            g = tuple(toks[i:i + n])
            if any("[ERR]" in x for x in g):
                continue
            found[g].add(t)
rec = {g: ts for g, ts in found.items() if len(ts) >= 2}
# keep maximal n-grams only (drop a gram contained in a longer one with the same task set)
maximal = {g: ts for g, ts in rec.items()
           if not any(len(h) > len(g) and ts <= rec[h] and any(h[i:i + len(g)] == g for i in range(len(h)))
                      for h in rec)}
print(f"recurring sub-procedures (n-grams of 2-4 non-discovery steps in >= 2 tasks; maximal): {len(maximal)}")
for g, ts in sorted(maximal.items(), key=lambda kv: (-len(kv[1]), -len(kv[0])))[:25]:
    print(f"  {len(ts):2d} tasks | " + "  ->  ".join(g))
writes = collections.Counter()
for t, seq in tasks.items():
    for x in set(seq):
        if x.split(" ")[0] in ("POST", "PUT", "PATCH", "DELETE") and "[ERR]" not in x and ":search" not in x \
                and "search" not in x.split(":")[-1]:
            writes[x.rstrip("*")] += 1
print("\nwrite endpoints used successfully, by number of tasks:")
for k, c in writes.most_common(15):
    print(f"  {c:2d}  {k}")
