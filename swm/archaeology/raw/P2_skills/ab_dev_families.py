"""Characterise the AutomationBench DEVELOPMENT tasks of the seed-0 learn split for skill learning.

Analyst-side only: reads task metadata and the grader's assertion specs (never shown to a learner).
Since the P2 environments reservation (archaeology/P2_environments.md §4.2, raw/P2_env/ab_reservation.json) the
13 seed-0 learn tasks that fall in AB-HO-APPS are RESERVED; they are dropped by NAME before any analysis (87 tasks
remain). Stream positions still refer to the original seed-0 learn order. (An earlier version of this script,
run before the reservation existed, analysed all 100; only aggregates were printed.)

Run in the AutomationBench venv:
    /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills/ab_dev_families.py \
        > archaeology/raw/P2_skills/ab_dev_families.out.txt
Outputs: write-effect families (tasks whose positive assertion types coincide), recurrence of unit write
operations, assertion counts, positions in the learn stream, and the GET-route coverage of written services.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AB = Path("/home/user/swm_ext/AutomationBench")
sys.path.insert(0, str(AB))

from automationbench.domains import DOMAINS  # noqa: E402
import automationbench.tools.api.fetch as F  # noqa: E402

split = json.loads((ROOT / "archaeology/raw/F2/automationbench_split_seed0.json").read_text())
_res = json.loads((ROOT / "archaeology/raw/P2_env/ab_reservation.json").read_text())
RESERVED = set(_res["AB_HO_APPS"]) | set(_res["AB_HO_ID"])
stream = [t["task_name"] for t in split["learn"]]  # original seed-0 learn order
learn = [t for t in stream if t not in RESERVED]
print(f"seed-0 learn tasks: {len(stream)}; reserved (dropped by name): {len(stream) - len(learn)}; analysed: {len(learn)}")
rows = {}
for dom in sorted({t.split(".")[0] for t in learn}):
    for row in DOMAINS[dom]():
        info = json.loads(row["info"])
        if info["task_name"] in learn:
            rows[info["task_name"]] = info


def is_neg(t: str) -> bool:
    return "_not_" in t or t.endswith("_not") or t.startswith("not_") or "_no_" in t or "unchanged" in t


sig = {}
unit = collections.Counter()
unit_pos = collections.defaultdict(list)
n_ass = []
for name in learn:
    i = stream.index(name)
    a = rows[name]["assertions"]
    n_ass.append(len(a))
    pos = sorted({x["type"] for x in a if not is_neg(x["type"])})
    sig[name] = tuple(pos)
    for t in pos:
        unit[t] += 1
        unit_pos[t].append(i)

print(f"dev tasks: {len(learn)}; assertions per task: min {min(n_ass)} median {sorted(n_ass)[len(n_ass) // 2]} max {max(n_ass)}")
print(f"distinct positive assertion types (unit effects) across dev tasks: {len(unit)}")
print("\nunit write effects recurring in >= 3 dev tasks (type: n tasks; first stream positions):")
for t, c in unit.most_common():
    if c >= 3:
        print(f"  {t:55s} {c:3d}  {unit_pos[t][:8]}")

# whole-task effect signatures
by_sig = collections.defaultdict(list)
for n, s in sig.items():
    by_sig[s].append(n)
same = {s: v for s, v in by_sig.items() if len(v) >= 2}
print(f"\nexact effect-signature families with >= 2 dev tasks: {len(same)} covering "
      f"{sum(len(v) for v in same.values())} tasks")
for s, v in sorted(same.items(), key=lambda kv: -len(kv[1])):
    print(f"  {len(v)} tasks  {list(s)}  {sorted(stream.index(x) for x in v)}")


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


# near families: Jaccard >= 0.6 on positive types AND same non-generic service set
GENERIC = {"gmail", "google_drive", "google_sheets", "slack"}
svc = {t["task_name"]: set(t["services"]) for t in split["learn"] if t["task_name"] in learn}
pairs = []
for i, a in enumerate(learn):
    for b in learn[i + 1:]:
        if jac(sig[a], sig[b]) >= 0.6 and (svc[a] - GENERIC) == (svc[b] - GENERIC):
            pairs.append((a, b, round(jac(sig[a], sig[b]), 2)))
print(f"\nnear-family pairs (positive-type Jaccard >= 0.6, same domain-app set): {len(pairs)}")
for p in pairs[:40]:
    print("  ", p)

# how many dev tasks have a near-family partner EARLIER in the stream (a skill learned before could apply)?
earlier = 0
first12 = 0
for b in learn:
    j = stream.index(b)
    if any(jac(sig[a], sig[b]) >= 0.6 and (svc[a] - GENERIC) == (svc[b] - GENERIC)
           for a in learn if stream.index(a) < j):
        earlier += 1
        if j < 12:
            first12 += 1
print(f"dev tasks with an earlier near-family partner in stream order: {earlier}/{len(learn)} "
      f"(within the first 12 stream positions: {first12})")

# domain-app recurrence (non-generic services)
apps = collections.Counter(s for t in split["learn"] if t["task_name"] in learn for s in set(t["services"]) - GENERIC)
print("\nnon-generic apps in dev tasks:", dict(apps.most_common()))

# GET-route coverage per service (agent-observable read-back of effects)
routes = {}
for nm, val in vars(F).items():
    if nm.startswith("route_") and callable(val):
        for c in (getattr(val, "__closure__", None) or ()):
            v = c.cell_contents
            if isinstance(v, list) and v and isinstance(v[0], tuple) and len(v[0]) == 3:
                routes[nm[6:]] = [(m, p) for m, p, _ in v]
written = collections.Counter()
for t, c in unit.items():
    written[t.split("_")[0]] += c
print("\nper-service route counts (GET / write) for services written in dev tasks; "
      "(assertion-type prefix: n positive-type uses)")
for s in sorted(apps.keys() | GENERIC):
    r = routes.get(s)
    if r is None:
        print(f"  {s:16s} routes not introspectable (non-table router)")
        continue
    g = sum(1 for m, _ in r if m == "GET")
    print(f"  {s:16s} GET {g:3d}  write {len(r) - g:3d}")

# share of positive assertion INSTANCES (unit effects to be checked) whose service exposes >= 2 GET routes
# (a crude proxy for "the effect can be read back through the agent's own API"); services with 0-1 GET routes
# (or a non-table router) are listed explicitly.
inst = collections.Counter()
for name in learn:
    for x in rows[name]["assertions"]:
        if not is_neg(x["type"]):
            inst[x["type"]] += 1
svc_of = {}
names = sorted(routes, key=len, reverse=True)
for t in inst:
    svc_of[t] = next((s for s in names if t.startswith(s + "_")), t.split("_")[0])
tot = sum(inst.values())
weak = collections.Counter()
for t, c in inst.items():
    r = routes.get(svc_of[t])
    if r is None or sum(1 for m, _ in r if m == "GET") < 2:
        weak[svc_of[t]] += c
print(f"\npositive assertion instances in dev tasks: {tot}; on services with < 2 GET routes or no route table: "
      f"{sum(weak.values())} ({100 * sum(weak.values()) / tot:.1f}%): {dict(weak)}")
