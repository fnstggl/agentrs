"""Exploration (no LLM): effect-unit families of the AB pilot dev traces, to pick bases for controls/candidates.
Output: out/explore_units.json (keys, instance counts, request field names)."""
from __future__ import annotations
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, dump, world  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402

w = world()
kit = SkillsKit(None, w["ad"], None, None, None, traces=w["store"], learner_run="x")
units = kit.units()
fam = collections.defaultdict(list)
for u in units:
    fam[u.key].append(u)
rows = []
for k, us in sorted(fam.items(), key=lambda kv: -len({u.instance_ref for u in kv[1]})):
    inst = sorted({u.instance_ref for u in us})
    rows.append({"key": k, "n_units": len(us), "n_instances": len(inst), "units": [u.unit_id for u in us][:12],
                 "succ": [u.episode_success for u in us][:12],
                 "req_example": json.dumps(us[0].request, default=str)[:400]})
dump(OUT / "explore_units.json", rows)
for r in rows[:25]:
    print(r["n_instances"], r["n_units"], r["key"])
