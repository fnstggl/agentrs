"""Review 4: inventory of write units in the dev trace store (keys, instances, which request fields vary across
instances). Structure only. No LLM call.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review4_skills/explore_units.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, dump, world  # noqa: E402

from swm2.skills.contract import request_fields  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402


def main() -> None:
    w = world()
    kit = SkillsKit(None, w["ad"], None, None, None, traces=w["store"], learner_run="x")
    by_key = collections.defaultdict(list)
    for u in kit.units():
        by_key[u.key].append(u)
    rows = []
    for k, us in sorted(by_key.items(), key=lambda kv: -len({u.instance_ref for u in kv[1]})):
        insts = sorted({u.instance_ref for u in us})
        fields = collections.defaultdict(set)
        for u in us:
            for p, v in request_fields(u.request).items():
                fields[p].add(json.dumps(v, sort_keys=True, default=str))
        vary = sorted(p for p, vs in fields.items() if len(vs) > 1)
        const = sorted(p for p, vs in fields.items() if len(vs) == 1)
        rows.append({"key": k, "n_units": len(us), "n_instances": len(insts), "varying": vary, "const": const,
                     "units": [u.unit_id for u in us][:12]})
        print(f"{len(insts):3d} inst {len(us):3d} units  {k[:90]}  vary={vary[:8]}", flush=True)
    dump(OUT / "explore_units.json", rows)


if __name__ == "__main__":
    main()
