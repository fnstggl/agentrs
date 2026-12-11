"""Round 2: can AutomationBench tasks get task-family scopes from agent-visible metadata? ($0, no LLM)

What the agent sees per task: one system prompt, the user instruction and the tool list. Measured here on the
sales development tasks (the stream S of the round-2 pre-registration): how many distinct system prompts and tool
lists there are, and how the instructions split by the API services they name (service names from the upstream
api_search schema catalog, which the agent can query). Writes counts only, no instruction text.

Run in the AB venv: PYTHONPATH=src <ab-venv>/bin/python experiments/p2/r2_family_scopes.py
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRACK / "src"))
from swm2.envs.ab import AB_ROOT, ABDev, dev_task_names  # noqa: E402

OUT = TRACK / "results" / "p2_dev" / "round2" / "family_scopes_sales_dev.json"


def main() -> None:
    schemas = Path(AB_ROOT) / "automationbench" / "tools" / "api" / "schemas"
    apis = sorted(p.name.split(".")[0] for p in schemas.glob("*.jsonc"))
    pats = {a: re.compile(r"\b" + r"[\s_-]?".join(map(re.escape, a.split("_"))) + r"\b", re.I) for a in apis}
    dev = ABDev()
    S = sorted(n for n in dev_task_names() if n.startswith("sales."))
    random.Random(0).shuffle(S)
    sets, first, systems, tools = collections.Counter(), collections.Counter(), set(), set()
    for ref in S:
        env, task = dev.make(ref)
        systems.add(task.meta["system"])
        tools.add(json.dumps(env.tool_schemas(), sort_keys=True))
        hits = sorted((m.start(), a) for a, p in pats.items() if (m := p.search(task.instruction)))
        sets[tuple(sorted(a for _, a in hits))] += 1
        first[hits[0][1] if hits else "(none)"] += 1
    per_task = collections.Counter()
    for k, n in sets.items():
        per_task[len(k)] += n
    out = {"tasks": len(S), "distinct_system_prompts": len(systems), "distinct_tool_lists": len(tools),
           "service_catalog": len(apis), "distinct_named_service_sets": len(sets),
           "tasks_naming_no_service": sets[()], "named_services_per_task": dict(sorted(per_task.items())),
           "service_sets": [{"services": list(k), "tasks": n} for k, n in sets.most_common()],
           "first_named_service": dict(first.most_common())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("service_sets",)}, indent=1))


if __name__ == "__main__":
    main()
