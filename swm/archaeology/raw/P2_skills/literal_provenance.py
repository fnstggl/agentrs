"""LLM-free over-fitting check (a tool-trace port of CUAWright's `_memorized_answer`, SF/update.py:311-331):
which string literals in each pilot skill were copied from the SOURCE episode's observations (instance data or
instance-specific business rules) rather than from the endpoint catalogue / task-independent syntax?

A literal is flagged when it (case-insensitively) occurs in the source trajectory's non-search observations and is
not a URL fragment, a JSON key, a short token (< 4 chars), text the agent itself wrote in its action arguments,
or vocabulary from the endpoint documentation (api_search results).
Run: python3 archaeology/raw/P2_skills/literal_provenance.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/ab_pilot_swm_s0"
SRC_TRAJ = {"operations.asana_fire_drill": "learn_0003_operations_asana_fire_drill.json",
            "marketing.google_ads_high_intent_list_from_hubspot":
                "learn_0005_marketing_google_ads_high_intent_list_from_hubspot.json",
            "support.intercom_auto_response_drafts": "learn_0012_support_intercom_auto_response_drafts.json"}
skills = json.loads((RUN / "memory/final/swm.json").read_text())["skills"]
for name, sk in skills.items():
    traj = json.loads((RUN / "trajectories" / SRC_TRAJ[sk["created_from"][0]]).read_text())
    obs_values: list[str] = []

    def values(x):
        if isinstance(x, dict):
            for v in x.values():
                values(v)
        elif isinstance(x, list):
            for v in x:
                values(v)
        elif isinstance(x, str):
            obs_values.append(x.lower())

    keys: set[str] = set()

    def collect_keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                keys.add(k.lower())
                collect_keys(v)
        elif isinstance(x, list):
            for v in x:
                collect_keys(v)

    arg_text = " ".join(json.dumps(s["args"]).lower() for s in traj["steps"])
    search_text = " ".join(str(s["obs"]).lower() for s in traj["steps"] if s["name"] == "api_search")
    for s in traj["steps"]:
        if s["name"] == "api_search":
            continue  # endpoint documentation, not instance data
        try:
            o = json.loads(s["obs"])
            values(o)
            collect_keys(o)
        except (json.JSONDecodeError, TypeError):
            obs_values.append(str(s["obs"]).lower())
    lits = sorted({n.value for n in ast.walk(ast.parse(sk["code"])) if isinstance(n, ast.Constant)
                   and isinstance(n.value, str) and len(n.value.strip()) >= 4})
    flagged = []
    for lit in lits:
        low = lit.lower().strip()
        if "/" in low or "{" in low or low in keys or low.startswith(("http", "select ")):
            continue
        if low in arg_text or low in search_text or low in ("post", "get", "true", "false"):
            continue  # agent-authored text, documented vocabulary, or syntax
        if any(low in v for v in obs_values):
            flagged.append(lit)
    print(f"{name}: {len(flagged)} literal(s) copied from source-instance observations: {flagged}")
