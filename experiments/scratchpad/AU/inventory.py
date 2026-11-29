import sys, json, tempfile, os
sys.path.insert(0, "/workspace/camlive/cam_live/src")
sys.path.insert(0, "/workspace/camlive/cam_live/tests/harness/env")
from cam_live.contracts import TaskSpec
from cam_live.harness.service import build_environment
from eb_support import GrantPolicy
tmp = tempfile.mkdtemp(dir=".")
site = os.path.join(tmp, "site"); os.makedirs(site)
t = TaskSpec("inv", "inventory", resources={"owned_sites": [{"name": "site", "root": site}],
             "discord": {"guild_id": "123456789012345678", "token_secret": "discord_bot_token"}}, mode="staging")
env = build_environment(os.path.join(tmp, "run"), GrantPolicy(), compose="all", task=t, browser=bool(int(sys.argv[1]) if len(sys.argv)>1 else 0))
try:
    for x in env.discover_tools():
        print(f"{x.name:40s} {x.modality:18s} avail={x.available} :: {(x.description or '')[:150]!r}" + ("" if x.available else f" WHY={x.unavailable_reason[:100]!r}"))
finally:
    env.close()
