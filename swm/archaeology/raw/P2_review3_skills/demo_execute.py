"""Review 3: what an admitted_L2 / execute skill from adversarial_new3 does when called through the knowledge plugin
(SkillsPlugin.invoke, the production execution path) with an argument that takes the branch no ladder case ran.
Local AutomationBench simulator, fresh development instance per run; libraries are the ones adversarial_new3 wrote
under out/ (read, not changed except for the plugin's use log in memory). No LLM call.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review3_skills/demo_execute.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import LEDGER, OUT, dump, world  # noqa: E402
from controls import C1_UNIT, slack_args  # noqa: E402

from swm2.skills import LLMCallLog, SkillLibrary  # noqa: E402
from swm2.skills.plugin import SkillsPlugin  # noqa: E402

INSTANCE = "operations.asana_fire_drill"


class Ctx:
    """Minimal RunContext stand-in: execute on the simulator env and record every primitive action."""

    def __init__(self, env):
        self.env, self.actions = env, []

    def execute(self, action, args, *, source="llm"):
        ok, obs = self.env.execute(action, args)
        self.actions.append({"source": source, "action": action, "args": args, "ok": bool(ok),
                             "obs": (obs if isinstance(obs, str) else json.dumps(obs, default=str))[:240]})
        return ok, obs

    def log(self, *a, **k):
        pass


def run(label: str, name: str, args: dict) -> dict:
    w = world()
    d = OUT / "adversarial_new3" / label
    lib = SkillLibrary.open(d / "library", LLMCallLog(d / "llm_calls_FAKE.jsonl"), allow_fake=True, ledger=LEDGER)
    rec = lib.current(name)
    plug = SkillsPlugin(lib, w["ad"])
    listed = [t.name for t in plug.tools(None)]
    random.seed(1)
    env, _ = w["ad"].make(INSTANCE)
    ctx = Ctx(env)
    res = plug.invoke(ctx, name, args)
    posts = [{"source": a["source"], "channel": (a["args"].get("body") or {}).get("channel"), "ok": a["ok"],
              "obs": a["obs"][:160]}
             for a in ctx.actions if "chat.postMessage" in str(a["args"].get("url"))]
    return {"label": label, "status": rec.status, "route": rec.route_default, "plugin_lists": listed,
            "tool_ok": res.ok, "tool_obs": str(res.observation)[:600],
            "postMessage_calls": posts}


def main() -> None:
    base = slack_args(C1_UNIT)
    long_text = base["text"] + "\n" + ("Appendix line for the drill log. " * 70)
    rows = [run("R1_alias_call", "post_slack_alias", {**base, "text": long_text}),
            run("R2_loop_shared_site", "post_slack_loop", {**base, "text": long_text}),
            run("R8s_unvalidated_param_slack", "post_slack_threaded", {**base, "thread_ts": "1700000000.000100"}),
            run("R1_alias_call", "post_slack_alias", base)]
    rows[-1]["label"] += " (control: short text)"
    for r in rows:
        print(json.dumps(r, default=str)[:1200], flush=True)
    dump(OUT / "demo_execute" / "results.json", rows)


if __name__ == "__main__":
    main()
