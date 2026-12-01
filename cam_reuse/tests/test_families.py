"""Families + episode runner + GRPO collection plumbing with a scripted stand-in policy (CPU, no model)."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "scripts"))

from cam_reuse.path_a.ornith_policy import Generation, OrnithPolicy


class Scripted:
    peft = False

    def __init__(self):
        self.rng = random.Random(0)

    class tok:
        @staticmethod
        def __call__(*a, **k):
            pass

    def messages(self, *a):
        return OrnithPolicy.messages(None, *a)

    def render(self, msgs, tools):
        return json.dumps(msgs)[-300:] + json.dumps([t["function"]["name"] for t in tools])

    def generate(self, prompts, **kw):
        out = []
        for p in prompts:
            names = json.loads(p[p.rindex("["):])
            if "run" in names:
                call = {"name": "run", "arguments": {"station": self.rng.choice(["S1", "S2"]), "recipe": "R1"}}
            elif "measure" in names:
                call = {"name": "measure", "arguments": {"x": 1, "y": 2}}
            else:
                call = {"name": "inspect", "arguments": {"component": "database"}}
            text = "<tool_call>" + json.dumps(call) + "</tool_call>"
            out.append(Generation(text=text, token_ids=[1, 2, 3], token_logprobs=[-0.1] * 3, prompt_tokens=5))
        return out


def test_run_episodes_all_families(tmp_path):
    from cam_reuse.envs.families import make_task
    from cam_reuse.envs.textenv import run_episodes
    from cam_reuse.experience import ExperienceStore
    tasks = [make_task("workshop", 1), make_task("mech", 2), make_task("servicelab", 3, "user login")]
    seen = []
    tasks += [make_task("workshop", 1), make_task("workshop", 1)]
    eps = run_episodes(Scripted(), tasks, adapter=False, store=ExperienceStore(tmp_path / "e.sqlite"),
                       on_decision=lambda i, p, g: seen.append(i))
    for ep, t in zip(eps, tasks):
        s = ep.summary()
        assert s["decisions"] == t.budget or s["achieved"]
        assert s["invalid"] == 0
    assert len(seen) == sum(e.summary()["decisions"] for e in eps)
