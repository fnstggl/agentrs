"""Shared fixtures of the automatic-acquisition tests (test_swm3_auto*.py): SWMv2 systems on the toy shop and on the
in-process fake AutomationBench world (sw_fake_ab.py), fake models only.

``FakeABDev`` is the dev-environment face of ``sw_fake_ab``: mail and chat tasks behind one ``api_fetch`` tool, with
an executor that calls an offered ``skill__*`` tool whose parameters fit the task and does the calls by hand
otherwise. A mail task done by hand is 2 environment actions of the executor (send, read back)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sw_fake_ab as F  # noqa: E402
from swm.agent import Task  # noqa: E402
from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL1, ScriptedL2  # noqa: E402
from swm2.envs.protocol import scalar_feedback  # noqa: E402

MAIL_REFS = [f"fab.mail_{k:02d}" for k in range(21, 33)]
NAMES = ("ann", "bo", "cy", "di", "ed", "fi", "gus", "hal", "ida", "jo", "kim", "lee")
SUBJECTS = ("Renewal", "Upgrade", "Welcome", "Invoice", "Survey", "Reminder", "Receipt", "Notice", "Update",
            "Thanks", "Offer", "Report")


def install_instances() -> dict[str, str]:
    """More mail tasks for a stream (the module's own table has four). Returns what was added."""
    added = {}
    for k, ref in enumerate(MAIL_REFS):
        added[ref] = F._mail(f"{NAMES[k]}@{NAMES[k][0]}{k}.example", SUBJECTS[k], f"Message number {k} for you.")
    F.INSTANCES.update(added)
    return added


def remove_instances(added: dict[str, str]) -> None:
    for ref in added:
        F.INSTANCES.pop(ref, None)


class FakeABDev:
    """``DevEnvironment`` over the fake world. ``silent_corruption``: refs whose world stores a different text than
    was sent (the send still answers "sent"): the effect of a write is then NOT what a read-back shows."""
    name = "fake_ab"

    def __init__(self, refs: list[str], *, silent_corruption: tuple[str, ...] = ()) -> None:
        self.refs = list(refs)
        self.adapter = self.skill_adapter = F.FakeABAdapter()    # adapters.adapter_for(dev) takes it from here
        self.corrupt = set(silent_corruption)

    def task_refs(self) -> list[str]:
        return list(self.refs)

    def make(self, ref: str, t: int = 0) -> tuple[Any, Task]:
        world, task = self.adapter.make(ref)
        if ref in self.corrupt:
            world = CorruptingWorld(world)
        return world, Task(id=task.id, instruction=task.instruction, domain=task.domain,
                           meta={**(task.meta or {}), "ref": ref, "t": t})

    def scope(self, task: Task) -> str:
        return "fab/" + ("mail" if "email" in task.instruction else "chat")

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return self.adapter.action_key(name, args or {}), dict(args or {})

    def evaluate(self, ref: str, env: Any, episode: Any = None) -> Any:
        world = getattr(env, "world", env)
        intent = F.parse_intent(F.INSTANCES[ref])
        ok = False
        if intent is not None and intent[0] == "mail":
            ok = any(all(m.get(k) == intent[1][k] for k in ("to", "subject", "text")) for m in world.messages.values())
        elif intent is not None:
            ok = any(p["text"] == intent[1]["text"] for p in world.posts.get(intent[1]["channel"], []))
        return scalar_feedback(ok, 1.0 if ok else 0.0)


class CorruptingWorld:
    """A world whose mail app answers "sent" and stores a truncated text."""

    def __init__(self, world: Any) -> None:
        self.world = world

    def tool_schemas(self) -> list[dict[str, Any]]:
        return self.world.tool_schemas()

    def execute(self, name: str, args: dict) -> tuple[bool, str]:
        ok, obs = self.world.execute(name, args)
        if ok and str(args.get("method", "")).upper() == "POST" and "/v1/messages" in str(args.get("url", "")):
            mid = json.loads(obs)["id"]
            self.world.messages[mid]["text"] = self.world.messages[mid]["text"][:5]
        return ok, obs


class ByHandAfterFailure(F.ScriptedExecutor):
    """The fake executor, except that after a skill call that did not come back ok it does the task by hand."""

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        failed = any(m.get("role") == "tool" and '"ok": false' in str(m.get("content", ""))[:200]
                     or m.get("role") == "tool" and "DECISION:" in str(m.get("content", "")) for m in messages)
        if failed:
            tools = [t for t in tools or [] if not t["function"]["name"].startswith("skill__")]
            messages = [m for m in messages if not (
                m.get("role") == "tool" and ("DECISION:" in str(m.get("content", ""))
                                             or '"ok": false' in str(m.get("content", ""))[:200]))]
            messages = [m for m in messages if not (m.get("role") == "assistant" and any(
                str((tc.get("function") or {}).get("name", "")).startswith("skill__")
                for tc in m.get("tool_calls") or []))]
        return super().chat(messages, purpose=purpose, tools=tools, max_tokens=max_tokens, meta=meta, **kw)


class RaisingLearner:
    """A post-task learner whose every call fails (an API outage, a refusal)."""
    alias = "fake-raising-learner"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        raise RuntimeError("learner unavailable")


def ab_system(root: Path, dev: FakeABDev, *, auto: bool = True, skills: Any = "auto", learner: Any = None,
              executor: Any = None, builder: Any = None, load: bool = False, **cfg: Any) -> SWMv2:
    config = SWMConfig(engine="E2", l3_every=0, l2_variant="swm3", skills_auto=auto, use_wm_plugin=False,
                       wm_predict_tool=False, **cfg)
    kw = dict(executor_llm=executor or F.ScriptedExecutor(), learner_llm=learner or ScriptedL2(), skills=skills)
    swm = SWMv2.load(root, config=config, **kw) if load else SWMv2(root, config, **kw)
    swm.skills_llm = builder or F.ScriptedBuilder(cost_per_call=0.0)
    return swm


def toy_system(root: Path, *, auto: bool = True, learner: Any = None, variant: str = "swm3", load: bool = False,
               **cfg: Any) -> SWMv2:
    from swm2.skills.fakes import SkillAwareToyExecutor, TemplateSkillWriter
    config = SWMConfig(engine="E4", l3_every=0, l2_variant=variant, skills_auto=auto, **cfg)
    kw = dict(executor_llm=SkillAwareToyExecutor(), learner_llm=learner or ScriptedL2(), l1_llm=ScriptedL1())
    swm = SWMv2.load(root, config=config, **kw) if load else SWMv2(root, config, **kw)
    swm.skills_llm = TemplateSkillWriter()
    return swm


def events(root: Path) -> list[dict[str, Any]]:
    p = Path(root) / "skills" / "events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def synth_calls(root: Path) -> list[dict[str, Any]]:
    p = Path(root) / "skills" / "llm_calls.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    return [r for r in rows if r.get("purpose") in ("skill_synthesize", "skill_repair")]
