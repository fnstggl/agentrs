"""Audit round 2, item 5 (utilization controller / online context / presets): shared helpers.

Re-uses the component's own fixtures (tests/swm2/control/ctl_helpers.py: toy three-service workspace, scripted
executors, the real experience pipeline). No LLM, no API."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
CTL = HERE.parent / "control"
for p in (str(SRC), str(CTL)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ctl_helpers import (CRM, INSTRUCTION, SCOPE, Script, Store, Workspace, WorkspaceDev, call, chat_run,  # noqa: E402
                         mail_run, seed_system)
from swm.agent import Task  # noqa: E402
from swm2.control import ControlConfig, Controller  # noqa: E402
from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.runtime.loop import CONTEXT_HEADER, SYSTEM_BASE, run_task  # noqa: E402

TASK = Task(id="t1", instruction=INSTRUCTION.format(name="Acme"))
R2ISH = {"l3_every": 0, "use_knowledge_plugin": False, "wm_predict_tool": False, "smap_learn": True,
         "controller": True, "online_context": True, "note_bits": 1e9}
QUOTE_NO_ACCOUNT = call("POST", f"{CRM}/quotes", discount=15)  # fails: "Missing required field: account_id"


def audit2_seeded(root, *extra):
    root.mkdir(parents=True, exist_ok=True)
    return Store(root).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"), *extra)


def audit2_run(root, repo, script, *, cfg=None, env=None, max_turns=8, episode="ws:t1", finish=True, plugins=(), **kw):
    env = env or Workspace()
    c = Controller(root, repo, SCOPE, cfg=cfg or ControlConfig(), episode=episode, **kw)
    ep, _ = run_task(script, env, TASK, list(plugins) + [c], online_context=True, max_turns=max_turns)
    if finish:
        c.finish(env.score(), env.score() >= 1.0)
    return c, ep, env


def audit2_notes(ep):
    """Text the loop appended under the context header, per message that carries one."""
    return [m["content"].split(CONTEXT_HEADER, 1)[1] for m in ep.messages
            if m["role"] in ("tool", "user") and CONTEXT_HEADER in str(m["content"])]


def audit2_tool_outputs(ep):
    return [m["content"] for m in ep.messages if m["role"] == "tool"]


def audit2_seed_root(tmp_path, name="seed"):
    root = tmp_path / name
    seed_system(root)
    return root


def audit2_load(seed_root, tmp_path, name, executor, **cfg):
    root = tmp_path / name
    shutil.copytree(seed_root, root)
    return SWMv2.load(root, config=SWMConfig(**{**R2ISH, **cfg}), executor_llm=executor, is_read=WorkspaceDev.is_read)


def audit2_preset_run(name, root, steps, ref="quote-acme"):
    from swm2.control import presets
    p = presets.get(name, l3_every=0) if name not in ("R0", "R1", "skills_only") else presets.get(name)
    sc = Script(list(steps))
    swm = SWMv2(root, p.config, executor_llm=sc, is_read=WorkspaceDev.is_read, **p.system)
    rec = swm.step(WorkspaceDev(), ref)
    swm.close()
    return sc, rec


__all__ = ["CONTEXT_HEADER", "QUOTE_NO_ACCOUNT", "R2ISH", "SYSTEM_BASE", "TASK", "audit2_load", "audit2_notes",
           "audit2_preset_run", "audit2_run", "audit2_seed_root", "audit2_seeded", "audit2_tool_outputs"]
