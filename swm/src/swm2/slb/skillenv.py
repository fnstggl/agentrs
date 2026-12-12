"""Skill-environment adapter for ``swm2.envs.slb.SLBDev`` (``SkillsComponent.bind(..., adapter=SLBSkillEnv(dev))``).

* Writes: every offered tool that is not a read by the name-prefix rule, ``finish`` excluded. ``finish`` is never a
  skill action: it ends the episode and stays with the executor (a skill that called it would end the task from
  inside a tool call).
* Fresh instances: ``make(ref)`` builds a new copy of an already SERVED task (``SLBDev.fresh``); a test-set ref is
  refused. The validation ladder executes candidate skills on such copies and judges them by agent-visible
  read-backs only -- the verifier is never called from here, so no score is obtained for a re-run. (Re-running served
  tasks is still something a deployed agent could not do: reported as a protocol deviation of the skills component.)
* Read-back (agent-visible): a decision tool with a ``<x>_id`` argument is read back through ``get_<x>_details`` when
  that tool is offered: the record's ``status`` must have left ``pending`` (the observation every agent sees after
  its own decision). Other writes have no read-back here.
* ``audit_*``: no privileged state is read (``None`` / ``{}``).
"""
from __future__ import annotations

import json
from typing import Any

from swm2.envs.slb import FINISH, SLBDev, slb_is_read
from swm2.skills.catalogue import tool_catalogue
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe


class TestRefRefused(PermissionError):
    __test__ = False


def _left_pending(ok: bool, obs: str) -> bool:
    try:
        st = json.loads(obs).get("status")
    except (ValueError, AttributeError):
        return False
    return bool(ok) and isinstance(st, str) and st != "pending"


class SLBSkillEnv(BaseSkillEnv):
    name = "slb"
    fetch_tool = None

    def __init__(self, dev: SLBDev) -> None:
        self.dev = dev
        self._names = dev.tool_names()
        self.write_tools = tuple(n for n in self._names if n != FINISH and not slb_is_read(n))
        env, _ = dev.fresh(dev.serving_refs()[0])
        self._schemas = [s for s in env.tool_schemas() if s["function"]["name"] != FINISH]

    def make(self, instance_ref: str) -> tuple[Any, Any]:
        if self.dev.eval_meta(instance_ref)["phase"] != "serving":
            raise TestRefRefused(f"{instance_ref!r} is a test-set task: skills are never run on test tasks")
        return self.dev.fresh(instance_ref)

    def catalogue(self):
        return tool_catalogue(self._schemas, writes=self.write_tools)

    def _reader(self, args: dict[str, Any]) -> tuple[str, str] | None:
        for k in args or {}:
            if k.endswith("_id") and f"get_{k[:-3]}_details" in self._names:
                return f"get_{k[:-3]}_details", k
        return None

    def has_readback(self, catalogue_id: str) -> bool:
        name = catalogue_id.split(":", 1)[-1]
        spec = next((s for s in self._schemas if s["function"]["name"] == name), None)
        if spec is None or name not in self.write_tools:
            return False
        props = (spec["function"].get("parameters") or {}).get("properties") or {}
        return self._reader(props) is not None

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        if action not in self.write_tools:
            return []
        r = self._reader(args)
        if r is None or not (args or {}).get(r[1]):
            return []
        tool, key = r
        return [ReadbackProbe(f"slb.{action}:{args[key]}", tool, {key: args[key]},
                              f"{tool} shows {args[key]} no longer pending", _left_pending)]


__all__ = ["SLBSkillEnv", "TestRefRefused"]
