"""Skill-environment adapters for the SWMv2 development environments, and ``adapter_for(dev)``.

* ``ToyShopSkillEnv`` -- ``swm2.envs.toy.ToyShopDev`` (the free step-level toy; runs on it are "mechanics only, not
  evidence"). Writes: ``refund``, ``escalate``. Read-back (agent-visible): ``get_order`` shows the order's status,
  which a successful refund sets to "refunded" and a successful escalation of a delivered order sets to "escalated".
  Fresh instances: ``make(ref)`` asks the dev environment for a new copy of task ``ref`` at the adapter's current
  stream time ``t`` (the component sets it from each episode), so a regression re-run after a drift sees the drifted
  mechanics (criterion F).
* ``ab.ABSkillEnv`` -- AutomationBench DEVELOPMENT tasks only (reserved names refused inside ``make``; see ab.py).

Only the ``audit_*`` methods read privileged state (the toy's order table), and only for the audit channel.
"""
from __future__ import annotations

import json
from typing import Any

from .catalogue import tool_catalogue
from .envs import BaseSkillEnv, ReadbackProbe


def _status_is(want: str):
    def pred(ok: bool, obs: str) -> bool:
        try:
            return bool(ok) and json.loads(obs).get("status") == want
        except (ValueError, AttributeError):
            return False
    return pred


class ToyShopSkillEnv(BaseSkillEnv):
    name = "toyshop"
    fetch_tool = None
    write_tools = ("refund", "escalate")
    _READBACK = {"refund": "refunded", "escalate": "escalated"}

    def __init__(self, dev: Any, t: int = 0) -> None:
        self.dev = dev
        self.t = int(t)
        self._schemas: list[dict[str, Any]] | None = None

    def _tool_schemas(self) -> list[dict[str, Any]]:
        if self._schemas is None:
            ref = self.dev.task_refs()[0]
            env, _ = self.dev.make(ref, self.t)
            self._schemas = env.tool_schemas()
        return self._schemas

    def make(self, instance_ref: str) -> tuple[Any, Any]:
        return self.dev.make(instance_ref, self.t)

    def catalogue(self):
        return tool_catalogue(self._tool_schemas(), writes=self.write_tools)

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id.split(":", 1)[-1] in self._READBACK

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        want = self._READBACK.get(action)
        oid = (args or {}).get("order_id")
        if want is None or not oid:
            return []
        return [ReadbackProbe(f"toyshop.{action}:{oid}", "get_order", {"order_id": oid},
                              f"get_order shows order {oid} {want}", _status_is(want))]

    def audit_snapshot(self, env: Any) -> Any:            # AUDIT ONLY (privileged: the order table)
        return {"/orders": {k: dict(v) for k, v in env.orders.items()}}

    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]:
        a, b = before.get("/orders", {}), after.get("/orders", {})
        ch = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        return {"/orders": ch} if ch else {}


def adapter_for(dev: Any) -> Any:
    """The skill adapter of a dev environment (``dev.name``): toyshop -> ToyShopSkillEnv, automationbench ->
    ab.ABSkillEnv. Raises for environments without one."""
    own = getattr(dev, "skill_adapter", None)     # a dev environment may carry its own adapter
    if own is not None:
        return own
    name = str(getattr(dev, "name", ""))
    if name == "toyshop":
        return ToyShopSkillEnv(dev)
    if name in ("automationbench", "ab"):
        from .ab import ABSkillEnv
        return ABSkillEnv()
    if name == "slb" or type(dev).__name__ == "SLBDev":
        from swm2.slb.skillenv import SLBSkillEnv
        return SLBSkillEnv(dev)
    raise ValueError(f"no skill adapter for dev environment {name!r}")


__all__ = ["ToyShopSkillEnv", "adapter_for"]
