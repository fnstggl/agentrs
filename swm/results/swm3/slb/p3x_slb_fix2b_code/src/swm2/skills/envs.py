"""What the skill pipeline needs from an environment (``SkillEnv``), and a generic base.

``release(env)`` frees an instance that ``make`` created (worlds that hold a process or files); adapters that do not
subclass ``BaseSkillEnv`` may omit it (``release_env`` then falls back to ``env.close()`` when present).

Everything here is agent-visible except the two ``audit_*`` methods: they read privileged harness state and exist
only for the AUDIT CHANNEL (admission.AuditLog). No admission decision may read them (design rule 3, diagnosis
§4.0; ARCHITECTURE_V2 principle 2).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable, Protocol

from .catalogue import Catalogue

ExecuteFn = Callable[[str, dict], "tuple[bool, Any]"]


@dataclasses.dataclass
class ReadbackProbe:
    """One agent-visible read that should show a write's effect (diagnosis §2.4). Run by the PARENT (never by
    the skill), through the agent's own action interface, after the skill ran."""
    id: str
    action: str
    args: dict[str, Any]
    description: str
    predicate: Callable[[bool, str], bool] = dataclasses.field(repr=False, default=lambda ok, obs: ok)

    def run(self, execute: ExecuteFn) -> dict[str, Any]:
        ok, obs = execute(self.action, dict(self.args))
        obs = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        try:
            holds = bool(self.predicate(bool(ok), obs))
        except Exception as e:  # noqa: BLE001 -- a probe bug is a failed probe
            holds = False
            obs = f"probe error {type(e).__name__}: {e}"
        return {"probe": self.id, "description": self.description, "read": f"{self.action} {self.args}"[:200],
                "ok": bool(ok), "holds": holds, "obs_head": obs[:200]}


class SkillEnv(Protocol):
    name: str
    fetch_tool: str | None

    def make(self, instance_ref: str) -> tuple[Any, Any]: ...            # (env with .execute, swm.agent.Task)
    def catalogue(self) -> Catalogue: ...
    def action_key(self, action: str, args: dict[str, Any]) -> str: ...
    def is_write(self, action: str, args: dict[str, Any]) -> bool: ...
    def normalize_request(self, action: str, args: dict[str, Any]) -> dict[str, Any]: ...
    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]: ...
    def has_readback(self, catalogue_id: str) -> bool: ...
    def instruction(self, instance_ref: str) -> str: ...
    def tool_names(self) -> list[str]: ...
    def release(self, env: Any) -> None: ...                            # free an instance made by ``make``
    def audit_snapshot(self, env: Any) -> Any: ...                      # AUDIT ONLY
    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]: ...  # AUDIT ONLY


def _canon(x: Any) -> Any:
    if isinstance(x, str):
        s = x.strip()
        if s[:1] in "{[":
            try:
                return _canon(json.loads(s))
            except ValueError:
                return x
        return x
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


class BaseSkillEnv:
    """Defaults for an environment whose actions are plain tools (no HTTP fetch tool)."""
    name = "env"
    fetch_tool: str | None = None
    write_tools: tuple[str, ...] = ()

    def catalogue(self) -> Catalogue:  # pragma: no cover - subclasses provide one
        raise NotImplementedError

    def action_key(self, action: str, args: dict[str, Any]) -> str:
        return action

    def is_write(self, action: str, args: dict[str, Any]) -> bool:
        return action in self.write_tools

    def normalize_request(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"key": self.action_key(action, args), "action": action, "args": _canon(dict(args))}

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        return []

    def has_readback(self, catalogue_id: str) -> bool:
        return False

    def instruction(self, instance_ref: str) -> str:
        env, task = self.make(instance_ref)
        try:
            return task.instruction  # type: ignore[attr-defined]
        finally:
            self.release(env)

    def release(self, env: Any) -> None:
        """Free an instance made by ``make`` (the Validator calls it after every case, audit and re-execution;
        AppWorld runs one world per process). Default: ``env.close()`` when the instance has one."""
        close = getattr(env, "close", None)
        if callable(close):
            close()

    def tool_names(self) -> list[str]:
        return [e.id.split(":", 1)[1] for e in self.catalogue().entries if e.id.startswith("tool:")]

    def audit_snapshot(self, env: Any) -> Any:
        return None

    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]:
        return {}


def release_env(adapter: Any, env: Any) -> None:
    """``adapter.release(env)``, or ``env.close()`` for an adapter without the hook; never raises."""
    try:
        rel = getattr(adapter, "release", None)
        if callable(rel):
            rel(env)
            return
        close = getattr(env, "close", None)
        if callable(close):
            close()
    except Exception:  # noqa: BLE001 -- cleanup must not change a verdict
        pass


__all__ = ["ReadbackProbe", "SkillEnv", "BaseSkillEnv", "ExecuteFn", "release_env"]
