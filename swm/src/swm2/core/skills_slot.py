"""The skills slot of SWM v2 (ARCHITECTURE_V2 §6). ``swm2.skills`` is built in parallel by the skills team; until it
lands the system runs with ``NullSkills`` and picks the real component up through ``load_skills``.

Contract a skills component must meet (duck-typed; every method is optional except ``name``):

* ``name: str``
* ``plugin(task) -> BasePlugin | None``      executor-side plugin (``SkillsPlugin``): ``skill_<name>`` tools for
                                             admitted, applicable skills; every primitive action a skill takes goes
                                             through ``ctx.execute(..., source="skill:<name>")``
* ``learner_tools(lc) -> list[ToolSpec]``    L2 learner tools (``skill_candidates``, ``skill_synthesize``,
                                             ``skill_admit``, ``skill_repair``, ``skill_status``); ``lc`` is the
                                             ``swm2.learner.tools.LearnContext`` (repo, wm, evidence resolver, t,
                                             episode id, scope, level)
* ``on_episode(episode, feedback, *, episode_id, env_name, dev) -> None``  post-task capture (traces for discovery)
* ``regress() -> dict``                      L3 hook: re-run every admitted skill's regression cases
* ``save(directory) / load(directory)``      persistence inside the system checkpoint (``<root>/ckpt/skills``)
* ``digest() -> str``                        stable digest of the admitted skill set (criterion I)
* ``status() -> dict``                       counts by status, for reports (criteria C, D)

``load_skills(spec)`` accepts a component, a factory ``f(root) -> component``, ``"auto"`` (use
``swm2.skills.make_component(root)`` if the skills package provides it, else ``NullSkills``) or ``None``.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any


class NullSkills:
    """No skills: every hook is a no-op. Reports say so explicitly instead of claiming a result."""

    name = "null"

    def plugin(self, task: Any) -> Any:
        return None

    def learner_tools(self, lc: Any) -> list[Any]:
        return []

    def on_episode(self, episode: Any, feedback: Any, **kw: Any) -> None:
        return None

    def regress(self) -> dict[str, Any]:
        return {"component": self.name, "regressed": 0, "note": "skills slot empty (swm2.skills not integrated yet)"}

    def save(self, directory: str | Path) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "NULL").write_text("no skills component\n")

    def load(self, directory: str | Path) -> None:
        return None

    def digest(self) -> str:
        return hashlib.sha256(b"null-skills").hexdigest()[:16]

    def status(self) -> dict[str, Any]:
        return {"component": self.name, "admitted": 0, "candidates": 0}


def load_skills(spec: Any, root: str | Path) -> Any:
    if spec is None:
        return NullSkills()
    if spec == "auto":
        try:
            mod = importlib.import_module("swm2.skills")
        except Exception:  # noqa: BLE001 -- the package may be half-built; the slot stays empty
            return NullSkills()
        factory = getattr(mod, "make_component", None)
        if callable(factory):
            try:
                return factory(Path(root))
            except Exception:  # noqa: BLE001
                return NullSkills()
        return NullSkills()
    if callable(spec) and not hasattr(spec, "name"):
        return spec(Path(root))
    return spec


def call(component: Any, method: str, *args: Any, default: Any = None, **kw: Any) -> Any:
    fn = getattr(component, method, None)
    return fn(*args, **kw) if callable(fn) else default
