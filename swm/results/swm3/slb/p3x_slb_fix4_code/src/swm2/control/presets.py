"""Evaluation presets, in one place. Each is a function returning a ``Preset``: an ``SWMConfig``, the keyword
arguments ``SWMv2`` needs besides it (``skills``), the preset it is derived from and the EXACT set of differences
(``changes``; ``control.<option>`` for controller options) -- ``diff(a, b)`` recomputes them, and the tests assert
that the two agree.

    R0  plain agent: no knowledge, no world model, no map, no skills, no learning
    R1  R0 + conventional persistent memory notes (one learner call per task appends free text; whole file in prompt)
    R2  three-component SWM: structural map (learned) + knowledge repository incl. experiences + skills, served by
        the controller with online context, fixed simple weights, no learned utility, no predictor
    R3  R2 + the predictive world model on the executor side (L0/L1 notes, wm_predict, prediction items)
    R4  R2 + adaptive utilization (per-item utility statistics learned and used in the score)
    R5  R2 + map planning (multi-step routes) and skill-composition hints
    R6  placeholder for the best combination (currently identical to R2)

Diagnostic arms (all derived from R2 unless noted): ``no_retrieval`` (learned store, nothing served),
``irrelevant_context`` (the selection replaced by out-of-scope items of the same length), ``direct_no_lookup``
(relevant items injected, no lookup tool), ``procedures_only`` (abstract procedures only), ``trajectories_only``
(raw trajectory excerpts only), ``skills_only`` (R0 + skills).

``common`` keyword arguments (e.g. ``max_turns=20``) are applied to every preset alike and are not differences."""
from __future__ import annotations

import dataclasses
from typing import Any, Callable

from swm2.core.system import SWMConfig

NO_NOTES = 1e9  # WMPlugin note threshold in bits that no surprise reaches: the world model learns, says nothing


@dataclasses.dataclass
class Preset:
    name: str
    config: SWMConfig
    notes: str
    base: str | None                 # the preset it is derived from (None: derived from SWMConfig defaults)
    changes: dict[str, Any]          # exactly what differs from the base preset's config
    system: dict[str, Any]           # keyword arguments for SWMv2 besides the config (skills=...)
    placeholder: bool = False

    def make(self, root: Any, **llms: Any) -> Any:
        from swm2.core.system import SWMv2  # noqa: PLC0415
        return SWMv2(root, self.config, **{**self.system, **llms})


def flat(cfg: SWMConfig) -> dict[str, Any]:
    d = dataclasses.asdict(cfg)
    ctl = d.pop("control") or {}
    d.update({f"control.{k}": (list(v) if isinstance(v, tuple) else v) for k, v in ctl.items()})
    return d


def diff(a: SWMConfig, b: SWMConfig) -> dict[str, Any]:
    """Fields of ``b`` that differ from ``a`` (``control.<k>`` for controller options; an option absent on one side
    is compared with ``None``)."""
    fa, fb = flat(a), flat(b)
    return {k: fb.get(k) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def _apply(cfg: SWMConfig, changes: dict[str, Any]) -> SWMConfig:
    top = {k: v for k, v in changes.items() if not k.startswith("control.")}
    ctl = {**cfg.control, **{k[8:]: v for k, v in changes.items() if k.startswith("control.")}}
    return dataclasses.replace(cfg, **top, control=ctl)


def _derive(name: str, base: Preset | None, changes: dict[str, Any], notes: str, *, system: dict[str, Any] | None = None,
            common: dict[str, Any] | None = None, placeholder: bool = False) -> Preset:
    start = base.config if base is not None else dataclasses.replace(SWMConfig(), **(common or {}))
    return Preset(name, _apply(start, changes), notes, base.name if base is not None else None, dict(changes),
                  dict(system if system is not None else (base.system if base is not None else {})), placeholder)


# ------------------------------------------------------------------------------------------------ main arms
def R0(**common: Any) -> Preset:
    return _derive("R0", None, {"use_knowledge_plugin": False, "use_wm_plugin": False, "wm_predict_tool": False,
                                "l2": False, "l3_every": 0, "procedures": False, "experience_pipeline": False},
                   "Plain agent: task prompt and environment tools only; nothing is learned or stored.",
                   system={"skills": None}, common=common)


def R1(**common: Any) -> Preset:
    return _derive("R1", R0(**common), {"notes_memory": True},
                   "R0 + conventional notes: after each task one learner call appends free text to notes.md; the "
                   "file, cut to notes_tokens, is in the next task's prompt. Needs a learner LLM.")


def R2(**common: Any) -> Preset:
    return _derive("R2", None, {"controller": True, "online_context": True, "smap_learn": True,
                                "wm_predict_tool": False, "note_bits": NO_NOTES, "l1": False,
                                "control.use_utility": False, "control.learn_utility": False},
                   "Three-component SWM: the structural map learns online (smap_learn), the knowledge repository "
                   "is written by L0/L2/L3 and the experience pipeline, skills are on; the controller serves all of "
                   "it with fixed weights and online context. The world model still learns in the background (it "
                   "feeds L2) but shows the executor nothing: no notes, no L1, no wm_predict.",
                   system={"skills": "auto"}, common=common)


def R3(**common: Any) -> Preset:
    return _derive("R3", R2(**common), {"wm_predict_tool": True, "note_bits": 2.0, "l1": None,
                                        "control.predictions": True},
                   "R2 + predictive world model: L0 surprise notes and L1 (engine default), the wm_predict tool, and "
                   "prediction items from the controller. The executor has two on-demand tools here.")


def R4(**common: Any) -> Preset:
    return _derive("R4", R2(**common), {"control.use_utility": True, "control.learn_utility": True},
                   "R2 + adaptive utilization: per-item shown/followed/outcome statistics are updated after every "
                   "learning episode and enter the score (conservative prior; quarantine-review flags).")


def R5(**common: Any) -> Preset:
    return _derive("R5", R2(**common), {"control.map_planning": True, "control.skill_hints": True},
                   "R2 + map planning and skill composition hooks: map items are multi-step routes with parameter "
                   "sources, and admitted skill tools that fit the task are pointed at.")


def R6(**common: Any) -> Preset:
    return _derive("R6", R2(**common), {}, "Placeholder for the best combination found by R2-R5; identical to R2 "
                   "until that is decided.", placeholder=True)


# ------------------------------------------------------------------------------------------------ diagnostic arms
def no_retrieval(**common: Any) -> Preset:
    return _derive("no_retrieval", R2(**common), {"control.serve": False},
                   "Learned store with retrieval disabled: the controller selects and logs, injects nothing and "
                   "offers no tool; learning is unchanged.")


def irrelevant_context(**common: Any) -> Preset:
    return _derive("irrelevant_context", R2(**common), {"control.decoy": True, "control.lookup_tool": False},
                   "Irrelevant but length-matched context: whatever the controller would inject is replaced by "
                   "items from other scopes with the same token count; no lookup tool.")


def direct_no_lookup(**common: Any) -> Preset:
    return _derive("direct_no_lookup", R2(**common), {"control.lookup_tool": False},
                   "Relevant knowledge injected directly; the recall tool is never offered.")


def procedures_only(**common: Any) -> Preset:
    return _derive("procedures_only", R2(**common), {"control.kinds": ["procedure"], "control.plan_detail": "abstract",
                                                     "control.plan_reminders": False},
                   "Abstract procedures only: operations in order with argument names, no values, no slots; no "
                   "other kind of item, no step reminders.")


def trajectories_only(**common: Any) -> Preset:
    return _derive("trajectories_only", R2(**common), {"control.kinds": ["trajectory"]},
                   "Raw trajectory excerpts only: the recorded calls and result heads of the most similar "
                   "full-score run, concrete values included.")


def skills_only(**common: Any) -> Preset:
    return _derive("skills_only", R0(**common), {}, "Skills only: R0 with the skills component (its tools, its "
                   "post-task capture); no knowledge, map or controller. Differs from R0 in SWMv2(skills='auto').",
                   system={"skills": "auto"})


MAIN: dict[str, Callable[..., Preset]] = {"R0": R0, "R1": R1, "R2": R2, "R3": R3, "R4": R4, "R5": R5, "R6": R6}
DIAGNOSTIC: dict[str, Callable[..., Preset]] = {
    "no_retrieval": no_retrieval, "irrelevant_context": irrelevant_context, "direct_no_lookup": direct_no_lookup,
    "procedures_only": procedures_only, "trajectories_only": trajectories_only, "skills_only": skills_only}
ALL = {**MAIN, **DIAGNOSTIC}


def get(name: str, **common: Any) -> Preset:
    if name not in ALL:
        raise KeyError(f"unknown preset {name!r}; one of {', '.join(ALL)}")
    return ALL[name](**common)


__all__ = ["ALL", "DIAGNOSTIC", "MAIN", "NO_NOTES", "Preset", "R0", "R1", "R2", "R3", "R4", "R5", "R6", "diff",
           "direct_no_lookup", "flat", "get", "irrelevant_context", "no_retrieval", "procedures_only",
           "skills_only", "trajectories_only"]
