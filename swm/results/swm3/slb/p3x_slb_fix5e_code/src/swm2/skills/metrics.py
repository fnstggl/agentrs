"""Measurement of skill use: who executed the environment actions of an episode, and what became of each skill call.

``episode_metrics(ep)`` reads only the episode record of ``swm2.runtime.loop`` (transitions with their ``source``,
the executor's tool calls, the skills plugin's logged events, usage) -- it needs no skills component, so the same
numbers exist for a run without skills. ``SWMv2.run_task`` stores it as ``trace["skills"]`` / ``rec["skills"]``;
runners copy ``flat(...)`` into their rows.

    own_actions            environment actions the executor called itself (source "llm")
    skill_actions          environment actions executed inside skills (source "skill:<name>"), also per skill
    probe_actions          reads made by the enforcement layer to check pre / postconditions and read-backs
                           (source "probe:*"): neither the executor's nor the skill's work
    env_actions            own + skill + probe: EVERY environment action of the episode -- the load on the
                           environment (audit-3 F3: "own actions" alone is neither this nor the executor's effort)
    tool_calls             the executor's tool calls of any kind (environment tools, skill tools, lookup tools): its
                           effort in calls; a skill call counts once however many actions the skill runs
    skill_share            skill_actions / (own_actions + skill_actions)
    invocations            attempted / refused_precondition / refused_other / succeeded / postcondition_failed /
                           failed_other / unverified  (succeeded = ran and its postconditions were checked TRUE)
    turns, prompt_tokens, completion_tokens, cost_usd      the executor's

``curve(rows, block=...)`` and ``render(...)`` print the "own actions fall while skill-run actions rise" table per
block of a stream; ``library_series(events)`` gives the library size by state over time from the component's event
log. Command line: ``python -m swm2.skills.metrics --rows <rows.jsonl> [--events <skills/events.jsonl>] [--block N]``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

TOOL_PREFIX = "skill__"
PRE_CODES = ("PRECONDITION_FALSE", "PRECONDITION_UNKNOWN")
POST_CODES = ("POSTCONDITION_FALSE", "POSTCONDITION_UNKNOWN", "INVARIANT_VIOLATED", "PARTIAL_EXECUTION",
              "READBACK_FAILED")
INVOCATION_KEYS = ("attempted", "refused_precondition", "refused_other", "succeeded", "postcondition_failed",
                   "failed_other", "unverified")


def _get(x: Any, k: str, default: Any = None) -> Any:
    return x.get(k, default) if isinstance(x, dict) else getattr(x, k, default)


def episode_metrics(ep: Any) -> dict[str, Any]:
    """Skill-use metrics of one episode (``Episode2`` or its ``as_dict()`` / a saved trace with ``transitions``,
    ``tool_calls``, ``events``)."""
    own = skill = probe = 0
    by_skill: dict[str, dict[str, int]] = {}
    for t in _get(ep, "transitions", []) or []:
        src = str(_get(t, "source", "llm") or "llm")
        if src.startswith("skill:"):
            skill += 1
            by_skill.setdefault(src[6:], {"actions": 0, "attempted": 0, "succeeded": 0})["actions"] += 1
        elif src.startswith("probe"):
            probe += 1
        else:
            own += 1
    inv = {k: 0 for k in INVOCATION_KEYS}
    refusals: dict[str, int] = {}
    surface = 0                                # tokens of the skill surface (tool descriptions + schemas + brief)
    for e in _get(ep, "events", []) or []:
        if _get(e, "plugin") == "skills" and _get(e, "kind") == "skill_surface":
            surface = int(_get(e, "tool_tokens", 0) or 0) + int(_get(e, "brief_tokens", 0) or 0)
    for c in _get(ep, "tool_calls", []) or []:
        name = str(_get(c, "name", ""))
        if name.startswith(TOOL_PREFIX):
            inv["attempted"] += 1
            by_skill.setdefault(name[len(TOOL_PREFIX):], {"actions": 0, "attempted": 0, "succeeded": 0})[
                "attempted"] += 1
    for e in _get(ep, "events", []) or []:
        if _get(e, "plugin") != "skills":
            continue
        kind = _get(e, "kind")
        if kind == "skill_rejected":
            code = str(_get(e, "code", ""))
            refusals[code] = refusals.get(code, 0) + 1
            inv["refused_precondition" if code in PRE_CODES else "refused_other"] += 1
        elif kind == "skill_use":
            failure = _get(e, "failure") or {}
            post = _get(e, "post")
            name = str(_get(e, "skill", ""))
            if _get(e, "unverified"):
                inv["unverified"] += 1
            elif failure:
                inv["postcondition_failed" if str(failure.get("code")) in POST_CODES else "failed_other"] += 1
            elif _get(e, "ok") and post in ("TRUE", None) and _get(e, "readbacks_hold") is not False \
                    and not _get(e, "contract_violations"):
                inv["succeeded"] += 1
                by_skill.setdefault(name, {"actions": 0, "attempted": 0, "succeeded": 0})["succeeded"] += 1
            else:
                inv["failed_other"] += 1
    usage = _get(ep, "usage", None)
    u = usage.as_dict() if hasattr(usage, "as_dict") else (usage or {})
    total = own + skill
    return {"own_actions": own, "skill_actions": skill, "probe_actions": probe,
            "env_actions": own + skill + probe, "tool_calls": len(_get(ep, "tool_calls", []) or []),
            "skill_share": round(skill / total, 4) if total else 0.0, "invocations": inv, "refusals": refusals,
            "by_skill": by_skill, "skills_used": sorted(k for k, v in by_skill.items() if v["actions"]),
            "surface_tokens": surface,
            "turns": int(_get(ep, "n_turns", _get(ep, "turns", 0)) or 0),
            "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(u.get("completion_tokens", 0) or 0),
            "cost_usd": float(u.get("cost_usd", 0.0) or 0.0)}


def flat(m: dict[str, Any] | None) -> dict[str, Any]:
    """The row fields of a runner (flat, stable names)."""
    m = m or {}
    inv = m.get("invocations") or {}
    return {"own_actions": m.get("own_actions"), "skill_actions": m.get("skill_actions"),
            "probe_actions": m.get("probe_actions"), "skill_share": m.get("skill_share"),
            "env_actions": m.get("env_actions"), "exec_tool_calls": m.get("tool_calls"),
            **{f"skill_{k}": inv.get(k, 0) for k in INVOCATION_KEYS},
            "skills_used": m.get("skills_used") or [], "skill_surface_tokens": m.get("surface_tokens", 0),
            "exec_turns": m.get("turns"),
            "exec_prompt_tokens": m.get("prompt_tokens"), "exec_completion_tokens": m.get("completion_tokens"),
            "exec_cost_usd": m.get("cost_usd")}


# ---------------------------------------------------------------------------------------------------- the curve
def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def curve(rows: Iterable[dict[str, Any]], *, block: int = 10) -> list[dict[str, Any]]:
    """Per block of ``block`` consecutive rows (stream order as given): mean own / skill / probe actions per task,
    the share of actions run by skills, invocations, executor turns, prompt tokens, cost per task (all roles when
    the row has ``usage``, else the executor's), mean score."""
    rows = [r for r in rows if r.get("own_actions") is not None]
    out = []
    for i in range(0, len(rows), max(1, block)):
        rs = rows[i:i + block]
        own = sum(r["own_actions"] for r in rs)
        sk = sum(r.get("skill_actions") or 0 for r in rs)

        def cost(r: dict[str, Any]) -> float:
            u = r.get("usage")
            if isinstance(u, dict) and u:
                return sum(float(v.get("cost_usd", 0.0)) for k, v in u.items() if k != "learner_total")
            return float(r.get("exec_cost_usd") or 0.0)
        out.append({"block": i // max(1, block), "tasks": f"{i + 1}-{i + len(rs)}", "n": len(rs),
                    "own_actions": _mean([r["own_actions"] for r in rs]),
                    "skill_actions": _mean([r.get("skill_actions") or 0 for r in rs]),
                    "probe_actions": _mean([r.get("probe_actions") or 0 for r in rs]),
                    "env_actions": _mean([r.get("env_actions") or 0 for r in rs]),
                    "tool_calls": _mean([r.get("exec_tool_calls") or 0 for r in rs]),
                    "skill_share": round(sk / (own + sk), 3) if own + sk else 0.0,
                    "tasks_using_skills": sum(1 for r in rs if (r.get("skill_actions") or 0) > 0),
                    **{k: sum(int(r.get(f"skill_{k}") or 0) for r in rs) for k in INVOCATION_KEYS},
                    "turns": _mean([r.get("exec_turns") or 0 for r in rs]),
                    "prompt_tokens": _mean([r.get("exec_prompt_tokens") or 0 for r in rs]),
                    "cost_per_task": round(sum(cost(r) for r in rs) / len(rs), 5),
                    "score": _mean([float(r["score"]) for r in rs if r.get("score") is not None])})
    return out


def library_series(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Library size by state after each automatic acquisition job (``auto_job`` events of the component log)."""
    out = []
    for e in events:
        if e.get("kind") == "auto_job" and isinstance(e.get("library"), dict):
            out.append({"episode": e.get("episode"), **e["library"], "job_cost_usd": e.get("cost_usd", 0.0),
                        "synthesized": len(e.get("synthesized") or []), "admitted": len(e.get("admitted") or []),
                        "parked": len(e.get("parked") or [])})
    return out


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "(no rows)"
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    lines = ["  ".join(c.ljust(w[c]) for c in cols)]
    lines += ["  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def render(rows: list[dict[str, Any]], *, block: int = 10, events: list[dict[str, Any]] | None = None,
           every: int = 5) -> str:
    cv = curve(rows, block=block)
    parts = [f"OWN vs SKILL-RUN ENVIRONMENT ACTIONS per task, blocks of {block} tasks in stream order",
             _table(cv, ["tasks", "n", "own_actions", "skill_actions", "probe_actions", "env_actions", "tool_calls",
                         "skill_share",
                         "tasks_using_skills", "attempted", "succeeded", "refused_precondition", "refused_other",
                         "postcondition_failed", "failed_other", "turns", "prompt_tokens", "cost_per_task", "score"])]
    if events is not None:
        lib = library_series(events)
        shown = [x for i, x in enumerate(lib) if i % max(1, every) == every - 1 or i == len(lib) - 1]
        parts += ["", f"SKILL LIBRARY SIZE BY STATE (after every {every}th acquisition job)",
                  _table(shown, ["episode", "candidate", "admitted_L1", "admitted_L2", "trusted", "suspect",
                                 "retired", "executable"])]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, nargs="+", help="JSONL rows with the flat() fields, in stream order")
    ap.add_argument("--events", default="", help="<system root>/skills/events.jsonl")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = [json.loads(x) for p in a.rows for x in Path(p).read_text().splitlines() if x.strip()]
    events = [json.loads(x) for x in Path(a.events).read_text().splitlines() if x.strip()] if a.events else None
    if a.json:
        print(json.dumps({"curve": curve(rows, block=a.block),
                          "library": library_series(events) if events is not None else None}, indent=1))
    else:
        print(render(rows, block=a.block, events=events))
    return 0


__all__ = ["episode_metrics", "flat", "curve", "library_series", "render", "INVOCATION_KEYS", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
