"""Traces for the map: what the agent itself saw, nothing else (new glue, round 3, Team MAP).

* ``trace_from_episode_file``: a ``SWMv2`` episode file (``<root>/episodes/epNNNN.json``, e.g. the live A/E runs
  under ``results/p2_dev/acceptance/``) -> ``swm2.skills.capture.Trace``. Read: ``ref``, ``scope``, ``instruction``
  and ``transitions`` (action, args, ok, observation, source, turn). NOT read: ``feedback``, scores, learner
  material, world-model events: the map never sees an outcome.
* ``trace_from_episode2``: a live ``swm2.runtime.Episode2`` (``capture.from_episode`` with no feedback).
* ``episode_files``: the episode files of a run directory, in episode order.

Hold-out discipline: on AutomationBench every ref must be a development task. ``load_dev_traces`` checks each ref
with ``swm2.envs.ab.is_dev`` BEFORE the transitions are read, counts a refused file and never prints its name.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from swm2.skills.capture import Trace, TraceStep, from_episode


def episode_files(run_dir: str | Path) -> list[Path]:
    d = Path(run_dir)
    d = d / "episodes" if (d / "episodes").is_dir() else d
    return sorted(d.glob("ep*.json"))


def trace_from_episode_file(path: str | Path, *, label: str = "", data: dict[str, Any] | None = None) -> tuple[Trace, str, str]:
    """-> (trace, ref, scope). ``label`` prefixes the trace id (``<label>/<evidence id>``) so runs whose episode
    numbers collide stay apart."""
    d = data if data is not None else json.loads(Path(path).read_text())
    ev = str(d.get("evidence_id") or d.get("episode") or Path(path).stem)
    tid = f"{label}/{ev}" if label else ev
    steps = [TraceStep(int(t.get("step", n)), str(t["action"]), dict(t.get("args") or {}), bool(t.get("ok")),
                       str(t.get("observation", "")), str(t.get("source", "llm")), int(t.get("turn", -1)))
             for n, t in enumerate(d.get("transitions") or [])]
    env = str((d.get("transitions") or [{}])[0].get("env", "")) if d.get("transitions") else ""
    tr = Trace(tid, env, str(d.get("ref", "")), str(d.get("instruction", "")), steps, {}, "episode-file",
               {"file": str(path)})
    return tr, str(d.get("ref", "")), str(d.get("scope", ""))


def trace_from_episode2(ep: Any, *, env_name: str, trace_id: str) -> Trace:
    """A live episode as a trace, with no feedback (``capture.from_episode``)."""
    return from_episode(ep, env_name=env_name, feedback=None, trace_id=trace_id)


def load_dev_traces(run_dirs: Iterable[tuple[str, str | Path]]) -> tuple[list[tuple[Trace, str, str]], dict[str, int]]:
    """Episode files of ``(label, run dir)`` pairs as traces, AutomationBench development tasks only. Returns
    (``[(trace, ref, scope)]``, counts). A file whose ref is not a development task is refused before its
    transitions are read and only counted."""
    from swm2.envs.ab import is_dev  # noqa: PLC0415
    out, counts = [], {"files": 0, "loaded": 0, "refused_not_dev": 0}
    for label, d in run_dirs:
        for p in episode_files(d):
            counts["files"] += 1
            data = json.loads(p.read_text())
            if not is_dev(str(data.get("ref", ""))):
                counts["refused_not_dev"] += 1
                continue
            out.append(trace_from_episode_file(p, label=label, data=data))
            counts["loaded"] += 1
    return out, counts


__all__ = ["episode_files", "trace_from_episode_file", "trace_from_episode2", "load_dev_traces"]
