"""UtilizationPlugin: a BasePlugin that instruments knowledge-to-action utilization.

Hooks into the runtime loop to call UtilizationTracker at the right moments:

* ``brief(task)``: starts the task tracker with the ids from the served package.
* ``after_action(ctx, tr)``: scans the transition's observation and args for entry ids
  (``mark_retrieved``); checks the action against each briefed entry's scope
  (``mark_applicable``); if the entry id appears in the observation, marks it followed
  (``mark_followed``).
* ``on_task_end(ctx, ep)``: closes the task (``finish_task``), writes to the JSONL log.

The plugin is a *consumer*: it reads the KnowledgePlugin's briefing package (via
``ctx.scratch["knowledge_pkg"]`` if set, else falls back to the ``pkg`` attribute on the
KnowledgePlugin in the same plugin list).  The plugin does not modify the briefing or add tools.

JSONL log location: ``<system_root>/utilization_log.jsonl`` (append mode).  The plugin
accepts ``system_root`` as a Path (or str); if ``None``, logging is in-memory only (useful
for tests).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from swm2.runtime.loop import BasePlugin, RunContext, Transition

from .checklist import action_conditioned_entries
from .tracker import UtilizationTracker

# Entry ids in the codebase follow a "word-or-hyphen" pattern, e.g. "r-login-flow", "q-003",
# "e-ep0001".  We scan observation text for bracketed ids: [some-id-here].
_ENTRY_ID_RE = re.compile(r"\[([a-z][a-z0-9\-]{1,80})\]")


def _extract_ids(text: str) -> set[str]:
    """Extract candidate entry ids from a text string (bracketed form ``[id]``)."""
    return set(_ENTRY_ID_RE.findall(text))


class UtilizationPlugin(BasePlugin):
    """Instruments knowledge-to-action utilization across a task stream.

    Parameters
    ----------
    system_root:
        Directory where the JSONL log is written.  ``None`` for in-memory only (tests).
    knowledge_plugin:
        The ``KnowledgePlugin`` instance sharing this plugin list.  If ``None``, the plugin
        tries to find it via ``ctx.scratch`` or falls back to no briefing ids.
    """

    name = "utilization"

    def __init__(self, system_root: str | Path | None = None,
                 knowledge_plugin: Any = None) -> None:
        self.system_root = Path(system_root) if system_root is not None else None
        self.knowledge_plugin = knowledge_plugin
        self.tracker = UtilizationTracker()
        self._briefed_ids: set[str] = set()
        self._repo: Any = None  # repository for action-conditioned retrieval
        self._scope: str = ""

    # ---------------------------------------------------------------------- helpers

    def _get_pkg(self, ctx: RunContext) -> Any | None:
        """Try to find the KnowledgePlugin's last-served package."""
        # Option 1: explicitly supplied at construction
        if self.knowledge_plugin is not None:
            return getattr(self.knowledge_plugin, "_last_pkg", None)
        # Option 2: stashed in ctx.scratch by the KnowledgePlugin (convention)
        return ctx.scratch.get("knowledge_pkg")

    # ---------------------------------------------------------------------- plugin hooks

    def brief(self, task: Any) -> str:
        """Start a new task; collect the briefed entry ids from the KnowledgePlugin package."""
        # We can only collect ids if we have direct access to the KnowledgePlugin object.
        # The package is retrieved inside KnowledgePlugin.brief() which runs before us in the
        # plugin list.  We store a reference and read it after the fact in after_action/on_task_end.
        # For now we start the task with an empty list; mark_retrieved calls are what populate it
        # for pull-channel entries, while the brief text ids are injected here if we can read them.
        briefed_ids: list[str] = []
        if self.knowledge_plugin is not None:
            # Peek at the trace dict (set by KnowledgePlugin.brief)
            trace = getattr(self.knowledge_plugin, "trace", {})
            pkg_info = trace.get("package", {})
            briefed_ids = list(pkg_info.get("catalog_ids", []))
            self._repo = getattr(self.knowledge_plugin, "repo", None)
            self._scope = getattr(self.knowledge_plugin, "scope", "")
        self._briefed_ids = set(briefed_ids)
        self.tracker.start_task(task.id, briefed_ids)
        return ""

    def after_action(self, ctx: RunContext, tr: Transition) -> str | None:
        """Scan the transition for entry id signals and update the tracker."""
        # 1. Ids appearing in observation text -> mark_retrieved (pull-channel entries)
        obs_ids = _extract_ids(tr.observation)
        args_text = json.dumps(tr.args, default=str)
        args_ids = _extract_ids(args_text)
        all_seen_ids = obs_ids | args_ids

        for eid in all_seen_ids:
            self.tracker.mark_retrieved(eid)

        # 2. Action-conditioned: find entries relevant to this action
        if self._repo is not None:
            target = ""
            # heuristically pull the most prominent string arg as the target
            for v in tr.args.values():
                if isinstance(v, str) and len(v) >= 2:
                    target = v
                    break
            relevant = action_conditioned_entries(self._repo, tr.action, target, self._scope)
            for entry in relevant:
                self.tracker.mark_applicable(entry.id)
                # If the entry id appeared in the observation, treat that as "followed"
                if entry.id in obs_ids:
                    self.tracker.mark_followed(entry.id)

        # 3. Briefed entries that appear in the observation are considered "followed"
        for eid in self._briefed_ids & obs_ids:
            self.tracker.mark_followed(eid)

        ctx.log(self.name, "after_action", step=tr.step, obs_ids=sorted(obs_ids),
                args_ids=sorted(args_ids))
        return None

    def on_task_end(self, ctx: RunContext, episode: Any) -> None:
        """Finish the task tracker and write the log."""
        feedback = 0.0
        # Try to get the feedback from the episode; on_task_end receives the Episode2 object.
        # In practice SWMv2 calls ``p.on_task_end(ctx, ep)`` before the feedback is available,
        # so we look for it in ctx.scratch (SWMv2 stashes it there if utilization_tracking is on).
        feedback_val = ctx.scratch.get("utilization_feedback")
        if feedback_val is not None:
            feedback = float(feedback_val)

        summary = self.tracker.finish_task(feedback)
        ctx.log(self.name, "task_end", task_id=summary["task_id"],
                n_retrieved=summary["n_retrieved"], n_followed=summary["n_followed"],
                utilization_rate=summary["utilization_rate"])

        if self.system_root is not None:
            log_path = self.system_root / "utilization_log.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                # One summary line per task, then one line per entry.
                f.write(json.dumps({"kind": "task_summary", **{k: v for k, v in summary.items()
                                                               if k != "entries"}}, default=str) + "\n")
                for entry_dict in summary["entries"]:
                    f.write(json.dumps({"kind": "entry", **entry_dict}, default=str) + "\n")
