"""Knowledge-to-action utilization tracking (Phase III-B instrumentation).

Exports
-------
UtilizationTracker
    Low-level per-task tracker: start_task / mark_* / finish_task / to_jsonl.
UtilizationPlugin
    Runtime plugin (BasePlugin) that hooks into brief/after_action/on_task_end and writes
    ``<system_root>/utilization_log.jsonl``.
"""
from .plugin import UtilizationPlugin
from .tracker import EntryUtilization, UtilizationTracker

__all__ = ["EntryUtilization", "UtilizationPlugin", "UtilizationTracker"]
