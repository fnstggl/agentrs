"""Executor runtime for SWM v2: the step-level loop and the plugin contract (ARCHITECTURE_V2 §8)."""
from .loop import (BUDGET_HEADER, BasePlugin, Episode2, NoteEvent, Plugin, RunContext, ToolResult, ToolSpec,
                   Transition, budget_line, run_task)

__all__ = ["BUDGET_HEADER", "BasePlugin", "Episode2", "NoteEvent", "Plugin", "RunContext", "ToolResult", "ToolSpec",
           "Transition", "budget_line", "run_task"]
