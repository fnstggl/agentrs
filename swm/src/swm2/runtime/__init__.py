"""Executor runtime for SWM v2: the step-level loop and the plugin contract (ARCHITECTURE_V2 §8)."""
from .loop import (BasePlugin, Episode2, NoteEvent, Plugin, RunContext, ToolResult, ToolSpec, Transition,
                   run_task)

__all__ = ["BasePlugin", "Episode2", "NoteEvent", "Plugin", "RunContext", "ToolResult", "ToolSpec", "Transition",
           "run_task"]
