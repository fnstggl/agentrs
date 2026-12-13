"""SWM3 adaptive utilization controller and online (intra-task) learning.

* ``config``      ``ControlConfig`` -- budgets, floors, the score weights (formula in its docstring)
* ``candidates``  the typed ``Candidate`` record, TRUE / FALSE / UNKNOWN predicates, per-kind compilation, builders
                  for every store (knowledge repository, experiences, structural map, overlay, raw trajectories)
* ``select``      staged selection at a decision point (``decide``)
* ``controller``  ``Controller`` -- the runtime plugin: task-start and per-turn decisions, fallback, the ``recall``
                  tool, the utilization log, outcome linkage, gated promotion of overlay facts
* ``utility``     ``UtilityStore`` -- per-item observational statistics, quarantine-review flags, ablation hook
* ``leakguard``   ``LeakGuard`` -- every rendering of a stored item is scanned against its source episodes
* ``events``      typed runtime events and the in-process bus
* ``overlay``     ``TaskState``, ``Overlay`` and the LLM-free ``FastLearner``
* ``sources``     policy-source awareness: "consulted sources before the writes" from raw episode records
* ``notes``       conventional persistent-notes baseline (R1) and its scripted fake
* ``presets``     evaluation presets R0-R6 and the diagnostic arms, each an ``SWMConfig`` (import it directly:
                  ``from swm2.control import presets`` -- it imports ``swm2.core``)

``SWMConfig``: ``controller``, ``online_context``, ``control`` (overrides), ``notes_memory``, ``notes_tokens`` --
all off by default."""
from .candidates import FALSE, TRUE, UNKNOWN, Candidate, Pred, evaluate
from .config import DEFAULT_KINDS, KINDS, ControlConfig
from .controller import BRIEF_HEAD, LOG_NAME, Controller
from .events import (EVENT_TYPES, ActionExecuted, ConstraintDiscovered, EventBus, NovelStateDiscovered,
                     ObservationReceived, PredictionFailed, ProcedureRepeated, TaskCompleted, TransitionObserved)
from .leakguard import LeakGuard
from .notes import NotesMemory, NotesPlugin, ScriptedNotesLearner
from .overlay import FastLearner, Overlay, OverlayEntry, TaskState
from .select import Decision, decide
from .sources import consulted_sources, source_hint, source_kind
from .utility import ItemStats, UtilityStore

__all__ = ["ActionExecuted", "BRIEF_HEAD", "Candidate", "ConstraintDiscovered", "ControlConfig", "Controller",
           "DEFAULT_KINDS", "Decision", "EVENT_TYPES", "EventBus", "FALSE", "FastLearner", "ItemStats", "KINDS",
           "LOG_NAME", "LeakGuard", "NotesMemory", "NotesPlugin", "NovelStateDiscovered", "ObservationReceived", "Overlay",
           "OverlayEntry", "Pred", "PredictionFailed", "ProcedureRepeated", "ScriptedNotesLearner", "TRUE",
           "TaskCompleted", "TaskState", "TransitionObserved", "UNKNOWN", "UtilityStore", "consulted_sources",
           "decide", "evaluate", "source_hint", "source_kind"]
