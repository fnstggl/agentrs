"""SWM v2 integrated system: knowledge repository + world model + skills slot + learning loop L0-L3.

See ``system.py`` for the API (``SWMv2``, ``SWMConfig``), ``plugins.py`` for the runtime plugins,
``skills_slot.py`` for the skills contract, ``metering.py`` for teacher/executor usage separation and
``fakes.py`` for the scripted fake LLMs used by free mechanics runs and ``audit.py`` for read-only journal audits.
README.md documents the APIs other teams use: ``ingest_episodes``, ``push_package``, ``is_read``, ``close`` and ledger pinning.
"""
from . import audit
from .metering import Metered, UsageBook
from .plugins import KnowledgePlugin, WorldModelRuntime, compact_prediction
from .skills_slot import NullSkills, load_skills
from .system import ExternalEpisode, SWMConfig, SWMv2

__all__ = ["audit", "ExternalEpisode", "KnowledgePlugin", "Metered", "NullSkills", "SWMConfig", "SWMv2", "UsageBook", "WorldModelRuntime",
           "compact_prediction", "load_skills"]
