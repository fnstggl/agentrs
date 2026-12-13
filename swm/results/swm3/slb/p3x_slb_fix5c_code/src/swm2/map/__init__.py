"""swm2.map -- the "map of the software" store (round 3, Team MAP; P2 brief ``archaeology/P2_BRIEF_port_first.md``).

An explicit, compact per-service map built from the agent's own observations, served as a bounded card in the
executor's briefing:

* ``l0``       -- L0, deterministic, no LLM: routes and tools with a normalised key (``swm2.envs.ab``), argument
  schemas of successful calls, response shapes (keys, identifier formats, pagination markers), error -> fix pairs
  with the argument diff, read -> write dependency edges (``swm2.skills.discovery`` value origins), counts and
  evidence refs. ``MapBuilder``.
* ``semantic`` -- L3, optional: a short prose summary per service by the builder LLM, ported from SkillWeaver's
  ``kb_semantic_update`` (MIT, see NOTICE); every call through ``swm2.skills.synthesis.call_logged``; $0 guard.
* ``store``    -- one ``swm2.knowledge`` entry per service (payload = the map JSON, body = the rendered Markdown),
  written through transactions: versioned, attributed and scoped like any knowledge entry. ``MapStore``.
* ``render``   -- Markdown view and the bounded card (``render_card``; token cap checked).
* ``plugin``   -- ``MapPlugin``: the card for the services in the task's scope, or by retrieval when the scope is
  unknown. Off by default (``SWMConfig.map_plugin``).
* ``traces``   -- episode files and live episodes as traces (no outcome is ever read); AB dev tasks only.
* ``replay``   -- offline replay of the live A/E dev traces (``python -m swm2.map.replay``).

Leakage: built only from actions, arguments, success flags and observations of the agent's own episodes on
development tasks; never from a grader, task files, hidden state or the episode outcome; no task text is stored.
"""
from .l0 import SCHEMA, MapBuilder, arg_diff, id_shape, map_size, mask_error, value_format, value_like_tokens
from .plugin import MapPlugin, map_card, select_services
from .render import render_card, render_markdown
from .semantic import SEMANTIC_UPDATE_TEMPLATE, MapConsolidator, ScriptedMapSummarizer
from .store import MapStore, entry_id, update_from_traces
from .traces import load_dev_traces, trace_from_episode2, trace_from_episode_file

__all__ = ["SCHEMA", "MapBuilder", "MapStore", "MapPlugin", "MapConsolidator", "ScriptedMapSummarizer",
           "SEMANTIC_UPDATE_TEMPLATE", "arg_diff", "entry_id", "id_shape", "load_dev_traces", "map_card", "map_size",
           "mask_error", "render_card", "render_markdown", "select_services", "trace_from_episode2",
           "trace_from_episode_file", "update_from_traces", "value_format", "value_like_tokens"]
