"""Code vendored from Hermes Agent, used by :mod:`cam_live.harness.web` behind a thin CAM adapter.

Upstream: https://github.com/NousResearch/hermes-agent, commit ``68a579f098e57b22e4b7d768735af81cd8246059``
(2026-11-30). Copyright (c) 2025 Nous Research, MIT License -- the full license text is
``LICENSE.hermes-agent`` in this directory and applies to the ``hermes_*.py`` modules here.

Only search-provider plumbing is vendored: result shapes and origin-error helpers (``plugins/web/_common.py``), the
SearXNG provider (``plugins/web/searxng/provider.py``), the search memo (``tools/web_result_cache.py``) and the
content-budget helpers of web_extract (``tools/web_tools_truncate.py``). Each module names its upstream file and
lists what was changed for CAM Live. Nothing of Hermes's agent loop, model selection, memory or decision-making is
included or imported.
"""

UPSTREAM_REPO = "https://github.com/NousResearch/hermes-agent"
UPSTREAM_COMMIT = "68a579f098e57b22e4b7d768735af81cd8246059"
UPSTREAM_LICENSE = "MIT"
