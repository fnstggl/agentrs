"""Shared fixtures for the SLB v2 block-adapter tests. No network and no paid call.

Pure tests (blocks, budget, F measurement, statistics) run under the swm venv; the method and runner tests need
``servelearnbench`` and skip without it:

  PYTHONPATH=swm/src /home/user/swm_ext/venvs/swm/bin/python -m pytest swm/tests/swm2/slb -q
  PYTHONPATH=swm/src /home/user/swm_ext/venvs/servelearn/bin/python -m pytest swm/tests/swm2/slb -q

``PYTHONPATH`` may point at a frozen snapshot of ``swm/src``; without it the repository's ``src/`` is used.

Fixture ``fixtures/banking_l1_serving_visible.jsonl``: 36 serving episodes of the development scenario banking_l1
(stream positions 1-24 of window 0 and 85-96 of window 1) from v1's run ``results/slb/slb_b1eq_swm_s0``, projected
on the agent-visible fields ``instruction, timestamp, reward, record`` plus the protocol fields ``phase, window``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slbfix import load_episodes  # noqa: E402  (also puts swm/src on sys.path when PYTHONPATH does not)


@pytest.fixture(scope="session")
def episodes() -> list[dict[str, Any]]:
    return load_episodes()


@pytest.fixture(scope="session")
def blocks(episodes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Three blocks of 12: positions 1-12, 13-24 (window 0) and 85-96 (window 1)."""
    return [episodes[0:12], episodes[12:24], episodes[24:36]]
