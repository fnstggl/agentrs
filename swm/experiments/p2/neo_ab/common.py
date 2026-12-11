"""Shared paths, ledger pinning and small helpers for the NEO AB harness.

Importing this module pins the cost ledger exactly as ``experiments/p2/acceptance.py`` does (it imports it): an
explicit ``SWM_COST_LEDGER`` wins, else the track's ``results/cost_ledger.jsonl``; ``SWM_SRC`` (a frozen snapshot's
``src``) goes first on ``sys.path``. Live commands refuse unless ``swm.llm`` books to that existing file
(``guards.require_pinned_ledger``).

Pattern source (same repository, not third-party): ``experiments/p2/acceptance.py`` (ledger pinning, bootstrap
helpers) and ``experiments/p2/round2.py`` (paired differences, reading rule, system copies), imported read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent          # experiments/p2/neo_ab
P2 = HERE.parent                                 # experiments/p2
TRACK = P2.parents[1]                            # swm/
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

import acceptance as acc  # noqa: E402  (pins SWM_COST_LEDGER and SWM_SRC before swm is imported)
import round2 as r2  # noqa: E402,F401  (read-only reuse: paired, reading, copy_system, plain_config pattern)

LEDGER = acc.LEDGER
PARTITION = HERE / "partition.json"
DEV_APPS = HERE / "dev_apps.json"
PREREG_DEV = HERE / "PREREG_neo_ab_dev.md"
DEFAULT_OUT = TRACK / "results" / "p2_dev" / "neo_ab"      # created by the first live run, never now
LIVE_PREFIX = "p2neo_live_"
FAKE_PREFIX = "p2neo_fake_"
SEED = 20261210

# AB executor and builder models (aliases of swm.llm.MODEL_ALIASES). Thinking is off for every role unless a run
# overrides it (live A/E ran ds-flash with thinking off).
EXECUTORS = ("ds-flash", "ds-pro")
BUILDERS = ("ds-flash", "ds-pro")


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical(obj))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_write(p: Path, text: str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def append_jsonl(p: Path, row: dict[str, Any]) -> None:
    """One ``write`` of the whole line on an O_APPEND descriptor, so parallel shard processes never interleave."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, default=str, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        n = os.write(fd, data)
        if n != len(data):
            raise OSError(f"short append to {p} ({n} of {len(data)} bytes)")
    finally:
        os.close(fd)


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def domain_of(ref: str) -> str:
    return ref.split(".", 1)[0] if "." in ref else "toy"
