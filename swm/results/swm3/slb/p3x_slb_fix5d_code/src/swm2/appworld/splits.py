"""Where AppWorld lives on this machine, and the development / reserved split (P2_environments §2.3, §4.3).

Licence (``appworld_root/data/LICENSE``): AppWorld data and anything derived from it (task texts, trajectories,
API responses, world-model snapshots, skills, knowledge built from it) is never written into the git repository in
plaintext. Every output of this package goes under ``OUT_ROOT`` (default ``/home/user/swm_ext/p2_appworld``); the
repository receives code, tests that read data at run time, and aggregate numbers only.

Splits (data v0.1.0):
* DEVELOPMENT = ``train`` (90) + ``dev`` (57) -- read from ``data/datasets/{train,dev}.txt`` (ids only);
* RESERVED    = ``test_normal`` and ``test_challenge``. Their id files are only ever *counted* (``reserved_counts``);
  no reserved id is parsed into a task, and no reserved ground truth or task text is loaded. ``require_dev`` is an
  allow-list: an id is usable only if it is in train or dev, so a reserved id is refused without its list being
  consulted. The world process (``worker.py``) enforces the same allow-list again, before ``AppWorld(...)`` is
  constructed, and also wraps ``Task.load`` / ``GroundTruth.load`` so that a non-development id raises there.
"""
from __future__ import annotations

import functools
import os
import re
import sys
from pathlib import Path

AW_DATA = Path(os.environ.get("SWM_APPWORLD_DATA", "/home/user/swm_ext/appworld_root/data"))
OUT_ROOT = Path(os.environ.get("SWM_APPWORLD_OUT", "/home/user/swm_ext/p2_appworld"))
RUN_ROOT = OUT_ROOT / "appworld_root"          # APPWORLD_ROOT of every world this package opens (data -> AW_DATA)
AUDIT_DIR = OUT_ROOT / "audit"                  # full evaluator reports (privileged; never read by the pipeline)
DEFAULT_PYTHON = "/home/user/swm_ext/venvs/appworld_f2/bin/python"
SRC_ROOT = Path(__file__).resolve().parents[2]  # .../swm/src

DEV_SPLITS = ("train", "dev")
RESERVED_SPLITS = ("test_normal", "test_challenge")
_ID_RE = re.compile(r"^[0-9a-f]{7}_[0-9]+$")


class ReservedTaskError(PermissionError):
    """A task id that is not a development (train/dev) id."""


def _read_ids(split: str) -> list[str]:
    p = AW_DATA / "datasets" / f"{split}.txt"
    return [x.strip() for x in p.read_text().splitlines() if x.strip()]


@functools.lru_cache(maxsize=None)
def dev_ids(split: str | None = None) -> tuple[str, ...]:
    """Development task ids: ``train`` + ``dev`` (or one of them)."""
    if split is not None and split not in DEV_SPLITS:
        raise ReservedTaskError(f"split {split!r} is not a development split")
    out: list[str] = []
    for s in ((split,) if split else DEV_SPLITS):
        out += _read_ids(s)
    return tuple(out)


def is_dev(task_id: str) -> bool:
    return isinstance(task_id, str) and bool(_ID_RE.match(task_id)) and task_id in set(dev_ids())


def require_dev(task_id: str) -> str:
    if not is_dev(task_id):
        raise ReservedTaskError(f"{task_id!r} is not an AppWorld development (train/dev) task id")
    return task_id


def scenario(task_id: str) -> str:
    """Scenario (generator) id of a task: ``<scenario>_<variant>``."""
    return task_id.rsplit("_", 1)[0]


def reserved_counts() -> dict[str, int]:
    """Number of ids in each reserved split (counted, never parsed into tasks)."""
    out = {}
    for s in RESERVED_SPLITS:
        p = AW_DATA / "datasets" / f"{s}.txt"
        out[s] = sum(1 for x in p.read_text().splitlines() if x.strip()) if p.exists() else -1
    return out


def ensure_run_root() -> Path:
    """``RUN_ROOT`` with ``data -> AW_DATA`` and ``experiments/outputs`` (outside the repository)."""
    (RUN_ROOT / "experiments" / "outputs").mkdir(parents=True, exist_ok=True)
    link = RUN_ROOT / "data"
    if not link.exists():
        link.symlink_to(AW_DATA)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    return RUN_ROOT


def appworld_python() -> str:
    """Interpreter for world processes: ``SWM_APPWORLD_PYTHON``, else this one if it has ``appworld``, else the
    AppWorld venv."""
    env = os.environ.get("SWM_APPWORLD_PYTHON")
    if env:
        return env
    import importlib.util
    if importlib.util.find_spec("appworld") is not None:
        return sys.executable
    return DEFAULT_PYTHON


def appworld_available() -> bool:
    py = appworld_python()
    return Path(py).exists() and (AW_DATA / "datasets" / "dev.txt").exists()


def assert_outside_repo(path: str | Path) -> Path:
    """Refuse to write AppWorld-derived material inside the git repository."""
    p = Path(path).resolve()
    repo = SRC_ROOT.parent.resolve()
    if p == repo or repo in p.parents:
        raise PermissionError(f"refusing to write AppWorld-derived data inside the repository: {p}")
    return p


__all__ = ["AW_DATA", "OUT_ROOT", "RUN_ROOT", "AUDIT_DIR", "DEV_SPLITS", "RESERVED_SPLITS", "ReservedTaskError",
           "dev_ids", "is_dev", "require_dev", "scenario", "reserved_counts", "ensure_run_root", "appworld_python",
           "appworld_available", "assert_outside_repo"]
