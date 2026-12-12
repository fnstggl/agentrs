"""Durable files of the experience pipeline, all under ``<root>/experience/``::

    raw/<record>.json          raw episode record (swm3.episode_raw/1), written before L0/L2/L3
    jobs/<job id>.json         one file per job: the outbox / queue
    outcomes/<record>.json     what the extract job decided for the episode (experiences, skip reason)
    associations/<record>__<experience>.json   episode -> retained experience (dedup)
    held/<experience>__<record>.json           negative experience the outcome gate does not admit yet
    orphans/<record>.<hash>.json               raw records of killed tasks that the system re-runs

Every write is: temp file in the same directory, flush, fsync, ``os.replace``, fsync of the directory. A reader
therefore sees the old file or the new one, never a partial one, and a SIGKILL between any two writes leaves a
state that ``ExperiencePipeline.recover`` completes.

Job id = sha256(episode record id | job kind | extraction version): enqueueing the same episode twice is a no-op.
States: ``pending`` -> ``done`` | ``failed`` (``retryable``, ``attempts``, ``reason``). A job is marked ``done``
only after its output is committed to the knowledge repository and its outcome file is on disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

RAW_FORMAT = "swm3.episode_raw/1"
JOB_FORMAT = "swm3.experience_job/1"
JOB_KINDS = ("extract", "enrich")  # processing order within one episode
STATES = ("pending", "done", "failed")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, default=str, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def remove(path: Path) -> None:
    try:
        path.unlink()
        fsync_dir(path.parent)
    except FileNotFoundError:
        pass


def safe_name(s: str) -> str:
    return _SAFE.sub("-", str(s)).strip("-") or "x"


def record_id_of(episode_id: str) -> str:
    """``automationbench:ep0005`` -> ``ep0005`` (the last field of the episode evidence id)."""
    return str(episode_id).split(":")[-1]


def job_id(episode_id: str, kind: str, version: str) -> str:
    return hashlib.sha256(f"{episode_id}|{kind}|{version}".encode()).hexdigest()[:20]


def content_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class ExperienceFiles:
    """Paths and atomic accessors; no policy."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.dir = self.root / "experience"

    def ensure(self) -> None:
        for d in ("raw", "jobs", "outcomes", "associations", "held", "orphans"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ raw records
    def raw_path(self, episode_id: str) -> Path:
        return self.dir / "raw" / f"{safe_name(record_id_of(episode_id))}.json"

    def raw(self, episode_id: str) -> dict[str, Any] | None:
        d = read_json(self.raw_path(episode_id))
        return d if isinstance(d, dict) and d.get("episode_id") == episode_id else None

    def raws(self) -> Iterator[dict[str, Any]]:
        for p in sorted((self.dir / "raw").glob("*.json")):
            d = read_json(p)
            if isinstance(d, dict) and d.get("format") == RAW_FORMAT:
                yield d

    # ------------------------------------------------------------------ jobs
    def job_path(self, jid: str) -> Path:
        return self.dir / "jobs" / f"{jid}.json"

    def job(self, jid: str) -> dict[str, Any] | None:
        d = read_json(self.job_path(jid))
        return d if isinstance(d, dict) else None

    def jobs(self) -> list[dict[str, Any]]:
        out = [d for d in (read_json(p) for p in sorted((self.dir / "jobs").glob("*.json"))) if isinstance(d, dict)]
        out.sort(key=lambda j: (j.get("order", ""), JOB_KINDS.index(j["kind"]) if j.get("kind") in JOB_KINDS else 9,
                                j.get("id", "")))
        return out

    def enqueue(self, episode_id: str, kind: str, version: str, order: str) -> tuple[dict[str, Any], bool]:
        """-> (job, created). An existing job (any state) is returned unchanged: duplicates are no-ops."""
        jid = job_id(episode_id, kind, version)
        cur = self.job(jid)
        if cur is not None:
            return cur, False
        job = {"format": JOB_FORMAT, "id": jid, "episode_id": episode_id, "kind": kind, "version": version,
               "order": order, "state": "pending", "attempts": 0, "retryable": True, "reason": "", "result": None}
        atomic_write_json(self.job_path(jid), job)
        return job, True

    def save_job(self, job: dict[str, Any]) -> None:
        atomic_write_json(self.job_path(job["id"]), job)

    # ------------------------------------------------------------------ outcomes, associations, held
    def outcome_path(self, episode_id: str) -> Path:
        return self.dir / "outcomes" / f"{safe_name(record_id_of(episode_id))}.json"

    def outcome(self, episode_id: str) -> dict[str, Any] | None:
        d = read_json(self.outcome_path(episode_id))
        return d if isinstance(d, dict) and d.get("episode_id") == episode_id else None

    def outcomes(self) -> list[dict[str, Any]]:
        return [d for d in (read_json(p) for p in sorted((self.dir / "outcomes").glob("*.json"))) if isinstance(d, dict)]

    def assoc_path(self, episode_id: str, experience_id: str) -> Path:
        return self.dir / "associations" / f"{safe_name(record_id_of(episode_id))}__{safe_name(experience_id)}.json"

    def associations(self) -> list[dict[str, Any]]:
        return [d for d in (read_json(p) for p in sorted((self.dir / "associations").glob("*.json")))
                if isinstance(d, dict)]

    def held_path(self, experience_id: str, episode_id: str) -> Path:
        return self.dir / "held" / f"{safe_name(experience_id)}__{safe_name(record_id_of(episode_id))}.json"

    def held(self) -> list[tuple[Path, dict[str, Any]]]:
        out = []
        for p in sorted((self.dir / "held").glob("*.json")):
            d = read_json(p)
            if isinstance(d, dict):
                out.append((p, d))
        return out

    def derived_paths(self, episode_id: str) -> list[Path]:
        """Every file derived from one episode's raw record (jobs, outcome, associations, held)."""
        rid = safe_name(record_id_of(episode_id))
        out = [self.job_path(j["id"]) for j in self.jobs() if j.get("episode_id") == episode_id]
        out.append(self.outcome_path(episode_id))
        out += sorted((self.dir / "associations").glob(f"{rid}__*.json"))
        out += sorted((self.dir / "held").glob(f"*__{rid}.json"))
        return out
