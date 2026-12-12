"""Durable files of the experience pipeline, all under ``<root>/experience/``::

    raw/<record>.json          raw episode record (swm3.episode_raw/1), written before L0/L2/L3
    jobs/<job id>.json         one file per job: the outbox / queue
    outcomes/<record>.json     what the extract job decided for the episode (experiences, skip reason)
    associations/<record>__<experience>.json   episode -> retained experience (dedup)
    held/<experience>__<record>.json           negative experience the outcome gate does not admit yet
    orphans/<record>.<hash>.json               raw records of killed tasks that the system re-runs
    quarantine/<name>.<n>.json                 malformed queue files moved aside: {"reason", "file", "content"}

Every write is: temp file in the same directory (``.<name>.<pid>.<n>.tmp``), flush, fsync, ``os.replace``, fsync
of the directory. A reader therefore sees the old file or the new one, never a partial one, and a SIGKILL between
any two writes leaves a state that ``ExperiencePipeline.recover`` completes; ``clean_tmp`` (called by ``recover``)
removes the temp files of processes that no longer exist.

A job file is well formed when it is a JSON object with string ``id`` / ``episode_id`` / ``kind``, an integer
``attempts``, and ``id`` equal to the job id of its episode, kind and version. ``scan_jobs`` separates the well
formed jobs from the rest; ``heal_jobs`` moves malformed files to ``quarantine/`` (with the reason), renames a
well-formed job stored under another file name, and removes it when the job's own file exists (a copy). A job file
is only ever written AFTER its episode's raw record: the pipeline quarantines a job without a raw record
(``job_without_raw_record``) and any job that already names an episode at its first delivery
(``job_predates_raw_record``) -- a planted file for a predictable future episode id never becomes its job.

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


_TMP_SEQ = [0]
_TMP_NAME = re.compile(r"^\..+?\.json\.(\d+)(?:\.\d+)?\.tmp$")


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _TMP_SEQ[0] += 1
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{_TMP_SEQ[0]}.tmp")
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


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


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

    def clean_tmp(self) -> list[str]:
        """Remove temp files left by a process that was killed between its write and its rename (a temp file of
        a live other process is left alone)."""
        out = []
        for p in sorted(self.dir.rglob(".*.tmp")):
            m = _TMP_NAME.match(p.name)
            pid = int(m.group(1)) if m else 0
            if pid and pid != os.getpid() and _alive(pid):
                continue
            remove(p)
            out.append(p.name)
        return out

    def quarantine(self, path: Path, reason: str) -> str:
        """Move a malformed file aside; -> the quarantine file name."""
        qdir = self.dir / "quarantine"
        qdir.mkdir(parents=True, exist_ok=True)
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            content = ""
        n = 0
        while (qdir / f"{path.stem}.{n}.json").exists():
            n += 1
        dest = qdir / f"{path.stem}.{n}.json"
        atomic_write_json(dest, {"reason": reason, "file": f"{path.parent.name}/{path.name}", "content": content[:200000]})
        remove(path)
        return dest.name

    def quarantined(self) -> list[dict[str, Any]]:
        qdir = self.dir / "quarantine"
        if not qdir.is_dir():
            return []
        return [{"name": p.name, "reason": (d or {}).get("reason"), "file": (d or {}).get("file")}
                for p in sorted(qdir.glob("*.json")) for d in [read_json(p)]]

    def unreadable_raws(self) -> list[str]:
        """Names of files under raw/ that are not a raw record."""
        out = []
        for p in sorted((self.dir / "raw").glob("*.json")):
            d = read_json(p)
            if not (isinstance(d, dict) and d.get("format") == RAW_FORMAT and isinstance(d.get("episode_id"), str)):
                out.append(p.name)
        return out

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

    @staticmethod
    def job_problem(d: Any) -> str:
        """'' or why ``d`` is not a well-formed job."""
        if not isinstance(d, dict):
            return "unreadable" if d is None else "not_an_object"
        for k in ("id", "episode_id", "kind"):
            if not isinstance(d.get(k), str) or not d[k]:
                return f"no_{k}"
        a = d.get("attempts", 0)
        if isinstance(a, bool) or not isinstance(a, int):
            return "attempts_not_an_integer"
        if "state" in d and not isinstance(d["state"], str):
            return "state_not_a_string"
        if d["id"] != job_id(d["episode_id"], d["kind"], str(d.get("version", ""))):
            return "id_does_not_match_content"
        return ""

    def scan_jobs(self) -> tuple[list[dict[str, Any]], list[tuple[Path, str]]]:
        """(well-formed jobs in processing order, [(path, problem)]) -- read-only. Problems: see ``job_problem``;
        ``misnamed`` (a well-formed job under another file name) and ``copy`` (.. whose own file exists too)."""
        good: dict[str, dict[str, Any]] = {}
        bad: list[tuple[Path, str]] = []
        late: list[tuple[Path, dict[str, Any]]] = []
        for p in sorted((self.dir / "jobs").glob("*.json")):
            d = read_json(p)
            why = self.job_problem(d)
            if why:
                bad.append((p, why))
            elif p.stem != d["id"]:
                late.append((p, d))
            else:
                good[d["id"]] = d
        for p, d in late:
            if d["id"] in good:
                bad.append((p, "copy"))
            else:
                good[d["id"]] = d
                bad.append((p, "misnamed"))
        out = sorted(good.values(), key=lambda j: (str(j.get("order", "")),
                                                   JOB_KINDS.index(j["kind"]) if j["kind"] in JOB_KINDS else 9, j["id"]))
        return out, bad

    def heal_jobs(self) -> list[dict[str, str]]:
        """Quarantine malformed job files, resolve copies and misnamed files; -> what was done."""
        out = []
        for p, why in self.scan_jobs()[1]:
            if why == "copy":
                remove(p)
            elif why == "misnamed":
                d = read_json(p)
                if isinstance(d, dict) and not self.job_path(d["id"]).exists():
                    atomic_write_json(self.job_path(d["id"]), d)
                remove(p)
            else:
                self.quarantine(p, f"malformed_job: {why}")
            out.append({"file": p.name, "problem": why})
        return out

    def quarantine_jobs_of(self, episode_id: str, reason: str) -> list[str]:
        """Move every job file that names ``episode_id`` (under any file name) to quarantine; -> the file names."""
        out = []
        for p in sorted((self.dir / "jobs").glob("*.json")):
            d = read_json(p)
            if isinstance(d, dict) and d.get("episode_id") == episode_id:
                self.quarantine(p, reason)
                out.append(p.name)
        return out

    def jobs(self) -> list[dict[str, Any]]:
        """The well-formed jobs, in processing order (malformed files are skipped; see ``scan_jobs``)."""
        return self.scan_jobs()[0]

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
