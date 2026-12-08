"""Append-only run-record writer (crucible6.run_record; telemetry.schema). API-compatible with WS-LI's v1
`benchmarks.step_accounting.RunRecordWriter`:

    w = RunRecordWriter(path, run_id)                     # new file (an existing non-empty file needs resume=True)
    w.write("run_start", architecture=..., learner=..., ...)
    w.write("progress", training_metrics=..., experience=..., compute=...)
    w = RunRecordWriter(path, run_id, resume=True)        # continue after a restart: writes a "resume" record

Differences from v1, all compatible: records are written as schema_version 2 by default (schema_version=1 writes v1
records and refuses v2-only record types); every record is checked with validate_record before it is written;
non-finite floats are written as "nan" / "inf" / "-inf" (v2) instead of failing the write; an exclusive advisory lock
(flock) admits one writer per file; a torn final line left by a crash is terminated before resuming and then reported
by the loader (v1 refused to resume such a file).

The writer belongs on the harness / evaluator side; a learner never holds it. It only ever appends.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import resource
import time
from pathlib import Path

from . import schema as S


class RunRecordWriter:
    def __init__(self, path, run_id: str, resume: bool = False, durable: bool = True,
                 schema_version: int = S.SCHEMA_VERSION):
        if schema_version not in S.READABLE_VERSIONS:
            raise S.RunRecordError(f"cannot write schema_version {schema_version}")
        self.path = Path(path)
        self.run_id = str(run_id)
        self.version = int(schema_version)
        self.durable = durable
        self.seq = 0
        self.prev = S.GENESIS_PREV
        self.ended = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists and not resume:
            raise S.RunRecordError(f"{self.path} exists; pass resume=True to append to it")
        self._fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._fd)
            self._fd = None
            raise S.RunRecordError(f"{self.path} is locked by another writer")
        if exists:
            from .loader import load_run
            run = load_run(self.path)
            if not run.lines or run.raw_first is None:
                self.close()
                raise S.RunRecordError(f"{self.path} has no valid records")
            if run.raw_first.get("run_id") != self.run_id:
                self.close()
                raise S.RunRecordError(f"{self.path} belongs to run {run.raw_first.get('run_id')!r}")
            if run.chain_errors:
                self.close()
                raise S.RunRecordError(f"{self.path} fails its chain: {run.chain_errors[:3]}")
            if run.end is not None:
                self.close()
                raise S.RunRecordError(f"{self.path} already has run_end")
            with open(self.path, "rb") as f:
                data = f.read()
            if not data.endswith(b"\n"):
                os.write(self._fd, b"\n")                          # terminate a torn line; the loader reports it
            self.seq = run.next_seq
            self.prev = run.last_line_sha256
            self.write("resume", note="writer reopened; previous lines verified")

    # ---------------------------------------------------------------------------------------------- core
    def write(self, record_type: str, **fields) -> dict:
        if self._fd is None:
            raise S.RunRecordError("writer is closed")
        if self.ended:
            raise S.RunRecordError("run_end already written")
        rec = {"schema": S.SCHEMA, "schema_version": self.version, "run_id": self.run_id, "seq": self.seq,
               "record_type": record_type, "time_utc": S.utc_now(), "prev_sha256": self.prev}
        clash = set(rec) & set(fields)
        if clash:
            raise S.RunRecordError(f"reserved keys {sorted(clash)}")
        rec.update(S.encode_nonfinite(fields) if self.version >= 2 else fields)
        S.validate_record(rec)
        line = S.encode_line(rec)
        data = line + b"\n"
        n = os.write(self._fd, data)
        if n != len(data):
            raise S.RunRecordError(f"short write {n}/{len(data)}")
        if self.durable:
            os.fsync(self._fd)
        self.prev = hashlib.sha256(line).hexdigest()
        self.seq += 1
        if record_type == "run_end":
            self.ended = True
        return rec

    def close(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:                                          # noqa: BLE001
            pass


# ------------------------------------------------------------------------------------------------ measurements
def gpu_visible() -> bool:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    jp = os.environ.get("JAX_PLATFORMS", "")
    return not (cvd == "" or cvd == "-1" or jp.strip().lower() == "cpu")


def compute_block(t0_monotonic: float | None = None, flops: dict | None = None, flops_method: str | None = None) -> dict:
    """A v1-shaped `compute` block measured in this process (ru_maxrss is KiB on Linux); flops default to null (NOT
    MEASURED). gpu_seconds is 0.0 only when no GPU is visible to the process."""
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    f = flops or {}
    return {"cpu_seconds": float(s.ru_utime + s.ru_stime), "cpu_seconds_children": float(c.ru_utime + c.ru_stime),
            "gpu_seconds": None if gpu_visible() else 0.0,
            "gpu_note": "GPU visible; time not measured here" if gpu_visible() else "no GPU device in this process",
            "wall_clock_seconds": None if t0_monotonic is None else float(time.monotonic() - t0_monotonic),
            "peak_rss_bytes": int(s.ru_maxrss) * 1024, "peak_rss_scope": "process lifetime (ru_maxrss)",
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "training_flops": f.get("training_flops"), "inference_flops": f.get("inference_flops"),
            "planning_flops": f.get("planning_flops"), "flops_method": flops_method}
