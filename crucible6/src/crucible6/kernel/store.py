"""Content-addressed run store: checkpoints, chunked action logs, trace levels, replay, forks, crash-safe resume
(INTERFACE_CONTRACTS section 4).

Layout under ``root`` (one store; many runs share its blobs so forks never copy them)::

    blobs/<sha>.c6s                         canonical C6S1 world states and params (sha256 of the file bytes)
    blobs/<sha>.lrn                         opaque learner-state blobs (sha256 of the bytes)
    runs/<run_id>/manifest.json             immutable: cfg json, seed, spec hash, params hash, code commit,
                                            schema version, trace level, parent (fork) reference, created_at
    runs/<run_id>/checkpoints/<tick>.json   {tick, state_sha, learner_sha}: one joint world+learner checkpoint
    runs/<run_id>/log/<tick0>.actions.npy   int32[T, A] recorded actions for ticks tick0 .. tick0+T-1
    runs/<run_id>/log/<tick0>.events.c6s    trace >= 2: per-tick events, C6S1 with a leading T axis
    runs/<run_id>/log/<tick0>.hashes.npy    trace >= 3: uint8[T, 32] state digest after each tick
    runs/<run_id>/log/<tick0>.json          chunk record (written last = commit): file checksums, trace level,
                                            per-chunk summary (trace >= 1), end-of-chunk state hash
    runs/<run_id>/forks/<branch>.json       children forked from this run (informational)
    runs/<run_id>/abandoned/<n>/{log,checkpoints}/  tails moved aside by resume(): superseded history that a fork
                                            made earlier may still depend on (never delete; read by lineage)
    runs/<run_id>/runner.jsonl              wall-clock metadata of runner sessions (never hashed, never replayed)

Write discipline: every file is written to a temporary name, fsynced and renamed (``durable=True`` also fsyncs
the directory), so a file is either absent or complete. A chunk is committed by its record, which is written
after its payload files; a checkpoint is committed by its record, written after its blobs. One append = one
segment of T ticks (no per-event transaction). ``resume()`` returns the last joint checkpoint covered by the
committed log and moves anything after it aside, so a re-invoked run continues bit-identically.

Wall time, hostnames and timestamps live only in manifest/runner metadata, never in blobs, chunk records or
summaries: two identical runs produce byte-identical blobs, logs and checkpoint records.

Nothing committed is ever deleted. A fork pins the digest of the parent's chunk record at the fork tick in its
manifest (``parent.history_digest``); readers follow the record hash chain back from that pin, through the parent's
live log or its ``abandoned/`` segments, so a parent that later resumes below the fork tick (and writes a different
tail) cannot change or remove the history its forks were made from.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import errno
import fcntl
import functools
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np

from ..config import SCHEMA_VERSION, ChemistryBudget, WorldConfig
from . import canon

RUN_FORMAT = "crucible6-run/1"
CHUNK_FORMAT = "crucible6-chunk/1"
CKPT_FORMAT = "crucible6-ckpt/1"
TRACE_LEVELS = (0, 1, 2, 3)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,199}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_TICK_W = 12

StepFn = Callable[[WorldConfig, Mapping, Mapping, np.ndarray], tuple]

# Test-only fault injection: a callable(stage: str) invoked at named points of the write protocol (e.g. to SIGKILL
# the process between a chunk's payload and its record). Production code never sets it.
_FAULT_HOOK: Callable[[str], None] | None = None


def _fault(stage: str) -> None:
    if _FAULT_HOOK is not None:
        _FAULT_HOOK(stage)


# ====================================================================== errors
class StoreError(RuntimeError):
    pass


class StoreLocked(StoreError):
    pass


class LogCorrupt(StoreError):
    """A committed record or blob does not match its checksum, or the committed log is not contiguous."""


class ReplayDivergence(StoreError):
    """Re-execution disagreed with the record.

    ``tick`` is the tick number of the first state found to differ (the transition from ``tick - 1`` produced it);
    at trace level 3 this is exact. At lower levels the divergence lies in (``last_verified_tick``, ``tick``]."""

    def __init__(self, tick: int, kind: str, last_verified_tick: int, expected=None, actual=None, run_id=None):
        self.tick, self.kind, self.last_verified_tick = int(tick), kind, int(last_verified_tick)
        self.expected, self.actual, self.run_id = expected, actual, run_id
        super().__init__(f"replay diverged at tick {self.tick} ({kind}; last verified tick "
                         f"{self.last_verified_tick}; run {run_id}): expected {expected!r}, got {actual!r}")


@dataclass
class ResumePoint:
    state: dict
    tick: int
    sha: str
    learner_state: bytes | None
    abandoned: list


# ====================================================================== helpers
def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes, durable: bool = True) -> None:
    """Write ``data`` to ``path`` so that ``path`` is either absent/old or complete (temp file + rename)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    if durable:
        _fsync_dir(path.parent)


def atomic_create(path: Path, data: bytes, durable: bool = True) -> None:
    """Publish a complete file at ``path`` only if ``path`` does not exist (temp file + ``link``, which fails
    atomically on an existing name): never overwrites, even under a race. Raises FileExistsError."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    if durable:
        _fsync_dir(path.parent)


def _npy_bytes(arr: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.save(bio, np.ascontiguousarray(arr), allow_pickle=False)
    return bio.getvalue()


def _npy_load(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


@functools.lru_cache(maxsize=1)
def _code_commit_cached() -> tuple:
    return tuple(sorted(_code_commit().items()))


def code_commit() -> dict:
    """Git commit of the crucible6 sources (metadata only, looked up once per process)."""
    return dict(_code_commit_cached())


def _code_commit() -> dict:
    """Git commit of the crucible6 sources (metadata only); None when git or the repository is unavailable."""
    here = Path(__file__).resolve().parent
    out = {"commit": None, "dirty": None}
    try:
        r = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["commit"] = r.stdout.strip()
            d = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no", "--",
                                str(here.parent)], capture_output=True, text=True, timeout=10)
            out["dirty"] = bool(d.stdout.strip()) if d.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def config_from_json(text: str) -> WorldConfig:
    """Inverse of ``WorldConfig.to_json`` (verified: re-serialising gives the identical string)."""
    cfg = WorldConfig.from_json(text)       # v1 and v2 (m2 rebuilt as M2Config; V2-12)
    if cfg.to_json() != text:
        raise StoreError("config json does not round-trip through WorldConfig")
    return cfg


def stack_events(events, T: int | None = None) -> dict[str, np.ndarray] | None:
    """Per-tick events (a list of dicts, or a dict of arrays with a leading T axis) -> dict of stacked arrays."""
    if events is None:
        return None
    if isinstance(events, Mapping):
        out = {str(k): np.asarray(v) for k, v in events.items()}
    else:
        events = list(events)
        if not events:
            return None
        keys = sorted(events[0])
        for e in events:
            if sorted(e) != keys:
                raise StoreError("per-tick events have inconsistent keys")
        out = {k: np.stack([np.asarray(e[k]) for e in events]) for k in keys}
    for k, v in out.items():
        if v.ndim == 0 or (T is not None and v.shape[0] != T):
            raise StoreError(f"event field {k!r} has shape {v.shape}, expected leading axis {T}")
        if v.dtype.kind not in "biu":
            raise StoreError(f"event field {k!r} must be integer, got {v.dtype}")
    return out


def summarize(ev: Mapping[str, np.ndarray]) -> dict:
    """Per-chunk summary (trace level 1): per event field, the sum over the chunk's ticks (accounting totals,
    reaction counts, ok/death counts); recorded actions are already in the log and are not summed."""
    out = {"ticks": int(next(iter(ev.values())).shape[0]) if ev else 0}
    for k in sorted(ev):
        if k == "actions":
            continue
        out[k] = np.asarray(ev[k]).astype(np.int64).sum(axis=0).tolist()
    return out


def _events_schema(ev: Mapping[str, np.ndarray]):
    return [(k, ev[k].dtype.name, tuple(ev[k].shape)) for k in sorted(ev)]


def resolve_step(backend: str, noise_key=None) -> StepFn:
    """The transition function of a named backend (``ref`` or ``jaxb``), imported lazily. ``noise_key``: the run's
    MEASURE-noise key (C6-ISO-15), bound into the step; the orchestrator supplies it from its sealed run secret
    (``ref.step4.derive_noise_key``), and it is required to run, replay or resume a world with measure_noise > 0. It
    is never written to the store."""
    if backend == "ref":
        from .. import ref
        if noise_key is None:
            return ref.step

        def step_keyed(cfg, params, state, actions):
            return ref.step(cfg, params, state, actions, noise_key=noise_key)
        return step_keyed
    if backend in ("jax", "jaxb"):
        from .. import jaxb                      # one world per call; params padded to the jaxb layout once
        cache: dict = {}

        def step(cfg, params, state, actions):
            key = (id(params), cfg)
            if cache.get("key") != key:
                cache.update(key=key, params=params, jp=jaxb.params_to_jax(cfg, params, noise_key=noise_key))
            s, e = jaxb.step(cfg, cache["jp"], jaxb.state_to_jax(cfg, state),
                             np.asarray(actions, dtype=np.int32))
            e = {k: np.asarray(v) for k, v in e.items()}
            R = int(np.shape(params["rx_reactants"])[0])
            for k in ("rx_cell_count", "rx_agent_count"):   # padded reactions never fire: back to canonical R
                if k in e and e[k].shape[-1] > R and not e[k][..., R:].any():
                    e[k] = e[k][..., :R]
            return {k: np.asarray(v) for k, v in s.items()}, e
        return step
    raise StoreError(f"unknown backend {backend!r}")


def _events_equal(a: Mapping, b: Mapping) -> bool:
    if set(a) != set(b):
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


# ====================================================================== the store
class RunStore:
    """A store root holding many runs; an instance is bound to at most one run (``run_id``) at a time.

    ``RunStore(root)`` then ``init(...)`` creates a run; ``RunStore(root, run_id)`` attaches to an existing one (or
    names the run that ``init`` will create). Writing to a run takes an exclusive advisory lock on it (released
    on ``close()`` or process exit, including SIGKILL)."""

    def __init__(self, root, run_id: str | None = None, *, durable: bool = True):
        self.root = Path(root)
        self.blob_dir = self.root / "blobs"
        self.runs_dir = self.root / "runs"
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.durable = durable
        self.run_id = run_id
        self._lock_fd: int | None = None
        self._reset_cache()
        self.last_replay: dict | None = None

    # ------------------------------------------------------------------ basics
    def _reset_cache(self):
        self._manifest = None
        self._cfg = None
        self._params = None
        self._ckpts: dict[int, dict] | None = None
        self._chunks: list[dict] | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def open(self, run_id: str) -> "RunStore":
        """A new store object on the same root, bound to ``run_id``."""
        s = RunStore(self.root, run_id, durable=self.durable)
        if not s.exists():
            raise StoreError(f"no run {run_id!r} under {self.root}")
        return s

    def run_dir(self, run_id: str | None = None) -> Path:
        rid = run_id or self.run_id
        if rid is None:
            raise StoreError("store is not bound to a run")
        return self.runs_dir / rid

    def exists(self, run_id: str | None = None) -> bool:
        rid = run_id or self.run_id
        return rid is not None and (self.runs_dir / rid / "manifest.json").is_file()

    def list_runs(self) -> list[str]:
        return sorted(p.name for p in self.runs_dir.iterdir() if (p / "manifest.json").is_file())

    def _lock(self) -> None:
        if self._lock_fd is not None:
            return
        rd = self.run_dir()
        rd.mkdir(parents=True, exist_ok=True)
        fd = os.open(rd / "LOCK", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.EAGAIN, errno.EACCES):
                raise StoreLocked(f"run {self.run_id} is being written by another process/object") from e
            raise
        self._lock_fd = fd

    def _write(self, path: Path, data: bytes) -> None:
        atomic_write(path, data, self.durable)

    # ------------------------------------------------------------------ manifest / config / params
    def manifest_of(self, run_id: str) -> dict:
        p = self.runs_dir / run_id / "manifest.json"
        if not p.is_file():
            raise StoreError(f"no run {run_id!r} under {self.root}")
        m = json.loads(p.read_text())
        if m.get("format") != RUN_FORMAT:
            raise StoreError(f"run {run_id}: unknown manifest format {m.get('format')!r}")
        if m.get("schema_version") not in canon.SUPPORTED_SCHEMA_VERSIONS:
            raise StoreError(f"run {run_id}: unsupported schema version {m.get('schema_version')}")
        return m

    @property
    def manifest(self) -> dict:
        if self._manifest is None:
            self._manifest = self.manifest_of(self.run_dir().name)
        return self._manifest

    @property
    def cfg(self) -> WorldConfig:
        if self._cfg is None:
            m = self.manifest
            cfg = config_from_json(m["cfg_json"])
            if cfg.spec_hash(m["seed"]) != m["spec_hash"]:
                raise LogCorrupt(f"run {self.run_id}: spec hash does not match cfg+seed")
            self._cfg = cfg
        return self._cfg

    @property
    def params(self) -> dict:
        if self._params is None:
            sha = self.manifest["params_hash"]
            self._params = canon.deserialize_params(self.get_blob(sha, ".c6s"), self.cfg)
        return self._params

    @property
    def trace_level(self) -> int:
        return int(self.manifest["trace_level"])

    def init(self, cfg: WorldConfig, seed: int, params: Mapping, meta: Mapping | None = None, *,
             trace_level: int = 1) -> str:
        """Create a run: store the params blob and publish manifest.json. Returns the run id.

        The manifest is created exclusively (never overwritten) after taking the run's lock and re-checking, so a
        racing ``init`` of the same id fails with FileExistsError instead of replacing another run's manifest. A
        generated id that collides is regenerated."""
        if trace_level not in TRACE_LEVELS:
            raise StoreError(f"trace level must be one of {TRACE_LEVELS}")
        meta = dict(meta or {})
        given = self.run_id or meta.pop("run_id", None)
        pdata = canon.serialize_params(params, cfg)
        for _attempt in range(16):
            run_id = given or (f"{cfg.spec_hash(seed)[:12]}-{_dt.datetime.now(_dt.timezone.utc):%Y%m%dT%H%M%S}-"
                               f"{uuid.uuid4().hex[:12]}")
            if not _ID_RE.match(run_id):
                raise StoreError(f"invalid run id {run_id!r}")
            rd = self.runs_dir / run_id
            try:
                if (rd / "manifest.json").exists():
                    raise FileExistsError(f"run {run_id} already exists under {self.root}")
                self.close()
                self.run_id = run_id
                self._reset_cache()
                self._lock()
                if (rd / "manifest.json").exists():          # re-check under the lock (a racing init finished)
                    raise FileExistsError(f"run {run_id} already exists under {self.root}")
                psha = self._put_blob(pdata, ".c6s")
                manifest = {
                    "format": RUN_FORMAT, "run_id": run_id, "schema_version": SCHEMA_VERSION,
                    "cfg": json.loads(cfg.to_json()), "cfg_json": cfg.to_json(), "seed": int(seed),
                    "spec_hash": cfg.spec_hash(seed), "params_hash": psha,
                    "state_layout": canon.layout(canon.state_schema(cfg)),
                    "params_layout": canon.layout(canon.params_schema(cfg, params)),
                    "trace_level": int(trace_level), "parent": None, "branch": None,
                    "code": code_commit(), "created_at": _now(),
                    "host": {"python": platform.python_version(), "numpy": np.__version__,
                             "platform": platform.platform()},
                    "meta": meta,
                }
                for sub in ("log", "checkpoints"):
                    (rd / sub).mkdir(parents=True, exist_ok=True)
                atomic_create(rd / "manifest.json", json.dumps(manifest, sort_keys=True, indent=1).encode(),
                              self.durable)
            except (FileExistsError, StoreLocked):
                self.close()
                self._reset_cache()
                if given:
                    raise
                self.run_id = None
                continue
            self._manifest = manifest
            return run_id
        raise StoreError("could not allocate a fresh run id")

    # ------------------------------------------------------------------ blobs
    def blob_path(self, sha: str, ext: str) -> Path:
        if not _SHA_RE.match(sha):
            raise StoreError(f"not a sha256 hex: {sha!r}")
        return self.blob_dir / f"{sha}{ext}"

    def _put_blob(self, data: bytes, ext: str) -> str:
        """Store ``data`` under its sha256 (dedup). An existing blob is verified (size and hash) and rewritten
        atomically if it is torn or corrupt, so re-checkpointing a state repairs its blob."""
        sha = _sha(data)
        p = self.blob_path(sha, ext)
        try:
            ok = p.stat().st_size == len(data) and _sha(p.read_bytes()) == sha
        except FileNotFoundError:
            ok = False
        if not ok:
            self._write(p, data)
        return sha

    def get_blob(self, sha: str, ext: str) -> bytes:
        p = self.blob_path(sha, ext)
        try:
            data = p.read_bytes()
        except FileNotFoundError:
            raise StoreError(f"missing blob {p.name}") from None
        if _sha(data) != sha:
            raise LogCorrupt(f"blob {p.name} does not match its hash")
        return data

    # ------------------------------------------------------------------ index (scanned lazily, cached per run)
    def _scan_ckpts(self, run_id: str) -> dict[int, dict]:
        out = {}
        d = self.runs_dir / run_id / "checkpoints"
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                if p.name.startswith("."):
                    continue
                rec = json.loads(p.read_text())
                out[int(rec["tick"])] = rec
        return out

    def _scan_chunks_unchecked(self, run_id: str) -> list[dict]:
        d = self.runs_dir / run_id / "log"
        recs = []
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                if p.name.startswith("."):
                    continue
                raw = p.read_bytes()
                rec = json.loads(raw)
                rec["record_sha"] = _sha(raw)          # in memory only: identity of the committed record
                recs.append(rec)
        recs.sort(key=lambda r: r["tick0"])
        return recs

    def _scan_chunks(self, run_id: str) -> list[dict]:
        recs = self._scan_chunks_unchecked(run_id)
        for a, b in zip(recs, recs[1:]):
            if b["tick0"] != a["tick0"] + a["ticks"]:
                raise LogCorrupt(f"run {run_id}: committed log is not contiguous at tick {a['tick0'] + a['ticks']}"
                                 f" (next chunk starts at {b['tick0']})")
            if b.get("prev") != a["record_sha"]:
                raise LogCorrupt(f"run {run_id}: chunk record at tick {b['tick0']} does not chain to its predecessor")
        if recs:
            ck = self._scan_ckpts(run_id) if run_id != self.run_id or self._ckpts is None else self._ckpts
            if not ck or recs[0]["tick0"] != min(ck):
                raise LogCorrupt(f"run {run_id}: log starts at {recs[0]['tick0']}, first checkpoint at "
                                 f"{min(ck) if ck else None}")
            if recs[0].get("prev") != ck[min(ck)]["state_sha"]:
                raise LogCorrupt(f"run {run_id}: first chunk does not chain to the run's start state")
        return recs

    def _ensure_index(self) -> None:
        if self._ckpts is None:
            rid = self.run_dir().name
            self.manifest  # noqa: B018 (validates the run)
            self._ckpts = self._scan_ckpts(rid)
            try:
                self._chunks = self._scan_chunks(rid)
            except BaseException:
                self._ckpts = None
                raise

    @property
    def start_tick(self) -> int | None:
        """Tick of the run's first checkpoint (its initial state, or the fork point)."""
        self._ensure_index()
        return min(self._ckpts) if self._ckpts else None

    @property
    def log_end(self) -> int | None:
        self._ensure_index()
        if self._chunks:
            return self._chunks[-1]["tick0"] + self._chunks[-1]["ticks"]
        return self.start_tick

    @property
    def history_digest(self) -> str | None:
        """Identity of the run's whole recorded history: the sha256 of the last chunk record (records are hash
        chained, the first one to the run's start state, a fork's start state to its parent's checkpoint)."""
        self._ensure_index()
        if self._chunks:
            return self._chunks[-1]["record_sha"]
        return self._ckpts[min(self._ckpts)]["state_sha"] if self._ckpts else None

    @property
    def head_tick(self) -> int | None:
        """The tick the next ``append`` must start at (= the tick of the state a ``checkpoint`` may record)."""
        return self.log_end

    def checkpoints(self, run_id: str | None = None) -> list[dict]:
        if run_id is None or run_id == self.run_id:
            self._ensure_index()
            return [dict(self._ckpts[t], run_id=self.run_id) for t in sorted(self._ckpts)]
        return [dict(r, run_id=run_id) for _, r in sorted(self._scan_ckpts(run_id).items())]

    def latest_checkpoint(self) -> dict | None:
        c = self.checkpoints()
        return c[-1] if c else None

    def chunks(self, run_id: str | None = None) -> list[dict]:
        if run_id is None or run_id == self.run_id:
            self._ensure_index()
            return copy.deepcopy(self._chunks)
        return self._scan_chunks(run_id)

    # ------------------------------------------------------------------ lineage (forks share parent history)
    def _lineage_full(self) -> list[tuple[str, int, int | None, str | None]]:
        """[(run_id, lo, hi, pin)] from this run to the root. Run ``run_id`` is authoritative for ticks [lo, hi)
        (hi None = open-ended); ``pin`` is the chunk-record digest at tick ``hi`` recorded by the descendant fork
        that set ``hi`` (None for manifests without one): it selects the exact version of the ancestor's history
        the fork was made from, even if the ancestor later resumed below ``hi`` and rewrote its tail."""
        out = []
        rid, hi, pin = self.run_dir().name, None, None
        seen = set()
        while rid is not None:
            if rid in seen:
                raise LogCorrupt(f"fork cycle at run {rid}")
            seen.add(rid)
            m = self.manifest_of(rid)
            par = m.get("parent")
            if par:
                lo = int(par["tick"])
            else:
                ck = self._scan_ckpts(rid) if rid != self.run_id else (self._ensure_index() or self._ckpts)
                lo = min(ck) if ck else 0
            out.append((rid, lo, hi, pin))
            if par:
                pt = int(par["tick"])
                if hi is None or pt < hi:
                    hi, pin = pt, par.get("history_digest")
                rid = par["run_id"]
            else:
                rid = None
        return out

    def lineage(self) -> list[tuple[str, int, int | None]]:
        """[(run_id, lo, hi)] from this run to the root: run ``run_id`` is authoritative for ticks in [lo, hi)
        (hi None = open-ended). A fork's history below its fork tick lives in its ancestors."""
        return [(rid, lo, hi) for rid, lo, hi, _ in self._lineage_full()]

    def _chunk_versions(self, run_id: str) -> dict[str, dict]:
        """Every chunk record of a run, live or superseded (moved to abandoned/ by resume), by record sha.
        Superseded records carry an in-memory ``_dir`` (where their payload files are)."""
        out = {r["record_sha"]: r for r in self.chunks(run_id)}
        ab = self.runs_dir / run_id / "abandoned"
        if ab.is_dir():
            for d in sorted(ab.iterdir()):
                ld = d / "log" if (d / "log").is_dir() else d
                for p in sorted(ld.glob("*.json")):
                    if p.name.startswith("."):
                        continue
                    raw = p.read_bytes()
                    try:
                        rec = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict) or rec.get("format") != CHUNK_FORMAT:
                        continue
                    sha = _sha(raw)
                    if sha not in out:
                        rec["record_sha"], rec["_dir"] = sha, str(ld)
                        out[sha] = rec
        return out

    def _segment_chunks(self, rid: str, lo: int, hi: int | None, pin: str | None) -> list[dict]:
        """The chunks of ancestor ``rid`` that make up the pinned history [lo, hi) (live log when it matches)."""
        live = self.chunks(rid)
        if hi is None or pin is None or hi <= lo:
            return live
        for r in live:
            if r["tick0"] + r["ticks"] == hi:
                if r["record_sha"] == pin:
                    return live
                break
        vers = self._chunk_versions(rid)
        out, cur = [], pin
        while True:
            r = vers.get(cur)
            if r is None:
                raise LogCorrupt(f"run {rid}: the history up to tick {hi} that a fork depends on (record "
                                 f"{str(cur)[:12]}) is missing from its log and abandoned/ segments")
            out.append(r)
            if r["tick0"] <= lo:
                break
            cur = r.get("prev")
        out.reverse()
        if out[0]["tick0"] != lo or out[-1]["tick0"] + out[-1]["ticks"] != hi or any(
                b["tick0"] != a["tick0"] + a["ticks"] for a, b in zip(out, out[1:])):
            raise LogCorrupt(f"run {rid}: pinned history [{lo}, {hi}) is not contiguous")
        return out

    def lineage_checkpoints(self) -> list[dict]:
        out = {}
        for rid, lo, hi, pin in reversed(self._lineage_full()):
            ok_ticks = None
            if hi is not None and pin is not None and hi > lo:
                seg = self._segment_chunks(rid, lo, hi, pin)
                live_end = {r["tick0"] + r["ticks"]: r["record_sha"] for r in self.chunks(rid)}
                ok_ticks = {lo} | {r["tick0"] + r["ticks"] for r in seg
                                   if live_end.get(r["tick0"] + r["ticks"]) == r["record_sha"]}
            for rec in self.checkpoints(rid):
                t = int(rec["tick"])
                if t >= lo and (hi is None or t <= hi) and (ok_ticks is None or t in ok_ticks):
                    out[t] = rec
        return [out[t] for t in sorted(out)]

    def _lineage_chunks(self, t0: int, t1: int) -> Iterator[tuple[str, dict]]:
        """Committed chunks (run_id, record) covering [t0, t1) in tick order, across the fork lineage (each
        ancestor contributes the version of its history pinned by the fork below it)."""
        segs = list(reversed(self._lineage_full()))
        t = t0
        for rid, lo, hi, pin in segs:
            if hi is not None and t >= hi:
                continue
            for rec in self._segment_chunks(rid, lo, hi, pin):
                a, b = rec["tick0"], rec["tick0"] + rec["ticks"]
                if b <= t:
                    continue
                if t >= t1 or (hi is not None and a >= hi):
                    break
                if a > t:
                    raise LogCorrupt(f"run {rid}: no committed chunk covers tick {t}")
                if hi is not None and b > hi:
                    raise LogCorrupt(f"run {rid}: chunk {a}..{b} straddles fork tick {hi}")
                yield rid, rec
                t = b
            if t >= t1:
                return
        if t < t1:
            raise StoreError(f"the recorded log ends at tick {t}, before the requested tick {t1}")

    def _payload(self, rid: str, rec: dict, kind: str) -> bytes | None:
        f = rec["files"].get(kind)
        if f is None:
            return None
        p = (Path(rec["_dir"]) if rec.get("_dir") else self.runs_dir / rid / "log") / f["name"]
        try:
            data = p.read_bytes()
        except FileNotFoundError:
            raise LogCorrupt(f"run {rid}: missing log file {f['name']}") from None
        if len(data) != f["size"] or _sha(data) != f["sha256"]:
            raise LogCorrupt(f"run {rid}: log file {f['name']} does not match its chunk record")
        return data

    def chunk_actions(self, rid: str, rec: dict) -> np.ndarray:
        return _npy_load(self._payload(rid, rec, "actions"))

    def chunk_events(self, rid: str, rec: dict) -> dict | None:
        data = self._payload(rid, rec, "events")
        return canon.deserialize(data) if data is not None else None

    def chunk_hashes(self, rid: str, rec: dict) -> np.ndarray | None:
        data = self._payload(rid, rec, "hashes")
        return _npy_load(data) if data is not None else None

    def actions(self, t0: int, t1: int) -> np.ndarray:
        """Recorded actions for ticks [t0, t1) across the lineage, int32[t1 - t0, A]."""
        parts = []
        for rid, rec in self._lineage_chunks(t0, t1):
            a = self.chunk_actions(rid, rec)
            parts.append(a[max(0, t0 - rec["tick0"]):min(rec["ticks"], t1 - rec["tick0"])])
        return np.concatenate(parts) if parts else np.zeros((0, self.cfg.n_agents), np.int32)

    def tick_hashes(self, t0: int, t1: int) -> list[str | None]:
        """Recorded per-tick state hashes for the states at ticks t0+1 .. t1 (None where trace < 3)."""
        out = []
        for rid, rec in self._lineage_chunks(t0, t1):
            h = self.chunk_hashes(rid, rec)
            for i in range(max(0, t0 - rec["tick0"]), min(rec["ticks"], t1 - rec["tick0"])):
                out.append(None if h is None else bytes(h[i]).hex())
        return out

    def events(self, t0: int, t1: int) -> dict[str, np.ndarray]:
        """Recorded per-tick events for ticks [t0, t1) (trace level >= 2 required)."""
        parts: dict[str, list] = {}
        for rid, rec in self._lineage_chunks(t0, t1):
            ev = self.chunk_events(rid, rec)
            if ev is None:
                raise StoreError(f"chunk at tick {rec['tick0']} of run {rid} has trace level "
                                 f"{rec['trace_level']} (< 2): no per-tick events")
            sl = slice(max(0, t0 - rec["tick0"]), min(rec["ticks"], t1 - rec["tick0"]))
            for k, v in ev.items():
                parts.setdefault(k, []).append(v[sl])
        return {k: np.concatenate(v) for k, v in parts.items()}

    # ------------------------------------------------------------------ writing
    def checkpoint(self, state: Mapping, learner_state: bytes | None = None) -> str:
        """Record ``state`` (which must be the run's head state) and optional learner bytes as one joint
        checkpoint. Returns the state sha (= ``canon.state_hash(state, cfg)``); blobs are deduplicated."""
        self._lock()
        self._ensure_index()
        cfg = self.cfg
        data = canon.serialize_state(state, cfg)
        sha = _sha(data)
        tick = int(np.asarray(state["tick"]))
        head = self.head_tick
        if head is not None and tick != head:
            raise StoreError(f"checkpoint of a state at tick {tick}, but the run's head is tick {head} (append the "
                             f"actions up to it first, or resume())")
        lsha = None
        if learner_state is not None:
            lbytes = bytes(learner_state)
            lsha = _sha(lbytes)
        prev = self._ckpts.get(tick)
        if prev is not None:
            if prev["state_sha"] != sha or (lsha is not None and prev.get("learner_sha") != lsha):
                raise StoreError(f"a different checkpoint is already recorded at tick {tick}")
            self._put_blob(data, ".c6s")                     # idempotent, but repairs a damaged blob
            if learner_state is not None:
                self._put_blob(lbytes, ".lrn")
            return sha
        self._put_blob(data, ".c6s")
        if learner_state is not None:
            self._put_blob(lbytes, ".lrn")
        rec = {"format": CKPT_FORMAT, "tick": tick, "state_sha": sha, "learner_sha": lsha,
               "learner_size": None if learner_state is None else len(lbytes)}
        _fault("checkpoint:blobs_written")
        self._write(self.run_dir() / "checkpoints" / f"{tick:0{_TICK_W}d}.json", _json_bytes(rec))
        _fault("checkpoint:committed")
        self._ckpts[tick] = rec
        return sha

    def append(self, tick0: int, actions, events=None, *, tick_hashes=None, end_state_hash: str | None = None,
               summary: Mapping | None = None, trace_level: int | None = None) -> dict:
        """Commit one segment of T ticks starting at ``tick0`` (must equal the head tick).

        ``actions``: int[T, A]. ``events``: per-tick events (list of dicts or stacked dict), required at trace >= 2
        and used for the trace-1 summary unless ``summary`` is given. ``tick_hashes``: T state digests (32-byte
        values or hex) of the states after each tick, required at trace 3. ``end_state_hash``: hash of the state
        after the segment (optional; verified by replay). Returns the chunk record."""
        self._lock()
        self._ensure_index()
        level = self.trace_level if trace_level is None else int(trace_level)
        if level not in TRACE_LEVELS:
            raise StoreError(f"trace level must be one of {TRACE_LEVELS}")
        head = self.head_tick
        if head is None:
            raise StoreError("checkpoint the run's initial state before appending actions")
        if int(tick0) != head:
            raise StoreError(f"append at tick {tick0}, but the log head is tick {head}")
        acts = np.asarray(actions)
        A = self.cfg.n_agents
        if acts.ndim != 2 or acts.shape[1] != A or acts.shape[0] < 1:
            raise StoreError(f"actions must be int[T>=1, {A}], got shape {acts.shape}")
        if acts.dtype.kind not in "iu":
            raise StoreError(f"actions must be integer, got {acts.dtype}")
        a32 = acts.astype(np.int32)
        if not np.array_equal(a32, acts):
            raise StoreError("actions do not fit int32")
        T = int(acts.shape[0])
        ev = stack_events(events, T) if (level >= 1 and events is not None) else None
        if level >= 2 and ev is None:
            raise StoreError("trace level >= 2 requires per-tick events")
        if level >= 1 and summary is None:
            if ev is None:
                raise StoreError("trace level >= 1 requires events or a summary")
            summary = summarize(ev)
        hashes = None
        if level >= 3:
            if tick_hashes is None or len(tick_hashes) != T:
                raise StoreError("trace level 3 requires one state hash per tick")
            hashes = np.stack([np.frombuffer(bytes.fromhex(h) if isinstance(h, str) else bytes(h), np.uint8)
                               for h in tick_hashes])
            if hashes.shape != (T, 32):
                raise StoreError("tick hashes must be 32-byte sha256 digests")
        stem = f"{int(tick0):0{_TICK_W}d}"
        logd = self.run_dir() / "log"
        files = {}
        payloads = [("actions", f"{stem}.actions.npy", _npy_bytes(a32))]
        if level >= 2:
            payloads.append(("events", f"{stem}.events.c6s", canon.serialize(ev, _events_schema(ev))))
        if hashes is not None:
            payloads.append(("hashes", f"{stem}.hashes.npy", _npy_bytes(hashes)))
        for kind, name, data in payloads:
            self._write(logd / name, data)
            files[kind] = {"name": name, "sha256": _sha(data), "size": len(data)}
            _fault(f"append:{kind}_written")
        prev = self._chunks[-1]["record_sha"] if self._chunks else self._ckpts[min(self._ckpts)]["state_sha"]
        rec = {"format": CHUNK_FORMAT, "tick0": int(tick0), "ticks": T, "n_agents": A, "trace_level": level,
               "files": files, "summary": dict(summary) if (level >= 1 and summary is not None) else None,
               "end_state_hash": end_state_hash, "prev": prev}
        raw = _json_bytes(rec)
        self._write(logd / f"{stem}.json", raw)
        _fault("append:committed")
        rec["record_sha"] = _sha(raw)
        self._chunks.append(rec)
        return dict(rec)

    def write_runner_meta(self, record: Mapping) -> None:
        """Append one line of wall-clock metadata (never hashed, never replayed; a torn last line is ignored)."""
        with open(self.run_dir() / "runner.jsonl", "a") as f:
            f.write(json.dumps(dict(record), sort_keys=True) + "\n")

    # ------------------------------------------------------------------ reading
    def load(self, sha: str) -> dict:
        """The world state with this sha (hash-verified, schema-checked)."""
        return canon.deserialize_state(self.get_blob(sha, ".c6s"), self.cfg)

    def load_learner(self, sha: str) -> bytes:
        return self.get_blob(sha, ".lrn")

    def checkpoint_by_sha(self, sha: str) -> dict:
        for rec in reversed(self.lineage_checkpoints()):
            if rec["state_sha"] == sha:
                return rec
        raise StoreError(f"{sha[:12]} is not a recorded checkpoint of run {self.run_id} or its ancestors")

    # ------------------------------------------------------------------ replay
    def replay(self, from_sha: str, to_tick: int | None = None, step_fn: StepFn | None = None, backend: str = "ref",
               *, verify: bool = True) -> dict:
        """Re-execute recorded actions from checkpoint ``from_sha`` up to ``to_tick`` (default: the head) and
        return that state. With ``verify``, every recorded checkpoint hash, chunk-end hash and trace-1 summary on
        the way is compared, and at trace >= 2 / 3 every tick's events / state hash; the first disagreement
        raises ``ReplayDivergence`` with the tick. Statistics of the last call are in ``self.last_replay``."""
        step = step_fn or resolve_step(backend)
        cfg, params = self.cfg, self.params
        state = self.load(from_sha)
        t = int(state["tick"])
        to_tick = self.head_tick if to_tick is None else int(to_tick)
        if to_tick < t:
            raise StoreError(f"to_tick {to_tick} is before the checkpoint's tick {t}")
        ckpts = {int(r["tick"]): r for r in self.lineage_checkpoints() if t < int(r["tick"]) <= to_tick}
        stats = {"from_tick": t, "to_tick": to_tick, "ticks": 0, "tick_hashes": 0, "events": 0, "checkpoints": 0,
                 "summaries": 0, "chunk_ends": 0}
        last_ok = t
        for rid, rec in (self._lineage_chunks(t, to_tick) if to_tick > t else ()):
            tick0, T = rec["tick0"], rec["ticks"]
            acts = self.chunk_actions(rid, rec)
            if acts.shape != (T, cfg.n_agents):
                raise LogCorrupt(f"run {rid}: chunk {tick0} actions have shape {acts.shape}")
            rev = self.chunk_events(rid, rec) if verify else None
            rh = self.chunk_hashes(rid, rec) if verify else None
            i0, i1 = t - tick0, min(T, to_tick - tick0)
            full = verify and i0 == 0 and i1 == T and rec.get("summary") is not None
            got_ev = [] if full else None
            for i in range(i0, i1):
                state, ev = step(cfg, params, state, acts[i])
                tt = tick0 + i + 1
                if int(np.asarray(state["tick"])) != tt:
                    raise ReplayDivergence(tt, "tick_counter", last_ok, tt, int(state["tick"]), rid)
                if not verify:
                    continue
                hx = None
                if rh is not None:
                    d = canon.state_digest(state, cfg)
                    if d != bytes(rh[i]):
                        raise ReplayDivergence(tt, "tick_hash", last_ok, bytes(rh[i]).hex(), d.hex(), rid)
                    hx = d.hex()
                    stats["tick_hashes"] += 1
                    last_ok = tt
                if rev is not None:
                    rec_ev = {k: v[i] for k, v in rev.items()}
                    if not _events_equal(rec_ev, ev):
                        raise ReplayDivergence(tt, "events", last_ok, _short(rec_ev), _short(ev), rid)
                    stats["events"] += 1
                if got_ev is not None:
                    got_ev.append(ev)
                if tt in ckpts:
                    hx = hx or canon.state_hash(state, cfg)
                    if hx != ckpts[tt]["state_sha"]:
                        raise ReplayDivergence(tt, "checkpoint", last_ok, ckpts[tt]["state_sha"], hx, rid)
                    stats["checkpoints"] += 1
                    last_ok = tt
                if tt == tick0 + T and rec.get("end_state_hash"):
                    hx = hx or canon.state_hash(state, cfg)
                    if hx != rec["end_state_hash"]:
                        raise ReplayDivergence(tt, "chunk_end_hash", last_ok, rec["end_state_hash"], hx, rid)
                    stats["chunk_ends"] += 1
                    last_ok = tt
            stats["ticks"] += i1 - i0
            if got_ev:
                s = summarize(stack_events(got_ev, T))
                if s != rec["summary"]:
                    raise ReplayDivergence(tick0 + T, "summary", last_ok, rec["summary"], s, rid)
                stats["summaries"] += 1
            t = tick0 + i1
        if t != to_tick:
            raise StoreError(f"replay stopped at tick {t}, before {to_tick}")
        self.last_replay = stats
        return state

    def verify(self, step_fn: StepFn | None = None, backend: str = "ref") -> dict:
        """Replay the whole lineage from its first checkpoint to this run's head, verifying everything."""
        first = self.lineage_checkpoints()[0]
        self.replay(first["state_sha"], self.head_tick, step_fn, backend)
        return dict(self.last_replay)

    # ------------------------------------------------------------------ forks
    def fork(self, sha: str, branch: str) -> str:
        """Create a child run whose history up to checkpoint ``sha`` is this run's (shared, not copied). The
        child's manifest references (parent run, sha, tick); its first checkpoint record is the fork point
        (with the parent's learner state, if any). Returns the child's run id."""
        if not _ID_RE.match(branch) or "/" in branch:
            raise StoreError(f"invalid branch name {branch!r}")
        rec = self.checkpoint_by_sha(sha)
        tick = int(rec["tick"])
        if tick > self.head_tick:
            raise StoreError("cannot fork beyond the run's head")
        child = f"{self.run_id}.{branch}"
        if not _ID_RE.match(child):
            raise StoreError(f"child run id {child!r} too long or invalid")
        cd = self.runs_dir / child
        if (cd / "manifest.json").exists():
            raise FileExistsError(f"run {child} already exists")
        # pin the exact history the child inherits: the digest of the lineage chunk record ending at the fork tick
        root_start = int(self.lineage_checkpoints()[0]["tick"])
        pin = None
        if tick > root_start:
            last = None
            for _rid, last in self._lineage_chunks(root_start, tick):
                pass
            if last is None or last["tick0"] + last["ticks"] != tick:
                raise LogCorrupt(f"no committed chunk ends at the fork tick {tick}")
            pin = last["record_sha"]
        m = self.manifest
        cm = {k: m[k] for k in ("format", "schema_version", "cfg", "cfg_json", "seed", "spec_hash", "params_hash",
                                "state_layout", "params_layout", "trace_level")}
        cm.update({"run_id": child, "branch": branch,
                   "parent": {"run_id": self.run_id, "sha": sha, "tick": tick, "history_digest": pin},
                   "code": code_commit(), "created_at": _now(),
                   "host": {"python": platform.python_version(), "numpy": np.__version__,
                            "platform": platform.platform()}, "meta": {}})
        cs = RunStore(self.root, child, durable=self.durable)
        try:
            cs._lock()
            if (cd / "manifest.json").exists():               # re-check under the child's lock
                raise FileExistsError(f"run {child} already exists")
            for sub in ("log", "checkpoints"):
                (cd / sub).mkdir(parents=True, exist_ok=True)
            crec = {"format": CKPT_FORMAT, "tick": tick, "state_sha": sha, "learner_sha": rec.get("learner_sha"),
                    "learner_size": rec.get("learner_size")}
            cs._write(cd / "checkpoints" / f"{tick:0{_TICK_W}d}.json", _json_bytes(crec))
            atomic_create(cd / "manifest.json", json.dumps(cm, sort_keys=True, indent=1).encode(), self.durable)
        finally:
            cs.close()
        (self.run_dir() / "forks").mkdir(exist_ok=True)
        self._write(self.run_dir() / "forks" / f"{branch}.json",
                    _json_bytes({"child": child, "sha": sha, "tick": tick}))
        return child

    # ------------------------------------------------------------------ crash recovery
    def resume(self, *, replay_tail: bool = False, step_fn: StepFn | None = None, backend: str = "ref"
               ) -> ResumePoint:
        """Bring the run to its last consistent point after an interruption and return it.

        Default: the latest joint (world + learner) checkpoint covered by the committed log; committed chunks
        after it, uncommitted payload files and temp files are moved to ``abandoned/`` so the next append starts
        exactly at the checkpoint (a deterministic policy then regenerates byte-identical chunks). With
        ``replay_tail`` (only meaningful without learner state), the committed tail is instead re-executed and
        verified, and a new checkpoint is written at the log end."""
        self._lock()
        self._reset_cache()
        rd = self.run_dir()
        abandoned: list[str] = []
        moved_to: Path | None = None

        def move(p: Path):
            nonlocal moved_to
            if moved_to is None:
                ab = rd / "abandoned"
                ab.mkdir(exist_ok=True)
                n = 1 + max([int(x.name) for x in ab.iterdir() if x.name.isdigit()] or [0])
                moved_to = ab / f"{n:04d}"
                moved_to.mkdir()
            sub = moved_to / p.parent.name                 # log/ or checkpoints/ (same names may exist in both)
            sub.mkdir(exist_ok=True)
            os.replace(p, sub / p.name)
            abandoned.append(str(p.relative_to(rd)))

        for sub in ("log", "checkpoints"):
            for p in sorted((rd / sub).glob(".*.tmp-*")):
                move(p)
        self._ensure_index()
        if not self._ckpts:
            raise StoreError(f"run {self.run_id} has no checkpoint to resume from")
        log_end = self.log_end
        # checkpoint records beyond the committed log (possible only if the filesystem lost renames) are unusable
        for tick in sorted(self._ckpts):
            if tick > log_end:
                move(rd / "checkpoints" / f"{tick:0{_TICK_W}d}.json")
        self._reset_cache()
        self._ensure_index()
        cands = sorted(self._ckpts)
        while True:
            c = cands[-1]
            rec = self._ckpts[c]
            try:
                self.get_blob(rec["state_sha"], ".c6s")
                if rec.get("learner_sha"):
                    self.get_blob(rec["learner_sha"], ".lrn")
                break
            except StoreError:
                if len(cands) == 1:
                    raise
                move(rd / "checkpoints" / f"{c:0{_TICK_W}d}.json")
                cands.pop()
        if replay_tail and self.log_end > c:
            state = self.replay(rec["state_sha"], self.log_end, step_fn, backend)
            sha = self.checkpoint(state)
            return ResumePoint(state, int(state["tick"]), sha, None, abandoned)
        # move committed chunks at/after c, then any payload file without a committed record
        committed = set()
        for r in self._chunks:
            names = [f["name"] for f in r["files"].values()] + [f"{r['tick0']:0{_TICK_W}d}.json"]
            if r["tick0"] >= c:
                for n in names:
                    if (rd / "log" / n).exists():
                        move(rd / "log" / n)
            else:
                committed.update(names)
        for p in sorted((rd / "log").iterdir()):
            if p.name not in committed and not p.name.startswith("."):
                move(p)
        self._reset_cache()
        self._ensure_index()
        if self.log_end != c:
            raise LogCorrupt(f"run {self.run_id}: after resume the log ends at {self.log_end}, expected {c}")
        state = self.load(rec["state_sha"])
        lst = self.load_learner(rec["learner_sha"]) if rec.get("learner_sha") else None
        return ResumePoint(state, c, rec["state_sha"], lst, abandoned)


def _short(ev: Mapping) -> dict:
    return {k: np.asarray(v).tolist() for k, v in sorted(ev.items())}


__all__ = ["RunStore", "StoreError", "StoreLocked", "LogCorrupt", "ReplayDivergence", "ResumePoint", "atomic_write",
           "config_from_json", "code_commit", "summarize", "stack_events", "resolve_step"]
