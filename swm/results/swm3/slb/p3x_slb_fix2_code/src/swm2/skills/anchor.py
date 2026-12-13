"""SWM3 audit round 2 (SK-01 / SK-02 / SK-03): the integrity anchor of the skill library and its run log.

Admission status is DERIVED (``SkillLibrary.status_errors``), never trusted as stored. Two things make the derivation
resistant to a record that was written by hand:

* ``RunLog`` -- ``<data dir>/skill_runs.jsonl``, append-only: one line per validation run (static gate, L1 / L2
  case, contract rung, component re-validation) and per settled live use (L3), written by the code that RAN it::

      {id, ts, record_id, code_digest, level, case, verdict, backend, run_id, log_digest, detail, key_id, mac}

  ``log_digest`` is the SHA-256 of the broker log of that run (``digest``); ``mac`` is an HMAC-SHA256 of the line
  under the anchor key. An evidence item of a record counts only if it names a run id (``detail["run"]``) that
  resolves here to a line whose MAC verifies, that is about this record id, this code digest, this level / case /
  verdict, and whose log digest equals the one the evidence item states.

* the record anchor -- ``meta["anchor"] = {alg, key_id, mac}``: an HMAC over the record's whole stored payload
  (so in particular over its id, code digest, status, lifecycle history head, contract digest, effects, effect
  contract, evidence list and regression cases), recomputed by ``SkillLibrary`` at every write.

The key (32 random bytes) is NOT in the system root: ``SWM_SKILLS_ANCHOR_KEY`` names its file, default
``${XDG_STATE_HOME:-~/.local/state}/swm/skills_anchor.key`` (created on first use, mode 0600). ``SkillLibrary``
refuses a key file that lies inside the system root.

THREAT MODEL (exactly):

  DEFENDS  an actor who can write the files of the system root (the knowledge repository, llm_calls.jsonl,
           skill_runs.jsonl, traces / audit files) but cannot read the anchor key: a hand-edited or hand-written
           record (status, evidence rows, history deleted or recomputed with the public unkeyed hash, contract
           emptied, effects widened), a fabricated run-log line, a record or run-log line copied from another
           library that was anchored under another key. Each fails verification, and the record is then treated as
           NOT admitted (not listed, not executed) until it is re-validated (``admission.migrate_unverified``).
           The same happens -- by design -- to a root that was moved to another machine or another user account.
  DOES NOT DEFEND
         * an actor who can read the key file (the same OS user, root, a backup of the home directory): they can
           compute valid MACs. The anchor is tamper EVIDENCE against writers of the root, not a sandbox boundary;
         * code running inside the process (it can call the library API, which holds the key);
         * replay of a GENUINE older state of the same record under the same key (an older payload with its own
           valid anchor, e.g. a git checkout of an earlier commit of the repository): it verifies, because it was
           true once. Rolling back the repository is an operation the system itself performs on resume;
         * deletion: removing run-log lines or records only removes evidence (the affected records stop verifying);
         * a lost key: every record then needs ``migrate_unverified`` (the safe direction).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

KEY_ENV = "SWM_SKILLS_ANCHOR_KEY"
ALG = "hmac-sha256"
RUN_LOG_NAME = "skill_runs.jsonl"


class AnchorError(RuntimeError):
    pass


def default_key_path() -> Path:
    p = os.environ.get(KEY_ENV)
    if p:
        return Path(p).expanduser()
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state) / "swm" / "skills_anchor.key"


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def load_key(path: str | Path | None = None, *, forbid_under: list[Path] | tuple[Path, ...] = ()) -> bytes:
    """The anchor key at ``path`` (default: ``default_key_path()``), created on first use. Refused when the file
    lies inside one of ``forbid_under`` (the system root): a key that travels with the root anchors nothing."""
    p = Path(path).expanduser() if path else default_key_path()
    for root in forbid_under:
        if _inside(p, Path(root)):
            raise AnchorError(f"the anchor key {p} lies inside the system root {root}: it must be stored outside "
                              f"(set {KEY_ENV})")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass                                  # another process created it first: read theirs
        else:
            with os.fdopen(fd, "wb") as f:
                f.write(os.urandom(32).hex().encode() + b"\n")
    for _ in range(50):                           # a concurrent creator may not have written yet
        raw = p.read_bytes().strip()
        if len(raw) >= 32:
            return raw
        time.sleep(0.02)
    raise AnchorError(f"the anchor key file {p} is empty or too short")


def key_id(key: bytes) -> str:
    return hashlib.sha256(b"swm-skills-anchor-id:" + key).hexdigest()[:12]


def canon(x: Any) -> str:
    """Canonical JSON after one JSON round trip (what a stored payload looks like when it is read back)."""
    return json.dumps(json.loads(json.dumps(x, default=str)), sort_keys=True, separators=(",", ":"))


def mac(key: bytes, domain: str, x: Any) -> str:
    return hmac.new(key, (domain + "\n" + canon(x)).encode(), hashlib.sha256).hexdigest()


def digest(x: Any) -> str:
    """SHA-256 of a broker log (or any JSON evidence body)."""
    return hashlib.sha256(canon(x).encode()).hexdigest()


def payload_mac(key: bytes, payload: dict[str, Any]) -> str:
    """The record anchor: an HMAC over the whole payload except the anchor itself."""
    body = dict(payload)
    body["meta"] = {k: v for k, v in (payload.get("meta") or {}).items() if k != "anchor"}
    return mac(key, "skills.record", body)


RUN_FIELDS = ("id", "ts", "record_id", "code_digest", "level", "case", "verdict", "backend", "run_id", "log_digest",
              "detail", "key_id")


class RunLog:
    """The append-only log of validation runs and settled uses (see the module docstring)."""

    def __init__(self, path: str | Path, key: bytes) -> None:
        self.path = Path(path)
        self._key = key
        self._sig: tuple | None = None
        self._rows: dict[str, dict[str, Any]] = {}

    def append(self, *, record_id: str, code_digest: str, level: str, case: str, verdict: str, backend: str = "",
               run_id: str = "", log: Any = None, log_digest: str = "", detail: dict[str, Any] | None = None
               ) -> dict[str, Any]:
        body = {"ts": time.time(), "record_id": record_id, "code_digest": code_digest, "level": level,
                "case": case, "verdict": verdict, "backend": backend, "run_id": run_id,
                "log_digest": log_digest or digest(log if log is not None else []),
                "detail": json.loads(json.dumps(detail or {}, default=str)), "key_id": key_id(self._key)}
        body["id"] = "vr-" + hashlib.sha256((canon(body) + os.urandom(8).hex()).encode()).hexdigest()[:20]
        row = {**body, "mac": mac(self._key, "skills.run", body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(row, sort_keys=True) + "\n").encode()
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)                    # one O_APPEND write per line: whole lines, also across processes
        finally:
            os.close(fd)
        self._rows[row["id"]] = row
        return row

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            st = self.path.stat()
            sig = (st.st_size, st.st_mtime_ns)
        except OSError:
            self._sig, self._rows = None, {}
            return self._rows
        if sig != self._sig:
            rows: dict[str, dict[str, Any]] = {}
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and isinstance(r.get("id"), str):
                    rows.setdefault(r["id"], r)       # a later line cannot replace an earlier one of the same id
            self._sig, self._rows = sig, rows
        return self._rows

    def get(self, rid: str) -> tuple[dict[str, Any] | None, str]:
        """(the verified row, "") or (None, why it does not count)."""
        r = self._load().get(str(rid))
        if r is None:
            return None, f"run {rid!r} is not in the run log"
        body = {k: r.get(k) for k in RUN_FIELDS}
        if set(r) != set(RUN_FIELDS) | {"mac"} or not hmac.compare_digest(
                str(r.get("mac")), mac(self._key, "skills.run", body)):
            return None, f"run {rid!r}: the run-log line does not verify under this library's anchor key"
        return r, ""

    def rows(self, record_id: str | None = None) -> list[dict[str, Any]]:
        """Every VERIFIED row (optionally of one record), in file order."""
        out = []
        for rid, r in self._load().items():
            if record_id is not None and r.get("record_id") != record_id:
                continue
            row, _ = self.get(rid)
            if row is not None:
                out.append(row)
        return out


__all__ = ["KEY_ENV", "ALG", "RUN_LOG_NAME", "AnchorError", "default_key_path", "load_key", "key_id", "canon", "mac",
           "digest", "payload_mac", "RunLog"]
