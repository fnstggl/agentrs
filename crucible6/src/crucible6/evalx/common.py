"""Shared pieces of the acceptance procedures: run context, criteria records, safe worker wrapper, digests."""
from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Context:
    raw_dir: Path
    procs: int = 14
    pilot: bool = False
    quick: bool = False
    scale: str = "full"            # full (evidence) | pilot (reduced, pilot seeds) | quick (tests)
    log_lines: list = field(default_factory=list)
    file_log: bool = True          # turned off once SHA256SUMS is written (the raw directory is then frozen)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log_lines.append(line)
        if not self.file_log:
            return
        try:
            with open(Path(self.raw_dir) / "run.log", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def path(self, *parts) -> Path:
        p = Path(self.raw_dir).joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def criterion(cid: str, description: str, threshold, value, passed: bool, **extra) -> dict:
    out = {"id": cid, "description": description, "threshold": threshold, "value": value, "pass": bool(passed)}
    out.update(extra)
    return out


def safe(fn):
    """Wrap a worker so an exception becomes {"error": traceback} (a failed unit is reported, never dropped)."""
    def wrapped(arg):
        try:
            return fn(arg)
        except Exception:                      # noqa: BLE001 - reported as a failure of this unit
            return {"error": traceback.format_exc(), "arg": repr(arg)[:300]}
    wrapped.__name__ = getattr(fn, "__name__", "wrapped")
    return wrapped


def _safe_call(packed):
    fn, arg = packed
    return safe(fn)(arg)


def jsonl_write(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=_default) + "\n")


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def events_digest(ev: dict, n_reactions: int) -> bytes:
    """sha256 of one tick's events in a backend-neutral canonical form: sorted keys, int64 little-endian values,
    reaction counts truncated to the world's canonical R (the batched layout pads them with zeros)."""
    h = hashlib.sha256()
    for k in sorted(ev):
        v = np.asarray(ev[k]).astype("<i8")
        if k in ("rx_cell_count", "rx_agent_count"):
            if v.shape[-1] > n_reactions and v[..., n_reactions:].any():
                h.update(b"PADDED-REACTION-FIRED")
            v = v[..., :n_reactions]
        h.update(k.encode() + b"\0" + str(v.shape).encode() + b"\0" + np.ascontiguousarray(v).tobytes())
    return h.digest()


def save_world(path: Path, params: dict, state0: dict) -> None:
    np.savez(path, **{f"p__{k}": np.asarray(v) for k, v in params.items()},
             **{f"s__{k}": np.asarray(v) for k, v in state0.items()})


def load_world(path: Path, cfg) -> tuple[dict, dict]:
    from .. import schema
    z = np.load(path, allow_pickle=False)
    R = int(z["p__rx_reactants"].shape[0])
    S = int(z["p__src_species"].shape[0])
    params = {name: z[f"p__{name}"] for name, _, _ in schema.param_fields(cfg, R, S)}
    state0 = {name: z[f"s__{name}"] for name, _, _ in schema.state_fields(cfg)}
    return params, state0


def first_mismatch(a: np.ndarray, b: np.ndarray):
    """Index of the first differing row of two digest arrays [T, 32] (None if equal and same length)."""
    a, b = np.asarray(a), np.asarray(b)
    n = min(len(a), len(b))
    neq = np.flatnonzero(np.any(a[:n] != b[:n], axis=1))
    if neq.size:
        return int(neq[0])
    return None if len(a) == len(b) else n


__all__ = ["Context", "criterion", "safe", "jsonl_write", "events_digest", "save_world", "load_world",
           "first_mismatch"]
