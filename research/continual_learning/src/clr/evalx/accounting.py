"""Evaluator-side resource accounting (evalx v1.4, EVAL-P5; DIRECTIVE Part 5 §25 E-B12, §27 matching).

Persistent bytes are MEASURED by the evaluator from the learner's serialised state, never taken from the learner's
self-report:
  * the learner process writes ``state_dict()`` with ``clr.verify.save_state`` (the same file the kill-and-restart
    persistence check loads, i.e. everything ``load_state_dict`` needs for a resume);
  * the evaluator opens that file itself and counts every array / tensor leaf at its stored dtype (``array_bytes``,
    from the .npy headers: shape x itemsize) plus every non-array leaf (int, float, str, bool, None) at the length of
    its JSON encoding (``scalar_bytes``). ``state_bytes = array_bytes + scalar_bytes`` is THE measured persistent size.
    Format overhead (zip headers, per-array integrity digests, tree structure) is reported separately as
    ``file_bytes`` (on-disk size) and is not charged to the learner.
  * arrays a learner regenerates from a seed (e.g. clr.analytic.FeatureMap, verified by content hash at load) are not
    in the serialised state, so they are not in ``state_bytes``; a learner MAY declare them as
    ``resources()["regenerable_bytes"]``; ``strict_bytes = state_bytes + declared regenerable bytes`` is reported as
    the E-B12 "strict" frontier, ``state_bytes`` as the "regenerable-excluded" one. Budgets bind on ``state_bytes``
    unless a cell declares ``budget_basis: "strict"``.
Scope: bytes are measured at every evaluation row and at every kill-and-restart point (the maximum over those
points, not over every training event; a learner whose state spikes between rows and shrinks again is not caught).

CPU time of the learner process is measured by the evaluator from /proc: per call, the difference of the summed
``/proc/<pid>/task/*/schedstat`` run times (nanosecond resolution) is attributed to the call's category (train /
query / state / other); at process end the total from ``/proc/<pid>/stat`` (utime + stime, all threads, 10 ms ticks)
is recorded too, and the part not attributed to any call is reported as ``unattributed``.
"""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from typing import Any, Optional

import numpy as np

CATEGORIES = {"observe": "train", "observe_many": "train", "end_task": "train",
              "predict": "query", "predict_rows": "query", "route": "query",
              "save": "state", "load": "state", "state_digest": "state", "integrity_manifest": "state"}
UNDERREPORT_REL = 0.10        # self-report below measured by more than 10% ...
UNDERREPORT_ABS = 16384       # ... and by more than 16 KiB (rng / counter / config leaves honest learners omit)


def category(op: str) -> str:
    return CATEGORIES.get(op, "other")


# =====================================================================================================================
# bytes
# =====================================================================================================================
def _npy_nbytes(fh) -> tuple[int, str, list]:
    from numpy.lib import format as npf
    ver = npf.read_magic(fh)
    if ver == (1, 0):
        shape, _, dtype = npf.read_array_header_1_0(fh)
    else:
        shape, _, dtype = npf.read_array_header_2_0(fh)
    n = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    return n * int(np.dtype(dtype).itemsize), str(np.dtype(dtype)), list(shape)


def measure_state_file(path: str, breakdown_depth: int = 2) -> dict:
    """Measure a clr.verify.save_state file (see module docstring). Never loads the arrays (headers only)."""
    file_bytes = os.path.getsize(path)
    arr: dict[str, int] = {}
    with zipfile.ZipFile(path) as z:
        meta = None
        for info in z.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            with z.open(info) as fh:
                if name == "__meta__":
                    raw = fh.read()
                    from numpy.lib import format as npf
                    import io
                    meta = json.loads(npf.read_array(io.BytesIO(raw)).tobytes().decode())
                    meta_bytes = len(raw)
                else:
                    arr[name] = _npy_nbytes(fh)[0]
    if meta is None:
        raise ValueError(f"{path}: not a clr.verify state file (no __meta__)")
    by: dict[str, int] = {}
    tot = {"array": 0, "scalar": 0, "n_arrays": 0, "n_scalars": 0}

    def add(p: list, nb: int) -> None:
        key = ".".join(str(x) for x in p[:breakdown_depth]) or "<root>"
        by[key] = by.get(key, 0) + nb

    def walk(n: dict, p: list) -> None:
        t = n["t"]
        if t == "dict":
            for _kt, k, v in n["items"]:
                walk(v, p + [k])
        elif t in ("list", "tuple"):
            for i, v in enumerate(n["v"]):
                walk(v, p + [f"[{i}]"] if len(p) < breakdown_depth else p)
        elif t in ("np", "npscalar", "pt"):
            nb = arr.get(n["ref"], 0)          # "pt" tensors are stored as raw uint8 bytes = the tensor's nbytes
            tot["array"] += nb
            tot["n_arrays"] += 1
            add(p, nb)
        else:
            nb = len(json.dumps(n.get("v"))) if t != "none" else 4
            tot["scalar"] += nb
            tot["n_scalars"] += 1
            add(p, nb)

    walk(meta["tree"], [])
    return {"state_bytes": tot["array"] + tot["scalar"], "array_bytes": tot["array"], "scalar_bytes": tot["scalar"],
            "n_arrays": tot["n_arrays"], "n_scalars": tot["n_scalars"], "file_bytes": int(file_bytes),
            "meta_bytes": int(meta_bytes), "by_key": dict(sorted(by.items(), key=lambda kv: -kv[1])[:24])}


def measure_state(state: Any, tmpdir: Optional[str] = None) -> dict:
    """Same measurement for an in-process state dict (used by baseline sizing rules): serialise with
    clr.verify.save_state to a temporary file and measure the file, so the semantics are identical by construction."""
    from ..verify import save_state
    d = tempfile.mkdtemp(prefix="clr-bytes-", dir=tmpdir)
    p = os.path.join(d, "s.npz")
    try:
        save_state(state, p)
        return measure_state_file(p)
    finally:
        for f in (p, p + ".sha256"):
            if os.path.exists(f):
                os.remove(f)
        os.rmdir(d)


def underreport_check(self_report: Any, measured: int) -> dict:
    """Compare a learner's self-reported persistent_bytes with the evaluator's measurement at the same point."""
    if not isinstance(self_report, (int, float)) or isinstance(self_report, bool):
        return {"self_report": None, "measured": int(measured), "status": "not_reported"}
    gap = float(measured) - float(self_report)
    under = gap > max(UNDERREPORT_REL * float(measured), UNDERREPORT_ABS)
    return {"self_report": float(self_report), "measured": int(measured),
            "ratio_self_to_measured": float(self_report) / measured if measured else None,
            "status": "UNDERREPORTED" if under else "ok"}


# =====================================================================================================================
# CPU
# =====================================================================================================================
def proc_cpu_ns(pid: Optional[int]) -> Optional[int]:
    """Sum of on-CPU time (ns) of every live thread of `pid` (/proc/<pid>/task/*/schedstat, first field)."""
    if pid is None:
        return None
    tot = 0
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{t}/schedstat") as f:
                    tot += int(f.read().split()[0])
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return None
    return tot


def proc_cpu_stat_s(pid: Optional[int]) -> Optional[float]:
    """utime + stime of the whole thread group (incl. exited threads), seconds (/proc/<pid>/stat, clock ticks)."""
    if pid is None:
        return None
    try:
        with open(f"/proc/{pid}/stat") as f:
            s = f.read()
        fields = s[s.rfind(")") + 2:].split()
        tick = os.sysconf("SC_CLK_TCK")
        return (int(fields[11]) + int(fields[12])) / tick
    except (OSError, ValueError, IndexError):
        return None


class CpuMeter:
    """Per learner process: attributes schedstat deltas around every call to the call's category."""

    def __init__(self) -> None:
        self.by_cat = {"train": 0, "query": 0, "state": 0, "other": 0}
        self.by_op: dict[str, int] = {}
        self.last_ns: Optional[int] = 0          # a new process starts at 0 ns: startup is attributed to init
        self.total_stat_s: Optional[float] = None
        self.total_ns_final: Optional[int] = None

    def mark(self, pid: Optional[int], op: str) -> None:
        """Attribute the CPU used since the previous mark to `op` (called after each reply)."""
        now = proc_cpu_ns(pid)
        if now is None or self.last_ns is None:
            self.last_ns = now
            return
        d = max(0, now - self.last_ns)
        self.by_cat[category(op)] += d
        self.by_op[op] = self.by_op.get(op, 0) + d
        self.last_ns = now

    def before(self, pid: Optional[int]) -> None:
        """Re-baseline before a call (CPU used between calls is idle-loop noise, attributed to 'other')."""
        now = proc_cpu_ns(pid)
        if now is not None and self.last_ns is not None and now > self.last_ns:
            tag = "<startup>" if not self.by_op else "<between-calls>"
            self.by_cat["other"] += now - self.last_ns
            self.by_op[tag] = self.by_op.get(tag, 0) + now - self.last_ns
        self.last_ns = now

    def finish(self, pid: Optional[int]) -> None:
        """Read the totals before the process is reaped."""
        if self.total_stat_s is None:
            self.total_stat_s = proc_cpu_stat_s(pid)
            self.total_ns_final = proc_cpu_ns(pid)

    def summary(self) -> dict:
        att = sum(self.by_cat.values())
        out = {f"{k}_s": v / 1e9 for k, v in self.by_cat.items()}
        out["attributed_s"] = att / 1e9
        out["total_stat_s"] = self.total_stat_s
        out["total_schedstat_s"] = None if self.total_ns_final is None else self.total_ns_final / 1e9
        out["unattributed_s"] = None if self.total_stat_s is None else self.total_stat_s - att / 1e9
        out["by_op_s"] = {k: v / 1e9 for k, v in sorted(self.by_op.items())}
        return out


def merge_cpu(summaries: list[dict]) -> dict:
    keys = ("train_s", "query_s", "state_s", "other_s", "attributed_s", "total_stat_s", "total_schedstat_s")
    out = {}
    for k in keys:
        vals = [s.get(k) for s in summaries]
        out[k] = None if any(v is None for v in vals) else float(sum(vals))
    out["n_processes"] = len(summaries)
    return out
