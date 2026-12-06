"""Provenance for acceptance evidence (MASTER_SPEC Part 23): code commit and cleanliness, dependency versions,
hardware, checksummed raw outputs, atomic JSON writes. Metadata only: nothing here feeds a world transition."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]          # crucible6/src/crucible6
C6_DIR = PKG_DIR.parents[1]                             # crucible6/
REPO_DIR = C6_DIR.parent
EVIDENCE_DIR = C6_DIR / "evidence"
PROCEDURES_MD = EVIDENCE_DIR / "PROCEDURES.md"
DEFAULT_RAW_ROOT = Path("/workspace/crucible6-runs/acceptance")


def _git(*args, cwd=None) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(cwd or C6_DIR), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_state() -> dict:
    """HEAD commit, branch, and whether the evidence-relevant paths are dirty: crucible6/src and crucible6/scripts
    (tracked changes AND untracked files: a new module changes behaviour) and crucible6/evidence/PROCEDURES.md (the
    preregistration)."""
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    paths = [str(C6_DIR / "src"), str(C6_DIR / "scripts"), str(PROCEDURES_MD)]
    st = _git("status", "--porcelain", "--untracked-files=all", "--", *paths)
    dirty_files = [ln[3:] for ln in (st or "").splitlines() if ln.strip() and "__pycache__" not in ln]
    proc_blob = _git("rev-parse", f"HEAD:crucible6/evidence/PROCEDURES.md")
    return {"commit": commit, "branch": branch, "dirty": bool(dirty_files) if st is not None else None,
            "dirty_files": dirty_files[:50], "procedures_md_git_blob": proc_blob}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()}
    for mod in ("jax", "jaxlib", "flax", "optax"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "unknown")
    return out


def hardware() -> dict:
    model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem = int(line.split()[1]) // 1024
                break
    except OSError:
        pass
    aff = sorted(os.sched_getaffinity(0))
    return {"cpu_model": model, "affinity": _ranges(aff), "n_affinity_cores": len(aff),
            "n_cpus_host": os.cpu_count(), "mem_total_mib": mem, "loadavg_at_start": list(os.getloadavg()),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
            "gpu_used": False}


def _ranges(xs: list[int]) -> str:
    if not xs:
        return ""
    out, a, b = [], xs[0], xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
        else:
            out.append(f"{a}-{b}" if a != b else f"{a}")
            a = b = x
    out.append(f"{a}-{b}" if a != b else f"{a}")
    return ",".join(out)


def cpu_seconds() -> float:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_sha256sums(root: Path) -> tuple[str, int, int]:
    """Write ``root/SHA256SUMS`` over every file below root (sorted relative paths). Returns (sha256 of the SHA256SUMS
    file, file count, total bytes)."""
    root = Path(root)
    lines, n, total = [], 0, 0
    for f in sorted(root.rglob("*")):
        if f.is_file() and f != root / "SHA256SUMS":
            lines.append(f"{sha256_file(f)}  {f.relative_to(root)}")
            n += 1
            total += f.stat().st_size
    text = "\n".join(lines) + "\n"
    (root / "SHA256SUMS").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest(), n, total


def tree_digest(root: Path, exclude=()) -> dict:
    """sha256 over sorted (relative path, file sha256) of every file below root, minus excluded top-level names or
    relative-path prefixes (for byte-identity comparisons of store directories)."""
    root = Path(root)
    h = hashlib.sha256()
    n = 0
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = str(f.relative_to(root))
        if any(rel == e or rel.startswith(e.rstrip("/") + "/") for e in exclude):
            continue
        h.update(f"{rel}\0{sha256_file(f)}\n".encode())
        n += 1
    return {"sha256": h.hexdigest(), "files": n}


def write_json(path: Path, obj, indent: int = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=indent, sort_keys=False, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


__all__ = ["git_state", "versions", "hardware", "cpu_seconds", "sha256_file", "write_sha256sums", "tree_digest",
           "write_json", "utc_stamp", "utc_iso", "PKG_DIR", "C6_DIR", "EVIDENCE_DIR", "PROCEDURES_MD",
           "DEFAULT_RAW_ROOT"]
