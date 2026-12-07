"""R2 crash resume for m3_pilot train (E12/v2 prerequisite; EL_E12v2_proposal.md section 3, lead approval D6-64).

A run directory written by `run_training`:

  COMPARED (deterministic, byte-identical between an uninterrupted and an interrupted-and-resumed execution):
    identity.json        the run's identity (written once; every re-invocation must match it byte for byte)
    meta.json            identity-derived metadata for evaluation (no wall-clock fields)
    init.msgpack         PL.save of the initial learner state
    curve.jsonl          one row per update
    checkpoints.jsonl    one commit record per checkpoint
    state_UUUUU.msgpack  the full trainer carry at update U (minus the constant pool tensors)
    ckpt_UUUUU.msgpack   PL.save(state) at update U (the evaluation format)
    final.msgpack        PL.save(state) at the last update (part of the last checkpoint)
    complete.json        written last; its presence means the run is complete
  NOT COMPARED (wall-clock or per-execution):
    train.log            human log with times, resume and refusal records
    timing.jsonl         wall-clock times per process start, chunk and end
    SHA256SUMS           manifest of every file (it covers the uncompared files too)
    aside/               everything set aside on resume: abandoned curve tails, torn records, refused or uncommitted
                         checkpoint files, leftover .tmp files

Write protocol per chunk (the chunk size divides ckpt_every):
  1. compute the chunk;
  2. append its curve rows to curve.jsonl and fsync;
  3. at a checkpoint update, for each file: write <name>.tmp, fsync, rename, then fsync the directory;
  4. append the commit record {u, files: {name: {sha256, bytes}}, curve_rows, curve_prefix_sha256} to
     checkpoints.jsonl and fsync.

A checkpoint exists only when its record line is complete and every file it lists verifies.

Resume means re-invoking the identical command:
  * check identity.json (and meta.json, init.msgpack) against the recomputed bytes; refuse on any difference, before
    any write;
  * with complete.json present, exit without writing;
  * scan checkpoints.jsonl and keep the longest prefix of valid records. A torn last line is uncommitted. A record
    whose files fail verification is REFUSED: never loaded, set aside, and every record after it is set aside too.
  * restore the newest kept checkpoint's carry (pool tensors from the freshly built env), truncate curve.jsonl to its
    rows after checking the prefix sha256, set aside the tail and any uncommitted protocol files, then continue.

Kill hooks (m3_killhook) are inert unless the E12/v2 orchestrator sets CRUCIBLE6_E12V2_KILL.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import m3_killhook as KH

POOL_KEYS = ("pool_p", "pool_s")                # constant env tensors, rebuilt from the recorded pool
UNCOMPARED = ("train.log", "timing.jsonl", "SHA256SUMS")
ASIDE = "aside"


class RefusedResume(RuntimeError):
    """A re-invocation does not match the run directory (identity, metadata, or an unreadable directory)."""


# ------------------------------------------------------------------------------------------------ files
def canonical(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fsync_dir(d: Path) -> None:
    fd = os.open(str(d), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes, ckpt_file: bool = False) -> None:
    """<name>.tmp, fsync, rename, fsync dir. ckpt_file: the ckpt_partial kill stage counts this write."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        frac = KH.partial("ckpt_partial") if ckpt_file else None
        if frac is not None:
            os.write(fd, data[:int(frac * len(data))])
            KH.die()
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def append_durable(path: Path, data: bytes, partial_stage: str | None = None) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        frac = KH.partial(partial_stage) if partial_stage else None
        if frac is not None:
            os.write(fd, data[:int(frac * len(data))])
            KH.die()
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)


def set_aside(out: Path, path: Path, why: str, log) -> None:
    d = out / ASIDE
    d.mkdir(exist_ok=True)
    n = len(list(d.iterdir()))
    dst = d / f"{n:04d}-{path.name}"
    os.replace(path, dst)
    _fsync_dir(d)
    log(f"set aside {path.name} -> {ASIDE}/{dst.name} ({why})")


def set_aside_bytes(out: Path, name: str, data: bytes, why: str, log) -> None:
    d = out / ASIDE
    d.mkdir(exist_ok=True)
    n = len(list(d.iterdir()))
    atomic_write(d / f"{n:04d}-{name}", data)
    log(f"set aside {len(data)} bytes of {name} -> {ASIDE}/{n:04d}-{name} ({why})")


def compared_files(d: Path) -> list:
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in UNCOMPARED)


# ------------------------------------------------------------------------------------------------ the carry
def carry_bytes(carry, header: dict) -> bytes:
    """The full trainer carry minus the constant pool tensors: one npz-like msgpack of path -> array, sorted."""
    import jax
    from flax import serialization
    flat, _ = jax.tree_util.tree_flatten_with_path(jax.device_get(carry))
    leaves = {}
    for path, x in flat:
        key = jax.tree_util.keystr(path)
        if any(f"'{k}'" in key for k in POOL_KEYS):
            continue
        leaves[key] = np.asarray(x)
    body = {"header": json.dumps(header, sort_keys=True), "leaves": {k: leaves[k] for k in sorted(leaves)}}
    return serialization.msgpack_serialize(body)


def carry_from_bytes(data: bytes, template):
    """Restore a carry: every leaf from `data` except the pool tensors, which come from `template` (the freshly
    initialised carry of the same identity). Leaf set, shapes and dtypes must match exactly."""
    import jax
    from flax import serialization
    body = serialization.msgpack_restore(data)
    leaves = body["leaves"]
    flat, treedef = jax.tree_util.tree_flatten_with_path(template)
    out, seen = [], set()
    for path, x in flat:
        key = jax.tree_util.keystr(path)
        if any(f"'{k}'" in key for k in POOL_KEYS):
            out.append(x)
            continue
        if key not in leaves:
            raise RefusedResume(f"checkpoint lacks carry leaf {key}")
        a = np.asarray(leaves[key])
        t = np.asarray(jax.device_get(x)) if not hasattr(x, "shape") else x
        if tuple(a.shape) != tuple(t.shape) or str(a.dtype) != str(t.dtype):
            raise RefusedResume(f"carry leaf {key}: {a.dtype}{a.shape} != {t.dtype}{tuple(t.shape)}")
        out.append(a)
        seen.add(key)
    extra = set(leaves) - seen
    if extra:
        raise RefusedResume(f"checkpoint has unknown carry leaves {sorted(extra)[:5]}")
    return jax.tree_util.tree_unflatten(treedef, out), json.loads(body["header"])


# ------------------------------------------------------------------------------------------------ commit records
def read_records(out: Path, log):
    """Valid commit records (a prefix of checkpoints.jsonl): a torn last line is uncommitted and set aside; a record
    whose files do not verify is refused, and it and every later record are set aside with their files."""
    p = out / "checkpoints.jsonl"
    if not p.exists():
        return []
    raw = p.read_bytes()
    lines = raw.split(b"\n")
    complete, tail = lines[:-1], lines[-1]            # bytes after the last newline: a torn record
    recs, keep = [], 0
    refused_at = None
    for i, ln in enumerate(complete):
        try:
            r = json.loads(ln)
            if not isinstance(r, dict) or "u" not in r or "files" not in r:
                raise ValueError("not a commit record")
        except Exception as ex:                          # noqa: BLE001 - a corrupt complete line
            refused_at, why = i, f"record {i} unreadable ({ex!r:.80})"
            break
        bad = []
        for name, f in r["files"].items():
            fp = out / name
            if not fp.exists():
                bad.append(f"{name} missing")
                continue
            b = fp.read_bytes()
            if len(b) != f["bytes"] or sha256(b) != f["sha256"]:
                bad.append(f"{name} fails verification ({len(b)} bytes, sha {sha256(b)[:12]})")
        if bad:
            refused_at, why = i, f"checkpoint u={r['u']} REFUSED: " + "; ".join(bad)
            break
        recs.append(r)
        keep += len(ln) + 1
    if refused_at is not None:
        log(why)
        for r in [json.loads(x) for x in complete[refused_at:] if _is_json(x)]:
            for name in r.get("files", {}):
                if (out / name).exists():
                    set_aside(out, out / name, f"refused or after a refused checkpoint (u={r.get('u')})", log)
    if refused_at is not None or tail:
        set_aside_bytes(out, "checkpoints.jsonl", raw[keep:], "records not kept (torn or refused)", log)
        fd = os.open(str(p), os.O_WRONLY)
        try:
            os.ftruncate(fd, keep)
            os.fsync(fd)
        finally:
            os.close(fd)
    return recs


def _is_json(b: bytes) -> bool:
    try:
        json.loads(b)
        return True
    except Exception:                                    # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------ the driver
def _ensure_file(out: Path, name: str, data: bytes) -> None:
    """Write a deterministic start file if missing (a kill may land between them); refuse if it differs."""
    p = out / name
    if p.exists():
        if p.read_bytes() != data:
            raise RefusedResume(f"{name} differs from this invocation's")
    else:
        atomic_write(p, data)


def identity_diff(a: dict, b: dict, prefix: str = "") -> list:
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, "<absent>"), b.get(k, "<absent>")
        if isinstance(x, dict) and isinstance(y, dict):
            out += identity_diff(x, y, f"{prefix}{k}.")
        elif x != y:
            out.append(f"{prefix}{k}: {str(x)[:60]} != {str(y)[:60]}")
    return out


def run_training(out: Path, identity: dict, meta: dict, PL, init, train, state_of, ls0, key, stop: int, chunk: int,
                 ckpt_every: int, n_devices: int = 1, start: int = 0, deadline: float = 0.0, say=print) -> dict:
    """Train to `stop` updates with durable checkpoints; resume from the directory when re-invoked identically."""
    import jax
    if chunk < 1 or ckpt_every % chunk:
        raise ValueError(f"the chunk ({chunk}) must divide ckpt_every ({ckpt_every})")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ident_b = canonical(identity)
    ident_sha = sha256(ident_b)
    meta_b = canonical(dict(meta, identity_sha256=ident_sha))
    init_b = PL.save(ls0)
    ip = out / "identity.json"
    reinvoked = ip.exists()
    if ip.exists():
        if ip.read_bytes() != ident_b:
            try:
                diff = identity_diff(json.loads(ip.read_bytes()), identity)
            except Exception:                            # noqa: BLE001
                diff = ["identity.json unreadable"]
            raise RefusedResume("identity differs from the run directory's: " + "; ".join(diff[:8]))
    else:
        other = [n for n in compared_files(out)] + ([ASIDE] if (out / ASIDE).exists() else [])
        if other:
            raise RefusedResume(f"{out} holds files but no identity.json ({other[:5]}): not an R2 run directory")
    for name, data in (("identity.json", ident_b), ("meta.json", meta_b), ("init.msgpack", init_b)):
        _ensure_file(out, name, data)

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        say(line)
        with open(out / "train.log", "a") as f:
            f.write(line + "\n")

    def timing(ev, **kw):
        with open(out / "timing.jsonl", "a") as f:
            f.write(json.dumps(dict(event=ev, time=time.time(), pid=os.getpid(), **kw)) + "\n")

    cj = out / "complete.json"
    if cj.exists():
        c = json.loads(cj.read_bytes())
        if c.get("identity_sha256") != ident_sha or c.get("updates_run") != stop:
            raise RefusedResume("complete.json does not match this invocation")
        say("already complete; nothing to do (nothing written)")
        return {"status": "already_complete", "updates_run": stop}
    timing("process_start", affinity=sorted(os.sched_getaffinity(0)), kill_hook_active=KH.active())
    template = init(ls0, key)
    recs = read_records(out, log)
    # files of the protocol that no kept record covers (uncommitted, or after a refusal) and leftover .tmp files
    covered = {n for r in recs for n in r["files"]}
    for p in sorted(out.iterdir()):
        if p.is_file() and (p.name.endswith(".tmp") or ((p.name.startswith(("state_", "ckpt_")) or
                                                        p.name == "final.msgpack") and p.name not in covered)):
            set_aside(out, p, "not covered by a kept commit record", log)
    cp = out / "curve.jsonl"
    curve = cp.read_bytes() if cp.exists() else b""
    if recs:
        r = recs[-1]
        u = int(r["u"])
        rows = u - start
        lines = curve.split(b"\n")
        prefix = b"".join(x + b"\n" for x in lines[:rows]) if rows else b""
        if len(lines) - 1 < rows or sha256(prefix) != r["curve_prefix_sha256"]:
            raise RefusedResume(f"curve.jsonl does not hold the {rows} rows committed at u={u}")
        carry, hdr = carry_from_bytes((out / f"state_{u:05d}.msgpack").read_bytes(), template)
        if hdr.get("u") != u or hdr.get("identity_sha256") != ident_sha:
            raise RefusedResume(f"state_{u:05d}.msgpack header does not match its record")
        log(f"RESUME from the committed checkpoint u={u} ({len(recs)} records kept)")
    else:
        u, prefix, carry = start, b"", template
        if curve or recs:
            log("no committed checkpoint: restart from the initial state")
    if len(curve) > len(prefix):
        set_aside_bytes(out, "curve.jsonl", curve[len(prefix):], f"abandoned tail after u={u}", log)
        fd = os.open(str(cp), os.O_WRONLY | os.O_CREAT)
        try:
            os.ftruncate(fd, len(prefix))
            os.fsync(fd)
        finally:
            os.close(fd)
    if reinvoked:                                       # a re-invocation, resumed or restarted from scratch
        KH.at("resume_loaded")
    timing("resumed" if recs else "started", u=u)
    curve_rows = prefix
    durs, t_start = [], time.time()
    while u < stop:
        k = min(chunk, stop - u)
        t0 = time.time()
        KH.chunk_started(min(durs) if durs else None)    # mid_update timer: frac x the fastest chunk so far
        carry, m = train(carry, k)
        m = jax.device_get(m)
        prev_dt = time.time() - t0
        durs.append(prev_dt)
        if n_devices > 1:                               # metrics are reduced across devices: identical replicas
            m = {kk: np.asarray(v)[0] for kk, v in m.items()}
        rows = b""
        for i in range(k):
            row = {kk: float(np.asarray(v)[i]) for kk, v in m.items()}
            row["update"] = u + i + 1
            rows += (json.dumps(row) + "\n").encode()
        append_durable(cp, rows, "curve_partial")
        curve_rows += rows
        KH.at("curve_synced")
        u += k
        timing("chunk", u=u, seconds=round(prev_dt, 3))
        rm = {kk: float(np.mean(np.asarray(v))) for kk, v in m.items()}
        log(f"update {u}/{stop} reward {rm.get('reward_mean', 0.0):.4f}"
            + (f" bonus {rm['bonus_mean']:.4f}" if "bonus_mean" in rm else "") + f" {prev_dt / k:.2f} s/update")
        if u % ckpt_every == 0 or u == stop:
            st = state_of(carry)
            files = {f"state_{u:05d}.msgpack": carry_bytes(carry, {"u": u, "identity_sha256": ident_sha}),
                     f"ckpt_{u:05d}.msgpack": PL.save(st)}
            if u == stop:
                files["final.msgpack"] = files[f"ckpt_{u:05d}.msgpack"]
            for name, data in files.items():
                atomic_write(out / name, data, ckpt_file=True)
            KH.at("ckpt_renamed")
            rec = {"u": u, "files": {n: {"sha256": sha256(d), "bytes": len(d)} for n, d in files.items()},
                   "curve_rows": u - start, "curve_prefix_sha256": sha256(curve_rows)}
            append_durable(out / "checkpoints.jsonl", canonical(rec))
            KH.at("ckpt_committed")
        if deadline and time.time() > deadline and u < stop:
            log(f"deadline reached after {u} updates (incomplete; re-invoke to continue)")
            timing("deadline", u=u)
            return {"status": "deadline", "updates_run": u}
    final_sha = sha256((out / "final.msgpack").read_bytes())
    atomic_write(cj, canonical({"identity_sha256": ident_sha, "updates_run": stop, "final_sha256": final_sha}))
    timing("complete", u=u, seconds_this_process=round(time.time() - t_start, 1))
    log(f"FINAL updates_run={stop}")
    lines = [f"{sha256(p.read_bytes())}  {p.relative_to(out)}" for p in sorted(out.rglob("*"))
             if p.is_file() and p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return {"status": "complete", "updates_run": stop}


def run_updates(run: Path) -> int | None:
    """updates_run of a run directory: complete.json (R2) or the legacy meta.json field."""
    run = Path(run)
    if (run / "complete.json").exists():
        return int(json.loads((run / "complete.json").read_text())["updates_run"])
    m = json.loads((run / "meta.json").read_text())
    return m.get("updates_run")


def is_finished(run: Path) -> bool:
    run = Path(run)
    if (run / "identity.json").exists():
        return (run / "complete.json").exists() and (run / "final.msgpack").exists()
    m = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    return "updates_run" in m and (run / "final.msgpack").exists()


def runtime_identity() -> dict:
    """Versions and the XLA / thread environment (never the E12 kill variable)."""
    import sys
    import flax
    import jax
    import jaxlib
    import optax
    return {"python": sys.version.split()[0], "numpy": np.__version__, "jax": jax.__version__,
            "jaxlib": jaxlib.__version__, "flax": flax.__version__, "optax": optax.__version__,
            "env": {k: os.environ.get(k) for k in ("XLA_FLAGS", "JAX_PLATFORMS", "OMP_NUM_THREADS",
                                                   "JAX_ENABLE_X64", "CUDA_VISIBLE_DEVICES")}}
