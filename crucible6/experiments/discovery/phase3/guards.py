"""Phase 3 launcher and mint guards (PHASE3_PREREG_DRAFT section 3.4; D6-106 ruling 4 / item 7: O1). Standard
library only: the training launcher imports this module and nothing of the evaluator or the sealing code.

Training refusals (replacing L4-T's "refuse while the sealed directory exists", which cannot hold in Phase 3 because
the salts exist from registration on): the launcher refuses to START OR RESUME
* a primary run (seeds 50-55) once the EVAL mint receipt exists,
* a confirmation run (seeds 60-65) once the CONFIRM mint receipt exists,
* any run while a salt-like environment variable is set, or a seed outside its role's declared set,
* a smoke run whose sealed root is the real sealed root.
A receipt is checked by existence only (one stat of a public-facts file): no secret is read.

Mint refusals (p3_seal.py): no salt-like environment variable; no live Phase 3 training of the role whose verdicts
the minted block decides: a held training lock (each training process holds an exclusive flock on its run's
`training.lock` for its whole life) or a command line `phase3_driver.py train ... --role[=]<role>`.

WS-REV (REV_PHASE3_BUILD) fixes, each with a test that reproduces the bypass: a registered run refuses any sealed
root other than the real one; `is_real_root` resolves symlinks; the process scan reads `--role=`, and training locks
back it; the mint writes its MINTING marker (which closes training) before it reads a salt.

INCOMPLETE runs (lead ruling D6-111, round 4): a run is declared INCOMPLETE by the lead (`phase3_driver.py
mark-incomplete`) after an unrecoverable error or after THREE failed resume attempts from its last kept checkpoint
(host / infrastructure failures, i.e. signals or a process that vanished without a failure record, do not count).
The declaration is a line of the append-only, hash-chained ledger <runs root>/plans/incomplete-runs.jsonl. An
INCOMPLETE run is never resumed or replaced; the mint accepts it as ended; its kept checkpoints are scored
descriptively only; its contrasts are INCOMPLETE (p = 1 in Holm).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import protocol as PR


class RefusedError(RuntimeError):
    pass


def salt_env_vars() -> list:
    return sorted(k for k in os.environ if "SALT" in k.upper())


def sealed_dir(root, experiment_id: str) -> Path:
    return Path(root) / "disc" / experiment_id


def receipt_path(sdir, mint_role: str) -> Path:
    if mint_role not in PR.MINT_ROLES:
        raise ValueError(mint_role)
    return Path(sdir) / mint_role / "receipt.json"


MARKER = "MINTING"                   # written by a mint BEFORE it reads any salt; closes that role's training


def marker_path(sdir, mint_role: str) -> Path:
    return Path(sdir) / mint_role / MARKER


def _canon(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def is_real_root(root) -> bool:
    """Whether `root` is the real sealed root or a path below it, after resolving symlinks on both sides
    (os.path.realpath; WS-REV: a symlink to the real root passed the former string comparison)."""
    r, real = _canon(root), _canon(PR.SEALED_ROOT)
    return r == real or r.startswith(real + os.sep)


def is_exact_real_root(root) -> bool:
    return _canon(root) == _canon(PR.SEALED_ROOT)


def check_root(root, smoke: bool) -> None:
    """Registered work uses the real sealed root and nothing else; smoke work never touches it (fail closed)."""
    if smoke and is_real_root(root):
        raise RefusedError("a smoke run never uses the real sealed root")
    if not smoke and not is_exact_real_root(root):
        raise RefusedError(f"a registered run uses the real sealed root {PR.SEALED_ROOT} only (given {root})")


def training_refusals(sealed_root, experiment_id: str, role: str, seed: int, smoke: bool) -> list:
    """Reasons the launcher must refuse to start or resume this run (empty: allowed)."""
    out = []
    if salt_env_vars():
        out.append(f"salt-like environment variables are set: {salt_env_vars()}")
    if role not in PR.TRAIN_ROLE_MINT:
        return out + [f"unknown training role {role!r}"]
    if smoke and experiment_id == PR.EXPERIMENT_ID:
        out.append("a smoke run never carries the registered experiment id")
    if not smoke and experiment_id != PR.EXPERIMENT_ID:
        out.append(f"a confirmatory run carries the registered experiment id {PR.EXPERIMENT_ID!r}")
    if smoke and is_real_root(sealed_root):
        out.append("a smoke run never uses the real sealed root")
    if not smoke and not is_exact_real_root(sealed_root):
        out.append(f"a registered run uses the real sealed root only (given {sealed_root})")
        return out                                   # never consult the receipts of another root
    if int(seed) not in PR.seeds_for(role, smoke):
        out.append(f"seed {seed} is not a {role} seed {PR.seeds_for(role, smoke)}")
    rp = receipt_path(sealed_dir(sealed_root, experiment_id), PR.TRAIN_ROLE_MINT[role])
    if rp.exists():
        out.append(f"the {PR.TRAIN_ROLE_MINT[role]} mint receipt exists: {role} training is closed (O1, D6-106)")
    elif (rp.parent / MARKER).exists() or (rp.parent / "sets").exists():
        out.append(f"a {PR.TRAIN_ROLE_MINT[role]} mint has started (its marker exists): {role} training is closed "
                   "(O1, D6-106)")
    return out


def check_training_allowed(sealed_root, experiment_id: str, role: str, seed: int, smoke: bool) -> None:
    r = training_refusals(sealed_root, experiment_id, role, seed, smoke)
    if r:
        raise RefusedError("refusing to train: " + "; ".join(r))


# ------------------------------------------------------------------------------------------------ live training
LOCK = "training.lock"
_HELD = []                            # this process's lock descriptors (kept open for its life)


def hold_training_lock(run_dir, role: str, smoke: bool) -> int:
    """An exclusive flock on <run dir>/training.lock held for the life of the training process (released by the
    kernel when it ends, however it ends). The mint refuses while any lock of the role is held."""
    import fcntl
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    p = Path(run_dir) / LOCK
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RefusedError(f"another process trains {Path(run_dir).name} (its training lock is held)")
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()} {role} {'smoke' if smoke else 'registered'}\n".encode())
    _HELD.append(fd)
    return fd


def release_training_lock(fd: int) -> None:
    """Release a lock this process holds (the kernel also releases it when the process ends)."""
    if fd in _HELD:
        _HELD.remove(fd)
        os.close(fd)


def held_training_locks(runs_root, role: str) -> list:
    """Run ids under runs_root/runs whose training lock is held by a live process, for training role `role`
    (confirmation runs carry the '-conf' suffix)."""
    import fcntl
    out = []
    runs = Path(runs_root) / "runs"
    for p in sorted(runs.glob(f"*/{LOCK}")) if runs.is_dir() else []:
        rid = p.parent.name
        if (rid.endswith("-conf")) != (role == "confirm"):
            continue
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            out.append(rid)
        finally:
            os.close(fd)
    return out


def _arg_role(a: list):
    for i, x in enumerate(a):
        if x == "--role" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--role="):
            return x.split("=", 1)[1]
    return None


def running_training_processes(role: str, smoke: bool, exclude_pid: int | None = None) -> list:
    """PIDs of live Phase 3 training processes of `role` (primary / confirm), smoke or registered, from their command
    lines ('--role X' and '--role=X'; a process whose role cannot be read counts for both roles)."""
    pids = []
    me = os.getpid() if exclude_pid is None else exclude_pid
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        a = [x.decode(errors="replace") for x in argv if x]
        if not any(x.endswith("phase3_driver.py") for x in a) or "train" not in a:
            continue
        r = _arg_role(a)
        if (r == role or r is None) and (("--smoke" in a) == bool(smoke)):
            pids.append(int(d.name))
    return sorted(pids)


def live_training(mint_role: str, smoke: bool, runs_root=None) -> list:
    train_role = {v: k for k, v in PR.TRAIN_ROLE_MINT.items()}[mint_role]
    out = [f"pid {p}" for p in running_training_processes(train_role, smoke)]
    if runs_root is not None:
        out += [f"lock {r}" for r in held_training_locks(runs_root, train_role)]
    return out


def mint_refusals(mint_role: str, smoke: bool, runs_root=None) -> list:
    out = []
    if salt_env_vars():
        out.append(f"salt-like environment variables are set: {salt_env_vars()}")
    train_role = {v: k for k, v in PR.TRAIN_ROLE_MINT.items()}[mint_role]
    live = live_training(mint_role, smoke, runs_root)
    if live:
        out.append(f"{train_role} training is alive ({', '.join(live)}): the {mint_role} block is minted only "
                   "after every such run has ended")
    return out


# ------------------------------------------------------------------------------------------------ INCOMPLETE runs
INCOMPLETE_LEDGER = "plans/incomplete-runs.jsonl"
MAX_FAILED_RESUMES = PR.MAX_FAILED_RESUMES   # failed resume attempts from the last kept checkpoint (D6-111)
COUNTED_FAILURE = "crash"             # an exception in the run; "timeout" / "killed" (signals) and "interrupted"
                                      # (no failure record: the process or host vanished) are infrastructure


def _ledger_lines(runs_root) -> list:
    p = Path(runs_root) / INCOMPLETE_LEDGER
    return [ln for ln in p.read_bytes().splitlines() if ln.strip()] if p.exists() else []


def incomplete_runs(runs_root) -> dict:
    """{run id: record} of the INCOMPLETE ledger. Every line carries the sha256 of the line before (prev_sha256); a
    broken chain or a run declared twice refuses (the ledger is append-only)."""
    out, prev = {}, None
    for ln in _ledger_lines(runs_root):
        rec = json.loads(ln)
        if rec.get("prev_sha256") != prev:
            raise RefusedError(f"the INCOMPLETE ledger {INCOMPLETE_LEDGER} is not an unbroken hash chain")
        if rec["run_id"] in out:
            raise RefusedError(f"the INCOMPLETE ledger declares {rec['run_id']} twice")
        prev = hashlib.sha256(ln).hexdigest()
        out[rec["run_id"]] = dict(rec, line_sha256=prev)
    return out


def append_incomplete(runs_root, rec: dict) -> dict:
    """Append one declaration (under an exclusive flock of the ledger), chained to the line before."""
    import fcntl
    p = Path(runs_root) / INCOMPLETE_LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        have = incomplete_runs(runs_root)
        if rec["run_id"] in have:
            raise RefusedError(f"{rec['run_id']} is INCOMPLETE already (declared once, never changed)")
        lines = _ledger_lines(runs_root)
        rec = dict(rec, prev_sha256=hashlib.sha256(lines[-1]).hexdigest() if lines else None)
        line = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
        os.write(fd, line + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)
    return dict(rec, line_sha256=hashlib.sha256(line).hexdigest())


def failed_resumes_from_last_checkpoint(state: dict) -> int:
    """Counted failed resume attempts (outcome failed:crash) that started from the run's latest checkpoint."""
    last = (state.get("latest_checkpoint") or {}).get("agent_environment_transitions")
    return sum(1 for a in state.get("resume_attempts", [])
               if a.get("counts") and a.get("from_transitions") == last)

