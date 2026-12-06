"""L1-A2 sealed evaluation set: minting (evaluator role) and verified loading (scoring process).

Layout of the evaluator-private directory (default /root/.crucible6_sealed/l1a2, mode 0700; files 0600):

    salt           fresh 256-bit secret (secrets.token_hex(32)), minted once; never in an environment variable
    pool.npz       params + initial state of every sealed world (p<i>/<field>, s<i>/<field>)
    pool.json      cfg, seeds requested / used, admission summaries, generator source hash
    receipt.json   PUBLIC facts only: seed-list commitment, content hashes, counts, time, code commit

Seeds: seed_i = sha256("crucible6/<EXPERIMENT_ID>/sealed/<salt>/<i>")[:4] little-endian | 2**31, first N distinct
(top bit set: never in the training range; walked seeds are checked too). Commitment = sha256(json.dumps(seeds))
(the L1-A format). The pool is generated with `WorldPool.build(..., cache_dir=None)`: never written to the shared
pool cache. Isolation is PROCEDURAL: every process on this host runs as root and could read the directory; the
separate-uid evaluator of design D6-13 is not implemented yet.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import secrets
import stat
from pathlib import Path

import numpy as np

from .. import schema
from ..config import WorldConfig
from . import l1a2 as P

SALT_FILE, POOL_FILE, MANIFEST_FILE, RECEIPT_FILE = "salt", "pool.npz", "pool.json", "receipt.json"


class SealError(RuntimeError):
    pass


def derive_seeds(salt: str, n: int, experiment: str = P.EXPERIMENT_ID) -> list[int]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        h = hashlib.sha256(f"crucible6/{experiment}/sealed/{salt}/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out


def seed_commitment(seeds) -> str:
    return hashlib.sha256(json.dumps([int(s) for s in seeds]).encode()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def salt_env_vars() -> list[str]:
    """Names of environment variables that look like experiment salts (a sealing/scoring process must hold none:
    L1-A's training processes held CRUCIBLE6_L1_EVAL_SALT)."""
    return sorted(k for k in os.environ if "SALT" in k.upper())


def running_training_processes(patterns=("l1_run.py",)) -> list[int]:
    """PIDs of live processes whose command line contains a training entry point."""
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(p in cmd for p in patterns):
            pids.append(int(d.name))
    return sorted(pids)


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def pool_bytes(pool) -> bytes:
    arrays = {}
    for i, (p, s) in enumerate(zip(pool.params, pool.states)):
        arrays.update({f"p{i}/{k}": np.asarray(v) for k, v in p.items()})
        arrays.update({f"s{i}/{k}": np.asarray(v) for k, v in s.items()})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def pool_from_bytes(cfg: WorldConfig, data: bytes, manifest: dict):
    from ..env.pool import WorldPool
    z = np.load(io.BytesIO(data))
    params, states = [], []
    for i in range(len(manifest["seeds_requested"])):
        p = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"p{i}/")}
        s = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{i}/")}
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        params.append({name: p[name] for name, _, _ in schema.param_fields(cfg, R, S)})
        states.append({name: s[name] for name, _, _ in schema.state_fields(cfg)})
    return WorldPool(cfg, list(manifest["seeds_requested"]), params, states, list(manifest["summaries"]))


def mint(sealed_dir, cfg: WorldConfig = P.CFG, n: int = P.N_SEALED_WORLDS, workers: int = 8, exclude=None,
         code_commit: str = "unknown", allow_concurrent_training: bool = False, log=None) -> dict:
    """Mint THE sealed set (once). `exclude`: {name: iterable of seeds} that the sealed seeds (requested and used)
    must not meet. Nothing is written unless every check passes. Returns the public receipt."""
    from ..env.pool import WorldPool, generator_source_hash
    d = Path(sealed_dir)
    if salt_env_vars():
        raise SealError(f"refusing to seal: salt-like environment variables present {salt_env_vars()} "
                        "(a sealing process must not inherit any experiment salt)")
    live = running_training_processes()
    if live and not allow_concurrent_training:
        raise SealError(f"refusing to seal while training processes are alive (pids {live}); the L1-A2 procedure "
                        "seals after training has finished")
    old_umask = os.umask(0o077)
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        if any((d / f).exists() for f in (SALT_FILE, POOL_FILE, MANIFEST_FILE, RECEIPT_FILE)):
            raise SealError(f"{d} already holds a sealed set; L1-A2 has exactly one (never re-minted, never reused)")
        salt = secrets.token_hex(32)
        seeds = derive_seeds(salt, n)
        pool = WorldPool.build(cfg, seeds, workers=workers, cache_dir=None, log=log)
        used = [int(s) for s in pool.seeds_used]
        mine = set(seeds) | set(used)
        exclude = {name: (other if isinstance(other, (range, set, frozenset)) else {int(s) for s in other})
                   for name, other in (exclude or {}).items()}
        overlaps = {name: sum(1 for s in mine if s in other) for name, other in exclude.items()}
        if any(overlaps.values()):
            raise SealError(f"sealed seeds overlap excluded sets (counts only): {overlaps}; nothing written")
        if not all(s >= 2 ** 31 for s in seeds):
            raise SealError("sealed requested seeds must have the top bit set")
        data = pool_bytes(pool)
        manifest = {"cfg": json.loads(cfg.to_json()), "seeds_requested": seeds, "seeds_used": used,
                    "summaries": pool.summaries, "generator_source_hash": generator_source_hash()}
        mbytes = json.dumps(manifest, indent=1).encode()
        receipt = {
            "experiment": P.EXPERIMENT_ID, "protocol_sha256": P.protocol_sha256(), "n_worlds": n,
            "sha256_commitment": seed_commitment(seeds), "pool_sha256": sha256_bytes(data),
            "pool_manifest_sha256": sha256_bytes(mbytes), "generator_source_hash": manifest["generator_source_hash"],
            "n_seed_walks": int(sum(1 for a, b in zip(seeds, used) if a != b)),
            "disjoint_from": {name: {"n_seeds": len(other), "overlap": 0} for name, other in exclude.items()},
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "code_commit": code_commit, "concurrent_training_pids": live,
            "salt": "fresh secrets.token_hex(32), stored only in the sealed directory (0600); never in an environment "
                    "variable; L1-A's salt is not reused (different secret and a different derivation prefix)",
            "isolation": "procedural: all processes run as root on this host; separate-uid evaluator (D6-13) not "
                         "implemented",
        }
        _write_private(d / SALT_FILE, salt.encode())
        _write_private(d / POOL_FILE, data)
        _write_private(d / MANIFEST_FILE, mbytes)
        _write_private(d / RECEIPT_FILE, json.dumps(receipt, indent=1).encode())
        return receipt
    finally:
        os.umask(old_umask)


def permissions_report(sealed_dir) -> dict:
    d = Path(sealed_dir)
    st = d.stat()
    files = {f: oct(stat.S_IMODE((d / f).stat().st_mode)) for f in (SALT_FILE, POOL_FILE, MANIFEST_FILE, RECEIPT_FILE)
             if (d / f).exists()}
    ok = stat.S_IMODE(st.st_mode) == 0o700 and all(m == oct(0o600) for m in files.values()) and len(files) == 4
    return {"dir_mode": oct(stat.S_IMODE(st.st_mode)), "files": files, "owner_uid": st.st_uid, "ok": bool(ok)}


def load_verified(sealed_dir, cfg: WorldConfig = P.CFG, registered_commitment: str | None = None,
                  spot_check: int = 8, log=None):
    """Load the sealed pool for scoring and verify it: permissions, salt -> seeds -> commitment (== receipt and ==
    the registered commitment), content hashes, generator source hash, and `spot_check` worlds regenerated from their
    committed seeds and compared field by field (-1: all). Raises SealError on any failure; returns (pool, report)."""
    from .. import gen
    from ..env.pool import generator_source_hash
    d = Path(sealed_dir)
    perms = permissions_report(d)
    if not perms["ok"]:
        raise SealError(f"sealed directory permissions are not 0700/0600: {perms}")
    salt = (d / SALT_FILE).read_bytes().decode()
    data = (d / POOL_FILE).read_bytes()
    mbytes = (d / MANIFEST_FILE).read_bytes()
    receipt = json.loads((d / RECEIPT_FILE).read_bytes())
    manifest = json.loads(mbytes)
    seeds = derive_seeds(salt, receipt["n_worlds"])
    com = seed_commitment(seeds)
    problems = []
    if seeds != [int(s) for s in manifest["seeds_requested"]]:
        problems.append("seeds derived from the salt differ from the stored pool's seeds")
    if com != receipt["sha256_commitment"]:
        problems.append("seed commitment differs from the receipt")
    if registered_commitment is not None and com != registered_commitment:
        problems.append("seed commitment differs from the registered commitment")
    if sha256_bytes(data) != receipt["pool_sha256"] or sha256_bytes(mbytes) != receipt["pool_manifest_sha256"]:
        problems.append("pool content hash differs from the receipt")
    if manifest["generator_source_hash"] != generator_source_hash():
        problems.append("generator source changed since sealing")
    if json.loads(cfg.to_json()) != manifest["cfg"]:
        problems.append("config differs from the sealed pool's config")
    if problems:
        raise SealError("; ".join(problems))
    pool = pool_from_bytes(cfg, data, manifest)
    n = len(pool)
    k = n if spot_check < 0 else min(int(spot_check), n)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"{com}/{i}".encode()).digest())[:k]
    for i in order:
        p, s0, _, used = gen.generate_admitted(cfg, seeds[i])
        if int(used) != int(manifest["seeds_used"][i]):
            raise SealError(f"spot check: world {i} admits a different seed")
        for name in p:
            if name in pool.params[i] and not np.array_equal(np.asarray(p[name]), pool.params[i][name]):
                raise SealError(f"spot check: world {i} params field {name} differs from regeneration")
        for name in pool.states[i]:
            if not np.array_equal(np.asarray(s0[name]), pool.states[i][name]):
                raise SealError(f"spot check: world {i} state field {name} differs from regeneration")
        if log:
            log(f"spot check world {i}: identical to regeneration")
    report = {"permissions": perms, "sha256_commitment": com, "pool_sha256": receipt["pool_sha256"],
              "spot_checked_worlds": len(order), "receipt": receipt}
    return pool, report
