#!/usr/bin/env python
"""L1-C sealed evaluation set: minting (EVALUATOR role, only after training has ended) and verified loading.

    python crucible6/scripts/l1c_seal.py mint [--sealed-dir /root/.crucible6_sealed/l1c] [--workers 8]
    python crucible6/scripts/l1c_seal.py verify [--registered-commitment HEX]

Same procedure as L1-A2 (crucible6/src/crucible6/evalx/l1a2_sealed.py, whose helpers are reused): a fresh 256-bit salt
(secrets.token_hex) minted once and stored only in the 0700 sealed directory (files 0600), never in an environment
variable; refuses to run while any l1_run.py process is alive or any salt-like environment variable is set; the pool
is built with cache_dir=None (never in the shared cache). L1-C specifics: candidate seeds are derived from the salt
with the L1-C experiment id, and the sealed set is the first N candidates (in order) whose worlds match ladder level 0
and are admitted (WorldPool.build_selected); seeds that meet the training or level-0 validation pools are refused.
Verification regenerates spot-checked selected worlds (identical fields, level predicate, admission) and spot-checked
SKIPPED candidates (must be rejected), so the selection cannot be cherry-picked undetected.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path

import l1c_protocol as L

from crucible6.env import ladder
from crucible6.evalx import l1a2_sealed as S

SALT_FILE, POOL_FILE, MANIFEST_FILE, RECEIPT_FILE = S.SALT_FILE, S.POOL_FILE, S.MANIFEST_FILE, S.RECEIPT_FILE


def candidates(salt: str) -> list[int]:
    return S.derive_seeds(salt, L.N_SEALED_WORLDS * L.SEALED_CANDIDATES_FACTOR, L.EXPERIMENT_ID)


def excluded_sets() -> dict:
    return {"level0_train_candidates": set(ladder.train_seeds(L.LEVEL, 20 * L.N_TRAIN_WORLDS)),
            "level0_validation_candidates": set(ladder.validation_seeds(L.LEVEL, 20 * 64))}


def mint(sealed_dir=L.SEALED_DIR, workers: int = 8, log=print, allow_concurrent_training: bool = False,
         n: int = L.N_SEALED_WORLDS) -> dict:
    from crucible6.env.pool import WorldPool, generator_source_hash
    d = Path(sealed_dir)
    if S.salt_env_vars():
        raise S.SealError(f"refusing to seal: salt-like environment variables present {S.salt_env_vars()}")
    live = S.running_training_processes()
    if live and not allow_concurrent_training:
        raise S.SealError(f"refusing to seal while training processes are alive (pids {live}); L1-C seals after "
                          "training has finished")
    old = os.umask(0o077)
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        if any((d / f).exists() for f in (SALT_FILE, POOL_FILE, MANIFEST_FILE, RECEIPT_FILE)):
            raise S.SealError(f"{d} already holds a sealed set (never re-minted, never reused)")
        salt = secrets.token_hex(32)
        cands = candidates(salt)
        pool = WorldPool.build_selected(L.CFG, cands, n, L.LEVEL, workers=workers, cache_dir=None, log=log)
        seeds = [int(s) for s in pool.seeds]
        overlaps = {k: sum(1 for s in seeds if s in v) for k, v in excluded_sets().items()}
        if any(overlaps.values()):
            raise S.SealError(f"sealed seeds overlap excluded sets (counts only): {overlaps}; nothing written")
        if not all(s >= 2 ** 31 for s in seeds):
            raise S.SealError("sealed seeds must have the top bit set")
        data = S.pool_bytes(pool)
        manifest = {"cfg": json.loads(L.CFG.to_json()), "seeds_requested": seeds, "seeds_used": seeds,
                    "summaries": pool.summaries, "generator_source_hash": generator_source_hash(),
                    "ladder_source_sha256": L.protocol()["ladder_source_sha256"],
                    "n_candidates": len(cands), "last_selected_index": cands.index(seeds[-1])}
        mbytes = json.dumps(manifest, indent=1, default=str).encode()
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        receipt = {"experiment": L.EXPERIMENT_ID, "protocol_sha256": L.protocol_sha256(), "n_worlds": n,
                   "sha256_commitment": S.seed_commitment(seeds), "pool_sha256": S.sha256_bytes(data),
                   "pool_manifest_sha256": S.sha256_bytes(mbytes),
                   "generator_source_hash": manifest["generator_source_hash"],
                   "selection": {"candidates_tried": pool.summaries[0].get("selection", {}).get("candidates_tried"),
                                 "rejections": pool.summaries[0].get("selection", {}).get("rejections")},
                   "disjoint_from": {k: {"n_seeds": len(v), "overlap": 0} for k, v in excluded_sets().items()},
                   "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                   "code_commit": commit, "concurrent_training_pids": live,
                   "salt": "fresh secrets.token_hex(32), stored only in the sealed directory (0600)",
                   "isolation": "procedural: all processes run as root on this host (D6-13 not implemented)"}
        S._write_private(d / SALT_FILE, salt.encode())
        S._write_private(d / POOL_FILE, data)
        S._write_private(d / MANIFEST_FILE, mbytes)
        S._write_private(d / RECEIPT_FILE, json.dumps(receipt, indent=1).encode())
        return receipt
    finally:
        os.umask(old)


def load_verified(sealed_dir=L.SEALED_DIR, registered_commitment: str | None = None, spot_check: int = 8,
                  skipped_check: int = 8, log=print):
    import numpy as np
    d = Path(sealed_dir)
    perms = S.permissions_report(d)
    if not perms["ok"]:
        raise S.SealError(f"sealed directory permissions are not 0700/0600: {perms}")
    salt = (d / SALT_FILE).read_bytes().decode()
    data, mbytes = (d / POOL_FILE).read_bytes(), (d / MANIFEST_FILE).read_bytes()
    receipt, manifest = json.loads((d / RECEIPT_FILE).read_bytes()), json.loads(mbytes)
    from crucible6.env.pool import generator_source_hash
    cands = candidates(salt)
    seeds = [int(s) for s in manifest["seeds_requested"]]
    com = S.seed_commitment(seeds)
    problems = []
    pos = [cands.index(s) if s in cands else -1 for s in seeds]
    if min(pos) < 0 or pos != sorted(pos):
        problems.append("sealed seeds are not salt-derived candidates in order")
    if com != receipt["sha256_commitment"]:
        problems.append("seed commitment differs from the receipt")
    if registered_commitment is not None and com != registered_commitment:
        problems.append("seed commitment differs from the registered commitment")
    if S.sha256_bytes(data) != receipt["pool_sha256"] or S.sha256_bytes(mbytes) != receipt["pool_manifest_sha256"]:
        problems.append("pool content hash differs from the receipt")
    if manifest["generator_source_hash"] != generator_source_hash():
        problems.append("generator source changed since sealing")
    if manifest.get("ladder_source_sha256") != L.protocol()["ladder_source_sha256"]:
        problems.append("ladder (level predicate) source changed since sealing")
    if json.loads(L.CFG.to_json()) != manifest["cfg"]:
        problems.append("config differs from the sealed pool's config")
    if receipt.get("protocol_sha256") != L.protocol_sha256():
        problems.append("protocol differs from the one the set was sealed under")
    if problems:
        raise S.SealError("; ".join(problems))
    pool = S.pool_from_bytes(L.CFG, data, manifest)
    order = sorted(range(len(seeds)), key=lambda i: hashlib.sha256(f"{com}/sel/{i}".encode()).digest())
    for i in order[: len(seeds) if spot_check < 0 else spot_check]:
        p, s0, _ = ladder.select_one((L.CFG.to_json(), seeds[i], L.LEVEL))
        if p is None:
            raise S.SealError(f"spot check: sealed world {i} no longer matches level {L.LEVEL} / admission")
        for name in pool.params[i]:
            if not np.array_equal(np.asarray(p[name]), pool.params[i][name]):
                raise S.SealError(f"spot check: world {i} params field {name} differs from regeneration")
        for name in pool.states[i]:
            if not np.array_equal(np.asarray(s0[name]), pool.states[i][name]):
                raise S.SealError(f"spot check: world {i} state field {name} differs from regeneration")
        log(f"spot check: sealed world {i} identical to regeneration and matches level {L.LEVEL}")
    sel = set(pos)
    skipped = [j for j in range(pos[-1]) if j not in sel]
    skipped = sorted(skipped, key=lambda j: hashlib.sha256(f"{com}/skip/{j}".encode()).digest())
    for j in skipped[:skipped_check]:
        if ladder.select_one((L.CFG.to_json(), cands[j], L.LEVEL))[0] is not None:
            raise S.SealError(f"selection check: skipped candidate {j} matches the level and is admitted")
        log(f"selection check: skipped candidate {j} is rejected (as recorded)")
    return pool, {"permissions": perms, "sha256_commitment": com, "pool_sha256": receipt["pool_sha256"],
                  "spot_checked_worlds": min(len(seeds), spot_check if spot_check >= 0 else len(seeds)),
                  "skipped_checked": min(len(skipped), skipped_check), "receipt": receipt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("mint", "verify"))
    ap.add_argument("--sealed-dir", default=L.SEALED_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--registered-commitment", default=None)
    a = ap.parse_args()
    if a.action == "mint":
        r = mint(a.sealed_dir, a.workers)
        print(json.dumps({k: r[k] for k in ("experiment", "protocol_sha256", "n_worlds", "sha256_commitment",
                                            "pool_sha256", "created_at")}, indent=1))
    else:
        _, rep = load_verified(a.sealed_dir, a.registered_commitment)
        print(json.dumps({k: rep[k] for k in ("sha256_commitment", "pool_sha256", "spot_checked_worlds",
                                              "skipped_checked")}, indent=1))


if __name__ == "__main__":
    main()
