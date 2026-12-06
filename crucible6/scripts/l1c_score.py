#!/usr/bin/env python
"""L1-C scoring (EVALUATOR role; a separate process that never trains): verify, evaluate, decide, write raw results.

    python crucible6/scripts/l1c_score.py --registry crucible6/docs/EXPERIMENT_REGISTRY.json \\
        --runs /workspace/crucible6-runs/l1c/run-A /workspace/crucible6-runs/l1c/run-B --out <dir>

Follows evalx/l1a2_scoring.py (same harness, policies, policy keys, validity checks and statistics code), with the
L1-C protocol (scripts/l1c_protocol.py): level-0 config, `intake` mode, decision = 3 ep_net_chem tests (margin 25,
Holm) + >= 4/5 seeds positive vs random, survival reported. Order of checks: no salt-like environment variable, no
live training process, registered entry (protocol hash, recorded sealed commitment, recorded training commit),
sealed set (permissions, salt -> candidates -> selection -> commitment, content hashes, regenerated spot checks of
selected and skipped candidates), checkpoints (run manifests, SHA256SUMS, mtimes before the seal). Any failure
raises before anything is scored. --dry-run skips the registry and the registered-run checks (rehearsal only; its
output is labelled and is never an L1-C read-out).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import l1c_protocol as L
import l1c_seal as SEAL
import numpy as np

from crucible6.evalx import l1a2 as P
from crucible6.evalx import l1a2_sealed as S
from crucible6.evalx.l1a2_scoring import _checksums, _sha256_file, _write_json, code_commit


def registered_entry(registry_path) -> dict:
    reg = json.loads(Path(registry_path).read_text())
    for e in reg.get("experiments", []):
        if e.get("id") == L.EXPERIMENT_ID:
            if e.get("protocol_sha256") != L.protocol_sha256():
                raise ValueError("registered protocol hash differs from scripts/l1c_protocol.py")
            if not str(e.get("status", "")).strip().lower().startswith("registered"):
                raise ValueError(f"{L.EXPERIMENT_ID} is not marked registered")
            return e
    raise ValueError(f"{L.EXPERIMENT_ID} is not in the registry")


def checkpoints(run_dirs, seeds, sealed_created_at, expect_commit, dry_run=False):
    found, records = {}, []
    seal_t = _dt.datetime.fromisoformat(sealed_created_at).timestamp()
    for d in map(Path, run_dirs):
        man = json.loads((d / "manifest.json").read_text())
        if not dry_run:
            if man.get("experiment") != L.EXPERIMENT_ID or man.get("pilot"):
                raise ValueError(f"{d}: not a registered {L.EXPERIMENT_ID} run")
            if expect_commit and (man.get("code_trees") != expect_commit or man.get("worktree_dirty")):
                raise ValueError(f"{d}: trained with code trees {man.get('code_trees')} (dirty="
                                 f"{man.get('worktree_dirty')}), registered {expect_commit}")
            if man.get("signal_mode") != L.MODE or man.get("ladder", {}).get("level") != L.LEVEL:
                raise ValueError(f"{d}: signal mode / level differ from the protocol")
            if {k: v for k, v in man["ppo"].items() if k != "anneal_updates"} != L.PPO:
                raise ValueError(f"{d}: hyperparameters differ from the protocol")
            if man["budget"]["agent_steps_per_seed"] < L.BUDGET_AGENT_STEPS:
                raise ValueError(f"{d}: budget below the registered 50M agent-steps per seed")
        if man.get("config") != json.loads(L.CFG.to_json()):
            raise ValueError(f"{d}: world config differs from the protocol's")
        sums = {}
        for line in (d / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                h, rel = line.split(None, 1)
                sums[rel.strip()] = h
        for s in man["learner_seeds"]:
            if int(s) not in seeds:
                continue
            rel = f"seed{s}/learner.msgpack"
            f = d / rel
            if int(s) in found:
                raise ValueError(f"learner seed {s} found in two run directories")
            h = _sha256_file(f)
            if sums.get(rel) != h:
                raise ValueError(f"{f}: sha256 does not match the run's SHA256SUMS")
            if not f.stat().st_mtime < seal_t:
                raise ValueError(f"{f}: checkpoint is not older than the sealed set")
            found[int(s)] = (f, man["ppo"])
            records.append({"seed": int(s), "path": str(f), "sha256": h, "run_commit": man.get("commit"),
                            "run_id": man.get("run_id")})
    missing = sorted(set(seeds) - set(found))
    if missing:
        raise ValueError(f"no checkpoint for learner seeds {missing}")
    return found, sorted(records, key=lambda r: r["seed"])


def score(registry_path, run_dirs, out_dir, sealed_dir=L.SEALED_DIR, seeds=L.LEARNER_SEEDS, dry_run=False,
          spot_check=8, log=print) -> dict:
    from crucible6.evalx import l1a2_harness as H
    from crucible6.evalx.l1a2_policies import WaitOnly
    from crucible6.learn import Frozen, PPOHParams, PPORNN, RandomPolicy
    t_all = time.time()
    if S.salt_env_vars():
        raise S.SealError(f"refusing to score: salt-like environment variables present {S.salt_env_vars()}")
    live = S.running_training_processes()
    if live and not dry_run:
        raise RuntimeError(f"refusing to score while training processes are alive (pids {live})")
    entry = None if dry_run else registered_entry(registry_path)
    commitment = None if dry_run else entry["seeds"]["sealed_eval_world_seeds"]["sha256_commitment"]
    expect_commit = None if dry_run else entry["training_code_trees"]
    pool, seal_rep = SEAL.load_verified(sealed_dir, commitment, spot_check=spot_check, log=log)
    found, ck = checkpoints(run_dirs, list(seeds), seal_rep["receipt"]["created_at"], expect_commit, dry_run)
    hp = PPOHParams(**next(iter(found.values()))[1])
    fe = H.make_functional(L.CFG, pool, mode=L.MODE, horizon=L.HORIZON)
    net = PPORNN(L.CFG, int(seeds[0]), hp=hp)
    rnd, wait = RandomPolicy(L.CFG, 0), WaitOnly(L.CFG, 0)
    runs = [("wait_only", 0, wait, {}, L.WAIT_EPISODES)]
    for s in seeds:
        trained = PPORNN(L.CFG, int(s), hp=hp).load(found[int(s)][0].read_bytes())["params"]
        runs += [("trained", s, net, trained, L.EVAL_EPISODES),
                 ("frozen", s, net, Frozen(L.CFG, int(s), hp=hp).init()["params"], L.EVAL_EPISODES),
                 ("random", s, rnd, {}, L.EVAL_EPISODES)]
    t0 = time.time()
    evals, arm_seeds, checks = H.evaluate_arms(fe, runs, log=log)
    eval_wall = time.time() - t0
    valid = P.validity(evals, checks)
    order = {a: evals[a] for a in (L.CANDIDATE,) + L.CONTROLS}
    decision = L.decide(P.scores_from_evals(order, metrics=("ep_net_chem", "ep_len")))
    verdict = decision["verdict"] if valid["valid"] else "INVALID"
    if dry_run:
        verdict = f"DRY-RUN ({verdict}; not an L1-C read-out)"
    out = Path(out_dir)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for arm, evs in evals.items():
        for s, ev in zip(arm_seeds[arm], evs):
            np.savez_compressed(out / "eval" / f"{arm}_seed{s}.npz", **ev)
    import flax
    import jax
    import optax
    manifest = {"experiment": L.EXPERIMENT_ID, "dry_run": bool(dry_run), "protocol_sha256": L.protocol_sha256(),
                "registry_entry_sha256": (hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
                                          if entry else None),
                "code_commit": code_commit(), "sealed": {"sha256_commitment": seal_rep["sha256_commitment"],
                                                         "pool_sha256": seal_rep["pool_sha256"],
                                                         "created_at": seal_rep["receipt"]["created_at"],
                                                         "permissions": seal_rep["permissions"],
                                                         "spot_checked_worlds": seal_rep["spot_checked_worlds"],
                                                         "skipped_checked": seal_rep["skipped_checked"],
                                                         "n_worlds": len(pool)},
                "checkpoints": ck, "learner_seeds": [int(s) for s in seeds],
                "versions": {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
                             "optax": optax.__version__, "numpy": np.__version__},
                "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "host": platform.node()},
                "wall_s": {"eval": eval_wall, "total": time.time() - t_all},
                "finished": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    result = {"experiment": L.EXPERIMENT_ID, "verdict": verdict, "validity": valid, "decision": decision,
              "arm_means": H.arm_summary(evals)}
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "decision.json", result)
    _checksums(out)
    log(f"verdict: {verdict} -> {out}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(Path(__file__).resolve().parents[1] / "docs/EXPERIMENT_REGISTRY.json"))
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sealed-dir", default=L.SEALED_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(L.LEARNER_SEEDS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    score(a.registry, a.runs, a.out, a.sealed_dir, tuple(a.seeds), a.dry_run)


if __name__ == "__main__":
    main()
