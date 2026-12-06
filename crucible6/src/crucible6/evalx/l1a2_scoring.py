"""L1-A2 scoring (evaluator role; a process that never trains): verify, evaluate, decide, write raw results.

`score(...)` is what scripts/l1a2_score.py runs. It imports no trainer: the PPO network is used only through
`policy_step` (forward pass + sampling) on parameters restored with `L.load`. Order of checks: no salt-like
environment variable, no live training process, registered entry (protocol hash, decision numbers, recorded
commitment), sealed set (permissions, salt -> seeds -> commitment, content hashes, regenerated spot checks),
checkpoints (run manifests, SHA256SUMS, mtimes before the seal). Any failure raises before anything is scored.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..config import WorldConfig
from . import l1a2 as P
from . import l1a2_sealed as S

ROOT = Path(__file__).resolve().parents[3]          # crucible6/


def _sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def code_commit() -> str:
    return _sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checkpoints(cfg: WorldConfig, run_dirs, seeds, sealed_created_at: str | None, expect_commit: str | None = P.L1A_TRAIN_COMMIT,
                expect_experiment: str = P.SUPERSEDES) -> tuple[dict, dict, list]:
    """Locate and verify seed<s>/learner.msgpack for every seed. Returns (paths by seed, hp dict, records).
    Reads only manifest.json, SHA256SUMS and the checkpoint files of the run directories."""
    found, hp, records = {}, None, []
    seal_t = _dt.datetime.fromisoformat(sealed_created_at).timestamp() if sealed_created_at else None
    for d in map(Path, run_dirs):
        man = json.loads((d / "manifest.json").read_text())
        if man.get("experiment") != expect_experiment or man.get("pilot"):
            raise ValueError(f"{d}: not a registered {expect_experiment} run")
        if expect_commit and man.get("commit") != expect_commit:
            raise ValueError(f"{d}: trained at {man.get('commit')}, expected {expect_commit}")
        if man.get("config") != json.loads(cfg.to_json()):
            raise ValueError(f"{d}: world config differs from L1-A2's")
        if hp is None:
            hp = man["ppo"]
        elif man["ppo"] != hp:
            raise ValueError(f"{d}: hyperparameters differ between run directories")
        sums_file = d / "SHA256SUMS"
        if not sums_file.exists():
            raise ValueError(f"{d}: no SHA256SUMS (the run has not finished)")
        sums = {}
        for line in sums_file.read_text().splitlines():
            if line.strip():
                h, rel = line.split(None, 1)
                sums[rel.strip()] = h
        for s in man["learner_seeds"]:
            rel = f"seed{s}/learner.msgpack"
            f = d / rel
            if int(s) not in seeds:
                continue
            if int(s) in found:
                raise ValueError(f"learner seed {s} found in two run directories")
            h = _sha256_file(f)
            if sums.get(rel) != h:
                raise ValueError(f"{f}: sha256 does not match the run's SHA256SUMS")
            mt = f.stat().st_mtime
            if seal_t is not None and not mt < seal_t:
                raise ValueError(f"{f}: checkpoint is not older than the sealed set")
            found[int(s)] = f
            records.append({"seed": int(s), "path": str(f), "sha256": h,
                            "mtime": _dt.datetime.fromtimestamp(mt, _dt.timezone.utc).isoformat(timespec="seconds"),
                            "run_commit": man.get("commit"), "run_id": man.get("run_id")})
    missing = sorted(set(seeds) - set(found))
    if missing:
        raise ValueError(f"no checkpoint for learner seeds {missing}")
    return found, hp, sorted(records, key=lambda r: r["seed"])


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _checksums(out: Path):
    lines = [f"{_sha256_file(f)}  {f.relative_to(out)}" for f in sorted(out.rglob("*"))
             if f.is_file() and f.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def score(sealed_dir, registry_path, run_dirs, out_dir, *, cfg: WorldConfig = P.CFG, seeds=P.LEARNER_SEEDS,
          episodes: int = P.EVAL_EPISODES, wait_episodes: int = P.WAIT_EPISODES, spot_check: int = 8,
          dry_run: bool = False, allow_running_training: bool = False, expect_commit: str | None = P.L1A_TRAIN_COMMIT,
          log=print) -> dict:
    from ..learn import Frozen, PPOHParams, PPORNN, RandomPolicy
    from . import l1a2_harness as H
    from .l1a2_policies import WaitOnly
    from .l1a2_registry import check_registered

    t_all = time.time()
    if S.salt_env_vars():
        raise S.SealError(f"refusing to score: salt-like environment variables present {S.salt_env_vars()}; the salt "
                          "is read from the sealed directory only")
    live = S.running_training_processes()
    if live and not allow_running_training:
        raise RuntimeError(f"refusing to score while training processes are alive (pids {live})")
    if dry_run:
        entry, commitment = None, None
        log("DRY RUN: registry not checked; the result is not an L1-A2 read-out")
    else:
        entry = check_registered(registry_path)
        commitment = entry["seeds"]["sealed_eval_world_seeds"]["sha256_commitment"]
    pool, seal_rep = S.load_verified(sealed_dir, cfg, registered_commitment=commitment, spot_check=spot_check, log=log)
    if dry_run:
        commitment = seal_rep["sha256_commitment"]
    log(f"sealed set verified: {len(pool)} worlds, commitment {commitment[:16]}..., "
        f"{seal_rep['spot_checked_worlds']} worlds regenerated identically")
    paths, hp_d, ck_records = checkpoints(cfg, run_dirs, list(seeds), seal_rep["receipt"]["created_at"],
                                          expect_commit=expect_commit)
    hp = PPOHParams(**hp_d)
    fe = H.make_functional(cfg, pool, horizon=cfg.horizon)
    net = PPORNN(cfg, int(seeds[0]), hp=hp)                 # the scorer only uses its forward pass (policy_step)
    rnd, wait = RandomPolicy(cfg, 0), WaitOnly(cfg, 0)
    runs = [("wait_only", 0, wait, {}, wait_episodes)]
    for s in seeds:
        trained = PPORNN(cfg, int(s), hp=hp).load(paths[int(s)].read_bytes())["params"]
        runs += [("trained", s, net, trained, episodes),
                 ("frozen", s, net, Frozen(cfg, int(s), hp=hp).init()["params"], episodes),
                 ("random", s, rnd, {}, episodes)]
    t0 = time.time()
    evals, arm_seeds, checks = H.evaluate_arms(fe, runs, log=log)
    eval_wall = time.time() - t0
    valid = P.validity(evals, checks)
    order = {a: evals[a] for a in (P.CANDIDATE,) + P.CONTROLS}
    decision = P.decide(P.scores_from_evals(order))
    verdict = decision["verdict"] if valid["valid"] else "INVALID"
    if dry_run:
        verdict = f"DRY-RUN ({verdict}; not an L1-A2 read-out)"
    diag = {}
    for m in ("ep_energy_in", "ep_energy_net", "ep_react_ok", "ep_rx_reversals", "beyond_wait"):
        diag[m] = {a: float(np.mean([P.per_world_scores(ev, m).mean() for ev in evs])) for a, evs in order.items()}

    out = Path(out_dir)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for arm, evs in evals.items():
        for s, ev in zip(arm_seeds[arm], evs):
            np.savez_compressed(out / "eval" / f"{arm}_seed{s}.npz", **ev)
    import jax
    import flax
    import optax
    manifest = {
        "experiment": P.EXPERIMENT_ID, "dry_run": bool(dry_run), "protocol_sha256": P.protocol_sha256(),
        "registry_entry_sha256": (hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
                                  if entry else None),
        "code_commit": code_commit(),
        "worktree_dirty": _sh(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"]) != "",
        "sealed": {"sha256_commitment": commitment, "pool_sha256": seal_rep["pool_sha256"],
                   "created_at": seal_rep["receipt"]["created_at"], "permissions": seal_rep["permissions"],
                   "spot_checked_worlds": seal_rep["spot_checked_worlds"], "n_worlds": len(pool)},
        "checkpoints": ck_records, "ppo": hp_d, "config": json.loads(cfg.to_json()),
        "episodes": episodes, "wait_episodes": wait_episodes, "learner_seeds": [int(s) for s in seeds],
        "versions": {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
                     "optax": optax.__version__, "numpy": np.__version__},
        "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "host": platform.node(),
                     "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "jax_devices": [str(d) for d in jax.devices()]},
        "wall_s": {"eval": eval_wall, "total": time.time() - t_all},
        "isolation": "procedural (all processes root); see the registry entry's sealing_caveat",
        "finished": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    result = {"experiment": P.EXPERIMENT_ID, "verdict": verdict, "validity": valid, "decision": decision,
              "diagnostics": diag, "arm_means": H.arm_summary(evals)}
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "decision.json", result)
    _checksums(out)
    log(f"verdict: {verdict} -> {out}")
    return result
