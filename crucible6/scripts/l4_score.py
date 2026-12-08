#!/usr/bin/env python
"""L4-T scoring (EVALUATOR role; a separate process that never trains): verify, evaluate, decide, write raw results.

    python crucible6/scripts/l4_score.py --registry crucible6/docs/EXPERIMENT_REGISTRY.json \\
        --sources <source run dirs> --shuf-sources <SHUF source run dirs> --targets <target run dirs> --out <dir>

Follows scripts/l1c_score.py (the L1-A2 harness, policy keys, validity checks and statistics code) with the L4-T
protocol (scripts/l4_protocol.py). Order of checks, any failure raises before anything is scored: no salt-like
environment variable; no live l1_run.py / l4_target.py process; the registered entry (protocol hash, status, the
recorded sealed commitment, the recorded training code trees); the sealed set (l4_seal.load_verified); the sources
(manifests, clean tree, SHA256SUMS of learner.msgpack and init_params.msgpack, the recorded init hashes, SHUF inits
identical to the source inits, files older than the seal); the target runs (manifests, protocol hash, clean tree, every
arm x seed x milestone snapshot present once, SHA256SUMS, older than the seal, and each run's start parameters
recomputed from the verified sources). --dry-run skips the registry and the registered-run checks (rehearsals and the
toy end-to-end test; its output is labelled and is never an L4-T read-out).

Evaluated arms (arm names enter the L1-A2 policy-key rule): ptft, scratch, permft, shufft (u = 320) and their *_mid
(u = 160); zero-shot zs_pt, zs_perm, zs_shuf, frozen (the recorded init), random (per learner seed), wait_only;
l1ref_5m (u = 320) and l1ref_50m (u = 3,060) for seeds 20 and 21.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l4_protocol as L  # noqa: E402
import l4_seal as SEAL  # noqa: E402
import l4_target as TG  # noqa: E402
import numpy as np  # noqa: E402

from crucible6.evalx import l1a2 as P  # noqa: E402
from crucible6.evalx import l1a2_sealed as S  # noqa: E402
from crucible6.evalx.l1a2_scoring import _checksums, _write_json, code_commit  # noqa: E402

FINAL_ARMS = ("ptft", "scratch", "permft", "shufft")


def registered_entry(registry_path) -> dict:
    reg = json.loads(Path(registry_path).read_text())
    for e in reg.get("experiments", []):
        if e.get("id") == L.EXPERIMENT_ID:
            if e.get("protocol_sha256") != L.protocol_sha256():
                raise ValueError("registered protocol hash differs from scripts/l4_protocol.py")
            if not str(e.get("status", "")).strip().lower().startswith("registered"):
                raise ValueError(f"{L.EXPERIMENT_ID} is not marked registered")
            return e
    raise ValueError(f"{L.EXPERIMENT_ID} is not in the registry")


def _older(f: Path, seal_t: float | None):
    if seal_t is not None and not f.stat().st_mtime < seal_t:
        raise ValueError(f"{f}: not older than the sealed set")


def sources(dirs, seeds, shuffled: bool, spec: dict, seal_t, expect_trees, dry_run) -> dict:
    """seed -> verified source record (l4_target.check_source plus the registered-run checks)."""
    found = {}
    for d in map(Path, dirs):
        man = json.loads((d / "manifest.json").read_text())
        if not dry_run and expect_trees and (man.get("code_trees") != expect_trees or man.get("worktree_dirty")):
            raise ValueError(f"{d}: trained with code trees {man.get('code_trees')} (dirty={man.get('worktree_dirty')}),"
                             f" registered {expect_trees}")
        for s in man.get("learner_seeds", []):
            s = int(s)
            if s not in seeds:
                continue
            if s in found:
                raise ValueError(f"{'SHUF ' if shuffled else ''}source seed {s} found in two run directories")
            rec = TG.check_source(d, s, shuffled, spec)
            for rel in (f"seed{s}/learner.msgpack", f"seed{s}/init_params.msgpack"):
                _older(d / rel, seal_t)
            found[s] = rec
    missing = sorted(set(seeds) - set(found))
    if missing:
        raise ValueError(f"no {'SHUF ' if shuffled else ''}source for learner seeds {missing}")
    return found


def targets(dirs, want: dict, spec: dict, seal_t, expect_trees, dry_run) -> tuple[dict, list]:
    """want: arm -> seeds. Returns ((arm, seed, milestone) -> (path, run ppo dict, start record), records)."""
    found, records = {}, []
    for d in map(Path, dirs):
        man = json.loads((d / "manifest.json").read_text())
        arm = man["arm"]
        if man.get("experiment") != L.EXPERIMENT_ID or man.get("protocol_sha256") != L.protocol_sha256():
            raise ValueError(f"{d}: not an {L.EXPERIMENT_ID} target run under this protocol")
        if "finished" not in man:
            raise ValueError(f"{d}: target run has not finished")
        if not dry_run:
            if man.get("toy"):
                raise ValueError(f"{d}: a toy run")
            if expect_trees and (man.get("code_trees") != expect_trees or man.get("worktree_dirty")):
                raise ValueError(f"{d}: trained with code trees {man.get('code_trees')} "
                                 f"(dirty={man.get('worktree_dirty')}), registered {expect_trees}")
            if man["pool"]["content_sha256"] != L.TARGET_POOL_SHA256:
                raise ValueError(f"{d}: target pool differs from the protocol's")
            if man["milestones"] != list(L.MILESTONES[arm]):
                raise ValueError(f"{d}: milestones {man['milestones']} differ from the protocol's")
        if man.get("config") != json.loads(spec["cfg"].to_json()):
            raise ValueError(f"{d}: world config differs from level 1's")
        sums = TG.read_sums(d)
        for s, rec in man["seeds"].items():
            s = int(s)
            if s not in want.get(arm, ()):
                continue
            for m in man["milestones"]:
                snap = rec["milestones"][str(m)]
                rel = f"seed{s}/{snap['path']}"
                h = TG.sha256_file(d / rel)
                if sums.get(rel) != h or h != snap["sha256"]:
                    raise ValueError(f"{d / rel}: sha256 does not match the run's SHA256SUMS / manifest")
                _older(d / rel, seal_t)
                if (arm, s, m) in found:
                    raise ValueError(f"{arm} seed {s} milestone {m} found in two run directories")
                found[(arm, s, int(m))] = (d / rel, man["ppo"], rec["start"])
                records.append({"arm": arm, "seed": s, "milestone": int(m), "path": str(d / rel), "sha256": h,
                                "run_commit": man.get("commit"), "worktree_dirty": man.get("worktree_dirty"),
                                "start_params_sha256": rec["start"]["start_params_sha256"]})
    missing = [(a, s, m) for a, ss in want.items() for s in ss for m in spec["milestones"][a]
               if (a, s, int(m)) not in found]
    if missing:
        raise ValueError(f"missing target snapshots (arm, seed, milestone): {missing}")
    return found, sorted(records, key=lambda r: (r["arm"], r["seed"], r["milestone"]))


def score(registry_path, source_dirs, shuf_dirs, target_dirs, out_dir, sealed_dir=L.SEALED_DIR,
          seeds=L.LEARNER_SEEDS, l1ref_seeds=L.L1REF_SEEDS, dry_run=False, spot_check=8, spec=None,
          log=print) -> dict:
    from flax import serialization
    from crucible6.evalx import l1a2_harness as H
    from crucible6.evalx.l1a2_policies import WaitOnly
    from crucible6.learn import PPOHParams, PPORNN, RandomPolicy
    spec = spec or TG.protocol_spec()
    seeds, l1ref_seeds = [int(s) for s in seeds], [int(s) for s in l1ref_seeds]
    if not dry_run and (seeds != list(L.LEARNER_SEEDS) or l1ref_seeds != list(L.L1REF_SEEDS) or spec["toy"]):
        raise ValueError("a registered scoring uses the protocol's seeds and specification")
    t_all = time.time()
    if S.salt_env_vars():
        raise S.SealError(f"refusing to score: salt-like environment variables present {S.salt_env_vars()}")
    live = S.running_training_processes(L.TRAINING_PATTERNS)
    if live and not dry_run:
        raise RuntimeError(f"refusing to score while training processes are alive (pids {live})")
    entry = None if dry_run else registered_entry(registry_path)
    commitment = None if dry_run else entry["seeds"]["sealed_eval_world_seeds"]["sha256_commitment"]
    expect_trees = None if dry_run else entry["training_code_trees"]
    cfg = spec["cfg"]
    pool, seal_rep = SEAL.load_verified(sealed_dir, commitment, spot_check=spot_check, log=log, cfg=cfg,
                                        allow_test=bool(dry_run))
    seal_t = _dt.datetime.fromisoformat(seal_rep["receipt"]["created_at"]).timestamp()
    src = sources(source_dirs, seeds, False, spec, seal_t, expect_trees, dry_run)
    shuf = sources(shuf_dirs, seeds, True, spec, seal_t, expect_trees, dry_run)
    bad = [s for s in seeds if shuf[s]["init_params_sha256"] != src[s]["init_params_sha256"]]
    if bad:
        raise ValueError(f"SHUF sources of seeds {bad} did not start from the source inits")
    want = {a: (l1ref_seeds if a == "l1ref" else seeds) for a in L.ARMS}
    found, ck = targets(target_dirs, want, spec, seal_t, expect_trees, dry_run)

    # ------------------------------------------------------------ parameters (every start recomputed from the sources)
    net = PPORNN(cfg, seeds[0], hp=PPOHParams(**spec["ppo"], anneal_updates=1))       # evaluation network only
    params, starts = {}, {}
    for s in seeds:
        hp_src = PPOHParams(**src[s]["ppo"])
        Ls = PPORNN(spec["source_cfg"], s, hp=hp_src)
        template = Ls.init_params()
        init = serialization.from_bytes(template, (Path(src[s]["run_dir"]) / f"seed{s}" /
                                                   "init_params.msgpack").read_bytes())
        p_src = Ls.load((Path(src[s]["run_dir"]) / f"seed{s}" / "learner.msgpack").read_bytes())["params"]
        p_shuf = PPORNN(spec["source_cfg"], s, hp=PPOHParams(**shuf[s]["ppo"])).load(
            (Path(shuf[s]["run_dir"]) / f"seed{s}" / "learner.msgpack").read_bytes())["params"]
        p_perm = L.permuted(p_src, s)
        params[("zs_pt", s)], params[("zs_perm", s)], params[("zs_shuf", s)] = p_src, p_perm, p_shuf
        params[("frozen", s)] = init
        starts.update({("ptft", s): p_src, ("scratch", s): init, ("permft", s): p_perm, ("shufft", s): p_shuf,
                       ("l1ref", s): init})
    for (arm, s, m), (path, ppo, start) in found.items():
        if L.params_sha256(starts[(arm, s)]) != start["start_params_sha256"]:
            raise ValueError(f"{arm} seed {s}: the run's start parameters are not the verified source's")
        T = PPORNN(cfg, s, hp=PPOHParams(**ppo))
        p = T.load(Path(path).read_bytes())["params"]
        ms = spec["milestones"][arm]
        name = {"l1ref": {ms[0]: "l1ref_5m", ms[-1]: "l1ref_50m"}}.get(arm, {ms[0]: f"{arm}_mid", ms[-1]: arm})[m]
        params[(name, s)] = p

    order = list(FINAL_ARMS) + [f"{a}_mid" for a in FINAL_ARMS] + ["zs_pt", "zs_perm", "zs_shuf", "frozen"]
    runs = [("wait_only", 0, WaitOnly(cfg, 0), {}, L.WAIT_EPISODES)]
    rnd = RandomPolicy(cfg, 0)
    for arm in order:
        for s in seeds:
            runs.append((arm, s, net, params[(arm, s)], L.EVAL_EPISODES))
    for s in seeds:
        runs.append(("random", s, rnd, {}, L.EVAL_EPISODES))
    for arm in ("l1ref_5m", "l1ref_50m"):
        for s in l1ref_seeds:
            runs.append((arm, s, net, params[(arm, s)], L.EVAL_EPISODES))
    fe = H.make_functional(cfg, pool, mode=L.MODE, horizon=cfg.horizon)
    t0 = time.time()
    evals, arm_seeds, checks = H.evaluate_arms(fe, runs, log=log)
    eval_wall = time.time() - t0
    valid = P.validity(evals, checks)
    scores = P.scores_from_evals(evals, metrics=("ep_net_chem", "ep_len"))
    decision = L.decide(scores, seed_order=arm_seeds)
    verdict = decision["verdict"] if valid["valid"] else "INVALID"
    if dry_run:
        verdict = f"DRY-RUN ({verdict}; not an L4-T read-out)"
    out = Path(out_dir)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for arm, evs in evals.items():
        for s, ev in zip(arm_seeds[arm], evs):
            np.savez_compressed(out / "eval" / f"{arm}_seed{s}.npz", **ev)
    import flax
    import jax
    import optax
    manifest = {"experiment": L.EXPERIMENT_ID, "role": "evaluator (never trains)", "dry_run": bool(dry_run),
                "toy": bool(spec["toy"]), "protocol_sha256": L.protocol_sha256(),
                "registry_entry_sha256": (hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
                                          if entry else None),
                "code_commit": code_commit(), "code": TG.code_state(),
                "sealed": {"sha256_commitment": seal_rep["sha256_commitment"], "pool_sha256": seal_rep["pool_sha256"],
                           "created_at": seal_rep["receipt"]["created_at"], "permissions": seal_rep["permissions"],
                           "spot_checked_worlds": seal_rep["spot_checked_worlds"],
                           "skipped_checked": seal_rep["skipped_checked"], "n_worlds": len(pool),
                           "disjoint_from": seal_rep["receipt"].get("disjoint_from")},
                "sources": {str(s): src[s] for s in seeds}, "shuf_sources": {str(s): shuf[s] for s in seeds},
                "checkpoints": ck, "arm_seeds": arm_seeds, "learner_seeds": seeds, "l1ref_seeds": l1ref_seeds,
                "versions": {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
                             "optax": optax.__version__, "numpy": np.__version__},
                "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "host": platform.node()},
                "wall_s": {"eval": eval_wall, "total": time.time() - t_all},
                "finished": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    result = {"experiment": L.EXPERIMENT_ID, "verdict": verdict, "validity": valid, "decision": decision,
              "arm_means": H.arm_summary(evals)}
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "decision.json", result)
    log(f"verdict: {verdict} -> {out}")
    _checksums(out)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(Path(__file__).resolve().parents[1] / "docs/EXPERIMENT_REGISTRY.json"))
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--shuf-sources", nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sealed-dir", default=L.SEALED_DIR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    score(a.registry, a.sources, a.shuf_sources, a.targets, a.out, a.sealed_dir, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
