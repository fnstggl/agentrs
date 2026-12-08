#!/usr/bin/env python
"""L4-T target runner (TRAINING role: trains and saves checkpoints only; never evaluates, holds no salt, refuses to
start while the L4 sealed directory exists).

    python crucible6/scripts/l4_target.py --arm ptft  --source <source run dirs> --out <dir> [--seeds 20 21 ...]
    python crucible6/scripts/l4_target.py --arm shufft --source <SHUF source run dirs> --out <dir>
    python crucible6/scripts/l4_target.py --arm l1ref --source <source run dirs> --out <dir>     (seeds 20, 21)

Run with CUDA_VISIBLE_DEVICES="" taskset -c <cores>; --devices 4 (the protocol's) sets the XLA host device count.

Arms (scripts/l4_protocol.py; the target side is identical for every arm: the level-1 training pool, `intake`,
l1_common.PPO, fresh Adam, lr annealed over the arm's last milestone, 64 world slots on 4 devices, env / rollout keys
PRNGKey(10_000 + s) / PRNGKey(20_000 + s)):
  ptft    start from <source>/seed<s>/learner.msgpack (the source's final parameters)
  scratch start from <source>/seed<s>/init_params.msgpack, whose sha256 must equal the one the source run recorded
          AND must equal a regeneration of PPORNN(seed s)'s initialisation
  permft  the ptft start with every leaf permuted (l4_protocol.permuted)
  shufft  start from the SHUF source's learner.msgpack (a source run with shuffle_feedback = true)
  l1ref   the scratch start, trained on level 1 at the source budget (3,060 updates; snapshot also at 320)

Every source is verified before training: run manifest (experiment id, not a pilot, clean tree, level 0, intake,
hyperparameters, 3,060 updates, config, shuffle flag), SHA256SUMS of learner.msgpack and init_params.msgpack, and the
recorded init hash. Checkpoints: atomic, resumable full-carry checkpoints (crucible6.learn.checkpoint) under
seed<s>/ckpt; at each milestone m an atomic snapshot seed<s>/learner_u<m:05d>.msgpack (L.save). A killed run
restarted with the same arguments resumes exactly. Provenance (D6-71 (f)) in manifest.json: code commit and clean-tree
flag, config, seeds, dependency versions, source manifest / checkpoint / init sha256, target pool content sha256,
snapshot sha256. SHA256SUMS is written last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

_ND = int(sys.argv[sys.argv.index("--devices") + 1]) if "--devices" in sys.argv else None
if __name__ == "__main__":
    _ND = 4 if _ND is None else _ND
    if _ND > 1:                              # XLA host devices must be configured before jax initialises a backend
        os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={_ND} " +
                                   os.environ.get("XLA_FLAGS", "")).strip()
        import jax
        try:
            jax.config.update("jax_num_cpu_devices", _ND)
        except Exception:                    # older jax: the XLA flag above is the mechanism
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l4_protocol as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class RefusedError(RuntimeError):
    pass


def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def code_state() -> dict:
    commit = sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirty = sh(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"]) != ""
    return {"commit": commit, "worktree_dirty": dirty,
            "code_trees": {t: sh(["git", "-C", str(ROOT), "rev-parse", f"HEAD:crucible6/{t}"]) for t in ("src", "scripts")}}


def versions() -> dict:
    import flax
    import jax
    import numpy as np
    import optax
    return {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
            "optax": optax.__version__, "numpy": np.__version__}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj):
    write_atomic(path, json.dumps(obj, indent=1, default=str).encode())


def checksums(out: Path):
    lines = [f"{sha256_file(f)}  {f.relative_to(out)}" for f in sorted(out.rglob("*"))
             if f.is_file() and f.name != "SHA256SUMS" and not f.name.endswith(".tmp")]
    write_atomic(out / "SHA256SUMS", ("\n".join(lines) + "\n").encode())


def read_sums(d: Path) -> dict:
    sums = {}
    for line in (d / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    return sums


def protocol_spec() -> dict:
    """The registered target side (the CLI never uses anything else)."""
    return {"toy": False, "cfg": L.CFG, "source_cfg": L.SOURCE_CFG, "ppo": dict(L.PPO), "n_worlds": L.N_WORLDS_PARALLEL,
            "devices": L.DEVICES, "chunk": L.CHUNK, "milestones": dict(L.MILESTONES), "ckpt_every": 4,
            "source_updates": L.SOURCE_UPDATES, "sealed_dir": L.SEALED_DIR, "pool": None,
            "pool_sha256": L.TARGET_POOL_SHA256}


def guard_learner_side(spec: dict):
    """The learner side holds no salt and never coexists with the sealed set (D6-71 3)."""
    from crucible6.evalx import l1a2_sealed as S
    if S.salt_env_vars():
        raise RefusedError(f"refusing to train: salt-like environment variables present {S.salt_env_vars()}")
    if Path(spec["sealed_dir"]).exists():
        raise RefusedError(f"refusing to train: the L4 sealed directory {spec['sealed_dir']} exists (the sealed set is "
                           "minted only after every target run has ended)")


def source_dir(src_dirs, seed: int) -> Path:
    """The one run directory among `src_dirs` (a path or a list of paths) that trained learner seed `seed`."""
    dirs = [Path(src_dirs)] if isinstance(src_dirs, (str, Path)) else [Path(d) for d in src_dirs]
    hits = [d for d in dirs if int(seed) in [int(s) for s in
                                             json.loads((d / "manifest.json").read_text()).get("learner_seeds", [])]]
    if len(hits) != 1:
        raise RefusedError(f"learner seed {seed} is in {len(hits)} of the source directories {[str(d) for d in dirs]}")
    return hits[0]


def check_source(src_dir, seed: int, shuffled: bool, spec: dict) -> dict:
    """Verify a source run (l1_run.py --train-only) for one learner seed; returns its provenance record."""
    d = Path(src_dir)
    man = json.loads((d / "manifest.json").read_text())
    want_id = L.SHUF_EXPERIMENT_ID if shuffled else L.SOURCE_EXPERIMENT_ID
    problems = []
    if bool(man.get("shuffle_feedback")) != bool(shuffled):
        problems.append(f"shuffle_feedback={man.get('shuffle_feedback')} (expected {bool(shuffled)})")
    if not spec["toy"]:
        if man.get("experiment") != want_id or man.get("pilot"):
            problems.append(f"experiment {man.get('experiment')!r} (pilot={man.get('pilot')}), expected {want_id!r}")
        if man.get("worktree_dirty"):
            problems.append("source trained from a dirty tree")
        if man.get("signal_mode") != L.MODE or man.get("ladder", {}).get("level") != L.SOURCE_LEVEL:
            problems.append("signal mode / level differ from the protocol")
        if {k: v for k, v in man["ppo"].items() if k != "anneal_updates"} != L.PPO:
            problems.append("hyperparameters differ from l1_common.PPO")
        if man["budget"]["n_updates"] != spec["source_updates"] or man["ppo"].get("anneal_updates") != spec["source_updates"]:
            problems.append(f"source budget {man['budget']['n_updates']} updates, expected {spec['source_updates']}")
        if man.get("n_worlds_parallel") != L.N_WORLDS_PARALLEL or man.get("devices") != L.DEVICES:
            problems.append("world slots / devices differ from the protocol")
        if man.get("train_world_seeds") != {"first": 3_000_000, "count": L.N_TRAIN_WORLDS} or \
                man.get("train_pool_content_sha256") != L.SOURCE_POOL_SHA256:
            problems.append("source training pool differs from L1-C's (seeds / content sha256)")
    if man.get("config") != json.loads(spec["source_cfg"].to_json()):
        problems.append("source world config differs from level 0's")
    if int(seed) not in [int(s) for s in man.get("learner_seeds", [])]:
        problems.append(f"seed {seed} not in the source run")
    if "finished" not in man:
        problems.append("source run has not finished")
    rec = {"run_dir": str(d), "run_id": man.get("run_id"), "experiment": man.get("experiment"),
           "commit": man.get("commit"), "code_trees": man.get("code_trees"), "worktree_dirty": man.get("worktree_dirty"),
           "shuffle_feedback": bool(man.get("shuffle_feedback")),
           "manifest_sha256": sha256_file(d / "manifest.json")}
    if not problems:
        sums = read_sums(d)
        for rel, key in ((f"seed{seed}/learner.msgpack", "learner_sha256"),
                         (f"seed{seed}/init_params.msgpack", "init_params_sha256")):
            h = sha256_file(d / rel)
            if sums.get(rel) != h:
                problems.append(f"{rel}: sha256 does not match the source's SHA256SUMS")
            rec[key] = h
        recorded = (man.get("init_params_sha256") or {}).get(str(seed))
        if recorded is None or recorded != rec.get("init_params_sha256"):
            problems.append(f"seed {seed}: init_params.msgpack differs from the init hash recorded at source training")
        rec["init_params_sha256_recorded"] = recorded
        rec["ppo"] = man["ppo"]
    if problems:
        raise RefusedError(f"source {d} seed {seed}: " + "; ".join(problems))
    return rec


def start_params(arm: str, seed: int, src_dir, spec: dict):
    """(start params, provenance) of one arm and learner seed (arm-specific source checks included)."""
    import jax
    import numpy as np
    from flax import serialization
    from crucible6.learn import PPOHParams, PPORNN
    src_dir = source_dir(src_dir, seed)
    rec = check_source(src_dir, seed, arm == "shufft", spec)
    S = PPORNN(spec["source_cfg"], int(seed), hp=PPOHParams(**rec["ppo"]))
    d = Path(src_dir) / f"seed{seed}"
    init_bytes = (d / "init_params.msgpack").read_bytes()
    template = jax.device_get(S.init_params())
    regen = serialization.to_bytes(template)
    rec["init_regenerated_sha256"] = hashlib.sha256(regen).hexdigest()
    if arm in ("scratch", "l1ref"):
        if hashlib.sha256(init_bytes).hexdigest() != rec["init_params_sha256_recorded"]:
            raise RefusedError(f"{arm} seed {seed}: init differs from the recorded init hash")
        if regen != init_bytes:
            raise RefusedError(f"{arm} seed {seed}: the recorded init differs from a regeneration of PPORNN seed {seed}")
        params = serialization.from_bytes(template, init_bytes)
        rec["start"] = "the source's recorded initial parameters (init_params.msgpack)"
    else:
        params = S.load((d / "learner.msgpack").read_bytes())["params"]
        rec["start"] = "the source's final parameters (learner.msgpack)"
        if arm == "permft":
            params = L.permuted(params, seed)
            rec["start"] += f", every leaf permuted (np.random.default_rng(70_000 + 100 * {seed} + leaf index))"
    rec["start_params_sha256"] = L.params_sha256(params)
    leaves = jax.tree_util.tree_leaves(params)
    rec["start_param_count"] = int(sum(np.asarray(x).size for x in leaves))
    return params, rec


def target_pool(spec: dict, workers: int, log):
    from crucible6.evalx import l1a2_sealed as S
    if spec["pool"] is not None:
        pool = spec["pool"]
    else:
        import ladder_pools
        pool, _ = ladder_pools.pools(L.TARGET_LEVEL, n_train=L.N_TRAIN_WORLDS, workers=workers, log=log,
                                     validation=False)
    h = S.sha256_bytes(S.pool_bytes(pool))
    if spec["pool_sha256"] is not None and h != spec["pool_sha256"]:
        raise RefusedError(f"target training pool content {h[:16]}... differs from the protocol's "
                           f"{spec['pool_sha256'][:16]}...")
    return pool, h


def train_arm(arm: str, seeds, src_dir, out_dir, spec: dict | None = None, workers: int = 8, log=print) -> dict:
    """Train one arm for the given learner seeds (sequentially); resumable. Returns the run manifest."""
    import jax
    import jax.numpy as jnp
    from crucible6.env import VecEnv
    from crucible6.learn import PPOHParams, PPORNN
    from crucible6.learn.train import FusedTrainer
    spec = spec or protocol_spec()
    if arm not in L.ARMS:
        raise ValueError(f"unknown arm {arm}")
    allowed = L.L1REF_SEEDS if arm == "l1ref" else L.LEARNER_SEEDS
    if not spec["toy"] and any(int(s) not in allowed for s in seeds):
        raise RefusedError(f"arm {arm}: seeds must be in {allowed}")
    guard_learner_side(spec)
    for s in seeds:                                             # every source verified before anything is written
        check_source(source_dir(src_dir, s), int(s), arm == "shufft", spec)
    code = code_state()
    if not spec["toy"] and code["worktree_dirty"]:
        raise RefusedError("refusing to train: src/ or scripts/ are dirty (provenance, D6-71 (f))")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    milestones = tuple(int(m) for m in spec["milestones"][arm])
    cfg = spec["cfg"]
    D = int(spec["devices"])
    if len(jax.devices()) < D:
        raise RefusedError(f"{D} devices requested, jax sees {len(jax.devices())} (start with --devices)")
    hp_d = dict(spec["ppo"])
    steps_per_update = hp_d["n_steps"] * spec["n_worlds"] * cfg.n_agents
    manifest = {"experiment": L.EXPERIMENT_ID, "role": "target training (learner side; no evaluation, no salt)",
                "toy": bool(spec["toy"]), "arm": arm, "protocol_sha256": L.protocol_sha256(), **code,
                "argv": sys.argv, "config": json.loads(cfg.to_json()), "level": L.TARGET_LEVEL, "signal_mode": L.MODE,
                "ppo": dict(hp_d, anneal_updates=milestones[-1]), "learner_seeds": [int(s) for s in seeds],
                "milestones": list(milestones), "n_worlds_parallel": spec["n_worlds"], "devices": D,
                "chunk": spec["chunk"], "steps_per_update": steps_per_update,
                "keys": {"env": "PRNGKey(10_000 + s)", "rollout": "PRNGKey(20_000 + s)"},
                "versions": versions(),
                "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "host": platform.node(),
                             "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
                             "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                             "jax_devices": [str(x) for x in jax.devices()]},
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seeds": {}}
    if (out / "manifest.json").exists():                                    # a restart: keep the run's history
        prev = json.loads((out / "manifest.json").read_text())
        if prev.get("arm") != arm or prev.get("protocol_sha256") != manifest["protocol_sha256"] or \
                prev.get("learner_seeds") != manifest["learner_seeds"]:
            raise RefusedError(f"{out} holds a different arm / protocol / seed list")
        if not spec["toy"] and (prev.get("code_trees") != code["code_trees"] or code["worktree_dirty"]):
            raise RefusedError(f"{out} was started with code trees {prev.get('code_trees')}; a resume must use the "
                               "same clean code")
        for k in ("started", "seeds", "resumes", "pool"):
            if k in prev:
                manifest[k] = prev[k]
        manifest.setdefault("resumes", []).append({"process_restart_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                   "commit": code["commit"], "worktree_dirty": code["worktree_dirty"]})
    write_json(out / "manifest.json", manifest)
    t0 = time.time()
    pool, pool_sha = target_pool(spec, workers, log)
    manifest["pool"] = {"content_sha256": pool_sha, "n_worlds": len(pool), "first_seed": int(pool.seeds[0]),
                        "last_seed": int(pool.seeds[-1]), "build_s": time.time() - t0}
    write_json(out / "pools" / "train_pool.json", pool.manifest())
    write_json(out / "manifest.json", manifest)
    fe = VecEnv(cfg, "jax", n_worlds=spec["n_worlds"] // D, mode=L.MODE, pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    hp = PPOHParams(**hp_d, anneal_updates=milestones[-1])
    for s in seeds:
        s = int(s)
        sd = out / f"seed{s}"
        rec = manifest["seeds"].get(str(s), {})
        snaps = rec.get("milestones", {})
        if all(str(m) in snaps and (sd / snaps[str(m)]["path"]).exists() and
               sha256_file(sd / snaps[str(m)]["path"]) == snaps[str(m)]["sha256"] for m in milestones):
            log(f"{arm} seed {s}: all milestones present (resume), skipping")
            continue
        params, prov = start_params(arm, s, src_dir, spec)
        if "start" in rec and rec["start"]["start_params_sha256"] != prov["start_params_sha256"]:
            raise RefusedError(f"{arm} seed {s}: start parameters differ from the ones this run started from")
        T = PPORNN(cfg, s, hp=hp)
        ls = T.init()
        if [x.shape for x in jax.tree_util.tree_leaves(ls["params"])] != \
                [x.shape for x in jax.tree_util.tree_leaves(params)]:
            raise RefusedError("source and target networks differ in structure")
        ls["params"] = jax.tree_util.tree_map(jnp.asarray, params)
        ls["opt_state"] = T.tx.init(ls["params"])                                     # fresh Adam
        rec = dict(rec, start=prov, milestones=snaps)
        manifest["seeds"][str(s)] = rec
        write_json(out / "manifest.json", manifest)
        trainer = FusedTrainer(fe, T, chunk=spec["chunk"], n_devices=D)
        t_seed = time.time()
        curve = []

        def lg(row, s=s):
            if "resumed_from_update" in row:
                log(f"{arm} seed {s}: resumed from checkpoint at update {row['resumed_from_update']}")
                manifest.setdefault("resumes", []).append({"seed": s, "update": row["resumed_from_update"],
                                                           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            else:
                f = {k: (row.get(k) if row.get(k) is not None else float("nan"))
                     for k in ("ep_chem_net", "ep_len", "entropy")}
                log(f"{arm} seed {s} update {row['update']} steps {row['agent_steps']:.3g} "
                    f"chem {f['ep_chem_net']:.2f} len {f['ep_len']:.1f} ent {f['entropy']:.3f} "
                    f"wall {row['wall_s']:.0f}s")
        for m in milestones:
            name = f"learner_u{m:05d}.msgpack"
            if str(m) in snaps and (sd / name).exists() and sha256_file(sd / name) == snaps[str(m)]["sha256"]:
                continue
            guard_learner_side(spec)
            ls, _, curve = trainer.run(ls, m, jax.random.PRNGKey(10_000 + s), jax.random.PRNGKey(20_000 + s),
                                       log=lg, ckpt_dir=sd / "ckpt", ckpt_every=spec["ckpt_every"],
                                       meta={"arm": arm, "seed": s, "milestone": m})
            if not curve or curve[-1]["update"] != m:
                raise RefusedError(f"{arm} seed {s}: training stopped at {curve[-1]['update'] if curve else 0}, "
                                   f"expected milestone {m} (a checkpoint beyond the milestone without its snapshot)")
            ls = dict(ls, n_updates=jnp.asarray(m, jnp.int32))
            data = T.save(ls)
            write_atomic(sd / name, data)
            snaps[str(m)] = {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "updates": m,
                             "agent_steps": m * steps_per_update, "params_sha256": L.params_sha256(ls["params"]),
                             "wall_s": curve[-1]["wall_s"]}
            rec["milestones"] = snaps
            write_json(sd / "curve.json", curve)
            write_json(out / "manifest.json", manifest)
            log(f"{arm} seed {s}: milestone {m} saved ({name})")
        wall = curve[-1]["wall_s"] if curve else time.time() - t_seed
        rec["train_wall_s"] = wall
        rec["agent_steps_per_s"] = milestones[-1] * steps_per_update / max(wall, 1e-9)
        write_json(out / "manifest.json", manifest)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(out / "manifest.json", manifest)
    log(f"done ({arm}): {out}")                       # the final log line comes BEFORE SHA256SUMS
    checksums(out)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=L.ARMS, required=True)
    ap.add_argument("--source", nargs="+", required=True,
                    help="source run directories (the SHUF sources for --arm shufft); each seed must be in exactly one")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--devices", type=int, default=L.DEVICES)
    ap.add_argument("--workers", type=int, default=8, help="world-generation processes (pool cache miss only)")
    a = ap.parse_args()
    if a.devices != L.DEVICES:
        raise SystemExit(f"the protocol trains on {L.DEVICES} devices")
    seeds = a.seeds or list(L.L1REF_SEEDS if a.arm == "l1ref" else L.LEARNER_SEEDS)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    try:
        train_arm(a.arm, seeds, a.source, a.out, protocol_spec(), workers=a.workers, log=log)
    except RefusedError as e:
        raise SystemExit(f"REFUSED: {e}")


if __name__ == "__main__":
    main()
