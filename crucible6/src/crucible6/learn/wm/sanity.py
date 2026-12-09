"""Throughput and learning sanity runs of the WS-WM learners on learnability-ladder worlds. DEVELOPMENT DATA ONLY:
training-pool curves of one learner seed, no sealed worlds, no registered criteria; never evidence of discovery.

    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu taskset -c <lane> python -m crucible6.learn.wm.sanity \
        --learner wm_dreamer --level 0 --mode intake --agent-steps 3000000 --out /workspace/crucible6-runs/wm/<run>

Same setup as the ladder intake pilots of scripts/l1_run.py (level-0 training pool of 256 worlds, 64 world slots x 4
agents, horizon 512, rollout 64, env / rollout keys 10000 + seed / 20000 + seed), so the training curve can be put
next to the PPO-RNN records in /workspace/crucible6-runs/intake/L0-ppo_rnn-intake.

Output: manifest.json (label "development", commit, argv, hyperparameters, pool key and content hash, hardware and
affinity, wall times, throughput), curve.json (per-update metrics), accounting.json (exact counters + FLOPs),
learner_final.msgpack (+ .sha256; the WM replay buffer is not included), SHA256SUMS. Resumable through the fused
trainer's checkpoints; checkpoints are deleted at the end (their hashes are recorded) unless --keep-ckpt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]          # .../crucible6


def _early_devices() -> int:
    if "--devices" in sys.argv:
        return int(sys.argv[sys.argv.index("--devices") + 1])
    return 1


_ND = _early_devices()
if _ND > 1:
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={_ND} " + os.environ.get("XLA_FLAGS", "")

import jax  # noqa: E402
import numpy as np  # noqa: E402

LEARNERS = ("wm_dreamer", "wm_mpc", "ppo_icm", "ppo_rnd", "ppo_rnn")


def _sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _parse_kv(items, base: dict, what: str) -> dict:
    out = dict(base)
    for kv in items:
        k, v = kv.split("=", 1)
        if k not in out:
            raise SystemExit(f"unknown {what} hyperparameter {k}")
        t = type(out[k])
        out[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    return out


def _pool_arrays_sha256(pool) -> str:
    """sha256 over every world's params and initial-state arrays (sorted keys, raw bytes). Computed here rather than
    with the evaluator package (the learner package never imports the evaluator side)."""
    h = hashlib.sha256()
    for p, st in zip(pool.params, pool.states):
        for tree in (p, st):
            for k in sorted(tree):
                h.update(k.encode())
                h.update(np.ascontiguousarray(np.asarray(tree[k])).tobytes())
    return h.hexdigest()


def _peak_rss() -> int:
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_learner(name, cfg, seed, hp_items, icm_items, rnd_items, n_updates):
    sys.path.insert(0, str(ROOT / "scripts"))
    import l1_common as LC
    from ..ppo_rnn import PPOHParams
    from ..rnd import RNDHParams
    from .curiosity import Accounted
    from .dreamer import DreamerHParams, DreamerLite, DreamerMPC
    from .icm import ICMHParams, PPOICM
    if name in ("wm_dreamer", "wm_mpc"):
        import dataclasses
        hp = DreamerHParams(**_parse_kv(hp_items, dataclasses.asdict(DreamerHParams()), "Dreamer"))
        return (DreamerLite if name == "wm_dreamer" else DreamerMPC)(cfg, seed, hp=hp)
    base = dict(LC.PPO)                                         # the L1 / ladder pilot PPO hyperparameters
    hp = PPOHParams(**_parse_kv(hp_items, base, "PPO"), anneal_updates=n_updates)
    if name == "ppo_icm":
        import dataclasses
        return Accounted(PPOICM(cfg, seed, hp=hp, icm=ICMHParams(**_parse_kv(icm_items,
                                                                             dataclasses.asdict(ICMHParams()), "ICM"))))
    if name == "ppo_rnd":
        from ..rnd import PPORND
        return Accounted(PPORND(cfg, seed, hp=hp, rnd=RNDHParams(**_parse_kv(rnd_items, dict(LC.RND), "RND"))))
    from ..ppo_rnn import PPORNN
    return Accounted(PPORNN(cfg, seed, hp=hp))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", choices=LEARNERS, required=True)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--family", default=None, help="a built discovery family (e.g. A-intake): its development "
                                                   "'train' split replaces the ladder pool (generator side only)")
    ap.add_argument("--mode", default="intake")
    ap.add_argument("--agent-steps", type=int, default=3_000_000)
    ap.add_argument("--n-worlds", type=int, default=64)
    ap.add_argument("--n-train-worlds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=4, help="checkpoint every N chunks")
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool-cache", default="/workspace/crucible6-runs/wm/pools")
    ap.add_argument("--hp", nargs="*", default=[])
    ap.add_argument("--icm", nargs="*", default=[])
    ap.add_argument("--rnd", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_pools
    from ...env import VecEnv, ladder
    from ..train import FusedTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.family:
        from ...gen import disc                   # world generation for the driver only; records are discarded
        pool, _records = disc.build_pool(a.family, a.n_train_worlds, split="train", workers=a.workers)
        del _records
        cfg = pool.cfg
    else:
        cfg = ladder.level_cfg(a.level)
        pool, _ = ladder_pools.pools(a.level, n_train=a.n_train_worlds, workers=a.workers, log=log,
                                     validation=False, cache_dir=a.pool_cache)
    steps_per_update = 64 * a.n_worlds * cfg.n_agents
    n_updates = -(-a.agent_steps // steps_per_update)
    n_updates = -(-n_updates // a.chunk) * a.chunk
    L = make_learner(a.learner, cfg, a.seed, a.hp, a.icm, a.rnd, n_updates)
    if a.n_worlds % a.devices:
        raise SystemExit("--n-worlds must be divisible by --devices")
    fe = VecEnv(cfg, "jax", n_worlds=a.n_worlds // a.devices, mode=a.mode, pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    import flax
    import optax
    commit = _sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    manifest = {
        "label": "development (WS-WM sanity; not registered; training-pool curves; never evidence)",
        "learner": a.learner, "learner_name": L.name, "seed": a.seed, "level": None if a.family else a.level,
        "family": a.family, "signal_mode": a.mode,
        "commit": commit, "worktree_dirty": _sh(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src"]) != "",
        "argv": sys.argv if argv is None else argv, "config": json.loads(cfg.to_json()),
        "hyperparameters": L.hparams(), "param_count": L.param_count(),
        "declared_priors": L.declared_priors(),
        "budget": {"agent_steps_requested": a.agent_steps, "n_updates": n_updates, "steps_per_update": steps_per_update,
                   "agent_steps": n_updates * steps_per_update},
        "n_worlds_parallel": a.n_worlds, "horizon": cfg.horizon, "devices": a.devices,
        "train_pool": {"first_seed": pool.seeds[0], "count": len(pool),
                       "arrays_sha256": _pool_arrays_sha256(pool), "cache": a.pool_cache},
        "keys": {"env": 10_000 + a.seed, "rollout": 20_000 + a.seed},
        "versions": {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
                     "optax": optax.__version__, "numpy": np.__version__},
        "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
                     "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
                     "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "jax_devices": [str(d) for d in jax.devices()], "host": platform.node()},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if (out / "manifest.json").exists():
        prev = json.loads((out / "manifest.json").read_text())
        manifest["started"] = prev.get("started", manifest["started"])
        manifest["restarts"] = prev.get("restarts", []) + [time.strftime("%Y-%m-%dT%H:%M:%S%z")]
    _write(out / "manifest.json", manifest)
    log(f"{a.learner}: {n_updates} updates x {steps_per_update} agent-steps; params {L.param_count()}; out {out}")

    trainer = FusedTrainer(fe, L, chunk=a.chunk, n_devices=a.devices)
    ls0 = L.init()

    def lg(row):
        if "resumed_from_update" in row:
            log(f"resumed from update {row['resumed_from_update']}")
            return
        tm = os.times()
        row["process_cpu_s"] = tm.user + tm.system          # chunk-end rows: steady-state CPU cost per transition
        f = {k: (row.get(k) if row.get(k) is not None else float("nan"))
             for k in ("ep_return", "ep_chem_net", "ep_len")}
        extra = "".join(f" {k} {row[k]:.3f}" for k in ("wm_loss", "rew_loss", "actor_entropy", "imag_return",
                                                         "entropy", "reward_int_raw") if k in row)
        log(f"update {row['update']} steps {row['agent_steps']:.3g} ret {f['ep_return']:.3f} "
            f"chem {f['ep_chem_net']:.2f} "
            f"len {f['ep_len']:.1f} r_mean {row['reward_mean']:.5f}{extra} wall {row['wall_s']:.0f}s")

    t0 = time.time()
    tms0 = os.times()
    cpu0 = tms0.user + tms0.system
    ckpt = out / "ckpt"
    ls, carry, curve = trainer.run(ls0, n_updates, jax.random.PRNGKey(10_000 + a.seed),
                                   jax.random.PRNGKey(20_000 + a.seed), log=lg, ckpt_dir=ckpt, ckpt_every=a.ckpt_every,
                                   meta={"learner": a.learner, "seed": a.seed})
    wall = curve[-1]["wall_s"] if curve else time.time() - t0
    acct = L.accounting(ls)
    _write(out / "curve.json", curve)
    _write(out / "accounting.json", acct)
    blob = L.save(ls, include_replay=False) if a.learner.startswith("wm_") else L.save(ls)
    (out / "learner_final.msgpack").write_bytes(blob)
    (out / "learner_final.msgpack.sha256").write_text(hashlib.sha256(blob).hexdigest() + "\n")
    ck = {}
    if ckpt.exists():
        for f in sorted(ckpt.glob("ckpt-*.msgpack")):
            ck[f.name] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
        if not a.keep_ckpt:
            shutil.rmtree(ckpt)
    tms = os.times()
    cpu_s = tms.user + tms.system - cpu0
    real = acct["agent_environment_transitions"]
    manifest.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), train_wall_s=wall,
                    train_agent_steps_per_s=n_updates * steps_per_update / max(wall, 1e-9),
                    real_transitions_per_s=real / max(wall, 1e-9),
                    imagined_transitions_per_s=acct["imagined_model_transitions"] / max(wall, 1e-9),
                    process_cpu_seconds_this_session=cpu_s,
                    cpu_seconds_per_1e5_real=(cpu_s / max(real, 1) * 1e5) if not manifest.get("restarts") else None,
                    peak_rss_bytes=_peak_rss(),
                    accounting=acct, checkpoints_deleted=None if a.keep_ckpt else ck,
                    learner_final_sha256=hashlib.sha256(blob).hexdigest())
    _write(out / "manifest.json", manifest)
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out)}" for f in sorted(out.rglob("*"))
             if f.is_file() and f.name != "SHA256SUMS" and "ckpt" not in f.parts]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    log(f"done: {wall:.0f}s, {manifest['real_transitions_per_s']:.0f} real transitions/s")


def smoothed(curve: list, bucket: int = 500_000, keys=("ep_chem_net", "ep_return", "ep_len")) -> list:
    """Episode-weighted means of training-time episode statistics per bucket of agent-steps (a rollout's episode
    means weighted by its number of ended episodes), plus the valid-step reward mean."""
    out, cur = [], None
    for r in curve:
        b = int((r["agent_steps"] - 1) // bucket)
        if cur is None or cur["b"] != b:
            if cur is not None:
                out.append(cur)
            cur = {"b": b, "w": 0.0, "n": 0, "rm": 0.0, **{k: 0.0 for k in keys}}
        w = float(r.get("episodes") or 0.0)
        if w > 0:
            for k in keys:
                if r.get(k) is not None:
                    cur[k] += w * r[k]
            cur["w"] += w
        cur["rm"] += r["reward_mean"]
        cur["n"] += 1
    if cur is not None:
        out.append(cur)
    rows = []
    for c in out:
        row = {"agent_steps_end": (c["b"] + 1) * bucket, "episodes": c["w"], "reward_mean": c["rm"] / max(c["n"], 1)}
        row.update({k: (c[k] / c["w"] if c["w"] > 0 else None) for k in keys})
        rows.append(row)
    return rows


def report(runs: dict, bucket: int = 500_000) -> dict:
    """{name: curve.json path} -> {name: smoothed rows}."""
    return {name: smoothed(json.loads(Path(p).read_text()), bucket) for name, p in runs.items()}


if __name__ == "__main__":
    main()
