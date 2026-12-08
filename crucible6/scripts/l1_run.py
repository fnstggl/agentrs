#!/usr/bin/env python
"""L1 experiment runner: train PPO-RNN seeds on the training pool, evaluate trained / frozen / random (+ the Track D
WAIT-only diagnostic) on the sealed evaluation pool, write raw metrics with checksums.

    python crucible6/scripts/l1_run.py --seeds 0 1 2 3 4 [--agent-steps N] [--out DIR] [--pilot]

Run with CUDA_VISIBLE_DEVICES="" taskset -c <16 cores in 24-111> and XLA_FLAGS intra_op_parallelism_threads=16.
Output directory (default /workspace/crucible6-runs/l1/<run_id>/):
  manifest.json            experiment id, commit, dirty flag, config, hyperparameters, seeds (eval as commitment),
                           budget, versions, hardware, wall times, steps
  pools/train_pool.json    training pool seeds used and admission rejections
  pools/eval_pool.json     sealed evaluation pool (stays in the run directory, never in the repository)
  seed<s>/curve.json       per-update training metrics (losses, episode statistics, action histogram, wall time)
  seed<s>/learner.msgpack  final learner state (L.save)
  control_curves.json      random / frozen statistics on the training pool over the same rollout schedule
  eval/<policy>_seed<s>.npz  per evaluation episode k, world w, agent a: every ep_* statistic [K, W, A] + action hist
  summary.json             per-policy means (pilot read-out); l1_analyze.py computes the registered statistics
  SHA256SUMS               sha256 of every file above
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

import l1_common as C

_ND = int(sys.argv[sys.argv.index("--devices") + 1]) if "--devices" in sys.argv else 1
if _ND > 1:                                  # XLA host devices must be configured before jax initialises a backend
    os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={_ND} " +
                               os.environ.get("XLA_FLAGS", "")).strip()

import jax  # noqa: E402

if _ND > 1:
    try:
        jax.config.update("jax_num_cpu_devices", _ND)
    except Exception:                        # older jax: the XLA flag above is the mechanism
        pass
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from crucible6.env import VecEnv  # noqa: E402
from crucible6.env.pool import WorldPool, assert_disjoint  # noqa: E402
from crucible6.learn import (CountHParams, Frozen, PPOCount, PPOHParams, PPORND, PPORNN, RandomPolicy,  # noqa: E402
                             RNDHParams)
from crucible6.learn.base import LearnerBase  # noqa: E402
from crucible6.learn.train import FusedTrainer, make_evaluator, rollout_metrics  # noqa: E402
from flax import serialization as flax_serialization  # noqa: E402


class WaitOnly(LearnerBase):
    """Track D diagnostic (scripted, never evidence of learning): every agent always WAITs."""
    name = "wait_only"
    trains = False

    def init(self):
        return {"hidden": self.initial_hidden(self.n_actors)}

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), jnp.float32)

    def policy_params(self, ls):
        return {}

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        return hidden, jnp.zeros((n,), jnp.int32), jnp.zeros((n,), jnp.float32), jnp.zeros((n,), jnp.float32)

    def policy_value(self, params, hidden, obs, first):
        return jnp.zeros((obs["grid"].shape[0],), jnp.float32)

    def declared_priors(self):
        return {"track": "D", "learner": self.name, "note": "scripted diagnostic"}


def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def versions():
    import flax
    import optax
    return {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
            "optax": optax.__version__, "numpy": np.__version__}


def hardware():
    model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu_model": model, "affinity": sorted(os.sched_getaffinity(0)), "n_cpus_visible": os.cpu_count(),
            "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "jax_devices": [str(d) for d in jax.devices()],
            "host": platform.node()}


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def checksums(out: Path):
    lines = []
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def evaluate_policy(evaluator, params, n_episodes: int, key_base: int):
    outs = []
    for k in range(n_episodes):
        o = evaluator(params, jax.random.PRNGKey(0), jax.random.PRNGKey(key_base * 1000 + k))
        outs.append(jax.device_get(o))
    return {name: np.stack([np.asarray(o[name]) for o in outs]) for name in outs[0]}


def summarize(ev: dict) -> dict:
    s = {k: float(np.mean(v)) for k, v in ev.items() if k.startswith("ep_")}
    s["recorded_frac"] = float(np.mean(ev["recorded"]))
    h = ev["action_hist"].sum(0)
    s["action_frac"] = (h / max(h.sum(), 1)).round(4).tolist()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.LEARNER_SEEDS))
    ap.add_argument("--agent-steps", type=int, default=C.BUDGET_AGENT_STEPS)
    ap.add_argument("--n-worlds", type=int, default=C.N_WORLDS_PARALLEL)
    ap.add_argument("--n-train-worlds", type=int, default=C.N_TRAIN_WORLDS)
    ap.add_argument("--n-eval-worlds", type=int, default=C.N_EVAL_WORLDS)
    ap.add_argument("--eval-episodes", type=int, default=C.EVAL_EPISODES)
    ap.add_argument("--chunk", type=int, default=10, help="updates per jitted call (logging granularity)")
    ap.add_argument("--workers", type=int, default=8, help="world-generation processes")
    ap.add_argument("--pool-cache", default="/workspace/crucible6-runs/pools")
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--pilot", action="store_true", help="label the run as a pilot (not the registered experiment)")
    ap.add_argument("--control-rollouts", type=int, default=8)
    ap.add_argument("--devices", type=int, default=1, help="XLA host devices for data-parallel training (pmap)")
    ap.add_argument("--allow-public-salt", action="store_true")
    ap.add_argument("--hp", nargs="*", default=[], help="PPO hyperparameter overrides key=value (pilots only)")
    ap.add_argument("--learner", choices=("ppo_rnn", "ppo_rnd", "ppo_count"), default="ppo_rnn")
    ap.add_argument("--rnd", nargs="*", default=[], help="RND hyperparameter overrides key=value (pilots only)")
    ap.add_argument("--mode", choices=("viability", "intake"), default=None,
                    help="declared environment signal mode (default: l1_common.MODE = viability)")
    ap.add_argument("--ckpt-every", type=int, default=5, help="checkpoint every N chunks (resumable, R-K-4)")
    ap.add_argument("--level", type=int, choices=(0, 1, 2, 3), default=None,
                    help="learnability-ladder level (crucible6.env.ladder): its config, training pool and pilot "
                         "validation pool; pilots or --train-only only")
    ap.add_argument("--level-train-worlds", type=int, default=256, help="training-pool size of a ladder level")
    ap.add_argument("--experiment-id", default=None,
                    help="registered experiment id written to the manifest (registered --train-only runs)")
    ap.add_argument("--shuffle-feedback", action="store_true",
                    help="L4 SHUF control (D6-71 (c)): permute each rollout batch's rewards across agents and time "
                         "(valid entries only) before the update")
    ap.add_argument("--train-only", action="store_true",
                    help="train and save checkpoints only: no evaluation pool, no salt (evaluator-only sealing, L1-A2)")
    ap.add_argument("--experiment", choices=("L1-A", "L1-B"), default=None,
                    help="sealed seed set / id (default: L1-A for ppo_rnn, L1-B for ppo_rnd)")
    a = ap.parse_args()

    commit = sh(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"])
    dirty = sh(["git", "-C", str(C.ROOT), "status", "--porcelain", "--", "src", "scripts"]) != ""
    code_trees = {t: sh(["git", "-C", str(C.ROOT), "rev-parse", f"HEAD:crucible6/{t}"]) for t in ("src", "scripts")}
    run_id = a.run_id or f"{'pilot-' if a.pilot else ''}{time.strftime('%Y%m%d-%H%M%S')}-{commit[:9]}"
    out = Path(a.out or f"/workspace/crucible6-runs/l1/{run_id}")
    out.mkdir(parents=True, exist_ok=True)
    if a.level is not None and not (a.pilot or a.train_only):
        raise SystemExit("--level runs are pilots (validation set) or --train-only")
    from crucible6.env import ladder
    cfg = C.CFG if a.level is None else ladder.level_cfg(a.level)
    MODE = a.mode or C.MODE
    hp_base = dict(C.PPO)
    if a.hp and not a.pilot:
        raise SystemExit("--hp overrides are for pilots; a registered run uses l1_common.PPO")
    for kv in a.hp:
        k, v = kv.split("=", 1)
        if k not in hp_base:
            raise SystemExit(f"unknown hyperparameter {k}")
        hp_base[k] = type(hp_base[k])(v) if not isinstance(hp_base[k], bool) else v.lower() in ("1", "true", "yes")
    steps_per_update = hp_base["n_steps"] * a.n_worlds * cfg.n_agents
    n_updates = max(1, -(-a.agent_steps // steps_per_update))
    n_updates = -(-n_updates // a.chunk) * a.chunk
    hp = PPOHParams(**hp_base, anneal_updates=n_updates)
    rnd_base = dict(C.RND)
    if a.rnd and not a.pilot:
        raise SystemExit("--rnd overrides are for pilots; a registered run uses l1_common.RND")
    for kv in a.rnd:
        k, v = kv.split("=", 1)
        if k not in rnd_base:
            raise SystemExit(f"unknown RND hyperparameter {k}")
        rnd_base[k] = type(rnd_base[k])(v)
    rnd_hp = RNDHParams(**rnd_base)
    exp_key = a.experiment or ("L1-B" if a.learner == "ppo_rnd" else "L1-A")
    exp_id = C.EXPERIMENT_ID_B if exp_key == "L1-B" else C.EXPERIMENT_ID

    def make_learner(s):
        if a.learner == "ppo_rnd":
            return PPORND(cfg, s, hp=hp, rnd=rnd_hp)
        if a.learner == "ppo_count":
            return PPOCount(cfg, s, hp=hp, count=CountHParams(**C.COUNT))
        return PPORNN(cfg, s, hp=hp)
    if a.experiment_id and a.experiment_id.startswith("L4-T"):
        import l4_protocol
        if Path(l4_protocol.SEALED_DIR).exists():
            raise SystemExit(f"refusing to train: the L4 sealed directory {l4_protocol.SEALED_DIR} exists")
    if a.train_only and not C.salt_is_public():
        raise SystemExit(f"--train-only runs must not hold the evaluation salt (unset ${C.EVAL_SALT_ENV})")
    if not a.pilot and not a.train_only and C.salt_is_public() and not a.allow_public_salt:
        raise SystemExit(f"registered runs need the orchestrator's private salt in ${C.EVAL_SALT_ENV} "
                         "(or --allow-public-salt, recorded in the manifest)")
    tr_seeds = C.train_seeds(a.n_train_worlds)
    ev_seeds = [] if a.train_only else C.eval_seeds(a.n_eval_worlds, pilot=a.pilot, experiment=exp_id)
    manifest = {
        "experiment": a.experiment_id or exp_id, "signal_mode": MODE, "learner": a.learner, "rnd": rnd_hp.to_dict() if a.learner == "ppo_rnd" else None,
        "count": C.COUNT if a.learner == "ppo_count" else None,
        "pilot": bool(a.pilot), "run_id": run_id, "commit": commit, "shuffle_feedback": bool(a.shuffle_feedback),
        "worktree_dirty": dirty, "code_trees": code_trees, "argv": sys.argv, "config": json.loads(cfg.to_json()), "mode": MODE,
        "horizon": C.HORIZON, "ppo": hp.to_dict(), "hp_overrides": a.hp, "learner_seeds": a.seeds, "n_worlds_parallel": a.n_worlds,
        "budget": {"agent_steps_requested": a.agent_steps, "n_updates": n_updates, "steps_per_update": steps_per_update,
                   "agent_steps_per_seed": n_updates * steps_per_update},
        "train_world_seeds": {"first": tr_seeds[0], "count": len(tr_seeds)},
        "eval_world_seeds": ({"set": "none: evaluated by the evaluator role from the saved checkpoints"}
                             if a.train_only else
                             {"count": len(ev_seeds), "sha256_commitment": C.seed_commitment(ev_seeds),
                              "set": "pilot validation (not the sealed set)" if a.pilot else "sealed",
                              "salt_public": True if a.pilot else C.salt_is_public()}),
        "eval_episodes": a.eval_episodes, "devices": a.devices, "versions": versions(), "hardware": hardware(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": {},
    }
    if (out / "manifest.json").exists():                     # a restart: keep the run's history
        prev = json.loads((out / "manifest.json").read_text())
        for k in ("started", "wall_s", "train_agent_steps_per_s", "resumes", "run_id", "init_params_sha256",
                  "checkpoint_sha256"):
            if k in prev:
                manifest[k] = prev[k]
        manifest.setdefault("resumes", []).append({"process_restart_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                   "commit": commit})
    write_json(out / "manifest.json", manifest)
    log(f"run {run_id} -> {out}; {n_updates} updates x {steps_per_update} agent-steps per seed")

    # ---------------------------------------------------------------- pools
    t0 = time.time()
    if a.level is not None:
        import ladder_pools
        train_pool, lv_val = ladder_pools.pools(a.level, n_train=a.level_train_worlds, workers=a.workers, log=log,
                                                validation=not a.train_only, cache_dir=a.pool_cache)
        tr_seeds = train_pool.seeds
        if not a.train_only:
            ev_seeds = lv_val.seeds
            manifest["eval_world_seeds"] = {"count": len(ev_seeds), "sha256_commitment": C.seed_commitment(ev_seeds),
                                            "set": f"ladder level {a.level} pilot validation (not sealed)",
                                            "salt_public": True}
        manifest["ladder"] = {"level": a.level, **ladder.describe()}
        manifest["experiment"] = a.experiment_id or f"ladder-L{a.level}-{a.learner} (pilot)"
        manifest["train_world_seeds"] = {"first": tr_seeds[0], "count": len(tr_seeds)}
        manifest["config"] = json.loads(cfg.to_json())
        write_json(out / "manifest.json", manifest)
    else:
        train_pool = WorldPool.build(cfg, tr_seeds, workers=a.workers, cache_dir=a.pool_cache, log=log)
    write_json(out / "pools" / "train_pool.json", train_pool.manifest())
    from crucible6.evalx import l1a2_sealed as _S
    manifest["train_pool_content_sha256"] = _S.sha256_bytes(_S.pool_bytes(train_pool))      # D6-71 (f)
    if a.level is not None and not a.train_only:
        eval_pool = lv_val
        write_json(out / "pools" / "eval_pool.json", eval_pool.manifest())
    elif not a.train_only:
        # sealed (non-pilot) pools are never cached on disk and their seeds never written (review R-L1-3)
        eval_pool = WorldPool.build(cfg, ev_seeds, workers=a.workers, cache_dir=a.pool_cache if a.pilot else None,
                                    log=log)
        assert_disjoint(train_pool, eval_pool)
        if a.pilot:
            write_json(out / "pools" / "eval_pool.json", eval_pool.manifest())
    manifest["wall_s"]["pools"] = time.time() - t0
    n_eval = 0 if a.train_only else len(eval_pool)          # train-only runs hold no evaluation pool (R-L1-3)
    log(f"pools ready ({len(train_pool)} train, {n_eval} eval) in {time.time() - t0:.0f}s")

    if a.n_worlds % a.devices:
        raise SystemExit("--n-worlds must be divisible by --devices")
    # with d devices each device runs n_worlds / d world slots (same total experience per update)
    E_train = VecEnv(cfg, "jax", n_worlds=a.n_worlds // a.devices, mode=MODE, pool=train_pool, horizon=C.HORIZON,
                     order="shuffle")
    fe_tr = E_train.functional()
    if not a.train_only:
        fe_ev = VecEnv(cfg, "jax", n_worlds=len(eval_pool), mode=MODE, pool=eval_pool, horizon=C.HORIZON,
                       order="sequential").functional()

    # ---------------------------------------------------------------- controls on the training schedule (curves)
    t0 = time.time()
    ctrl = {}
    for name, L in (("random", RandomPolicy(cfg, 0)), ("frozen", Frozen(cfg, a.seeds[0], hp=hp))):   # 1 device
        ctrl[name] = rollout_metrics(fe_tr, L, L.init(), a.control_rollouts, hp.n_steps, jax.random.PRNGKey(7),
                                     jax.random.PRNGKey(8))
    write_json(out / "control_curves.json", ctrl)
    manifest["wall_s"]["control_curves"] = time.time() - t0

    # ---------------------------------------------------------------- training
    for s in a.seeds:
        t0 = time.time()
        if (out / f"seed{s}" / "learner.msgpack").exists():
            log(f"seed {s}: already trained (resume), skipping")
            continue
        L = make_learner(s)
        trainer = FusedTrainer(fe_tr, L, chunk=a.chunk, n_devices=a.devices, shuffle_feedback=a.shuffle_feedback)
        ls0 = L.init()
        init_b = flax_serialization.to_bytes(jax.device_get(ls0["params"]))          # D6-71 (f): the init's hash
        (out / f"seed{s}").mkdir(parents=True, exist_ok=True)
        tmp = out / f"seed{s}" / "init_params.msgpack.tmp"
        tmp.write_bytes(init_b)
        os.replace(tmp, out / f"seed{s}" / "init_params.msgpack")
        init_sha = hashlib.sha256(init_b).hexdigest()
        prev_sha = manifest.get("init_params_sha256", {}).get(str(s))
        if prev_sha is not None and prev_sha != init_sha:            # a restart must regenerate the same init
            raise SystemExit(f"seed {s}: initial parameters differ from the ones recorded at the run's start")
        manifest.setdefault("init_params_sha256", {})[str(s)] = init_sha
        write_json(out / "manifest.json", manifest)

        def lg(row, s=s):
            f = {k: (row.get(k) if row.get(k) is not None else float("nan"))
                 for k in ("ep_return", "ep_energy_in", "ep_len", "ep_react_ok")}
            ri = f" r_int_raw {row['reward_int_raw']:.4f}" if "reward_int_raw" in row else ""
            log(f"seed {s} update {row['update']} steps {row['agent_steps']:.3g} ret {f['ep_return']:.2f} "
                f"energy_in {f['ep_energy_in']:.1f} len {f['ep_len']:.1f} react {f['ep_react_ok']:.2f} "
                f"ent {row['entropy']:.3f}{ri} wall {row['wall_s']:.0f}s")

        def lg2(row, s=s):
            if "resumed_from_update" in row:
                log(f"seed {s}: resumed from checkpoint at update {row['resumed_from_update']}")
                manifest.setdefault("resumes", []).append({"seed": s, "update": row["resumed_from_update"],
                                                           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            else:
                lg(row)

        ls, _, curve = trainer.run(ls0, n_updates, jax.random.PRNGKey(10_000 + s), jax.random.PRNGKey(20_000 + s),
                                   log=lg2, ckpt_dir=out / f"seed{s}" / "ckpt", ckpt_every=a.ckpt_every,
                                   meta={"seed": s, "run_id": run_id})
        d = out / f"seed{s}"
        write_json(d / "curve.json", curve)
        blob = L.save(ls)
        tmp = d / "learner.msgpack.tmp"                                  # atomic: a restart skips seeds that have one
        tmp.write_bytes(blob)
        os.replace(tmp, d / "learner.msgpack")
        manifest.setdefault("checkpoint_sha256", {})[str(s)] = hashlib.sha256(blob).hexdigest()
        train_wall = curve[-1]["wall_s"] if curve else time.time() - t0     # includes time before any resume
        manifest["wall_s"][f"train_seed{s}"] = train_wall
        manifest.setdefault("train_agent_steps_per_s", {})[str(s)] = n_updates * steps_per_update / max(train_wall, 1e-9)
        write_json(out / "manifest.json", manifest)

    # ---------------------------------------------------------------- sealed evaluation
    if a.train_only:
        manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(out / "manifest.json", manifest)
        checksums(out)
        log(f"done (train only): {out}")
        return
    t0 = time.time()
    ev_dir = out / "eval"
    ev_dir.mkdir(exist_ok=True)
    summary = {}
    ppo_eval = make_evaluator(fe_ev, make_learner(a.seeds[0]), C.HORIZON)        # same network for every seed
    frz_eval = make_evaluator(fe_ev, Frozen(cfg, a.seeds[0], hp=hp), C.HORIZON)
    rnd_eval = make_evaluator(fe_ev, RandomPolicy(cfg, 0), C.HORIZON)
    key_of = {"trained": 1, "frozen": 2, "random": 3}
    for s in a.seeds:
        L = make_learner(s)
        trained_ls = L.load((out / f"seed{s}" / "learner.msgpack").read_bytes())
        F = Frozen(cfg, s, hp=hp)
        R = RandomPolicy(cfg, s)
        for name, params, ev_fn in (("trained", trained_ls["params"], ppo_eval),
                                    ("frozen", F.init()["params"], frz_eval),
                                    ("random", R.policy_params(R.init()), rnd_eval)):
            res = evaluate_policy(ev_fn, params, a.eval_episodes, key_base=key_of[name] * 1000 + s)
            np.savez_compressed(ev_dir / f"{name}_seed{s}.npz", **res)
            summary[f"{name}_seed{s}"] = summarize(res)
            log(f"eval {name} seed {s}: " + json.dumps({k: round(v, 2) for k, v in summary[f'{name}_seed{s}'].items()
                                                        if k.startswith('ep_')}))
    W = WaitOnly(cfg, 0)
    res = evaluate_policy(make_evaluator(fe_ev, W, C.HORIZON), {}, 1, key_base=0)
    np.savez_compressed(ev_dir / "wait_only.npz", **res)
    summary["wait_only"] = summarize(res)
    manifest["wall_s"]["eval"] = time.time() - t0
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", manifest)
    checksums(out)
    log(f"done: {out}")


if __name__ == "__main__":
    main()
