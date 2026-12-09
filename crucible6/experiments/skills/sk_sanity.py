"""WS-SK development sanity runs (DEVELOPMENT; docs/SKILLS.md section 9): Option-PPO vs recurrent PPO at equal real
transitions on Family A (A-mixed) and one Family C rung (C-fuel), through benchmarks.runner.FusedRunner with frozen
evaluation on held-out worlds at the log-spaced checkpoints. Every number is development data.

    python experiments/skills/sk_sanity.py pools --family A-mixed
    python experiments/skills/sk_sanity.py train --arm option_ppo --family C-fuel --seed 0 --budget 2000000
    python experiments/skills/sk_sanity.py queue option_ppo:C-fuel:0 ppo:C-fuel:0 ...   (skips completed runs)
    python experiments/skills/sk_sanity.py status

Settings shared by both arms (as WS-EXP's Phase 2 pilot): v1 profile (12 x 12, 2 agents, view 7, 22 actions,
horizon 256), declared signal `intake`, 32 world slots x 2 agents = 64 actors, benchmarks.runner.L1_PPO
hyperparameters (Option-PPO: the same values plus its option fields, OptionHParams.from_ppo), env / rollout keys by
seed. Pools: development seeds (public) of gen.disc; train = split "train" (128 worlds), heldout = "test-same" (32),
skill sets D = "val" (24), N = "test-novel" (24); V (skill confirmation) = heldout. Mechanism records are written
only to the evaluator directory (mode 0700) and never reach a learner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("SK_ROOT", "/workspace/crucible6-runs/sk"))
EXPERIMENT_ID = "c6-sk-dev-sanity-1"
MODE = "intake"
N_SLOTS = 32
POOLS = {"train": ("train", 128), "heldout": ("test-same", 32), "D": ("val", 24), "N": ("test-novel", 24)}
FAMILIES = ("A-mixed", "C-fuel")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a) -> None:
    print(f"[{utc()}]", *a, flush=True)


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def pool_key(family: str, name: str) -> str:
    return f"{family}-{name}"


# ------------------------------------------------------------------------------------------------ pools
def cmd_pools(a) -> dict:
    from crucible6.env.pool import WorldPool, assert_disjoint
    from crucible6.gen import disc
    fam = a.family
    pd, ev = ROOT / "pools", private_dir(ROOT / "evaluator")
    built = {}
    for name, (split, n) in POOLS.items():
        key = pool_key(fam, name)
        cfg = disc.family_config(fam)
        pool = WorldPool._load(cfg, pd, key)
        rp = ev / f"records-{key}.json"
        if pool is None or not rp.exists():
            t0 = time.time()
            pool, recs = disc.build_pool(fam, n, split, workers=a.workers)
            pool._save(pd, key)
            disc.save_records(rp, recs)
            os.chmod(rp, 0o600)
            log(f"pool {key}: {n} worlds ({split}) in {time.time() - t0:.0f}s")
        built[name] = pool
    assert_disjoint(*built.values())
    man_p = pd / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"schema": "crucible6/sk-pools/v1", "pools": {}}
    for name, pool in built.items():
        key = pool_key(fam, name)
        ws = ws_of(pool, key, fam, POOLS[name][0])
        man["pools"][key] = {"family": fam, "split": POOLS[name][0], "n_worlds": len(pool),
                             "seeds_requested": [int(s) for s in pool.seeds], "content_sha256": ws.content_sha256(),
                             "records_sha256": sha256_file(ev / f"records-{key}.json")}
    man["updated_utc"] = utc()
    atomic_json(man_p, man)
    return man["pools"]


def ws_of(pool, key: str, family: str, split: str):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{key}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "WS-SK development set", "pool": key, "family": family, "split": split,
                      "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def load_pool(family: str, name: str):
    """(WorldPool, WorldSet, records); refuses content that differs from the manifest."""
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    key = pool_key(family, name)
    man = json.loads((ROOT / "pools" / "manifest.json").read_text())["pools"][key]
    pool = WorldPool._load(disc.family_config(family), ROOT / "pools", key)
    ws = ws_of(pool, key, family, man["split"])
    if ws.content_sha256() != man["content_sha256"]:
        raise RuntimeError(f"pool {key} differs from the manifest")
    rp = ROOT / "evaluator" / f"records-{key}.json"
    if sha256_file(rp) != man["records_sha256"]:
        raise RuntimeError(f"records of {key} differ from the manifest")
    return pool, ws, json.loads(rp.read_text())


# ------------------------------------------------------------------------------------------------ learners
# declared development variants, applied identically to both arms (name -> PPO hyperparameter overrides)
# (option-only keys are ignored by the PPO arm). "nodc": Option-PPO without the deliberation cost, a diagnostic of the
# option collapse seen with the default cost (declared before its run)
VARIANTS = {"": {}, "ent01": {"ent_coef": 0.01}, "nodc": {"deliberation_cost": 0.0}}


def ppo_hp(variant: str = ""):
    import dataclasses

    from crucible6.benchmarks.runner import L1_PPO
    from crucible6.learn.ppo_rnn import PPOHParams
    keys = {f.name for f in dataclasses.fields(PPOHParams)}
    return PPOHParams(**{**L1_PPO, **{k: v for k, v in VARIANTS[variant].items() if k in keys}})


def option_hp(variant: str = ""):
    from crucible6.learners.hierarchical_adapter import OptionHParams
    return OptionHParams.from_ppo(ppo_hp(variant), **{k: v for k, v in VARIANTS[variant].items()
                                                      if k in ("deliberation_cost", "opt_ent_scale", "term_bias_init",
                                                               "n_options")})


def split_arm(arm: str) -> tuple:
    """'option_ppo+ent01' -> ('option_ppo', 'ent01')."""
    base, _, var = arm.partition("+")
    if var not in VARIANTS:
        raise KeyError(f"unknown variant {var!r}")
    return base, var


def make_learner(arm: str, cfg, seed: int):
    arm, var = split_arm(arm)
    from crucible6.learners.baselines import FrozenLearner
    from crucible6.learners.hierarchical_adapter import FrozenOptionLearner, OptionPPO
    from crucible6.learners.ppo_adapter import RecurrentPPO
    if arm == "ppo":
        return RecurrentPPO(cfg, seed, hp=ppo_hp(var))
    if arm == "option_ppo":
        return OptionPPO(cfg, seed, hp=option_hp(var))
    if arm == "frozen":
        return FrozenLearner(cfg, seed, hp=ppo_hp(var))
    if arm == "option_ppo_frozen":
        return FrozenOptionLearner(cfg, seed, hp=option_hp(var))
    raise KeyError(arm)


def run_dir(arm: str, family: str, seed: int) -> Path:
    base, var = split_arm(arm)
    return ROOT / "runs" / f"{base}{'_' + var if var else ''}-{family}-s{seed}"


# ------------------------------------------------------------------------------------------------ train
def cmd_train(a) -> dict:
    import jax
    from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, RunConfig
    from crucible6.benchmarks.step_accounting import LOG_BUDGETS
    from crucible6.env.vecenv import VecEnv
    arm, fam, seed, budget = a.arm, a.family, int(a.seed), int(float(a.budget))
    d = run_dir(arm, fam, seed)
    st_p = d / "state.json"
    if st_p.exists() and json.loads(st_p.read_text()).get("status") == "completed":
        log(f"{d.name}: completed already")
        return json.loads(st_p.read_text())
    if d.exists():                                    # an unfinished run (short runs restart from scratch)
        old = sorted((d / "checkpoints").glob("*")) if (d / "checkpoints").exists() else []
        note = {"restarted_utc": utc(), "deleted": [{"path": str(f), "sha256": sha256_file(f)} for f in old
                                                     if f.is_file()]}
        shutil.rmtree(d)
        d.mkdir(parents=True)
        atomic_json(d / "restart_note.json", note)
    d.mkdir(parents=True, exist_ok=True)
    pool, ws, _ = load_pool(fam, "train")
    hpool, hws, _ = load_pool(fam, "heldout")
    cfg = pool.cfg
    L = make_learner(arm, cfg, seed)
    fe = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle").functional()
    fe_eval = VecEnv(cfg, "jax", n_worlds=len(hpool), mode=MODE, pool=hpool, horizon=cfg.horizon,
                     order="sequential").functional()
    ev = FrozenEvaluator(fe_eval, lambda: make_learner(arm, cfg, seed), n_episodes=2, eval_set_id=hws.provenance["set_id"],
                         path="fused")
    wd = {"family": fam, "split": "train", "n_worlds": len(ws), "pool_sha256": ws.content_sha256(),
          "seeds": f"gen.disc.dev_seeds('{fam}', {len(ws)}, 'train') (development, public)", "order": "shuffle",
          "world_slots": N_SLOTS, "agents_per_world": cfg.n_agents, "signal": MODE, "horizon": cfg.horizon}
    rc = RunConfig(run_id=d.name, out_dir=d, max_transitions=budget, budgets=LOG_BUDGETS, chunk=1, rollout_steps=64,
                   keep_checkpoints=True, world_id=f"sk/{fam}/train/{ws.content_sha256()[:12]}",
                   world_distribution=wd, signal_mode=MODE, horizon=cfg.horizon, development=True,
                   experiment_id=EXPERIMENT_ID, env_key=1000 + seed, rollout_key=2000 + seed, progress_every_s=120.0,
                   extra={"arm": arm, "family": fam, "phase": "development", "condition": f"{arm}/{fam}",
                          "hyperparameter_variant": split_arm(arm)[1] or "L1_PPO",
                          "heldout_set": hws.provenance["set_id"], "protocol": "docs/SKILLS.md section 9"})
    atomic_json(st_p, {"status": "running", "started_utc": utc(), "arm": arm, "family": fam, "seed": seed,
                       "budget": budget, "resume_command": resume_command(arm, fam, seed, budget)})
    log(f"{d.name}: start (budget {budget:,}; devices {jax.devices()})")
    res = FusedRunner(L, fe, rc, evaluator=ev).run()
    ck = sorted(str(p) for p in (d / "checkpoints").glob("*")) if (d / "checkpoints").exists() else []
    out = {"status": "completed", "finished_utc": utc(), "arm": arm, "family": fam, "seed": seed, "budget": budget,
           "termination_reason": res.get("termination_reason"),
           "transitions": res["experience"]["run"]["agent_environment_transitions"],
           "cpu_seconds": res["compute"]["cpu_seconds"], "wall_seconds": res["compute"]["wall_clock_seconds"],
           "checkpoints": ck, "evaluations": [{"at": e.get("at_agent_environment_transitions"),
                                              "metrics": e.get("metrics")} for e in res.get("evaluations", [])],
           "resume_command": resume_command(arm, fam, seed, budget)}
    atomic_json(st_p, out)
    log(f"{d.name}: {out['termination_reason']} at {out['transitions']:,} transitions, {out['wall_seconds']:.0f}s wall")
    return out


def resume_command(arm, fam, seed, budget) -> str:
    return (f"cd /workspace/agentrs-wt-c6-sk/crucible6 && PYTHONPATH=src CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "
            f"taskset -c 32-35,88-91 /workspace/venvs/crucible/bin/python experiments/skills/sk_sanity.py train "
            f"--arm {arm} --family {fam} --seed {seed} --budget {budget}")


def cmd_queue(a) -> None:
    for job in a.jobs:
        arm, fam, seed = job.split(":")
        ns = argparse.Namespace(arm=arm, family=fam, seed=int(seed), budget=a.budget)
        try:
            cmd_train(ns)
        except Exception as e:  # noqa: BLE001
            log(f"{job}: FAILED {type(e).__name__}: {e}")
            d = run_dir(arm, fam, int(seed))
            if d.exists():
                atomic_json(d / "state.json", {"status": "failed", "error": f"{type(e).__name__}: {e}", "utc": utc()})


def cmd_status(a) -> None:
    for d in sorted((ROOT / "runs").glob("*")):
        p = d / "state.json"
        if p.exists():
            s = json.loads(p.read_text())
            print(d.name, s.get("status"), s.get("transitions"), s.get("wall_seconds"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, help="ppo | option_ppo, optionally +<variant> (VARIANTS)")
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", default="2e6")
    p = sub.add_parser("queue")
    p.add_argument("jobs", nargs="+")
    p.add_argument("--budget", default="2e6")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    {"pools": cmd_pools, "train": cmd_train, "queue": cmd_queue, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
