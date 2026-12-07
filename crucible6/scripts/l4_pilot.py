"""L4 development pilot (DEVELOPMENT DATA ONLY, never evidence; EL_L4_proposal.md section 6, gate frozen at 1a1cfc7ce).

Sub-commands:
  pools     build / load the target pools (training 1,024 + pilot validation 64 for --level; validation only for
            --val-levels)
  finetune  one arm (ptft | scratch | permft) for one development source seed on the target level, B_t agent-steps
            of `intake` (fresh Adam, lr annealed over B_t, l1_common.PPO), evaluated at 0, B_t/2 and B_t on the
            target's pilot validation pool
  zeroshot  PT, PERM and frozen for each seed, plus random and WAIT-only, on the pilot validation pools of the given
            levels

Arms (the target side is identical: hyperparameters, budget, pool, evaluation):
  ptft     the L1-C learner's final parameters
  scratch  the same learner's own random initialisation (PPORNN seed s); asserted equal to L1-C's initial params
  permft   the L1-C final parameters with every tensor's entries permuted (np.random.default_rng(70_000 + 100 * seed
           + leaf index)): identical per-tensor weight statistics, learned structure destroyed

Per-world means (over the 4 agents and 2 policy-sampling episodes; first episodes) are stored, so that paired
world-level bootstraps can be computed afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

L1C = "/workspace/crucible6-runs/l1c/run-A"
EVAL_EPISODES = 2


class WaitPolicy:
    """WAIT-only through the learner evaluator path."""

    def initial_hidden(self, n):
        import jax.numpy as jnp
        return jnp.zeros((n, 1), jnp.float32)

    def policy_params(self, ls=None):
        return None

    def policy_step(self, params, hidden, obs, first, key):
        import jax.numpy as jnp
        n = obs["vec"].shape[0]
        z = jnp.zeros((n,), jnp.float32)
        return hidden, jnp.zeros((n,), jnp.int32), z, z


def val_pool(level, n_val=64, log=print):
    import l1_common as C
    from crucible6.env import ladder
    from crucible6.env.pool import WorldPool
    cfg = ladder.level_cfg(level)
    if level == 3:
        return cfg, WorldPool.build(cfg, C.eval_seeds(pilot=True), workers=4, cache_dir="/workspace/crucible6-runs/pools",
                                    log=log)
    return cfg, WorldPool.build_selected(cfg, ladder.validation_seeds(level, 20 * n_val), n_val, level, 4,
                                         "/workspace/crucible6-runs/pools", log)


def source(seed):
    from crucible6.env import ladder
    from crucible6.learn import PPOHParams, PPORNN
    man = json.loads((Path(L1C) / "manifest.json").read_text())
    L1 = PPORNN(ladder.level_cfg(0), seed, hp=PPOHParams(**man["ppo"]))
    blob = (Path(L1C) / f"seed{seed}" / "learner.msgpack").read_bytes()
    return L1, L1.load(blob), hashlib.sha256(blob).hexdigest()


def permuted(params, seed):
    import jax
    leaves, tdef = jax.tree_util.tree_flatten(jax.device_get(params))
    out = []
    for i, x in enumerate(leaves):
        a = np.asarray(x)
        rng = np.random.default_rng(70_000 + 100 * seed + i)
        out.append(a.ravel()[rng.permutation(a.size)].reshape(a.shape))
    return jax.tree_util.tree_unflatten(tdef, out)


def evaluate(fe, learner, params, tag, extra=None):
    import jax
    from crucible6.learn.train import make_evaluator
    ev = make_evaluator(fe, learner)
    rows = [jax.device_get(ev(params, jax.random.PRNGKey(0), jax.random.PRNGKey(5000 + e))) for e in range(EVAL_EPISODES)]
    chem = np.stack([np.asarray(r["ep_chem_net"]) for r in rows])        # [E, B, A]
    ln = np.stack([np.asarray(r["ep_len"]) for r in rows])
    rec = np.stack([np.asarray(r["recorded"]) for r in rows])
    hist = np.sum([np.asarray(r["action_hist"]) for r in rows], axis=0)
    out = {"tag": tag, **(extra or {}), "net_chem": float(chem.mean()), "ep_len": float(ln.mean()),
           "recorded_frac": float(rec.mean()), "positive_frac": float((chem > 0).mean()),
           "world_net_chem": chem.mean(axis=(0, 2)).round(4).tolist(), "world_ep_len": ln.mean(axis=(0, 2)).round(3).tolist(),
           "action_frac": (hist / max(hist.sum(), 1)).round(4).tolist()}
    return out


def _sums(out: Path):
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir())
             if p.is_file() and p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pools", "finetune", "zeroshot"))
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--val-levels", default="1,2,3")
    ap.add_argument("--arm", choices=("ptft", "scratch", "permft"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,2")
    ap.add_argument("--agent-steps", type=int, default=5_000_000)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "pilot.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    import jax
    import l1_common as C
    import ladder_pools
    from crucible6.env import VecEnv, ladder
    from crucible6.learn import PPOHParams, PPORNN, RandomPolicy
    from crucible6.learn.train import FusedTrainer
    meta = {"label": "DEVELOPMENT DATA ONLY (L4 pilot), not evidence", "cmd": a.cmd, "argv": sys.argv,
            "gate_commit": "1a1cfc7ce", "affinity": sorted(os.sched_getaffinity(0)),
            "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    if a.cmd == "pools":
        tr, va = ladder_pools.pools(a.level, n_train=1024, n_val=64, workers=8, log=log)
        for L in [int(x) for x in a.val_levels.split(",") if x]:
            val_pool(L, log=log)
        log(f"pools ready: level {a.level} train {len(tr)} val {len(va)}")
    elif a.cmd == "zeroshot":
        res = []
        for L in [int(x) for x in a.val_levels.split(",") if x]:
            cfg, va = val_pool(L, log=log)
            fe = VecEnv(cfg, "jax", n_worlds=len(va), mode="intake", pool=va, horizon=cfg.horizon,
                        order="sequential").functional()
            for s in [int(x) for x in a.seeds.split(",")]:
                Ls, ls1, sha = source(s)
                T = PPORNN(cfg, s, hp=PPOHParams(**dict(C.PPO), anneal_updates=1))
                init = T.init()["params"]
                for arm, p in (("PT", ls1["params"]), ("PERM", permuted(ls1["params"], s)), ("frozen", init)):
                    r = evaluate(fe, T, p, f"zero-shot {arm} s{s} level {L}", {"arm": arm, "seed": s, "level": L,
                                                                                "source_sha256": sha})
                    res.append(r)
                    log(json.dumps({k: v for k, v in r.items() if not k.startswith(("world_", "action"))}))
            for arm, pol in (("random", RandomPolicy(cfg, 0)), ("WAIT", WaitPolicy())):
                p = pol.policy_params(pol.init()) if arm == "random" else None
                r = evaluate(fe, pol, p, f"zero-shot {arm} level {L}", {"arm": arm, "seed": None, "level": L})
                res.append(r)
                log(json.dumps({k: v for k, v in r.items() if not k.startswith(("world_", "action"))}))
        with open(out / "eval.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in res)
    else:
        cfg = ladder.level_cfg(a.level)
        tr, va = ladder_pools.pools(a.level, n_train=1024, n_val=64, workers=8, log=log)
        D = a.devices
        fe_tr = VecEnv(cfg, "jax", n_worlds=C.N_WORLDS_PARALLEL // D, mode="intake", pool=tr, horizon=cfg.horizon,
                       order="shuffle").functional()
        fe_va = VecEnv(cfg, "jax", n_worlds=len(va), mode="intake", pool=va, horizon=cfg.horizon,
                       order="sequential").functional()
        steps_per_update = C.PPO["n_steps"] * C.N_WORLDS_PARALLEL * cfg.n_agents
        half = -(-a.agent_steps // steps_per_update // 2)
        half = -(-half // a.chunk) * a.chunk
        n_updates = 2 * half
        T = PPORNN(cfg, a.seed, hp=PPOHParams(**dict(C.PPO), anneal_updates=n_updates))
        ls = T.init()
        Ls, ls1, sha = source(a.seed)
        same_init = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
                        zip(jax.tree_util.tree_leaves(Ls.init()["params"]), jax.tree_util.tree_leaves(ls["params"])))
        if not same_init:
            raise SystemExit("SCRATCH must start from the source's own initialisation")
        if a.arm == "ptft":
            ls["params"] = ls1["params"]
        elif a.arm == "permft":
            ls["params"] = permuted(ls1["params"], a.seed)
        meta.update(arm=a.arm, seed=a.seed, level=a.level, source_sha256=sha, updates=n_updates,
                    agent_steps=n_updates * steps_per_update, hp=T.hp.to_dict(), devices=D,
                    train_pool={"n": len(tr), "first_seed": tr.seeds[0]}, val_pool={"n": len(va)})
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        res = [evaluate(fe_va, T, ls["params"], f"{a.arm} s{a.seed} level {a.level} at 0",
                        {"arm": a.arm, "seed": a.seed, "level": a.level, "steps": 0})]
        log(json.dumps({k: v for k, v in res[-1].items() if not k.startswith(("world_", "action"))}))
        trainer = FusedTrainer(fe_tr, T, chunk=a.chunk, n_devices=D)
        carry, curve = None, []
        for b in range(2):
            t0 = time.time()
            ls, carry, c = trainer.run(ls, half, jax.random.PRNGKey(10_000 + a.seed), jax.random.PRNGKey(20_000 + a.seed),
                                       carry=carry)
            curve += [dict(r, block=b) for r in c]
            steps = (b + 1) * half * steps_per_update
            log(f"block {b + 1}/2: {half} updates in {time.time() - t0:.0f}s; train net chem "
                f"{c[-1].get('ep_chem_net', float('nan')):.2f} ent {c[-1].get('entropy', float('nan')):.3f}")
            res.append(evaluate(fe_va, T, ls["params"], f"{a.arm} s{a.seed} level {a.level} at {steps / 1e6:.2f}M",
                                {"arm": a.arm, "seed": a.seed, "level": a.level, "steps": steps}))
            log(json.dumps({k: v for k, v in res[-1].items() if not k.startswith(("world_", "action"))}))
        (out / "curve.json").write_text(json.dumps(curve))
        (out / "learner_target.msgpack").write_bytes(T.save(ls))
        with open(out / "eval.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in res)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str)) if a.cmd != "finetune" else None
    log("done")                                           # the final log line comes BEFORE SHA256SUMS
    logf.close()
    _sums(out)


if __name__ == "__main__":
    main()
