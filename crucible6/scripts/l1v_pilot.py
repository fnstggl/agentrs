"""L1-V development pilot (DEVELOPMENT DATA ONLY, never evidence; EL_L1V_proposal.md section 9).

Question: does an intake-trained learner, continued under a signal that prices frugality as well as intake, come to
outlive WAIT-only (E0 / basal = 300 ticks) on level-0 worlds, or does it collapse to inaction?

* Stage 1 (reused, not retrained): the L1-C intake learner of one learner seed
  (/workspace/crucible6-runs/l1c/run-*/seed<s>/learner.msgpack; Track A, random init, 50M steps of `intake`).
* Stage 2 (this pilot): the same PPORNN architecture and l1_common.PPO hyperparameters, its parameters initialised
  from stage 1. The optimiser is FRESH (Adam moments zero, LR annealed over stage 2; the stage-1 schedule ended at
  lr 0). It trains on the declared signal `--mode` (viability = agent_last_denergy / 16, or survival = 1 per tick
  alive) on the level-0 training pool (the L1-C 1,024 worlds).
* Evaluation: the level-0 PILOT validation pool (ladder.validation_seeds: top bit set, disjoint from training; never
  sealed), first episode of every agent slot, 2 policy-sampling episodes, before stage 2 and after every block.
  WAIT-only's ep_len is 300 exactly on every world (E0 / basal; measured as 300.0 in L1-A2 and L1-C).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-run", default="/workspace/crucible6-runs/l1c/run-A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("viability", "survival", "intake", "priced_intake"), default="viability")
    ap.add_argument("--agent-steps", type=int, default=5_000_000)
    ap.add_argument("--blocks", type=int, default=5, help="evaluations during stage 2")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--ent-coef", type=float, default=None, help="stage-2 entropy coefficient (default l1_common.PPO)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    import l1_common as C
    import ladder_pools
    from crucible6.env import VecEnv, ladder
    from crucible6.learn import PPOHParams, PPORNN
    from crucible6.learn.train import FusedTrainer, make_evaluator
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "pilot.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cfg = ladder.level_cfg(0)
    tr, va = ladder_pools.pools(0, n_train=1024, n_val=a.n_val, workers=8, log=log)
    D = a.devices
    steps_per_update = C.PPO["n_steps"] * C.N_WORLDS_PARALLEL * cfg.n_agents
    per_block = -(-a.agent_steps // steps_per_update // a.blocks)
    per_block = -(-per_block // a.chunk) * a.chunk
    n_updates = per_block * a.blocks
    # priced_intake (D6-68): lambda 0 -> 1 linearly over the FIRST HALF of stage 2, in environment steps (each update
    # steps every world slot n_steps times), fixed here before training
    sched = {"ramp_steps": n_updates * C.PPO["n_steps"] // 2} if a.mode == "priced_intake" else None
    fe_tr = VecEnv(cfg, "jax", n_worlds=C.N_WORLDS_PARALLEL // D, mode=a.mode, pool=tr, horizon=cfg.horizon,
                   order="shuffle", signal_schedule=sched).functional()
    fe_va = VecEnv(cfg, "jax", n_worlds=len(va), mode="intake", pool=va, horizon=cfg.horizon,
                   order="sequential").functional()                   # evaluation: the reward is not used
    man = json.loads((Path(a.init_run) / "manifest.json").read_text())
    hp1 = PPOHParams(**man["ppo"])
    L1 = PPORNN(cfg, a.seed, hp=hp1)
    blob = (Path(a.init_run) / f"seed{a.seed}" / "learner.msgpack").read_bytes()
    ls1 = L1.load(blob)
    base2 = dict(C.PPO)
    if a.ent_coef is not None:
        base2["ent_coef"] = a.ent_coef
    hp2 = PPOHParams(**base2, anneal_updates=n_updates)
    L2 = PPORNN(cfg, a.seed, hp=hp2)
    ls = L2.init()
    ls["params"] = ls1["params"]
    ls["opt_state"] = L2.init()["opt_state"]
    meta = {"label": "DEVELOPMENT DATA ONLY (L1-V pilot), not evidence", "init_run": a.init_run, "seed": a.seed,
            "init_sha256": hashlib.sha256(blob).hexdigest(), "mode": a.mode, "agent_steps": n_updates * steps_per_update,
            "updates": n_updates, "blocks": a.blocks, "devices": D, "hp_stage2": hp2.to_dict(),
            "signal_schedule": sched,
            "train_pool": {"n": len(tr), "first_seed": tr.seeds[0]},
            "validation_pool": {"n": len(va), "rule": "ladder.validation_seeds(0, 20 * n_val), level-0 selected"},
            "affinity": sorted(os.sched_getaffinity(0)), "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    ev = make_evaluator(fe_va, L2)

    def evaluate(tag, ls):
        rows = []
        for e in range(2):
            r = jax.device_get(ev(L2.policy_params(ls), jax.random.PRNGKey(0), jax.random.PRNGKey(5000 + e)))
            rows.append(r)
        ln = np.stack([np.asarray(r["ep_len"]) for r in rows])            # [E, B, A]
        chem = np.stack([np.asarray(r["ep_chem_net"]) for r in rows])
        rec = np.stack([np.asarray(r["recorded"]) for r in rows])
        hist = np.sum([np.asarray(r["action_hist"]) for r in rows], axis=0)
        world_len = ln.mean(axis=(0, 2))                                    # per-world mean over agents, episodes
        res = {"tag": tag, "ep_len": float(ln.mean()), "ep_len_median": float(np.median(ln)),
               "beyond_wait_frac": float((ln > 300).mean()), "horizon_frac": float((ln >= cfg.horizon).mean()),
               "ep_chem_net": float(chem.mean()), "recorded_frac": float(rec.mean()),
               "worlds_beyond_wait": float((world_len > 300).mean()),
               "delta_vs_wait_world_ci95": _boot(world_len - 300.0),
               "action_frac": (hist / max(hist.sum(), 1)).round(4).tolist()}
        log(json.dumps({k: v for k, v in res.items() if k != "action_frac"}))
        with open(out / "eval.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        return res

    evaluate("stage1 (L1-C checkpoint)", ls)
    trainer = FusedTrainer(fe_tr, L2, chunk=a.chunk, n_devices=D)
    carry = None
    curve = []
    for b in range(a.blocks):
        t0 = time.time()
        ls, carry, c = trainer.run(ls, per_block, jax.random.PRNGKey(10_000 + a.seed), jax.random.PRNGKey(20_000 + a.seed),
                                   carry=carry)
        curve += [dict(r, block=b) for r in c]
        last = c[-1]
        log(f"block {b + 1}/{a.blocks}: {per_block} updates in {time.time() - t0:.0f}s; train ep_len "
            f"{last.get('ep_len', float('nan')):.1f} ret {last.get('ep_return', float('nan')):.3f} "
            f"ent {last.get('entropy', float('nan')):.3f}")
        evaluate(f"stage2 {a.mode} after {(b + 1) * per_block * steps_per_update / 1e6:.2f}M agent-steps", ls)
    (out / "curve.json").write_text(json.dumps(curve))
    (out / "learner_stage2.msgpack").write_bytes(L2.save(ls))
    log("done")                                          # the final log line comes BEFORE SHA256SUMS
    logf.close()
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir())
             if p.is_file() and p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def _boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 2), round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


if __name__ == "__main__":
    main()
