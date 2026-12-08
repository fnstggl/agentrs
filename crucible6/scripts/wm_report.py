"""WS-WM competence report on L0 intake (DEVELOPMENT DATA ONLY: training-pool, training-time episode statistics of
single learner seeds; not registered; never evidence of discovery).

    python scripts/wm_report.py random --out /workspace/crucible6-runs/wm/report/random_curve.json [--updates 120]
    python scripts/wm_report.py curves --bucket 250000 --max 3000000 name=curve.json ... > report.json

`random`: the uniform-random policy on the same training pool (L0, or --family's train split), world slots (--n-worlds), rollout
length (64) and env / rollout keys (10000 + seed / 20000 + seed) as crucible6.learn.wm.sanity and the PPO-RNN intake records,
through learn.train.rollout_metrics (per-rollout rows with valid_frac, like a training curve).

`curves`: every curve on the axis of REAL transitions (active agent transitions: valid_frac x slot steps per update,
exact), episode-weighted means of ep_chem_net / ep_return / ep_len per bucket (a rollout's episode means weighted by
its number of ended episodes).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

KEYS = ("ep_chem_net", "ep_return", "ep_len")


def real_axis(curve: list) -> list:
    """Rows with `real` (cumulative real transitions at the end of the row) added."""
    out, cum, prev_steps = [], 0, 0
    for r in curve:
        steps = int(r["agent_steps"])
        slot_steps = steps - prev_steps
        prev_steps = steps
        n = int(round(float(r["valid_frac"]) * slot_steps))
        cum += n
        out.append(dict(r, real=cum, real_this=n))
    return out


def bucketed(curve: list, bucket: int, max_real: int | None) -> list:
    rows = real_axis(curve)
    out = {}
    for r in rows:
        if max_real is not None and r["real"] > max_real + bucket:
            break
        b = int((r["real"] - 1) // bucket)
        c = out.setdefault(b, {"w": 0.0, **{k: 0.0 for k in KEYS}, "rm": 0.0, "rn": 0})
        w = float(r.get("episodes") or 0.0)
        if w > 0:
            for k in KEYS:
                if r.get(k) is not None:
                    c[k] += w * r[k]
            c["w"] += w
        c["rm"] += float(r.get("reward_mean") or 0.0) * r["real_this"]
        c["rn"] += r["real_this"]
    res = []
    for b in sorted(out):
        c = out[b]
        row = {"real_end": (b + 1) * bucket, "episodes": c["w"], "reward_mean": c["rm"] / max(c["rn"], 1)}
        row.update({k: (c[k] / c["w"] if c["w"] > 0 else None) for k in KEYS})
        res.append(row)
    return res


def cmd_curves(a):
    res = {"label": "DEVELOPMENT (WS-WM): L0 intake training-pool curves on the REAL-transition axis; one seed per "
                    "arm; never evidence", "bucket": a.bucket, "max_real": a.max, "curves": {}}
    for item in a.items:
        name, path = item.split("=", 1)
        res["curves"][name] = bucketed(json.loads(Path(path).read_text()), a.bucket, a.max)
    print(json.dumps(res, indent=1))


def cmd_random(a):
    import jax
    import ladder_pools
    from crucible6.env import VecEnv, ladder
    from crucible6.learn import RandomPolicy
    from crucible6.learn.train import rollout_metrics
    if a.family:
        from crucible6.gen import disc
        pool, _ = disc.build_pool(a.family, a.n_train_worlds, split="train", workers=4)
        cfg = pool.cfg
    else:
        cfg = ladder.level_cfg(0)
        pool, _ = ladder_pools.pools(0, n_train=256, workers=4, log=print, validation=False,
                                     cache_dir="/workspace/crucible6-runs/wm/pools")
    fe = VecEnv(cfg, "jax", n_worlds=a.n_worlds, mode="intake", pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    R = RandomPolicy(fe, a.seed)
    t0 = time.time()
    rows = rollout_metrics(fe, R, R.init(), a.updates, 64, jax.random.PRNGKey(10_000 + a.seed),
                           jax.random.PRNGKey(20_000 + a.seed))
    for i, r in enumerate(rows):
        r["update"] = i + 1
        r["agent_steps"] = (i + 1) * 64 * a.n_worlds * cfg.n_agents
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows))
    print(json.dumps({"rows": len(rows), "wall_s": time.time() - t0, "out": a.out}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("--bucket", type=int, default=250_000)
    c.add_argument("--max", type=int, default=None)
    c.add_argument("items", nargs="+")
    r = sub.add_parser("random")
    r.add_argument("--out", required=True)
    r.add_argument("--updates", type=int, default=120)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--family", default=None)
    r.add_argument("--n-worlds", type=int, default=64)
    r.add_argument("--n-train-worlds", type=int, default=256)
    a = ap.parse_args()
    {"curves": cmd_curves, "random": cmd_random}[a.cmd](a)


if __name__ == "__main__":
    main()
