"""WS-WM diagnostics on learnability-ladder level-0 intake worlds. DEVELOPMENT DATA ONLY (training-pool worlds,
never sealed; not a registered experiment; never evidence of discovery).

    PYTHONPATH=src CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu taskset -c 36-37,92-93 \
        python scripts/wm_diagnose.py collect --out /workspace/crucible6-runs/wm/diag
    python scripts/wm_diagnose.py reward  --data /workspace/crucible6-runs/wm/diag
    python scripts/wm_diagnose.py wm      --data /workspace/crucible6-runs/wm/diag --ckpt <learner msgpack> [--name x]

collect: uniform-random-policy rollouts on the L0 training pool (the 256 worlds of the WS-WM / ladder intake runs),
split by WORLD: worlds 0..223 ("train"; one slot per world, 2 env seeds) and 224..255 ("heldout"; 4 env seeds); every
actor stream is 8 x 64 = 512 steps from a world reset. Learner-side arrays (o_t, a_t, r_t, done, valid,
first, last next observation) go to data_<split>.npz; the slot's pool-world index (evaluator side, used only by the
reward analysis, never by a learner) goes to world_<split>.npz.

reward: is the intake reward of a REACT predictable from the agent's CURRENT observation (its carried matter), or
only from the world it is in (hidden chemistry, identifiable from the agent's own earlier experience)? Group means
fitted on one half of the REACT transitions, scored on the other half.

wm: the learner's own one-step predictions on the held-out worlds (learn.wm.evaluate.heldout_metrics) against the
persistence and mean baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

SPLIT_AT = 224


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _subpool(pool, lo, hi):
    from crucible6.env.pool import WorldPool
    return WorldPool(pool.cfg, pool.seeds[lo:hi], pool.params[lo:hi], pool.states[lo:hi], pool.summaries[lo:hi])


def level0_pools(cache="/workspace/crucible6-runs/wm/pools", workers=4):
    import ladder_pools
    pool, _ = ladder_pools.pools(0, n_train=256, workers=workers, log=log, validation=False, cache_dir=cache)
    return pool, _subpool(pool, 0, SPLIT_AT), _subpool(pool, SPLIT_AT, len(pool))


def collect_random(cfg, pool, n_worlds, n_rollouts, T, seed, mode="intake"):
    """Uniform-random rollouts -> (learner-side dict [T*R, N, ...], evaluator-side world index [T*R, N])."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.env import VecEnv
    fe = VecEnv(cfg, "jax", n_worlds=n_worlds, mode=mode, pool=pool, horizon=cfg.horizon, order="shuffle").functional()
    B, A, nA = n_worlds, cfg.n_agents, schema.n_actions(cfg)
    N = B * A

    def step(c, _):
        es, obs, first, k = c
        k, k1 = jax.random.split(k)
        a = jax.random.randint(k1, (B, A), 0, nA, dtype=jnp.int32)
        world = jnp.repeat(es["slot_world"], A)
        es2, obs2, r, done, info = fe.step(es, a)
        out = {"grid": obs["grid"].reshape((N,) + obs["grid"].shape[2:]).astype(jnp.float16),
               "vec": obs["vec"].reshape(N, -1), "action": a.reshape(N), "reward": r.reshape(N).astype(jnp.float32),
               "done": done.reshape(N), "valid": info["valid"].reshape(N), "first": first, "world": world}
        return (es2, obs2, done.reshape(N), k), out

    @jax.jit
    def run(c):
        return jax.lax.scan(step, c, None, T)

    es, obs = fe.reset(jax.random.PRNGKey(seed))
    c = (es, obs, jnp.ones((N,), bool), jax.random.PRNGKey(seed + 1))
    parts = []
    for _ in range(n_rollouts):
        c, out = run(c)
        parts.append(jax.device_get(out))
    seq = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    last = c[1]
    seq["last_grid"] = np.asarray(last["grid"]).reshape((N,) + last["grid"].shape[2:]).astype(np.float16)
    seq["last_vec"] = np.asarray(last["vec"]).reshape(N, -1)
    world = seq.pop("world")
    return seq, world


def family_pools(family, n_train=256, n_heldout=64, workers=4):
    """A discovery family's development 'train' split (train) and 'val' split (held-out worlds; disjoint seeds)."""
    from crucible6.env.pool import assert_disjoint
    from crucible6.gen import disc
    tr, _ = disc.build_pool(family, n_train, split="train", workers=workers)
    ho, _ = disc.build_pool(family, n_heldout, split="val", workers=workers)
    assert_disjoint(tr, ho)
    return tr, ho


def data_cfg(data_dir):
    """The world configuration of a diagnostic dataset (L0 ladder, or the family recorded in its manifest)."""
    m = json.loads((Path(data_dir) / "manifest.json").read_text())
    if m.get("family"):
        from crucible6.gen import disc
        return disc.family_config(m["family"])
    from crucible6.env import ladder
    return ladder.level_cfg(0)


def cmd_collect(a):
    from crucible6.env import ladder
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.family:
        tr, ho = family_pools(a.family)
        cfg = tr.cfg
        nw_tr, nw_ho = 128, 32
        manifest = {"label": f"DEVELOPMENT (WS-WM diagnostics; {a.family} development splits: train / val (held-out "
                             "worlds); uniform random policy)", "family": a.family, "signal_mode": "intake",
                    "train_seeds_first": int(tr.seeds[0]), "heldout_seeds_first": int(ho.seeds[0]),
                    "train_pool_len": len(tr), "heldout_pool_len": len(ho), "files": {}}
    else:
        cfg = ladder.level_cfg(0)
        full, tr, ho = level0_pools()
        nw_tr, nw_ho = SPLIT_AT, len(full) - SPLIT_AT
        manifest = {"label": "DEVELOPMENT (WS-WM diagnostics; L0 training pool split by world; uniform random "
                             "policy)", "signal_mode": "intake", "split_at_world": SPLIT_AT,
                    "pool_seeds_first": int(full.seeds[0]), "pool_len": len(full), "files": {}}
    for name, pool, nw, R, seeds in (("train", tr, nw_tr, a.train_rollouts, (101, 103)),
                                     ("heldout", ho, nw_ho, a.heldout_rollouts, (202, 204, 206, 208))):
        t0 = time.time()
        parts = [collect_random(cfg, pool, nw, R, 64, sd) for sd in seeds]      # streams side by side (actor axis)
        seq = {k: np.concatenate([p[0][k] for p in parts], axis=0 if k.startswith("last_") else 1)
               for k in parts[0][0]}
        world = np.concatenate([p[1] for p in parts], axis=1)
        seed = list(seeds)
        np.savez_compressed(out / f"data_{name}.npz", **seq)
        np.savez_compressed(out / f"world_{name}.npz", world=world)
        manifest["files"][name] = {"rows": int(seq["action"].shape[0]), "actors": int(seq["action"].shape[1]),
                                   "valid_transitions": int(seq["valid"].sum()),
                                   "nonzero_reward": int((seq["valid"] & (seq["reward"] != 0)).sum()),
                                   "worlds": (f"{a.family} {'train' if name == 'train' else 'val'} split"
                                              if a.family else f"pool[{0 if name == 'train' else SPLIT_AT}:"
                                              f"{SPLIT_AT if name == 'train' else len(full)}]"), "n_world_slots": nw,
                                   "rollouts": R, "T": 64, "seed": seed, "wall_s": time.time() - t0}
        log(f"{name}: {manifest['files'][name]}")
    manifest["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.npz"))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def load(data_dir, split):
    d = dict(np.load(Path(data_dir) / f"data_{split}.npz"))
    w = np.load(Path(data_dir) / f"world_{split}.npz")["world"]
    return d, w


def cmd_reward(a):
    from crucible6 import schema
    from crucible6.env import ladder
    cfg = data_cfg(a.data)
    react = schema.a_react(cfg)
    names = schema.obs_vec_fields(cfg)
    ci = [names.index(f"carry_{k}") for k in range(cfg.chemistry.n_species)]
    res = {"label": "DEVELOPMENT diagnostics", "react_id": react}
    for split in ("train", "heldout"):
        d, world = load(a.data, split)
        v, act, r, valid = d["vec"], d["action"], d["reward"], d["valid"]
        m = valid & (act == react)
        carry = np.rint(v[..., ci] * float(cfg.carry_cap)).astype(np.int64)        # observe: carry_k / carry_cap
        rr, cc, ww = r[m], carry[m], world[m]
        rng = np.random.default_rng(0)
        half = rng.random(rr.shape[0]) < 0.5
        out = {"valid_transitions": int(valid.sum()), "react_transitions": int(m.sum()),
               "react_nonzero": int((rr != 0).sum()), "react_pos": int((rr > 0).sum()), "react_neg": int((rr < 0).sum()),
               "nonzero_outside_react": int((valid & (act != react) & (r != 0)).sum()),
               "reward_var_at_react": float(rr.var())}

        def fit_score(keys):
            ks = [tuple(x) for x in keys]
            sums, cnt = {}, {}
            for k, y, h in zip(ks, rr, half):
                if h:
                    sums[k] = sums.get(k, 0.0) + y
                    cnt[k] = cnt.get(k, 0) + 1
            pred = np.array([sums[k] / cnt[k] if k in cnt else 0.0 for k in ks])
            te = ~half
            mse = float(np.mean(np.square(pred[te] - rr[te])))
            return {"heldout_half_mse": mse, "r2": 1.0 - mse / max(float(rr[te].var()), 1e-12),
                    "groups": len(cnt)}

        out["zero_predictor_mse"] = float(np.mean(np.square(rr[~half])))
        out["by_carry"] = fit_score(cc)
        out["by_world_and_carry"] = fit_score(np.concatenate([ww[:, None], cc], 1))
        # sign consistency inside an agent-episode: a later successful REACT with the same carry, same sign?
        T, N = act.shape
        same, diff = 0, 0
        for n in range(N):
            seen = {}
            for t in range(T):
                if d["first"][t, n]:
                    seen = {}
                if m[t, n] and r[t, n] != 0:
                    k = tuple(carry[t, n])
                    if k in seen:
                        if np.sign(seen[k]) == np.sign(r[t, n]):
                            same += 1
                        else:
                            diff += 1
                    seen[k] = r[t, n]
        out["within_episode_repeat_same_sign"] = same
        out["within_episode_repeat_other_sign"] = diff
        res[split] = out
        log(f"{split}: {json.dumps(out)}")
    Path(a.data, "reward_predictability.json").write_text(json.dumps(res, indent=1))


def cmd_wm(a):
    import jax
    from crucible6 import schema
    from crucible6.env import ladder
    from crucible6.learn.wm import DreamerHParams, DreamerLite
    from crucible6.learn.wm.evaluate import heldout_metrics
    cfg = data_cfg(a.data)
    blob = Path(a.ckpt).read_bytes()
    from flax import serialization
    hdr = json.loads(serialization.msgpack_restore(blob)["header"])
    from crucible6.learn.wm.dreamer import legacy_hparams
    L = DreamerLite(cfg, hdr["seed"], hp=DreamerHParams(**legacy_hparams(hdr["hparams"])))
    ls = L.load(blob)
    d, _ = load(a.data, "heldout")
    t0 = time.time()
    m = heldout_metrics(L, ls, d, jax.random.PRNGKey(7), n_samples=a.samples, vec_names=schema.obs_vec_fields(cfg))
    m.update(checkpoint=str(a.ckpt), checkpoint_sha256=hashlib.sha256(blob).hexdigest(), wall_s=time.time() - t0,
             label="DEVELOPMENT: held-out L0 worlds (pool[224:256]), uniform-random behaviour data")
    name = a.name or Path(a.ckpt).parent.name
    Path(a.data, f"wm_heldout_{name}.json").write_text(json.dumps(m, indent=1))
    log(json.dumps({k: m[k] for k in ("rows_scored", "grid", "vec", "reward", "continuation")}))


def cmd_fit(a):
    """Offline world-model-only fit on the train split (random behaviour), then held-out one-step metrics."""
    import dataclasses

    import jax
    from crucible6 import schema
    from crucible6.env import ladder
    from crucible6.learn.wm import DreamerHParams, DreamerLite
    from crucible6.learn.wm.evaluate import fit_world_model_offline, heldout_metrics
    cfg = data_cfg(a.data)
    base = dataclasses.asdict(DreamerHParams())
    for kv in a.hp:
        k, v = kv.split("=", 1)
        t = type(base[k])
        base[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    hp = DreamerHParams(**base)
    L = DreamerLite(cfg, a.seed, hp=hp)
    tr, _ = load(a.data, "train")
    ho, _ = load(a.data, "heldout")
    t0 = time.time()
    ls, rows = fit_world_model_offline(L, L.init(), tr, a.steps, a.batch, jax.random.PRNGKey(a.seed), log_every=50,
                                       log=lambda r: log(json.dumps({k: round(v, 4) for k, v in r.items()})))
    fit_wall = time.time() - t0
    m = heldout_metrics(L, ls, ho, jax.random.PRNGKey(7), n_samples=a.samples, vec_names=schema.obs_vec_fields(cfg))
    out = {"label": "DEVELOPMENT: offline world-model-only fit on random-behaviour L0 data (train worlds pool[0:224]); "
                    "held-out worlds pool[224:256]", "name": a.name, "hparams_overrides": a.hp, "hparams": base,
           "steps": a.steps, "batch_streams": a.batch, "seed": a.seed, "fit_wall_s": fit_wall, "curve": rows,
           "heldout": m, "affinity": sorted(os.sched_getaffinity(0))}
    Path(a.data, f"fit_{a.name}.json").write_text(json.dumps(out, indent=1))
    v = m["vec_per_dim"]
    log(json.dumps({"name": a.name, "reward": m["reward"], "grid": m["grid"], "vec": m["vec"],
                    "energy": v["energy"], "carry_total": v["carry_total"], "denergy": v["denergy"],
                    "continuation": m["continuation"], "fit_wall_s": fit_wall}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--family", default=None, help="e.g. A-intake (default: the L0 ladder pool)")
    c.add_argument("--train-rollouts", type=int, default=8)
    c.add_argument("--heldout-rollouts", type=int, default=8)
    r = sub.add_parser("reward")
    r.add_argument("--data", required=True)
    w = sub.add_parser("wm")
    w.add_argument("--data", required=True)
    w.add_argument("--ckpt", required=True)
    w.add_argument("--name", default=None)
    w.add_argument("--samples", type=int, default=4)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--hp", nargs="*", default=[])
    f.add_argument("--steps", type=int, default=1000)
    f.add_argument("--batch", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--samples", type=int, default=4)
    a = ap.parse_args()
    {"collect": cmd_collect, "reward": cmd_reward, "wm": cmd_wm, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    main()
