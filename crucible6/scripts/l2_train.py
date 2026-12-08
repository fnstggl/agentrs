#!/usr/bin/env python
"""L2 v4 training runner (D6-72; EL_L2_design section 7.6). TRAINING ROLE ONLY: it trains and checkpoints a
population learner on M4 family worlds; it never evaluates, queries or scores predictions (WS-N owns the evaluator).

    python crucible6/scripts/l2_train.py --family M4-thermal --arm predictive --seed 0 --updates 2442 --out DIR \\
        [--devices 4] [--n-train-worlds 64] [--transition-store 16] [--chunk 10] [--ckpt-every 50]

Arms (identical otherwise: encoder and policy, declared signal (default intake), PPO hyperparameters, pool):
  predictive    PopLearner(predictive=True): the declared prediction head (contract v4 7.2) trained by its
                self-supervised auxiliary loss on the agent's own observations (coef 0.5, horizons 1 and 2, 4 bins)
  action_blind  the same head with every planned action replaced by WAIT (memory-only P baseline, EL_L2_design 5a)
  modelfree     predictive=False (the model-free control of contract 7.1; its probe is evaluator-side)

R2 crash resume (scripts/m3_resume.py, as m3_pilot train): re-invoking the identical command resumes a killed run
from its newest committed checkpoint and reproduces the uninterrupted run byte for byte (identity.json lists every
field that determines the bytes; a different invocation is refused before any write). --devices D runs data
parallel over D XLA host devices (the flag is set before jax starts).

--transition-store K (learner-side store for the evaluator's episodic k-NN predictor, EL_L2_design 5b): every update
samples K windows per device of its own rollout (learn.pop.TransitionStoreSpec; training is unchanged) and the
runner writes them, per chunk, to transitions/tr_<last update:05d>.msgpack (deterministic msgpack, atomic; a
resumed run rewrites the same bytes). transitions/STORE.json declares the fields.

Pools: development training pools of the family (gen.families4.dev_seeds(family, n, tag)), admitted with the N13
identifiability gate, cached under --pool-cache. The L2 family variant and its pools (WS-CD) plug in as another
--family once they exist; the identity records the pool content sha256 either way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

_ND = int(sys.argv[sys.argv.index("--devices") + 1]) if "--devices" in sys.argv else 1
if __name__ == "__main__" and _ND > 1:      # XLA host devices must be configured before jax initialises a backend
    os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={_ND} " +
                               os.environ.get("XLA_FLAGS", "")).strip()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

import m3_resume as R  # noqa: E402

ARMS = ("predictive", "action_blind", "modelfree")
HP = dict(lr=3e-4, anneal_lr=True, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.05, vf_coef=0.5,
          max_grad_norm=0.5, update_epochs=4, n_minibatches=4, n_steps=64, hidden=128, conv_channels=16, vec_hidden=64,
          head_gain=0.01)                                    # l1_common.PPO (the L1 / L4 recipe)
SYM_ENT = 0.005                                              # symbol heads (as the M3 pilots), if the world has speech
PRED = {"coef": 0.5, "horizons": (1, 2), "n_bins": 4}        # PopLearner defaults (contract v4 7.2 head)
N_WORLDS = 64
POOL_CACHE = "/workspace/crucible6-runs/l2-pools"
POOL_TAG = "l2/train-dev/v1"
STORE_DIR = "transitions"


def family_cfg(family: str):
    from crucible6.gen import families4 as F4
    return F4.family_config(family)


def cfg_record(family: str, cfg) -> dict:
    from crucible6 import schema
    js = cfg.to_json()
    return {"family": family, "config_json": json.loads(js),
            "config_sha256": hashlib.sha256(f"crucible6/world/v{cfg.schema_version}/".encode() + js.encode()).hexdigest(),
            "n_actions": schema.n_actions(cfg), "obs_shapes": {k: list(v) for k, v in schema.obs_shapes(cfg).items()},
            "utter_bandwidth": schema.utter_bandwidth(cfg), "n_symbols": int(cfg.n_symbols)}


def train_pool(family: str, n: int, tag: str, workers: int, cache_dir, log=print):
    from crucible6.env.pool import WorldPool
    from crucible6.evalx import l1a2_sealed as S
    from crucible6.gen import families4 as F4
    cfg = family_cfg(family)
    seeds = F4.dev_seeds(family, n, tag=tag)
    pool = WorldPool.build(cfg, seeds, workers=workers, cache_dir=cache_dir or None, log=log)
    rec = {"n": len(pool), "tag": tag, "seed_rule": f"gen.families4.dev_seeds({family!r}, {n}, tag={tag!r})",
           "seeds_sha256": hashlib.sha256(json.dumps([int(s) for s in pool.seeds]).encode()).hexdigest(),
           "content_sha256": S.sha256_bytes(S.pool_bytes(pool))}
    return cfg, pool, rec


def make_learner(cfg, arm: str, seed: int, updates: int, population: str, hp_over: dict, pred_stride: int = 1):
    from crucible6.learn import PPOHParams, PopLearner, PopulationSpec
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    hp = PPOHParams(**dict(HP, **hp_over), anneal_updates=int(updates))
    pred = arm in ("predictive", "action_blind")
    return PopLearner(cfg, PopulationSpec(population), int(seed), hp=hp, sym_ent_coef=SYM_ENT,
                      predictive=pred, action_blind=arm == "action_blind",
                      **({"pred_coef": PRED["coef"], "pred_horizons": PRED["horizons"], "n_bins": PRED["n_bins"],
                          "pred_stride": int(pred_stride)} if pred else {}))


def parse_hp(kvs) -> dict:
    out = {}
    for kv in kvs:
        k, v = kv.split("=", 1)
        if k not in HP:
            raise SystemExit(f"unknown hyperparameter {k}")
        out[k] = type(HP[k])(v) if not isinstance(HP[k], bool) else v.lower() in ("1", "true", "yes")
    return out


def store_writer(out: Path, spec, n_devices: int, log=print):
    """Wrap a fused `train` so the "_store/*" metrics leave the curve and land in transitions/ shards."""
    import jax
    from flax import serialization
    d = out / STORE_DIR
    declared = {"spec": spec.to_dict(), "files": "tr_<last update:05d>.msgpack per chunk: msgpack {header, fields}; "
                "fields are arrays over the chunk's kept windows in (device, update, sample) order",
                "fields": {"bins": "uint8 [N, V, V, C]: nets.obs_bins of the agent's grid at t",
                           "vec": "float32 [N, D]: the agent's vector observation at t",
                           "actions": "int32 [N, max(h)]: the agent's own actions t .. t + max(h) - 1",
                           "target_h<h>": "uint8 [N, V, V, C]: nets.obs_bins of the agent's grid at t + h",
                           "t": "step within the update's rollout", "slot": "world slot (per device)",
                           "agent": "agent slot", "update": "1-based update index", "device": "data-parallel device"},
                "role": "learner side: written during training from the learner's own rollouts; no evaluator data"}

    def wrap(train):
        def train_w(carry, k):
            carry, m = train(carry, k)
            m = dict(m)
            st = {kk[len("_store/"):]: m.pop(kk) for kk in list(m) if kk.startswith("_store/")}
            if st:
                st = {kk: np.asarray(v) for kk, v in jax.device_get(st).items()}
                if n_devices == 1:
                    st = {kk: v[None] for kk, v in st.items()}                 # [1, n_updates, K, ...]
                Dv, U, K = st["ok"].shape
                st["device"] = np.broadcast_to(np.arange(Dv, dtype=np.int32)[:, None, None], (Dv, U, K))
                flat = {kk: v.reshape((Dv * U * K,) + v.shape[3:]) for kk, v in st.items()}
                keep = flat.pop("ok")
                fields = {kk: np.ascontiguousarray(v[keep]) for kk, v in sorted(flat.items())}
                last = int(st["update"].max())
                d.mkdir(exist_ok=True)
                if not (d / "STORE.json").exists():
                    R.atomic_write(d / "STORE.json", R.canonical(declared))
                body = {"header": json.dumps({"last_update": last, "n": int(keep.sum())}, sort_keys=True),
                        "fields": fields}
                R.atomic_write(d / f"tr_{last:05d}.msgpack", serialization.msgpack_serialize(body))
            return carry, m
        return train_w
    return wrap


def cmd_train(a):
    import jax
    from crucible6.env import VecEnv
    from crucible6.learn import TransitionStoreSpec, make_pop_train, unreplicate
    out = Path(a.out)
    D = int(a.devices)
    n_worlds = int(a.n_worlds or N_WORLDS)
    if n_worlds % D:
        raise SystemExit(f"{n_worlds} world slots do not split over {D} devices")
    hp_over = parse_hp(a.hp)
    cfg, pool, pool_rec = train_pool(a.family, a.n_train_worlds, a.pool_tag, a.workers, a.pool_cache)
    E = VecEnv(cfg, "jax", n_worlds=n_worlds // D, mode=a.signal, pool=pool, order="shuffle", horizon=cfg.horizon)
    fe = E.functional()
    if a.pred_stride != 1 and a.arm == "modelfree":
        raise SystemExit("--pred-stride applies to the prediction head (arms predictive / action_blind)")
    PL = make_learner(cfg, a.arm, a.seed, a.updates, a.population, hp_over, a.pred_stride)
    n_steps = int(dict(HP, **hp_over)["n_steps"])
    store = None
    if a.transition_store:
        store = TransitionStoreSpec(k=int(a.transition_store), horizons=PRED["horizons"], n_bins=PRED["n_bins"])
    stop = min(a.updates, a.stop_at) if a.stop_at else a.updates
    from m3_pilot import dirty_digest, tree_hash
    code = {"src": tree_hash("crucible6/src"), "scripts": tree_hash("crucible6/scripts"), **dirty_digest()}
    ident = {"format": "l2_train/R2", "family": a.family, "arm": a.arm, "signal": a.signal, "seed": int(a.seed),
             "population": a.population, "planned_updates": int(a.updates), "stop": int(stop), "chunk": int(a.chunk),
             "ckpt_every": int(a.ckpt_every), "devices": D, "n_worlds": n_worlds, "worlds_per_device": n_worlds // D,
             "hp": dict(HP, **hp_over), "hp_overrides": hp_over, "sym_ent_coef": SYM_ENT,
             "prediction": ({"coef": PRED["coef"], "horizons": list(PRED["horizons"]), "n_bins": PRED["n_bins"],
                             "action_blind": a.arm == "action_blind", "window_stride": int(a.pred_stride)}
                            if a.arm != "modelfree" else None),
             "transition_store": store.to_dict() if store else None, "learner_header": PL.header(),
             "train_pool": pool_rec, "config": cfg_record(a.family, cfg), "code": code,
             "runtime": R.runtime_identity(), "start_update": 0}
    meta = {k: ident[k] for k in ("family", "arm", "signal", "seed", "population", "planned_updates", "stop",
                                  "n_worlds", "hp", "sym_ent_coef", "prediction", "transition_store", "train_pool",
                                  "config", "devices", "worlds_per_device")}
    meta.update(agent_steps_per_update=n_worlds * cfg.n_agents * n_steps, param_count=PL.param_count(),
                declared_priors=PL.declared_priors(), trees={"src": code["src"], "scripts": code["scripts"]},
                format="R2 (m3_resume)", role="training only (no evaluation)")
    init, train = make_pop_train(fe, PL, n_steps=n_steps, n_devices=D, store=store)
    if store is not None:
        sd = out / STORE_DIR
        if sd.exists() and (out / "identity.json").exists():
            for p in sorted(sd.iterdir()):
                if p.name.endswith(".tmp"):
                    R.set_aside(out, p, "leftover transition-store temporary file", print)
        train = store_writer(out, store, D)(train)
    state_of = (lambda c: c["ls"]) if D == 1 else (lambda c: unreplicate(c))  # noqa: E731
    try:
        res = R.run_training(out, ident, meta, PL, init, train, state_of, PL.init(), jax.random.PRNGKey(int(a.seed)),
                             int(stop), int(a.chunk), int(a.ckpt_every), n_devices=D, start=0, deadline=a.deadline)
    except R.RefusedResume as ex:
        print(f"REFUSED: {ex}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    from crucible6.env.signals import MODES
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="M4-thermal")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--signal", choices=MODES, default="intake")
    ap.add_argument("--population", choices=("shared", "independent"), default="shared",
                    help="shared: one parameter set for both agent bodies (as the L1 learners); independent: one per "
                         "agent slot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, required=True, help="planned updates (the lr is annealed over them)")
    ap.add_argument("--stop-at", type=int, default=0, help="stop after this many updates (a stage of the plan)")
    ap.add_argument("--chunk", type=int, default=10, help="updates per compiled chunk; must divide --ckpt-every")
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which the run stops at a chunk "
                                                                 "boundary (re-invoke to continue)")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--n-worlds", type=int, default=0, help=f"world slots per update (default {N_WORLDS})")
    ap.add_argument("--n-train-worlds", type=int, default=64)
    ap.add_argument("--pool-tag", default=POOL_TAG)
    ap.add_argument("--pool-cache", default=POOL_CACHE)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--transition-store", type=int, default=0, help="windows per update per device (0: off)")
    ap.add_argument("--pred-stride", type=int, default=1, help="prediction-loss windows start every s-th step "
                                                               "(cost option; 1 = every window)")
    ap.add_argument("--hp", nargs="*", default=[], help="PPO hyperparameter overrides key=value (recorded)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.n_worlds and a.n_worlds % a.devices:
        raise SystemExit("--n-worlds must be divisible by --devices")
    cmd_train(a)


if __name__ == "__main__":
    main()
