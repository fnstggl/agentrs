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

Pools: M4 families: development training pools (gen.families4.dev_seeds(family, n, tag)), admitted with the N13
identifiability gate, cached under --pool-cache. L2 families (M4-thermal-L2, gen.l2): WS-CD's saved development pool
(--pool-dir, --pool-split; D6-77); --shuffled trains the shuffled-mechanism control on gen.l2.shuffled_pool (every
world with each of its 1 + SHUFFLE_K programs; an episode's program is drawn by the pool order, never observed). The
identity records the pool content sha256 either way.

--init-from RUN (curriculum arm, EL_L2_proposal section 3): start from RUN's final parameters with a fresh optimiser;
the identity records RUN's final.msgpack and identity sha256.

EL_L2v2_proposal (approved; section 10): --sym-silence-bias B (declared silence prior of the symbol heads; 20 = speech
off), --count-bonus (the declared episodic SimHash count bonus, D6-53 definition), --pool-select RECORD (the v2
feasibility filter: train on the worlds whose from-state0 witness row passes FILTER_RULE; the record's sha256, the rule,
the kept and dropped worlds and the unfiltered pool hash go into the identity). Training curves carry
stats/n_agent_ep_pos (agent-episodes ending with positive credited intake), read by scripts/l2_stage0.py.

The learner receives only its observations (grid, vector) and episode-start flags; its recurrent state is reset at
every episode start. World identity (pool index, program variant) never reaches it (tests/test_l2_learner.py).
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
PRED = {"coef": 0.5, "horizons": (1, 2, 4), "n_bins": 4}     # head: horizons = the registered query horizons (QuerySpec)
N_WORLDS = 64
POOL_CACHE = "/workspace/crucible6-runs/l2-pools"
POOL_TAG = "l2/train-dev/v1"
L2_FAMILIES = ("M4-thermal-L2",)
L2_POOL_DIR = "/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777"     # WS-CD development pools (D6-77)
L2_POOL_SPLIT = "train"
# EL_L2v2_proposal section 2: keep a world iff the from-state0 witness obtains positive counted credit with the real
# starting energy AND its minimum energy needed (2,000-energy runs, energy spent up to the first credit) is <= 250
FILTER_RULE = {"name": "v2-feasibility/1", "start_energy": 300, "max_energy_needed": 250,
               "keep": "success and min_energy_needed is not None and min_energy_needed <= 250"}


def filter_keep(row: dict) -> bool:
    need = row.get("min_energy_needed")
    return bool(row.get("success")) and need is not None and int(need) <= FILTER_RULE["max_energy_needed"]


def select_worlds(base, recs: dict, record_path: str, split: str):
    """Apply the v2 feasibility filter record (WS-CD's per-world from-state0 witness rows: split, index, seed_used,
    success, min_energy_needed; optionally keep) to a saved L2 pool. Every pool world must have exactly one row of
    this split whose seed_used is the pool's; a row's `keep`, if present, must agree with the rule. Returns
    (selected pool, selected records, selection record for the identity)."""
    from crucible6.env.pool import WorldPool
    raw = Path(record_path).read_bytes()
    doc = json.loads(raw)
    rows = doc["worlds"] if isinstance(doc, dict) else doc
    rows = [r for r in rows if r.get("split") == split]
    by = {}
    for r in rows:
        i = int(r["index"])
        if i in by:
            raise SystemExit(f"--pool-select: world {i} of split {split!r} appears twice in the record")
        by[i] = r
    used = [int(s) for s in base.seeds_used]
    problems = [i for i in range(len(base)) if i not in by] + [i for i in by if i >= len(base)]
    if problems:
        raise SystemExit(f"--pool-select: the record does not cover the pool's worlds exactly (indices {problems})")
    bad = [i for i in range(len(base)) if int(by[i]["seed_used"]) != used[i]]
    if bad:
        raise SystemExit(f"--pool-select: seed_used differs from the pool's for worlds {bad}")
    keep = [i for i in range(len(base)) if filter_keep(by[i])]
    clash = [i for i in range(len(base)) if "keep" in by[i] and bool(by[i]["keep"]) != (i in keep)]
    if clash:
        raise SystemExit(f"--pool-select: the record's keep flags disagree with {FILTER_RULE['name']} for {clash}")
    if not keep:
        raise SystemExit("--pool-select: the filter keeps no world")
    sel = WorldPool(base.cfg, [base.seeds[i] for i in keep], [base.params[i] for i in keep],
                    [base.states[i] for i in keep], [base.summaries[i] for i in keep])
    srec = {k: [recs[k][i] for i in keep] for k in ("targets", "programs") if k in recs}
    if "summaries" in recs:
        srec["summaries"] = [recs["summaries"][i] for i in keep]
    rec = {"record": str(record_path), "record_sha256": hashlib.sha256(raw).hexdigest(), "rule": FILTER_RULE,
           "n_base": len(base), "kept_indices": keep,
           "dropped": [{"index": i, "seed_used": used[i], "success": bool(by[i].get("success")),
                        "min_energy_needed": by[i].get("min_energy_needed")} for i in range(len(base)) if i not in keep]}
    return sel, srec, rec
STORE_DIR = "transitions"


def family_cfg(family: str):
    if family in L2_FAMILIES:
        from crucible6.gen import l2
        return l2.family_config_l2(family)
    from crucible6.gen import families4 as F4
    return F4.family_config(family)


def cfg_record(family: str, cfg) -> dict:
    from crucible6 import schema
    js = cfg.to_json()
    return {"family": family, "config_json": json.loads(js),
            "config_sha256": hashlib.sha256(f"crucible6/world/v{cfg.schema_version}/".encode() + js.encode()).hexdigest(),
            "n_actions": schema.n_actions(cfg), "obs_shapes": {k: list(v) for k, v in schema.obs_shapes(cfg).items()},
            "utter_bandwidth": schema.utter_bandwidth(cfg), "n_symbols": int(cfg.n_symbols)}


def train_pool(family: str, n: int, tag: str, workers: int, cache_dir, log=print, pool_dir: str = L2_POOL_DIR,
               split: str = L2_POOL_SPLIT, shuffled: bool = False, select: str = ""):
    """(cfg, pool, record). M4 families: development pools built from families4.dev_seeds (cached). L2 families:
    WS-CD's development pool <pool_dir>/<family>-<split> (gen.l2.pools.load; hidden programs stay in that directory)
    and, with `shuffled`, the shuffled-mechanism pool built from it (gen.l2.shuffled_pool: every world once with each
    of its 1 + SHUFFLE_K programs)."""
    from crucible6.evalx import l1a2_sealed as S
    cfg = family_cfg(family)
    if family in L2_FAMILIES:
        from crucible6.gen import l2
        from crucible6.gen.l2 import pools as LP
        base, recs = LP.load(Path(pool_dir), f"{family}-{split}", cfg)
        man = json.loads((Path(pool_dir) / f"{family}-{split}.json").read_text())
        unfiltered_sha = S.sha256_bytes(S.pool_bytes(base))
        selection = None
        if select:
            base, recs, selection = select_worlds(base, recs, select, split)
        pool = l2.shuffled_pool(base, recs["targets"], recs["programs"]) if shuffled else base
        rec = {"n": len(pool), "n_base_worlds": len(base), "tag": f"{family}-{split}", "dir": str(pool_dir),
               "unfiltered_content_sha256": unfiltered_sha, "selection": selection,
               "shuffled": bool(shuffled), "world_seeds": [int(s) for s in base.seeds_used],
               "seed_rule": f"gen.l2.dev_seeds_l2({family!r}, ...) {split} split (WS-CD development pool)",
               "seeds_sha256": hashlib.sha256(json.dumps([int(s) for s in base.seeds]).encode()).hexdigest(),
               "base_content_sha256": S.sha256_bytes(S.pool_bytes(base)),
               "content_sha256": S.sha256_bytes(S.pool_bytes(pool)),
               "l2_source_hash_at_build": man.get("l2_source_hash"),
               "generator_source_hash_at_build": man.get("generator_source_hash")}
        return cfg, pool, rec
    if shuffled:
        raise SystemExit("--shuffled needs an L2 family (its pools carry the shuffle programs)")
    if select:
        raise SystemExit("--pool-select applies to saved L2 pools only")
    from crucible6.env.pool import WorldPool
    from crucible6.gen import families4 as F4
    seeds = F4.dev_seeds(family, n, tag=tag)
    pool = WorldPool.build(cfg, seeds, workers=workers, cache_dir=cache_dir or None, log=log)
    rec = {"n": len(pool), "tag": tag, "seed_rule": f"gen.families4.dev_seeds({family!r}, {n}, tag={tag!r})",
           "world_seeds": [int(s) for s in pool.seeds_used],
           "seeds_sha256": hashlib.sha256(json.dumps([int(s) for s in pool.seeds]).encode()).hexdigest(),
           "content_sha256": S.sha256_bytes(S.pool_bytes(pool))}
    return cfg, pool, rec


def init_from(run: str, cfg, PL, ls0):
    """Curriculum stage start: the final parameters of a finished run (`run`) with FRESH optimiser states, RNGs and
    update counters from `ls0` (this run's own init). The source learner is rebuilt from its meta.json; its header
    must match apart from the annealing horizon."""
    import jax
    run = Path(run)
    if not R.is_finished(run):
        raise SystemExit(f"--init-from {run}: not a finished run")
    m = json.loads((run / "meta.json").read_text())
    src = make_learner(cfg, m["arm"], m["seed"], m["planned_updates"], m["population"], m.get("hp_overrides", {}),
                       (m.get("prediction") or {}).get("window_stride", 1), m.get("sym_silence_bias", 0.0),
                       bool(m.get("count_bonus")))
    fin = (run / "final.msgpack").read_bytes()
    ls_src = src.load(fin)
    groups = []
    for g, gr in enumerate(ls0["groups"]):
        p = ls_src["groups"][g]["params"]
        if jax.tree_util.tree_structure(p) != jax.tree_util.tree_structure(gr["params"]):
            raise SystemExit("--init-from: the source learner's parameters differ in structure")
        groups.append(dict(gr, params=p, opt_state=PL.txs[g].init(p)))
    rec = {"run": str(run), "final_sha256": hashlib.sha256(fin).hexdigest(),
           "identity_sha256": hashlib.sha256((run / "identity.json").read_bytes()).hexdigest(),
           "source_family": m.get("family"), "source_arm": m["arm"], "source_updates": R.run_updates(run),
           "optimizer": "fresh (this run's init); params from the source's final.msgpack"}
    return dict(ls0, groups=groups), rec


def make_learner(cfg, arm: str, seed: int, updates: int, population: str, hp_over: dict, pred_stride: int = 1,
                 sym_silence_bias: float = 0.0, count_bonus: bool = False):
    """The run's PopLearner. sym_silence_bias: the declared initial bias of each symbol head's silence logit
    (EL_L2v2_proposal section 3: 20 = speech off); count_bonus: the declared episodic SimHash count bonus (D6-53)."""
    from crucible6.learn import PPOHParams, PopLearner, PopulationSpec
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    hp = PPOHParams(**dict(HP, **hp_over), anneal_updates=int(updates))
    pred = arm in ("predictive", "action_blind")
    return PopLearner(cfg, PopulationSpec(population), int(seed), hp=hp, sym_ent_coef=SYM_ENT,
                      sym_silence_bias=float(sym_silence_bias), count_bonus=bool(count_bonus),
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

    declared["fields"].update({"world": "pool index of the slot's world (training pool; bookkeeping, never a learner "
                                         "input)", "tick": "the world's episode tick at t"})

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
    cfg, pool, pool_rec = train_pool(a.family, a.n_train_worlds, a.pool_tag, a.workers, a.pool_cache,
                                     pool_dir=a.pool_dir, split=a.pool_split, shuffled=a.shuffled,
                                     select=a.pool_select)
    E = VecEnv(cfg, "jax", n_worlds=n_worlds // D, mode=a.signal, pool=pool, order="shuffle", horizon=cfg.horizon)
    fe = E.functional()
    if a.pred_stride != 1 and a.arm == "modelfree":
        raise SystemExit("--pred-stride applies to the prediction head (arms predictive / action_blind)")
    PL = make_learner(cfg, a.arm, a.seed, a.updates, a.population, hp_over, a.pred_stride, a.sym_silence_bias,
                      a.count_bonus)
    ls0, init_rec = PL.init(), None
    if a.init_from:
        ls0, init_rec = init_from(a.init_from, cfg, PL, ls0)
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
             "sym_silence_bias": float(a.sym_silence_bias),
             "count_bonus": PL.counter.declaration() if PL.counter is not None else None,
             "prediction": ({"coef": PRED["coef"], "horizons": list(PRED["horizons"]), "n_bins": PRED["n_bins"],
                             "action_blind": a.arm == "action_blind", "window_stride": int(a.pred_stride)}
                            if a.arm != "modelfree" else None),
             "transition_store": store.to_dict() if store else None, "learner_header": PL.header(),
             "train_pool": pool_rec, "shuffled_mechanism": bool(a.shuffled), "init_from": init_rec,
             "config": cfg_record(a.family, cfg), "code": code,
             "runtime": R.runtime_identity(), "start_update": 0}
    meta = {k: ident[k] for k in ("family", "arm", "signal", "seed", "population", "planned_updates", "stop",
                                  "n_worlds", "hp", "hp_overrides", "sym_ent_coef", "sym_silence_bias",
                                  "count_bonus", "prediction", "transition_store",
                                  "train_pool", "shuffled_mechanism", "init_from", "config", "devices",
                                  "worlds_per_device")}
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
        res = R.run_training(out, ident, meta, PL, init, train, state_of, ls0, jax.random.PRNGKey(int(a.seed)),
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
    ap.add_argument("--pool-tag", default=POOL_TAG, help="M4 families: dev-seed tag of the training pool")
    ap.add_argument("--pool-dir", default=L2_POOL_DIR, help="L2 families: directory of the saved development pools")
    ap.add_argument("--pool-split", default=L2_POOL_SPLIT, help="L2 families: pool name suffix (train)")
    ap.add_argument("--shuffled", action="store_true", help="shuffled-mechanism control: train on the shuffled pool "
                                                            "(L2 families)")
    ap.add_argument("--init-from", default="", help="curriculum stage: start from this finished run's final "
                                                    "parameters (fresh optimiser)")
    ap.add_argument("--pool-select", default="", help="L2 families: the v2 feasibility filter record (per-world "
                                                      "witness rows); train on the worlds it keeps")
    ap.add_argument("--sym-silence-bias", type=float, default=0.0,
                    help="declared initial bias of each symbol head's silence logit (EL_L2v2: 20 = speech off)")
    ap.add_argument("--count-bonus", action="store_true",
                    help="declared episodic SimHash count bonus (learn.count_bonus, D6-53 definition)")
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
