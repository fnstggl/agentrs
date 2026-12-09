#!/usr/bin/env python
"""WS-DIAG (Crucible 6 recovery round R1): why recurrent PPO fails on mixed Family A in the Phase 2 development pilot
(RECOVERY_DIRECTIVE section 23). DEVELOPMENT DIAGNOSTICS ONLY: nothing here is registered, nothing is confirmatory,
no number from this file is evidence of discovery or of intelligence.

    diag.py pools                                    # build the diagnostic training pools (evaluator records apart)
    diag.py train --run R --pool mixL --seed 0 --budget 3e6 [--ent 0.01 ...]   # one bounded, resumable PPO run
    diag.py evalrun --run R                          # instrumented frozen evaluation of a diagnostic run's checkpoints
    diag.py evalpilot --arm ppo --seed 0             # the same evaluation of WS-EXP's pilot checkpoints (READ-ONLY)
    diag.py status

Isolation. Learners receive only the v5 observation and the declared `intake` signal (the pilot's signal). The
training-time evaluator stream (which world a slot holds, its mechanism type, attributed manifestations) is computed
by an env.vecenv step observer and returned through learn.train.FusedTrainer's info_sink_keys, which never enters the
learner's batch (WS-LI design); mechanism records live in /workspace/crucible6-runs/diag/evaluator (0700) and only in
evaluator objects of this process.

WS-EXP's pilot directory /workspace/crucible6-runs/exp/phase2 is only READ (pools, run records, checkpoints); nothing
is ever written there.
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

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
if str(C6 / "src") not in sys.path:
    sys.path.insert(0, str(C6 / "src"))

ROOT = Path(os.environ.get("DIAG_ROOT", "/workspace/crucible6-runs/diag"))
EXP = Path("/workspace/crucible6-runs/exp/phase2")          # READ-ONLY (WS-EXP)
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
MODE = "intake"
N_SLOTS = 32
CHUNK = 10                                                   # PPO updates per jitted call (10 x 4096 slot-steps)
TARGETS = (100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)
# diagnostic training pools: name -> (A-mixed train dev seeds from `start`, n worlds, mechanism-type filter)
POOLS = {"mixL": (200, 3000, None), "int200": (200, 200, "intake"), "intL": (200, 3000, "intake"),
         "ign200": (200, 200, "ignition")}
EXP_SETS = ("train", "heldout", "novel", "familiar", "d3-fresh-intake", "d3-fresh-ignition", "d3-fresh-thermal",
            "d3-fresh-mixing", "d3-fresh-catalysis")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a) -> None:
    print(f"[{utc()}]", *a, flush=True)


def _jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jd))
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


# ================================================================================================ pools
def ws_of(pool, name):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "diag development set", "pool": name, "salt": "PUBLIC development seeds"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def exp_pool(name: str):
    """(pool, WorldSet, records) of a WS-EXP pilot pool, READ-ONLY, verified against WS-EXP's manifest."""
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    man = json.loads((EXP / "pools" / "manifest.json").read_text())
    if name == "familiar":
        pool, ws, recs = exp_pool("train")
        idx = man["pools"]["familiar"]["train_indices"]
        sub = ws.subset(idx)
        assert sub.content_sha256() == man["pools"]["familiar"]["content_sha256"]
        return None, sub, [recs[i] for i in idx]
    m = man["pools"][name]
    pool = WorldPool._load(disc.family_config(m["family"]), EXP / "pools", name)
    ws = ws_of(pool, name)
    if ws.content_sha256() != m["content_sha256"]:
        raise RuntimeError(f"WS-EXP pool {name}: content differs from its manifest")
    rp = EXP / "evaluator" / f"records-{name}.json"
    if sha256_file(rp) != m["records_sha256"]:
        raise RuntimeError(f"WS-EXP pool {name}: records differ from its manifest")
    return pool, ws, json.loads(rp.read_text())


def fast_load(cfg, d: Path, key: str):
    """env.pool.WorldPool._load without its O(worlds x files) key scan (identical result)."""
    from crucible6 import schema
    from crucible6.env.pool import WorldPool
    f, m = d / f"pool-{key}.npz", d / f"pool-{key}.json"
    if not (f.exists() and m.exists()):
        return None
    man = json.loads(m.read_text())
    z = np.load(f)
    groups = {}
    for k in z.files:
        pre, name = k.split("/", 1)
        groups.setdefault(pre, {})[name] = k
    params, states = [], []
    for i in range(len(man["seeds_requested"])):
        p = {nm: z[k] for nm, k in groups[f"p{i}"].items()}
        s = {nm: z[k] for nm, k in groups[f"s{i}"].items()}
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        params.append({nm: p[nm] for nm, _, _ in schema.param_fields(cfg, R, S)})
        states.append({nm: s[nm] for nm, _, _ in schema.state_fields(cfg)})
    return WorldPool(cfg, man["seeds_requested"], params, states, man["summaries"])


def my_pool(name: str):
    from crucible6.gen import disc
    man = json.loads((ROOT / "pools" / "manifest.json").read_text())["pools"][name]
    pool = fast_load(disc.family_config("A-mixed"), ROOT / "pools", name)
    ws = ws_of(pool, name)
    if ws.content_sha256() != man["content_sha256"]:
        raise RuntimeError(f"pool {name}: content differs from the manifest")
    rp = ROOT / "evaluator" / f"records-{name}.json"
    if sha256_file(rp) != man["records_sha256"]:
        raise RuntimeError(f"pool {name}: records differ from the manifest")
    return pool, ws, json.loads(rp.read_text())


def variant(name: str):
    """'<set>~relabel' (consistent species relabelling of params, state and record), '<set>~redraw' (agents moved to
    other free reachable cells with new headings), '<set>~nuis' (both; WS-DX's nuisance_set). Evaluator-side
    transforms of evaluation worlds (discovery.disc_variants); (None, WorldSet, records)."""
    from crucible6.discovery import disc_variants as DV
    from crucible6.discovery import worlds as WD
    base, kind = name.split("~")
    _, ws, recs = any_pool(base)
    if kind == "nuis":
        return (None,) + DV.nuisance_set(ws, recs)
    rng = DV._rng(ws, kind, 0)
    K = ws.cfg.chemistry.n_species
    P, S, R = [], [], []
    for p, st, rec in zip(ws.params, ws.states, recs):
        if kind == "relabel":
            perm = DV._perm(rng, K)
            p2, s2 = WD.relabel_species(ws.cfg, p, st, perm)
            P.append(p2)
            S.append(s2)
            R.append(DV.relabel_record(rec, perm))
        elif kind == "redraw":
            P.append(p)
            S.append(DV.agent_redraw_reachable(ws.cfg, p, st, rng))
            R.append(rec)
        else:
            raise ValueError(kind)
    return (None,) + DV._set(ws, P, S, R, kind)


def any_pool(name: str):
    if "~" in name:
        return variant(name)
    if "@" in name:                                       # "<pool>@<lo>-<hi>": worlds lo..hi-1 of a pool
        base, rg = name.split("@")
        lo, hi = (int(x) for x in rg.split("-"))
        pool, ws, recs = any_pool(base)
        from crucible6.env.pool import WorldPool
        idx = list(range(lo, min(hi, len(pool))))
        sub = WorldPool(pool.cfg, [pool.seeds[i] for i in idx], [pool.params[i] for i in idx],
                        [pool.states[i] for i in idx], [pool.summaries[i] for i in idx])
        return sub, ws_of(sub, name), [recs[i] for i in idx]
    if name.startswith("exp:"):
        return exp_pool(name[4:])
    if name == "tiny8":                                   # the first 8 worlds of the pilot's training pool
        pool, ws, recs = exp_pool("train")
        from crucible6.env.pool import WorldPool
        idx = list(range(8))
        sub = WorldPool(pool.cfg, [pool.seeds[i] for i in idx], [pool.params[i] for i in idx],
                        [pool.states[i] for i in idx], [pool.summaries[i] for i in idx])
        return sub, ws_of(sub, "tiny8"), [recs[i] for i in idx]
    return my_pool(name)


def cmd_pools(a) -> dict:
    from crucible6.env.pool import assert_disjoint, generator_source_hash
    from crucible6.gen import disc
    (ROOT / "pools").mkdir(parents=True, exist_ok=True)
    ev = private_dir(ROOT / "evaluator")
    manp = ROOT / "pools" / "manifest.json"
    man = json.loads(manp.read_text()) if manp.exists() else {
        "schema": "crucible6/diag-pools/v1", "development": True, "pools": {}}
    from crucible6.env.pool import WorldPool
    cfg = disc.family_config("A-mixed")
    for name, (start, n, mt) in POOLS.items():
        if a.only and name not in a.only.split(","):
            continue
        if (ROOT / "pools" / f"pool-{name}.npz").exists() and (ev / f"records-{name}.json").exists() \
                and name in man["pools"]:
            continue
        if mt is None:
            seeds = disc.dev_seeds("A-mixed", n, "train", start=start)
        else:
            want = MTYPES.index(mt)
            seeds, k = [], start
            while len(seeds) < n:
                block = disc.dev_seeds("A-mixed", 5 * n, "train", start=k)
                seeds += [s for s in block if int(s) % 5 == want]
                k += 5 * n
            seeds = seeds[:n]
        t0 = time.time()
        pool, recs = disc.build_pool("A-mixed", len(seeds), "train", workers=a.workers, seeds=seeds)
        pool._save(ROOT / "pools", name)
        disc.save_records(ev / f"records-{name}.json", recs)
        os.chmod(ev / f"records-{name}.json", 0o600)
        ws = ws_of(pool, name)
        man["pools"][name] = {"family": "A-mixed", "split": "train", "start": start, "n_worlds": len(ws),
                              "mtype_filter": mt, "seeds_requested": [int(s) for s in pool.seeds],
                              "content_sha256": ws.content_sha256(),
                              "pool_npz_sha256": sha256_file(ROOT / "pools" / f"pool-{name}.npz"),
                              "records_sha256": sha256_file(ev / f"records-{name}.json"),
                              "mtype_counts": {t: sum(r["mtype"] == t for r in recs) for t in MTYPES},
                              "built_utc": utc(), "build_s": time.time() - t0}
        log(f"pool {name}: {len(ws)} worlds in {time.time() - t0:.0f}s {man['pools'][name]['mtype_counts']}")
    # disjointness from every WS-EXP evaluation set (train-split pools may overlap one another and the pilot's train)
    evals = []
    for nm in ("heldout", "novel") + tuple(f"d3-{k}-{t}" for k in ("fresh", "novel") for t in MTYPES):
        evals.append(exp_pool(nm)[0])
    for name in man["pools"]:
        p = fast_load(cfg, ROOT / "pools", name)
        for e in evals:
            assert_disjoint(p, e)
    man["disjoint_from_exp_eval_sets"] = True
    man["generator_source_hash"] = generator_source_hash()
    atomic_json(manp, man)
    return man


# ================================================================================================ learners
def hp_with(**over):
    from crucible6.benchmarks.runner import L1_PPO
    from crucible6.learn.ppo_rnn import PPOHParams
    d = dict(L1_PPO)
    d.update({k: v for k, v in over.items() if v is not None})
    return PPOHParams(**d)


def make_learner(arm: str, cfg, seed: int, hp=None):
    if arm == "random":
        from crucible6.learners.baselines import RandomLearner
        return RandomLearner(cfg, seed)
    if arm == "frozen":
        from crucible6.learners.baselines import FrozenLearner
        return FrozenLearner(cfg, seed, hp=hp or hp_with())
    if arm == "ppo_eq":                           # WS-DIAG species-equivariant network (eqnet.py), diagnostic only
        sys.path.insert(0, str(HERE))
        import eqnet
        return eqnet.make_eq_classes()[1](cfg, seed, hp=hp or hp_with())
    from crucible6.learners.ppo_adapter import RecurrentPPO
    return RecurrentPPO(cfg, seed, hp=hp or hp_with())


# ================================================================================================ training
class TrainObserver:
    """EVALUATOR-SIDE step observer (env.vecenv): per tick the slot's pool world, the credited chemistry of each
    agent's own REACT, the attributed primary manifestation of the world's hidden law (disc_metric), actions, alive
    and last_ok. Returned through FusedTrainer info_sink_keys only (never in the learner's batch)."""

    def __init__(self, cfg, records):
        import jax.numpy as jnp
        from crucible6.discovery import disc_metric as DM
        self.cfg = cfg
        self.aux = {k: jnp.asarray(v) for k, v in DM.record_aux(records).items()}
        self.det = DM.attributed_detector(cfg)

    def init(self, B, A, P):
        return {}

    def __call__(self, st, ctx):
        import jax.numpy as jnp
        from crucible6.env.signals import intake_energy
        w = ctx["slot_world"]
        aux = {k: v[w] for k, v in self.aux.items()}
        s0, s1 = ctx["state"], ctx["next_state"]
        agents, trig, _ = self.det(ctx["params"], s0, s1, ctx["events"], aux)
        valid = ctx["valid"]
        rec = {"w": w.astype(jnp.int32), "cred": intake_energy(jnp, self.cfg, s0, s1).astype(jnp.int16),
               "caused": (agents & valid), "trig": trig, "act": ctx["actions"].astype(jnp.int8), "valid": valid,
               "ok": (s1["agent_last_ok"] > 0) & valid}
        return rec, st


def side_stats(side: dict, mt_of_world: np.ndarray, n_actions: int) -> dict:
    """Per mechanism type, over one chunk of the evaluator stream ([U, T, B(, A)] arrays)."""
    w = side["w"]                                             # [U, T, B]
    mt = mt_of_world[w]                                       # [U, T, B]
    valid = side["valid"].astype(bool)                        # [U, T, B, A]
    cred = side["cred"].astype(np.int64)
    out = {}
    for ti, t in enumerate(MTYPES):
        sel = (mt == ti)[..., None] & valid
        n = int(sel.sum())
        acts = side["act"].astype(np.int64)
        hist = np.bincount(acts[sel], minlength=n_actions)
        okh = np.bincount(acts[sel & side["ok"].astype(bool)], minlength=n_actions)
        out[t] = {"transitions": n, "rew_pos": int(((cred > 0) & sel).sum()), "rew_neg": int(((cred < 0) & sel).sum()),
                  "cred_sum": int(np.where(sel, cred, 0).sum()), "caused_ticks": int((side["caused"] & sel).sum()),
                  "world_trig_ticks": int((side["trig"] & (mt == ti)).sum()),
                  "act_hist": hist.tolist(), "ok_hist": okh.tolist()}
    return out


def run_dir(run: str) -> Path:
    return ROOT / "runs" / run


def cmd_train(a) -> dict:
    import jax
    from crucible6.env.vecenv import VecEnv
    from crucible6.learn.train import FusedTrainer
    d = run_dir(a.run)
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    stp = d / "state.json"
    st = json.loads(stp.read_text()) if stp.exists() else None
    if st and st["status"] == "completed":
        log(f"{a.run}: already completed")
        return st
    pool, ws, recs = any_pool(a.pool)
    cfg = pool.cfg
    over = dict(ent_coef=a.ent, lr=a.lr, gamma=a.gamma, gae_lambda=a.lam, hidden=a.hidden)
    if a.anneal:
        over.update(anneal_lr=True)
    hp = hp_with(**over)
    budget = int(float(a.budget))
    n_upd_est = budget // (hp.n_steps * N_SLOTS * cfg.n_agents) + 1
    if a.anneal:
        hp = hp_with(**dict(over, anneal_updates=int(n_upd_est / 0.96)))   # ~valid fraction: anneal over the run
    L = make_learner(a.arm, cfg, a.seed, hp=hp)
    seg = 0
    trans = 0
    if st:
        ck = st["checkpoints"][-1]
        blob = Path(ck["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == ck["sha256"]
        L.load_checkpoint(blob)
        trans, seg = int(ck["transitions"]), len(st["segments"])
    else:
        if a.init:                                  # start from given weights (e.g. the BC clone); fresh optimiser
            blob0 = Path(a.init).read_bytes()
            try:
                L0 = make_learner(a.arm, cfg, a.seed, hp=hp)
                L0.load_checkpoint(blob0)
            except ValueError:                      # weights saved under other hyperparameters (e.g. the BC clone
                L0 = make_learner(a.arm, cfg, a.seed)  # under L1_PPO); only the network params are taken
                L0.load_checkpoint(blob0)
            L.state = dict(L.state, params=L0.state["params"])
        st = {"schema": "crucible6/diag-run/v1", "run": a.run, "development": True, "pool": a.pool, "arm": a.arm,
              "init_from": (None if not a.init else {"path": a.init, "sha256": sha256_file(a.init)}),
              "pool_sha256": ws.content_sha256(), "seed": a.seed, "budget": budget, "hp": hp.to_dict(),
              "signal": MODE, "world_slots": N_SLOTS, "checkpoints": [], "segments": [], "argv": sys.argv[1:],
              "mtype_counts": {t: sum(r["mtype"] == t for r in recs) for t in MTYPES}}
        blob = L.save_checkpoint()
        p = d / "checkpoints" / "ckpt-000000000000.v5.msgpack"
        p.write_bytes(blob)
        st["checkpoints"].append({"transitions": 0, "updates": 0, "path": str(p),
                                  "sha256": hashlib.sha256(blob).hexdigest()})
    st["segments"].append({"started_utc": utc(), "pid": os.getpid(), "from_transitions": trans})
    st["status"] = "running"
    st["resume_command"] = (f"cd {C6} && PYTHONPATH=src CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu MKL_DYNAMIC=FALSE "
                            f"taskset -c {a.cpus} {sys.executable} experiments/diagnosis/phase2/diag.py "
                            + " ".join(sys.argv[1:]))
    atomic_json(stp, st)
    obs = TrainObserver(cfg, recs)
    mt_of_world = np.asarray([MTYPES.index(r["mtype"]) for r in recs], np.int64)
    fe = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle",
                step_observer=obs).functional()
    core = L.fused_core()
    tr = FusedTrainer(fe, core, chunk=CHUNK, info_sink_keys=("ev",))
    ls = L.state
    env_key = jax.random.PRNGKey(1000 + a.seed + 7919 * seg)
    rkey = jax.random.PRNGKey(2000 + a.seed + 7919 * seg)
    carry = None
    curve_f = open(d / "curve.jsonl", "a")
    targets = [t for t in TARGETS if t > trans and t < budget] + [budget]
    t0, c0 = time.time(), time.process_time()
    while trans < budget:
        ls, carry, rows = tr.run(ls, CHUNK, env_key, rkey, carry=carry)
        side = tr.last_side["ev"]
        n_new = int(np.asarray(side["valid"]).sum())
        trans += n_new
        ss = side_stats({k: np.asarray(v) for k, v in side.items()}, mt_of_world, fe.n_actions)
        keys = [k for k in rows[0] if k not in ("action_hist", "update", "agent_steps", "wall_s")]
        mean = {k: (float(np.mean([r[k] for r in rows if r[k] is not None]))
                    if any(r[k] is not None for r in rows) else None) for k in keys}
        curve_f.write(json.dumps({"transitions": trans, "updates": int(ls["n_updates"]), "wall_s": time.time() - t0,
                                  "cpu_s": time.process_time() - c0, "train": mean, "by_mtype": ss},
                                 default=_jd) + "\n")
        curve_f.flush()
        if trans >= targets[0]:
            while targets and trans >= targets[0]:
                targets.pop(0)
            L.state = ls
            blob = L.save_checkpoint()
            p = d / "checkpoints" / f"ckpt-{trans:012d}.v5.msgpack"
            p.write_bytes(blob)
            st["checkpoints"].append({"transitions": trans, "updates": int(ls["n_updates"]), "path": str(p),
                                      "sha256": hashlib.sha256(blob).hexdigest(), "utc": utc()})
            st["segments"][-1].update(wall_s=time.time() - t0, cpu_s=time.process_time() - c0, to_transitions=trans)
            atomic_json(stp, st)
            log(f"{a.run}: checkpoint at {trans:,} ({time.time() - t0:.0f}s, "
                f"{trans / max(time.time() - t0, 1e-9):.0f}/s incl. compile)")
    st["status"] = "completed"
    st["segments"][-1].update(ended_utc=utc(), wall_s=time.time() - t0, cpu_s=time.process_time() - c0,
                              to_transitions=trans)
    atomic_json(stp, st)
    curve_f.close()
    return st


# ================================================================================================ evaluation
def episode_fn_instrumented(cfg, core, T: int, detector):
    """discovery.rollout.episode_fn plus, per tick, the policy's entropy and its KL to a reference policy (the same
    architecture at reference params, e.g. the initial weights, run on the SAME observation stream with its own
    recurrent state). For a PPO core the action is categorical_sample(key, logits), exactly PPORNN.policy_step."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.discovery.rollout import _world_fns
    from crucible6.learn import nets
    obs_of, tick = _world_fns(cfg, detector)
    A = cfg.n_agents
    shapes = schema.obs_shapes(cfg)
    has_net = hasattr(core, "net")
    nA = schema.n_actions(cfg)

    def run(params, ref_params, world_params, world_states, key, aux):
        B = world_states["agent_alive"].shape[0]
        N = B * A

        def body(c, _):
            state, hidden, rhidden, key, first = c
            obs = obs_of(world_params, state)
            fo = {k: jnp.reshape(v, (N,) + tuple(shapes[k])) for k, v in obs.items()}
            key, k = jax.random.split(key)
            if has_net:
                hidden, logits, _ = core.apply(params, hidden, fo, first)
                action = nets.categorical_sample(k, logits)
                rhidden, rlogits, _ = core.apply(ref_params, rhidden, fo, first)
                lp, rlp = jax.nn.log_softmax(logits), jax.nn.log_softmax(rlogits)
                ent = -jnp.sum(jnp.exp(lp) * lp, -1)
                kl = jnp.sum(jnp.exp(lp) * (lp - rlp), -1)
            else:
                hidden, action, _, _ = core.policy_step(params, hidden, fo, first, k)
                ent = jnp.full((N,), jnp.log(float(nA)), jnp.float32)
                kl = jnp.zeros((N,), jnp.float32)
            act = jnp.reshape(action, (B, A)).astype(jnp.int32)
            s1, rec, world, chk = tick(world_params, state, act, aux)
            rec["ent"] = jnp.reshape(ent, (B, A)).astype(jnp.float32)
            rec["kl_ref"] = jnp.reshape(kl, (B, A)).astype(jnp.float32)
            return (s1, hidden, rhidden, key, jnp.zeros((N,), bool)), (rec, world, chk)

        c0 = (world_states, core.initial_hidden(N), core.initial_hidden(N), key, jnp.ones((N,), bool))
        _, (rec, world, chk) = jax.lax.scan(body, c0, None, int(T))
        return rec, world, {k: jnp.sum(v) for k, v in chk.items()}

    return jax.jit(run)


GROUPS = {"WAIT": [0], "MOVE": [1], "TURN": [2, 3], "GRASP": list(range(4, 10)), "RELEASE": list(range(10, 16)),
          "REACT": [16], "APPLY_HEAT": [17], "EMIT": [18, 19, 20, 21]}


def agent_metrics(rec: dict, world: dict, mt: np.ndarray, E: int, W: int, cost: np.ndarray) -> dict:
    """Per agent-episode values -> per world (mean over E episodes x agents alive at t=0) -> per type and overall."""
    v = rec["valid"].astype(bool)                                   # [T, B, A]
    act = rec["actions"].astype(np.int64)
    ok = rec["ok"].astype(bool) & v
    cred = np.where(v, rec["credited"], 0).astype(np.int64)
    T = v.shape[0]
    nA = 22
    oh = np.zeros(act.shape + (nA,), bool)
    np.put_along_axis(oh, act[..., None], True, axis=-1)
    ohv = oh & v[..., None]
    n = v.sum(0).astype(np.float64)                                 # [B, A] alive ticks
    hist = ohv.sum(0).astype(np.float64)                            # [B, A, nA]
    okh = (oh & ok[..., None]).sum(0).astype(np.float64)
    prev_act = np.concatenate([np.full((1,) + act.shape[1:], -1), act[:-1]], 0)
    prev_ok = np.concatenate([np.ones((1,) + act.shape[1:], bool), ok[:-1]], 0)
    rep_fail = (v & (act == prev_act) & ~ok & ~prev_ok).sum(0)
    heat_moved = np.where((act == 17) & ok, 8, 0)
    spent = np.where(v, 1 + cost[act] + heat_moved, 0).sum(0)
    carry = rec["carry_units"].astype(np.int64)
    react = (act == 16) & v
    a = {"ep_len": n, "survived": v[-1].astype(np.float64),
         "return": cred.sum(0) / 16.0, "rew_pos_events": ((cred > 0)).sum(0), "rew_neg_events": (cred < 0).sum(0),
         "caused": np.any(rec["disc_agents"].astype(bool) & v, 0).astype(np.float64),
         "caused_ticks": (rec["disc_agents"].astype(bool) & v).sum(0),
         "entropy": np.where(v, rec["ent"], 0).sum(0) / np.maximum(n, 1),
         "kl_ref": np.where(v, rec["kl_ref"], 0).sum(0) / np.maximum(n, 1),
         "fail_rate": (v & ~ok).sum(0) / np.maximum(n, 1), "rep_fail_rate": rep_fail / np.maximum(n, 1),
         "spent_per_tick": spent / np.maximum(n, 1),
         "react_tries": react.sum(0), "react_empty": (react & (carry == 0)).sum(0),
         "react_ok": (react & ok).sum(0), "grasp_ok": sum(okh[..., i] for i in GROUPS["GRASP"]),
         "heat_ok": okh[..., 17], "release_ok": sum(okh[..., i] for i in GROUPS["RELEASE"])}
    for g, ids in GROUPS.items():
        a[f"frac_{g}"] = hist[..., ids].sum(-1) / np.maximum(n, 1)
    m0 = v[0].reshape(E, W, -1)
    per_world = {}
    for k, val in a.items():
        val = np.asarray(val, np.float64).reshape(E, W, -1)
        per_world[k] = np.where(m0.any((0, 2)), (val * m0).sum((0, 2)) / np.maximum(m0.sum((0, 2)), 1), np.nan)
    per_world["world_trigger"] = np.any(world["disc_trigger"], 0).reshape(E, W).mean(0)
    hist_w = (hist * v[0][..., None]).reshape(E, W, -1, nA).sum((0, 2))          # [W, nA] action counts
    okh_w = (okh * v[0][..., None]).reshape(E, W, -1, nA).sum((0, 2))

    def agg(sel):
        r = {k: (float(np.nanmean(val[sel])) if sel.any() else None) for k, val in per_world.items()}
        h = hist_w[sel].sum(0)
        r["action_dist"] = (h / max(h.sum(), 1)).tolist()
        r["action_ok_rate"] = (okh_w[sel].sum(0) / np.maximum(h, 1)).tolist()
        r["n_worlds"] = int(sel.sum())
        return r
    return {"overall": agg(np.ones(W, bool)), "by_mtype": {t: agg(mt == t) for t in MTYPES},
            "per_world": {k: v.tolist() for k, v in per_world.items()}, "T": T}


_FN = {}


def evaluate(arm: str, cfg, seed: int, blob: bytes, ref_blob: bytes | None, ws, recs, episodes: int, label: str,
             T: int | None = None, hp=None) -> dict:
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import rollout as RO
    from crucible6.learners.interface import FrozenView
    L = make_learner(arm, cfg, seed, hp=hp)
    L.load_checkpoint(blob)
    before = L.knowledge_state()
    fv = FrozenView(L)
    core = fv.fused_core()
    params = core.policy_params(fv.state)
    if ref_blob is not None:
        R = make_learner(arm, cfg, seed, hp=hp)
        R.load_checkpoint(ref_blob)
        rparams = R.fused_core().policy_params(R.state)
    else:
        rparams = params
    T = int(T or cfg.horizon)
    key = (arm, json.dumps(core.hparams(), sort_keys=True), T)
    if key not in _FN:
        _FN[key] = episode_fn_instrumented(cfg, core, T, DM.attributed_detector(cfg))
    tiled = ws.tile(episodes) if episodes > 1 else ws
    pp, ps = tiled.padded()
    aux = {k: jnp.asarray(v) for k, v in DM.record_aux(recs * episodes).items()}
    rec, world, chk = jax.device_get(_FN[key](params, rparams, pp, ps, RO.policy_key(label), aux))
    fv.close()
    assert L.knowledge_state() == before, "evaluation changed the learner's knowledge state"
    rec = {k: np.asarray(v) for k, v in rec.items()}
    world = {k: np.asarray(v) for k, v in world.items()}
    if int(chk["credit_mismatch"]) or int(chk["ok_mismatch"]):
        raise RuntimeError(f"attribution cross-check failed: {chk}")
    mt = np.asarray([r["mtype"] for r in recs])
    out = agent_metrics(rec, world, mt, episodes, len(ws), np.asarray(schema.action_cost_table(cfg)))
    out["checks"] = {k: int(v) for k, v in chk.items()}
    out["episodes"] = episodes
    out["n_worlds"] = len(ws)
    return out, rec, world


def eval_ckpts(arm, cfg, seed, ckpts: list, sets: list, out_dir: Path, hp=None, tag="") -> list:
    """ckpts: [(transitions, path)], ascending; the first one is the reference (initial weights) for kl_ref."""
    ref_blob = Path(ckpts[0][1]).read_bytes() if arm != "random" else None
    rows = []
    for n, p in ckpts:
        outp = out_dir / f"eval-{n:012d}.json"
        if outp.exists():
            rows.append(json.loads(outp.read_text()))
            continue
        blob = Path(p).read_bytes()
        row = {"arm": arm, "seed": seed, "transitions": n, "checkpoint": str(p),
               "checkpoint_sha256": hashlib.sha256(blob).hexdigest(), "sets": {}, "development": True}
        t0 = time.time()
        for nm, ep in sets:
            _, ws, recs = any_pool(nm)
            # pilot sets use the pilot evaluator's action-sampling stream (common random numbers: identical actions
            # for an identical checkpoint, so the pilot's heldout numbers are reproduced exactly)
            label = (f"crucible6/phase2/eval/{nm[4:]}/{arm}/s{seed}" if nm.startswith("exp:")
                     else f"crucible6/diag/eval/{nm}/{arm}/s{seed}")
            res, _, _ = evaluate(arm, cfg, seed, blob, ref_blob, ws, recs, ep, label, hp=hp)
            row["sets"][nm] = res
        row["wall_s"] = time.time() - t0
        atomic_json(outp, row)
        o = row["sets"]
        log(f"{arm}{tag} s{seed} @{n:,}: " + " | ".join(
            f"{k}: ret {v['overall']['return']:.3f} caused {v['overall']['caused']:.3f} H {v['overall']['entropy']:.2f}"
            for k, v in o.items()))
        rows.append(row)
    return rows


DEFAULT_SETS = (("exp:heldout", 4), ("exp:train", 2))


def parse_sets(s):
    if not s:
        return list(DEFAULT_SETS)
    out = []
    for x in s.split(","):
        nm, ep = x.rsplit(":", 1) if x.count(":") >= 1 and x.rsplit(":", 1)[1].isdigit() else (x, "2")
        out.append((nm, int(ep)))
    return out


def cmd_evalpilot(a):
    """Instrumented frozen re-evaluation of WS-EXP's kept pilot checkpoints (READ-ONLY; results under diag/)."""
    run = f"{a.arm}-s{a.seed}"
    st = json.loads((EXP / "runs" / run / "state.json").read_text())
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    ck = [(int(c["agent_environment_transitions"]), c["path"], c["checkpoint_sha256"]) for c in st["checkpoints"]]
    want = {int(float(x)) for x in a.at.split(",")} if a.at else None
    sel = [c for c in ck if want is None or c[0] in want or any(abs(c[0] - w) <= 8192 for w in want)]
    if ck[0] not in sel:
        sel = [ck[0]] + sel
    for n, p, sha in sel:
        if sha256_file(p) != sha:
            raise RuntimeError(f"{p}: sha256 differs from WS-EXP's state")
    out_dir = ROOT / "evals" / f"pilot{a.tag}" / run
    return eval_ckpts(a.arm, cfg, a.seed, [(n, p) for n, p, _ in sel], parse_sets(a.sets), out_dir)


def cmd_evalrun(a):
    st = json.loads((run_dir(a.run) / "state.json").read_text())
    from crucible6.gen import disc
    from crucible6.learn.ppo_rnn import PPOHParams
    cfg = disc.family_config("A-mixed")
    hp = PPOHParams(**st["hp"])
    ck = [(int(c["transitions"]), c["path"]) for c in st["checkpoints"]]
    for c in st["checkpoints"]:
        if sha256_file(c["path"]) != c["sha256"]:
            raise RuntimeError(f"{c['path']}: sha256 differs")
    if a.at:
        want = [int(float(x)) for x in a.at.split(",")]
        ck = [ck[0]] + [c for c in ck[1:] if any(c[0] >= w and c[0] - w < 50_000 for w in want)] + \
            ([ck[-1]] if "last" in a.at else [])
    out_dir = ROOT / "evals" / f"runs{a.tag}" / a.run
    return eval_ckpts(st.get("arm", "ppo"), cfg, st["seed"], ck, parse_sets(a.sets), out_dir, hp=hp)


def cmd_traj(a):
    """Representative FAILURE trajectories for the Observatory (OBSERVATORY 5.1): evaluator-side discovery trajectory
    records (discovery.trajectory, header.json + trajectory.npz; the standard rollout engine, so no learner
    internals) of a pilot checkpoint (READ-ONLY) on a world set, one episode per world, written under
    /workspace/crucible6-runs/diag/trajectories/<id>/ (0700). The per-world summary lists, per world, whether any
    agent caused the primary manifestation, the credited chemistry and the episode lengths."""
    import jax.numpy as jnp
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import rollout as RO
    from crucible6.discovery import trajectory as TR
    from crucible6.gen import disc
    from crucible6.learners.interface import FrozenView
    cfg = disc.family_config("A-mixed")
    run = f"{a.arm}-s{a.seed}"
    if a.ckpt:                                       # a diagnostic checkpoint (diag run or BC clone)
        blob = Path(a.ckpt).read_bytes()
        run = a.name or Path(a.ckpt).parent.parent.name
        ck = {"agent_environment_transitions": int(float(a.at)), "checkpoint_sha256": hashlib.sha256(blob).hexdigest()}
    else:
        st = json.loads((EXP / "runs" / run / "state.json").read_text())
        ck = min(st["checkpoints"], key=lambda c: abs(int(c["agent_environment_transitions"]) - int(float(a.at))))
        blob = Path(ck["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == ck["checkpoint_sha256"]
    _, ws, recs = any_pool(a.set)
    L = make_learner(a.arm, cfg, a.seed)
    L.load_checkpoint(blob)
    fv = FrozenView(L)
    core = fv.fused_core()
    ep = RO.run_episode(cfg, core, core.policy_params(fv.state), ws,
                        RO.policy_key(f"crucible6/diag/traj/{a.set}/{run}"), detector=DM.attributed_detector(cfg),
                        aux={k: jnp.asarray(v) for k, v in DM.record_aux(recs).items()})
    fv.close()
    n = int(ck["agent_environment_transitions"])
    tid = f"{run}-{n}-{a.set.replace(':', '_')}"
    tr = TR.from_episode(ep, ws, run_id=(f"c6-phase2-dev-pilot-1/{run}" if not a.ckpt else f"ws-diag/{run}"),
                         learner_id=a.arm,
                         checkpoint={"id": ck["checkpoint_sha256"], "transitions": n}, source="evaluation")
    tr.header["label"] = "WS-DIAG representative failure trajectory (development; pilot checkpoint read-only)"
    d = TR.save(tr, ROOT / "trajectories" / tid)
    tot = ep.totals()
    alive0 = ep.rec["valid"][0].astype(bool)
    rows = []
    for w in range(len(ws)):
        rows.append({"world": w, "alias": ws.aliases[w], "mtype": recs[w]["mtype"],
                     "caused_any_agent": bool(tot["caused"][w][alive0[w]].any()),
                     "net_chem": [int(x) for x in tot["net_chem"][w]], "ep_len": [int(x) for x in tot["ep_len"][w]],
                     "react_tries": [int(x) for x in tot["react_tries"][w]],
                     "world_trigger_tick": (int(np.argmax(ep.world["disc_trigger"][:, w])) + 1)
                     if ep.world["disc_trigger"][:, w].any() else None})
    atomic_json(d / "summary.json", {"trajectory_id": tid, "checkpoint_sha256": ck["checkpoint_sha256"],
                                     "transitions": n, "set": a.set, "worlds": rows,
                                     "trajectory_npz_sha256": sha256_file(d / "trajectory.npz")})
    log(f"trajectory {tid}: {d}")


def event_delays(rec: dict, mt: np.ndarray, E: int) -> dict:
    """Trigger-to-effect delays per mechanism type (evaluator side), from one evaluation's per-tick records:
    * rewarded REACT (credited > 0): ticks since the agent's carry last became non-empty (its first successful GRASP
      of the load it REACTs) -- the span the declared signal's credit has to bridge;
    * attributed primary manifestation of a cell-firing law: ticks since the agent's first successful APPLY_HEAT in
      the episode (None when it never heated: metabolic-heat events)."""
    v = rec["valid"].astype(bool)
    act = rec["actions"]
    ok = rec["ok"].astype(bool) & v
    carry = rec["carry_units"].astype(np.int64)
    cred = np.where(v, rec["credited"], 0)
    caused = rec["disc_agents"].astype(bool) & v
    T, B, A = v.shape
    mtw = np.tile(mt, E)
    out = {t: {"react_delay": [], "fire_after_heat": [], "fire_without_heat": 0} for t in MTYPES}
    for b in range(B):
        t = str(mtw[b])
        for j in range(A):
            last_load, first_heat = None, None
            for k in range(T):
                if not v[k, b, j]:
                    break
                if k > 0 and carry[k, b, j] > 0 and carry[k - 1, b, j] == 0:
                    last_load = k
                if cred[k, b, j] > 0 and last_load is not None:
                    out[t]["react_delay"].append(k - last_load + 1)
                if act[k, b, j] == 17 and ok[k, b, j] and first_heat is None:
                    first_heat = k
                if caused[k, b, j]:
                    if first_heat is None:
                        out[t]["fire_without_heat"] += 1
                    else:
                        out[t]["fire_after_heat"].append(k - first_heat + 1)
    # in-context exploitation probe: after a REACT, is the agent's NEXT successful GRASP the same species as the last
    # one it grasped before that REACT? (rewarded REACT vs unrewarded REACT with a load); and P(a second rewarded
    # REACT in the episode | a first one)
    rep = {t: {"after_rewarded": [0, 0], "after_unrewarded": [0, 0], "eps_with_reward": 0, "eps_with_2": 0}
           for t in MTYPES}
    for b in range(B):
        t = str(mtw[b])
        for j in range(A):
            last_sp, pending, n_rew = None, None, 0
            for k in range(T):
                if not v[k, b, j]:
                    break
                ak = int(act[k, b, j])
                if 4 <= ak < 10 and ok[k, b, j]:
                    if pending is not None:
                        rep[t][pending[0]][0] += int(ak - 4 == pending[1])
                        rep[t][pending[0]][1] += 1
                        pending = None
                    last_sp = ak - 4
                if ak == 16 and ok[k, b, j] and last_sp is not None:
                    pending = ("after_rewarded" if cred[k, b, j] > 0 else "after_unrewarded", last_sp)
                if cred[k, b, j] > 0:
                    n_rew += 1
            rep[t]["eps_with_reward"] += int(n_rew >= 1)
            rep[t]["eps_with_2"] += int(n_rew >= 2)
    res = {}
    for t, d in out.items():
        rd, fh = np.asarray(d["react_delay"]), np.asarray(d["fire_after_heat"])
        r = rep[t]
        res.setdefault(t, {})["same_species_regrasp"] = {
            k: (r[k][0] / r[k][1] if r[k][1] else None, r[k][1]) for k in ("after_rewarded", "after_unrewarded")}
        res[t]["p_second_reward_given_first"] = (r["eps_with_2"] / r["eps_with_reward"]
                                                 if r["eps_with_reward"] else None, r["eps_with_reward"])
        res[t].update({"rewarded_reacts": int(len(rd)), "react_delay_median": float(np.median(rd)) if len(rd) else None,
                  "react_delay_p90": float(np.percentile(rd, 90)) if len(rd) else None,
                  "caused_ticks_after_heat": int(len(fh)),
                  "fire_after_first_heat_median": float(np.median(fh)) if len(fh) else None,
                  "caused_ticks_without_any_heat": int(d["fire_without_heat"])})
    return res


def cmd_delays(a):
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    out = {}
    for spec in a.ckpts.split(","):
        arm, seed, at = spec.split(":")
        run = f"{arm}-s{seed}"
        st = json.loads((EXP / "runs" / run / "state.json").read_text())
        ck = min(st["checkpoints"], key=lambda c: abs(int(c["agent_environment_transitions"]) - int(float(at))))
        blob = Path(ck["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == ck["checkpoint_sha256"]
        for nm, ep in parse_sets(a.sets):
            _, ws, recs = any_pool(nm)
            _, rec, _ = evaluate(arm, cfg, int(seed), blob, None if arm == "random" else blob, ws, recs, ep,
                                 f"crucible6/diag/delays/{nm}/{arm}/s{seed}")
            out[f"{run}@{ck['agent_environment_transitions']}|{nm}"] = event_delays(
                rec, np.asarray([r["mtype"] for r in recs]), ep)
            log(f"delays {run} {nm}: " + json.dumps({t: (v["rewarded_reacts"], v["react_delay_median"])
                                                     for t, v in list(out.values())[-1].items()}))
    atomic_json(ROOT / "evals" / "delays.json", out)


class ReflexPolicy:
    """FEASIBILITY REFERENCE (scripted; never evidence of learning): a memoryless, type-blind, observation-only
    sensorimotor rule, as a learn.base-style functional policy for discovery.rollout. Per agent and tick, from its own
    v5 observation only (front-cell matter channels, carry_k, last action one-hot, last_ok):
      1. last action REACT failed and something is carried -> RELEASE the most-carried species (drop a non-reactant);
      2. last action was a RELEASE -> TURN_R (step away from what was just dropped);
      3. the front cell holds matter and the carry is below 2 units -> GRASP the most abundant front species;
      4. carrying anything -> REACT;
      5. otherwise a random walk (MOVE 1/2, TURN_L 1/4, TURN_R 1/4).
    It never reads the world's type, laws, species roles or any evaluator record."""

    def __init__(self, cfg):
        from crucible6 import schema
        g = schema.obs_grid_channels(cfg)
        v = schema.obs_vec_fields(cfg)
        K = cfg.chemistry.n_species
        self.K = K
        self.mi = [g.index(f"matter_{k}") for k in range(K)]
        self.ci = [v.index(f"carry_{k}") for k in range(K)]
        self.cti = v.index("carry_total")
        self.la = [v.index(f"last_action_{i}") for i in range(schema.n_actions(cfg))]
        self.oki = v.index("last_ok")
        self.c = cfg.view // 2
        self.react, self.n_act = schema.a_react(cfg), schema.n_actions(cfg)
        self.two_units = 2.0 / float(cfg.carry_cap)                                  # carry_k = units / carry_cap

    def initial_hidden(self, n):
        import jax.numpy as jnp
        return jnp.zeros((n, 1), jnp.float32)

    def policy_step(self, params, hidden, obs, first, key):
        import jax
        import jax.numpy as jnp
        g, v = obs["grid"], obs["vec"]
        front = g[:, self.c - 1, self.c, :][:, jnp.asarray(self.mi)]              # [N, K] log-compressed units
        carry = v[:, jnp.asarray(self.ci)]
        carrying = v[:, self.cti] > 0
        last = jnp.argmax(v[:, jnp.asarray(self.la)], -1)
        last_any = jnp.max(v[:, jnp.asarray(self.la)], -1) > 0
        ok = v[:, self.oki] > 0.5
        K = self.K
        grasp = 4 + jnp.argmax(front, -1)
        release = 4 + K + jnp.argmax(carry, -1)
        u = jax.random.uniform(key, (g.shape[0],))
        walk = jnp.where(u < 0.5, 1, jnp.where(u < 0.75, 2, 3))
        can_grasp = (jnp.max(front, -1) > 0) & (jnp.sum(carry, -1) < self.two_units - 1e-6)
        a = walk
        a = jnp.where(carrying, self.react, a)
        a = jnp.where(can_grasp, grasp, a)
        just_released = last_any & (last >= 4 + K) & (last < 4 + 2 * K)
        a = jnp.where(just_released, 3, a)
        failed_react = last_any & (last == self.react) & ~ok & carrying
        a = jnp.where(failed_react, release, a)
        a = a.astype(jnp.int32)
        return hidden, a, jnp.zeros(a.shape, jnp.float32), jnp.zeros(a.shape, jnp.float32)


def cmd_reflex(a):
    """Evaluate ReflexPolicy (and its WAIT-for-REACT ablation) on world sets with the pilot's metric."""
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import rollout as RO
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    pol = ReflexPolicy(cfg)
    out = {"label": "scripted memoryless type-blind reflex: FEASIBILITY REFERENCE, development", "sets": {}}
    for nm, ep in parse_sets(a.sets):
        _, ws, recs = any_pool(nm)
        tiled = ws.tile(ep) if ep > 1 else ws
        aux = {k: jnp.asarray(v) for k, v in DM.record_aux(recs * ep).items()}
        e = RO.run_episode(cfg, pol, {}, tiled, RO.policy_key(f"crucible6/diag/reflex/{nm}"),
                           detector=DM.attributed_detector(cfg), aux=aux)
        rec = dict(e.rec)
        rec["ent"] = np.zeros(rec["valid"].shape, np.float32)
        rec["kl_ref"] = np.zeros(rec["valid"].shape, np.float32)
        res = agent_metrics(rec, e.world, np.asarray([r["mtype"] for r in recs]), ep, len(ws),
                            np.asarray(schema.action_cost_table(cfg)))
        out["sets"][nm] = res
        log(f"reflex {nm}: ret {res['overall']['return']:.3f} caused " +
            json.dumps({t: round(res["by_mtype"][t]["caused"], 3) for t in MTYPES
                        if res["by_mtype"][t]["caused"] is not None}))
    atomic_json(ROOT / "evals" / "reflex.json", out)


def cmd_reflexdata(a):
    """Behaviour-cloning data from the memoryless reflex (FEASIBILITY REFERENCE): both agents act, one episode per
    world; per agent-episode the packed v5 observation and action stream (bc.py data format)."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import rollout as RO
    from crucible6.discovery.rollout import _world_fns
    from crucible6.gen import disc
    cfg = disc.family_config("A-mixed")
    pol = ReflexPolicy(cfg)
    _, ws, recs = any_pool(a.pool)
    obs_of, tick = _world_fns(cfg, DM.attributed_detector(cfg))
    A = cfg.n_agents
    sh = schema.obs_shapes(cfg)

    def run(world_params, world_states, key, aux):
        B = world_states["agent_alive"].shape[0]
        N = B * A

        def body(c, _):
            state, hidden, key = c
            obs = obs_of(world_params, state)
            fo = {k: jnp.reshape(v, (N,) + tuple(sh[k])) for k, v in obs.items()}
            key, k = jax.random.split(key)
            hidden, action, _, _ = pol.policy_step({}, hidden, fo, None, k)
            act = jnp.reshape(action, (B, A)).astype(jnp.int32)
            s1, rec, world, chk = tick(world_params, state, act, aux)
            return (s1, hidden, key), (fo["grid"].astype(jnp.float16), fo["vec"].astype(jnp.float16), action,
                                       rec["valid"].reshape(N), rec["disc_agents"].reshape(N))
        _, out = jax.lax.scan(body, (world_states, pol.initial_hidden(N), key), None, cfg.horizon)
        return out
    G, V, ACT, M, C = [], [], [], [], []
    bs = 250
    fn = jax.jit(run)
    for lo in range(0, len(ws), bs):
        idx = list(range(lo, min(lo + bs, len(ws))))
        sub = ws.subset(idx)
        pp, ps = sub.padded()
        aux = {k: jnp.asarray(v) for k, v in DM.record_aux([recs[i] for i in idx]).items()}
        g, v, ac, m, c = (np.asarray(x) for x in jax.device_get(fn(pp, ps, RO.policy_key(f"diag/reflexdata/{lo}"),
                                                                       aux)))
        G.append(np.swapaxes(g, 0, 1))
        V.append(np.swapaxes(v, 0, 1))
        ACT.append(np.swapaxes(ac, 0, 1).astype(np.int8))
        M.append(np.swapaxes(m, 0, 1))
        C.append(np.swapaxes(c, 0, 1))
        log(f"reflexdata {a.pool}: worlds {lo}-{idx[-1]}")
    G, V, ACT, M, C = (np.concatenate(x, 0) for x in (G, V, ACT, M, C))
    out = ROOT / "bc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "data.npz", grid=G, vec=V, act=ACT, mask=M)
    meta = [{"world": n // A, "slot": n % A, "mtype": recs[n // A]["mtype"], "caused": bool(C[n][M[n]].any()),
             "ticks": int(M[n].sum())} for n in range(len(ACT))]
    atomic_json(out / "meta.json", {"pool": a.pool, "episodes": meta, "data_sha256": sha256_file(out / "data.npz"),
                                    "label": "memoryless reflex (FEASIBILITY REFERENCE), both agents act; development"})
    log(f"reflexdata {a.pool}: {len(ACT)} agent-episodes, {int(M.sum()):,} steps")


def cmd_status(a):
    out = {}
    for d in sorted((ROOT / "runs").glob("*")):
        st = json.loads((d / "state.json").read_text())
        out[d.name] = {"status": st["status"], "transitions": st["checkpoints"][-1]["transitions"],
                       "pool": st["pool"], "hp": {k: st["hp"][k] for k in ("ent_coef", "lr", "gamma", "gae_lambda")}}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", default=None)
    p = sub.add_parser("train")
    p.add_argument("--run", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", default="3e6")
    p.add_argument("--ent", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--anneal", action="store_true")
    p.add_argument("--arm", default="ppo", choices=("ppo", "ppo_eq"))
    p.add_argument("--init", default=None)
    p.add_argument("--cpus", default="28-29,84-85")
    p = sub.add_parser("evalpilot")
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--at", default=None)
    p.add_argument("--sets", default=None)
    p.add_argument("--tag", default="")
    p = sub.add_parser("evalrun")
    p.add_argument("--run", required=True)
    p.add_argument("--at", default=None)
    p.add_argument("--sets", default=None)
    p.add_argument("--tag", default="")
    p = sub.add_parser("delays")
    p.add_argument("--ckpts", required=True)
    p.add_argument("--sets", default="exp:heldout:4,exp:train:2")
    p = sub.add_parser("reflex")
    p.add_argument("--sets", default="exp:heldout:4,exp:train:2")
    p = sub.add_parser("reflexdata")
    p.add_argument("--pool", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("traj")
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--at", required=True)
    p.add_argument("--set", default="exp:heldout")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--name", default=None)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    return {"pools": cmd_pools, "train": cmd_train, "evalpilot": cmd_evalpilot, "evalrun": cmd_evalrun,
            "traj": cmd_traj, "delays": cmd_delays, "reflex": cmd_reflex, "reflexdata": cmd_reflexdata,
            "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
