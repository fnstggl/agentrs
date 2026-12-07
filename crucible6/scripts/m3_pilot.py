#!/usr/bin/env python
"""M3 learning pilots toward L3 (workstream EL): VALIDATION worlds only; never evidence; no sealed set.

    m3_pilot.py train --family F2_assay_novice --level 0 --arm channel --seed 0 --updates 1700 --out DIR
    m3_pilot.py eval  --run DIR [--ckpt final] [--episodes 2]
    m3_pilot.py trackd --family ... --level 0 --n-worlds 16 --out DIR

Arms (training): channel (independent PopLearner, intact delivery; C0), nochannel (independent, receivers always get
silence: VecEnv deliver="ablated", same world, action and observation spaces; the matched-compute no-channel training
C5), shared (one shared policy, intact delivery; report-only, contract 6 / ruling M10). Evaluation on the family /
level VALIDATION pool (m3_families), every world, `episodes` policy-sampling repeats: the trained policy under C0
intact, C1 ablated, C2 shuffled (each world's sent streams from another world of the same repeat: a seeded
derangement), C3 random (each non-silent sent frame replaced by an i.i.d. draw from the pooled marginal of non-silent
frames of the C0 evaluation), plus the initial (frozen) policy and a uniform random policy under C0. Outcome Y = team
net chemical energy per world episode (sum over agents of env.signals.intake_energy over the world's first
episode). Communication read-outs: H(M) and I(M; Z) with permutation nulls for the registered pilot meanings
(m3_families.fuel_species / fuel_direction), CIC (Lowe et al. 2019) through PopLearner.policy_dist and the
evaluator-side hook env.intervention.counterfactual_obs (evalx.comm.causal.cic), speaker consistency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_families as MF  # noqa: E402

RUNS = Path("/workspace/crucible6-runs/m3-pilots")
POOLS = RUNS / "pools"
N_TRAIN, N_VAL = 256, 64
HP = dict(lr=3e-4, anneal_lr=True, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.05, vf_coef=0.5,
          max_grad_norm=0.5, update_epochs=2, n_minibatches=4, n_steps=64, hidden=128, conv_channels=8, vec_hidden=64,
          head_gain=0.01)
SYM_ENT = 0.005
N_WORLDS = 64
RECORD_EVERY = 16


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_sums(d: Path):
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(d.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def tree_hash(sub: str = "crucible6") -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", f"HEAD:{sub}"], text=True).strip()
    except Exception:
        return "unknown"


POOL_SIZES = {"L1i": (1024, 128), "L1i-r": (1024, 128)}   # (train, validation) per level; L0-L2 pilots used (256, 64)


def pool_sizes(level):
    return POOL_SIZES.get(MF.norm_level(level), (N_TRAIN, N_VAL))


RECORDS = HERE.parent / "docs/status/EL_M3_pools.json"


def recorded_pool(family, level, role, n):
    """The cached pool whose content hash equals the one recorded in EL_M3_pools.json (m3_pools.py) for this
    family / level / role / size, or None. Pools are taken by their recorded CONTENT hash, so an unrelated change of
    the generator package (which changes generator_source_hash and hence the build cache key) never triggers a
    silent rebuild of the worlds a pilot was trained or evaluated on."""
    from crucible6.evalx import l1a2_sealed as S
    from crucible6.env.pool import WorldPool
    if not RECORDS.exists():
        return None
    rec = json.loads(RECORDS.read_text())["pools"].get(f"{family}/L{MF.norm_level(level)}/{role}/{n}")
    if rec is None:
        return None
    cfg = MF.pilot_cfg(family, level)
    for m in sorted(POOLS.glob("pool-*.json")):
        man = json.loads(m.read_text())
        if len(man.get("seeds_requested", [])) != n or S.seed_commitment(man["seeds_requested"]) != rec["seeds_sha256"]:
            continue
        pool = WorldPool._load(cfg, POOLS, m.stem[len("pool-"):])
        if pool is not None and S.sha256_bytes(S.pool_bytes(pool)) == rec["pool_sha256"]:
            return pool
    return None


def pools(family, level, val=True, workers=8, train=True, n_train=None):
    nt, nv = pool_sizes(level)
    nt = int(n_train) if n_train else nt
    if MF.is_l1i(level):                                   # recorded pools (content hash), never rebuilt silently
        full = pool_sizes(level)[0]
        if train and nt < full:                            # the FIRST nt worlds of the recorded training pool
            tr = recorded_pool(family, level, "train", full)
            tr = None if tr is None else _subpool(tr, nt)
            va = recorded_pool(family, level, "validation", nv) if val else None
            if tr is None or (val and va is None):
                raise RuntimeError(f"recorded {family} {level} pool not found in {POOLS} (or content hash differs)")
            return tr, va
        tr = recorded_pool(family, level, "train", nt) if train else None
        va = recorded_pool(family, level, "validation", nv) if val else None
        if (train and tr is None) or (val and va is None):
            raise RuntimeError(f"recorded {family} {level} pool not found in {POOLS} (or content hash differs)")
        return tr, va
    rtr = recorded_pool(family, level, "train", nt) if train else None      # recorded pools first (content hash)
    rva = recorded_pool(family, level, "validation", nv) if val else None
    if (not train or rtr is not None) and (not val or rva is not None):
        return rtr, rva
    tr = MF.build_pool(family, level, MF.train_seeds(family, level, 40 * nt), nt, workers, POOLS)
    va = MF.build_pool(family, level, MF.validation_seeds(family, level, 40 * nv), nv, workers, POOLS) if val else None
    return tr, va


def _subpool(pool, n: int):
    from crucible6.env.pool import WorldPool
    return WorldPool(pool.cfg, list(pool.seeds[:n]), list(pool.params[:n]), list(pool.states[:n]),
                     list(pool.summaries[:n]) if pool.summaries else [])


def learner(cfg, arm, seed, n_updates, silence_bias=0.0, count_bonus=False):
    from crucible6.learn import PPOHParams, PopLearner, PopulationSpec
    hp = PPOHParams(**HP, anneal_updates=int(n_updates))
    spec = PopulationSpec("shared" if arm == "shared" else "independent")
    return PopLearner(cfg, spec, int(seed), hp=hp, sym_ent_coef=SYM_ENT, sym_silence_bias=float(silence_bias),
                      count_bonus=bool(count_bonus))


# ------------------------------------------------------------------ training

DIAGNOSTIC_FLAGS = ("--diagnostic-privileged",)      # scripts/m3_bc_diagnostic.py only (lead D6-58, isolation)


class RefusedDiagnostic(RuntimeError):
    """A diagnostic-only run or flag (the M3 behaviour-cloning capacity diagnostic) reached a registered path."""


def _run_updates(run: Path):
    import m3_resume
    return m3_resume.run_updates(run)


def refuse_diagnostic(m: dict, where: str) -> None:
    """Registered train / eval paths (train --continue-finished, evaluate_run and hence m3_l3_score) refuse every run labelled
    diagnostic-only: the BC clones, their data and weights never initialise, warm-start or distil into a Track A
    learner and are never an L-test arm (lead D6-58)."""
    if m.get("diagnostic_only") or m.get("privileged_inputs"):
        raise RefusedDiagnostic(f"{where}: refused, run is labelled {m.get('label', 'diagnostic only')!r}; registered "
                                "train / eval paths never load diagnostic runs")


def learner_from_meta(cfg, m: dict):
    """The learner a recorded run was built with. Its checkpoint header declares every construction option, so a
    checkpoint loads only into the same construction. Rebuilding it does not make evaluation use any training-only
    option: evaluation acts through make_pop_act, which reads the parameters and nothing else (tests/
    test_learn_count_bonus.py::test_acting_does_not_depend_on_the_bonus). Diagnostic-only runs are refused."""
    refuse_diagnostic(m, "learner_from_meta")
    return learner(cfg, m["arm"], m["seed"], m["planned_updates"], m.get("silence_bias", 0.0),
                   m.get("count_bonus", False))

def train_identity(a, cfg, tr, PL, start: int, source: dict | None) -> tuple[dict, dict]:
    """R2 identity (every field that determines the run's bytes; never the E12 kill variable) and meta.json."""
    import m3_resume as R
    from crucible6.evalx import l1a2_sealed as _S
    D = int(a.devices)
    stop = min(a.updates, a.stop_at) if a.stop_at else a.updates
    pool = {"n": len(tr), "seeds_sha256": hashlib.sha256(json.dumps(tr.seeds).encode()).hexdigest(),
            "content_sha256": _S.sha256_bytes(_S.pool_bytes(tr))}
    code = {"src": tree_hash("crucible6/src"), "scripts": tree_hash("crucible6/scripts"), **dirty_digest()}
    ident = {"format": "m3_pilot.train/R2", "family": a.family, "level": a.level, "arm": a.arm, "signal": a.signal,
             "seed": a.seed, "planned_updates": a.updates, "stop": stop, "chunk": a.chunk, "ckpt_every": a.ckpt_every,
             "silence_bias": a.silence_bias, "count_bonus": bool(a.count_bonus),
             "count_bonus_declaration": PL.counter.declaration() if PL.counter is not None else None,
             "devices": D, "worlds_per_device": N_WORLDS // D, "n_worlds": N_WORLDS, "hp": HP, "sym_ent_coef": SYM_ENT,
             "deliver": "ablated" if a.arm == "nochannel" else "intact", "learner_header": PL.header(),
             "train_pool": pool, "config": MF.cfg_record(a.family, a.level), "code": code,
             "runtime": R.runtime_identity(), "continue_finished": source, "start_update": start}
    meta = {"family": a.family, "level": a.level, "arm": a.arm, "signal": a.signal, "seed": a.seed,
            "planned_updates": a.updates, "stop": stop, "n_worlds": N_WORLDS, "hp": HP, "sym_ent_coef": SYM_ENT,
            "agent_steps_per_update": N_WORLDS * cfg.n_agents * HP["n_steps"], "config": MF.cfg_record(a.family, a.level),
            "train_pool": pool, "population": PL.declared_priors()["population"], "param_count": PL.param_count(),
            "trees": {"src": code["src"], "scripts": code["scripts"]}, "deliver": ident["deliver"],
            "silence_bias": a.silence_bias, "continued_from": source, "resumed_at_update": start, "devices": D,
            "worlds_per_device": N_WORLDS // D, "count_bonus": bool(a.count_bonus),
            "count_bonus_declaration": ident["count_bonus_declaration"], "format": "R2 (m3_resume)"}
    return ident, meta


def dirty_digest() -> dict:
    """Whether crucible6/src or crucible6/scripts differ from HEAD, and a digest of the difference (so a resume
    after an uncommitted code edit is refused)."""
    try:
        st = subprocess.check_output(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=all", "--",
                                      "../src", "."], text=True)
        st = "\n".join(ln for ln in st.splitlines() if "__pycache__" not in ln)
        diff = subprocess.check_output(["git", "-C", str(HERE), "diff", "HEAD", "--", "../src", "."], text=True)
        h = hashlib.sha256((st + "\n" + diff).encode())
        for ln in st.splitlines():
            if ln.startswith("??"):
                f = (HERE / ".." / ".." / ln[3:]).resolve()
                if f.is_file():
                    h.update(f.read_bytes())
        return {"dirty": bool(st.strip()), "dirty_sha256": h.hexdigest() if st.strip() else None}
    except Exception:                                    # noqa: BLE001
        return {"dirty": None, "dirty_sha256": None}


def cmd_train(a):
    """Train with R2 crash resume (m3_resume): re-invoking the identical command resumes a killed run from its
    newest committed checkpoint and reproduces the uninterrupted run byte for byte (E12/v2)."""
    import m3_resume as R
    if a.resume:
        raise SystemExit("m3_pilot train: --resume was renamed --continue-finished (a DIAGNOSTIC continuation of a "
                         "FINISHED run with a fresh environment, not reproducible). To resume an interrupted run, "
                         "re-run the identical command.")
    source = None
    if a.continue_finished:
        src = Path(a.continue_finished)
        sm = json.loads((src / "meta.json").read_text())
        refuse_diagnostic(sm, "train --continue-finished")
        if not R.is_finished(src):
            raise SystemExit(f"m3_pilot train --continue-finished: {src} is not a finished run (no complete run "
                             "record and final.msgpack); an interrupted run is resumed by re-running its own command")
    import jax
    from crucible6.env import VecEnv
    from crucible6.learn import make_pop_train, unreplicate
    out = Path(a.out)
    cfg = MF.pilot_cfg(a.family, a.level)
    tr, _ = pools(a.family, a.level, val=False, n_train=a.n_train_worlds)
    D = int(a.devices)
    if N_WORLDS % D:
        raise ValueError(f"{N_WORLDS} worlds do not split over {D} devices")
    E = VecEnv(cfg, "jax", n_worlds=N_WORLDS // D, mode=a.signal, pool=tr, order="shuffle", horizon=cfg.horizon,
               deliver="ablated" if a.arm == "nochannel" else "intact")
    fe = E.functional()
    PL = learner(cfg, a.arm, a.seed, a.updates, a.silence_bias, a.count_bonus)
    ls0 = PL.init()
    start = 0
    if a.continue_finished:                      # diagnostic continuation: params + optimiser state of a finished run
        src = Path(a.continue_finished)
        sm = json.loads((src / "meta.json").read_text())
        old = learner_from_meta(cfg, sm)
        fin = (src / "final.msgpack").read_bytes()
        ls_r = old.load(fin)
        start = int(R.run_updates(src))
        source = {"run": str(src), "final_sha256": hashlib.sha256(fin).hexdigest(), "updates_run": start}
        ls0 = {"groups": ls_r["groups"], "hidden": ls0["hidden"]}
    ident, meta = train_identity(a, cfg, tr, PL, start, source)
    init, train = make_pop_train(fe, PL, n_steps=HP["n_steps"], n_devices=D)
    state_of = (lambda c: c["ls"]) if D == 1 else (lambda c: unreplicate(c))  # noqa: E731
    stop = ident["stop"]
    try:
        res = R.run_training(out, ident, meta, PL, init, train, state_of, ls0,
                             jax.random.PRNGKey(int(a.seed) + 7919 * start), stop, int(a.chunk), int(a.ckpt_every),
                             n_devices=D, start=start, deadline=a.deadline)
    except R.RefusedResume as ex:
        print(f"REFUSED: {ex}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    print(json.dumps(res), flush=True)


# ------------------------------------------------------------------ evaluation
def make_eval(cfg, pool, PL, n_rec_blocks):
    """Jitted evaluation of one policy over every pool world (one world slot each), horizon ticks, with a delivery
    condition. Returns per-world team chem over the first world episode, per-agent survival, comm logs and the
    records (states + recurrent states) every RECORD_EVERY ticks for the CIC hook."""
    import jax
    import jax.numpy as jnp
    from crucible6.env.vecenv import make_functional_v3
    from crucible6.learn.pop import make_pop_act
    W, A, T = len(pool), cfg.n_agents, cfg.horizon
    fe = make_functional_v3(cfg, pool, W, "team_intake", T, order="sequential")
    from crucible6 import schema
    Bo = schema.obs_bandwidth(cfg)
    S = int(cfg.n_symbols)
    act, _ = make_pop_act(PL, W) if PL is not None else (None, None)
    n_act = fe.n_actions
    Bw = fe.utter_bandwidth

    def frames_fn(cond, t, streams, perm, logp_marg, key):
        if cond == "C0":
            return None
        if cond == "C1":
            return lambda sent: jnp.zeros((W, A, A, Bo), jnp.int32)
        if cond == "C2":
            return lambda sent: jnp.broadcast_to(streams[t][perm][:, None], (W, A, A, Bo)).astype(jnp.int32)
        # C3: each non-silent sent frame -> i.i.d. draw from the pooled non-silent marginal (frame codes)
        def f(sent):
            code = jax.random.categorical(key, logp_marg, shape=(W, A))
            digits = jnp.stack([(code // (S + 1) ** k) % (S + 1) for k in range(Bo)], -1)
            new = jnp.where(jnp.any(sent > 0, -1, keepdims=True), digits, 0)
            return jnp.broadcast_to(new[:, None], (W, A, A, Bo)).astype(jnp.int32)
        return f

    H_, W_ = cfg.height, cfg.width
    yy, xx = jnp.meshgrid(jnp.arange(H_), jnp.arange(W_), indexing="ij")

    def fuel_dir(state, fuel):
        """F1 meaning per world: sign(dy, dx) from slot 1 (the listener) to the nearest cell holding the fuel species
        (world frame); (2, 2) if none (m3_families.fuel_direction)."""
        def one(m, pos, f):
            has = (m[:, :, jnp.maximum(f, 0)] > 0) & (f >= 0)
            y, x = pos[1, 0], pos[1, 1]
            dist = jnp.where(has, jnp.maximum(jnp.abs(yy - y), jnp.abs(xx - x)), 10 ** 6)
            k = jnp.argmin(dist.reshape(-1))
            cy, cx = k // W_, k % W_
            ok = jnp.any(has)
            return jnp.where(ok, jnp.stack([jnp.sign(cy - y), jnp.sign(cx - x)]), 2).astype(jnp.int8)
        return jax.vmap(one)(state["cell_matter"], state["agent_pos"].astype(jnp.int32), fuel)

    def run(policy, groups, key, cond, streams, perm, logp_marg, fuel):
        es, obs = fe.reset(jax.random.PRNGKey(0))
        hidden = [jnp.zeros((W * len(sl), PL.hps[g].hidden), jnp.float32) for g, sl in enumerate(PL.groups)] \
            if PL is not None else []
        first = jnp.ones((W, A), bool)
        live = jnp.ones((W,), bool)                       # the world's first episode is still running

        def tick(c, t):
            es, obs, first, hidden, live, key = c
            key, k1, k2 = jax.random.split(key, 3)
            if policy == "random":
                a = jax.random.randint(k1, (W, A), 0, n_act)
                u = jax.random.randint(k2, (W, A, Bw), 0, S + 1) if Bw else jnp.zeros((W, A, 0), jnp.int32)
                h2 = hidden
            else:
                a, u, _, _, h2 = act(groups, hidden, obs, first, k1)
            es2, obs2, r, done, info = fe.step(es, a, u, frames=frames_fn(cond, t, streams, perm, logp_marg, k2)) \
                if Bw else fe.step(es, a, frames=frames_fn(cond, t, streams, perm, logp_marg, k2))
            liv = live.astype(jnp.float32)
            out = {"chem": info["chem_step"] * liv[:, None], "alive": info["valid"] & live[:, None],
                   "sent": info["sent"].astype(jnp.int8), "reach": info["reach"], "live": live,
                   "zdir": fuel_dir(es2["state"], fuel)}
            live2 = live & ~info["world_done"]
            return (es2, obs2, done, h2, live2, key), (out, es2["state"], h2)

        def block(c, b):
            c, (outs, states, hs) = jax.lax.scan(tick, c, b * RECORD_EVERY + jnp.arange(RECORD_EVERY))
            last = jax.tree_util.tree_map(lambda x: x[-1], (states, hs))
            return c, (outs, last)

        c0 = (es, obs, first, hidden, live, key)
        _, (outs, rec) = jax.lax.scan(block, c0, jnp.arange(T // RECORD_EVERY))
        outs = jax.tree_util.tree_map(lambda x: x.reshape((T,) + x.shape[2:]), outs)
        return outs, rec

    return jax.jit(run, static_argnums=(0, 3)), fe


def frame_codes(sent, S):
    """[..., Bo] -> int code sum_k s_k (S+1)^k."""
    Bo = sent.shape[-1]
    return (sent.astype(np.int64) * (S + 1) ** np.arange(Bo)).sum(-1)


def cmd_eval(a):
    run = Path(a.run)
    res = evaluate_run(run, a.ckpt, None, a.episodes, a.K, a.max_records, level=a.eval_level or None)
    tag = f"_on{MF.norm_level(a.eval_level)}" if a.eval_level else ""
    (run / f"eval_{Path(res['ckpt']).stem}{tag}.json").write_text(json.dumps(res, default=float))
    comm = res["comm"]
    s = {k: float(np.mean(v["team_chem"])) for k, v in res["conditions"].items()}
    print(json.dumps({"run": run.name, "team_chem": s, "cic": comm.get("cic", {}).get("cic_mean"),
                      "cic_init": comm.get("cic_init", {}).get("cic_mean"), "H_M": comm.get("H_M_bits"),
                      "silence": comm.get("silence_fraction")}), flush=True)


def evaluate_run(run: Path, ckpt: str, pool=None, episodes: int = 2, K: int = 8, max_records: int = 400,
                 level=None) -> dict:
    """Evaluate one run's checkpoint on `pool` (default: its family/level VALIDATION pool): C0-C3, init, random;
    communication read-outs; CIC of the trained network and of the same network at initialisation (each on its own
    C0 rollout records)."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.env.intervention import counterfactual_obs
    from crucible6.env.observe import observe
    from crucible6.env.public import public_params, sensing_v3
    from crucible6.evalx.comm import causal, controls, metrics
    meta = json.loads((run / "meta.json").read_text())
    refuse_diagnostic(meta, "evaluate_run")
    lev = meta["level"] if level is None else MF.norm_level(level)        # e.g. a curriculum stage evaluated on L1i
    cfg = MF.pilot_cfg(meta["family"], lev)
    va = pool if pool is not None else pools(meta["family"], lev, train=False)[1]
    PL = learner_from_meta(cfg, meta)
    ck = run / (f"{ckpt}.msgpack" if not ckpt.endswith(".msgpack") else ckpt)
    res_level = lev
    ls_tr = PL.load(ck.read_bytes())
    ls_in = PL.load((run / "init.msgpack").read_bytes())
    evalf, fe = make_eval(cfg, va, PL, cfg.horizon // RECORD_EVERY)
    W, A, S = len(va), cfg.n_agents, int(cfg.n_symbols)
    Bo = schema.obs_bandwidth(cfg)
    from crucible6.evalx import l1a2_sealed as _S
    res = {"run": str(run), "ckpt": ck.name, "eval_level": str(res_level),
           "pool": {"n": len(va), "seeds_sha256": _S.seed_commitment(va.seeds),
                    "pool_sha256": _S.sha256_bytes(_S.pool_bytes(va))},
           "primary_condition": "C0 = silence (the arm's training delivery)" if meta["arm"] == "nochannel"
           else "C0 = intact delivery",
           "meta": {k: meta[k] for k in ("family", "level", "arm", "seed", "signal")},
           "updates_run": _run_updates(run), "conditions": {}}
    fuel = np.array([MF.fuel_species(cfg, p, s) for p, s in zip(va.params, va.states)])
    fz = jnp.asarray(fuel, jnp.int32)
    nul = jnp.zeros((cfg.horizon, W, A, Bo), jnp.int32), jnp.arange(W), jnp.zeros(((S + 1) ** Bo,)), fz
    logs, logs_init = {}, {}
    for e in range(episodes):
        key = jax.random.PRNGKey(1000 + e)
        c0, rec = evalf("trained", ls_tr["groups"], key, "C0", *nul)
        c0 = jax.device_get(c0)
        logs[e] = (c0, jax.device_get(rec))
        sent = np.asarray(c0["sent"])                                    # [T, W, A, Bo]
        codes = frame_codes(sent, S)
        ns = codes[(codes > 0) & np.asarray(c0["live"])[:, :, None]]
        marg = np.bincount(ns, minlength=(S + 1) ** Bo).astype(np.float64) if ns.size else np.ones((S + 1) ** Bo)
        marg[0] = 0.0
        logp = np.log(np.maximum(marg / max(marg.sum(), 1e-9), 1e-30))
        perm = controls.derangement(W, seed=7 + e)
        conds = {"C0": c0}
        if meta["arm"] == "nochannel":
            # C6-COMM-2: a no-channel (C5) network is evaluated under its TRAINING delivery (receivers silent): its
            # primary outcome is "C0" = silence; intact delivery is kept separately as "C0_intact" (diagnostic only:
            # message content would otherwise reach a network that never received a message in training)
            conds = {"C0_intact": c0}
            conds["C0"] = jax.device_get(evalf("trained", ls_tr["groups"], key, "C1", jnp.asarray(sent, jnp.int32),
                                                jnp.asarray(perm), jnp.asarray(logp), fz)[0])
        for cond in ("C1", "C2", "C3"):
            conds[cond] = jax.device_get(evalf("trained", ls_tr["groups"], key, cond, jnp.asarray(sent, jnp.int32),
                                                jnp.asarray(perm), jnp.asarray(logp), fz)[0])
        ci, ri = evalf("trained", ls_in["groups"], key, "C0", *nul)
        conds["init"] = jax.device_get(ci)
        logs_init[e] = (conds["init"], jax.device_get(ri))
        conds["random"] = jax.device_get(evalf("random", ls_in["groups"], key, "C0", *nul)[0])
        for name, o in conds.items():
            team = np.asarray(o["chem"]).sum(axis=(0, 2))                # [W] team net chem, first world episode
            surv = np.asarray(o["alive"]).sum(axis=0)                    # [W, A] ticks alive
            d = res["conditions"].setdefault(name, {"team_chem": [], "agent_chem": [], "survival": []})
            d["team_chem"].append(team.tolist())
            d["agent_chem"].append(np.asarray(o["chem"]).sum(axis=0).tolist())
            d["survival"].append(surv.tolist())
    # ---------------------------------------------------------------- communication read-outs (C0, trained)
    comm = {}
    if True:
        msgs, z_f2, z_f1, gw = [], [], [], []           # gw: the world of each message (cluster null, C6-COMM-1b)
        for e, (c0, rec) in logs.items():
            sent = np.asarray(c0["sent"])
            live = np.asarray(c0["live"]).astype(bool)
            alive = np.asarray(c0["alive"]).astype(bool)
            zd = np.asarray(c0["zdir"])
            for t in range(sent.shape[0]):
                for w in range(W):
                    if not live[t, w]:
                        continue
                    for i in range(A):
                        if alive[t, w, i] and sent[t, w, i].any():
                            msgs.append((i,) + tuple(int(v) for v in sent[t, w, i]))
                            z_f2.append((int(fuel[w]),))
                            z_f1.append(tuple(int(v) for v in zd[t, w]))
                            gw.append(int(w))
        comm["n_messages"] = len(msgs)
        silent = sum(int(np.asarray(c0["alive"]).sum()) for c0, _ in logs.values()) - len(msgs)
        comm["silence_fraction"] = silent / max(silent + len(msgs), 1)
        if len(msgs) >= 20:
            only = [m[1:] for m in msgs]
            comm["H_M_bits"] = metrics.entropy(only)
            comm["mi_fuel_species"] = {k: v for k, v in metrics.mi_test(only, z_f2, n_perm=200, seed=1,
                                                                         groups=gw).items() if k != "null"}
            comm["mi_speaker_slot"] = {k: v for k, v in metrics.mi_test(only, [(m[0],) for m in msgs], n_perm=200,
                                                                         seed=2, groups=gw).items() if k != "null"}
            sp = [k for k, m in enumerate(msgs) if m[0] == 0]                # slot 0: scout / assay body
            if len(sp) >= 20:
                comm["mi_slot0_fuel_species"] = {k: v for k, v in metrics.mi_test(
                    [only[k] for k in sp], [z_f2[k] for k in sp], n_perm=200, seed=3,
                    groups=[gw[k] for k in sp]).items() if k != "null"}
                comm["mi_slot0_fuel_direction"] = {k: v for k, v in metrics.mi_test(
                    [only[k] for k in sp], [z_f1[k] for k in sp], n_perm=200, seed=4,
                    groups=[gw[k] for k in sp]).items() if k != "null"}
    # CIC through PopLearner.policy_dist + the evaluator-side hook (env.intervention), trained and initial networks
    def cic_of(ls, logs_):
        records, pool_msgs = [], []
        rng = np.random.default_rng(int(meta["seed"]) + 17)
        for e, (c0, rec) in logs_.items():
            states, hs = rec
            nb = np.asarray(states["tick"]).shape[0]
            live_t = np.asarray(c0["live"])
            for b in range(nb - 1):                             # the state after tick (b+1)*R-1, still episode 1
                for w in range(W):
                    if not live_t[(b + 1) * RECORD_EVERY, w]:
                        continue
                    st = {k: np.asarray(v[b, w]) for k, v in states.items()}
                    pp = va.params[w]
                    sentw = np.asarray(st["agent_utter"]) if schema.utter_bandwidth(cfg) else \
                        np.asarray(st["agent_signal"]).reshape(-1, 1)
                    from crucible6.ref import step3
                    rch = step3.reach(cfg, pp, st)                       # [sender, receiver]
                    for j in range(A):
                        for i in range(A):
                            if i != j and rch[i, j] and sentw[i].any():
                                h = [np.asarray(hs[g])[b][w * len(sl):(w + 1) * len(sl)]
                                     for g, sl in enumerate(PL.groups)]
                                records.append({"obs": {"w": w, "st": st, "j": j, "i": i}, "h": h,
                                                "message": tuple(int(v) for v in sentw[i]), "group": (e, w)})
                                pool_msgs.append(tuple(int(v) for v in sentw[i]))
        if len(records) > max_records:
            idx = rng.choice(len(records), max_records, replace=False)
            records = [records[k] for k in sorted(idx)]
        out = {"n_cic_records": len(records)}

        def policy_dist(ctx, h):
            w, st, j = ctx["w"], ctx["st"], ctx["j"]
            pp = va.params[w]
            if "m2" in ctx:
                i, m2 = ctx["i"], np.asarray(ctx["m2"], np.int32)

                def repl(sent):
                    new = sent.copy()
                    new[i] = m2
                    return new
                o = counterfactual_obs(cfg, pp, st, [j], repl)
            else:
                o = observe(np, cfg, public_params(pp), st, sensing=sensing_v3(cfg, pp, st))
            d = PL.policy_dist(ls, {k: v[None] for k, v in o.items()}, [jnp.asarray(x) for x in h],
                               first=np.zeros((1, A), bool))
            return d["action_probs"][0, j]

        def intervene(ctx, m2):
            return dict(ctx, m2=m2)
        if records and pool_msgs:
            r = causal.cic(records, policy_dist, intervene, pool_msgs, K=K, seed=int(meta["seed"]))
            out["cic"] = {k: v for k, v in r.items() if k not in ("per_record", "groups")}
            per_ep = {}
            for v, g in zip(r["per_record"], r["groups"]):
                per_ep.setdefault(g[0], []).append(v)
            out["cic_by_episode"] = {str(k): float(np.mean(v)) for k, v in per_ep.items()}
        return out

    t = cic_of(ls_tr, logs)
    comm["n_cic_records"] = t["n_cic_records"]
    for k in ("cic", "cic_by_episode"):
        if k in t:
            comm[k] = t[k]
    t0 = cic_of(ls_in, logs_init)
    comm["n_cic_records_init"] = t0["n_cic_records"]
    if "cic" in t0:
        comm["cic_init"], comm["cic_init_by_episode"] = t0["cic"], t0["cic_by_episode"]
    res["comm"] = comm
    res["fuel_species"] = fuel.tolist()
    return res


# ------------------------------------------------------------------ Track D scale reference (privileged, no channel)
def cmd_trackd(a):
    from crucible6.env import VecEnv
    from crucible6.evalx.policies import ChemistPolicy
    cfg = MF.pilot_cfg(a.family, a.level)
    _, va = pools(a.family, a.level)
    from crucible6.env.pool import WorldPool
    sub = WorldPool(cfg, va.seeds[:a.n_worlds], va.params[:a.n_worlds], va.states[:a.n_worlds],
                    va.summaries[:a.n_worlds])
    E = VecEnv(cfg, "ref", n_worlds=a.n_worlds, mode="team_intake", pool=sub, order="sequential",
               horizon=cfg.horizon)
    from crucible6.env import ladder
    from l1_world_diagnostics import oracle_actions
    Bw = E.utter_bandwidth
    out = {"family": a.family, "level": a.level, "n_worlds": a.n_worlds, "track": "D (privileged; never evidence)"}
    targets = [ladder.best_option(cfg, p, s0, 0 if a.level == 0 else None) for p, s0 in zip(sub.params, sub.states)]
    for name in ("oracle", "chemist"):
        E.reset(None)
        g = np.random.default_rng(5)
        pols = [ChemistPolicy(cfg, p, 99 + w) for w, p in enumerate(sub.params)]
        team = np.zeros(a.n_worlds)
        live = np.ones(a.n_worlds, bool)
        for t in range(cfg.horizon):
            idle = np.zeros(cfg.n_agents, np.int32)        # a finished world slot reloads another world: WAIT there
            if name == "oracle":
                acts = np.stack([oracle_actions(cfg, E._impl.params[w], E._impl.state[w], targets[w], g)
                                 if live[w] else idle for w in range(a.n_worlds)])
            else:
                acts = np.stack([pols[w](E._impl.state[w]) if live[w] else idle for w in range(a.n_worlds)])
            _, r, done, info = E.step(acts, np.zeros((a.n_worlds, cfg.n_agents, Bw), np.int32) if Bw else None)
            team += np.asarray(info["chem_step"]).sum(1) * live
            live &= ~np.asarray(info["world_done"])
        out[name] = {"team_chem": team.tolist(), "team_chem_mean": float(team.mean())}
    out["policies"] = {"oracle": "l1_world_diagnostics.oracle_actions: reads the hidden reaction table and the full "
                                 "state, walks greedily to the nearest needed reactant, grasps, REACTs (every slot; "
                                 "no channel)", "chemist": "evalx.policies.ChemistPolicy (privileged chemistry, "
                                                           "random walk; no channel)"}
    out["team_chem_mean"] = out["oracle"]["team_chem_mean"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"trackd_{a.family}_L{a.level}.json").write_text(json.dumps(out))
    print(json.dumps({k: out[k] for k in ("family", "level", "team_chem_mean")}), flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    bad = [f for f in argv if f.split("=")[0] in DIAGNOSTIC_FLAGS]
    if bad:
        raise SystemExit(f"m3_pilot: {bad[0]} is a diagnostic-only flag (scripts/m3_bc_diagnostic.py); the registered "
                         "train / eval entry points refuse it")
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--family", required=True)
    t.add_argument("--level", type=MF.norm_level, default=0)
    t.add_argument("--arm", choices=["channel", "nochannel", "shared"], required=True)
    t.add_argument("--signal", default="team_intake")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--updates", type=int, required=True)
    t.add_argument("--chunk", type=int, default=25, help="updates per compiled chunk; must divide --ckpt-every")
    t.add_argument("--ckpt-every", type=int, default=100)
    t.add_argument("--deadline", type=float, default=0.0)
    t.add_argument("--out", required=True)
    t.add_argument("--silence-bias", type=float, default=0.0)
    t.add_argument("--count-bonus", action="store_true", help="declared episodic count bonus (learn.count_bonus)")
    t.add_argument("--devices", type=int, default=1, help="XLA host devices (data parallel; set XLA_FLAGS="
                                                          "--xla_force_host_platform_device_count)")
    t.add_argument("--resume", default="", help=argparse.SUPPRESS)          # renamed: refused with a message
    t.add_argument("--continue-finished", default="",
                   help="DIAGNOSTIC continuation of a FINISHED run (its final params and optimiser state, a FRESH "
                        "environment and rollout key): not reproducible, refused on an unfinished run. An interrupted "
                        "run is resumed by re-running its identical command (R2).")
    t.add_argument("--n-train-worlds", type=int, default=0, help="training pool size (default: the level's)")
    t.add_argument("--stop-at", type=int, default=0, help="stop after this many updates (LR still annealed over "
                                                          "--updates: a curriculum stage)")
    e = sp.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--ckpt", default="final")
    e.add_argument("--episodes", type=int, default=2)
    e.add_argument("--K", type=int, default=8)
    e.add_argument("--max-records", type=int, default=400)
    e.add_argument("--eval-level", default="", help="evaluate on this level's validation pool (same family)")
    d = sp.add_parser("trackd")
    d.add_argument("--family", required=True)
    d.add_argument("--level", type=MF.norm_level, default=0)
    d.add_argument("--n-worlds", type=int, default=16)
    d.add_argument("--out", default=str(RUNS / "trackd"))
    a = ap.parse_args(argv)
    {"train": cmd_train, "eval": cmd_eval, "trackd": cmd_trackd}[a.cmd](a)


if __name__ == "__main__":
    main()
