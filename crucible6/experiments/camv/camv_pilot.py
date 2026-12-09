#!/usr/bin/env python
"""WS-CAMV development pilot (docs/CAM_VARIANTS.md section 3): CAM-ensdis-1 vs CAM-baseline (adapter 6.0) vs ppo_icm
on mixed Family A v2 (A2-mixed, primary) and A v1 (A-mixed, continuity with the Phase 2 pilot). DEVELOPMENT ONLY:
nothing here is registered or confirmatory.

    camv_pilot.py pools --family A2                          # build A2 pools (evaluator records apart, 0700)
    camv_pilot.py train --family A2 --arm camed --seed 0     # one bounded, resumable run (in-process evaluation)
    camv_pilot.py train ... --resume                         # continue from the run's latest checkpoint
    camv_pilot.py exteval --family A1 --arm cam60 --seed 0   # WS-EXP's own A v1 runs (READ-ONLY) on this pilot's sets
    camv_pilot.py score --family A2 --arm camed --seeds 0,1  # D3 (WS-DX integrated scoring) at the final checkpoint
    camv_pilot.py summarize                                  # compact results -> experiments/camv/results
    camv_pilot.py status

Reuses: benchmarks.runner (ObjectRunner / FusedRunner, budgets, ledger, run record), discovery.rollout (frozen
evaluation engine) + disc_metric.attributed_detector, discovery.disc_variants (moved start cells), discovery.scoring
(D3), evalx.l1a2.hierarchical_replicates. The harness subclass (state file, resume, checkpoint retention, deferred
flush) is adapted from WS-EXP's phase2_pilot.make_harness_class (c6/exp-wm 2c08cfec3).

Isolation: learners receive only the v5 observation and the declared `intake` signal. Mechanism records live in the
evaluator directory (0700) and in evaluator objects; the training-time concentration observer is a VecEnv
step_observer whose record goes to info["ev"] only (outside LEARNER_BATCH_KEYS); it reads the learner's own intrinsic
reward after each step (learner -> evaluator only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[1]
if str(C6 / "src") not in sys.path:
    sys.path.insert(0, str(C6 / "src"))

ROOT = Path(os.environ.get("CAMV_ROOT", "/workspace/crucible6-runs/camv/pilot"))
EXP = Path("/workspace/crucible6-runs/exp/phase2")          # WS-EXP's Phase 2 pilot: READ-ONLY
RESULTS = HERE / "results"
EXPERIMENT_ID = "c6-camv-dev-pilot-1"
DESIGN = "docs/CAM_VARIANTS.md"
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
MODE = "intake"
FAMILIES = {"A2": "A2-mixed", "A1": "A-mixed"}
TYPE_FAMILY = {"A2": "A2-{}", "A1": "A-{}"}
ARMS = ("camed", "cam60", "ppo_icm")
CAM_ARMS = ("camed", "cam60")
CAM_THREADS = 2                                  # WS-PERF / WS-EXP cam60 packing: one physical core + HT per run
N_SLOTS = 32
TARGETS = (0, 10_000, 30_000, 100_000, 300_000, 1_000_000)
BUDGET = 1_000_000
TRAIN_N, PER_TYPE, FAMILIAR_PER_TYPE = 200, 16, 8
EVAL_EPISODES = {"heldout": 2, "familiar": 2, "familiar~moved": 2}
D3_START, D3_WORLDS = 0, 32
GROUPS = {"WAIT": [0], "MOVE": [1], "TURN": [2, 3], "GRASP": list(range(4, 10)), "RELEASE": list(range(10, 16)),
          "REACT": [16], "APPLY_HEAT": [17], "EMIT": [18, 19, 20, 21]}
GROUP_NAMES = list(GROUPS)
WINDOWS = (0, 10_000, 100_000, 300_000, 1_000_001)     # report windows (transitions); blocks inside them
BLOCK, NBLK = 10_000, 120                              # concentration accumulated per 1e4-transition block
EVAL_TICKS = int(os.environ.get("CAMV_EVAL_TICKS", "0")) or None   # smoke tests only (a pilot run never sets it)


# ================================================================================================ utilities
def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a) -> None:
    print(f"[{utc()}]", *a, flush=True)


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(C6), "rev-parse", "HEAD"], text=True).strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


# ================================================================================================ worlds
def ws_of(pool, name: str, family: str, split: str):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "camv development set", "pool": name, "family": family, "split": split,
                      "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def balanced_seeds(family: str, split: str, per_type: int) -> list:
    """The first `per_type` development seeds of each type (A-mixed / A2-mixed draw MTYPES[seed % 5])."""
    from crucible6.gen import disc
    n = 0
    got = {t: [] for t in MTYPES}
    while any(len(v) < per_type for v in got.values()):
        n += 40 * per_type
        got = {t: [] for t in MTYPES}
        for s in disc.dev_seeds(family, n, split):
            t = MTYPES[int(s) % len(MTYPES)]
            if len(got[t]) < per_type:
                got[t].append(int(s))
    chosen = set(sum(got.values(), []))
    return [int(s) for s in disc.dev_seeds(family, n, split) if int(s) in chosen]


def familiar_indices(train_records: list) -> list:
    got = {t: [] for t in MTYPES}
    for i, r in enumerate(train_records):
        if len(got[r["mtype"]]) < FAMILIAR_PER_TYPE:
            got[r["mtype"]].append(i)
    return sorted(sum(got.values(), []))


def pool_dirs(fam: str, root=None) -> tuple:
    r = Path(root or ROOT)
    if fam == "A1":
        return EXP / "pools", EXP / "evaluator"
    return r / "pools" / fam, r / "evaluator" / fam


def cmd_pools(a) -> dict:
    """A2 pools (A1 uses WS-EXP's, read-only). train: first 200 dev seeds of A2-mixed/train; heldout: A2-mixed /
    test-same, 16 per type; familiar: first 8 train worlds of each type (subset); every seed pairwise disjoint."""
    from crucible6.env.pool import WorldPool, assert_disjoint, generator_source_hash
    from crucible6.gen import disc
    if a.family != "A2":
        raise SystemExit("only A2 pools are built here (A1 reuses WS-EXP's pools read-only)")
    fam = FAMILIES["A2"]
    pdir, edir = pool_dirs("A2", a.root)
    pdir.mkdir(parents=True, exist_ok=True)
    private_dir(edir)
    specs = {"train": ("train", disc.dev_seeds(fam, TRAIN_N, "train")),
             "heldout": ("test-same", balanced_seeds(fam, "test-same", PER_TYPE))}
    built = {}
    for name, (split, seeds) in specs.items():
        cfg = disc.family_config(fam)
        pool = WorldPool._load(cfg, pdir, name)
        rp = edir / f"records-{name}.json"
        if pool is None or not rp.exists():
            t0 = time.time()
            log(f"pool A2/{name}: {fam}/{split}, {len(seeds)} worlds, {a.workers} workers")
            pool, recs = disc.build_pool(fam, len(seeds), split, workers=a.workers, seeds=seeds)
            pool._save(pdir, name)
            disc.save_records(rp, recs)
            os.chmod(rp, 0o600)
            log(f"pool A2/{name}: built in {time.time() - t0:.0f}s")
        built[name] = pool
    assert_disjoint(*[built[n] for n in sorted(built)])
    man = {"schema": "crucible6/camv-pools/v1", "experiment_id": EXPERIMENT_ID, "development": True,
           "family": fam, "generator_source_hash": generator_source_hash(), "created_utc": utc(), "pools": {}}
    for name, (split, seeds) in specs.items():
        recs = json.loads((edir / f"records-{name}.json").read_text())
        ws = ws_of(built[name], name, fam, split)
        man["pools"][name] = {"family": fam, "split": split, "n_worlds": len(ws),
                              "seeds_requested": [int(s) for s in built[name].seeds],
                              "seeds_used": [int(s) for s in built[name].seeds_used],
                              "content_sha256": ws.content_sha256(),
                              "pool_npz_sha256": sha256_file(pdir / f"pool-{name}.npz"),
                              "records_sha256": sha256_file(edir / f"records-{name}.json"),
                              "mtype_counts": {t: sum(r["mtype"] == t for r in recs) for t in MTYPES}}
    recs = json.loads((edir / "records-train.json").read_text())
    idx = familiar_indices(recs)
    sub = ws_of(built["train"], "train", fam, "train").subset(idx)
    man["pools"]["familiar"] = {"family": fam, "split": "train (subset)", "n_worlds": len(idx), "train_indices": idx,
                                "content_sha256": sub.content_sha256(),
                                "mtype_counts": {t: sum(recs[i]["mtype"] == t for i in idx) for t in MTYPES}}
    atomic_json(pdir / "manifest.json", man)
    log(json.dumps({k: (v["n_worlds"], v["content_sha256"][:16], v["mtype_counts"]) for k, v in man["pools"].items()}))
    return man


def load_set(fam: str, name: str, root=None):
    """(WorldPool or None, WorldSet, records). '<set>~moved': both agents moved to other free reachable cells with new
    headings (discovery.disc_variants.agent_redraw_reachable; deterministic in the set's content)."""
    from crucible6.discovery import disc_variants as DV
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    if "~" in name:
        base, kind = name.split("~")
        assert kind == "moved", kind
        _, ws, recs = load_set(fam, base, root)
        rng = DV._rng(ws, "redraw", 0)
        S = [DV.agent_redraw_reachable(ws.cfg, p, s, rng) for p, s in zip(ws.params, ws.states)]
        out, recs = DV._set(ws, list(ws.params), S, recs, "redraw")
        return None, out, recs
    pdir, edir = pool_dirs(fam, root)
    man = json.loads((pdir / "manifest.json").read_text())
    if name == "familiar":
        pool, ws, recs = load_set(fam, "train", root)
        idx = man["pools"]["familiar"]["train_indices"]
        sub = ws.subset(idx)
        if sub.content_sha256() != man["pools"]["familiar"]["content_sha256"]:
            raise RuntimeError(f"{fam} familiar subset differs from its manifest")
        return None, sub, [recs[i] for i in idx]
    m = man["pools"][name]
    pool = WorldPool._load(disc.family_config(m["family"]), pdir, name)
    if pool is None:
        raise FileNotFoundError(f"{fam} pool {name} not built")
    ws = ws_of(pool, name, m["family"], m["split"])
    if ws.content_sha256() != m["content_sha256"]:
        raise RuntimeError(f"{fam} pool {name}: content differs from its manifest")
    rp = edir / f"records-{name}.json"
    if sha256_file(rp) != m["records_sha256"]:
        raise RuntimeError(f"{fam} pool {name}: evaluator records differ from its manifest")
    return pool, ws, json.loads(rp.read_text())


def train_seeds(fam: str, root=None) -> list:
    pdir, _ = pool_dirs(fam, root)
    m = json.loads((pdir / "manifest.json").read_text())["pools"]["train"]
    return sorted(set(int(s) for s in m["seeds_used"]) | set(int(s) for s in m["seeds_requested"]))


# ================================================================================================ learners
def ppo_hp():
    from crucible6.benchmarks.runner import L1_PPO
    from crucible6.learn.ppo_rnn import PPOHParams
    return PPOHParams(**L1_PPO)


def make_learner(arm: str, cfg, seed: int):
    """A fresh, initialised learner of an arm (the same constructor for training, evaluation and scoring)."""
    if arm == "camed":
        from crucible6.learners.cam_variants import CamEnsDisAdapter
        L = CamEnsDisAdapter(overrides={"threads": CAM_THREADS})
    elif arm == "cam60":
        from crucible6.learners.cam_adapter import CamAdapter
        L = CamAdapter("CAM-baseline", overrides={"threads": CAM_THREADS}, adapter_version="6.0")
    elif arm == "ppo_icm":
        from crucible6.learners.curiosity_adapter import make_curiosity_learner
        return make_curiosity_learner("ppo_icm", cfg, seed, ppo_hp())        # exactly WS-EXP amendment B
    else:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    L.initialize(cfg, seed)
    return L


def learner_version(arm: str, L=None) -> dict:
    if arm in CAM_ARMS:
        from crucible6.learners import cam_adapter as CA
        from crucible6.learners import cam_variants as CV
        return {"name": "CAM-ensdis-1" if arm == "camed" else "CAM-baseline", "arm": arm,
                "adapter_version": getattr(L, "adapter_version", "6.0"), "implementation": getattr(L, "impl", "fast"),
                "threads": CAM_THREADS, "intrinsic": (getattr(L, "cfg", {}) or {}).get("intrinsic"),
                "cam_adapter_sha256": sha256_file(CA.__file__), "cam_variants_sha256": sha256_file(CV.__file__)}
    from crucible6.learners import curiosity_adapter as CU
    return {"name": arm, "factory": "learners.curiosity_adapter.make_curiosity_learner",
            "ppo_hparams": ppo_hp().to_dict(), "icm_hparams": "learn.wm.icm.ICMHParams() defaults",
            "module_sha256": sha256_file(CU.__file__)}


# ================================================================================================ evaluation
class EvalSet:
    def __init__(self, name, ws, records, episodes):
        import jax.numpy as jnp
        from crucible6.discovery import disc_metric as DM
        self.name, self.ws, self.records, self.episodes = name, ws, records, int(episodes)
        self.tiled = ws.tile(self.episodes) if self.episodes > 1 else ws
        self.padded = self.tiled.padded()
        self.aux = {k: jnp.asarray(v) for k, v in DM.record_aux(records * self.episodes).items()}


def episode_metrics(ep, es: EvalSet, T: int) -> dict:
    """Per agent-episode -> per world (mean over episodes x agents alive at the start) -> per type and overall (mean
    over worlds); caused = the agent ITSELF caused the world's primary manifestation at least once (attributed)."""
    W, E = len(es.ws), es.episodes
    tot = ep.totals()
    valid = ep.rec["valid"].astype(bool)
    alive0 = valid[0]
    caused_ticks = (ep.rec["disc_agents"].astype(bool) & valid).sum(0)
    acts = ep.rec["actions"].astype(np.int64)
    agent = {"caused": tot["caused"].astype(np.float64), "caused_ticks": caused_ticks.astype(np.float64),
             "return": tot["net_chem"] / 16.0, "ep_len": tot["ep_len"].astype(np.float64),
             "survived": valid[-1].astype(np.float64), "react_ok": tot["react_ok"].astype(np.float64),
             "react_tries": tot["react_tries"].astype(np.float64)}
    nv = np.maximum(valid.sum(0), 1)
    for g, ids in GROUPS.items():                                # action shares while alive
        agent[f"share_{g}"] = ((np.isin(acts, ids) & valid).sum(0) / nv).astype(np.float64)
    m0 = alive0.reshape(E, W, -1)
    per_world = {}
    for k, v in agent.items():
        v = v.reshape(E, W, -1)
        per_world[k] = np.where(m0.any((0, 2)), (v * m0).sum((0, 2)) / np.maximum(m0.sum((0, 2)), 1), np.nan)
    per_world["world_trigger"] = np.any(ep.world["disc_trigger"], axis=0).reshape(E, W).mean(0)
    mt = np.asarray([r["mtype"] for r in es.records])

    def agg(sel):
        return {k: (float(np.nanmean(v[sel])) if sel.any() else None) for k, v in per_world.items()}
    return {"set": es.name, "n_worlds": W, "episodes_per_world": E, "agent_episodes": int(alive0.sum()),
            "overall": agg(np.ones(W, bool)),
            "by_mtype": {t: dict(agg(mt == t), n_worlds=int((mt == t).sum())) for t in MTYPES},
            "per_world": [{"world_id": f"{es.name}|{es.ws.aliases[w]}", "mtype": str(mt[w]),
                           "metrics": {k: (None if np.isnan(v[w]) else float(v[w])) for k, v in per_world.items()}}
                          for w in range(W)],
            "evaluation_transitions": int(valid.sum()), "evaluation_environment_ticks": int(T * len(es.tiled)),
            "checks": dict(ep.checks)}


class CamvEvaluator:
    """Frozen-checkpoint evaluation on heldout, familiar and familiar~moved (D6-101 ruling 3). Every set: a FRESH
    learner from the checkpoint bytes under FrozenView; knowledge_state() must be byte-identical afterwards."""

    def __init__(self, arm: str, fam: str, cfg, seed: int, root=None, sets=tuple(EVAL_EPISODES)):
        from crucible6.discovery import disc_metric as DM
        self.arm, self.fam, self.cfg, self.seed = arm, fam, cfg, int(seed)
        self.sets = []
        for name in sets:
            _, ws, recs = load_set(fam, name, root)
            self.sets.append(EvalSet(name, ws, recs, EVAL_EPISODES[name]))
        self.det = DM.attributed_detector(cfg)
        self.T = int(EVAL_TICKS or cfg.horizon)
        self.core0 = None

    def describe(self) -> dict:
        return {"evaluator": "camv_pilot.CamvEvaluator", "evaluation_mode": "frozen_weights", "signal": MODE,
                "ticks": self.T, "detector": "disc_metric.attributed_detector", "family": FAMILIES[self.fam],
                "sets": {s.name: {"set_id": s.ws.provenance["set_id"], "n_worlds": len(s.ws),
                                  "episodes_per_world": s.episodes} for s in self.sets}}

    def run_set(self, blob: bytes, es: EvalSet):
        from crucible6.discovery import rollout as RO
        from crucible6.learners.interface import EvaluationViolation, FrozenView
        L = make_learner(self.arm, self.cfg, self.seed)
        L.load_checkpoint(blob)
        before = L.knowledge_state()
        fv = FrozenView(L)
        core = fv.fused_core()
        if core is not None:
            if self.core0 is None:
                self.core0 = core
            label = f"crucible6/camv/eval/{self.fam}/{es.name}/{self.arm}/s{self.seed}"
            ep = RO.run_episode(self.cfg, self.core0, core.policy_params(fv.state), es.tiled, RO.policy_key(label),
                                T=self.T, padded=es.padded, detector=self.det, aux=es.aux)
        else:
            ep = RO.run_object_episode(self.cfg, fv, es.tiled, T=self.T, padded=es.padded, detector=self.det,
                                       aux=es.aux, mode=MODE)
        after = L.knowledge_state()
        fv.close()
        if after != before:
            raise EvaluationViolation(f"{self.arm}: knowledge state changed during evaluation of {es.name}")
        if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
            raise RuntimeError(f"attribution cross-check failed on {es.name}: {ep.checks}")
        return ep

    def __call__(self, checkpoint: bytes, meta: dict | None = None) -> dict:
        t0, c0 = time.time(), time.process_time()
        res, per_world, n_tr, n_ticks = {}, [], 0, 0
        for es in self.sets:
            m = episode_metrics(self.run_set(checkpoint, es), es, self.T)
            n_tr += m.pop("evaluation_transitions")
            n_ticks += m.pop("evaluation_environment_ticks")
            per_world += m.pop("per_world")
            res[es.name] = m
        return {"checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
                "evaluation_transitions": int(n_tr), "evaluation_environment_ticks": int(n_ticks),
                "n_steps": self.T, "frozen": True, "knowledge_state_unchanged": True, "evaluation_mode":
                "frozen_weights", "evaluation_path": "object" if self.arm in CAM_ARMS else "fused",
                "metrics": {"sets": res, "headline": {s: {"return": res[s]["overall"]["return"],
                                                          "caused_by_mtype": {t: res[s]["by_mtype"][t]["caused"]
                                                                              for t in MTYPES}} for s in res}},
                "per_world": per_world, "evaluation_distribution": {"family": FAMILIES[self.fam], "development": True,
                                                                    "sets": {s.name: s.ws.provenance["set_id"]
                                                                             for s in self.sets}},
                "wall_s": time.time() - t0, "cpu_s_main": time.process_time() - c0}


# ================================================================================================ concentration
class ContextObserver:
    """EVALUATOR-SIDE VecEnv step observer (record to info["ev"] only): per tick and actor the action, alive, success,
    the world's mechanism type and the context of the hidden live law: a reactant of the law in the front cell, a
    reactant carried, any matter in the front cell; and whether the actor caused the primary manifestation."""

    def __init__(self, cfg, records):
        import jax.numpy as jnp
        from crucible6.discovery import disc_metric as DM
        self.cfg = cfg
        self.aux = {k: jnp.asarray(v) for k, v in DM.record_aux(records).items()}
        self.mt = jnp.asarray([MTYPES.index(r["mtype"]) for r in records], jnp.int32)
        self.det = DM.attributed_detector(cfg)

    def init(self, B, A, P):
        return {}

    def __call__(self, st, ctx):
        import jax.numpy as jnp
        from crucible6 import schema
        w = ctx["slot_world"]
        aux = {k: v[w] for k, v in self.aux.items()}
        p, s0, s1 = ctx["params"], ctx["state"], ctx["next_state"]
        B = s0["agent_alive"].shape[0]
        bi = jnp.arange(B)
        reac = p["rx_reactants"][bi, aux["rx"].astype(jnp.int32)] > 0                    # [B, K]
        pos = s0["agent_pos"].astype(jnp.int32)
        fr = pos + jnp.asarray(schema.DIRS, jnp.int32)[s0["agent_dir"].astype(jnp.int32)]
        H, W = s0["cell_matter"].shape[1], s0["cell_matter"].shape[2]
        inb = (fr[..., 0] >= 0) & (fr[..., 0] < H) & (fr[..., 1] >= 0) & (fr[..., 1] < W)
        fy, fx = jnp.clip(fr[..., 0], 0, H - 1), jnp.clip(fr[..., 1], 0, W - 1)
        fm = s0["cell_matter"][bi[:, None], fy, fx] * inb[..., None]                     # [B, A, K]
        carry = s0["agent_carry"]
        agents, _, _ = self.det(p, s0, s1, ctx["events"], aux)
        valid = ctx["valid"]
        rec = {"act": ctx["actions"].astype(jnp.int8), "valid": valid,
               "ok": (s1["agent_last_ok"] > 0) & valid, "mt": self.mt[w].astype(jnp.int8),
               "front_reac": jnp.any((fm > 0) & reac[:, None, :], -1),
               "carry_reac": jnp.any((carry > 0) & reac[:, None, :], -1),
               "front_matter": jnp.any(fm > 0, -1), "caused": agents & valid}
        return rec, st


GID = np.zeros(22, np.int64)
for _g, _ids in GROUPS.items():
    GID[_ids] = GROUP_NAMES.index(_g)


class ConcentrationSink:
    """Joins the observer's context with the learner's own intrinsic reward (read after each step; learner ->
    evaluator only). Cumulative arrays [window, mtype, group, ctx(8)] of: decisions, sum r_int, sum max(r_int, 0),
    sum u, successes, caused. ctx bits: 1 front reactant, 2 carried reactant, 4 front matter."""
    source = "training"
    KEYS = ("n", "r", "rpos", "u", "ok", "caused")

    def __init__(self, run_id, out: Path, learner, harness=None):
        self.run_id, self.dir, self.L, self.H = run_id, Path(out), learner, harness
        shape = (NBLK, len(MTYPES), len(GROUPS), 8)
        self.acc = {k: np.zeros(shape, np.float64) for k in self.KEYS}
        self.path = self.dir / "concentration.json"
        if self.path.exists():
            d = json.loads(self.path.read_text())
            self.acc = {k: np.asarray(d["acc"][k], np.float64) for k in self.KEYS}

    def start_run(self, identity):
        pass

    def mark_checkpoint(self, sha, n, life, targets):
        self.save()

    def write(self, ev: dict, transition_start: int) -> None:
        li = getattr(self.L, "last_intrinsic", None)
        v = np.asarray(ev["valid"]).reshape(-1).astype(bool)
        if not v.any():
            return
        n = int(transition_start)
        wi = min(n // BLOCK, NBLK - 1)
        act = np.asarray(ev["act"]).reshape(-1).astype(np.int64)
        mt = np.repeat(np.asarray(ev["mt"]).reshape(-1), act.size // np.asarray(ev["mt"]).size).astype(np.int64)
        ctx = (np.asarray(ev["front_reac"]).reshape(-1).astype(np.int64)
               + 2 * np.asarray(ev["carry_reac"]).reshape(-1).astype(np.int64)
               + 4 * np.asarray(ev["front_matter"]).reshape(-1).astype(np.int64))
        g = GID[act]
        idx = (np.full(v.sum(), wi), mt[v], g[v], ctx[v])
        np.add.at(self.acc["n"], idx, 1.0)
        np.add.at(self.acc["ok"], idx, np.asarray(ev["ok"]).reshape(-1)[v].astype(np.float64))
        np.add.at(self.acc["caused"], idx, np.asarray(ev["caused"]).reshape(-1)[v].astype(np.float64))
        if li is not None and li.get("training"):
            if not np.array_equal(li["active"], v):
                raise RuntimeError("concentration join: learner active mask differs from the observer's valid mask")
            if not np.array_equal(li["action"][v], act[v]):
                raise RuntimeError("concentration join: learner actions differ from the observer's actions")
            r = li["r_int"][v]
            np.add.at(self.acc["r"], idx, r)
            np.add.at(self.acc["rpos"], idx, np.maximum(r, 0.0))
            np.add.at(self.acc["u"], idx, li["u"][v])

    def save(self) -> None:
        atomic_json(self.path, {"schema": "crucible6/camv-concentration/v1", "run_id": self.run_id,
                                "block": BLOCK, "n_blocks": NBLK, "mtypes": MTYPES, "groups": GROUP_NAMES,
                                "ctx_bits": {"1": "front reactant", "2": "carried reactant", "4": "front matter"},
                                "acc": {k: v.tolist() for k, v in self.acc.items()}, "updated_utc": utc()})


# ================================================================================================ harness
def make_harness_class(base):
    """Subclass of a benchmarks.runner harness: atomic state file, resume from the latest checkpoint (fresh episodes;
    experience and accounting continue; compute of a lost segment kept), checkpoint retention (evaluated checkpoints
    deleted with their sha256 recorded, except the latest and the final), deferred-checkpoint flush on the object
    path, soft wall limit. Adapted from WS-EXP phase2_pilot.make_harness_class (c6/exp-wm 2c08cfec3)."""

    class Harness(base):
        def setup(self, *, arm, fam, seed, state_path, resume_state=None, soft_wall_s=None, resume_cmd="",
                  extra=None):
            from crucible6.benchmarks.step_accounting import StepCounters
            self.meta_ = {"arm": arm, "family": fam, "seed": int(seed), "resume_cmd": resume_cmd,
                          "extra": extra or {}}
            self.state_path = Path(state_path)
            self.soft_wall_s = soft_wall_s
            self._resume = resume_state
            self._offsets, self._deleted, self._eval_rows, self._segments = {}, [], [], []
            self._prev_path = None
            if resume_state:
                self.ledger.prior = StepCounters()
                self.ledger.prior_worlds = []
                self.ledger.run = StepCounters.from_dict(resume_state["ledger"]["run"])
                self.ledger.current_world = StepCounters.from_dict(resume_state["ledger"]["current_world"])
                self.checkpoints = list(resume_state["checkpoints"])
                self.compute = dict(resume_state["compute_flops"])
                self._offsets = dict(resume_state["compute_offsets"])
                self._deleted = list(resume_state.get("deleted_checkpoints", []))
                self._eval_rows = list(resume_state.get("evaluations", []))
                self._segments = list(resume_state.get("segments", []))
                self._prev_path = (resume_state.get("latest_checkpoint") or {}).get("path")
            return self

        def _start(self, env_desc):
            from crucible6.benchmarks.compute_accounting import ComputeMeter
            from crucible6.benchmarks.runner import provenance
            resume = self._resume is not None
            if not resume:
                super()._start(env_desc)
            else:
                from crucible6.telemetry.writer import RunRecordWriter
                self.writer = RunRecordWriter(self.out / "run_record.jsonl", self.cfg.run_id, resume=True)
                arch = self.L.describe_architecture()
                self.parameter_count = int(arch["parameter_count"])
            base_meter = ComputeMeter()
            off = {k: float(self._offsets.get(k) or 0.0) for k in ("cpu_seconds", "cpu_seconds_children",
                                                                     "wall_clock_seconds")}

            class _M:
                def snapshot(self_inner):
                    s = base_meter.snapshot()
                    for k, v in off.items():
                        s[k] = float(s[k]) + v
                    return s
            self.meter = _M()
            if resume:
                self.writer.write("progress", training_metrics={"resumed_from_checkpoint": self.checkpoints[-1]},
                                  phase_id=f"segment-{len(self._segments) + 1}", **self._snapshot())
            self._seg_t0 = time.monotonic()
            prov = provenance()
            self._segments.append({"started_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                                   "source_commit": prov["source_commit"], "worktree_dirty": prov["worktree_dirty"],
                                   "resumed": resume,
                                   "start_transitions": self.ledger.run.agent_environment_transitions})
            self._write_state("running")

        def _checkpoint(self, targets):
            n0 = len(self.checkpoints)
            super()._checkpoint(targets)
            if len(self.checkpoints) == n0:
                return                                    # deferred to an update boundary (object path)
            rec = self.checkpoints[-1]
            if self.evaluations and self.evaluations[-1].get("checkpoint_sha256") == rec["checkpoint_sha256"]:
                ev = self.evaluations[-1]
                self._eval_rows.append({"at": ev["at_agent_environment_transitions"], "targets": ev["targets"],
                                        "checkpoint_sha256": ev["checkpoint_sha256"],
                                        "headline": ev["metrics"]["headline"], "wall_s": ev["wall_s"]})
                atomic_json(self.out / "evals" / f"ckpt-{rec['agent_environment_transitions']:012d}.json", ev)
                self.evaluations = []
            prev = self._prev_path
            if prev and Path(prev).exists() and prev != rec["path"]:
                os.remove(prev)                           # evaluated; sha256 is in the run record and the state
                self._deleted.append({"path": prev, "deleted_utc": utc()})
            self._prev_path = rec["path"]
            self._write_state("running")

        def _should_continue(self):
            go, why = super()._should_continue()
            if go and self.soft_wall_s is not None and time.monotonic() - self._seg_t0 >= self.soft_wall_s:
                return False, "soft_wall_limit"
            return go, why

        def _snapshot(self):
            return super()._snapshot()

        def _write_state(self, status: str, **extra):
            snap = self._snapshot()
            st = {"schema": "crucible6/camv-run-state/v1", "experiment_id": EXPERIMENT_ID, "run_id": self.cfg.run_id,
                  "arm": self.meta_["arm"], "family": self.meta_["family"], "seed": self.meta_["seed"],
                  "status": status, "updated_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                  "max_transitions": int(self.cfg.max_transitions), "budget_targets": self.targets,
                  "done_targets": sorted(getattr(self, "_done_targets", set()), key=str),
                  "agent_environment_transitions": self.ledger.run.agent_environment_transitions,
                  "ledger": {"run": self.ledger.run.to_dict(), "current_world": self.ledger.current_world.to_dict()},
                  "compute_offsets": {k: snap["compute"][k] for k in ("cpu_seconds", "cpu_seconds_children",
                                                                      "wall_clock_seconds")},
                  "compute": snap["compute"], "compute_flops": dict(self.compute), "checkpoints": self.checkpoints,
                  "latest_checkpoint": self.checkpoints[-1] if self.checkpoints else None,
                  "deleted_checkpoints": self._deleted, "evaluations": self._eval_rows, "segments": self._segments,
                  "run_record": str(self.out / "run_record.jsonl"), "resume_command": self.meta_["resume_cmd"],
                  "extra": self.meta_["extra"]}
            st.update(extra)
            atomic_json(self.state_path, st)

        def _flush_deferred(self, max_steps: int = 100_000) -> None:
            pending = getattr(self.L, "buffered_steps", lambda: 0)
            n = 0
            while (getattr(self, "_deferred", None) or pending()) and n < max_steps:
                self._advance()
                n += 1

        def run(self) -> dict:
            resumed = self._resume is not None
            self._done_targets = set(self._resume.get("done_targets", [])) if resumed else set()
            self._done_targets = {int(t) if str(t).isdigit() else t for t in self._done_targets}
            self._start(self.env_description())
            self._last_progress = time.monotonic()
            reason = "error"
            try:
                if not resumed:
                    self._checkpoint([0])
                while True:
                    go, why = self._should_continue()
                    if not go:
                        reason = why
                        break
                    self._advance()
                self._flush_deferred()
                if not self.checkpoints or self.checkpoints[-1]["agent_environment_transitions"] != \
                        self.ledger.run.agent_environment_transitions:
                    self._checkpoint(["final"])
            except BaseException as e:                    # noqa: BLE001 (SIGTERM arrives as SystemExit)
                err = f"{type(e).__name__}: {e}"
                try:
                    self.writer.write("failure", error=err, kind="crash", fatal=True, **self._snapshot())
                finally:
                    st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
                    st.update(status="failed", failure=err, updated_utc=utc())
                    atomic_json(self.state_path, st)
                    self.writer.close()
                raise
            res = self._snapshot()
            res.update(steady_active_transitions_per_s=self.steady_rate(), budget_targets=self.targets,
                       unreached_targets=[t for t in self.targets if t not in self._done_targets])
            self._segments[-1].update(ended_utc=utc(), reason=reason,
                                      end_transitions=self.ledger.run.agent_environment_transitions)
            if reason == "soft_wall_limit":
                self.writer.write("progress", training_metrics={"paused": reason}, phase_id="paused", **res)
                self._write_state("paused")
            else:
                self.writer.write("run_end", termination_reason=reason, status="completed", **res)
                self._write_state("completed")
            self.writer.close()
            if self.stream is not None:
                self.stream.save()
            res.update(termination_reason=reason)
            return res

    Harness.__name__ = f"Camv{base.__name__}"
    return Harness


def run_dir(fam: str, run_id: str, root=None) -> Path:
    return Path(root or ROOT) / "runs" / fam / run_id


def launch_env(cpus: str, arm: str) -> str:
    n = len(expand_cpus(cpus))
    env = (f'CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} '
           f'MKL_DYNAMIC=FALSE XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={n}"')
    if arm in CAM_ARMS:
        env += " LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
    return f"{env} taskset -c {cpus}"


def expand_cpus(spec: str) -> list:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


def cmd_train(a) -> dict:
    import jax
    from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
    from crucible6.env.vecenv import VecEnv
    arm, fam, seed = a.arm, a.family, int(a.seed)
    if fam == "A1" and arm != "camed":
        raise SystemExit("A v1 comparators are WS-EXP's own runs (exteval); only camed trains on A1 here")
    run_id = f"{arm}-{fam}-s{seed}"
    d = run_dir(fam, run_id, a.root)
    state_path = d / "state.json"
    resume_state = None
    if a.resume:
        resume_state = json.loads(state_path.read_text())
        if resume_state["status"] == "completed":
            log(f"{run_id}: already completed")
            return resume_state
    elif state_path.exists():
        raise SystemExit(f"{run_id} exists ({state_path}); use --resume")
    budget = int(float(a.max_transitions or BUDGET))
    pool, ws, recs = load_set(fam, "train", a.root)
    cfg = pool.cfg
    L = make_learner(arm, cfg, seed)
    if resume_state:
        ck = resume_state["latest_checkpoint"]
        blob = Path(ck["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError("latest checkpoint bytes differ from the recorded sha256")
        L.load_checkpoint(blob)
        known = {c.get("path") for c in resume_state["checkpoints"]}
        for f in sorted((d / "checkpoints").glob("ckpt-*.msgpack")):
            if str(f) not in known:                  # written by a failed segment, never evaluated
                resume_state.setdefault("deleted_checkpoints", []).append(
                    {"path": str(f), "sha256": sha256_file(f), "deleted_utc": utc(), "reason": "orphan on resume"})
                f.unlink()
    seg = 0 if not resume_state else len(resume_state.get("segments", []))
    world_dist = {"family": FAMILIES[fam], "split": "train", "n_worlds": len(ws), "pool_sha256": ws.content_sha256(),
                  "pool_source": "WS-EXP phase2 pools (read-only)" if fam == "A1" else "camv pools",
                  "order": "shuffle", "world_slots": N_SLOTS, "agents_per_world": cfg.n_agents, "signal": MODE,
                  "horizon": cfg.horizon}
    extra = {"arm": arm, "family": fam, "design": DESIGN, "learner_version": learner_version(arm, L),
             "segment": seg, "env": {k: os.environ.get(k) for k in ("MKL_DYNAMIC", "OMP_NUM_THREADS",
                                                                     "MKL_NUM_THREADS", "LD_PRELOAD")}}
    rc = RunConfig(run_id=run_id, out_dir=d, max_transitions=budget, budgets=TARGETS[1:], chunk=1,
                   rollout_steps=1 if arm in CAM_ARMS else None, keep_checkpoints=True,
                   world_id=f"camv/{fam}/train/{ws.content_sha256()[:12]}", world_distribution=world_dist,
                   signal_mode=MODE, horizon=cfg.horizon, development=True, experiment_id=EXPERIMENT_ID,
                   condition=f"{arm}/{fam}", env_key=1000 + seed + 7919 * seg, rollout_key=2000 + seed + 7919 * seg,
                   progress_every_s=300.0, extra=extra)
    ev = CamvEvaluator(arm, fam, cfg, seed, a.root)
    if arm in CAM_ARMS:
        env = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle",
                     step_observer=ContextObserver(cfg, recs))
        sink = ConcentrationSink(run_id, d, L)
        H = make_harness_class(ObjectRunner)(L, env, rc, evaluator=ev, evaluator_stream=sink)
    else:
        fe = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon,
                    order="shuffle").functional()
        H = make_harness_class(FusedRunner)(L, fe, rc, evaluator=ev)
    resume_cmd = (f"cd {C6} && taskset -c {a.cpus} nohup setsid timeout {int(a.wall)} env {launch_env(a.cpus, arm)} "
                  f"{shlex.quote(sys.executable)} experiments/camv/camv_pilot.py train --family {fam} --arm {arm} "
                  f"--seed {seed} --max-transitions {budget} --cpus {a.cpus} --wall {int(a.wall)} --resume "
                  f">> {d}/train.log 2>&1 < /dev/null &")
    H.setup(arm=arm, fam=fam, seed=seed, state_path=state_path, resume_state=resume_state, soft_wall_s=a.soft_wall_s,
            resume_cmd=resume_cmd, extra=extra)
    log(f"{run_id}: start (budget {budget:,}, resume={bool(resume_state)}, devices {jax.devices()})")
    res = H.run()
    log(f"{run_id}: {res['termination_reason']} at {res['experience']['run']['agent_environment_transitions']:,} "
        f"transitions, {res['compute']['wall_clock_seconds']:.0f}s wall")
    return res


# ================================================================================================ WS-EXP's A1 runs
def cmd_exteval(a) -> dict:
    """Evaluate WS-EXP's own A v1 checkpoints (cam60 = CAM-baseline adapter 6.0, ppo_icm), READ-ONLY (sha256 checked
    against WS-EXP's state file), with this pilot's evaluator (heldout, familiar, familiar~moved)."""
    arm, seed = a.arm, int(a.seed)
    st = json.loads((EXP / "runs" / f"{arm}-s{seed}" / "state.json").read_text())
    _, ws, _ = load_set("A1", "train", a.root)
    ev = CamvEvaluator(arm, "A1", ws.cfg, seed, a.root)
    out_dir = Path(a.root or ROOT) / "exteval" / "A1" / f"{arm}-s{seed}"
    done = {}
    for ck in st["checkpoints"]:
        n = int(ck["agent_environment_transitions"])
        p = ck.get("path")
        tg = [t for t in ck["targets"] if isinstance(t, int)]
        if not p or not Path(p).exists() or not (set(tg) & set(a.targets)):
            continue
        f = out_dir / f"ckpt-{n:012d}.json"
        if f.exists():
            continue
        blob = Path(p).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError(f"{p}: sha256 differs from WS-EXP's state file")
        r = ev(blob)
        r.update(at_agent_environment_transitions=n, targets=ck["targets"], source=f"WS-EXP {arm}-s{seed} (read-only)",
                 source_checkpoint=p)
        atomic_json(f, r)
        done[n] = r["metrics"]["headline"]
        log(f"exteval A1 {arm}-s{seed} @{n}: {json.dumps(r['metrics']['headline']['heldout'])}")
    return done


# ================================================================================================ D3
def cmd_score(a) -> dict:
    """D3 per type with WS-DX's integrated scoring at one checkpoint target (default: the final one) of every seed."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import scoring as SC
    fam, arm = a.family, a.arm
    seeds = [int(s) for s in a.seeds.split(",")]
    cks, sts = {}, {}
    for s in seeds:
        if fam == "A1" and arm != "camed":
            st = json.loads((EXP / "runs" / f"{arm}-s{s}" / "state.json").read_text())
        else:
            st = json.loads((run_dir(fam, f"{arm}-{fam}-s{s}", a.root) / "state.json").read_text())
        if a.target == "final":                       # the run's last (kept) checkpoint
            ck = st["checkpoints"][-1] if st["status"] in ("completed", "budget_exhausted") else None
        else:
            ck = next((c for c in st["checkpoints"] if a.target in c["targets"] and c.get("path")
                       and Path(c["path"]).exists()), None)
        if ck is None:
            raise SystemExit(f"{arm} {fam} s{s}: no kept checkpoint for target {a.target}")
        blob = Path(ck["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError("checkpoint sha256 mismatch")
        cks[s], sts[s] = blob, ck
    tf = TYPE_FAMILY[fam]

    class HeldOutFam(SC.HeldOut):
        def sets(self, mtype):
            fresh, frec = DM.family_set(tf.format(mtype), self.n_worlds, "val", start=self.start)
            novel, nrec = DM.family_set(tf.format(mtype), self.n_worlds, "test-novel", start=self.start)
            ex = {int(x) for x in self.exclude_seeds}
            used = {int(x) for ws in (fresh, novel) for x in ws.seeds} | {int(r["seed_used"]) for r in frec + nrec}
            if used & ex:
                raise ValueError("held-out worlds overlap the training seeds")
            return fresh, frec, novel, nrec

        def store(self, mtype, n):
            return DM.family_set(tf.format(mtype), n, "train", start=self.store_start or self.start)

    ex = train_seeds(fam, a.root)
    ho = HeldOutFam(start=D3_START, n_worlds=D3_WORLDS, exclude_seeds=tuple(ex))
    n = min(int(c["agent_environment_transitions"]) for c in sts.values())
    tag = f"{arm}-{fam}-{a.target}"
    out = Path(a.root or ROOT) / "scores" / fam / tag
    types = tuple(a.types.split(",")) if a.types else MTYPES

    def factory(cfg, seed):
        return make_learner(arm, cfg, seed)
    res = SC.score_checkpoints(f"camv/{arm}/{fam}", factory, cks, {"id": tag, "transitions": n,
                                                                  "previous_transitions": 0},
                               types=types, held_out=ho, out_dir=out, architecture_commit=_git_head(),
                               levels=("D3",), full=False, object_episodes=1, log=log)
    atomic_json(out / "summary.json", dict(res, checkpoints={s: c for s, c in sts.items()}))
    return res


# ================================================================================================ summaries
def boot(scores: dict, stream: str, n: int = 2000):
    from crucible6.benchmarks.statistical_analysis import bootstrap_ci
    from crucible6.evalx.l1a2 import hierarchical_replicates
    clean = {}
    for k, x in scores.items():
        x = np.array(x, np.float64)
        if np.isnan(x).any():
            col = np.nanmean(x, axis=0)
            x = np.where(np.isnan(x), np.where(np.isnan(col), 0.0, col)[None, :], x)
        clean[k] = x
    reps = hierarchical_replicates(clean, n, stream)
    return {k: {"mean": float(np.mean(clean[k])), "ci95": [float(v) for v in bootstrap_ci(r)]}
            for k, r in reps.items()}, reps


def load_evals(fam: str, arm: str, root=None) -> dict:
    """seed -> {transitions: evaluation} for this pilot's runs, or WS-EXP's (exteval) for A1 comparators."""
    out = {}
    base = Path(root or ROOT)
    if fam == "A1" and arm != "camed":
        for d in sorted((base / "exteval" / "A1").glob(f"{arm}-s*")):
            s = int(d.name.rsplit("-s", 1)[1])
            out[s] = {json.loads(f.read_text())["at_agent_environment_transitions"]: json.loads(f.read_text())
                      for f in sorted(d.glob("ckpt-*.json"))}
        return out
    for d in sorted((base / "runs" / fam).glob(f"{arm}-{fam}-s*")):
        s = int(d.name.rsplit("-s", 1)[1])
        out[s] = {}
        for f in sorted((d / "evals").glob("ckpt-*.json")):
            e = json.loads(f.read_text())
            out[s][int(e["at_agent_environment_transitions"])] = e
    return out


def at_target(evs: dict, target: int):
    """The evaluation whose checkpoint served `target` (the first at or above it), or None."""
    keys = sorted(k for k in evs if k >= target)
    if not keys or (target > 0 and keys[0] > 1.5 * target + 5000):
        return None
    return evs[keys[0]]


def matrix(evs_by_seed: dict, target: int, set_name: str, metric: str, mtype: str | None):
    rows = []
    for s in sorted(evs_by_seed):
        e = at_target(evs_by_seed[s], target)
        if e is None:
            continue
        pw = [w for w in e["per_world"] if w["world_id"].split("|")[0] == set_name and (not mtype or w["mtype"] ==
                                                                                       mtype)]
        rows.append([np.nan if w["metrics"][metric] is None else w["metrics"][metric] for w in pw])
    return np.asarray(rows, np.float64) if rows else None


def cmd_summarize(a) -> dict:
    out = {"schema": "crucible6/camv-summary/v1", "experiment_id": EXPERIMENT_ID, "development": True,
           "generated_utc": utc(), "commit": _git_head(), "families": {}}
    for fam in ("A2", "A1"):
        F = {"arms": {}, "diffs": {}}
        evs = {arm: load_evals(fam, arm, a.root) for arm in ARMS}
        evs = {k: v for k, v in evs.items() if v}
        for arm, by_seed in evs.items():
            F["arms"][arm] = {"seeds": sorted(by_seed), "checkpoints": {s: sorted(v) for s, v in by_seed.items()}}
        for tgt in TARGETS:
            for set_name in EVAL_EPISODES:
                for mt in (None,) + MTYPES:
                    for met in ("caused", "return", "ep_len", "share_APPLY_HEAT", "share_REACT", "share_GRASP",
                                "share_RELEASE", "share_EMIT"):
                        mats = {arm: matrix(by, tgt, set_name, met, mt) for arm, by in evs.items()}
                        mats = {k: v for k, v in mats.items() if v is not None and v.size}
                        if not mats:
                            continue
                        key = f"{tgt}|{set_name}|{mt or 'all'}|{met}"
                        st, reps = boot(mats, f"camv/{fam}/{key}")
                        for arm in mats:
                            F["arms"][arm].setdefault("cells", {})[key] = dict(st[arm], n_seeds=int(mats[arm].shape[0]))
                        for x, y in (("camed", "cam60"), ("camed", "ppo_icm"), ("cam60", "ppo_icm")):
                            if x in reps and y in reps:
                                from crucible6.benchmarks.statistical_analysis import bootstrap_ci
                                dd = reps[x] - reps[y]
                                F["diffs"].setdefault(f"{x}-{y}", {})[key] = {
                                    "delta": st[x]["mean"] - st[y]["mean"], "ci95": [float(v) for v in
                                                                                     bootstrap_ci(dd)]}
        F["concentration"] = concentration_summary(fam, a.root)
        out["families"][fam] = F
    out["d3"] = d3_summary(a.root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_json(RESULTS / "summary.json", out)
    (RESULTS / "summary.md").write_text(render(out))
    log(f"summary -> {RESULTS / 'summary.json'}, summary.md")
    return out


def d3_summary(root=None) -> dict:
    out = {}
    for f in sorted((Path(root or ROOT) / "scores").glob("*/*/summary.json")):
        d = json.loads(f.read_text())
        out[f"{f.parent.parent.name}/{f.parent.name}"] = {
            t: {"verdict": v["D3"]["verdict"], "failed_checks": v["D3"]["failed_checks"],
                "candidate_rate": v["D3"].get("candidate_rate"), "random_rate": v["D3"].get("random_rate")}
            for t, v in d["results"].items()} | {"seeds": d["seeds"], "transitions": d["checkpoint"]["transitions"]}
    return out


def _c(cell, d=3):
    if not cell:
        return "-"
    lo, hi = cell["ci95"]
    return f"{cell['mean']:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def _dc(cell, d=3):
    if not cell:
        return "-"
    lo, hi = cell["ci95"]
    return f"{cell['delta']:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def render(out: dict) -> str:
    L = ["# WS-CAMV development pilot: compact results (DEVELOPMENT; generated by camv_pilot.py summarize)", "",
         f"commit {out['commit']}, {out['generated_utc']}. Hierarchical bootstrap (worlds shared, seeds per arm), 2,000 "
         "replicates, percentile CI95. caused = the agent itself caused the world's primary manifestation at least "
         "once per agent-episode (attributed detector).", ""]
    for fam, F in out["families"].items():
        arms = [x for x in ARMS if x in F["arms"]]
        if not arms:
            continue
        L += [f"## {fam} ({FAMILIES[fam]})", "", "Seeds and checkpoints: " + "; ".join(
            f"{x}: seeds {F['arms'][x]['seeds']}" for x in arms), ""]
        for tgt in (TARGETS[-1], 300_000, 100_000):
            for met in ("caused", "return"):
                L += [f"### {met} at target {tgt:,}", "", "| set | type | " + " | ".join(arms) +
                      " | camed - cam60 | camed - ppo_icm |", "|---|---|" + "---|" * (len(arms) + 2)]
                for set_name in EVAL_EPISODES:
                    for mt in ("all",) + MTYPES:
                        key = f"{tgt}|{set_name}|{mt}|{met}"
                        row = [_c(F["arms"][x].get("cells", {}).get(key)) for x in arms]
                        row += [_dc(F["diffs"].get(p, {}).get(key)) for p in ("camed-cam60", "camed-ppo_icm")]
                        if any(v != "-" for v in row):
                            L.append(f"| {set_name} | {mt} | " + " | ".join(row) + " |")
                L.append("")
        conc = F.get("concentration") or {}
        if conc:
            L += ["### Intrinsic-signal concentration (training stream, evaluator-side context)", "",
                  "| run | window | decisions | relevant share of decisions | relevant share of positive r_int | "
                  "lift [CI95, 1e4-blocks] | mean r_int relevant / other | APPLY_HEAT / REACT / GRASP / RELEASE / EMIT "
                  "share of decisions |", "|---|---|---|---|---|---|---|---|"]
            for run, c in conc.items():
                for w, v in c.items():
                    if w == "all":
                        continue
                    gs = v["group_share"]
                    ci = v.get("lift_ci95_block_bootstrap")
                    L.append(f"| {run} | {w} | {v['decisions']:.0f} | {v['relevant_decision_share']:.4f} | "
                             f"{v.get('relevant_pos_intrinsic_share', float('nan')):.4f} | "
                             f"{v.get('lift', float('nan')):.2f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "") +
                             f" | {v.get('mean_r_int_relevant', float('nan')):+.3f} / "
                             f"{v.get('mean_r_int_other', float('nan')):+.3f} | "
                             + " / ".join(f"{gs[g]:.3f}" for g in ("APPLY_HEAT", "REACT", "GRASP", "RELEASE", "EMIT"))
                             + " |")
            L.append("")
    if out.get("d3"):
        L += ["## D3 (WS-DX integrated scoring, discovery.scoring; final checkpoint)", "",
              "| family / run group | seeds | transitions | " + " | ".join(MTYPES) + " |", "|---|---|---|" + "---|" * 5]
        for k, v in out["d3"].items():
            L.append(f"| {k} | {v['seeds']} | {v['transitions']:,} | " + " | ".join(
                (f"{v[t]['verdict']} ({', '.join(v[t]['failed_checks']) or 'all pass'}; cand "
                 f"{v[t]['candidate_rate'] if v[t]['candidate_rate'] is None else round(v[t]['candidate_rate'], 3)}"
                 f" vs random {v[t]['random_rate'] if v[t]['random_rate'] is None else round(v[t]['random_rate'], 3)})")
                if t in v else "-" for t in MTYPES) + " |")
        L.append("")
    return "\n".join(L) + "\n"


RELEVANT = {"APPLY_HEAT": (1,), "GRASP": (1,), "REACT": (2,), "RELEASE": (2,)}   # ctx bit that makes it relevant


def relevant_mask() -> np.ndarray:
    """[group, ctx] True where (action group, context) is a mechanism-relevant interaction (design 2, P1)."""
    m = np.zeros((len(GROUPS), 8), bool)
    for g, bits in RELEVANT.items():
        for c in range(8):
            if any(c & b for b in bits):
                m[GROUP_NAMES.index(g), c] = True
    return m


def concentration_of(acc: dict, windows=None, mtypes=None) -> dict:
    sel_w = slice(None) if windows is None else list(windows)
    sel_t = slice(None) if mtypes is None else [MTYPES.index(t) for t in mtypes]
    rm = relevant_mask()
    pick = lambda k: np.asarray(acc[k])[sel_w][:, sel_t].sum((0, 1))      # noqa: E731  [group, ctx]
    n, rp, r = pick("n"), pick("rpos"), pick("r")
    out = {"decisions": float(n.sum()), "relevant_decision_share": float(n[rm].sum() / max(n.sum(), 1)),
           "group_share": {g: float(n[i].sum() / max(n.sum(), 1)) for i, g in enumerate(GROUP_NAMES)},
           "relevant_group_share": {g: float(n[i][rm[i]].sum() / max(n.sum(), 1)) for i, g in enumerate(GROUP_NAMES)
                                    if rm[i].any()}}
    if rp.sum() > 0:
        out.update(relevant_pos_intrinsic_share=float(rp[rm].sum() / rp.sum()),
                   lift=float((rp[rm].sum() / rp.sum()) / max(out["relevant_decision_share"], 1e-12)),
                   mean_r_int_relevant=float(r[rm].sum() / max(n[rm].sum(), 1)),
                   mean_r_int_other=float(r[~rm].sum() / max(n[~rm].sum(), 1)),
                   mean_r_int_by_group={g: float(r[i].sum() / max(n[i].sum(), 1)) for i, g in enumerate(GROUP_NAMES)},
                   pos_intrinsic_share_by_group={g: float(rp[i].sum() / rp.sum()) for i, g in enumerate(GROUP_NAMES)})
    return out


def lift_ci(acc: dict, blocks: list, n: int = 2000, stream: str = "") -> list | None:
    """Percentile CI95 of the P1 lift by resampling the window's 1e4-transition blocks with replacement."""
    from crucible6.evalx.l1a2 import resample_indices
    rm = relevant_mask()
    nb = np.asarray(acc["n"])[blocks].sum(1)            # [blocks, group, ctx]
    rp = np.asarray(acc["rpos"])[blocks].sum(1)
    if rp.sum() <= 0 or len(blocks) < 2:
        return None
    idx = resample_indices(f"camv/lift/{stream}", n, len(blocks))
    vals = []
    for r in idx:
        nn, pp = nb[r].sum(0), rp[r].sum(0)
        if pp.sum() > 0 and nn[rm].sum() > 0:
            vals.append((pp[rm].sum() / pp.sum()) / (nn[rm].sum() / nn.sum()))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def concentration_summary(fam: str, root=None) -> dict:
    out = {}
    for d in sorted((Path(root or ROOT) / "runs" / fam).glob("*-s*")):
        f = d / "concentration.json"
        if not f.exists():
            continue
        acc = json.loads(f.read_text())["acc"]
        used = [b for b in range(NBLK) if np.asarray(acc["n"])[b].sum() > 0]
        out[d.name] = {"all": concentration_of(acc, used)}
        for wi in range(len(WINDOWS) - 1):
            lo, hi = WINDOWS[wi], WINDOWS[wi + 1]
            blocks = [b for b in used if lo <= b * BLOCK < hi]
            if not blocks:
                continue
            c = concentration_of(acc, blocks)
            c["lift_ci95_block_bootstrap"] = lift_ci(acc, blocks, stream=f"{d.name}/{lo}")
            c["by_mtype"] = {t: concentration_of(acc, blocks, [t]) for t in MTYPES}
            out[d.name][f"w{lo}-{hi}"] = c
        p1 = [b for b in used if 100_000 <= b * BLOCK]
        if p1:
            c = concentration_of(acc, p1)
            c["lift_ci95_block_bootstrap"] = lift_ci(acc, p1, stream=f"{d.name}/P1")
            c["by_mtype"] = {t: concentration_of(acc, p1, [t]) for t in MTYPES}
            out[d.name]["P1_window_1e5_end"] = c
    return out


def cmd_probe(a) -> dict:
    """EVALUATOR-SIDE model probe (development): does CAM's own ensemble disagreement, at a checkpoint, depend on
    mechanism-relevant context? Frozen object-path episodes on a set (FrozenView; knowledge_state checked); at every
    decision of every alive actor the disagreement d(s, c) of every candidate action c is computed from the actor's
    current belief (the variant's split-layer computation, applied to any CAM checkpoint, CAM-baseline's included),
    beside the evaluator-side context (reactant of the live law in the front cell, reactant carried, any matter in
    front). Reports, per action group, the mean centred disagreement u(s, c) = d(s, c) - mean_c' d(s, c') in states
    with and without the relevant context (z-scored by the overall RMS of u)."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.discovery import rollout as RO
    from crucible6.env.experience import Transition
    from crucible6.env.observation import ObservationLayout
    from crucible6.env.signals import signal
    from crucible6.learners.cam_variants import CamEnsDisAdapter
    from crucible6.learners.interface import FrozenView
    fam, arm = a.family, a.arm
    _, ws, recs = load_set(fam, a.set, a.root)
    cfg = ws.cfg
    if a.ckpt:
        path = Path(a.ckpt)
    else:
        st = json.loads((run_dir(fam, f"{arm}-{fam}-s{a.seed}", a.root) / "state.json").read_text())
        path = Path(st["latest_checkpoint"]["path"])
    blob = path.read_bytes()
    L = make_learner(arm, cfg, a.seed)
    L.load_checkpoint(blob)
    if not hasattr(L, "_cand_ids"):                                  # CAM-baseline: the same candidate labels
        sl = L.sl
        labels = list(L.space.labels)[: sl.featurize.MAX_CAND]
        L._cand_ids = __import__("torch").as_tensor(np.stack([L._label_ids(x) for x in labels]))
    before = L.knowledge_state()
    fv = FrozenView(L)
    obs_fn, tick = RO._world_fns(cfg, None)
    obs_fn, tick = jax.jit(obs_fn), jax.jit(tick)
    pp, ps = ws.padded()
    aux = {k: np.asarray(v) for k, v in __import__("crucible6.discovery.disc_metric", fromlist=["x"]).record_aux(
        recs).items()}
    state = {k: jnp.asarray(v) for k, v in ps.items()}
    layout = ObservationLayout(cfg)
    B, A = len(ws), cfg.n_agents
    T = int(a.ticks or cfg.horizon)
    fv.reset_episode_state(None)
    dirs = np.asarray(schema.DIRS)
    reac = np.stack([np.asarray(pp["rx_reactants"])[b, int(aux["rx"][b])] > 0 for b in range(B)])     # [B, K]
    rows = []
    obs = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, state)).items()}
    for t in range(T):
        o5 = layout.split({k: v.reshape((B * A,) + v.shape[2:]) for k, v in obs.items()})
        act = fv.act(o5)
        d_all = CamEnsDisAdapter.ensemble_disagreement_all(L, L.state).numpy()              # [B*A, C]
        s0 = {k: np.asarray(v) for k, v in jax.device_get(state).items()}
        alive = s0["agent_alive"] > 0
        pos, dr = s0["agent_pos"].astype(int), s0["agent_dir"].astype(int)
        fr = pos + dirs[dr]
        H, W = s0["cell_matter"].shape[1:3]
        inb = (fr[..., 0] >= 0) & (fr[..., 0] < H) & (fr[..., 1] >= 0) & (fr[..., 1] < W)
        fy, fx = np.clip(fr[..., 0], 0, H - 1), np.clip(fr[..., 1], 0, W - 1)
        fm = s0["cell_matter"][np.arange(B)[:, None], fy, fx] * inb[..., None]
        front_reac = np.any((fm > 0) & reac[:, None, :], -1)
        carry_reac = np.any((s0["agent_carry"] > 0) & reac[:, None, :], -1)
        front_matter = np.any(fm > 0, -1)
        mt = np.repeat(np.asarray([MTYPES.index(r["mtype"]) for r in recs])[:, None], A, 1)
        sel = alive.reshape(-1)
        rows.append(np.concatenate([d_all[sel], np.stack([front_reac.reshape(-1)[sel], carry_reac.reshape(-1)[sel],
                                                          front_matter.reshape(-1)[sel], mt.reshape(-1)[sel]], 1)],
                                   1))
        phys = np.asarray(act.physical_action_id, np.int32).reshape(B, A)
        s1, rec, _, _ = tick(pp, state, jnp.asarray(phys), {})
        r = np.asarray(signal(jnp, cfg, MODE, state, s1))
        obs2 = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, s1)).items()}
        alive1 = np.asarray(s1["agent_alive"]) > 0
        valid = np.asarray(rec["valid"], bool)
        fv.observe(Transition(o5, act, layout.split({k: v.reshape((B * A,) + v.shape[2:]) for k, v in obs2.items()}),
                              np.where(valid, r, 0.0).reshape(-1).astype(np.float32), (valid & ~alive1).reshape(-1),
                              (valid & alive1).reshape(-1) if t == T - 1 else np.zeros(B * A, bool),
                              valid.reshape(-1)))
        state, obs = s1, obs2
        if not alive1.any():
            break
    fv.close()
    if L.knowledge_state() != before:
        raise RuntimeError("probe changed the learner's knowledge state")
    X = np.concatenate(rows, 0)
    C = len(GID)
    d, ctx = X[:, :C], X[:, C:].astype(int)
    u = d - d.mean(1, keepdims=True)
    rms = float(np.sqrt(np.mean(u ** 2)))
    out = {"arm": arm, "family": fam, "seed": int(a.seed), "set": a.set, "checkpoint": str(path),
           "checkpoint_sha256": hashlib.sha256(blob).hexdigest(), "decisions": int(len(X)), "ticks": T,
           "mean_d": float(d.mean()), "rms_u": rms, "u_over_d": rms / max(float(d.mean()), 1e-30), "groups": {}}
    for g, ids in GROUPS.items():
        ug = u[:, ids].mean(1) / max(rms, 1e-30)
        cell = {"all": float(ug.mean())}
        for name, k in (("front_reactant", 0), ("carried_reactant", 1), ("front_matter", 2)):
            on = ctx[:, k] == 1
            cell[name] = {"with": float(ug[on].mean()) if on.any() else None, "without": float(ug[~on].mean()),
                          "n_with": int(on.sum())}
        out["groups"][g] = cell
    f = Path(a.root or ROOT) / "probe" / fam / f"{arm}-s{a.seed}-{a.set}-{out['checkpoint_sha256'][:12]}.json"
    atomic_json(f, out)
    log(json.dumps({g: {k: (round(v["with"], 3) if isinstance(v, dict) and v["with"] is not None else v)
                        for k, v in c.items()} for g, c in out["groups"].items()}))
    log(f"probe -> {f}")
    return out


def cmd_status(a) -> dict:
    out = {}
    for f in sorted((Path(a.root or ROOT) / "runs").glob("*/*/state.json")):
        st = json.loads(f.read_text())
        out[st["run_id"]] = {"status": st["status"], "transitions": st["agent_environment_transitions"],
                             "updated": st["updated_utc"], "pid": st.get("pid"),
                             "checkpoints": [c["agent_environment_transitions"] for c in st["checkpoints"]]}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--family", default="A2")
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("train")
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-transitions", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--soft-wall-s", type=float, default=None)
    p.add_argument("--cpus", default="32,88")
    p.add_argument("--wall", type=float, default=36000)
    p = sub.add_parser("exteval")
    p.add_argument("--arm", required=True, choices=("cam60", "ppo_icm"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--targets", type=lambda s: [int(float(x)) for x in s.split(",")],
                   default=[0, 100_000, 300_000, 1_000_000])
    p = sub.add_parser("score")
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--target", type=lambda s: s if s == "final" else int(float(s)), default="final")
    p.add_argument("--types", default=None)
    p = sub.add_parser("probe")
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--arm", required=True, choices=CAM_ARMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", default="heldout")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--ticks", type=int, default=None)
    sub.add_parser("summarize")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    a.root = Path(a.root) if a.root else None
    return {"pools": cmd_pools, "train": cmd_train, "exteval": cmd_exteval, "score": cmd_score,
            "summarize": cmd_summarize, "status": cmd_status, "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
