#!/usr/bin/env python
"""Phase 2 DEVELOPMENT PILOT (WS-EXP, Crucible 6 recovery round R1; RECOVERY_DIRECTIVE section 6): uniform random vs
frozen random-initialised policy vs recurrent PPO vs CAM-baseline on mixed Family A worlds. Development data only,
never confirmatory. The protocol (arms, signal, worlds, budgets, metrics, criteria) is PROTOCOL.md next to this file,
committed before any training run.

    phase2_pilot.py pools                                  # build and cache every world set (evaluator records apart)
    phase2_pilot.py train --arm ppo --seed 0               # one bounded, resumable run
    phase2_pilot.py train --arm ppo --seed 0 --resume      # continue from the run's latest checkpoint
    phase2_pilot.py eval --run ppo-s0                      # re-evaluate the run's kept checkpoints (JSON only)
    phase2_pilot.py score --arm ppo --budget 1000000       # D3 (five types) and, for CAM, D1/D2 on kept checkpoints
    phase2_pilot.py summarize                              # compact results -> experiments/discovery/phase2/results
    phase2_pilot.py status

Everything reuses the integrated machinery: benchmarks.runner (FusedRunner / ObjectRunner, budgets, accounting),
telemetry.writer (crucible6.run_record v2), learners.* adapters, gen.disc (Family A worlds), discovery.rollout +
disc_metric.attributed_detector (evaluator-side manifestation detection with attribution), discovery.disc_verifier
(D3), discovery.capability_scoring (D1/D2 through predict_action_effect), discovery.registry.

Isolation: learners receive only the v5 observation and the declared `intake` signal (harness and rollout engine).
Mechanism records live in the evaluator directory and only in evaluator objects of this process (procedural
isolation, as in L1-C, L4-T and WS-DX's verifier); tests/test_phase2_pilot.py checks what reaches a learner.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import shlex
import signal
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
if str(C6 / "src") not in sys.path:
    sys.path.insert(0, str(C6 / "src"))

ROOT = Path(os.environ.get("PHASE2_ROOT", "/workspace/crucible6-runs/exp/phase2"))
RESULTS = HERE / "results"

EXPERIMENT_ID = "c6-phase2-dev-pilot-1"
PROTOCOL = "experiments/discovery/phase2/PROTOCOL.md"
ARMS = ("random", "frozen", "ppo", "cam", "wm_dreamer", "wm_dreamer_frozen", "ppo_icm", "cam60")
# CAM arms by adapter version (lead 2026-12-09): `cam` = the pilot's CAM-baseline on adapter 5.0 (C6-CAM-1), `cam60` =
# CAM-baseline on adapter 6.0 (c6/cam-4, PROTOCOL.md amendment C); separate arms, never pooled
CAM_ARMS = ("cam", "cam60")
CAM_ARM_ADAPTER = {"cam": "5.0", "cam60": "6.0"}
CAM_ARM_THREADS = {"cam": None, "cam60": 2}       # None = the adapter default (8); cam60: WS-PERF packing, 2 threads
CAM_LABELS = {"5.0": "CAM-baseline, adapter 5.0 (C6-CAM-1: stale chunks after deaths)",
              "6.0": "CAM-baseline, adapter 6.0 (C6-CAM-1 fixed: epoch-aligned segments; c6/cam-4)"}
# arms 5-6 (wm_dreamer with its matched untrained control, ppo_icm) were added after the pilot started (PROTOCOL.md
# amendment B; branch c6/exp-wm): development arms, reported separately
ADDED_ARMS = ("wm_dreamer", "wm_dreamer_frozen", "ppo_icm")
ARM_FAMILY = {"random": "random", "frozen": "frozen", "ppo": "ppo_rnn", "cam": "cam", "cam60": "cam",
              "wm_dreamer": "dreamer",
              "wm_dreamer_frozen": "frozen", "ppo_icm": "curiosity"}
# the frozen-initial-weights control of each arm in D3 (paired by seed) and the D1/D2 in-context path
INIT_ARM = {"random": "random", "frozen": "frozen", "ppo": "frozen", "wm_dreamer": "wm_dreamer_frozen",
            "wm_dreamer_frozen": "wm_dreamer_frozen", "ppo_icm": "ppo_icm"}
IN_CONTEXT_ARMS = ("wm_dreamer", "wm_dreamer_frozen")
# scoring on this branch uses feat's verifiers (WS-DX D6-94): outputs under scores/<SCORE_TAG>/, registry ids tagged,
# never mixed with the integrated (integ-d692) verifier's outputs in scores/ (amendment B)
SCORE_TAG = "feat-d694"
PSTORE_WORLDS = 64                              # in-context D1/D2 marginal controls (predictive_study store size)
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
MODE = "intake"                                 # the ONE declared signal (env.signals, D6-22), every arm
FAMILY = "A-mixed"
N_SLOTS = 32                                    # world slots in training (2 agents each: 64 actors), every arm
PPO_T = 64                                      # rollout length of the fused path (PPO hp.n_steps)
DEFAULT_BUDGET = {"random": 1_000_000, "frozen": 1_000_000, "ppo": 10_000_000, "cam": 1_000_000, "cam60": 1_000_000,
                  "wm_dreamer": 1_000_000, "wm_dreamer_frozen": 1_000_000, "ppo_icm": 1_000_000}
# pools: name -> (split, n or None, per type or None)
POOLS = {"train": ("train", 200, None), "heldout": ("test-same", None, 16), "novel": ("test-novel", None, 8)}
FAMILIAR_PER_TYPE = 8                           # familiar-layout evaluation subset of the train pool
D3_WORLDS = 32                                  # per type and split (verifier calibration size)
EVAL_SETS = ("heldout", "novel", "familiar")
EVAL_EPISODES = {"heldout": 4, "novel": 2, "familiar": 2}   # independent episodes per world in one batch
KEEP_TARGETS = (0, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)   # CAM checkpoints kept on disk
D3_BUDGETS = (100_000, 1_000_000, 10_000_000)
# test hooks only (tests/test_phase2_pilot.py): a pilot run never changes them
CAM_OVERRIDES = None                            # None = CAM-baseline exactly (no hyperparameter or numeric change)
EVAL_TICKS = None                               # None = the configuration horizon


# ================================================================================================ utilities
def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a) -> None:
    print(f"[{utc()}]", *a, flush=True)


def atomic_json(path: Path, obj, mode: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jd))
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ppo_hp():
    from crucible6.benchmarks.runner import L1_PPO
    from crucible6.learn.ppo_rnn import PPOHParams
    return PPOHParams(**L1_PPO)


def paths(root: Path = None) -> dict:
    r = Path(root or ROOT)
    return {"root": r, "pools": r / "pools", "evaluator": r / "evaluator", "runs": r / "runs", "scores": r / "scores",
            "registry": r / "registry"}


def private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


# ================================================================================================ pools
def balanced_seeds(split: str, per_type: int) -> list:
    """The first `per_type` development seeds of each mechanism type (A-mixed draws type MTYPES[seed % 5]), in
    dev_seeds order."""
    from crucible6.gen import disc
    got = {t: [] for t in MTYPES}
    n = 0
    while any(len(v) < per_type for v in got.values()):
        n += 40 * per_type
        got = {t: [] for t in MTYPES}
        for s in disc.dev_seeds(FAMILY, n, split):
            t = MTYPES[int(s) % len(MTYPES)]
            if len(got[t]) < per_type:
                got[t].append(int(s))
    chosen = set(sum(got.values(), []))
    return [int(s) for s in disc.dev_seeds(FAMILY, n, split) if int(s) in chosen]


def pool_specs() -> dict:
    """name -> (family, split, requested seeds); the D3 / D1 sets are WS-DX's per-type family sets."""
    from crucible6.gen import disc
    out = {}
    for name, (split, n, per_type) in POOLS.items():
        seeds = disc.dev_seeds(FAMILY, n, split) if n else balanced_seeds(split, per_type)
        out[name] = (FAMILY, split, seeds)
    for t in MTYPES:
        out[f"d3-fresh-{t}"] = (f"A-{t}", "val", disc.dev_seeds(f"A-{t}", D3_WORLDS, "val"))
        out[f"d3-novel-{t}"] = (f"A-{t}", "test-novel", disc.dev_seeds(f"A-{t}", D3_WORLDS, "test-novel"))
    out["intake-store"] = ("A-intake", "train", disc.dev_seeds("A-intake", D3_WORLDS, "train"))
    for t in MTYPES:                         # amendment B: train-split stores of the in-context D1/D2 controls
        out[f"pstore-{t}"] = (f"A-{t}", "train", disc.dev_seeds(f"A-{t}", PSTORE_WORLDS, "train", start=1000))
    return out


def ws_of(pool, name: str, family: str, split: str):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "phase2 development set", "pool": name, "family": family, "split": split,
                      "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def cmd_pools(a) -> dict:
    from crucible6.env.pool import WorldPool, assert_disjoint, generator_source_hash
    from crucible6.gen import disc
    P = paths(a.root)
    P["pools"].mkdir(parents=True, exist_ok=True)
    ev = private_dir(P["evaluator"])
    specs = pool_specs()
    only = set(a.only.split(",")) if a.only else None
    built = {}
    for name, (family, split, seeds) in specs.items():
        if only and name not in only:
            continue
        cfg = disc.family_config(family)
        pool = WorldPool._load(cfg, P["pools"], name)
        rp = ev / f"records-{name}.json"
        if pool is None or not rp.exists():
            t0 = time.time()
            log(f"pool {name}: {family}/{split}, {len(seeds)} worlds, {a.workers} workers")
            pool, recs = disc.build_pool(family, len(seeds), split, workers=a.workers, seeds=seeds)
            pool._save(P["pools"], name)
            disc.save_records(rp, recs)
            os.chmod(rp, 0o600)
            log(f"pool {name}: built in {time.time() - t0:.0f}s")
        built[name] = pool
    # disjointness of every requested and used seed across sets (familiar is a subset of train by design)
    names = sorted(built)
    assert_disjoint(*[built[n] for n in names])
    man = {"schema": "crucible6/phase2-pools/v1", "experiment_id": EXPERIMENT_ID, "development": True,
           "generator_source_hash": generator_source_hash(), "created_utc": utc(), "pools": {},
           "disjoint_checked": names}
    for name in names:
        family, split, seeds = specs[name]
        ws = ws_of(built[name], name, family, split)
        recs = json.loads((ev / f"records-{name}.json").read_text())
        man["pools"][name] = {"family": family, "split": split, "n_worlds": len(ws),
                              "seeds_requested": [int(s) for s in built[name].seeds],
                              "seeds_used": [int(s) for s in built[name].seeds_used],
                              "content_sha256": ws.content_sha256(),
                              "pool_npz_sha256": sha256_file(P["pools"] / f"pool-{name}.npz"),
                              "records_sha256": sha256_file(ev / f"records-{name}.json"),
                              "mtype_counts": {t: sum(r["mtype"] == t for r in recs) for t in MTYPES}}
    if "train" in built:
        recs = json.loads((ev / "records-train.json").read_text())
        idx = familiar_indices(recs)
        sub = ws_of(built["train"], "train", FAMILY, "train").subset(idx)
        man["pools"]["familiar"] = {"family": FAMILY, "split": "train (subset)", "n_worlds": len(idx),
                                    "train_indices": idx, "content_sha256": sub.content_sha256(),
                                    "mtype_counts": {t: sum(recs[i]["mtype"] == t for i in idx) for t in MTYPES}}
    old = P["pools"] / "manifest.json"
    if old.exists() and only:                 # keep the earlier sets AND the record of their disjointness check
        prev = json.loads(old.read_text())
        prev["pools"].update(man["pools"])
        man["pools"] = prev["pools"]
        man["disjoint_checks"] = prev.get("disjoint_checks") or [
            {"utc": prev.get("created_utc"), "names": prev.get("disjoint_checked", []), "result": "pass"}]
        man["disjoint_checks"].append({"utc": man["created_utc"], "names": names, "result": "pass"})
        man["disjoint_checked"] = sorted(set(prev.get("disjoint_checked", [])) | set(names))
        man["created_utc"] = prev.get("created_utc", man["created_utc"])
    atomic_json(P["pools"] / "manifest.json", man)
    log(json.dumps({k: (v["n_worlds"], v["content_sha256"][:16], v["mtype_counts"]) for k, v in man["pools"].items()}))
    return man


def familiar_indices(train_records: list) -> list:
    got = {t: [] for t in MTYPES}
    for i, r in enumerate(train_records):
        if len(got[r["mtype"]]) < FAMILIAR_PER_TYPE:
            got[r["mtype"]].append(i)
    return sorted(sum(got.values(), []))


def load_pool(name: str, root=None):
    """(WorldPool, WorldSet, records) of a cached pool; refuses a pool whose content differs from the manifest."""
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    P = paths(root)
    man = json.loads((P["pools"] / "manifest.json").read_text())
    if name == "familiar":
        pool, ws, recs = load_pool("train", root)
        idx = man["pools"]["familiar"]["train_indices"]
        sub = ws.subset(idx)
        if sub.content_sha256() != man["pools"]["familiar"]["content_sha256"]:
            raise RuntimeError("familiar subset differs from the manifest")
        return None, sub, [recs[i] for i in idx]
    m = man["pools"][name]
    cfg = disc.family_config(m["family"])
    pool = WorldPool._load(cfg, P["pools"], name)
    if pool is None:
        raise FileNotFoundError(f"pool {name} not built (run `pools`)")
    ws = ws_of(pool, name, m["family"], m["split"])
    if ws.content_sha256() != m["content_sha256"]:
        raise RuntimeError(f"pool {name}: content sha256 differs from the manifest")
    rp = P["evaluator"] / f"records-{name}.json"
    if sha256_file(rp) != m["records_sha256"]:
        raise RuntimeError(f"pool {name}: evaluator records differ from the manifest")
    return pool, ws, json.loads(rp.read_text())


# ================================================================================================ learners
def make_learner(arm: str, cfg, seed: int):
    """A fresh, initialised v5 learner of an arm (the same constructor for training and every evaluation)."""
    if arm == "random":
        from crucible6.learners.baselines import RandomLearner
        return RandomLearner(cfg, seed)
    if arm == "frozen":
        from crucible6.learners.baselines import FrozenLearner
        return FrozenLearner(cfg, seed, hp=ppo_hp())
    if arm == "ppo":
        from crucible6.learners.ppo_adapter import RecurrentPPO
        return RecurrentPPO(cfg, seed, hp=ppo_hp())
    if arm in CAM_ARMS:
        import inspect

        from crucible6.learners.cam_adapter import CamAdapter
        ov = dict(CAM_OVERRIDES or {})
        if CAM_ARM_THREADS[arm] and "threads" not in ov:
            ov["threads"] = CAM_ARM_THREADS[arm]
        kw = {}
        if "adapter_version" in inspect.signature(CamAdapter.__init__).parameters:
            kw["adapter_version"] = CAM_ARM_ADAPTER[arm]        # 5.0 for the pilot's checkpoints (6.0 refuses them)
        elif arm != "cam":
            raise RuntimeError(f"{arm} needs CAM adapter {CAM_ARM_ADAPTER[arm]} (c6/cam-4); this checkout has 5.0")
        L = CamAdapter("CAM-baseline", overrides=ov or None, **kw)
        L.initialize(cfg, seed)
        return L
    if arm in ("wm_dreamer", "wm_dreamer_frozen"):
        from crucible6.learners.world_model_adapter import make_wm_learner
        return make_wm_learner(arm, cfg, seed)                     # learn.wm.dreamer.PHASE2_HP
    if arm == "ppo_icm":
        from crucible6.learners.curiosity_adapter import make_curiosity_learner
        return make_curiosity_learner("ppo_icm", cfg, seed, ppo_hp())   # EXACTLY the ppo arm's PPOHParams
    raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")


CAM_V50 = "v5.0 (stale chunks after deaths)"
CAM_V50_DEFECT = ("C6-CAM-1 (pending; WS-PERF c6/cam-3 docs/CAM_PERF.md): after agents die the adapter's per-actor "
                  "32-step chunks fall out of phase and carry across updates; from about update 5 on 54-63 of 64 "
                  "chunks began before the previous update and sl's replay mismatch rises from about 5e-8 to "
                  "0.07-0.13, so CAM's PPO updates are partly off-policy, unlike the original CAM's lock-step "
                  "segments. WS-CAM fixes it on c6/cam-4 (versioned adapter). Never pool v5.0 results with results "
                  "of the fixed adapter (lead, 2026-12-08)")


def canonical_adapter(label) -> str | None:
    """'5.0' / '6.0' from any CAM adapter label this pilot wrote ('v5.0 (stale chunks after deaths)' before the
    lead's 2026-12-09 label, CAM_LABELS after); other labels unchanged; None for non-CAM runs."""
    if label is None:
        return None
    s = str(label)
    for v in ("5.0", "6.0"):
        if s == v or f"adapter {v}" in s or s.startswith(f"v{v}"):
            return v
    return s


def cam_adapter_identity(L=None) -> dict:
    """The CAM adapter version of a LEARNER (its own L.adapter_version on c6/cam-4 and later; 5.0 on the pilot's
    code, whose module has ADAPTER_VERSION 1 and no version argument), its label and implementation."""
    from crucible6.learners import cam_adapter as CA
    v = getattr(L, "adapter_version", None)
    if v is None:
        v = "5.0" if CA.ADAPTER_VERSION == 1 else str(CA.ADAPTER_VERSION)
    impl = getattr(L, "impl", None) or "reference (c6/cam-2 code path; no impl option before c6/cam-4)"
    out = {"adapter_label": CAM_LABELS.get(str(v), f"CAM adapter {v}"), "adapter_version": str(v),
           "implementation": impl, "threads": None if L is None else (getattr(L, "cfg", {}) or {}).get("threads"),
           "module": CA.__name__, "module_adapter_version": CA.ADAPTER_VERSION,
           "module_sha256": sha256_file(CA.__file__)}
    if str(v) == "5.0":
        out["defect"] = CAM_V50_DEFECT
    return out


def learner_version(arm: str, L=None) -> dict:
    if arm in CAM_ARMS:
        return dict({"name": "CAM-baseline", "arm": arm}, **cam_adapter_identity(L))
    if arm in ("wm_dreamer", "wm_dreamer_frozen"):
        import dataclasses as _dc
        from crucible6.learn.wm.dreamer import PHASE2_HP
        from crucible6.learners import world_model_adapter as WA
        return {"name": arm, "factory": "learners.world_model_adapter.make_wm_learner", "adapter_version":
                WA.ADAPTER_VERSION, "hparams": "learn.wm.dreamer.PHASE2_HP", "PHASE2_HP": _dc.asdict(PHASE2_HP),
                "module_sha256": sha256_file(WA.__file__), "added_by": "PROTOCOL.md amendment B",
                "hp_selection": "PHASE2_HP selected by WS-WM on development intake worlds (docs/WM_LEARNERS.md 3)"}
    if arm == "ppo_icm":
        from crucible6.learners import curiosity_adapter as CU
        return {"name": arm, "factory": "learners.curiosity_adapter.make_curiosity_learner",
                "ppo_hparams": ppo_hp().to_dict(), "icm_hparams": "learn.wm.icm.ICMHParams() defaults",
                "module_sha256": sha256_file(CU.__file__), "added_by": "PROTOCOL.md amendment B"}
    from crucible6.learners import baselines
    return {"name": {"random": "RandomLearner", "frozen": "FrozenLearner", "ppo": "RecurrentPPO"}[arm],
            "contract": baselines.CONTRACT_VERSION, "hparams": None if arm == "random" else ppo_hp().to_dict()}


# ================================================================================================ evaluation
@dataclasses.dataclass
class EvalSet:
    name: str
    ws: object
    records: list
    episodes: int
    tiled: object = None
    padded: tuple = None
    aux: dict = None

    def prepare(self):
        import jax.numpy as jnp
        from crucible6.discovery import disc_metric as DM
        self.tiled = self.ws.tile(self.episodes) if self.episodes > 1 else self.ws
        self.padded = self.tiled.padded()
        self.aux = {k: jnp.asarray(v) for k, v in DM.record_aux(self.records * self.episodes).items()}
        return self


def episode_metrics(ep, es: EvalSet, T: int) -> dict:
    """Per agent-episode values -> per world (mean over E episodes x agents alive at the start) -> per type and
    overall (mean over worlds). caused = the agent ITSELF caused the world's primary manifestation at least once
    (disc_metric.attributed_detector); return = declared intake return (net credited chemistry / 16)."""
    W, E = len(es.ws), es.episodes
    tot = ep.totals()
    valid = ep.rec["valid"].astype(bool)                                # [T, B, A]
    alive0 = valid[0]
    energy_end = np.where(valid[-1], np.maximum(0, ep.rec["energy"][-1] + ep.rec["denergy"][-1]), 0)
    caused_ticks = (ep.rec["disc_agents"].astype(bool) & valid).sum(0) if "disc_agents" in ep.rec else None
    agent = {"caused": tot["caused"].astype(np.float64), "caused_ticks": caused_ticks.astype(np.float64),
             "return": tot["net_chem"] / 16.0, "net_chem": tot["net_chem"].astype(np.float64),
             "net_positive": tot["net_positive"].astype(np.float64), "ep_len": tot["ep_len"].astype(np.float64),
             "survived": valid[-1].astype(np.float64), "energy_end": energy_end.astype(np.float64),
             "react_ok": tot["react_ok"].astype(np.float64), "react_tries": tot["react_tries"].astype(np.float64)}
    m0 = alive0.reshape(E, W, -1)
    per_world = {}
    for k, v in agent.items():
        v = v.reshape(E, W, -1)
        per_world[k] = np.where(m0.any((0, 2)), (v * m0).sum((0, 2)) / np.maximum(m0.sum((0, 2)), 1), np.nan)
    trig = np.any(ep.world["disc_trigger"], axis=0).reshape(E, W).mean(0)      # world-episode trigger (WS-FAM q)
    per_world["world_trigger"] = trig
    mt = np.asarray([r["mtype"] for r in es.records])

    def agg(sel):
        return {k: (float(np.nanmean(v[sel])) if sel.any() else None) for k, v in per_world.items()}
    out = {"set": es.name, "n_worlds": W, "episodes_per_world": E, "agent_episodes": int(alive0.sum()),
           "ticks": int(T), "overall": agg(np.ones(W, bool)),
           "by_mtype": {t: dict(agg(mt == t), n_worlds=int((mt == t).sum())) for t in MTYPES},
           "per_world": [{"world_id": f"{es.name}|{es.ws.aliases[w]}", "mtype": str(mt[w]), "n_episodes": E,
                          "metrics": {k: (None if np.isnan(v[w]) else float(v[w])) for k, v in per_world.items()}}
                         for w in range(W)],
           "evaluation_transitions": int(valid.sum()), "evaluation_environment_ticks": int(T * len(es.tiled)),
           "checks": dict(ep.checks)}
    return out


class Phase2Evaluator:
    """Frozen-checkpoint evaluation (Part III 12) on the held-out, novel-mechanism and familiar-layout sets, with
    evaluator-side manifestation detection and attribution. Every call builds a FRESH learner from the checkpoint
    bytes; fused arms act through the jitted discovery rollout engine given only the policy params of a FrozenView,
    object arms (CAM) through FrozenView act / observe (episode state only). knowledge_state() must be byte-identical
    afterwards. Nothing returns to training; evaluation transitions are counted separately by the harness."""

    def __init__(self, arm: str, cfg, seed: int, sets: list, capability_sets: dict | None = None,
                 out_dir: Path | None = None):
        from crucible6.discovery import disc_metric as DM
        self.arm, self.cfg, self.seed = arm, cfg, int(seed)
        self.sets = [s.prepare() if s.tiled is None else s for s in sets]
        self.det = DM.attributed_detector(cfg)
        self.T = int(EVAL_TICKS or cfg.horizon)
        self.core0 = None
        self.cap = capability_sets                       # CAM: {"fresh": (ws, recs), "store": (ws, recs)} for D1/D2
        self.caps = sorted(make_learner(arm, cfg, seed).capabilities())
        self._q = None
        self.out_dir = out_dir

    def protocol(self) -> dict:
        """The declared evaluation protocol (run_start.evaluation_protocol on feat's harness)."""
        return {"evaluation_mode": "frozen_weights", "weights_frozen": True, "fresh_learner_per_rollout": True,
                "evaluator": "phase2_pilot.Phase2Evaluator", "sets": {s.name: {"set_id": s.ws.provenance["set_id"],
                                                                              "n_worlds": len(s.ws),
                                                                              "episodes_per_world": s.episodes}
                                                                     for s in self.sets},
                "ticks": self.T, "signal": MODE, "detector": "disc_metric.attributed_detector",
                "episode_state_reset": "every evaluation episode (one episode per world copy)",
                "capability_d1_d2": "first-observation A-intake reward queries" if self.cap else "UNAVAILABLE"}

    def _fresh(self, blob: bytes):
        L = make_learner(self.arm, self.cfg, self.seed)
        L.load_checkpoint(blob)
        return L

    def run_set(self, blob: bytes, es: EvalSet) -> tuple:
        from crucible6.discovery import rollout as RO
        from crucible6.learners.interface import EvaluationViolation, FrozenView
        L = self._fresh(blob)
        before = L.knowledge_state()
        fv = FrozenView(L)
        core = fv.fused_core()
        label = f"crucible6/phase2/eval/{es.name}/{self.arm}/s{self.seed}"
        if core is not None:
            if self.core0 is None:
                self.core0 = core
            elif type(core) is not type(self.core0) or core.hparams() != self.core0.hparams():
                raise RuntimeError("checkpoint core differs from the evaluator's compiled core")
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

    def capability(self, blob: bytes) -> dict:
        """D1/D2 reward-prediction metrics (capability_scoring) on the A-intake fresh lab queries; UNAVAILABLE for a
        learner without predict_action_effect."""
        from crucible6.discovery import capability_scoring as CS
        caps = self.caps
        if "predict_action_effect" not in caps or not self.cap:
            return {"status": "UNAVAILABLE", "declared_capabilities": caps,
                    "note": "D1 / D2 need predict_action_effect or predict_future (levels.applicability)"}
        if self._q is None:
            ws, recs = self.cap["fresh"]
            self._q = CS.lab_queries(ws, recs)
            sws, srec = self.cap["store"]
            self._marg = CS.MarginalPredictor(CS.lab_queries(sws, srec))
        q, W = self._q, len(self.cap["fresh"][0])
        pred = CS.CapabilityPredictor(f"{self.arm}-s{self.seed}", lambda s: make_learner(self.arm, self.cfg, s), blob,
                                      self.seed)                 # a fresh FrozenView learner per call (WS-DX path)
        vals = CS._score(pred, q)
        cand = CS.world_metrics(vals, q, W)
        out = {"status": pred.status.get("status", "ok"), "n_queries": int(len(q["truth"])), "n_worlds": W,
               "discrimination": float(np.nanmean(cand["discrimination"])), "neg_mse": float(np.nanmean(
                   cand["neg_mse"])), "per_world": {k: v.tolist() for k, v in cand.items()},
               "pred_by_kind": {k: float(np.mean(vals[q["kind"] == k])) for k in np.unique(q["kind"])},
               "truth_by_kind": {k: float(np.mean(q["truth"][q["kind"] == k])) for k in np.unique(q["kind"])},
               "not_scoreable_outputs": pred.status.get("not_scoreable")}
        for nm, pr in (("zero", CS.ZeroPredictor()), ("marginal", self._marg)):
            m = CS.world_metrics(CS._score(pr, q), q, W)
            out[f"control_{nm}"] = {"discrimination": float(np.nanmean(m["discrimination"])),
                                    "neg_mse": float(np.nanmean(m["neg_mse"]))}
        return out

    def __call__(self, checkpoint: bytes) -> dict:
        t0, c0 = time.time(), time.process_time()
        sha = hashlib.sha256(checkpoint).hexdigest()
        res, per_world, n_tr, n_ticks = {}, [], 0, 0
        for es in self.sets:
            ep = self.run_set(checkpoint, es)
            m = episode_metrics(ep, es, self.T)
            n_tr += m.pop("evaluation_transitions")
            n_ticks += m.pop("evaluation_environment_ticks")
            per_world += m.pop("per_world")
            res[es.name] = m
        cap = self.capability(checkpoint)          # lab queries: single-step predictions, not environment transitions
        out = {"checkpoint_sha256": sha, "eval_set_id": "+".join(f"{s.name}:{s.ws.provenance['set_id']}" for s in
                                                                 self.sets),
               "evaluation_transitions": int(n_tr), "evaluation_environment_ticks": int(n_ticks),
               "n_steps": self.T, "n_episodes": int(self.sets[0].episodes), "frozen": True,
               "knowledge_state_unchanged": True,
               "evaluation_path": "object" if self.arm in CAM_ARMS else "fused", "kind": "competence",
               "metrics": {"sets": res, "capability_d1_d2": cap, "headline": {
                   s: {"return": res[s]["overall"]["return"], "caused": res[s]["overall"]["caused"],
                       "survived": res[s]["overall"]["survived"],
                       "caused_by_mtype": {t: res[s]["by_mtype"][t]["caused"] for t in MTYPES}} for s in res}},
               "per_world": per_world,
               "evaluation_distribution": {"family": FAMILY, "split": "test-same (heldout) / test-novel (novel) / "
                                           "train subset (familiar)", "n_worlds": sum(len(s.ws) for s in self.sets),
                                           "sets": {s.name: s.ws.provenance["set_id"] for s in self.sets},
                                           "development": True},
               "evaluator": {"name": "phase2_pilot.Phase2Evaluator", "detector": "disc_metric.attributed_detector",
                             "engine": "discovery.rollout", "ticks": self.T,
                             "episodes_per_world": {s.name: s.episodes for s in self.sets},
                             "signal": MODE, "wall_s": time.time() - t0, "cpu_s_main": time.process_time() - c0}}
        return out


def build_evaluator(arm: str, cfg, seed: int, root=None, sets=EVAL_SETS) -> Phase2Evaluator:
    es = []
    for name in sets:
        _, ws, recs = load_pool(name, root)
        es.append(EvalSet(name, ws, recs, int(EVAL_EPISODES[name])))
    cap = None
    if arm in CAM_ARMS + ("wm_dreamer", "wm_dreamer_frozen"):
        _, fws, frec = load_pool("d3-fresh-intake", root)
        _, sws, srec = load_pool("intake-store", root)
        cap = {"fresh": (fws, frec), "store": (sws, srec)}
    return Phase2Evaluator(arm, cfg, seed, es, cap)


# ================================================================================================ harness
class OffsetMeter:
    """benchmarks.compute_accounting.ComputeMeter plus the CPU / wall time of earlier segments of a resumed run."""

    def __init__(self, offsets: dict | None = None):
        from crucible6.benchmarks.compute_accounting import ComputeMeter
        self.m = ComputeMeter()
        self.off = {k: float((offsets or {}).get(k) or 0.0) for k in ("cpu_seconds", "cpu_seconds_children",
                                                                      "wall_clock_seconds")}

    def snapshot(self) -> dict:
        s = self.m.snapshot()
        for k, v in self.off.items():
            s[k] = float(s[k]) + v
        return s


def make_harness_class(base):
    """Phase 2 subclass of a benchmarks.runner harness: telemetry v2 run record (phase, condition, experiment,
    world distribution), an atomic state file after every checkpoint, checkpoint retention, a soft per-segment wall
    limit and resume from the latest checkpoint (the environment restarts with fresh episodes; experience and
    accounting continue from the checkpoint; compute of a lost segment is kept)."""

    class Phase2Harness(base):
        def p2_setup(self, *, arm, seed, state_path, v2, resume_state=None, keep=None, soft_wall_s=None,
                     resume_cmd=""):
            from crucible6.benchmarks.step_accounting import StepCounters
            self.p2 = {"arm": arm, "seed": int(seed), "v2": v2, "resume_cmd": resume_cmd,
                       "group": v2.get("run_group", arm)}
            self.state_path = Path(state_path)
            self.keep = None if keep is None else set(keep)
            self.soft_wall_s = soft_wall_s
            self._resume = resume_state
            self._offsets = {}
            self._prune_next = None
            self._deleted = []
            self._eval_rows = []
            self._segments = []
            if resume_state:
                self.ledger.prior = StepCounters()
                self.ledger.prior_worlds = []
                self.ledger.run = StepCounters.from_dict(resume_state["ledger"]["run"])
                self.ledger.current_world = StepCounters.from_dict(resume_state["ledger"]["current_world"])
                self.checkpoints = list(resume_state["checkpoints"])
                self.compute = dict(resume_state["compute_flops"])
                self._offsets = dict(resume_state["compute_offsets"])
                self._prune_next = resume_state.get("prune_next")
                self._deleted = list(resume_state.get("deleted_checkpoints", []))
                self._eval_rows = list(resume_state.get("evaluations", []))
                self._segments = list(resume_state.get("segments", []))
            return self

        # ---------------------------------------------------------------- records
        def _start(self, env_desc):
            from crucible6.benchmarks.runner import _config_json, provenance
            from crucible6.benchmarks.step_accounting import not_measured_block
            from crucible6.learners.interface import validate_architecture_description
            from crucible6.telemetry.writer import RunRecordWriter
            arch = self.L.describe_architecture()
            validate_architecture_description(arch)
            self.meter = OffsetMeter(self._offsets)
            self._seg_t0 = time.monotonic()
            resume = self._resume is not None
            self.writer = RunRecordWriter(self.out / "run_record.jsonl", self.cfg.run_id, resume=resume)
            prov = provenance()
            self._segments.append({"started_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                                   "source_commit": prov["source_commit"], "worktree_dirty": prov["worktree_dirty"],
                                   "resumed": resume, "start_transitions":
                                       self.ledger.run.agent_environment_transitions})
            from crucible6.benchmarks import runner as RN
            ident = {}
            if hasattr(RN, "run_identity"):                       # feat's harness: the required identity block
                self.identity = RN.run_identity(self.cfg, self.L, arch, prov)
                self.parameter_count = int(arch["parameter_count"])
                ident = {"identity": self.identity, "learner_trains": bool(arch.get("trains")),
                         "evaluation_protocol": getattr(self.evaluator, "protocol", lambda: None)()}
                arch = dict(arch, version=self.identity["learner_version"])
            arch = dict(arch, family=ARM_FAMILY.get(self.p2["arm"], "other"))
            if not resume:
                self.writer.write("run_start", path=self.path_kind, architecture=arch, learner=self.L.name,
                                  learner_seed=getattr(self.L, "seed", None), **ident,
                                  configuration=_config_json(self.L.config) if getattr(self.L, "config", None)
                                  is not None else _config_json(getattr(self.L, "world_config")),
                                  run_config=self.cfg.describe(), environment=env_desc, budget_targets=self.targets,
                                  experience_prior=self.ledger.snapshot()["prior_environmental"],
                                  pretraining=self.ledger.pretraining, not_measured=not_measured_block(),
                                  not_measured_status="NOT_MEASURED", phase="development",
                                  condition=self.p2["arm"], discovery_protocol=True, track="A",
                                  experiment_id=EXPERIMENT_ID, **self.p2["v2"], **prov)
            else:
                self.writer.write("progress", training_metrics={"resumed_from_checkpoint": self.checkpoints[-1]},
                                  phase_id=f"segment-{len(self._segments)}", **self._snapshot())
            self._write_state("running")

        def _checkpoint(self, targets):
            n0 = len(self.checkpoints)
            super()._checkpoint(targets)
            if len(self.checkpoints) == n0:
                return                                            # deferred to an update boundary (object path)
            rec = self.checkpoints[-1]
            if self.evaluations:
                ev = self.evaluations[-1]
                if ev.get("checkpoint_sha256") == rec["checkpoint_sha256"]:
                    self._eval_rows.append({"at": ev["at_agent_environment_transitions"], "targets": ev["targets"],
                                            "checkpoint_sha256": ev["checkpoint_sha256"],
                                            "headline": ev["metrics"]["headline"],
                                            "capability": {k: v for k, v in ev["metrics"]["capability_d1_d2"].items()
                                                           if k != "per_world"},
                                            "evaluation_transitions": ev["evaluation_transitions"],
                                            "wall_s": ev["evaluator"]["wall_s"]})
                    self.evaluations = []                         # the run record holds them; keep memory flat
            self._retain(rec)
            self._write_state("running")

        def _retain(self, rec):
            prev = self._prune_next
            if prev and Path(prev).exists():
                os.remove(prev)
                self._deleted.append({"path": prev, "deleted_utc": utc()})
            keep = self.keep is None or any(t in self.keep for t in rec["targets"])
            self._prune_next = None if keep else rec["path"]

        def _should_continue(self):
            go, why = super()._should_continue()
            if go and self.soft_wall_s is not None and time.monotonic() - self._seg_t0 >= self.soft_wall_s:
                return False, "soft_wall_limit"
            return go, why

        def _write_state(self, status: str, **extra):
            snap = self._snapshot()
            st = {"schema": "crucible6/phase2-run-state/v1", "experiment_id": EXPERIMENT_ID,
                  "run_id": self.cfg.run_id, "arm": self.p2["arm"], "seed": self.p2["seed"], "status": status,
                  "group": self.p2.get("group", self.p2["arm"]),
                  "updated_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                  "max_transitions": int(self.cfg.max_transitions), "budget_targets": self.targets,
                  "done_targets": sorted(getattr(self, "_done_targets", set()), key=str),
                  "agent_environment_transitions": self.ledger.run.agent_environment_transitions,
                  "ledger": {"run": self.ledger.run.to_dict(), "current_world": self.ledger.current_world.to_dict()},
                  "compute_offsets": {k: snap["compute"][k] for k in ("cpu_seconds", "cpu_seconds_children",
                                                                      "wall_clock_seconds")},
                  "compute": snap["compute"], "compute_flops": dict(self.compute), "checkpoints": self.checkpoints,
                  "latest_checkpoint": self.checkpoints[-1] if self.checkpoints else None,
                  "prune_next": self._prune_next, "deleted_checkpoints": self._deleted,
                  "evaluations": self._eval_rows, "segments": self._segments,
                  "run_record": str(self.out / "run_record.jsonl"), "resume_command": self.p2["resume_cmd"]}
            st.update(extra)
            atomic_json(self.state_path, st)

        def _mark_failed(self, kind: str, err: str) -> None:
            """Keep the last CONSISTENT state (written after the last evaluated checkpoint): only the status, the
            failure and the segment's compute are added, so a resume restarts from that checkpoint."""
            try:
                st = json.loads(self.state_path.read_text())
            except (OSError, ValueError):
                st = None
            snap = self._snapshot()["compute"]
            seg = dict(self._segments[-1] if self._segments else {}, ended_utc=utc(), reason=kind, error=err,
                       compute_at_failure={k: snap[k] for k in ("cpu_seconds", "cpu_seconds_children",
                                                                 "wall_clock_seconds")})
            if st is None:
                self._write_state("failed", failure=err)
                return
            st["segments"] = st.get("segments", [])[:-1] + [seg] if st.get("segments") else [seg]
            st["compute_offsets"] = seg["compute_at_failure"]    # compute of the lost segment stays counted
            st.update(status="failed", failure=err, updated_utc=utc(), pid=os.getpid())
            atomic_json(self.state_path, st)

        def _flush_deferred(self, max_steps: int = 1_000_000) -> None:
            """Object path: a checkpoint is only taken at an update boundary (no complete chunks pending). When the
            loop stops with a deferred checkpoint or pending chunks, keep stepping (every transition counted) until
            the learner's next update, so no target and no final checkpoint is lost."""
            pending = getattr(self.L, "buffered_steps", lambda: 0)
            n = 0
            while (getattr(self, "_deferred", None) or pending()) and n < max_steps:
                self._advance()
                n += 1
            if n:
                self._flush_steps = getattr(self, "_flush_steps", 0) + n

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
            except BaseException as e:                        # noqa: BLE001 (SIGTERM arrives as SystemExit)
                kind = "timeout" if isinstance(e, SystemExit) else ("killed" if isinstance(e, KeyboardInterrupt)
                                                                    else "crash")
                err = f"{type(e).__name__}: {e}"
                try:
                    self.writer.write("failure", error=err, kind=kind, fatal=True, **self._snapshot())
                finally:
                    self._mark_failed(kind, err)
                    self.writer.close()
                raise
            res = self._snapshot()
            res.update(steady_active_transitions_per_s=self.steady_rate(), first_chunk_wall_s=self.chunk_walls[0]
                       if self.chunk_walls else None, chunks=len(self.chunk_walls), censored_targets=self.censored,
                       budget_targets=self.targets,
                       unreached_targets=[t for t in self.targets if t not in self._done_targets])
            self._segments[-1].update(ended_utc=utc(), reason=reason,
                                      end_transitions=self.ledger.run.agent_environment_transitions)
            if reason == "soft_wall_limit":
                self.writer.write("progress", training_metrics={"paused": reason}, phase_id="paused", **res)
                self._write_state("paused")
            else:
                status = "completed" if reason == "budget_reached" else "budget_exhausted"
                self.writer.write("run_end", termination_reason=reason, status=status, **res)
                if self._prune_next and self.checkpoints and self._prune_next == self.checkpoints[-1]["path"]:
                    self._prune_next = None                       # the final checkpoint of a finished run is kept
                self._write_state(status)
            self.writer.close()
            res.update(termination_reason=reason, checkpoints=self.checkpoints, record=str(self.out /
                                                                                         "run_record.jsonl"))
            return res

    Phase2Harness.__name__ = f"Phase2{base.__name__}"
    return Phase2Harness


def run_dir(run_id: str, root=None) -> Path:
    return paths(root)["runs"] / run_id


def cmd_train(a) -> dict:
    import jax
    from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
    from crucible6.benchmarks.step_accounting import LOG_BUDGETS
    from crucible6.env.vecenv import VecEnv
    arm, seed = a.arm, int(a.seed)
    group = f"{arm}{getattr(a, 'tag', '') or ''}"
    run_id = a.run_id or f"{group}-s{seed}"
    d = run_dir(run_id, a.root)
    state_path = d / "state.json"
    resume_state = None
    if a.resume:
        resume_state = json.loads(state_path.read_text())
        if resume_state["status"] in ("completed", "budget_exhausted"):
            log(f"{run_id}: already {resume_state['status']}")
            return resume_state
    elif state_path.exists():
        raise SystemExit(f"{run_id} exists ({state_path}); use --resume or another --run-id")
    budget = int(float(a.max_transitions or (resume_state or {}).get("max_transitions") or DEFAULT_BUDGET[arm]))
    pool, ws, recs = load_pool("train", a.root)
    cfg = pool.cfg
    man = json.loads((paths(a.root)["pools"] / "manifest.json").read_text())
    L = make_learner(arm, cfg, seed)
    if resume_state:
        ck = resume_state["latest_checkpoint"]
        blob = Path(ck["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError("latest checkpoint bytes differ from the recorded sha256")
        L.load_checkpoint(blob)
    seg = 0 if not resume_state else len(resume_state.get("segments", []))
    if resume_state:                                  # checkpoint files no state references (a failed segment's)
        known = {c.get("path") for c in resume_state["checkpoints"]}
        for f in sorted((d / "checkpoints").glob("ckpt-*.msgpack")):
            if str(f) not in known:
                resume_state.setdefault("deleted_checkpoints", []).append(
                    {"path": str(f), "sha256": sha256_file(f), "deleted_utc": utc(), "reason": "orphan of a failed "
                     "segment (no evaluation; superseded on resume)"})
                f.unlink()
    world_dist = {"family": FAMILY, "split": "train", "n_worlds": len(ws), "pool_sha256": ws.content_sha256(),
                  "seeds": f"gen.disc.dev_seeds('{FAMILY}', {len(ws)}, 'train') (development, public)",
                  "mtype_draw": "per world: MTYPES[seed % 5] (A-mixed)", "order": "shuffle", "world_slots": N_SLOTS,
                  "agents_per_world": cfg.n_agents, "signal": MODE, "horizon": cfg.horizon}
    rc = RunConfig(run_id=run_id, out_dir=d, max_transitions=budget, budgets=LOG_BUDGETS, chunk=1,
                   rollout_steps=1 if arm in CAM_ARMS else (None if arm in ADDED_ARMS else PPO_T),
                   wall_limit_s=None, keep_checkpoints=True,
                   world_id=f"phase2/train/{ws.content_sha256()[:12]}", world_distribution=world_dist,
                   signal_mode=MODE,
                   horizon=cfg.horizon, development=True, experiment_id=EXPERIMENT_ID,
                   env_key=1000 + seed + 7919 * seg, rollout_key=2000 + seed + 7919 * seg,
                   progress_every_s=120.0,
                   extra={"arm": arm, "protocol": PROTOCOL, "learner_version": learner_version(arm, L),
                          "segment": seg, "env": {k: os.environ.get(k) for k in ("MKL_DYNAMIC", "OMP_NUM_THREADS",
                                                                                  "MKL_NUM_THREADS", "LD_PRELOAD")}})
    ev = build_evaluator(arm, cfg, seed, a.root)
    if arm in CAM_ARMS:
        env = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle")
        H = make_harness_class(ObjectRunner)(L, env, rc, evaluator=ev)
    else:
        fe = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle").functional()
        H = make_harness_class(FusedRunner)(L, fe, rc, evaluator=ev)
    if "condition" in RunConfig.__dataclass_fields__:            # feat's harness
        rc.condition = arm
    world_dist["world_id"] = rc.world_id
    v2 = {"world_distribution": world_dist, "registry_entry": None, "learner_version": learner_version(arm, L),
          "run_group": group}
    if arm in CAM_ARMS:                 # the adapter identity also beside the run record (lead, 2026-12-08)
        atomic_json(d / "annotations.json", {"run_id": run_id, "written_utc": utc(),
                                             "cam_adapter": learner_version(arm, L),
                                             "note": "CAM numbers of this run are from this adapter version only"})
    resume_cmd = resume_command(arm, seed, run_id, budget, a)
    keep = KEEP_TARGETS if arm in CAM_ARMS else None
    H.p2_setup(arm=arm, seed=seed, state_path=state_path, v2=v2, resume_state=resume_state, keep=keep,
               soft_wall_s=a.soft_wall_s, resume_cmd=resume_cmd)
    log(f"{run_id}: start (budget {budget:,}, resume={bool(resume_state)}, devices {jax.devices()})")
    res = H.run()
    log(f"{run_id}: {res['termination_reason']} at {res['experience']['run']['agent_environment_transitions']:,} "
        f"transitions, {res['compute']['wall_clock_seconds']:.0f}s wall, {res['compute']['cpu_seconds']:.0f} CPU-s")
    return res


def resume_command(arm, seed, run_id, budget, a) -> str:
    tag = getattr(a, "tag", "") or ""
    return (f"cd {C6} && {launch_prefix(a.cpus if hasattr(a, 'cpus') else None, arm)} "
            f"{shlex.quote(sys.executable)} experiments/discovery/phase2/phase2_pilot.py train --arm {arm} "
            f"--seed {seed} --run-id {run_id} --max-transitions {budget} --resume" + (f" --tag {tag}" if tag else ""))


def launch_prefix(cpus: str | None, arm: str) -> str:
    cpus = cpus or "40-47,106-111"
    n = cpus_count(cpus)
    env = (f'CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} '
           f'MKL_DYNAMIC=FALSE XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={n}"')
    if arm in CAM_ARMS:
        env += " LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
    return f"{env} taskset -c {cpus}"


def cpus_count(spec: str) -> int:
    n = 0
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        n += (int(hi) - int(lo) + 1) if hi else 1
    return n


# ================================================================================================ eval (re-run)
def cmd_eval(a) -> dict:
    """Re-evaluate the kept checkpoints of a run with the same evaluator (development re-scoring; JSON only)."""
    d = run_dir(a.run, a.root)
    st = json.loads((d / "state.json").read_text())
    _, ws, _ = load_pool("train", a.root)
    ev = build_evaluator(st["arm"], ws.cfg, st["seed"], a.root)
    out = {}
    for ck in st["checkpoints"]:
        p = ck.get("path")
        if not p or not Path(p).exists() or (a.at is not None and ck["agent_environment_transitions"] != a.at):
            continue
        blob = Path(p).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError(f"{p}: sha256 mismatch")
        r = ev(blob)
        out[ck["agent_environment_transitions"]] = r["metrics"]["headline"]
        atomic_json(d / "reeval" / f"ckpt-{ck['agent_environment_transitions']:012d}.json", r)
        log(f"{a.run} @ {ck['agent_environment_transitions']}: {json.dumps(r['metrics']['headline']['heldout'])}")
    return out


# ================================================================================================ score (D3, D1/D2)
def kept_checkpoint(st: dict, budget: int):
    """The kept checkpoint serving `budget` (its targets include it), or None."""
    for ck in st["checkpoints"]:
        if budget in ck["targets"] and ck.get("path") and Path(ck["path"]).exists():
            return ck
    return None


def cmd_score(a) -> dict:
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import levels as LV
    from crucible6.discovery import registry as RG
    from crucible6.discovery.disc_verifier import DiscClaim, DiscVerifier, ObjectArm
    from crucible6.discovery.v5 import arm_from_v5
    from crucible6.env.pool import assert_disjoint
    P = paths(a.root)
    reg = RG.Registry(private_dir(P["registry"]))
    private_dir(P["scores"])
    outdir = private_dir(P["scores"] / SCORE_TAG)
    arms = a.arm.split(",")
    budget = int(float(a.budget))
    seeds = [int(s) for s in a.seeds.split(",")]
    rows = []
    man = json.loads((P["pools"] / "manifest.json").read_text())
    allp = [n for n in man["pools"] if n != "familiar"]
    from crucible6.env.pool import WorldPool  # noqa: F401  (disjointness re-check over every cached set)
    assert_disjoint(*[set(man["pools"][n]["seeds_requested"]) | set(man["pools"][n]["seeds_used"]) for n in allp])
    commit = _git_head()
    by_arm = load_runs(a.root)
    for arm in arms:
        if getattr(a, "wait", False):
            wait_for_checkpoints(arm, seeds, budget, a.root, float(getattr(a, "wait_timeout_s", 86400)))
            by_arm = load_runs(a.root)
        sts = {s: json.loads((run_dir(f"{arm}-s{s}", a.root) / "state.json").read_text()) for s in seeds}
        cks = {s: kept_checkpoint(sts[s], budget) for s in seeds}
        miss = [s for s, c in cks.items() if c is None]
        if miss:
            log(f"{arm}: no kept checkpoint at {budget} for seeds {miss}; skipped")
            rows.append({"arm": arm, "budget": budget, "status": "NOT_AVAILABLE", "missing_seeds": miss})
            continue
        blobs = {s: Path(cks[s]["path"]).read_bytes() for s in seeds}
        for s in seeds:
            if hashlib.sha256(blobs[s]).hexdigest() != cks[s]["checkpoint_sha256"]:
                raise RuntimeError(f"{arm}-s{s}: checkpoint bytes differ from the recorded sha256")
        # `arm` names a run GROUP (arm + tag); the learner is built from the runs' base arm; one adapter version only
        base = {sts[s]["arm"] for s in seeds}
        if len(base) != 1:
            raise RuntimeError(f"group {arm} mixes arms {sorted(base)}")
        base = base.pop()
        labels = {run_adapter_label(run_dir(f"{arm}-s{s}", a.root), (by_arm.get(arm, {}).get(s) or {}).get("start"))
                  for s in seeds}
        if len(labels) > 1:
            raise RuntimeError(f"group {arm} mixes CAM adapter versions {sorted(map(str, labels))}")
        adapter = labels.pop()
        cfg = None
        for t in (a.mtypes.split(",") if a.mtypes else MTYPES):
            _, fresh, frec = load_pool(f"d3-fresh-{t}", a.root)
            _, novel, nrec = load_pool(f"d3-novel-{t}", a.root)
            cfg = fresh.cfg
            V = DiscVerifier(cfg, fresh, frec, novel, nrec, out_dir=outdir / "d3" / f"{arm}-{budget}", registry=reg,
                             mode=MODE, log=log)
            if base in CAM_ARMS:
                if canonical_adapter(adapter) != CAM_ARM_ADAPTER[base]:
                    raise RuntimeError(f"{arm} was trained with CAM adapter {adapter!r}; arm {base} builds "
                                       f"adapter {CAM_ARM_ADAPTER[base]}")
                mk_cam = lambda s, b=base: make_learner(b, cfg, s)           # noqa: E731
                cand = ObjectArm(f"{arm}@{budget}", mk_cam, blobs, tag=f"{arm}@{budget}")
                init = {s: mk_cam(s).save_checkpoint() for s in seeds}
                frozen = ObjectArm(f"{arm}@init", mk_cam, init, tag=f"{arm}@init")
            else:
                Ls = {}
                for s in seeds:
                    L = make_learner(base, cfg, s)
                    L.load_checkpoint(blobs[s])
                    Ls[s] = L
                cand = arm_from_v5(f"{arm}@{budget}", Ls, tag=f"{arm}@{budget}")
                init_arm = INIT_ARM.get(base, "random")
                frozen = arm_from_v5(f"{arm}@init", {s: make_learner(init_arm, cfg, s) for s in seeds},
                                     tag=f"{init_arm}@init")
            fp = DM.fingerprint(frec[0])
            learner_id = f"{EXPERIMENT_ID}/{arm}"
            claim_id = f"p2-{arm}-{budget}-{t}"
            tl_pts = []
            for tg, at, ok in screen_timeline(by_arm, arm, t):
                if tg <= budget and (not tl_pts or at > tl_pts[-1][1]):
                    tl_pts.append((tg, at, ok))
            tl = RG.timeline([{"id": f"{arm}@{tg}", "transitions": at} for tg, at, _ in tl_pts],
                             [ok for _, _, ok in tl_pts], [False] * len(tl_pts)) if tl_pts else None
            if tl is not None and tl.get("first_deliberate_reproduction"):
                tl["first_deliberate_reproduction"]["basis"] = ("phase2 screen: heldout caused rate minus random "
                                                                "CI95 lower bound > 0.05 (no replay control)")
            ckinfo = {"budget": budget, "transitions": {s: cks[s]["agent_environment_transitions"] for s in seeds},
                      "sha256": {s: cks[s]["checkpoint_sha256"] for s in seeds}}
            cand_rec = RG.make_record(
                discovery_id=RG.discovery_id("p2", learner_id, fp["law_key"], "D3", f"{budget}/{SCORE_TAG}"),
                learner_id=learner_id, architecture_commit=commit, discovery_level="D3", fingerprint=fp,
                checkpoint_hash=",".join(cks[s]["checkpoint_sha256"] for s in seeds),
                evaluation_seed_commitment=fresh.content_sha256(), record_type="candidate", timeline=tl,
                total_training_transitions=int(max(cks[s]["agent_environment_transitions"] for s in seeds)),
                notes=f"targeted Phase 2 claim declared in {PROTOCOL}: '{arm} reliably reproduces the Family A {t} "
                      f"mechanism' at the {budget}-transition checkpoints (development)"
                      + (f"; CAM adapter {adapter}" if adapter else ""))
            if reg.outcome_of(cand_rec["discovery_id"]) is None and not any(
                    r["discovery_id"] == cand_rec["discovery_id"] and r["extension"]["record_type"] == "candidate"
                    for r in reg.candidates()):
                reg.append_candidate(cand_rec)
            t0 = time.time()
            res = V.verify(DiscClaim(claim_id, learner_id, fp, cand, frozen, architecture_commit=commit,
                                     checkpoint=ckinfo, notes="phase2 development pilot"), full=True)
            status = {"VERIFIED": "verified", "REJECTED": "rejected", "DUPLICATE": "duplicate",
                      "INCONCLUSIVE": "inconclusive"}.get(res["verdict"], "inconclusive")
            ev_paths = [res.get("evidence_path")] if res.get("evidence_path") else []
            sc = res.get("scores", {})
            out_rec = RG.make_record(
                discovery_id=cand_rec["discovery_id"], learner_id=learner_id, architecture_commit=commit,
                discovery_level="D3", fingerprint=fp, checkpoint_hash=cand_rec["checkpoint_hash"],
                evaluation_seed_commitment=fresh.content_sha256(), record_type="verification_outcome",
                verification_status=status, answers=cand_rec["discovery_id"], evidence_paths=ev_paths,
                total_training_transitions=cand_rec["total_training_transitions"],
                intervention_score=sc.get("intervention_score"), generalization_score=sc.get("generalization_score"),
                functional_utility=sc.get("functional_utility"),
                verification={"verdict": res["verdict"], "checks": {k: v.get("status") for k, v in
                                                                    res["checks"].items()},
                              "protocol_sha256": res["protocol_sha256"]},
                notes=f"DiscVerifier ({SCORE_TAG}: origin/feat 8e8905095, WS-DX D6-94) {res['verdict']}")
            reg.append_candidate(out_rec)
            if res["verdict"] == "VERIFIED":
                # one verified record per learner seed (learner_id = its run id, as the Observatory attributes
                # discoveries to runs); the verdict is the arm's over all its seeds
                for s in seeds:
                    run_id = f"{arm}-s{s}"
                    v = RG.make_record(
                        discovery_id=RG.discovery_id("p2", run_id, fp["law_key"], "D3", f"{budget}/{SCORE_TAG}"),
                        learner_id=run_id, architecture_commit=commit, discovery_level="D3", fingerprint=fp,
                        checkpoint_hash=cks[s]["checkpoint_sha256"], evaluation_seed_commitment=fresh.content_sha256(),
                        record_type="verified", verification_status="verified", evidence_paths=ev_paths,
                        total_training_transitions=int(cks[s]["agent_environment_transitions"]),
                        verification_interval=seed_interval(sts[s], cks[s]),
                        intervention_score=sc.get("intervention_score"),
                        generalization_score=sc.get("generalization_score"),
                        functional_utility=sc.get("functional_utility"),
                        verification={"verdict": res["verdict"], "checks": res["checks"],
                                      "protocol_sha256": res["protocol_sha256"], "arm_claim": cand_rec["discovery_id"],
                                      "seeds_verified_together": seeds},
                        notes=f"D3 verified for the arm {arm} over seeds {seeds}; this record is seed {s}'s run")
                    reg.append_verified(v)
            rep = res["checks"].get("reproducibility", {})
            row = {"arm": arm, "base_arm": base, "cam_adapter": adapter, "budget": budget, "mtype": t,
                   "verdict": res["verdict"],
                   "failed_checks": res["failed_checks"], "checks": {k: v.get("status") for k, v in
                                                                      res["checks"].items()},
                   "reproducibility": compact_compare(rep),
                   "generalization": compact_compare(res["checks"].get("generalization", {})),
                   "attribution": {k: v for k, v in res["checks"].get("attribution", {}).items()
                                   if k != "observation_equivalence"} | {
                       "observation_equivalence": res["checks"].get("attribution", {}).get(
                           "observation_equivalence")},
                   "intervention": {k: v for k, v in res["checks"].get("intervention", {}).items()
                                    if not isinstance(v, (list, dict)) or k in ("rates", "arms")},
                   "utility": res["checks"].get("utility"),
                   "null_rate_ws_fam": rep.get("null_rate_ws_fam"),
                   "random_world_episode_trigger_rate": rep.get("random_world_episode_trigger_rate"),
                   "discovery_id": cand_rec["discovery_id"], "evidence_path": res.get("evidence_path"),
                   "wall_s": time.time() - t0, "protocol_sha256": LV.protocol_sha256(),
                   "verifier": f"DiscVerifier {SCORE_TAG} (feat 8e8905095, WS-DX D6-94: all five Family A types)",
                   "score_tag": SCORE_TAG}
            rows.append(row)
            log(f"D3 {arm}@{budget} {t}: {res['verdict']} failed={res['failed_checks']} ({time.time() - t0:.0f}s)")
            atomic_json(outdir / f"d3-{arm}-{budget}.json", rows_for(rows, arm, budget))
        if cfg is None:
            _, ws0, _ = load_pool("d3-fresh-intake", a.root)
            cfg = ws0.cfg
        if base in CAM_ARMS + ("wm_dreamer", "wm_dreamer_frozen"):  # first-observation reward queries (A-intake)
            capr = dict(score_capability(arm, budget, seeds, blobs, cfg, a.root, outdir, base), cam_adapter=adapter)
            register_capability(reg, arm, budget, seeds, cks, sts, commit, capr, "first_observation", a.root)
            rows.append(capr)
            atomic_json(outdir / f"d3-{arm}-{budget}.json", rows_for(rows, arm, budget))
        if base in IN_CONTEXT_ARMS:                                 # WS-DX in-context D1 / D2 (predictive.py)
            pr = score_predictive(arm, budget, seeds, blobs, cfg, a.root, outdir, base,
                                  a.mtypes.split(",") if a.mtypes else MTYPES)
            register_capability(reg, arm, budget, seeds, cks, sts, commit, pr, "in_context", a.root)
            rows.append(pr)
            atomic_json(outdir / f"d3-{arm}-{budget}.json", rows_for(rows, arm, budget))
    return {"rows": rows}


def seed_interval(st: dict, ck: dict) -> dict:
    """The checkpoint interval (after, by] of a verified checkpoint: competence is only known to lie between the
    previous evaluated checkpoint and this one (registry section 10; never an exact step)."""
    ats = sorted(c["agent_environment_transitions"] for c in st["checkpoints"])
    by = int(ck["agent_environment_transitions"])
    prev = max([x for x in ats if x < by] or [0])
    return {"checkpoint": f"{st['run_id']}@{by}", "after_transitions": int(prev), "by_transitions": by}


def compact_compare(rep: dict) -> dict:
    """verifier.compare's output without per-world arrays: status, sizes and per control the means, delta, CI95, Holm
    p, the seed and world rules and the pass flag."""
    out = {k: rep.get(k) for k in ("status", "reason", "metric", "margin", "n_seeds", "n_worlds", "dropped_worlds",
                                   "split") if k in rep}
    out["tests"] = {c: {k: x.get(k) for k in ("candidate_mean", "control_mean", "delta", "ci95", "p_holm", "pass",
                                              "world_positive_fraction")} |
                    {"per_seed_pass": (x.get("per_seed") or {}).get("pass")} for c, x in rep.get("tests", {}).items()}
    return out


def wait_for_checkpoints(arm, seeds, budget, root, timeout_s: float, poll_s: float = 60.0) -> None:
    """Block until every seed's run has a kept checkpoint serving `budget` (and its evaluation is recorded), or a
    run ended without reaching it, or the timeout passes."""
    t0 = time.time()
    while True:
        ready, ended = [], []
        for s in seeds:
            sp = run_dir(f"{arm}-s{s}", root) / "state.json"
            if not sp.exists():
                continue
            st = json.loads(sp.read_text())
            if kept_checkpoint(st, budget) is not None and any(budget in (e.get("targets") or [])
                                                               for e in st["evaluations"]):
                ready.append(s)
            elif st["status"] in ("completed", "budget_exhausted"):
                ended.append(s)
        if len(ready) + len(ended) == len(seeds) or time.time() - t0 > timeout_s:
            log(f"wait {arm}@{budget}: ready {ready}, ended without it {ended}")
            return
        time.sleep(poll_s)


def rows_for(rows, arm, budget):
    return {"schema": "crucible6/phase2-score/v1", "experiment_id": EXPERIMENT_ID, "development": True,
            "arm": arm, "budget": budget, "rows": [r for r in rows if r.get("arm") == arm and r.get("budget") ==
                                                     budget], "written_utc": utc()}


def score_predictive(group, budget, seeds, blobs, cfg, root, outdir, base, mtypes) -> dict:
    """WS-DX's in-context D1 / D2 (discovery/predictive.py, protocol 4.6) through the learner's OWN predict_future
    with its action history: demonstration-probe queries on the D3 fresh and test-novel sets, marginal controls fitted
    on the pstore-<type> train-split stores, the learner's own initial weights as the frozen control (paired by seed),
    plan-blind and history-blind readings (D2), and the role-twin predictor leak test."""
    from crucible6.discovery import predictive as PR
    mk = lambda s: make_learner(base, cfg, s)                              # noqa: E731
    out = {"arm": group, "budget": budget, "kind": "predictive_in_context", "pred_protocol": dict(PR.PRED),
           "pred_protocol_sha256": PR.pred_protocol_sha256(), "types": {}}
    for t in mtypes:
        _, fresh, frec = load_pool(f"d3-fresh-{t}", root)
        _, novel, nrec = load_pool(f"d3-novel-{t}", root)
        _, store, srec = load_pool(f"pstore-{t}", root)
        t0 = time.time()
        fq, nq, sq = (PR.demo_probe_queries(w, r) for w, r in ((fresh, frec), (novel, nrec), (store, srec)))
        tt = PR.twin_truth(fresh, frec, fq)
        log(f"in-context queries {t}: fresh {len(fq['rows'])}, novel {len(nq['rows'])}, store {len(sq['rows'])} "
            f"({time.time() - t0:.0f}s)")
        for lvl in ("D1", "D2"):
            t1 = time.time()
            cand = {s: PR.LearnerPredictor(f"{group}@{budget}", mk, blobs[s], s, cfg) for s in seeds}
            froz = {s: PR.LearnerPredictor(f"{group}@init", mk, None, s, cfg) for s in seeds}
            res = PR.verify(cfg, fq, nq, sq, tt, PR.PredictiveClaim(f"p2-{group}-{budget}-{t}-{lvl}-ic",
                                                                    f"{EXPERIMENT_ID}/{group}", lvl, cand, froz),
                            out_dir=outdir / "predictive" / f"{group}-{budget}")
            out["types"].setdefault(t, {})[lvl] = {
                "verdict": res["verdict"], "failed_checks": res["failed_checks"], "metric": res["metric"],
                "checks": {k: v.get("status") for k, v in res["checks"].items()},
                "reproducibility": compact_compare(res["checks"].get("reproducibility", {})),
                "generalization": compact_compare(res["checks"].get("generalization", {})),
                "attribution": res["checks"].get("attribution"), "intervention": res["checks"].get("intervention"),
                "capability_status": {str(k): v for k, v in res["capability_status"].items()},
                "n_queries": res["n_queries"], "skipped": res["skipped"], "protocol_sha256": res["protocol_sha256"],
                "fingerprint": __import__("crucible6.discovery.disc_metric", fromlist=["x"]).fingerprint(frec[0]),
                "evaluation_seed_commitment": fresh.content_sha256(), "wall_s": time.time() - t1}
            log(f"{lvl} in-context {group}@{budget} {t}: {res['verdict']} failed={res['failed_checks']}")
    return out


def register_capability(reg, group, budget, seeds, cks, sts, commit, row: dict, mode: str, root) -> None:
    """Registry records of D1 / D2 claims (pre-declared targeted claims, as for D3): one candidate, its
    verification outcome, and one verified record per seed run only on VERIFIED."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import registry as RG
    learner_id = f"{EXPERIMENT_ID}/{group}"
    if mode == "in_context":
        items = [(t, lvl, v) for t, lv in row["types"].items() for lvl, v in lv.items()]
    else:
        _, fresh, frec = load_pool("d3-fresh-intake", root)
        items = [("intake", lvl, dict(v, fingerprint=DM.fingerprint(frec[0]),
                                      evaluation_seed_commitment=fresh.content_sha256()))
                 for lvl, v in row["levels"].items()]
    for t, lvl, v in items:
        fp = v["fingerprint"]
        did = RG.discovery_id("p2", learner_id, fp["law_key"], lvl, f"{budget}/{mode}/{SCORE_TAG}")
        common = dict(learner_id=learner_id, architecture_commit=commit, discovery_level=lvl, fingerprint=fp,
                      checkpoint_hash=",".join(cks[s]["checkpoint_sha256"] for s in seeds),
                      evaluation_seed_commitment=v["evaluation_seed_commitment"],
                      total_training_transitions=int(max(cks[s]["agent_environment_transitions"] for s in seeds)))
        if not any(r["discovery_id"] == did and r["extension"]["record_type"] == "candidate"
                   for r in reg.candidates()):
            reg.append_candidate(RG.make_record(discovery_id=did, record_type="candidate", **common,
                                                notes=f"targeted Phase 2 claim ({mode} {lvl}, type {t}) at the "
                                                      f"{budget}-transition checkpoints (development)"))
        status = {"VERIFIED": "verified", "REJECTED": "rejected"}.get(v["verdict"], "inconclusive")
        reg.append_candidate(RG.make_record(discovery_id=did, record_type="verification_outcome", answers=did,
                                            verification_status=status, **common,
                                            verification={"verdict": v["verdict"], "checks": v["checks"],
                                                          "mode": mode},
                                            notes=f"{mode} {lvl} {v['verdict']}"))
        if v["verdict"] == "VERIFIED":
            for s in seeds:
                rid = f"{group}-s{s}"
                reg.append_verified(RG.make_record(
                    discovery_id=RG.discovery_id("p2", rid, fp["law_key"], lvl, f"{budget}/{mode}/{SCORE_TAG}"),
                    record_type="verified", verification_status="verified",
                    **dict(common, learner_id=rid, checkpoint_hash=cks[s]["checkpoint_sha256"],
                           total_training_transitions=int(cks[s]["agent_environment_transitions"])),
                    verification_interval=seed_interval(sts[s], cks[s]),
                    verification={"verdict": "VERIFIED", "checks": v["checks"], "mode": mode,
                                  "seeds_verified_together": seeds, "arm_claim": did},
                    notes=f"{mode} {lvl} verified for {group} over seeds {seeds}; this record is seed {s}'s run"))


def score_capability(arm, budget, seeds, blobs, cfg, root, outdir, base: str = "cam") -> dict:
    """D1 / D2 through predict_action_effect (capability_scoring.verify_reward) on A-intake lab queries."""
    from crucible6.discovery import capability_scoring as CS
    _, fresh, frec = load_pool("d3-fresh-intake", root)
    _, novel, nrec = load_pool("d3-novel-intake", root)
    _, store, srec = load_pool("intake-store", root)
    mk = lambda s: make_learner(base, cfg, s)                              # noqa: E731
    init = {s: mk(s).save_checkpoint() for s in seeds}
    out = {"arm": arm, "budget": budget, "kind": "capability", "levels": {}}
    for lvl in ("D1", "D2"):
        cand = {s: CS.CapabilityPredictor(f"{arm}@{budget}", mk, blobs[s], s) for s in seeds}
        froz = {s: CS.CapabilityPredictor(f"{arm}@init", mk, init[s], s) for s in seeds}
        t0 = time.time()
        res = CS.verify_reward(cfg, fresh, frec, novel, nrec, store, srec,
                               CS.RewardClaim(f"p2-{arm}-{budget}-{lvl}", f"{EXPERIMENT_ID}/{arm}", lvl, cand, froz),
                               out_dir=outdir / "capability" / f"{arm}-{budget}")
        rep = res["checks"]["reproducibility"]
        out["levels"][lvl] = {"verdict": res["verdict"], "failed_checks": res["failed_checks"],
                              "evaluation_seed_commitment": fresh.content_sha256(),
                              "checks": {k: v.get("status") for k, v in res["checks"].items()},
                              "metric": rep.get("metric"), "reproducibility": compact_compare(rep),
                              "generalization": compact_compare(res["checks"].get("generalization", {})),
                              "attribution": res["checks"].get("attribution"),
                              "capability_status": res["capability_status"], "wall_s": time.time() - t0}
        log(f"{lvl} {arm}@{budget}: {res['verdict']} failed={res['failed_checks']}")
    return out


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(C6), "rev-parse", "HEAD"], text=True).strip()
    except Exception:                                               # noqa: BLE001
        return "unknown"


# ================================================================================================ summarize
def read_evaluations(run_record: Path) -> tuple:
    from crucible6.telemetry.loader import load_run
    run = load_run(run_record)
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    start = next((r for r in run.lines if r["record_type"] == "run_start"), None)
    end = next((r for r in run.lines if r["record_type"] == "run_end"), None)
    return run, start, evs, end


def per_world_matrix(evs_by_seed: dict, set_name: str, metric: str, mtype: str | None, at_index: int | str):
    """[S, W] per (seed, world) values of one evaluation set and metric at a checkpoint of every seed (at_index:
    position in the seed's evaluation list, or 'last')."""
    rows = []
    for s, evs in sorted(evs_by_seed.items()):
        ev = evs[-1] if at_index == "last" else evs[at_index]
        pw = [w for w in ev["per_world"] if w["world_id"].split("|")[0] == set_name]
        if mtype:
            pw = [w for w in pw if w["mtype"] == mtype]
        rows.append([np.nan if w["metrics"][metric] is None else w["metrics"][metric] for w in pw])
    return np.asarray(rows, np.float64)


def boot(scores: dict, stream: str, n: int = 2000) -> dict:
    """Hierarchical bootstrap (evalx.l1a2.hierarchical_replicates: worlds shared across arms, seeds per arm) of
    every arm's grand mean; NaN cells (no agent-episode) are filled with the arm's world mean first."""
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
    out = {k: {"mean": float(np.mean(clean[k])), "ci95": [float(v) for v in bootstrap_ci(r)]} for k, r in reps.items()}
    return out, reps


def boot_diff(a_scores, b_scores, stream, n: int = 2000) -> dict:
    from crucible6.benchmarks.statistical_analysis import bootstrap_ci
    _, reps = boot({"a": a_scores, "b": b_scores}, stream, n)
    d = reps["a"] - reps["b"]
    return {"delta": float(np.nanmean(a_scores) - np.nanmean(b_scores)), "ci95": [float(v) for v in bootstrap_ci(d)]}


TARGETS = (0, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000)
SUMMARY_METRICS = ("return", "caused", "caused_ticks", "ep_len", "survived", "energy_end", "net_positive")
SCREEN_MARGIN = 0.05                               # levels.margin("D3")


def load_runs(root=None) -> dict:
    """{arm: {seed: {"state", "start", "evs", "end", "record", "chain_ok"}}} from every run directory."""
    P = paths(root)
    by_arm = {}
    for d in sorted(P["runs"].iterdir()) if P["runs"].exists() else []:
        sp = d / "state.json"
        if not sp.exists() or not (d / "run_record.jsonl").exists():
            continue
        st = json.loads(sp.read_text())
        run, start, evs, end = read_evaluations(d / "run_record.jsonl")
        group = st.get("group", st["arm"])
        if st["run_id"] != f"{group}-s{st['seed']}":
            continue                                       # only the protocol's run ids enter the comparisons
        by_arm.setdefault(group, {})[int(st["seed"])] = {
            "state": st, "start": start, "evs": evs, "end": end, "record": d / "run_record.jsonl",
            "chain_ok": not run.chain_errors and not run.invalid_lines, "adapter": run_adapter_label(d, start)}
    for group, seeds in by_arm.items():                     # never pool different CAM adapter versions
        labels = {canonical_adapter(r["adapter"]) for r in seeds.values()}
        if len(labels) > 1:
            raise RuntimeError(f"run group {group} mixes adapter versions {sorted(map(str, labels))}; give the "
                               "rerun its own --tag")
    return by_arm


def run_adapter_label(d: Path, start: dict | None):
    """The CAM adapter label of a run (run_start learner_version, else its annotations.json); None for non-CAM."""
    lv = (start or {}).get("learner_version") or ((start or {}).get("run_config") or {}).get("extra", {}).get(
        "learner_version") or {}
    if (start or {}).get("condition") not in CAM_ARMS and lv.get("name") != "CAM-baseline":
        return None
    if lv.get("adapter_label"):
        return lv["adapter_label"]
    ann = d / "annotations.json"
    if ann.exists():
        return json.loads(ann.read_text())["cam_adapter"]["adapter_label"]
    return CAM_V50 if lv.get("adapter_version") == 1 else f"unknown (adapter_version {lv.get('adapter_version')})"


def evs_at(seeds: dict, tgt) -> dict:
    out = {}
    for s, r in seeds.items():
        e = [x for x in r["evs"] if tgt in (x.get("targets") or [])]
        if e:
            out[s] = e[:1]
    return out


def compare_row(by_arm, arm, tgt, set_name, met, mt) -> dict | None:
    """One arm at one checkpoint target: mean (CI over seeds x worlds), the difference to the random arm on the same
    worlds (hierarchical bootstrap, worlds shared) and to the same seeds' initial checkpoint (paired by seed and
    world). For `caused`, the screen of PROTOCOL section 8 (CI95 lower bound of the difference to random > margin)."""
    evs = evs_at(by_arm[arm], tgt)
    if not evs:
        return None
    x = per_world_matrix(evs, set_name, met, mt, 0)
    if x.size == 0:
        return None
    label = f"{arm}@{tgt}/{set_name}/{met}" + (f"/{mt}" if mt else "")
    row = {"n_seeds": len(evs), "n_worlds": int(x.shape[1]), "mean": float(np.nanmean(x)),
           "per_seed": [float(np.nanmean(v)) for v in x],
           "at": {str(s): evs[s][0]["at_agent_environment_transitions"] for s in evs}}
    if len(evs) >= 2:
        b, _ = boot({"x": x}, f"phase2/{label}")
        row["ci95"] = b["x"]["ci95"]
    if arm != "random" and "random" in by_arm:
        rnd = evs_at(by_arm["random"], 0)
        if rnd:
            xr = per_world_matrix(rnd, set_name, met, mt, 0)
            if xr.shape[1] == x.shape[1]:
                row["vs_random"] = boot_diff(x, xr, f"phase2/{label}/vr")
                row["vs_random"]["random_mean"] = float(np.nanmean(xr))
                if met == "caused":
                    row["screen_pass"] = bool(len(evs) >= 2 and row["vs_random"]["ci95"][0] > SCREEN_MARGIN)
    init = evs_at(by_arm[arm], 0)
    if tgt != 0 and set(init) >= set(evs):
        x0 = per_world_matrix({s: init[s] for s in evs}, set_name, met, mt, 0)
        d = x - x0                                         # paired by seed and world
        row["vs_init_paired"] = {"delta": float(np.nanmean(d)), "per_seed": [float(np.nanmean(v)) for v in d]}
        if len(evs) >= 2:
            b, _ = boot({"d": d}, f"phase2/{label}/vi")
            row["vs_init_paired"]["ci95"] = b["d"]["ci95"]
    return row


def gap_row(by_arm, arm, tgt, set_a, set_b, met, mt, n: int = 2000) -> dict | None:
    """mean(set_a) - mean(set_b) for the same seeds (different worlds): seeds resampled jointly (paired), the
    worlds of each set resampled independently."""
    evs = evs_at(by_arm[arm], tgt)
    if len(evs) < 1:
        return None
    xa = per_world_matrix(evs, set_a, met, mt, 0)
    xb = per_world_matrix(evs, set_b, met, mt, 0)
    if xa.size == 0 or xb.size == 0:
        return None
    da = np.nanmean(xa, axis=1)
    db = np.nanmean(xb, axis=1)
    out = {"delta": float(np.mean(da - db)), "per_seed": [float(v) for v in da - db], "a": set_a, "b": set_b}
    if len(evs) >= 2:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"phase2/gap/{arm}/{tgt}/{set_a}/{set_b}/{met}/{mt}"
                                                                   .encode()).digest()[:8], "little"))
        S, Wa, Wb = xa.shape[0], xa.shape[1], xb.shape[1]
        xa_f = np.where(np.isnan(xa), np.nanmean(xa), xa)
        xb_f = np.where(np.isnan(xb), np.nanmean(xb), xb)
        reps = np.empty(n)
        for i in range(n):
            si = rng.integers(0, S, S)
            wa = rng.integers(0, Wa, Wa)
            wb = rng.integers(0, Wb, Wb)
            reps[i] = xa_f[np.ix_(si, wa)].mean() - xb_f[np.ix_(si, wb)].mean()
        out["ci95"] = [float(v) for v in np.percentile(reps, [2.5, 97.5])]
    return out


def capability_row(by_arm, arm, tgt) -> dict | None:
    """D1 (neg_mse) / D2 (discrimination) of the reward-prediction capability at a target vs the same seeds' initial
    checkpoint (paired by seed and world) and the zero / marginal predictors."""
    evs = evs_at(by_arm[arm], tgt)
    init = evs_at(by_arm[arm], 0)
    if not evs or evs[next(iter(evs))][0]["metrics"]["capability_d1_d2"].get("status") != "ok":
        return None
    out = {}
    for m in ("neg_mse", "discrimination"):
        x = np.asarray([evs[s][0]["metrics"]["capability_d1_d2"]["per_world"][m] for s in sorted(evs)], np.float64)
        row = {"mean": float(np.nanmean(x)), "per_seed": [float(np.nanmean(v)) for v in x],
               "controls": {c: evs[next(iter(evs))][0]["metrics"]["capability_d1_d2"][f"control_{c}"][m]
                            for c in ("zero", "marginal")}}
        if tgt != 0 and set(init) >= set(evs):
            x0 = np.asarray([init[s][0]["metrics"]["capability_d1_d2"]["per_world"][m] for s in sorted(evs)],
                            np.float64)
            d = x - x0
            row["vs_init_paired"] = {"delta": float(np.nanmean(d)), "per_seed": [float(np.nanmean(v)) for v in d]}
            if len(evs) >= 2:
                b, _ = boot({"d": d}, f"phase2/{arm}@{tgt}/cap/{m}/vi")
                row["vs_init_paired"]["ci95"] = b["d"]["ci95"]
        out[m] = row
    return out


def screen_timeline(by_arm, arm, mtype) -> list:
    """[(target, max transitions over seeds, screen pass)] in training order (heldout caused rate vs random)."""
    out = []
    for tgt in TARGETS:
        r = compare_row(by_arm, arm, tgt, "heldout", "caused", mtype) if arm in by_arm else None
        if r is not None:
            out.append((tgt, max(int(v) for v in r["at"].values()), bool(r.get("screen_pass"))))
    return out


def cmd_summarize(a) -> dict:
    P = paths(a.root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    by_arm = load_runs(a.root)
    out = {"schema": "crucible6/phase2-summary/v1", "experiment_id": EXPERIMENT_ID, "development": True,
           "generated_utc": utc(), "protocol": PROTOCOL, "source_commit": _git_head(), "runs": {}, "curves": {},
           "comparisons": {}, "generalization": {}, "capability": {}, "learns_at_all": {}, "screen": {},
           "accounting": {}}
    for arm, seeds in sorted(by_arm.items()):
        for seed, r in sorted(seeds.items()):
            st, end, rid = r["state"], r["end"], r["state"]["run_id"]
            comp = st["compute"]
            last_ck = st["checkpoints"][-1] if st["checkpoints"] else None
            out["runs"][rid] = {
                "arm": arm, "seed": seed, "status": st["status"],
                "agent_environment_transitions": st["agent_environment_transitions"],
                "evaluation_transitions": st["ledger"]["run"]["evaluation_transitions"],
                "gradient_updates": st["ledger"]["run"]["gradient_updates"],
                "replayed_transitions": st["ledger"]["run"]["replayed_transitions"],
                "environment_ticks": st["ledger"]["run"]["environment_ticks"],
                "inactive_slot_steps": st["ledger"]["run"]["inactive_slot_steps"],
                "episodes_completed": st["ledger"]["run"]["episodes_completed"],
                "cpu_seconds": comp["cpu_seconds"], "cpu_seconds_children": comp["cpu_seconds_children"],
                "wall_clock_seconds": comp["wall_clock_seconds"], "peak_rss_bytes": comp["peak_rss_bytes"],
                "training_flops": comp.get("training_flops"), "inference_flops": comp.get("inference_flops"),
                "flops_method": comp.get("flops_method"),
                "parameter_count": (r["start"] or {}).get("architecture", {}).get("parameter_count"),
                "source_commit": (r["start"] or {}).get("source_commit"),
                "steady_active_transitions_per_s": (end or {}).get("steady_active_transitions_per_s"),
                "termination_reason": (end or {}).get("termination_reason"), "run_record": str(r["record"]),
                "run_record_sha256": sha256_file(r["record"]), "chain_ok": r["chain_ok"],
                "evaluation_wall_s": [round(e["evaluator"]["wall_s"], 1) for e in r["evs"]],
                "checkpoints": [{k: c.get(k) for k in ("targets", "agent_environment_transitions",
                                                       "checkpoint_sha256", "bytes")}
                                | {"kept": bool(c.get("path") and Path(c["path"]).exists())}
                                for c in st["checkpoints"]],
                "last_checkpoint": None if last_ck is None else last_ck["agent_environment_transitions"],
                "segments": st.get("segments"), "cam_adapter": r.get("adapter")}
            out["curves"][rid] = [{"at": e["at_agent_environment_transitions"], "targets": e.get("targets"),
                                   "by_mtype": {sn: e["metrics"]["sets"][sn]["by_mtype"] for sn in e["metrics"]["sets"]},
                                   "overall": {sn: e["metrics"]["sets"][sn]["overall"] for sn in e["metrics"]["sets"]},
                                   "capability": {k: v for k, v in e["metrics"]["capability_d1_d2"].items()
                                                  if k != "per_world"}} for e in r["evs"]]
    for arm in sorted(by_arm):
        for tgt in TARGETS:
            if not evs_at(by_arm[arm], tgt):
                continue
            key = f"{arm}@{tgt}"
            out["comparisons"][key] = {sn: {f"{met}" + (f"/{mt}" if mt else ""): compare_row(by_arm, arm, tgt, sn,
                                                                                            met, mt)
                                            for mt in (None,) + MTYPES for met in SUMMARY_METRICS}
                                       for sn in EVAL_SETS}
            out["generalization"][key] = {
                f"{pair}/{met}" + (f"/{mt}" if mt else ""): gap_row(by_arm, arm, tgt, a_, b_, met, mt)
                for pair, (a_, b_) in {"heldout-familiar": ("heldout", "familiar"),
                                       "novel-heldout": ("novel", "heldout")}.items()
                for met in ("return", "caused") for mt in (None,) + MTYPES}
            cap = capability_row(by_arm, arm, tgt)
            if cap:
                out["capability"][key] = cap
        last = [t for t in TARGETS if evs_at(by_arm[arm], t)]
        if last:
            row = compare_row(by_arm, arm, last[-1], "heldout", "return", None)
            vi = (row or {}).get("vs_init_paired")
            out["learns_at_all"][arm] = {
                "final_target": last[-1], "return_vs_init": vi,
                "pass": bool(vi and vi.get("ci95") and vi["ci95"][0] > 0 and all(v > 0 for v in vi["per_seed"])),
                "ep_len_vs_init": (compare_row(by_arm, arm, last[-1], "heldout", "ep_len", None) or {}).get(
                    "vs_init_paired"),
                "caused_vs_init": {t: (compare_row(by_arm, arm, last[-1], "heldout", "caused", t) or {}).get(
                    "vs_init_paired") for t in MTYPES}}
        out["screen"][arm] = {t: [{"target": tg, "at_max": at, "pass": ok} for tg, at, ok in
                                  screen_timeline(by_arm, arm, t)] for t in MTYPES}
    tot = {}
    for rid, r in out["runs"].items():
        t = tot.setdefault(r["arm"], {"cpu_h": 0.0, "wall_h": 0.0, "transitions": 0, "evaluation_transitions": 0,
                                      "gradient_updates": 0, "training_flops": 0.0, "inference_flops": 0.0,
                                      "peak_rss_bytes": 0, "runs": 0})
        t["cpu_h"] += (r["cpu_seconds"] + (r["cpu_seconds_children"] or 0)) / 3600
        t["wall_h"] += r["wall_clock_seconds"] / 3600
        t["transitions"] += r["agent_environment_transitions"]
        t["evaluation_transitions"] += r["evaluation_transitions"]
        t["gradient_updates"] += r["gradient_updates"]
        t["peak_rss_bytes"] = max(t["peak_rss_bytes"], r["peak_rss_bytes"])
        for k in ("training_flops", "inference_flops"):
            t[k] = None if (t[k] is None or r[k] is None) else t[k] + r[k]
        t["runs"] += 1
    out["accounting"] = tot
    out["scores"] = {f.stem: dict(json.loads(f.read_text()), verifier="integrated (integ-d692)")
                     for f in sorted(P["scores"].glob("d3-*.json"))} if P["scores"].exists() else {}
    if (P["scores"] / SCORE_TAG).exists():
        out["scores"].update({f"{SCORE_TAG}/{f.stem}": dict(json.loads(f.read_text()), verifier=SCORE_TAG)
                              for f in sorted((P["scores"] / SCORE_TAG).glob("d3-*.json"))})
    from crucible6.discovery import registry as RG
    if P["registry"].exists():
        reg = RG.Registry(P["registry"])
        out["registry"] = {"path": str(P["registry"]), "check": reg.check(), "verified": len(reg.verified()),
                           "candidates": sum(r["extension"]["record_type"] == "candidate" for r in reg.candidates()),
                           "outcomes": sum(r["extension"]["record_type"] == "verification_outcome"
                                           for r in reg.candidates()),
                           "candidates_sha256": sha256_file(P["registry"] / "candidates.jsonl")
                           if (P["registry"] / "candidates.jsonl").exists() else None}
    man = P["pools"] / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        out["pools"] = {k: {kk: v.get(kk) for kk in ("family", "split", "n_worlds", "content_sha256",
                                                    "records_sha256", "mtype_counts")} for k, v in m["pools"].items()}
    out["null_rates_ws_fam"] = null_rates()
    full = json.dumps(out, sort_keys=True, default=_jd, separators=(",", ":")).encode()
    with open(RESULTS / "summary_full.json.gz.tmp", "wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:                    # every comparison and curve
        fh.write(full)
    os.replace(RESULTS / "summary_full.json.gz.tmp", RESULTS / "summary_full.json.gz")
    keep = ("return", "caused", "ep_len") + tuple(f"{m}/{t}" for m in ("caused", "return") for t in MTYPES)
    compact = {k: v for k, v in out.items() if k not in ("comparisons", "curves", "scores", "generalization")}
    compact["comparisons_headline"] = {key: {sn: {m: {kk: vv for kk, vv in (r or {}).items() if kk != "at"}
                                                  for m, r in sets[sn].items() if m in keep}
                                             for sn in sets} for key, sets in out["comparisons"].items()}
    compact["generalization_headline"] = {key: {m: r for m, r in g.items() if m.endswith(("/return", "/caused"))}
                                          for key, g in out["generalization"].items()}
    compact["scores_index"] = {k: [{x: r.get(x) for x in ("arm", "budget", "mtype", "kind", "verdict", "failed_checks")}
                                   for r in v.get("rows", [])] for k, v in out["scores"].items()}
    compact["full_summary"] = {"path": "summary_full.json.gz", "sha256": hashlib.sha256(full).hexdigest()}
    atomic_json(RESULTS / "summary.json", compact)
    ann = registry_adapter_annotations(a.root)
    if ann:
        atomic_json(RESULTS / "registry_cam_adapter_annotations.json", ann)
    (RESULTS / "tables.md").write_text(render_tables(out))
    log(f"summary: {len(out['runs'])} runs, {len(out['comparisons'])} comparisons -> {RESULTS / 'summary.json'}")
    return out


def registry_adapter_annotations(root=None) -> dict:
    """An annotation of the hash-chained registry (never rewritten): every record of a CAM group, identified by its
    record_sha256 and line, mapped to the CAM adapter its learners ran on (cam = adapter 5.0, cam60 = adapter 6.0;
    cross-checked against the runs' own labels). Review REV_PHASE2_PILOT item 7."""
    from crucible6.discovery import registry as RG
    P = paths(root)
    if not (P["registry"] / "candidates.jsonl").exists():
        return {}
    reg = RG.Registry(P["registry"])
    check = reg.check()
    labels = {}
    for g, seeds in load_runs(root).items():
        if g in CAM_ARMS:
            ls = {canonical_adapter(r["adapter"]) for r in seeds.values()}
            if ls != {CAM_ARM_ADAPTER[g]}:
                raise RuntimeError(f"{g}: run labels {ls} differ from the arm's adapter {CAM_ARM_ADAPTER[g]}")
            labels[g] = CAM_LABELS[CAM_ARM_ADAPTER[g]]
    out = {"schema": "crucible6/phase2-registry-annotation/v1", "experiment_id": EXPERIMENT_ID, "written_utc": utc(),
           "note": "annotation only: the registry files are append-only and hash-chained and are not rewritten",
           "registry": str(P["registry"]), "check": check, "files": {}, "records": []}
    for name in ("candidates.jsonl", "verified.jsonl"):
        f = P["registry"] / name
        if not f.exists():
            continue
        out["files"][name] = {"sha256": sha256_file(f), "lines": len(f.read_text().splitlines())}
        for i, ln in enumerate(f.read_text().splitlines(), start=1):
            r = json.loads(ln)
            lid = r["learner_id"].split("/")[-1]
            group = lid.rsplit("-s", 1)[0] if lid.rsplit("-s", 1)[-1].isdigit() else lid
            if group in CAM_ARMS:
                out["records"].append({"file": name, "line": i, "record_sha256": r["extension"]["record_sha256"],
                                       "discovery_id": r["discovery_id"], "record_type": r["extension"]["record_type"],
                                       "learner_id": r["learner_id"], "discovery_level": r["discovery_level"],
                                       "verification_status": r["verification_status"], "arm": group,
                                       "adapter_label": labels.get(group, CAM_LABELS[CAM_ARM_ADAPTER[group]])})
    return out


def null_rates() -> dict:
    try:
        from crucible6.discovery import disc_metric as DM
        return {t: DM.null_rate(t) for t in MTYPES}
    except Exception as e:                                         # noqa: BLE001
        return {"error": str(e)}


def _f(v, d=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return str(v)


def _e(v):
    return "-" if v is None else f"{float(v):.2e}"


def _ci(r, key="ci95", d=3):
    if not r or not r.get(key):
        return ""
    lo, hi = r[key]
    return f" [{lo:.{d}f}, {hi:.{d}f}]"


def render_tables(out: dict) -> str:
    """Markdown tables of the summary (development data)."""
    L = ["# Phase 2 development pilot: tables (generated by `phase2_pilot.py summarize`; DEVELOPMENT DATA)", "",
         f"generated {out['generated_utc']} at {out['source_commit']}", ""]
    cams = sorted({r["cam_adapter"] for r in out["runs"].values() if r.get("cam_adapter")})
    if cams:
        L += [f"CAM adapters of the CAM runs: {', '.join(cams)}." + (f" Adapter 5.0: {CAM_V50_DEFECT}." if any(
            canonical_adapter(c) == "5.0" for c in cams) else ""),
              ""]
    L += ["## Runs", "", "| run | status | transitions | eval transitions | updates | CPU-h | wall-h | peak RSS GB | "
          "train FLOPs | infer FLOPs | params | steady tr/s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(out["runs"].items()):
        L.append(f"| {rid} | {r['status']} | {r['agent_environment_transitions']:,} | {r['evaluation_transitions']:,} "
                 f"| {r['gradient_updates']:,} | {(r['cpu_seconds'] + (r['cpu_seconds_children'] or 0)) / 3600:.2f} "
                 f"| {r['wall_clock_seconds'] / 3600:.2f} | {r['peak_rss_bytes'] / 1e9:.1f} | "
                 f"{_e(r['training_flops'])} | {_e(r['inference_flops'])} | "
                 f"{_f(r['parameter_count'])} | {_f(r['steady_active_transitions_per_s'], 0)} |")
    L += ["", "## Held-out learning curves (mean over seeds [CI95 seeds x worlds]; diff to random on the same worlds)",
          "", "| arm@target | seeds | return | vs random | caused (any type) | ep_len | intake caused | thermal | "
          "ignition | mixing | catalysis |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in out["comparisons"].items():
        h = c["heldout"]
        r = h.get("return") or {}
        cells = [f"{_f(r.get('mean'))}{_ci(r)}", f"{_f((r.get('vs_random') or {}).get('delta'))}"
                 f"{_ci(r.get('vs_random'))}", f"{_f((h.get('caused') or {}).get('mean'))}",
                 f"{_f((h.get('ep_len') or {}).get('mean'), 1)}"]
        for t in MTYPES:
            x = h.get(f"caused/{t}") or {}
            mark = " *" if x.get("screen_pass") else ""
            cells.append(f"{_f(x.get('mean'))}{mark}")
        L.append(f"| {key} | {r.get('n_seeds', '-')} | " + " | ".join(cells) + " |")
    L += ["", "`*` = screen passed (caused minus random CI95 lower bound > 0.05; PROTOCOL section 8)", ""]
    L += ["## Learns at all (heldout return, final minus initial, paired)", "", "| arm | final target | delta "
          "[CI95] | per seed | pass |", "|---|---|---|---|---|"]
    for arm, v in out["learns_at_all"].items():
        vi = v.get("return_vs_init") or {}
        L.append(f"| {arm} | {v['final_target']} | {_f(vi.get('delta'), 4)}{_ci(vi, d=4)} | "
                 f"{', '.join(_f(x, 4) for x in vi.get('per_seed', []))} | {v['pass']} |")
    if out["capability"]:
        L += ["", "## CAM reward-prediction capability (A-intake lab queries; D1 neg-MSE, D2 discrimination)", "",
              "| arm@target | neg_mse | vs init | discrimination | vs init | zero / marginal neg_mse | "
              "zero / marginal discrimination |", "|---|---|---|---|---|---|---|"]
        for key, c in out["capability"].items():
            nm, ds = c["neg_mse"], c["discrimination"]
            L.append(f"| {key} | {_f(nm['mean'], 4)} | {_f((nm.get('vs_init_paired') or {}).get('delta'), 4)}"
                     f"{_ci(nm.get('vs_init_paired'), d=4)} | {_f(ds['mean'])} | "
                     f"{_f((ds.get('vs_init_paired') or {}).get('delta'))}{_ci(ds.get('vs_init_paired'))} | "
                     f"{_f(nm['controls']['zero'], 4)} / {_f(nm['controls']['marginal'], 4)} | "
                     f"{_f(ds['controls']['zero'])} / {_f(ds['controls']['marginal'])} |")
    if out["scores"]:
        L += ["", "## D3 / D1 / D2 verifiers (`integrated` = integ-d692's verifier; `feat-d694` = feat's WS-DX D6-94 "
              "verifiers; caused rate per agent-episode on the 32 fresh val worlds of each type)", "",
              "| verifier | arm@budget | type | verdict | failed | candidate | random | frozen | wait | replay |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, sc in sorted(out["scores"].items(), key=lambda kv: (kv[1].get("arm", ""), kv[1].get("budget", 0),
                                                                    kv[0])):
            ver = "feat-d694" if k.startswith(f"{SCORE_TAG}/") else "integrated"
            for row in sc["rows"]:
                if row.get("kind") == "capability":
                    for lvl, v in row["levels"].items():
                        L.append(f"| {ver} | {row['arm']}@{row['budget']} | {lvl} first-observation reward | "
                                 f"{v['verdict']} | {','.join(v['failed_checks'])} | | | | | |")
                    continue
                if row.get("kind") == "predictive_in_context":
                    for t, lv in row["types"].items():
                        for lvl, v in lv.items():
                            tt = (v.get("reproducibility") or {}).get("tests", {})
                            cm = next((x.get("candidate_mean") for x in tt.values()), None)
                            L.append(f"| {ver} | {row['arm']}@{row['budget']} | {t} {lvl} in-context "
                                     f"({v['metric']}) | {v['verdict']} | {','.join(v['failed_checks'])} | {_f(cm)} | "
                                     f"marginal {_f((tt.get('marginal') or {}).get('control_mean'))} | "
                                     f"{_f((tt.get('frozen') or {}).get('control_mean'))} | | |")
                    continue
                if "mtype" not in row:
                    continue
                tests = (row.get("reproducibility") or {}).get("tests", {})
                cm = next((x.get("candidate_mean") for x in tests.values()), None)
                L.append(f"| {ver} | {row['arm']}@{row['budget']} | {row['mtype']} | {row['verdict']} | "
                         f"{','.join(row['failed_checks'])} | {_f(cm)} | " + " | ".join(
                             f"{_f((tests.get(c) or {}).get('control_mean'))}"
                             + (" ok" if (tests.get(c) or {}).get("pass") else "")
                             for c in ("random", "frozen", "wait_only", "contingency_shuffled_replay")) + " |")
    L += ["", "## Compute by arm", "", "| arm | runs | transitions | CPU-h | wall-h | training FLOPs | inference "
          "FLOPs |", "|---|---|---|---|---|---|---|"]
    for arm, t in out["accounting"].items():
        L.append(f"| {arm} | {t['runs']} | {t['transitions']:,} | {t['cpu_h']:.2f} | {t['wall_h']:.2f} | "
                 f"{_e(t['training_flops'])} | {_e(t['inference_flops'])} |")
    return "\n".join(L) + "\n"


# ================================================================================================ status
def cmd_status(a) -> dict:
    P = paths(a.root)
    rows = {}
    for sp in sorted(P["runs"].glob("*/state.json")) if P["runs"].exists() else []:
        st = json.loads(sp.read_text())
        alive = _pid_alive(st.get("pid")) if st["status"] == "running" else None
        rows[st["run_id"]] = {"status": st["status"], "pid_alive": alive,
                              "transitions": st["agent_environment_transitions"], "max": st["max_transitions"],
                              "cpu_h": round(st["compute"]["cpu_seconds"] / 3600, 3),
                              "wall_h": round(st["compute"]["wall_clock_seconds"] / 3600, 3),
                              "last_eval": (st["evaluations"][-1]["headline"]["heldout"] if st["evaluations"]
                                            else None), "updated": st["updated_utc"],
                              "resume_command": st["resume_command"]}
    print(json.dumps(rows, indent=1, default=_jd))
    return rows


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:                                              # noqa: BLE001
        return False


# ================================================================================================ main
def _sigterm(*_):
    raise SystemExit(143)                  # `timeout` / kill: the harness writes a failure record and the state file


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=None, help="run root (default /workspace/crucible6-runs/exp/phase2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--only", default=None)
    p = sub.add_parser("train")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--max-transitions", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--soft-wall-s", type=float, default=None)
    p.add_argument("--cpus", default=None, help="the taskset lane (for the recorded resume command only)")
    p.add_argument("--tag", default="", help="run group suffix (e.g. a fixed-adapter CAM rerun: --tag v51 gives "
                                            "run ids camv51-s<seed>, never pooled with cam-s<seed>)")
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--at", type=int, default=None)
    p = sub.add_parser("score")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mtypes", default=None)
    p.add_argument("--wait", action="store_true", help="block until every seed's checkpoint at the budget exists")
    p.add_argument("--wait-timeout-s", type=float, default=86400.0)
    sub.add_parser("summarize")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.root:
        a.root = Path(a.root)
    signal.signal(signal.SIGTERM, _sigterm)
    return {"pools": cmd_pools, "train": cmd_train, "eval": cmd_eval, "score": cmd_score,
            "summarize": cmd_summarize, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
