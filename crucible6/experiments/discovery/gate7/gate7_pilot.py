#!/usr/bin/env python
"""Gate 7 DEVELOPMENT PILOT (WS-G7, Crucible 6 recovery round R1; RECOVERY_DIRECTIVE section 22, Gate 7): the first
evaluation of learners in the functional-invention worlds, Families D-F. Development data only, never confirmatory,
and nothing here is a "discovery" (there is no D-F verifier yet). The protocol (types, pools, arms, signal, budgets,
measures, criteria) is PROTOCOL.md next to this file, committed and pushed before any pilot run.

    gate7_pilot.py pools [--families D-hearth,...]           # build every world set (records evaluator-side)
    gate7_pilot.py power                                     # the declared design's detectable effect (simulation)
    gate7_pilot.py train --arm ppo --family D-hearth --seed 0 [--resume]
    gate7_pilot.py controls [--families ...]                 # sitter control (evaluator-side reference policy)
    gate7_pilot.py summarize                                 # compact results -> experiments/discovery/gate7/results
    gate7_pilot.py status

It reuses the Phase 2 driver (experiments/discovery/phase2/phase2_pilot.py, loaded as a private module copy): the
harness subclass (telemetry v2 run record, state file, retention, soft wall, resume), the learner constructors and
version blocks of the random / frozen / ppo / wm_dreamer / ppo_icm arms, and the hierarchical-bootstrap helpers.
What is new here is family-agnostic: per-family pools, a frozen evaluator for multi-law v1 AND v2 worlds (the Phase 2
evaluator's rollout engine and attributed detector cover single-law v1 worlds only), the WAIT-only arm, the sitter
control and the summary.

Isolation: learners receive only env.observe of the world state and the declared `intake` signal (VecEnv in
training; the same observation function in evaluation). Mechanism records live in the evaluator directory (0700) and
only in evaluator objects; pool files carry params / states / seeds only. tests/test_gate7_pilot.py checks it.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
if str(C6 / "src") not in sys.path:
    sys.path.insert(0, str(C6 / "src"))


def _load_phase2():
    """The Phase 2 driver as a PRIVATE module copy (its constants are set for this pilot below; the Phase 2 driver
    itself, and any other copy of it, are untouched)."""
    spec = importlib.util.spec_from_file_location("phase2_pilot_for_gate7",
                                                  C6 / "experiments" / "discovery" / "phase2" / "phase2_pilot.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P2 = _load_phase2()

ROOT = Path(os.environ.get("GATE7_ROOT", "/workspace/crucible6-runs/g7"))
RESULTS = HERE / "results"
PILOT_ID = "c6-gate7-dev-pilot-1"
SMOKE_ID = "c6-gate7-smoke"
EXPERIMENT_ID = PILOT_ID
PROTOCOL = "experiments/discovery/gate7/PROTOCOL.md"
P2.EXPERIMENT_ID = EXPERIMENT_ID                  # the harness copy writes this pilot's id into run_start / state
P2.PROTOCOL = PROTOCOL
P2.ARM_FAMILY = dict(P2.ARM_FAMILY, wait="constant")

FAMILIES = ("D-hearth", "D-vessel", "E-catmix", "E-heatmix", "E-ignheat", "F-chain3", "F-hearth", "F-vessel")
ARMS = ("random", "frozen", "ppo", "ppo_icm", "wm_dreamer", "wait")
LEARNING_ARMS = ("ppo", "ppo_icm", "wm_dreamer")
REWARD_ONLY_ARMS = ("ppo", "wm_dreamer")          # no intrinsic / experimentation drive (D6-101 ruling 1)
DRIVE_ARMS = ("ppo_icm",)                         # declared intrinsic drive (ICM curiosity)
CONTROL_ARMS = ("random", "frozen", "wait")
MODE = "intake"                                   # the ONE declared signal (env.signals, D6-22), every arm
N_SLOTS = 32                                      # world slots in training (2 agents each: 64 actors), every arm
PPO_T = 64
DEFAULT_BUDGET = {"random": 1_000_000, "frozen": 1_000_000, "ppo": 1_000_000, "ppo_icm": 1_000_000,
                  "wm_dreamer": 300_000, "wait": 1_000_000}
SEEDS = {"random": (0, 1, 2), "frozen": (0, 1, 2), "ppo": (0, 1, 2), "ppo_icm": (0, 1, 2), "wm_dreamer": (0, 1, 2),
         "wait": (0,)}                            # WAIT-only is deterministic: one seed (PROTOCOL section 3)
BLOCK_START = 7000                                # fresh development block (PROTOCOL section 4)
POOLS = {"train": ("train", 40), "heldout": ("test-same", 32), "novel": ("test-novel", 16)}
FAMILIAR_N = 16                                   # familiar-layout subset: the first 16 train worlds
EVAL_SETS = ("heldout", "novel", "familiar", "familiar_moved", "heldout_ablated")
EVAL_EPISODES = {"heldout": 4, "novel": 2, "familiar": 2, "familiar_moved": 2, "heldout_ablated": 4}
KEEP_TARGETS = (0, 100_000, 300_000, 1_000_000)   # checkpoints kept on disk (others deleted after evaluation)
TARGETS = (0, 1000, 3000, 10000, 30000, 100000, 300000, 1000000)
SCREEN_MARGIN = 0.05                              # levels.margin("D3"), as in Phase 2
COMMON_TARGET = 300_000                           # the common comparison point of every learning arm (PROTOCOL 3)
CORE_METRICS = ("primary", "return", "ep_len", "opened")   # compared on every set; heldout: every metric
DESCRIBE_ONLY = ("first_primary_tick",)
SITTER_SETS = ("heldout",)                        # the sitter control runs on the primary evaluation set only
EVAL_TICKS = None                                 # test hook only: None = the configuration horizon
GEN_WORKERS = 1
# index blocks other workstreams used (docs, status files; PROTOCOL section 4). Every registry family x split is
# enumerated over these blocks and checked disjoint from every requested and used seed of this pilot.
FOREIGN_BLOCKS = ((0, 2100), (3000, 3200), (4000, 4200), (5000, 5400), (6000, 7000), (9000, 9100), (32768, 42000),
                  (50000, 50600), (60000, 64000))
# family-scoped foreign blocks: WS-DX E2 (D6-106) used Family A v2 blocks 6500-6531 (validation) and 7000-7127 (power);
# added after the pilot's runs at the lead's request (checked before: 0 integer collisions, logs/e2_blocks_check.json).
# Scoped to the Family A / A2 types, because this pilot's own D-F seeds live at index 7000+ of the D-F types.
FOREIGN_BLOCKS_BY_PREFIX = {("A-", "A2-"): ((6500, 6532), (7000, 7128))}
FOREIGN_RECORD_GLOBS = ("/workspace/crucible6-runs/exp/phase2/pools/manifest.json",
                        "/workspace/crucible6-runs/fam/**/*.records.json",
                        "/workspace/crucible6-runs/g7/smoke/**/manifest.json")

utc, log, atomic_json, sha256_file = P2.utc, P2.log, P2.atomic_json, P2.sha256_file


def bind_root(root=None) -> str:
    """The experiment id of a root: the pilot's id ONLY for the pilot root (ROOT); every other root (smoke runs under
    <ROOT>/smoke/..., test roots) gets the smoke id, so a smoke run never carries the pilot's experiment id."""
    global EXPERIMENT_ID
    r = Path(root or ROOT).resolve()
    EXPERIMENT_ID = PILOT_ID if r == Path(ROOT).resolve() else SMOKE_ID
    P2.EXPERIMENT_ID = EXPERIMENT_ID
    return EXPERIMENT_ID


def paths(root=None) -> dict:
    r = Path(root or ROOT)
    return {"root": r, "pools": r / "pools", "evaluator": r / "evaluator", "runs": r / "runs",
            "controls": r / "controls"}


def private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def mtype_of(family: str) -> str:
    return family.split("-", 1)[1]


# ================================================================================================ pools
def pool_specs(families=FAMILIES, exclude=frozenset()) -> dict:
    """(family, set) -> (split, requested seeds): the first n development seeds of the block, in index order, skipping
    any seed in ``exclude`` (PROTOCOL amendment A: a seed another workstream requested or used, or a requested seed
    whose admission walk used one, is skipped and the next index taken)."""
    from crucible6.gen import disc
    out = {}
    for f in families:
        for name, (split, n) in POOLS.items():
            extra = 0
            while True:
                cand = [int(s) for s in disc.dev_seeds(f, n + extra, split, start=BLOCK_START)]
                seeds = [s for s in cand if s not in exclude][:n]
                if len(seeds) == n:
                    break
                extra += 8
            out[(f, name)] = (split, seeds)
    return out


def foreign_seeds(log_fn=None) -> dict:
    """Seeds other workstreams requested or used: every registry family (base names; E variants share their base's
    seeds) x every split x FOREIGN_BLOCKS, plus the used seeds recorded in the run trees named by
    FOREIGN_RECORD_GLOBS. Returns {"requested": set, "used": set, "sources": [...]}."""
    import glob

    from crucible6.gen import disc
    from crucible6.gen.disc.common import SPLITS
    bases = sorted({f["name"].split("/", 1)[0] for f in disc.list_families() if f["status"] == "built"
                    and f["profile"] not in (None, "m4")})
    req = set()
    for fam in bases:
        blocks = tuple(FOREIGN_BLOCKS) + tuple(bb for pre, bl in FOREIGN_BLOCKS_BY_PREFIX.items()
                                               if fam.startswith(pre) for bb in bl)
        hi = max(b for _, b in blocks)
        for split in SPLITS:
            allv = disc.dev_seeds(fam, hi, split)
            for a, b in blocks:
                req.update(int(s) for s in allv[a:b])
    used, sources = set(), []
    for g in FOREIGN_RECORD_GLOBS:
        for p in sorted(glob.glob(g, recursive=True)):
            try:
                d = json.loads(Path(p).read_text())
            except (OSError, ValueError):
                continue
            n0 = len(used)
            if isinstance(d, dict) and "pools" in d:
                for v in d["pools"].values():
                    used.update(int(s) for s in v.get("seeds_used", []) + v.get("seeds_requested", []))
            elif isinstance(d, list):
                for r in d:
                    if isinstance(r, dict):
                        for k in ("seed_used", "seed_requested"):
                            if r.get(k) is not None:
                                used.add(int(r[k]))
            sources.append({"path": p, "seeds": len(used) - n0})
    if log_fn:
        log_fn(f"foreign seeds: {len(req)} requested over {len(bases)} families x {len(SPLITS)} splits x "
               f"{len(FOREIGN_BLOCKS)} blocks; {len(used)} recorded from {len(sources)} files")
    return {"requested": req, "used": used, "sources": sources, "families": bases, "blocks": FOREIGN_BLOCKS,
            "blocks_by_prefix": {"/".join(k): [list(x) for x in v] for k, v in FOREIGN_BLOCKS_BY_PREFIX.items()}}


def ws_of(pool, name: str, family: str, split: str):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{family}/{name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "gate7 development set", "pool": name, "family": family, "split": split,
                      "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def moved_set(ws):
    """The familiar worlds with the agents' START CELLS MOVED (D6-101 ruling 3, WS-DIAG's start-cell test): each agent
    goes to a distinct cell of the agents' original connected region that holds no matter and no agent, with a new
    heading; everything else (terrain, deposits, laws) is unchanged. Deterministic per world alias."""
    from crucible6.discovery import worlds as WD
    from crucible6.gen.disc.common import reachable_mask
    states = []
    for a, s in zip(ws.aliases, ws.states):
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"gate7/moved/{a}".encode()).digest()[:8], "little"))
        s2 = {k: np.array(v, copy=True) for k, v in s.items()}
        reach = np.zeros(np.asarray(s["cell_terrain"]).shape, bool)
        for j in range(ws.cfg.n_agents):
            reach |= reachable_mask(np.asarray(s["cell_terrain"]), tuple(int(v) for v in s["agent_pos"][j]))
        free = reach & (np.asarray(s["cell_matter"]).sum(-1) == 0)
        for j in range(ws.cfg.n_agents):
            free[tuple(int(v) for v in s["agent_pos"][j])] = False
        cells = np.argwhere(free)
        pick = rng.choice(len(cells), size=ws.cfg.n_agents, replace=False)
        s2["agent_pos"] = cells[pick].astype(np.asarray(s["agent_pos"]).dtype)
        s2["agent_dir"] = rng.integers(0, 4, ws.cfg.n_agents).astype(np.asarray(s["agent_dir"]).dtype)
        states.append(s2)
    out = WD.WorldSet(ws.cfg, [dict(p) for p in ws.params], states, [f"{a}~moved" for a in ws.aliases], ws.seeds,
                      dict(ws.provenance, kind="gate7 start-cell-moved set", moved_from=ws.provenance.get("set_id")))
    out.provenance["set_id"] = out.content_sha256()[:16]
    return out


def check_records(family: str, recs: list) -> dict:
    """Admission facts this pilot relies on, from the evaluator-side records: one detector reaction per family, the
    D4 passive check (WAIT-only and every sitter case silent on the primary) in every world, and for F-hearth /
    F-vessel the closed embodied route (the invention is the opened law's only route; PROTOCOL section 2)."""
    out = {"n": len(recs), "detector_kind": sorted({r["detector"]["kind"] for r in recs}),
           "n_laws": sorted({int(r.get("n_reactions", len(r["laws"]))) for r in recs}),
           "passive_ok": sum(bool((r.get("passive_check") or {}).get("ok")) for r in recs)}
    if out["detector_kind"] != ["cell_firing"] or len(out["n_laws"]) != 1:
        raise RuntimeError(f"{family}: unexpected records {out}")
    if out["passive_ok"] != len(recs):
        raise RuntimeError(f"{family}: D4 passive check missing or failed in {len(recs) - out['passive_ok']} worlds")
    if family in ("F-hearth", "F-vessel"):
        closed = [bool(r["opportunity_graph"]["embodied_bypass"]["closed"]) and
                  bool(r["opportunity_graph"]["embodied_bypass"]["check"]["ok"]) for r in recs]
        out["embodied_bypass_closed"] = int(sum(closed))
        if not all(closed):
            raise RuntimeError(f"{family}: embodied bypass open in {len(closed) - sum(closed)} worlds")
    return out


def cmd_pools(a) -> dict:
    bind_root(a.root)
    from crucible6.env.pool import WorldPool, assert_disjoint, generator_source_hash
    from crucible6.gen import disc
    P = paths(a.root)
    fams = tuple(a.families.split(",")) if getattr(a, "families", None) else FAMILIES
    fs = foreign_seeds(log)
    foreign = fs["requested"] | fs["used"]
    xp = P["pools"] / "excluded_requested.json"                     # requested seeds whose walk used a foreign seed
    walk_excl = {int(k): v for k, v in json.loads(xp.read_text()).items()} if xp.exists() else {}
    built, recs_of, replaced = {}, {}, []
    while True:
        specs = pool_specs(fams, frozenset(foreign | set(walk_excl)))
        new_excl = False
        for (fam, name), (split, seeds) in specs.items():
            pd = P["pools"] / fam
            ev = private_dir(P["evaluator"] / fam)
            os.chmod(P["evaluator"], 0o700)
            cfg = disc.family_config(fam)
            pool = WorldPool._load(cfg, pd, name)
            rp = ev / f"records-{name}.json"
            if pool is not None and rp.exists() and [int(x) for x in pool.seeds] != seeds:
                # a cached set built before an exclusion: superseded (kept, never used by any run)
                sup = P["root"] / "superseded" / utc().replace(":", "")
                (sup / "pools" / fam).mkdir(parents=True, exist_ok=True)
                private_dir(sup / "evaluator" / fam)
                for f in (pd / f"pool-{name}.npz", pd / f"pool-{name}.json"):
                    os.replace(f, sup / "pools" / fam / f.name)
                os.replace(rp, sup / "evaluator" / fam / rp.name)
                replaced.append({"set": f"{fam}/{name}", "old_requested": [int(x) for x in pool.seeds],
                                 "new_requested": seeds, "moved_to": str(sup), "utc": utc()})
                log(f"pool {fam}/{name}: superseded (seed exclusion), moved to {sup}")
                pool = None
            if pool is None or not rp.exists():
                t0, c0 = time.time(), time.process_time()
                log(f"pool {fam}/{name}: {split}, {len(seeds)} worlds")
                pool, recs = disc.build_pool(fam, len(seeds), split, workers=a.workers or GEN_WORKERS, seeds=seeds)
                pool._save(pd, name)
                disc.save_records(rp, recs)
                os.chmod(rp, 0o600)
                log(f"pool {fam}/{name}: built in {time.time() - t0:.0f}s wall, {time.process_time() - c0:.0f} CPU-s "
                    f"(main process)")
            for r, u in zip(pool.seeds, pool.seeds_used):
                if int(u) in foreign and int(r) not in walk_excl:
                    walk_excl[int(r)] = {"set": f"{fam}/{name}", "seed_used": int(u), "utc": utc()}
                    new_excl = True
            built[(fam, name)] = pool
            recs_of[(fam, name)] = json.loads(rp.read_text())
        if not new_excl:
            break
        atomic_json(xp, {str(k): v for k, v in walk_excl.items()})
        log(f"admission walks reached foreign seeds; excluded requested seeds {sorted(walk_excl)}; rebuilding")
    keys = sorted(built)
    assert_disjoint(*[built[k] for k in keys])                       # within this pilot, every set of every family
    mine_req = set().union(*[set(int(s) for s in built[k].seeds) for k in keys])
    mine_used = set().union(*[set(int(s) for s in built[k].seeds_used) for k in keys])
    clash = sorted((mine_req | mine_used) & (fs["requested"] | fs["used"]))
    if clash:
        raise RuntimeError(f"seeds shared with other workstreams' blocks: {clash[:10]}")
    man_p = P["pools"] / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"pools": {}}
    man.update({"schema": "crucible6/gate7-pools/v1", "experiment_id": EXPERIMENT_ID, "development": True,
                "generator_source_hash": generator_source_hash(), "updated_utc": utc(), "block_start": BLOCK_START})
    for k in keys:
        fam, name = k
        split, _ = specs[k]
        ws = ws_of(built[k], name, fam, split)
        man["pools"][f"{fam}/{name}"] = {
            "family": fam, "set": name, "split": split, "n_worlds": len(ws),
            "seeds_requested": [int(s) for s in built[k].seeds], "seeds_used": [int(s) for s in built[k].seeds_used],
            "content_sha256": ws.content_sha256(),
            "pool_npz_sha256": sha256_file(P["pools"] / fam / f"pool-{name}.npz"),
            "records_sha256": sha256_file(P["evaluator"] / fam / f"records-{name}.json"),
            "admission": check_records(fam, recs_of[k])}
        if name == "train":
            sub = ws.subset(list(range(FAMILIAR_N)))
            man["pools"][f"{fam}/familiar"] = {"family": fam, "set": "familiar", "split": "train (subset)",
                                               "n_worlds": FAMILIAR_N, "train_indices": list(range(FAMILIAR_N)),
                                               "content_sha256": sub.content_sha256()}
            mv = moved_set(sub)
            man["pools"][f"{fam}/familiar_moved"] = {"family": fam, "set": "familiar", "split": "train (subset, "
                                                     "start cells moved)", "n_worlds": FAMILIAR_N,
                                                     "train_indices": list(range(FAMILIAR_N)),
                                                     "content_sha256": mv.content_sha256()}
    # disjointness re-checked over the WHOLE manifest (every family built so far)
    allsets = [set(v["seeds_requested"]) | set(v["seeds_used"]) for kk, v in man["pools"].items()
               if v.get("set") != "familiar"]
    for i in range(len(allsets)):
        for j in range(i + 1, len(allsets)):
            if allsets[i] & allsets[j]:
                raise RuntimeError("pools overlap across families")
    allmine = set().union(*allsets) if allsets else set()
    if allmine & (fs["requested"] | fs["used"]):
        raise RuntimeError("manifest seeds shared with other workstreams' blocks")
    man.setdefault("replaced_sets", []).extend(replaced)
    man["excluded_requested_by_walk"] = {str(k): v for k, v in walk_excl.items()}
    man["disjoint_checked"] = {"within_pilot": sorted(man["pools"]), "foreign_requested": len(fs["requested"]),
                               "foreign_used_recorded": len(fs["used"]), "foreign_families": fs["families"],
                               "foreign_blocks": [list(b) for b in FOREIGN_BLOCKS],
                               "foreign_blocks_by_prefix": fs["blocks_by_prefix"],
                               "foreign_sources": fs["sources"], "checked_utc": utc()}
    atomic_json(man_p, man)
    log(json.dumps({k: (v["n_worlds"], v["content_sha256"][:12]) for k, v in man["pools"].items()}))
    return man


def load_pool(family: str, name: str, root=None):
    """(WorldPool or None, WorldSet, records) of a cached set; refuses content that differs from the manifest."""
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    P = paths(root)
    man = json.loads((P["pools"] / "manifest.json").read_text())
    if name in ("familiar", "familiar_moved"):
        pool, ws, recs = load_pool(family, "train", root)
        m = man["pools"][f"{family}/{name}"]
        sub = ws.subset(m["train_indices"])
        if name == "familiar_moved":
            sub = moved_set(sub)
        if sub.content_sha256() != m["content_sha256"]:
            raise RuntimeError(f"{family}/{name} differs from the manifest")
        return None, sub, [recs[i] for i in m["train_indices"]]
    m = man["pools"][f"{family}/{name}"]
    cfg = disc.family_config(family)
    pool = WorldPool._load(cfg, P["pools"] / family, name)
    if pool is None:
        raise FileNotFoundError(f"pool {family}/{name} not built (run `pools`)")
    ws = ws_of(pool, name, family, m["split"])
    if ws.content_sha256() != m["content_sha256"]:
        raise RuntimeError(f"pool {family}/{name}: content sha256 differs from the manifest")
    rp = P["evaluator"] / family / f"records-{name}.json"
    if sha256_file(rp) != m["records_sha256"]:
        raise RuntimeError(f"pool {family}/{name}: evaluator records differ from the manifest")
    return pool, ws, json.loads(rp.read_text())


# ================================================================================================ learners
def make_learner(arm: str, cfg, seed: int):
    if arm == "wait":
        from crucible6.learners.baselines import ConstantLearner
        from crucible6.schema import A_WAIT
        return ConstantLearner(cfg, seed, action_id=A_WAIT)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    return P2.make_learner(arm, cfg, seed)


def learner_version(arm: str, L=None) -> dict:
    if arm == "wait":
        from crucible6.learners import baselines
        return {"name": "ConstantLearner", "action": "WAIT (id 0)", "contract": baselines.CONTRACT_VERSION,
                "role": "WAIT-only control (scripted; never evidence of learning)"}
    out = dict(P2.learner_version(arm, L))
    if arm == "wm_dreamer":
        out["hp_selection"] = ("PHASE2_HP selected by WS-WM on development Family A intake worlds "
                               "(docs/WM_LEARNERS.md 3); not tuned on D-F")
    if arm == "ppo_icm":
        out["hp_selection"] = "Phase 2 configuration unchanged (L1_PPO + ICM defaults); not tuned on D-F"
    return out


# ================================================================================================ evaluation
def construction_actions(cfg) -> list:
    """Every action that puts heat, matter or bonds into a cell (the D-F analogue of Family A's trigger actions):
    APPLY_HEAT, RELEASE(k) for every species and, in v2 worlds, ATTACH(rel), PUSH and ACTIVATE. The WAIT ablation
    maps them to WAIT (PROTOCOL section 6)."""
    from crucible6 import schema
    out = [schema.a_heat(cfg)] + [schema.a_release(cfg, k) for k in range(cfg.chemistry.n_species)]
    if getattr(cfg, "m2", None) is not None:
        out += [schema.a_attach(cfg, r) for r in range(3)] + [schema.a_push(cfg), schema.a_activate(cfg)]
    return sorted(set(int(x) for x in out))


def ablation_map(cfg) -> np.ndarray:
    from crucible6 import schema
    m = np.arange(schema.n_actions(cfg), dtype=np.int32)
    m[construction_actions(cfg)] = schema.A_WAIT
    return m


def episode_fn(cfg, policy, T: int, n_laws: int):
    """jit(policy_params, world_params, world_states, key, action_map, primary) -> per-world / per-agent episode
    totals for B worlds, each from its initial state for T ticks (agents that die stay dead; no reset). Works on v1
    and v2 worlds: the observation is VecEnv's (env.observe of public_params, with cell_solid), the step jaxb's. The
    policy receives only that observation and a `first` flag; the body executes action_map[chosen] (identity, or the
    evaluator's WAIT ablation). Per world: for each law r < n_laws, whether / how often it fired in a cell
    (rx_cell_count) and by an agent's REACT (rx_agent_count); the first tick of the primary reaction's cell firing.
    Per agent: credited intake chemistry (env.signals.intake_energy), ticks alive, successful / tried REACTs."""
    from crucible6 import jaxb, schema                       # jaxb enables x64
    import jax
    import jax.numpy as jnp

    from crucible6.env.observe import observe
    from crucible6.env.public import cell_solid, public_params
    from crucible6.env.signals import intake_energy
    A = cfg.n_agents
    shapes = schema.obs_shapes(cfg)
    react = schema.a_react(cfg)

    def obs_of(p, s):
        return jax.vmap(lambda pp, ss: observe(jnp, cfg, public_params(pp), ss, solid=cell_solid(jnp, cfg, pp, ss)))(p, s)

    def run(policy_params, wp, ws, key, amap, primary):
        B = ws["agent_alive"].shape[0]
        N = B * A
        bi = jnp.arange(B)
        acc0 = {"cred": jnp.zeros((B, A), jnp.int64), "alive": jnp.zeros((B, A), jnp.int32),
                "react_ok": jnp.zeros((B, A), jnp.int32), "react_try": jnp.zeros((B, A), jnp.int32),
                "cell_n": jnp.zeros((B, n_laws), jnp.int32), "agent_n": jnp.zeros((B, n_laws), jnp.int32),
                "first_primary": jnp.full((B,), -1, jnp.int32), "alive0": ws["agent_alive"] > 0}

        def body(c, t):
            state, hidden, key, first, acc = c
            obs = obs_of(wp, state)
            fo = {k: jnp.reshape(v, (N,) + tuple(shapes[k])) for k, v in obs.items()}
            key, k = jax.random.split(key)
            hidden, action, _, _ = policy.policy_step(policy_params, hidden, fo, first, k)
            act = amap[jnp.reshape(action, (B, A)).astype(jnp.int32)]
            s1, ev = jaxb.batch_step(cfg, wp, state, act)
            valid = state["agent_alive"] > 0
            cred = jnp.where(valid, intake_energy(jnp, cfg, state, s1), 0).astype(jnp.int64)
            tried = valid & (act == react)
            okr = tried & (s1["agent_last_action"] == react) & (s1["agent_last_ok"] > 0)
            rc = ev["rx_cell_count"][:, :n_laws].astype(jnp.int32)
            ra = ev["rx_agent_count"][:, :n_laws].astype(jnp.int32)
            pf = ev["rx_cell_count"][bi, primary] > 0
            acc = dict(acc, cred=acc["cred"] + cred, alive=acc["alive"] + valid.astype(jnp.int32),
                       react_ok=acc["react_ok"] + okr.astype(jnp.int32),
                       react_try=acc["react_try"] + tried.astype(jnp.int32),
                       cell_n=acc["cell_n"] + (rc > 0).astype(jnp.int32),
                       agent_n=acc["agent_n"] + (ra > 0).astype(jnp.int32),
                       first_primary=jnp.where((acc["first_primary"] < 0) & pf, t, acc["first_primary"]))
            return (s1, hidden, key, jnp.zeros((N,), bool), acc), None

        c0 = (ws, policy.initial_hidden(N), key, jnp.ones((N,), bool), acc0)
        (_, _, _, _, acc), _ = jax.lax.scan(body, c0, jnp.arange(int(T), dtype=jnp.int32))
        return acc

    return jax.jit(run)


@dataclasses.dataclass
class EvalSet:
    name: str
    ws: object
    records: list
    episodes: int
    ablated: bool = False
    tiled: object = None
    padded: tuple = None
    primary: object = None

    def prepare(self):
        self.tiled = self.ws.tile(self.episodes) if self.episodes > 1 else self.ws
        self.padded = self.tiled.padded()
        self.primary = np.asarray([int(r["detector"]["reaction"]) for r in self.records] * self.episodes, np.int32)
        return self


def opened_nodes(record: dict) -> list:
    """Reaction indices of the opportunity-graph law nodes NOT accessible at the start (family F; [] otherwise)."""
    g = record.get("opportunity_graph")
    if not g:
        return []
    return [int(n["reaction"]) for n in g["nodes"] if n["kind"] == "law" and not n["accessible_at_start"]]


def set_metrics(acc: dict, es: EvalSet, T: int, n_laws: int) -> dict:
    """Per world-episode / agent-episode values -> per world (mean over E episodes; agent values over the agents alive
    at the start) -> overall (mean over worlds). primary = the record's primary manifestation (its detector
    reaction) fired in a cell at least once in the world-episode."""
    W, E = len(es.ws), es.episodes
    alive0 = np.asarray(acc["alive0"], bool)                               # [B, A]
    agent = {"return": np.asarray(acc["cred"], np.float64) / 16.0, "ep_len": np.asarray(acc["alive"], np.float64),
             "react_ok": np.asarray(acc["react_ok"], np.float64),
             "react_tries": np.asarray(acc["react_try"], np.float64)}
    m0 = alive0.reshape(E, W, -1)
    per_world = {}
    for k, v in agent.items():
        v = v.reshape(E, W, -1)
        per_world[k] = np.where(m0.any((0, 2)), (v * m0).sum((0, 2)) / np.maximum(m0.sum((0, 2)), 1), np.nan)
    cell_n = np.asarray(acc["cell_n"]).reshape(E, W, n_laws)
    agent_n = np.asarray(acc["agent_n"]).reshape(E, W, n_laws)
    prim = es.primary.reshape(E, W)
    fired_p = np.take_along_axis(cell_n, prim[..., None], axis=2)[..., 0]        # [E, W] ticks with a primary firing
    per_world["primary"] = (fired_p > 0).mean(0)
    per_world["primary_ticks"] = fired_p.mean(0)
    fp = np.asarray(acc["first_primary"]).reshape(E, W)
    per_world["first_primary_tick"] = np.where((fp >= 0).any(0), np.where(fp >= 0, fp, 0).sum(0) /
                                               np.maximum((fp >= 0).sum(0), 1), np.nan)
    for r in range(n_laws):
        per_world[f"law{r}_cell"] = (cell_n[:, :, r] > 0).mean(0)
        per_world[f"law{r}_agent"] = (agent_n[:, :, r] > 0).mean(0)
    op = [opened_nodes(rec) for rec in es.records]
    if any(op):
        per_world["opened"] = np.asarray([np.mean([sum(int(cell_n[e, w, r] > 0 or agent_n[e, w, r] > 0)
                                                       for r in op[w]) for e in range(E)]) for w in range(W)])
    out = {"set": es.name, "n_worlds": W, "episodes_per_world": E, "agent_episodes": int(alive0.sum()), "ticks": T,
           "ablation": "construction actions -> WAIT" if es.ablated else None,
           "overall": {k: (float(np.nanmean(v)) if np.isfinite(v).any() else None) for k, v in per_world.items()},
           "per_world": [{"world_id": f"{es.name}|{es.ws.aliases[w]}",
                          "mtype": es.records[w].get("family", es.records[w]["mtype"]), "n_episodes": E,
                          "metrics": {k: (None if not np.isfinite(v[w]) else float(v[w])) for k, v in
                                      per_world.items()}} for w in range(W)],
           "evaluation_transitions": int(np.asarray(acc["alive"]).sum()),
           "evaluation_environment_ticks": int(T * len(es.tiled))}
    fam = es.records[0].get("family", es.records[0]["mtype"])          # one type per run: by_mtype = overall
    out["by_mtype"] = {fam: dict(out["overall"], n_worlds=W)}             # (the Phase 2 record layout)
    return out


class Gate7Evaluator:
    """Frozen-checkpoint evaluation (Part III 12) on held-out, novel-mechanism and familiar-layout worlds of ONE
    family, plus the held-out worlds under the WAIT ablation of construction actions. Every call builds a FRESH
    learner from the checkpoint bytes, wraps it in FrozenView and acts through its fused core's policy params only;
    knowledge_state() must be byte-identical afterwards (else EvaluationViolation). Nothing returns to training."""

    def __init__(self, arm: str, family: str, cfg, seed: int, sets: list):
        self.arm, self.family, self.cfg, self.seed = arm, family, cfg, int(seed)
        self.sets = [s.prepare() if s.tiled is None else s for s in sets]
        self.T = int(EVAL_TICKS or cfg.horizon)
        self.n_laws = int(self.sets[0].records[0].get("n_reactions", len(self.sets[0].records[0]["laws"])))
        from crucible6 import schema
        self.amap_id = np.arange(int(schema.n_actions(cfg)), dtype=np.int32)
        self.amap_ab = ablation_map(cfg)
        self.core0, self.fn = None, None

    def protocol(self) -> dict:
        return {"evaluation_mode": "frozen_weights", "weights_frozen": True, "fresh_learner_per_rollout": True,
                "evaluator": "gate7_pilot.Gate7Evaluator", "family": self.family,
                "sets": {s.name: {"set_id": s.ws.provenance["set_id"], "n_worlds": len(s.ws),
                                  "episodes_per_world": s.episodes, "ablated": s.ablated} for s in self.sets},
                "ticks": self.T, "signal": MODE, "primary": "record detector reaction fired in a cell (world-episode)",
                "ablation": {"construction_actions_to_wait": construction_actions(self.cfg)},
                "episode_state_reset": "every evaluation episode (one episode per world copy)"}

    def run_set(self, blob: bytes, es: EvalSet) -> dict:
        import jax.numpy as jnp

        from crucible6.discovery import rollout as RO
        from crucible6.learners.interface import EvaluationViolation, FrozenView
        L = make_learner(self.arm, self.cfg, self.seed)
        L.load_checkpoint(blob)
        before = L.knowledge_state()
        fv = FrozenView(L)
        core = fv.fused_core()
        if core is None:
            raise RuntimeError(f"{self.arm}: no fused core (this pilot has no object-path arm)")
        if self.core0 is None:
            self.core0 = core
            self.fn = episode_fn(self.cfg, core, self.T, self.n_laws)
        elif type(core) is not type(self.core0) or core.hparams() != self.core0.hparams():
            raise RuntimeError("checkpoint core differs from the evaluator's compiled core")
        key = RO.policy_key(f"crucible6/gate7/eval/{self.family}/{es.name}/{self.arm}/s{self.seed}")
        pp, ps = es.padded
        acc = self.fn(core.policy_params(fv.state), pp, ps, key,
                      jnp.asarray(self.amap_ab if es.ablated else self.amap_id), jnp.asarray(es.primary))
        acc = {k: np.asarray(v) for k, v in acc.items()}
        after = L.knowledge_state()
        fv.close()
        if after != before:
            raise EvaluationViolation(f"{self.arm}: knowledge state changed during evaluation of {es.name}")
        return acc

    def __call__(self, checkpoint: bytes) -> dict:
        t0, c0 = time.time(), time.process_time()
        res, per_world, n_tr, n_ticks = {}, [], 0, 0
        for es in self.sets:
            m = set_metrics(self.run_set(checkpoint, es), es, self.T, self.n_laws)
            n_tr += m.pop("evaluation_transitions")
            n_ticks += m.pop("evaluation_environment_ticks")
            per_world += m.pop("per_world")
            res[es.name] = m
        return {"checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
                "eval_set_id": "+".join(f"{s.name}:{s.ws.provenance['set_id']}" for s in self.sets),
                "evaluation_transitions": int(n_tr), "evaluation_environment_ticks": int(n_ticks),
                "n_steps": self.T, "n_episodes": int(self.sets[0].episodes), "frozen": True,
                "knowledge_state_unchanged": True, "evaluation_path": "fused", "kind": "competence",
                "metrics": {"sets": res, "headline": {s: {"return": res[s]["overall"]["return"],
                                                          "primary": res[s]["overall"]["primary"],
                                                          "ep_len": res[s]["overall"]["ep_len"]} for s in res},
                            "capability_d1_d2": {"status": "NOT MEASURED", "note": "no D-F prediction queries"}},
                "per_world": per_world,
                "evaluation_distribution": {"family": self.family, "split": "test-same (heldout, heldout_ablated) / "
                                            "test-novel (novel) / train subset (familiar)",
                                            "n_worlds": sum(len(s.ws) for s in self.sets if not s.ablated),
                                            "sets": {s.name: s.ws.provenance["set_id"] for s in self.sets},
                                            "development": True},
                "evaluator": {"name": "gate7_pilot.Gate7Evaluator", "engine": "gate7_pilot.episode_fn",
                              "ticks": self.T, "episodes_per_world": {s.name: s.episodes for s in self.sets},
                              "signal": MODE, "wall_s": time.time() - t0, "cpu_s_main": time.process_time() - c0}}


def build_evaluator(arm: str, family: str, cfg, seed: int, root=None, sets=EVAL_SETS) -> Gate7Evaluator:
    es = []
    for name in sets:
        base = "heldout" if name == "heldout_ablated" else name
        _, ws, recs = load_pool(family, base, root)
        es.append(EvalSet(name, ws, recs, int(EVAL_EPISODES[name]), ablated=name.endswith("_ablated")))
    return Gate7Evaluator(arm, family, cfg, seed, es)


# ================================================================================================ train
def run_id_of(arm: str, family: str, seed: int) -> str:
    return f"{arm}-{family}-s{int(seed)}"


def run_dir(run_id: str, root=None) -> Path:
    return paths(root)["runs"] / run_id


def cmd_train(a) -> dict:
    bind_root(a.root)
    import jax

    from crucible6.benchmarks.runner import FusedRunner, RunConfig
    from crucible6.benchmarks.step_accounting import LOG_BUDGETS
    from crucible6.env.vecenv import VecEnv
    arm, fam, seed = a.arm, a.family, int(a.seed)
    if fam not in FAMILIES:
        raise SystemExit(f"unknown family {fam!r}")
    run_id = a.run_id or run_id_of(arm, fam, seed)
    d = run_dir(run_id, a.root)
    state_path = d / "state.json"
    resume_state = None
    if a.resume:
        resume_state = json.loads(state_path.read_text())
        if resume_state["status"] in ("completed", "budget_exhausted") and not a.max_transitions:
            log(f"{run_id}: already {resume_state['status']}")
            return resume_state
    elif state_path.exists():
        raise SystemExit(f"{run_id} exists ({state_path}); use --resume or another --run-id")
    budget = int(float(a.max_transitions or (resume_state or {}).get("max_transitions") or DEFAULT_BUDGET[arm]))
    pool, ws, recs = load_pool(fam, "train", a.root)
    cfg = pool.cfg
    L = make_learner(arm, cfg, seed)
    if resume_state:
        ck = resume_state["latest_checkpoint"]
        blob = Path(ck["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError("latest checkpoint bytes differ from the recorded sha256")
        L.load_checkpoint(blob)
        if int(resume_state["max_transitions"]) != budget:          # a pre-declared extension (PROTOCOL 5)
            resume_state = dict(resume_state, extended_from=int(resume_state["max_transitions"]))
    seg = 0 if not resume_state else len(resume_state.get("segments", []))
    if resume_state:
        known = {c.get("path") for c in resume_state["checkpoints"]}
        for f in sorted((d / "checkpoints").glob("ckpt-*.msgpack")):
            if str(f) not in known:
                resume_state.setdefault("deleted_checkpoints", []).append(
                    {"path": str(f), "sha256": sha256_file(f), "deleted_utc": utc(), "reason": "orphan of a failed "
                     "segment (no evaluation; superseded on resume)"})
                f.unlink()
    world_dist = {"family": fam, "split": "train", "n_worlds": len(ws), "pool_sha256": ws.content_sha256(),
                  "seeds": f"gen.disc.dev_seeds('{fam}', {len(ws)}, 'train', start={BLOCK_START}) (development, "
                           "public)", "order": "shuffle", "world_slots": N_SLOTS, "agents_per_world": cfg.n_agents,
                  "signal": MODE, "horizon": cfg.horizon, "profile_n_actions": None}
    from crucible6 import schema
    world_dist["profile_n_actions"] = int(schema.n_actions(cfg))
    lv = learner_version(arm, L)
    rc = RunConfig(run_id=run_id, out_dir=d, max_transitions=budget, budgets=LOG_BUDGETS, chunk=1,
                   rollout_steps=None if arm in ("wm_dreamer", "ppo_icm") else PPO_T,
                   wall_limit_s=None, keep_checkpoints=True,
                   # the world id travels into the learner's checkpoint meta (its experience ledger): content hash
                   # only, never the family name (isolation; tests/test_gate7_pilot.py)
                   world_id=f"gate7/train/{ws.content_sha256()[:12]}", world_distribution=world_dist,
                   signal_mode=MODE, horizon=cfg.horizon, development=True, experiment_id=EXPERIMENT_ID,
                   env_key=1000 + seed + 7919 * seg, rollout_key=2000 + seed + 7919 * seg, progress_every_s=120.0,
                   extra={"arm": arm, "family": fam, "protocol": PROTOCOL, "learner_version": lv, "segment": seg,
                          "extended_from": (resume_state or {}).get("extended_from"),
                          "env": {k: os.environ.get(k) for k in ("MKL_DYNAMIC", "OMP_NUM_THREADS", "XLA_FLAGS",
                                                                 "CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS")},
                          "affinity": sorted(os.sched_getaffinity(0))})
    rc.condition = arm
    ev = build_evaluator(arm, fam, cfg, seed, a.root)
    fe = VecEnv(cfg, "jax", n_worlds=N_SLOTS, mode=MODE, pool=pool, horizon=cfg.horizon, order="shuffle").functional()
    H = P2.make_harness_class(FusedRunner)(L, fe, rc, evaluator=ev)
    world_dist["world_id"] = rc.world_id
    v2 = {"world_distribution": world_dist, "registry_entry": None, "learner_version": lv,
          "run_group": f"{arm}-{fam}"}
    H.p2_setup(arm=arm, seed=seed, state_path=state_path, v2=v2, resume_state=resume_state, keep=KEEP_TARGETS,
               soft_wall_s=a.soft_wall_s, resume_cmd=resume_command(arm, fam, seed, run_id, budget))
    log(f"{run_id}: start (budget {budget:,}, resume={bool(resume_state)}, devices {jax.devices()}, "
        f"affinity {sorted(os.sched_getaffinity(0))})")
    res = H.run()
    log(f"{run_id}: {res['termination_reason']} at {res['experience']['run']['agent_environment_transitions']:,} "
        f"transitions, {res['compute']['wall_clock_seconds']:.0f}s wall, {res['compute']['cpu_seconds']:.0f} CPU-s")
    return res


LANE = "28-29,84-85"


def resume_command(arm, fam, seed, run_id, budget) -> str:
    return (f"cd {C6} && taskset -c {LANE} env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=src "
            f"OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE XLA_FLAGS='--xla_cpu_multi_thread_eigen=false "
            f"intra_op_parallelism_threads=2' {shlex.quote(sys.executable)} experiments/discovery/gate7/gate7_pilot.py "
            f"train --arm {arm} --family {fam} --seed {seed} --run-id {run_id} --max-transitions {budget} --resume")


# ================================================================================================ controls (sitter)
def cmd_controls(a) -> dict:
    """Sitter control on the held-out set (evaluator-side reference policy, gen.disc.idle.idle_checks on the
    reference simulator: one agent walks to a reactant / catalyst cell of a hidden law and WAITs on it or facing it,
    the other WAITs; up to 6 cells x 2 slots x 2 modes). Per world: primary fired in ANY reached case (the D4
    admission statistic; 0 by admission), the MEAN over reached cases (a per-episode rate) and per law."""
    bind_root(a.root)
    from crucible6.gen.disc import idle
    P = paths(a.root)
    fams = tuple(a.families.split(",")) if getattr(a, "families", None) else FAMILIES
    out = {}
    for fam in fams:
        dst = P["controls"] / f"sitter-{fam}.json"
        if dst.exists():
            out[fam] = json.loads(dst.read_text())
            continue
        t0, c0 = time.time(), time.process_time()
        rows = {}
        for name in SITTER_SETS:
            _, ws, recs = load_pool(fam, name, a.root)
            pw = []
            for w in range(len(ws)):
                world = idle._W(ws.cfg, ws.params[w], ws.states[w], recs[w])
                r = idle.idle_checks(world)
                reached = [c for c in r["sitter"]["per_case"] if c["reached"]]
                R = len(r["wait_only"]["fired"])
                pw.append({"world_id": f"{name}|{ws.aliases[w]}", "mtype": mtype_of(fam),
                           "metrics": {"primary": float(np.mean([c["primary"] for c in reached])) if reached else None,
                                       "primary_any_case": float(r["sitter"]["primary_any"]),
                                       "wait_only_primary": float(r["wait_only"]["primary"]),
                                       "cases_reached": len(reached), "cases": r["sitter"]["cases"],
                                       **{f"law{j}_cell": float(np.mean([c["fired"][j] for c in reached]))
                                          if reached else None for j in range(R)},
                                       **{f"law{j}_cell_any_case": float(r["sitter"]["law_fired_any"][j])
                                          for j in range(R)}}})
            rows[name] = pw
        res = {"schema": "crucible6/gate7-sitter/v1", "experiment_id": EXPERIMENT_ID, "family": fam,
               "development": True, "policy": "gen.disc.idle sitter (privileged walk; evaluator-side reference)",
               "sets": rows, "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0, "utc": utc(),
               "source_commit": P2._git_head()}
        private_dir(P["controls"])
        atomic_json(dst, res)
        log(f"sitter {fam}: {time.time() - t0:.0f}s")
        out[fam] = res
    return out


# ================================================================================================ power
def _sim_matrix(rng, S, W, E, p_world, seed_mult):
    p = np.clip(p_world[None, :] * seed_mult[:, None], 0.0, 1.0)
    return rng.binomial(E, p) / E


def power_table(n_sims: int = 200, margins=(0.0, SCREEN_MARGIN), W: int = 32, E: int = 4, S: int = 3,
                deltas=(0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3), q0s=(0.0, 0.025)) -> dict:
    """Detection probability of 'CI95 lower bound of (learner - random) > margin' on held-out primary rates, with the
    pilot's estimator (P2.boot_diff: hierarchical bootstrap, worlds shared, seeds per arm, 2,000 resamples).
    Scenarios: 'homogeneous' (every world and seed at q0 + delta) and 'heterogeneous' (world rates Beta with mean
    q0 + delta and concentration 2; seed multipliers 0.5 / 1.0 / 1.5). Random: every world at q0."""
    rng = np.random.default_rng(20261209)
    out = {"design": {"W": W, "E": E, "S": S, "n_sims": n_sims, "estimator": "phase2 boot_diff (2,000 resamples)"},
           "rows": []}
    for q0 in q0s:
        for scen in ("homogeneous", "heterogeneous"):
            for delta in deltas:
                hits = {m: 0 for m in margins}
                for i in range(n_sims):
                    mu = q0 + delta
                    if scen == "homogeneous":
                        pw, sm = np.full(W, mu), np.ones(S)
                    else:
                        c = 2.0
                        pw = rng.beta(max(mu * c, 1e-3), max((1 - mu) * c, 1e-3), W)
                        sm = np.asarray([0.5, 1.0, 1.5])[rng.permutation(3)][:S]
                    x = _sim_matrix(rng, S, W, E, pw, sm)
                    xr = _sim_matrix(rng, S, W, E, np.full(W, q0), np.ones(S))
                    d = P2.boot_diff(x, xr, f"gate7/power/{q0}/{scen}/{delta}/{i}")
                    for m in margins:
                        hits[m] += d["ci95"][0] > m
                out["rows"].append({"q0": q0, "scenario": scen, "delta": delta,
                                    "p_detect": {str(m): hits[m] / n_sims for m in margins}})
    mde = {}
    for q0 in q0s:
        for scen in ("homogeneous", "heterogeneous"):
            for m in margins:
                ok = [r["delta"] for r in out["rows"] if r["q0"] == q0 and r["scenario"] == scen
                      and r["p_detect"][str(m)] >= 0.8]
                mde[f"q0={q0}/{scen}/margin={m}"] = min(ok) if ok else f"> {max(deltas)}"
    out["mde_power_0.8"] = mde
    return out


def cmd_power(a) -> dict:
    t0 = time.time()
    res = power_table(n_sims=a.n_sims)
    res.update(generated_utc=utc(), source_commit=P2._git_head(), wall_s=time.time() - t0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_json(RESULTS / "power.json", res)
    log(json.dumps(res["mde_power_0.8"]))
    return res


# ================================================================================================ summarize
def load_runs(root=None) -> dict:
    """{family: {arm: {seed: {...}}}} from every protocol run directory (<arm>-<family>-s<seed>)."""
    P = paths(root)
    out = {}
    for d in sorted(P["runs"].iterdir()) if P["runs"].exists() else []:
        sp = d / "state.json"
        if not sp.exists() or not (d / "run_record.jsonl").exists():
            continue
        st = json.loads(sp.read_text())
        run, start, evs, end = P2.read_evaluations(d / "run_record.jsonl")
        fam = ((start or {}).get("world_distribution") or {}).get("family")
        if fam not in FAMILIES or st["run_id"] != run_id_of(st["arm"], fam, st["seed"]):
            continue
        out.setdefault(fam, {}).setdefault(st["arm"], {})[int(st["seed"])] = {
            "state": st, "start": start, "evs": evs, "end": end, "record": d / "run_record.jsonl",
            "chain_ok": not run.chain_errors and not run.invalid_lines}
    return out


def _mat(evs: dict, set_name: str, met: str) -> np.ndarray:
    return P2.per_world_matrix(evs, set_name, met, None, 0)


def compare_row(fa: dict, arm: str, tgt, set_name: str, met: str, sitter: dict | None = None) -> dict | None:
    """One arm of one family at one checkpoint target: mean [CI95 over seeds x worlds]; the differences to random,
    WAIT-only and the sitter on the same worlds (hierarchical bootstrap, worlds shared) and to the same seeds'
    initial checkpoint (paired by seed and world)."""
    evs = P2.evs_at(fa[arm], tgt)
    if not evs:
        return None
    x = _mat(evs, set_name, met)
    if x.size == 0:
        return None
    label = f"gate7/{arm}@{tgt}/{set_name}/{met}"
    row = {"n_seeds": len(evs), "n_worlds": int(x.shape[1]), "mean": float(np.nanmean(x)),
           "per_seed": [float(np.nanmean(v)) for v in x], "at": {str(s): evs[s][0]["at_agent_environment_transitions"]
                                                                for s in evs}}
    if len(evs) >= 2:
        b, _ = P2.boot({"x": x}, label)
        row["ci95"] = b["x"]["ci95"]
    comps = {}
    for c in ("random", "wait"):
        if c != arm and c in fa:
            ce = P2.evs_at(fa[c], 0)
            if ce:
                comps[c] = _mat(ce, set_name, met)
    sw = (sitter or {}).get(set_name)
    if sw and (met == "primary" or met.endswith("_cell")) and met in sw[0]["metrics"]:
        comps["sitter"] = np.asarray([[np.nan if w["metrics"].get(met) is None else w["metrics"][met]
                                       for w in sw]], np.float64)
    for c, xc in comps.items():
        if xc.shape[1] == x.shape[1]:
            r = P2.boot_diff(x, xc, f"{label}/v{c}")
            r[f"{c}_mean"] = float(np.nanmean(xc))
            row[f"vs_{c}"] = r
    if met == "primary" and "vs_random" in row:
        row["screen_pass"] = bool(len(evs) >= 2 and row["vs_random"]["ci95"][0] > SCREEN_MARGIN)
    init = P2.evs_at(fa[arm], 0)
    if tgt != 0 and set(init) >= set(evs):
        x0 = _mat({s: init[s] for s in evs}, set_name, met)
        dlt = x - x0
        row["vs_init_paired"] = {"delta": float(np.nanmean(dlt)), "per_seed": [float(np.nanmean(v)) for v in dlt]}
        if len(evs) >= 2:
            b, _ = P2.boot({"d": dlt}, f"{label}/vi")
            row["vs_init_paired"]["ci95"] = b["d"]["ci95"]
    return row


def gap_row(fa, arm, tgt, set_a, set_b, met, n: int = 2000) -> dict | None:
    evs = P2.evs_at(fa[arm], tgt)
    if not evs:
        return None
    xa, xb = _mat(evs, set_a, met), _mat(evs, set_b, met)
    if xa.size == 0 or xb.size == 0:
        return None
    da, db = np.nanmean(xa, axis=1), np.nanmean(xb, axis=1)
    out = {"delta": float(np.mean(da - db)), "per_seed": [float(v) for v in da - db], "a": set_a, "b": set_b}
    if len(evs) >= 2:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"gate7/gap/{arm}/{tgt}/{set_a}/{set_b}/{met}"
                                                                   .encode()).digest()[:8], "little"))
        S, Wa, Wb = xa.shape[0], xa.shape[1], xb.shape[1]
        xa_f = np.where(np.isnan(xa), np.nanmean(xa), xa)
        xb_f = np.where(np.isnan(xb), np.nanmean(xb), xb)
        reps = np.empty(n)
        for i in range(n):
            si = rng.integers(0, S, S)
            reps[i] = xa_f[np.ix_(si, rng.integers(0, Wa, Wa))].mean() - xb_f[np.ix_(si, rng.integers(0, Wb, Wb))].mean()
        out["ci95"] = [float(v) for v in np.percentile(reps, [2.5, 97.5])]
    return out


def paired_row(fa, arm, tgt, set_a, set_b, met) -> dict | None:
    """mean(set_a - set_b) paired by seed and world (the same worlds in both sets, e.g. start cells moved)."""
    evs = P2.evs_at(fa[arm], tgt)
    if not evs:
        return None
    xa, xb = _mat(evs, set_a, met), _mat(evs, set_b, met)
    if xa.size == 0 or xa.shape != xb.shape:
        return None
    dlt = xa - xb
    out = {"delta": float(np.nanmean(dlt)), "per_seed": [float(np.nanmean(v)) for v in dlt], "a": set_a, "b": set_b}
    if len(evs) >= 2:
        b, _ = P2.boot({"d": dlt}, f"gate7/{arm}@{tgt}/paired/{set_a}-{set_b}/{met}")
        out["ci95"] = b["d"]["ci95"]
    return out


def ablation_row(fa, arm, tgt) -> dict | None:
    """Held-out primary rate with and without the WAIT ablation of construction actions (paired by seed and world):
    the drop, and the ablated rate minus random's unablated rate (PROTOCOL 6: an outcome above the controls must
    survive no ablation to be the arm's own doing)."""
    evs = P2.evs_at(fa[arm], tgt)
    if not evs:
        return None
    x, xa = _mat(evs, "heldout", "primary"), _mat(evs, "heldout_ablated", "primary")
    if x.size == 0 or xa.size == 0:
        return None
    dlt = x - xa
    row = {"unablated": float(np.nanmean(x)), "ablated": float(np.nanmean(xa)), "drop": float(np.nanmean(dlt)),
           "drop_per_seed": [float(np.nanmean(v)) for v in dlt]}
    if len(evs) >= 2:
        b, _ = P2.boot({"d": dlt}, f"gate7/{arm}@{tgt}/ablation/drop")
        row["drop_ci95"] = b["d"]["ci95"]
        if "random" in fa and arm != "random":
            xr = _mat(P2.evs_at(fa["random"], 0), "heldout", "primary")
            row["ablated_vs_random"] = P2.boot_diff(xa, xr, f"gate7/{arm}@{tgt}/ablation/vr")
    return row


def final_target(fa, arm) -> int | None:
    """The largest checkpoint target reached by every seed of the arm, or by at least 2 seeds when some seed is
    censored (the rows then use the seeds that reached it; n_seeds is in every row)."""
    need = min(2, len(fa[arm]))
    tg = [t for t in TARGETS if len(P2.evs_at(fa[arm], t)) >= need]
    return max(tg) if tg else None


def metric_names(fa) -> list:
    any_arm = next(iter(fa.values()))
    ev = next(iter(any_arm.values()))["evs"][0]
    keys = list(ev["metrics"]["sets"]["heldout"]["overall"])
    return keys


def cmd_summarize(a) -> dict:
    bind_root(a.root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.root)
    P = paths(a.root)
    out = {"schema": "crucible6/gate7-summary/v1", "experiment_id": EXPERIMENT_ID, "development": True,
           "descriptive": True, "generated_utc": utc(), "protocol": PROTOCOL, "source_commit": P2._git_head(),
           "families": {}, "runs": {}}
    for fam in FAMILIES:
        fa = runs.get(fam)
        if not fa:
            continue
        sp = P["controls"] / f"sitter-{fam}.json"
        sitter = json.loads(sp.read_text())["sets"] if sp.exists() else None
        mets = metric_names(fa)
        F = {"arms": {}, "sitter": None}
        if sitter:
            F["sitter"] = {s: {k: (float(np.nanmean([w["metrics"][k] for w in v if w["metrics"].get(k) is not None]))
                                   if any(w["metrics"].get(k) is not None for w in v) else None)
                               for k in v[0]["metrics"]} for s, v in sitter.items()}
        for arm, seeds in sorted(fa.items()):
            A_ = {"seeds": sorted(seeds), "curve": {}, "final": None}
            ft = final_target(fa, arm)
            A_["final"] = ft
            for tgt in TARGETS:
                if not P2.evs_at(seeds, tgt):
                    continue
                row = {}
                full = tgt in (0, COMMON_TARGET, ft)          # every metric; other targets: the core curve only
                for set_name in (EVAL_SETS if full else ("heldout", "familiar")):
                    for met in (mets if set_name == "heldout" and full else [m for m in mets if m in CORE_METRICS]):
                        if met in DESCRIBE_ONLY:
                            continue
                        r = compare_row(fa, arm, tgt, set_name, met, sitter)
                        if r is not None:
                            row[f"{set_name}/{met}"] = r
                row["ablation"] = ablation_row(fa, arm, tgt)
                A_["curve"][str(tgt)] = row
                if not full:
                    continue
                row["gap_heldout_minus_familiar/return"] = gap_row(fa, arm, tgt, "heldout", "familiar", "return")
                row["gap_heldout_minus_familiar/primary"] = gap_row(fa, arm, tgt, "heldout", "familiar", "primary")
                row["gap_novel_minus_heldout/return"] = gap_row(fa, arm, tgt, "novel", "heldout", "return")
                row["gap_novel_minus_heldout/primary"] = gap_row(fa, arm, tgt, "novel", "heldout", "primary")
                row["moved_minus_familiar/return"] = paired_row(fa, arm, tgt, "familiar_moved", "familiar", "return")
                row["moved_minus_familiar/primary"] = paired_row(fa, arm, tgt, "familiar_moved", "familiar",
                                                                 "primary")
            # criteria (PROTOCOL 8)
            if ft is not None and ft != 0:
                r = A_["curve"][str(ft)]["heldout/return"]
                vi = r.get("vs_init_paired") or {}
                A_["learns_at_all"] = {"target": ft, "delta": vi.get("delta"), "ci95": vi.get("ci95"),
                                       "per_seed": vi.get("per_seed"),
                                       "pass": bool(vi.get("ci95") and vi["ci95"][0] > 0 and
                                                    all(v > 0 for v in vi["per_seed"]))}
                passes = []
                for tgt in TARGETS[1:]:
                    rr = (A_["curve"].get(str(tgt)) or {}).get("heldout/return")
                    v = (rr or {}).get("vs_init_paired") or {}
                    if v.get("ci95") and v["ci95"][0] > 0 and all(x > 0 for x in v["per_seed"]):
                        passes.append(tgt)
                A_["learns_at_all"]["passing_targets"] = passes
                fr = A_["curve"][str(ft)]["heldout/primary"]
                A_["upper_bounds_final"] = {
                    "primary_minus_random_ci95_hi": (fr.get("vs_random") or {}).get("ci95", [None, None])[1],
                    "return_minus_random_ci95_hi": (A_["curve"][str(ft)]["heldout/return"].get("vs_random") or {})
                    .get("ci95", [None, None])[1]}
            A_["screen"] = [(tgt, bool((A_["curve"][str(tgt)].get("heldout/primary") or {}).get("screen_pass")))
                            for tgt in TARGETS if str(tgt) in A_["curve"]]
            F["arms"][arm] = A_
            for s, r in seeds.items():
                e = r["end"] or {}
                out["runs"][run_id_of(arm, fam, s)] = {
                    "status": r["state"]["status"], "chain_ok": r["chain_ok"],
                    "transitions": r["state"]["agent_environment_transitions"],
                    "experience": (e.get("experience") or {}).get("run"), "compute": e.get("compute"),
                    "source_commits": sorted({g.get("source_commit") for g in r["state"].get("segments", [])}),
                    "dirty": any(g.get("worktree_dirty") for g in r["state"].get("segments", [])),
                    "segments": len(r["state"].get("segments", [])),
                    "n_evaluations": len(r["evs"]),
                    "evaluation_transitions": sum(ev["evaluation_transitions"] for ev in r["evs"]),
                    "all_frozen_unchanged": all(ev["frozen"] and ev["knowledge_state_unchanged"] for ev in r["evs"])}
        out["families"][fam] = F
    atomic_json(RESULTS / "summary.json", out)
    (RESULTS / "tables.md").write_text(render_tables(out))
    log(f"summary: {len(out['runs'])} runs, {len(out['families'])} families")
    return out


def _f(v, d=3):
    return "-" if v is None else (f"{v:.{d}f}" if abs(v) >= 10 ** -d or v == 0 else f"{v:.1e}")


def _ci(r, key="ci95", d=3):
    if not r or not r.get(key):
        return ""
    return f" [{_f(r[key][0], d)}, {_f(r[key][1], d)}]"


def render_tables(out: dict) -> str:
    L = ["# Gate 7 development pilot: tables (generated by gate7_pilot.py summarize; DEVELOPMENT, DESCRIPTIVE)", "",
         f"Generated {out['generated_utc']} at {out['source_commit'][:12]}. Mean [CI95 over seeds x worlds]. "
         "primary = the type's primary manifestation in a world-episode; return = intake return per agent-episode.",
         ""]
    for fam, F in out["families"].items():
        L += [f"## {fam}", "", "| arm @ final | heldout primary | vs random | vs init | heldout return | vs random | "
              "vs init (seeds) | learns at all | familiar return | novel return | ablated primary |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, A_ in F["arms"].items():
            ft = A_["final"]
            if ft is None:
                continue
            c = A_["curve"][str(ft)]
            p, r = c.get("heldout/primary") or {}, c.get("heldout/return") or {}
            fr, nr = c.get("familiar/return") or {}, c.get("novel/return") or {}
            ab = c.get("ablation") or {}
            vi = r.get("vs_init_paired") or {}
            la = (A_.get("learns_at_all") or {}).get("pass")
            L.append(f"| {arm} @{ft:,} | {_f(p.get('mean'))}{_ci(p)} | {_f((p.get('vs_random') or {}).get('delta'))}"
                     f"{_ci(p.get('vs_random'))} | {_f((p.get('vs_init_paired') or {}).get('delta'))}"
                     f"{_ci(p.get('vs_init_paired'))} | {_f(r.get('mean'))}{_ci(r)} | "
                     f"{_f((r.get('vs_random') or {}).get('delta'))}{_ci(r.get('vs_random'))} | "
                     f"{_f(vi.get('delta'))}{_ci(vi)} ({', '.join(_f(v) for v in vi.get('per_seed', []))}) | "
                     f"{'-' if la is None else ('PASS' if la else 'no')} | {_f(fr.get('mean'))} | {_f(nr.get('mean'))}"
                     f" | {_f(ab.get('ablated'))} |")
        if F.get("sitter"):
            s = F["sitter"].get("heldout", {})
            L.append(f"| sitter (evaluator-side) | {_f(s.get('primary'))} (any case: {_f(s.get('primary_any_case'))})"
                     f" | | | | | | | | | |")
        L.append("")
    return "\n".join(L)


# ================================================================================================ status / main
def cmd_status(a) -> dict:
    P = paths(a.root)
    out = {}
    for d in sorted(P["runs"].iterdir()) if P["runs"].exists() else []:
        sp = d / "state.json"
        if sp.exists():
            st = json.loads(sp.read_text())
            out[d.name] = {k: st.get(k) for k in ("status", "agent_environment_transitions", "max_transitions",
                                                   "updated_utc", "pid")}
    print(json.dumps(out, indent=1))
    return out


def _sigterm(*_):
    raise SystemExit("SIGTERM")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--families", default=None)
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("power")
    p.add_argument("--n-sims", type=int, default=200)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--family", required=True, choices=FAMILIES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--max-transitions", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--soft-wall-s", type=float, default=None)
    p = sub.add_parser("controls")
    p.add_argument("--families", default=None)
    sub.add_parser("summarize")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    bind_root(a.root)
    signal.signal(signal.SIGTERM, _sigterm)
    return {"pools": cmd_pools, "power": cmd_power, "train": cmd_train, "controls": cmd_controls,
            "summarize": cmd_summarize, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
