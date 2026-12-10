#!/usr/bin/env python
"""Phase 3 driver (WS-P3B build; PHASE3_PREREG_DRAFT revision 2, build items 9c, 9d, 9f, 9j, 9k). DRAFT — NOT
REGISTERED: only smoke runs (`--smoke`, experiment id c6-phase3-smoke, smoke seeds and a stand-in sealed root under
the smoke directory) have been run with it.

    phase3_driver.py [--smoke] [--root DIR] [--sealed-root DIR] COMMAND ...
      pools [--dev]                                  # familiar + start-moved sets (and, --dev, development blocks)
      train --arm A --seed S --role primary|confirm [--resume] [--soft-wall-s X]   # no in-process evaluation
      sums --role primary|confirm --out FILE         # the checkpoint manifest committed before a mint
      evaluate --arm A --role R                      # familiar + start-moved, post hoc, learner process (O2)
      score --arm A --role R [--types ...]           # D3 (DISC_D3 v3) at the claim checkpoints, learner process (O2)
      contrast                                       # primary contrast, floor, verdicts, tau (contrast.py)
      compute-view                                   # CPU-h, wall, FLOPs per kept checkpoint (draft 1.6 item 5)
      confirm-plan                                   # (arm, type) pairs whose first VERIFIED claim needs confirming
      mark-incomplete --run ID --reason TEXT         # LEAD ONLY (D6-111): declare a run INCOMPLETE (append-only)
      status

Model: the Phase 2 pilot driver (experiments/discovery/phase2/phase2_pilot.py), with the Phase 3 changes:
* training evaluates nothing in-process (evaluator=None); it keeps the declared checkpoint grid (protocol.KEEP_*),
  records the learner's initial checkpoint sha256 before the harness touches it (CAM's initial checkpoint is
  regenerated from the seed at scoring and must hash to it), and is resumable after a pause or a crash (Phase 2
  section 11 machinery: experience and accounting continue from the latest checkpoint, the lost segment's compute
  stays counted, fresh episodes);
* the launcher refuses (guards.py, O1) before starting or resuming: a primary run once the eval mint receipt
  exists, a confirmation run once the confirm receipt exists, salt-like variables, a seed outside its role, a
  confirmation run that no discovery triggered (confirm-plan) or beyond its planned checkpoint;
* evaluation and D3 scoring are post hoc from kept checkpoints, with learner code in a separate learner process
  (discovery.o2), the D3 frozen-control table keyed '<arm>@init' and reused across claim checkpoints within one
  verifier per (arm, type, block), with a table ledger checked bit for bit on recomputation (draft 1.4.1);
* scoring writes a manifest (argv, registry path, code state, sealed-set facts, versions, CPU) with SHA256SUMS last,
  and guards XLA's map count between units (C6-TEST-2).
The training entry point imports neither the evaluator (evalx), the discovery package nor the sealing module
(tests/test_phase3_driver.py checks it statically).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import guards as G  # noqa: E402
import protocol as PR  # noqa: E402

# smoke settings (draft 6.5): development seeds, tiny sets, a short grid; never the registered constants
SMOKE = {"grid": (1_000, 3_000), "n_slots": 4, "train_worlds_per_type": 2, "familiar_per_type": 2, "w_block": 4,
         "types": ("intake", "thermal"), "budget": 3_000, "cam_resume_every": None}   # a test sets it (500)


class Ctx:
    """Run-time settings: registered (default) or smoke."""

    def __init__(self, smoke: bool, root=None, sealed_root=None):
        self.smoke = bool(smoke)
        self.experiment_id = PR.SMOKE_EXPERIMENT_ID if smoke else PR.EXPERIMENT_ID
        self.root = Path(root or (Path(PR.SMOKE_ROOT) / "run" if smoke else PR.RUNS_ROOT))
        self.sealed_root = Path(sealed_root or (self.root / "sealed-standin" if smoke else PR.SEALED_ROOT))
        G.check_root(self.sealed_root, smoke)      # registered: the real root only; smoke: never it (WS-REV)
        self.grid = SMOKE["grid"] if smoke else PR.CLAIM_GRID
        self.n_slots = SMOKE["n_slots"] if smoke else PR.N_SLOTS
        self.types = SMOKE["types"] if smoke else PR.TYPES
        self.w_block = SMOKE["w_block"] if smoke else PR.W_BLOCK
        self.familiar_per_type = SMOKE["familiar_per_type"] if smoke else PR.FAMILIAR_PER_TYPE

    def budget(self, arm: str) -> int:
        b = PR.BUDGET[arm]
        return min(b, SMOKE["budget"]) if self.smoke else b

    def keep(self, arm: str) -> tuple:
        if arm == "cam":
            return tuple(self.grid)
        return tuple(sorted({0, *(t for t in PR.LOG_TARGETS if t <= self.budget(arm)), *self.grid}))

    def resume_marks(self, arm: str, budget: int) -> tuple:
        """CAM's extra resume-state checkpoints (protocol.CAM_RESUME_EVERY; D6-111 item 8): every multiple of the
        interval below the budget that is not a log target or a claim checkpoint. Not kept: each is pruned when the
        next checkpoint is written, so the disk peak is unchanged (one resume state per run)."""
        every = SMOKE["cam_resume_every"] if self.smoke else PR.CAM_RESUME_EVERY
        if arm != "cam" or not every:
            return ()
        taken = set(PR.LOG_TARGETS) | set(self.grid)
        return tuple(m for m in range(int(every), int(budget), int(every)) if m not in taken)

    def paths(self) -> dict:
        r = self.root
        return {"root": r, "pools": r / "pools", "evaluator": r / "evaluator", "runs": r / "runs",
                "scores": r / "evaluator" / "scores", "evals": r / "evaluator" / "evals",
                "tables": r / "evaluator" / "tables", "plans": r / "plans", "registry": r / "evaluator" / "registry"}


# ================================================================================================ utilities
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
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def atomic_json(path: Path, obj, mode: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jd))
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def make_learner(arm: str, cfg, seed: int):
    """A fresh, initialised learner of an arm: the same constructor the learner process uses (learners.arm_factory)."""
    from crucible6.learners import arm_factory as AF
    return AF.make(arm_spec(arm), cfg, seed)


def arm_spec(arm: str) -> dict:
    return PR.ARM_SPECS.get(arm) or PR.OPTIONAL_ARMS[arm]


def learner_version(arm: str, L=None) -> dict:
    from crucible6.learners import arm_factory as AF
    d = AF.describe(arm_spec(arm))
    if arm == "cam":
        from crucible6.learners import cam_adapter as CA
        d.update(label=PR.CAM_LABEL, adapter_version=getattr(L, "adapter_version", None) if L is not None else "6.0",
                 implementation=getattr(L, "impl", None) if L is not None else "fast",
                 threads=(getattr(L, "cfg", {}) or {}).get("threads") if L is not None else 2,
                 module_sha256=sha256_file(CA.__file__))
    return d


# ================================================================================================ pools
def set_content_sha256(cfg, params, states) -> str:
    """discovery.worlds.WorldSet.content_sha256, computed without the evaluator's package (the training entry point
    imports no discovery module; tests/test_phase3_build.py checks the two agree)."""
    h = hashlib.sha256()
    h.update(cfg.to_json().encode())
    for p, s in zip(params, states):
        for d in (p, s):
            for k in sorted(d):
                x = np.ascontiguousarray(np.asarray(d[k]))
                h.update(k.encode())
                h.update(str(x.dtype).encode())
                h.update(str(x.shape).encode())
                h.update(x.tobytes())
    return h.hexdigest()


def load_train_pool(ctx: Ctx):
    """(WorldPool, content sha256, manifest) of the training pool; refuses a pool whose content differs from its
    manifest. Learner side: the configuration comes from the manifest (no generator or evaluator import)."""
    from crucible6.config import WorldConfig
    from crucible6.env.pool import WorldPool
    P = ctx.paths()
    man = json.loads((P["pools"] / "manifest.json").read_text())
    m = man["pools"]["train"]
    cfg = WorldConfig.from_json(m["cfg_json"])
    pool = WorldPool._load(cfg, P["pools"], "train")
    if pool is None:
        raise FileNotFoundError("training pool not built")
    sha = set_content_sha256(cfg, pool.params, pool.states)
    if sha != m["content_sha256"]:
        raise RuntimeError("training pool content differs from its manifest")
    return pool, sha, man


def load_train_set(ctx: Ctx):
    """(WorldPool, WorldSet, manifest): the training pool as an evaluator-side WorldSet."""
    pool, _, man = load_train_pool(ctx)
    return pool, ws_of(pool, "train", PR.TRAIN_FAMILY, "train"), man


def train_config_json(ctx: Ctx) -> str:
    """The world configuration the learners were trained with (the training pool manifest's cfg_json)."""
    return json.loads((ctx.paths()["pools"] / "manifest.json").read_text())["pools"]["train"]["cfg_json"]


def learner_process(ctx: Ctx, cfg, arm: str):
    """A LearnerProcess for `arm`, refused unless the configuration it is sent equals the training pool's (WS-REV:
    the configuration carries no type today only because the A2 configurations serialise identically)."""
    from crucible6.discovery import o2
    return o2.LearnerProcess(cfg, arm_spec(arm), expected_config_json=train_config_json(ctx))


def load_train_records(ctx: Ctx) -> list:
    P = ctx.paths()
    man = json.loads((P["pools"] / "manifest.json").read_text())
    rp = P["evaluator"] / "records-train.json"
    if sha256_file(rp) != man["pools"]["train"]["records_sha256"]:
        raise RuntimeError("training-pool records differ from the manifest")
    return json.loads(rp.read_text())


def ws_of(pool, name: str, family: str, split: str):
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "phase3 set", "pool": name, "family": family, "split": split})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def familiar_indices(records: list, per_type: int, ws) -> list:
    """The first `per_type` training-pool worlds of each type, in pool order, whose agents can all be start-moved
    (start_moved.movable; lead, D6-114): the familiar and start-moved sets stay the same worlds, and the rule depends
    on the layout only, never on any learner."""
    return _familiar(records, per_type, ws)[0]


def _familiar(records: list, per_type: int, ws) -> tuple:
    """(familiar indices, unmovable indices skipped inside the per-type windows). Refuses a pool whose world set and
    records disagree in length, or a type left short of `per_type` because unmovable worlds were skipped (a pool with
    fewer worlds of a type, as the smoke pools, keeps them all)."""
    from crucible6.discovery.start_moved import movable
    if len(ws) != len(records):
        raise G.RefusedError(f"familiar set: {len(ws)} worlds but {len(records)} records")
    got, skipped = {t: [] for t in PR.TYPES}, []
    for i, r in enumerate(records):
        if len(got[r["mtype"]]) < per_type:
            if not movable(ws.cfg, ws.params[i], ws.states[i]):
                skipped.append(i)
                continue
            got[r["mtype"]].append(i)
    have = collections.Counter(r["mtype"] for r in records)
    short = {t: len(v) for t, v in got.items() if len(v) < min(per_type, have[t])}
    if short:
        raise G.RefusedError(f"familiar set: fewer than {per_type} movable worlds for {short}")
    return sorted(sum(got.values(), [])), skipped


def build_dev_train_pool(ctx: Ctx) -> dict:
    """Smoke only: a tiny A2-mixed training pool from the development block (no salt)."""
    from crucible6.env.pool import generator_source_hash
    from crucible6.gen import disc
    P = ctx.paths()
    n = SMOKE["train_worlds_per_type"] * len(PR.TYPES)
    pool, recs = disc.build_pool(PR.TRAIN_FAMILY, n, "train", start=PR.SMOKE_DEV_START)
    P["pools"].mkdir(parents=True, exist_ok=True)
    pool._save(P["pools"], "train")
    ev = private_dir(P["evaluator"])
    disc.save_records(ev / "records-train.json", recs)
    os.chmod(ev / "records-train.json", 0o600)
    ws = ws_of(pool, "train", PR.TRAIN_FAMILY, "train")
    man = {"schema": "crucible6/phase3-pools/v1", "experiment_id": ctx.experiment_id, "development": True,
           "generator_source_hash": generator_source_hash(), "created_utc": utc(),
           "pools": {"train": {"family": PR.TRAIN_FAMILY, "split": "train", "n_worlds": len(pool),
                               "cfg_json": pool.cfg.to_json(),
                               "seeds_requested": [int(s) for s in pool.seeds],
                               "seeds_used": [int(s) for s in pool.seeds_used], "content_sha256": ws.content_sha256(),
                               "records_sha256": sha256_file(ev / "records-train.json"),
                               "source": f"development block {PR.SMOKE_DEV_START}+ (smoke)"}}}
    atomic_json(P["pools"] / "manifest.json", man)
    return man


def build_dev_blocks(ctx: Ctx, role: str = "eval") -> dict:
    """Smoke only (--dev): F_t / N_t (or F'_t / N'_t) from the development block, evaluator-private."""
    from crucible6.discovery import disc_metric as DM
    bd = private_dir(ctx.paths()["evaluator"] / "dev-blocks")
    start = PR.SMOKE_DEV_START + (0 if role == "eval" else 100)
    out = {}
    for t in ctx.types:
        for kind, split in PR.SET_SPLITS.items():
            name = PR.set_name(kind, t, role)
            ws, recs = DM.family_set(PR.TYPE_FAMILY[t], ctx.w_block, split, start=start)
            from crucible6.evalx import l1a2_sealed as S
            from crucible6.env.pool import WorldPool
            pool = WorldPool(ws.cfg, list(ws.seeds), ws.params, ws.states,
                             [{"seed_requested": int(s), "seed_used": int(s), "tries": 0} for s in ws.seeds])
            data = S.pool_bytes(pool)
            (bd / f"{name}.npz").write_bytes(data)
            from crucible6.gen.disc import common
            (bd / f"{name}-records.json").write_text(json.dumps(recs, sort_keys=True, default=common._jsonable))
            (bd / f"{name}.json").write_text(json.dumps({"family": PR.TYPE_FAMILY[t], "split": split,
                                                         "seeds_requested": list(ws.seeds),
                                                         "summaries": pool.summaries,
                                                         "content_sha256": ws.content_sha256()}))
            out[name] = ws.content_sha256()
    return out


def load_blocks(ctx: Ctx, role: str, dev: bool) -> tuple:
    """({name: (WorldSet, records)}, report) of a role's D3 blocks: verified sealed blocks (p3_seal.load_verified)
    or, smoke --dev, the development blocks."""
    if not dev:
        import p3_seal
        # registered: the salt must also match the REGISTRY's commitment, not only its own receipt (D6-111 R5)
        reg = None if ctx.smoke else p3_seal.registered_salt_commitment(ctx.experiment_id, role)
        return p3_seal.load_verified(ctx.sealed_root, role, ctx.experiment_id, registered=reg,
                                     allow_test=ctx.smoke, log=log)
    if not ctx.smoke:
        raise G.RefusedError("development blocks (--dev) are for smoke runs only (D6-111)")
    from crucible6.discovery import worlds as WD
    from crucible6.evalx import l1a2_sealed as S
    from crucible6.gen import disc
    bd = ctx.paths()["evaluator"] / "dev-blocks"
    out = {}
    for t in ctx.types:
        for kind in PR.SET_SPLITS:
            name = PR.set_name(kind, t, role)
            man = json.loads((bd / f"{name}.json").read_text())
            cfg = disc.family_config(man["family"])
            pool = S.pool_from_bytes(cfg, (bd / f"{name}.npz").read_bytes(), man)
            ws = WD.WorldSet(cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                             [f"{name}/{i}" for i in range(len(pool))], list(man["seeds_requested"]),
                             {"kind": "phase3 development block (smoke)", "name": name, "family": man["family"],
                              "split": man["split"]})
            ws.provenance["set_id"] = ws.content_sha256()[:16]
            if ws.content_sha256() != man["content_sha256"]:
                raise RuntimeError(f"{name}: content differs from its manifest")
            out[name] = (ws, json.loads((bd / f"{name}-records.json").read_text()))
    return out, {"development_blocks": True}


def secondary_sets(ctx: Ctx) -> dict:
    """{"familiar": (ws, recs), "start_moved": (ws, recs)} from the training pool (draft 3.3)."""
    from crucible6.discovery.start_moved import start_moved_set
    _, ws, man = load_train_set(ctx)
    recs = load_train_records(ctx)
    idx = familiar_indices(recs, ctx.familiar_per_type, ws)
    fam = ws.subset(idx)
    fam_recs = [recs[i] for i in idx]
    sm, sm_recs, _ = start_moved_set(fam, fam_recs)
    # the sets used here must be the ones `pools` recorded (D6-114 review): the selection depends on helpers no hash pins
    rf, rs = man["pools"].get("familiar"), man["pools"].get("start_moved")
    if rf is None or rs is None:
        raise G.RefusedError("the familiar / start-moved sets are not in the pools manifest (run `pools` first)")
    if idx != rf["train_indices"] or fam.content_sha256() != rf["content_sha256"] \
            or sm.content_sha256() != rs["content_sha256"]:
        raise G.RefusedError("the familiar / start-moved sets differ from the ones recorded in the pools manifest")
    return {"familiar": (fam, fam_recs), "start_moved": (sm, sm_recs)}


def cmd_pools(ctx: Ctx, a) -> dict:
    P = ctx.paths()
    if a.dev:
        if not ctx.smoke:
            raise G.RefusedError("development pools are for smoke runs only")
        if not (P["pools"] / "manifest.json").exists():
            build_dev_train_pool(ctx)
        build_dev_blocks(ctx, "eval")
        build_dev_blocks(ctx, "confirm")
    from crucible6.discovery.start_moved import start_moved_set
    _, ws, man = load_train_set(ctx)
    recs = load_train_records(ctx)
    idx, skipped = _familiar(recs, ctx.familiar_per_type, ws)
    fam = ws.subset(idx)
    sm, _, moves = start_moved_set(fam, [recs[i] for i in idx])
    atomic_json(P["evaluator"] / "start-moved-moves.json", moves, 0o600)
    man["pools"]["familiar"] = {"train_indices": idx, "n_worlds": len(idx), "content_sha256": fam.content_sha256(),
                                "rule": "the first familiar_per_type training-pool worlds of each type whose agents can "
                                        "all be start-moved (start_moved.movable; D6-114)",
                                "skipped_unmovable": skipped}
    man["pools"]["start_moved"] = {"parent": "familiar", "n_worlds": len(sm), "content_sha256": sm.content_sha256(),
                                   "transform": sm.provenance["transform"]}
    atomic_json(P["pools"] / "manifest.json", man)
    log(f"pools: train {len(ws)}, familiar {len(idx)}, start-moved {len(sm)}")
    return man


# ================================================================================================ training harness
class OffsetMeter:
    """ComputeMeter plus the CPU / wall time of earlier segments of a resumed run."""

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
    """Phase 3 subclass of a benchmarks.runner harness (the Phase 2 pilot's, without in-process evaluation): run
    record v2 with the declared phase and registry entry, an atomic state file after every checkpoint, checkpoint
    retention (kept targets + the latest), a soft per-segment wall limit and resume from the latest checkpoint."""

    class Phase3Harness(base):
        def p3_setup(self, *, ctx, arm, seed, role, state_path, v2, init_sha, resume_state=None, keep=None,
                     soft_wall_s=None, resume_cmd="", resume_marks=()):
            from crucible6.benchmarks.step_accounting import StepCounters
            self.ctx = ctx
            self.p3 = {"arm": arm, "seed": int(seed), "role": role, "v2": v2, "resume_cmd": resume_cmd,
                       "initial_checkpoint_sha256": init_sha}
            self.state_path = Path(state_path)
            self.keep = None if keep is None else set(keep)
            self.soft_wall_s = soft_wall_s
            self._resume = resume_state
            self._offsets, self._prune_next, self._deleted, self._segments = {}, None, [], []
            self.resume_marks = tuple(sorted(int(m) for m in resume_marks))
            self._marks_done = set()
            self._attempts = [dict(x) for x in (resume_state or {}).get("resume_attempts", [])]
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
                self._segments = list(resume_state.get("segments", []))
                n = int(resume_state["ledger"]["run"]["agent_environment_transitions"])
                self._marks_done = {m for m in self.resume_marks if m <= n}
            return self

        def _after_chunk(self, wall, active, metrics):
            """Budget targets first (the base class), then a resume-only checkpoint when a resume mark is passed
            (targets 'resume@<mark>'; never a kept target, so _retain prunes it at the next checkpoint)."""
            super()._after_chunk(wall, active, metrics)
            if not self.resume_marks:
                return
            n = self.ledger.run.agent_environment_transitions
            due = [m for m in self.resume_marks if m <= n and m not in self._marks_done]
            if due:
                self._marks_done.update(due)
                if not (self.checkpoints and self.checkpoints[-1]["agent_environment_transitions"] == n):
                    self._checkpoint([f"resume@{m}" for m in due])

        def _start(self, env_desc):
            from crucible6.benchmarks import runner as RN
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
                                       self.ledger.run.agent_environment_transitions,
                                   "affinity": sorted(os.sched_getaffinity(0))})
            self.identity = RN.run_identity(self.cfg, self.L, arch, prov)
            self.parameter_count = int(arch["parameter_count"])
            arch = dict(arch, version=self.identity["learner_version"])
            if not resume:
                self.writer.write("run_start", path=self.path_kind, architecture=arch, learner=self.L.name,
                                  learner_seed=getattr(self.L, "seed", None), identity=self.identity,
                                  learner_trains=bool(arch.get("trains")), evaluation_protocol=None,
                                  configuration=_config_json(getattr(self.L, "config", None)
                                                             or getattr(self.L, "world_config")),
                                  run_config=self.cfg.describe(), environment=env_desc, budget_targets=self.targets,
                                  experience_prior=self.ledger.snapshot()["prior_environmental"],
                                  pretraining=self.ledger.pretraining, not_measured=not_measured_block(),
                                  not_measured_status="NOT_MEASURED", phase=self.cfg.phase,
                                  condition=self.p3["arm"], discovery_protocol=True, track="A",
                                  experiment_id=self.ctx.experiment_id, training_role=self.p3["role"],
                                  initial_checkpoint_sha256=self.p3["initial_checkpoint_sha256"],
                                  in_process_evaluation=False, **self.p3["v2"], **prov)
            else:
                self.writer.write("progress", training_metrics={"resumed_from_checkpoint": self.checkpoints[-1]},
                                  phase_id=f"segment-{len(self._segments)}", **self._snapshot())
            self._write_state("running")

        def _checkpoint(self, targets):
            n0 = len(self.checkpoints)
            super()._checkpoint(targets)
            if len(self.checkpoints) == n0:
                return                                            # deferred to an update boundary (object path)
            self._retain(self.checkpoints[-1])
            self._write_state("running")

        def _retain(self, rec):
            prev = self._prune_next
            if prev and Path(prev).exists():
                sha = sha256_file(prev)
                os.remove(prev)
                self._deleted.append({"path": prev, "sha256": sha, "deleted_utc": utc(),
                                      "reason": "not a kept target (superseded resume state)"})
            keep = self.keep is None or any(t in self.keep for t in rec["targets"])
            self._prune_next = None if keep else rec["path"]

        def _should_continue(self):
            go, why = super()._should_continue()
            if go and self.soft_wall_s is not None and time.monotonic() - self._seg_t0 >= self.soft_wall_s:
                return False, "soft_wall_limit"
            return go, why

        def _write_state(self, status: str, **extra):
            snap = self._snapshot()
            st = {"schema": "crucible6/phase3-run-state/v1", "experiment_id": self.ctx.experiment_id,
                  "run_id": self.cfg.run_id, "arm": self.p3["arm"], "seed": self.p3["seed"], "role": self.p3["role"],
                  "status": status, "updated_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                  "max_transitions": int(self.cfg.max_transitions), "budget_targets": self.targets,
                  "done_targets": sorted(getattr(self, "_done_targets", set()), key=str),
                  "agent_environment_transitions": self.ledger.run.agent_environment_transitions,
                  "ledger": {"run": self.ledger.run.to_dict(), "current_world": self.ledger.current_world.to_dict()},
                  "compute_offsets": {k: snap["compute"][k] for k in ("cpu_seconds", "cpu_seconds_children",
                                                                      "wall_clock_seconds")},
                  "compute": snap["compute"], "compute_flops": dict(self.compute), "checkpoints": self.checkpoints,
                  "latest_checkpoint": self.checkpoints[-1] if self.checkpoints else None,
                  "initial_checkpoint_sha256": self.p3["initial_checkpoint_sha256"],
                  "kept_targets": sorted(self.keep) if self.keep is not None else "all",
                  "resume_marks": list(self.resume_marks),
                  "prune_next": self._prune_next, "deleted_checkpoints": self._deleted, "segments": self._segments,
                  "run_record": str(self.out / "run_record.jsonl"), "resume_command": self.p3["resume_cmd"]}
            st["resume_attempts"] = self._attempts
            st["failed_resumes_from_last_checkpoint"] = G.failed_resumes_from_last_checkpoint(st)
            st.update(extra)
            atomic_json(self.state_path, st)

        def _close_attempt(self, outcome: str, err: str | None = None) -> None:
            """This process's resume attempt ends: completed / budget_exhausted / paused, or failed:<kind>; only a
            failed:crash counts toward the three failed resumes (D6-111)."""
            if self._attempts and self._attempts[-1].get("pid") == os.getpid() and \
                    self._attempts[-1].get("outcome") == "running":
                self._attempts[-1].update(outcome=outcome, ended_utc=utc(), counts=outcome == f"failed:{G.COUNTED_FAILURE}",
                                          **({"error": err} if err else {}))

        def _mark_failed(self, kind: str, err: str) -> None:
            """Keep the last CONSISTENT state (written after the last checkpoint): only the status, the failure and
            the segment's compute are added, so a resume restarts from that checkpoint."""
            try:
                st = json.loads(self.state_path.read_text())
            except (OSError, ValueError):
                st = None
            snap = self._snapshot()["compute"]
            seg = dict(self._segments[-1] if self._segments else {}, ended_utc=utc(), reason=kind, error=err,
                       compute_at_failure={k: snap[k] for k in ("cpu_seconds", "cpu_seconds_children",
                                                                 "wall_clock_seconds")})
            self._close_attempt(f"failed:{kind}", err)
            if st is None:
                self._write_state("failed", failure=err)
                return
            st["resume_attempts"] = self._attempts
            st["failed_resumes_from_last_checkpoint"] = G.failed_resumes_from_last_checkpoint(st)
            st["segments"] = st.get("segments", [])[:-1] + [seg] if st.get("segments") else [seg]
            st["compute_offsets"] = seg["compute_at_failure"]
            st.update(status="failed", failure=err, updated_utc=utc(), pid=os.getpid())
            atomic_json(self.state_path, st)

        def _flush_deferred(self, max_steps: int = 1_000_000) -> None:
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
            res.update(steady_active_transitions_per_s=self.steady_rate(), chunks=len(self.chunk_walls),
                       budget_targets=self.targets,
                       unreached_targets=[t for t in self.targets if t not in self._done_targets])
            self._segments[-1].update(ended_utc=utc(), reason=reason,
                                      end_transitions=self.ledger.run.agent_environment_transitions)
            if reason == "soft_wall_limit":
                self.writer.write("progress", training_metrics={"paused": reason}, phase_id="paused", **res)
                self._close_attempt("paused")
                self._write_state("paused")
            else:
                status = "completed" if reason == "budget_reached" else "budget_exhausted"
                self.writer.write("run_end", termination_reason=reason, status=status, **res)
                if self._prune_next and self.checkpoints and self._prune_next == self.checkpoints[-1]["path"]:
                    self._prune_next = None                       # the final checkpoint of a finished run is kept
                self._close_attempt(status)
                self._write_state(status)
            self.writer.close()
            res.update(termination_reason=reason, checkpoints=self.checkpoints)
            return res

    Phase3Harness.__name__ = f"Phase3{base.__name__}"
    return Phase3Harness


def run_dir(ctx: Ctx, rid: str) -> Path:
    return ctx.paths()["runs"] / rid


def confirm_plan(ctx: Ctx) -> dict:
    p = ctx.paths()["plans"] / "confirm-plan.json"
    return json.loads(p.read_text()) if p.exists() else {"arms": {}}


def cmd_train(ctx: Ctx, a) -> dict:
    """One bounded, resumable training run; refuses per guards.py before anything is loaded or written."""
    arm, seed, role = a.arm, int(a.seed), a.role
    G.check_training_allowed(ctx.sealed_root, ctx.experiment_id, role, seed, ctx.smoke)
    if arm not in PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS):
        raise G.RefusedError(f"{arm} does not train")
    budget = ctx.budget(arm)
    keep = ctx.keep(arm)
    if role == "confirm":                     # triggered only by a discovery: the plan names the arm and its g_k*
        plan = confirm_plan(ctx)["arms"].get(arm)
        if not plan:
            raise G.RefusedError(f"no confirmation is planned for {arm} (confirm-plan lists no first VERIFIED claim)")
        budget = int(plan["budget"])
        keep = tuple(sorted(set(plan["checkpoints"])))
    rid = PR.run_id(arm, seed, role)
    refuse_incomplete(ctx, rid)
    d = run_dir(ctx, rid)
    state_path = d / "state.json"
    resume_state = None
    if a.resume:
        resume_state = json.loads(state_path.read_text())
        if resume_state["status"] in ("completed", "budget_exhausted"):
            log(f"{rid}: already {resume_state['status']}")
            return resume_state
    elif state_path.exists():
        raise SystemExit(f"{rid} exists ({state_path}); use --resume")
    # O1: hold this run's training lock for the life of the process, then re-check the guards (a mint writes its
    # marker before it checks the locks, so a mint and a training start can never both proceed)
    lock = G.hold_training_lock(d, role, ctx.smoke)
    try:
        G.check_training_allowed(ctx.sealed_root, ctx.experiment_id, role, seed, ctx.smoke)
        refuse_incomplete(ctx, rid)
        if resume_state is not None:        # counted in the run state (D6-111: three failed resumes -> INCOMPLETE)
            resume_state = open_resume_attempt(state_path)
        try:
            return _train_locked(ctx, a, arm, seed, role, rid, d, state_path, resume_state, budget, keep)
        except BaseException as e:          # a failure before the harness took over closes the attempt here
            if resume_state is not None:
                close_resume_attempt(state_path, failure_kind(e), f"{type(e).__name__}: {e}")
            raise
    finally:
        G.release_training_lock(lock)


def refuse_incomplete(ctx: Ctx, rid: str) -> None:
    rec = G.incomplete_runs(ctx.root).get(rid)
    if rec is not None:
        raise G.RefusedError(f"{rid} is INCOMPLETE (declared {rec['marked_utc']}: {rec['reason']}); an INCOMPLETE run "
                             "is never resumed or replaced (lead D6-111)")


def failure_kind(e: BaseException) -> str:
    """As the harness classifies a failure: SystemExit (SIGTERM, timeout) -> timeout, KeyboardInterrupt -> killed,
    anything else -> crash. Only crash counts toward the three failed resumes."""
    return "timeout" if isinstance(e, SystemExit) else ("killed" if isinstance(e, KeyboardInterrupt) else "crash")


def open_resume_attempt(state_path: Path) -> dict:
    """Record a resume attempt in the run state (under the training lock): attempt number, pid, start, the checkpoint
    it resumes from. An earlier attempt still 'running' (its process vanished without a failure record: host or
    infrastructure) is closed as 'interrupted' and does not count. Returns the updated state."""
    st = json.loads(state_path.read_text())
    att = st.setdefault("resume_attempts", [])
    for x in att:
        if x.get("outcome") == "running":
            x.update(outcome="interrupted", counts=False, closed_utc=utc(),
                     note="no failure record (process or host vanished): infrastructure, not counted")
    ck = st.get("latest_checkpoint") or {}
    att.append({"attempt": len(att) + 1, "started_utc": utc(), "pid": os.getpid(), "host": socket.gethostname(),
                "from_transitions": ck.get("agent_environment_transitions"),
                "from_checkpoint_sha256": ck.get("checkpoint_sha256"), "outcome": "running", "counts": False})
    st["failed_resumes_from_last_checkpoint"] = G.failed_resumes_from_last_checkpoint(st)
    atomic_json(state_path, st)
    return st


def close_resume_attempt(state_path: Path, kind: str, err: str) -> None:
    """Close this process's attempt if the harness did not (a failure while loading the resume state)."""
    try:
        st = json.loads(state_path.read_text())
    except (OSError, ValueError):
        return
    att = st.get("resume_attempts") or []
    if att and att[-1].get("pid") == os.getpid() and att[-1].get("outcome") == "running":
        att[-1].update(outcome=f"failed:{kind}", counts=kind == G.COUNTED_FAILURE, ended_utc=utc(), error=err)
        st["failed_resumes_from_last_checkpoint"] = G.failed_resumes_from_last_checkpoint(st)
        atomic_json(state_path, st)


def cmd_mark_incomplete(ctx: Ctx, a) -> dict:
    """LEAD ONLY (D6-111): declare a run INCOMPLETE after an unrecoverable error (`--reason` starting with
    'unrecoverable') or after three counted failed resume attempts from its last kept checkpoint. Refuses a run that
    is still training (its lock is held; the declaration itself holds the lock while it writes), a finished run, a run
    of a role whose mint has started, a run declared already, and other grounds. Appends one record (time, commit,
    resume attempts, reason, kept checkpoints) to the hash-chained ledger and marks the run state 'incomplete'.
    From then on the run is never resumed or replaced; its kept checkpoints are scored descriptively only and its
    contrasts enter Holm with p = 1."""
    rid, reason = a.run, (a.reason or "").strip()
    if not reason:
        raise G.RefusedError("mark-incomplete needs --reason")
    d = run_dir(ctx, rid)
    state_path = d / "state.json"
    if not state_path.exists():
        raise G.RefusedError(f"{rid}: no run state ({state_path})")
    refuse_incomplete(ctx, rid)
    st = json.loads(state_path.read_text())
    role = st["role"]
    sdir = G.sealed_dir(ctx.sealed_root, ctx.experiment_id)
    mint_role = PR.TRAIN_ROLE_MINT[role]
    if G.receipt_path(sdir, mint_role).exists() or G.marker_path(sdir, mint_role).exists():
        raise G.RefusedError(f"the {mint_role} mint has started: the role's runs are sealed as they are")
    lock = G.hold_training_lock(d, role, ctx.smoke)        # refuses while a training process holds it
    try:
        st = json.loads(state_path.read_text())
        if st["status"] in ("completed", "budget_exhausted"):
            raise G.RefusedError(f"{rid} has ended ({st['status']}): nothing to declare")
        n = G.failed_resumes_from_last_checkpoint(st)
        if n >= G.MAX_FAILED_RESUMES:
            grounds = f"{n} failed resume attempts from the last kept checkpoint"
        elif reason.lower().startswith("unrecoverable"):
            grounds = "an unrecoverable error (the lead's declaration)"
        else:
            raise G.RefusedError(f"{rid}: {n} counted failed resume attempts from its last kept checkpoint (needs "
                                 f"{G.MAX_FAILED_RESUMES}); declare an unrecoverable error with a --reason that starts "
                                 "with 'unrecoverable'")
        kept = [{"transitions": c["agent_environment_transitions"], "targets": c["targets"],
                 "sha256": c["checkpoint_sha256"]} for c in st["checkpoints"]
                if c.get("path") and Path(c["path"]).exists()]
        rec = {"schema": "crucible6/phase3-incomplete/v1", "run_id": rid, "arm": st["arm"], "seed": st["seed"],
               "role": role, "experiment_id": ctx.experiment_id, "marked_utc": utc(),
               "commit": _git_head(), "worktree_dirty": _git_dirty(), "reason": reason, "grounds": grounds,
               "status_before": st["status"], "resume_attempts": st.get("resume_attempts", []),
               "failed_resumes_from_last_checkpoint": n, "latest_checkpoint": st.get("latest_checkpoint"),
               "kept_checkpoints": kept, "agent_environment_transitions": st["agent_environment_transitions"],
               "ruling": "D6-111: never resumed or replaced; kept checkpoints scored descriptively only; its "
                         "contrasts enter Holm with p = 1"}
        out = G.append_incomplete(ctx.root, rec)
        st.update(status="incomplete", updated_utc=utc(),
                  incomplete={"ledger": G.INCOMPLETE_LEDGER, "line_sha256": out["line_sha256"], "reason": reason})
        atomic_json(state_path, st)
        log(f"{rid}: declared INCOMPLETE ({grounds})")
        return out
    finally:
        G.release_training_lock(lock)


def _train_locked(ctx: Ctx, a, arm, seed, role, rid, d, state_path, resume_state, budget, keep) -> dict:
    from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
    from crucible6.env.vecenv import VecEnv
    pool, pool_sha, man = load_train_pool(ctx)
    cfg = pool.cfg
    L = make_learner(arm, cfg, seed)
    init_sha = hashlib.sha256(L.save_checkpoint()).hexdigest() if not resume_state else \
        resume_state["initial_checkpoint_sha256"]
    if resume_state:
        ck = resume_state["latest_checkpoint"]
        blob = Path(ck["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError("latest checkpoint bytes differ from the recorded sha256")
        L.load_checkpoint(blob)
        known = {c.get("path") for c in resume_state["checkpoints"]}
        for f in sorted((d / "checkpoints").glob("ckpt-*")):
            if str(f) not in known:                      # files of a failed segment that no state references
                resume_state.setdefault("deleted_checkpoints", []).append(
                    {"path": str(f), "sha256": sha256_file(f), "deleted_utc": utc(),
                     "reason": "orphan of a failed segment (superseded on resume)"})
                f.unlink()
    seg = 0 if not resume_state else len(resume_state.get("segments", []))
    world_dist = {"family": PR.TRAIN_FAMILY, "split": "train", "n_worlds": len(pool),
                  "pool_sha256": pool_sha, "seed_commitment": man["pools"]["train"].get("seed_commitment"),
                  "mtype_draw": "per world: TYPES[seed % 5] (A2-mixed)", "order": "shuffle",
                  "world_slots": ctx.n_slots, "agents_per_world": cfg.n_agents, "signal": PR.MODE,
                  "horizon": cfg.horizon}
    rc = RunConfig(run_id=rid, out_dir=d, max_transitions=budget, budgets=tuple(sorted(set(PR.LOG_TARGETS) | set(ctx.grid))), chunk=1,
                   rollout_steps=1 if arm == "cam" else (None if arm in ("wm_dreamer", "ppo_icm", "wm_dreamer_p2hp")
                                                         else PR.PPO_T),
                   wall_limit_s=None, keep_checkpoints=True, world_id=f"phase3/train/{pool_sha[:12]}",
                   world_distribution=world_dist, signal_mode=PR.MODE, horizon=cfg.horizon,
                   development=ctx.smoke, registry_entry=None if ctx.smoke else PR.EXPERIMENT_ID,
                   experiment_id=ctx.experiment_id, condition=arm,
                   env_key=1000 + seed + 7919 * seg, rollout_key=2000 + seed + 7919 * seg, progress_every_s=120.0,
                   extra={"arm": arm, "role": role, "protocol_sha256": PR.protocol_sha256(),
                          "learner_version": learner_version(arm, L), "segment": seg,
                          "env": {k: os.environ.get(k) for k in ("MKL_DYNAMIC", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                 "LD_PRELOAD", "XLA_FLAGS")}})
    if arm == "cam":
        env = VecEnv(cfg, "jax", n_worlds=ctx.n_slots, mode=PR.MODE, pool=pool, horizon=cfg.horizon, order="shuffle")
        H = make_harness_class(ObjectRunner)(L, env, rc, evaluator=None)
    else:
        fe = VecEnv(cfg, "jax", n_worlds=ctx.n_slots, mode=PR.MODE, pool=pool, horizon=cfg.horizon,
                    order="shuffle").functional()
        H = make_harness_class(FusedRunner)(L, fe, rc, evaluator=None)
    v2 = {"world_distribution": dict(world_dist, world_id=rc.world_id),
          "registry_entry": None if ctx.smoke else PR.EXPERIMENT_ID, "learner_version": learner_version(arm, L),
          "run_group": arm + ("-conf" if role == "confirm" else "")}
    H.p3_setup(ctx=ctx, arm=arm, seed=seed, role=role, state_path=state_path, v2=v2, init_sha=init_sha,
               resume_state=resume_state, keep=keep, soft_wall_s=a.soft_wall_s,
               resume_cmd=resume_command(ctx, arm, seed, role, a), resume_marks=ctx.resume_marks(arm, budget))
    log(f"{rid}: start (budget {budget:,}, resume={bool(resume_state)})")
    res = H.run()
    log(f"{rid}: {res['termination_reason']} at {res['experience']['run']['agent_environment_transitions']:,}")
    return res


def resume_command(ctx: Ctx, arm, seed, role, a) -> str:
    cpus = getattr(a, "cpus", None) or "<lane cpus>"
    pre = (f'CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE '
           f'taskset -c {cpus}')
    flags = (" --smoke" if ctx.smoke else "") + f" --root {shlex.quote(str(ctx.root))}" + \
        f" --sealed-root {shlex.quote(str(ctx.sealed_root))}"
    return (f"cd {C6} && {pre} {shlex.quote(sys.executable)} experiments/discovery/phase3/phase3_driver.py{flags} "
            f"train --arm {arm} --seed {seed} --role {role} --resume")


# ================================================================================================ sums (pre-mint)
def trains_in_plan(arm: str, entry: dict) -> bool:
    """A confirmation-plan arm that re-trains (a learning arm); random / frozen never train, whatever a plan says."""
    return arm in PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS) and bool(entry.get("training", True))


def cmd_sums(ctx: Ctx, a) -> dict:
    """The checkpoint manifest of a role's runs (every kept checkpoint's sha256, the run record's final hash, the
    initial checkpoint sha256), to be committed and pushed BEFORE the mint (draft 6.7 steps 6 and 9)."""
    role = a.role
    controls = ()
    if role == "primary":
        arms = PR.LEARNING_ARMS
    else:                     # a control in the plan is re-verified at g0 without training: no run, no checkpoint (R7)
        plan = confirm_plan(ctx)["arms"]
        arms = tuple(sorted(x for x, e in plan.items() if trains_in_plan(x, e)))
        controls = tuple(sorted(x for x in plan if x not in arms))
    runs = {}
    lines = []
    for arm in arms:
        for s in PR.seeds_for(role, ctx.smoke):
            rid = PR.run_id(arm, s, role)
            st = json.loads((run_dir(ctx, rid) / "state.json").read_text())
            cks = [{"transitions": c["agent_environment_transitions"], "targets": c["targets"],
                    "sha256": c["checkpoint_sha256"], "path": c["path"] if c.get("path") and Path(c["path"]).exists()
                    else None} for c in st["checkpoints"]]
            runs[rid] = {"arm": arm, "seed": s, "status": st["status"], "checkpoints": cks,
                         "initial_checkpoint_sha256": st["initial_checkpoint_sha256"],
                         "run_record_sha256": sha256_file(st["run_record"]),
                         "agent_environment_transitions": st["agent_environment_transitions"]}
            lines += [f"{c['sha256']}  {c['path']}" for c in cks if c["path"]]
    man = {"schema": "crucible6/phase3-checkpoint-manifest/v1", "experiment_id": ctx.experiment_id, "role": role,
           "arms": list(arms), "controls_not_trained": list(controls), "runs": runs,
           "incomplete": sorted(r for r in G.incomplete_runs(ctx.root) if r in runs), "created_utc": utc(),
           "protocol_sha256": PR.protocol_sha256()}
    out = Path(a.out)
    atomic_json(out, man)
    out.with_suffix(".SHA256SUMS").write_text("\n".join(lines) + "\n")
    return man


# ================================================================================================ O2 evaluation helpers
def check_against_manifest(manifest: dict | None, rid: str, target, info: dict) -> None:
    """A scored checkpoint must be the one the mint verified (WS-REV: the run state alone could be edited after the
    mint together with the bytes): its sha256 (and, for g > 0, its target and transition count) as listed in the
    committed checkpoint manifest copied into the mint's directory. No manifest (development blocks): no check."""
    if manifest is None:
        return
    run = manifest["runs"].get(rid)
    if run is None:
        raise RuntimeError(f"{rid} is not in the checkpoint manifest the mint verified")
    if target in (0, "init"):
        if info["sha256"] != run["initial_checkpoint_sha256"]:
            raise RuntimeError(f"{rid}: the initial checkpoint differs from the manifest the mint verified")
        return
    if not any(c["sha256"] == info["sha256"] and target in c["targets"] and c["transitions"] == info["transitions"]
               for c in run["checkpoints"]):
        raise RuntimeError(f"{rid}@{target}: the checkpoint differs from the manifest the mint verified")


def kept_blob(ctx: Ctx, rid: str, target, arm: str, seed: int, cfg, proc=None, manifest=None) -> tuple:
    """(bytes, info) of a run's checkpoint serving `target` (0 = the initial checkpoint, regenerated from the seed
    - in the learner process `proc` when given, so no learner code runs in the evaluator - and checked against the
    sha256 recorded at run start)."""
    st = json.loads((run_dir(ctx, rid) / "state.json").read_text())
    if target in (0, "init"):
        blob = proc.initial_checkpoint(seed) if proc is not None else make_learner(arm, cfg, seed).save_checkpoint()
        sha = hashlib.sha256(blob).hexdigest()
        if sha != st["initial_checkpoint_sha256"]:
            raise RuntimeError(f"{rid}: the regenerated initial checkpoint differs from the one recorded at run start")
        info = {"transitions": 0, "sha256": sha, "regenerated": True}
        check_against_manifest(manifest, rid, target, info)
        return blob, info
    for c in st["checkpoints"]:
        if target in c["targets"] and c.get("path") and Path(c["path"]).exists():
            blob = Path(c["path"]).read_bytes()
            if hashlib.sha256(blob).hexdigest() != c["checkpoint_sha256"]:
                raise RuntimeError(f"{rid}@{target}: checkpoint bytes differ from the recorded sha256")
            info = {"transitions": c["agent_environment_transitions"], "sha256": c["checkpoint_sha256"],
                    "regenerated": False}
            check_against_manifest(manifest, rid, target, info)
            return blob, info
    raise FileNotFoundError(f"{rid}: no kept checkpoint at {target}")


def episode_metrics(ep, ws, records, E: int) -> dict:
    """Per world (mean over E episodes x agents alive at the start): caused, return (net credited chemistry / 16),
    survived; overall and per mechanism type."""
    W = len(ws)
    tot = ep.totals()
    valid = ep.rec["valid"].astype(bool)
    alive0 = valid[0].reshape(E, W, -1)
    agent = {"caused": tot["caused"].astype(np.float64), "return": tot["net_chem"] / 16.0,
             "survived": valid[-1].astype(np.float64)}
    per_world = {}
    for k, v in agent.items():
        v = v.reshape(E, W, -1)
        per_world[k] = np.where(alive0.any((0, 2)), (v * alive0).sum((0, 2)) / np.maximum(alive0.sum((0, 2)), 1),
                                np.nan)
    mt = np.asarray([r["mtype"] for r in records])
    agg = {k: float(np.nanmean(v)) for k, v in per_world.items()}
    by = {t: {k: (float(np.nanmean(v[mt == t])) if (mt == t).any() else None) for k, v in per_world.items()}
          for t in PR.TYPES}
    return {"n_worlds": W, "episodes_per_world": E, "overall": agg, "by_mtype": by,
            "per_world": {k: v.tolist() for k, v in per_world.items()},
            "evaluation_transitions": int(valid.sum()), "evaluation_environment_ticks": int(ep.T * len(ws) * E)}


def cmd_evaluate(ctx: Ctx, a) -> dict:
    """Post hoc frozen evaluation on the familiar and start-moved sets (E = 2), learner code in a learner process:
    fused arms through o2.run_split_episode (keys fixed per (set, arm, seed)), CAM through run_object_episode with a
    RemoteObjectLearner; knowledge state checked unchanged."""
    from crucible6 import jaxb  # noqa: F401
    import jax.numpy as jnp
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import o2
    from crucible6.discovery import rollout as RO
    from crucible6.discovery.disc_study import release_jit_maps
    from crucible6.learners.interface import EvaluationViolation
    arm, role = a.arm, a.role
    P = ctx.paths()
    sets = secondary_sets(ctx)
    cfg = sets["familiar"][0].cfg
    E = PR.EPISODES_SECONDARY
    det = DM.attributed_detector(cfg, heat_window=16)
    prepared = {}
    for name, (ws, recs) in sets.items():
        t = ws.tile(E)
        prepared[name] = (ws, recs, t, t.padded(), {k: jnp.asarray(v) for k, v in
                                                     DM.record_aux(recs * E, heat=True).items()})
    seeds = PR.seeds_for(role, ctx.smoke)
    targets = sorted(set([0] + [g for g in ctx.keep(arm) if g] if arm != "cam" else [0] + list(ctx.grid)))
    out = {"schema": "crucible6/phase3-secondary-eval/v1", "experiment_id": ctx.experiment_id, "arm": arm,
           "role": role, "episodes_per_world": E, "sets": {n: {"set_id": p[0].provenance["set_id"],
                                                                "n_worlds": len(p[0])} for n, p in prepared.items()},
           "transport": o2.TRANSPORT, "runs": {}}
    inc = sorted(r for r in G.incomplete_runs(ctx.root) if r in {PR.run_id(arm, s, role) for s in seeds})
    out["incomplete_runs"] = inc                  # D6-111: their kept checkpoints are reported descriptively only
    out["descriptive_only"] = bool(inc)
    t0, c0 = time.time(), time.process_time()
    with learner_process(ctx, cfg, arm) as proc:
        for s in seeds:
            rid = PR.run_id(arm, s, role)
            rows = {}
            for g in targets:
                try:
                    blob, info = kept_blob(ctx, rid, g, arm, s, cfg, proc)
                except FileNotFoundError:
                    continue
                row = {"checkpoint": info, "sets": {}}
                for name, (ws, recs, t, pad, aux) in prepared.items():
                    if proc.path == "fused":
                        slot = proc.load(s, blob, "fused")
                        pol = o2.RemoteFusedPolicy(proc, slot, s)
                        lab = PR.eval_key_label(ctx.experiment_id, name, arm, s)
                        ep = o2.run_split_episode(cfg, pol, t, RO.policy_key(lab), padded=pad, detector=det, aux=aux)
                        after = proc.unload(slot)
                        before = None
                    else:
                        rl = o2.RemoteObjectLearner(proc, s, blob)
                        before = rl.knowledge_state()
                        ep = RO.run_object_episode(cfg, rl, t, padded=pad, detector=det, aux=aux, mode=PR.MODE)
                        after = rl.knowledge_state()
                        rl.close()
                    if before is not None and before != after:
                        raise EvaluationViolation(f"{rid}@{g}: knowledge state changed during evaluation")
                    if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
                        raise RuntimeError(f"{rid}@{g} {name}: attribution cross-check failed")
                    row["sets"][name] = episode_metrics(ep, ws, recs, E)
                rows[str(g)] = row
                log(f"evaluate {rid}@{g}: " + ", ".join(f"{n} caused {r['overall']['caused']:.3f}"
                                                         for n, r in row["sets"].items()))
                release_jit_maps()
            out["runs"][rid] = rows
        out["learner_process"] = dict(proc.transport(), stats=proc.stats())
    out["cost"] = {"wall_s": time.time() - t0, "cpu_s_evaluator": time.process_time() - c0}
    atomic_json(private_dir(P["evals"]) / f"{arm}-{role}.json", out, 0o600)
    return out


# ================================================================================================ score (D3)
def table_ledger_path(ctx: Ctx, arm: str, mtype: str, role: str) -> Path:
    return ctx.paths()["tables"] / f"{arm}-{role}-{mtype}-ledger.json"


def table_sha(tab) -> str:
    a = np.ascontiguousarray(np.asarray(tab, np.float64))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def check_ledger(ledger: dict, key: str, tab) -> dict:
    """Record a table's sha256 under `key`, or require bit identity with the recorded one (draft 1.4.1)."""
    sha = table_sha(tab)
    if key in ledger and ledger[key]["sha256"] != sha:
        raise RuntimeError(f"table {key}: recomputation differs from the ledger ({ledger[key]['sha256'][:12]} != "
                           f"{sha[:12]})")
    ledger.setdefault(key, {"sha256": sha, "first_utc": utc()})
    return ledger


def cmd_score(ctx: Ctx, a) -> dict:
    """D3 at the claim checkpoints of one arm (draft 1.3, 1.4.1), every type, through the learner process; the frozen
    control '<arm>@init' (initial weights regenerated and checked) is computed once per type and block and reused
    for every claim checkpoint; y tables (candidate, frozen control, random) are kept for the contrast."""
    from crucible6 import jaxb  # noqa: F401
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import levels as LV
    from crucible6.discovery import o2
    from crucible6.discovery.disc_study import release_jit_maps
    from crucible6.discovery.disc_verifier import DISC_D3_V3, DiscClaim, disc_protocol_sha256
    from crucible6.discovery.verifier import Arm
    if disc_protocol_sha256(DISC_D3_V3) != PR.DISC_D3_V3_SHA256:
        raise RuntimeError("DISC_D3 v3 declaration differs from the registered sha256")
    arm, role = a.arm, a.role
    conf = role == "confirm"
    mint_role = PR.TRAIN_ROLE_MINT[role]
    P = ctx.paths()
    blocks, block_rep = load_blocks(ctx, mint_role, a.dev)
    ck_manifest = block_rep.get("checkpoint_manifest")             # None for development blocks
    types = tuple(a.types.split(",")) if a.types else ctx.types
    seeds = PR.seeds_for(role, ctx.smoke)
    if conf:
        plan = confirm_plan(ctx)["arms"].get(arm) or {}
        grid_by_type = {t: [g] for t, g in plan.get("types", {}).items()}
        types = tuple(t for t in types if t in grid_by_type)
    else:
        ext = list(PR.EXTENDED.get(arm, ())) if getattr(a, "extension", False) and not ctx.smoke else []
        grid_by_type = {t: ([0] if arm in PR.CONTROL_ARMS else list(ctx.grid) + ext) for t in types}
    outdir = private_dir(P["scores"])
    tabdir = private_dir(P["tables"])
    rows = []
    t0, c0 = time.time(), time.process_time()
    commit = _git_head()
    # D6-111: an arm with an INCOMPLETE run is scored descriptively only: each checkpoint with the seeds that kept it,
    # no registry record, never a first VERIFIED claim, tables flagged (its contrasts are INCOMPLETE: p = 1 in Holm)
    declared_incomplete = G.incomplete_runs(ctx.root)
    inc = [PR.run_id(arm, s, role) for s in seeds if PR.run_id(arm, s, role) in declared_incomplete] \
        if arm in PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS) else []
    for t in types:
        F, frec = blocks[PR.set_name("F", t, mint_role)]
        N, nrec = blocks[PR.set_name("N", t, mint_role)]
        cfg = F.cfg
        # the registry gives the gating novelty check its answer (without one, novelty is NOT_TESTED and no claim
        # could ever be VERIFIED); Phase 3 learner ids never repeat a verified (learner, law) pair
        V = o2.O2DiscVerifier(cfg, F, frec, N, nrec, out_dir=outdir / "d3" / f"{arm}-{role}" / t, mode=PR.MODE,
                              dproto=DISC_D3_V3, log=log, registry=registry(ctx))
        lp = table_ledger_path(ctx, arm, t, role)
        ledger = json.loads(lp.read_text()) if lp.exists() else {}
        with learner_process(ctx, cfg, arm) as proc:
            init_blobs = {s: kept_blob(ctx, PR.run_id(arm, s, role), 0, arm, s, cfg, proc, ck_manifest)[0]
                          if arm in PR.LEARNING_ARMS else proc.initial_checkpoint(s) for s in seeds}
            frozen = o2.remote_arm(PR.init_tag(arm, conf), proc, init_blobs, tag=PR.init_tag(arm, conf),
                                   episodes=PR.EPISODES_D3)
            for g in grid_by_type[t]:
                if g == 0:
                    blobs, infos = init_blobs, {s: {"transitions": 0, "regenerated": True,
                                                    "sha256": hashlib.sha256(b).hexdigest()}
                                                for s, b in init_blobs.items()}
                else:
                    got = {}
                    for s in seeds:
                        try:
                            got[s] = kept_blob(ctx, PR.run_id(arm, s, role), g, arm, s, cfg, proc, ck_manifest)
                        except FileNotFoundError:
                            if PR.run_id(arm, s, role) not in inc:
                                raise
                            log(f"{PR.run_id(arm, s, role)} (INCOMPLETE) kept no checkpoint at {g}")
                    if not got:
                        continue
                    blobs, infos = {s: v[0] for s, v in got.items()}, {s: v[1] for s, v in got.items()}
                seeds_g = sorted(blobs)
                fz = frozen if seeds_g == sorted(seeds) else o2.remote_arm(
                    PR.init_tag(arm, conf), proc, {s: init_blobs[s] for s in seeds_g}, tag=PR.init_tag(arm, conf),
                    episodes=PR.EPISODES_D3)             # the same tag: the same cached frozen-control rollouts
                tag = PR.candidate_tag(arm, g, conf)
                cand = o2.remote_arm(tag, proc, blobs, tag=tag, episodes=PR.EPISODES_D3)
                fp = DM.fingerprint(frec[0])
                cid = PR.claim_id(arm, g, t, conf)
                tc = time.time()
                res = V.verify(DiscClaim(cid, f"{ctx.experiment_id}/{arm}{'-conf' if conf else ''}", fp, cand, fz,
                                         architecture_commit=commit, checkpoint={"target": g, "seeds": infos},
                                         notes=f"phase3 {'confirmation' if conf else 'primary'} claim"), full=False)
                y_k = V.table(cand, V.fresh)
                y_0 = V.table(fz, V.fresh)
                rnd = Arm("random", V._rnd, {s: {} for s in seeds_g}, tag="random")
                y_r = V.table(rnd, V.fresh)
                ret = {k: V.table(x, V.fresh, "net_chem") / 16.0 for k, x in (("r_k", cand), ("r_0", fz),
                                                                               ("r_random", rnd))}
                ledger = check_ledger(ledger, f"{PR.init_tag(arm, conf)}|{V.fresh.provenance['set_id']}|seeds="
                                      f"{','.join(map(str, seeds_g))}|E{PR.EPISODES_D3}|{PR.DISC_D3_V3_SHA256[:16]}",
                                      y_0)
                np.savez(tabdir / f"{arm}-{role}-{t}-{g}.npz", y_k=y_k, y_0=y_0, y_random=y_r,
                         seeds=np.asarray(seeds_g), descriptive_only=np.asarray(bool(inc)),
                         **ret)                          # r_*: declared intake return (secondary 1.6.1)
                rows.append({"arm": arm, "role": role, "mtype": t, "g": g, "claim_id": cid, "verdict": res["verdict"],
                             "failed_checks": res["failed_checks"],
                             "checks": {k: v.get("status") for k, v in res["checks"].items()},
                             "y_mean": {"candidate": float(np.nanmean(y_k)), "initial": float(np.nanmean(y_0)),
                                        "random": float(np.nanmean(y_r))},
                             "tables_sha256": {"y_k": table_sha(y_k), "y_0": table_sha(y_0), "y_random": table_sha(y_r)},
                             "evidence_path": res.get("evidence_path"), "wall_s": time.time() - tc,
                             "checkpoints": infos, "transport": res["transport"]["engine"],
                             "seeds_scored": seeds_g, "descriptive_only": bool(inc), "incomplete_runs": inc})
                if inc:                          # D6-111: never a registry record, never a first VERIFIED claim
                    rows[-1]["registry"] = {"written": False, "reason": "descriptive only: INCOMPLETE run(s) "
                                            + ", ".join(inc)}
                else:
                    rows[-1]["registry"] = register_claim(ctx, arm, role, t, g, res, infos, V.fresh, fp, commit,
                                                          max(int(i["transitions"]) for i in infos.values()))
                log(f"D3 {cid}: {res['verdict']} failed={res['failed_checks']} ({time.time() - tc:.0f}s)")
                V.evict((tag,))
                rows[-1]["knowledge_state_after"] = o2.release_arm(cand)
                release_jit_maps()
            lproc = dict(proc.transport(), stats=proc.stats())
        atomic_json(lp, ledger, 0o600)
        atomic_json(outdir / f"d3-{arm}-{role}-{t}.json", {"rows": [r for r in rows if r["mtype"] == t],
                                                           "learner_process": lproc}, 0o600)
    manifest = score_manifest(ctx, a, block_rep, rows, time.time() - t0, time.process_time() - c0)
    atomic_json(outdir / f"manifest-{arm}-{role}.json", manifest, 0o600)
    return {"rows": rows, "manifest": manifest}


# ================================================================================================ registry records
STATUS = {"VERIFIED": "verified", "REJECTED": "rejected", "DUPLICATE": "duplicate", "INCONCLUSIVE": "inconclusive",
          "INVALID": "inconclusive"}


def registry(ctx: Ctx):
    from crucible6.discovery import registry as RG
    return RG.Registry(private_dir(ctx.paths()["registry"]))


def claim_discovery_id(ctx: Ctx, arm: str, role: str, mtype: str, g: int, law_key: str) -> str:
    from crucible6.discovery import registry as RG
    learner_id = f"{ctx.experiment_id}/{arm}{'-conf' if role == 'confirm' else ''}"
    return RG.discovery_id("p3", learner_id, law_key, "D3", f"{int(g)}/{role}/{mtype}")


def register_claim(ctx: Ctx, arm, role, mtype, g, res, infos, fresh, fp, commit, transitions) -> dict:
    """The discovery-registry records of one scored claim (the existing schema, discovery.registry; the Observatory
    reads it): a 'candidate' record (pending) and its 'verification_outcome' record in the candidate store, written
    once per claim (a re-scoring does not append again). A primary VERIFIED verdict is only a first VERIFIED claim
    (draft 1.3): the verified store receives a record only when the fresh-seed confirmation at the same checkpoint is
    VERIFIED too (register_confirmed)."""
    from crucible6.discovery import registry as RG
    reg = registry(ctx)
    conf = role == "confirm"
    learner_id = f"{ctx.experiment_id}/{arm}{'-conf' if conf else ''}"
    did = claim_discovery_id(ctx, arm, role, mtype, g, fp["law_key"])
    out = {"discovery_id": did, "store": str(reg.root)}
    if reg.outcome_of(did) is not None:
        out["written"] = False
        return out
    common = dict(discovery_id=did, learner_id=learner_id, architecture_commit=commit, discovery_level="D3",
                  fingerprint=fp, checkpoint_hash=",".join(infos[s]["sha256"] for s in sorted(infos)),
                  evaluation_seed_commitment=fresh.content_sha256(), total_training_transitions=int(transitions),
                  development=ctx.smoke)
    if not any(r["discovery_id"] == did and r["extension"]["record_type"] == "candidate" for r in reg.candidates()):
        reg.append_candidate(RG.make_record(
            record_type="candidate", notes=f"Phase 3 {'confirmation' if conf else 'primary'} claim (draft 1.3): "
            f"'{arm} reproduces the Family A v2 {mtype} mechanism' at the {g}-transition checkpoints, seeds "
            f"{sorted(infos)}; experiment {ctx.experiment_id}", **common))
    sc = res.get("scores", {})
    status = STATUS.get(res["verdict"], "inconclusive")
    tripwire = conf and res["verdict"] == "VERIFIED" and arm in PR.CONTROL_ARMS
    if tripwire:                                  # O8: a confirmed control is an instrument failure, never a discovery
        status = STATUS["INVALID"]
    reg.append_candidate(RG.make_record(
        record_type="verification_outcome", verification_status=status, answers=did,
        evidence_paths=[res["evidence_path"]] if res.get("evidence_path") else [],
        intervention_score=sc.get("intervention_score"), generalization_score=sc.get("generalization_score"),
        functional_utility=sc.get("functional_utility"),
        verification={"verdict": res["verdict"], "checks": {k: v.get("status") for k, v in res["checks"].items()},
                      "protocol_sha256": res["protocol_sha256"], "disc_protocol_sha256": res["disc_protocol_sha256"],
                      "role": role, "claim_checkpoint": int(g)},
        notes=(f"INVALID for A2-{mtype}: the control arm {arm} was VERIFIED on the fresh-seed confirmation "
               "(instrument failure, draft 1.3 / O8); never a discovery" if tripwire else
               "first VERIFIED claim: a discovery only if the fresh-seed confirmation is VERIFIED (draft 1.3)"
               if res["verdict"] == "VERIFIED" and not conf else f"DiscVerifier DISC_D3 v3: {res['verdict']}"),
        **common))
    out["written"] = True
    if tripwire:
        out["instrument_failure"] = control_tripwire(ctx, arm, mtype, g, res)
    elif conf and res["verdict"] == "VERIFIED":
        out["verified_records"] = register_confirmed(ctx, arm, mtype, g, res, fp, commit, fresh)
    return out


def control_tripwire(ctx: Ctx, arm, mtype, g, res) -> dict:
    """The O8 trip-wire: a control (random / frozen) VERIFIED again on the confirmation block makes the type INVALID
    (an instrument failure). Written to scores/INVALID-<type>.json; no verified record is written."""
    rec = {"schema": "crucible6/phase3-instrument-failure/v1", "experiment_id": ctx.experiment_id, "type": mtype,
           "verdict": "INVALID", "arm": arm, "claim_checkpoint": int(g),
           "reason": "a control arm was VERIFIED on the fresh-seed confirmation (draft 1.3, O8)",
           "confirmation_claim": PR.claim_id(arm, g, mtype, conf=True), "checks": {
               k: v.get("status") for k, v in res["checks"].items()}, "created_utc": utc()}
    atomic_json(ctx.paths()["scores"] / f"INVALID-{mtype}.json", rec, 0o600)
    log(f"INSTRUMENT FAILURE: {arm} VERIFIED on the confirmation block for {mtype}: the type is INVALID (O8)")
    return rec


def register_confirmed(ctx: Ctx, arm, mtype, g, conf_res, fp, commit, conf_fresh) -> list:
    """A CONFIRMED discovery (draft 1.3): the primary claim's first VERIFIED checkpoint g_k* = g and the fresh-seed
    re-training VERIFIED at g on F'_t / N'_t. One verified record per primary seed run (the Observatory attributes a
    discovery to runs), verification interval (g_{k*-1}, g_k*] = T_VER, both verdicts in the verification block."""
    from crucible6.discovery import registry as RG
    if arm in PR.CONTROL_ARMS:
        raise RuntimeError(f"{arm} is a control: a confirmed control is INVALID (O8), never a verified discovery")
    prim = {r["g"]: r for r in json.loads((ctx.paths()["scores"] / f"d3-{arm}-primary-{mtype}.json")
                                          .read_text())["rows"]}
    ver = sorted(x for x, r in prim.items() if r["verdict"] == "VERIFIED" and (x == 0 or x in ctx.grid))
    if not ver or ver[0] != g:
        return []                                       # g is not the primary first VERIFIED checkpoint
    reg = registry(ctx)
    grid = [0] + list(ctx.grid)
    prev = grid[grid.index(g) - 1] if g in grid and grid.index(g) > 0 else 0
    p = prim[g]
    out = []
    for s in sorted(int(x) for x in p["checkpoints"]):
        rid = PR.run_id(arm, s, "primary")
        did = RG.discovery_id("p3", f"{ctx.experiment_id}/{rid}", fp["law_key"], "D3", f"{g}/confirmed/{mtype}")
        # learner_id is the run id: the Observatory attributes verified records to runs by run_id (as Phase 2)
        if any(r["discovery_id"] == did for r in reg.verified()):
            continue
        info = p["checkpoints"][str(s)] if str(s) in p["checkpoints"] else p["checkpoints"][s]
        rec = RG.make_record(
            discovery_id=did, learner_id=rid, architecture_commit=commit,
            discovery_level="D3", fingerprint=fp, checkpoint_hash=info["sha256"],
            evaluation_seed_commitment=conf_fresh.content_sha256(), record_type="verified",
            verification_status="verified", total_training_transitions=int(info["transitions"]),
            verification_interval={"checkpoint": f"{arm}@{g}", "after_transitions": int(prev),
                                   "by_transitions": int(g)},
            evidence_paths=[x for x in (p.get("evidence_path"), conf_res.get("evidence_path")) if x],
            verification={"verdict": "VERIFIED", "checks": {k: v.get("status") for k, v in conf_res["checks"].items()},
                          "primary_checks": p["checks"], "primary_claim": p["claim_id"],
                          "confirmation_claim": PR.claim_id(arm, g, mtype, conf=True),
                          "seeds_verified_together": sorted(int(x) for x in p["checkpoints"]),
                          "confirmation_seeds": list(PR.seeds_for("confirm", ctx.smoke)),
                          "T_VER": [int(prev), int(g)], "protocol_sha256": conf_res["protocol_sha256"],
                          "disc_protocol_sha256": conf_res["disc_protocol_sha256"]},
            development=ctx.smoke, notes=f"CONFIRMED Phase 3 discovery of {arm} on A2-{mtype} (fresh-seed "
                                         f"replication VERIFIED on the confirmation block); this record is run {rid}")
        reg.append_verified(rec)
        out.append(did)
    return out


def score_manifest(ctx: Ctx, a, block_rep, rows, wall, cpu) -> dict:
    """Scorer manifest (draft 6.1 / C6-PROC-4; build item 9j): argv, registry path, code state, sealed-set facts,
    versions, hardware, cost; SHA256SUMS of the outputs last."""
    import platform
    from crucible6.discovery import levels as LV
    from crucible6.discovery.disc_verifier import DISC_D3_V3, disc_protocol_sha256
    outs = sorted(p for p in ctx.paths()["scores"].glob("d3-*.json"))
    man = {"schema": "crucible6/phase3-score-manifest/v1", "experiment_id": ctx.experiment_id, "argv": sys.argv,
           "registry_path": str(C6 / "docs" / "EXPERIMENT_REGISTRY.json"), "registry_entry":
               None if ctx.smoke else PR.EXPERIMENT_ID, "code": {"commit": _git_head(), "dirty": _git_dirty()},
           "protocol_sha256": PR.protocol_sha256(), "disc_protocol_sha256": disc_protocol_sha256(DISC_D3_V3),
           "levels_protocol_sha256": LV.protocol_sha256(),
           "blocks": {k: v for k, v in block_rep.items() if k != "checkpoint_manifest"},
           "checkpoint_manifest_checked": block_rep.get("checkpoint_manifest") is not None,
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
           "hardware": {"affinity": sorted(os.sched_getaffinity(0)), "host": socket.gethostname()},
           "cost": {"wall_s": wall, "cpu_s_evaluator": cpu}, "claims": len(rows), "created_utc": utc()}
    man["SHA256SUMS"] = {p.name: sha256_file(p) for p in outs}
    return man


def _git_head() -> str:
    import subprocess
    r = subprocess.run(["git", "-C", str(C6), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _git_dirty() -> bool:
    import subprocess
    r = subprocess.run(["git", "-C", str(C6), "status", "--porcelain", "--", "src", "experiments"],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


# ================================================================================================ plans, contrast
def first_verified(ctx: Ctx, role: str = "primary") -> dict:
    """{(arm, type): g_k*} of the first VERIFIED claim checkpoint per (arm, type) in the primary scores."""
    out = {}
    for f in sorted(ctx.paths()["scores"].glob(f"d3-*-{role}-*.json")):
        for r in json.loads(f.read_text())["rows"]:
            if r.get("descriptive_only"):                    # an arm with an INCOMPLETE run (D6-111)
                continue
            if r["verdict"] == "VERIFIED" and (r["g"] == 0 or r["g"] in ctx.grid):   # never an extension checkpoint
                k = (r["arm"], r["mtype"])
                out[k] = min(out.get(k, r["g"]), r["g"])
    return out


def cmd_confirm_plan(ctx: Ctx, a) -> dict:
    """The fresh-seed confirmation plan (draft 1.3): per learning arm with a first VERIFIED claim, re-training with
    the confirmation seeds to its largest g_k*, keeping every needed g_k*; random / frozen VERIFIED at g0 are
    re-verified with the confirmation seeds without training. Empty when nothing was VERIFIED."""
    fv = first_verified(ctx)
    if getattr(a, "force", None):
        if not ctx.smoke:
            raise G.RefusedError("a forced confirmation plan exists for smoke runs only")
        for item in a.force.split(","):
            arm, t, g = item.split(":")
            fv[(arm, t)] = int(g)
    arms = {}
    for (arm, t), g in sorted(fv.items()):
        e = arms.setdefault(arm, {"types": {}, "checkpoints": [], "budget": 0,
                                  "training": arm in PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS)})
        e["types"][t] = g
        e["checkpoints"] = sorted(set(e["checkpoints"]) | {g})
        e["budget"] = max(e["budget"], g)
    plan = {"schema": "crucible6/phase3-confirm-plan/v1", "experiment_id": ctx.experiment_id, "arms": arms,
            "seeds": list(PR.seeds_for("confirm", ctx.smoke)), "forced": bool(getattr(a, "force", None)),
            "created_utc": utc()}
    atomic_json(ctx.paths()["plans"] / "confirm-plan.json", plan)
    return plan


def cmd_contrast(ctx: Ctx, a) -> dict:
    import contrast as CT
    if getattr(a, "m_star", None) is not None and not ctx.smoke:
        raise G.RefusedError("--m-star overrides the registered m* table: smoke runs only (D6-111)")
    out = CT.analyse(ctx.paths()["tables"], ctx.experiment_id, grid=ctx.grid, types=ctx.types,
                     seeds=PR.seeds_for("primary", ctx.smoke),
                     m_star=a.m_star if getattr(a, "m_star", None) is not None else PR.M_STAR_BY_TYPE)
    atomic_json(ctx.paths()["scores"] / "contrast.json", out, 0o600)
    return out


def cmd_compute_view(ctx: Ctx, a) -> dict:
    """The compute-normalised view's numbers (draft 1.6 item 5): per run and kept checkpoint, the active transitions
    and the run record's cumulative CPU seconds (process and children), wall-clock seconds and training / inference
    FLOPs at that checkpoint (`checkpoint` records of the hash-chained run record; resumed segments included through
    the recorded offsets). Reported beside the transition axis, never gating."""
    from crucible6.telemetry.loader import load_run
    out = {}
    for d in sorted(ctx.paths()["runs"].glob("*")) if ctx.paths()["runs"].exists() else []:
        rr = d / "run_record.jsonl"
        if not rr.exists():
            continue
        run = load_run(rr)
        rows = []
        for ln in run.lines:
            if ln.get("record_type") != "checkpoint":
                continue
            c = ln.get("compute") or {}
            rows.append({"targets": ln.get("targets"), "transitions": ln.get("agent_environment_transitions"),
                         "cpu_hours": (float(c.get("cpu_seconds") or 0) + float(c.get("cpu_seconds_children") or 0))
                         / 3600.0, "wall_hours": float(c.get("wall_clock_seconds") or 0) / 3600.0,
                         "training_flops": c.get("training_flops"), "inference_flops": c.get("inference_flops"),
                         "flops_method": c.get("flops_method")})
        out[d.name] = {"checkpoints": rows, "chain_errors": len(run.chain_errors)}
    atomic_json(ctx.paths()["scores"] / "compute-view.json", out, 0o600)
    return out


def cmd_status(ctx: Ctx, a) -> dict:
    out = {}
    for d in sorted(ctx.paths()["runs"].glob("*")) if ctx.paths()["runs"].exists() else []:
        try:
            st = json.loads((d / "state.json").read_text())
        except (OSError, ValueError):
            continue
        out[d.name] = {"status": st["status"], "transitions": st["agent_environment_transitions"],
                       "kept": [c["agent_environment_transitions"] for c in st["checkpoints"]
                                if c.get("path") and Path(c["path"]).exists()]}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out


def _sigterm(*_):
    raise SystemExit("SIGTERM")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--root")
    ap.add_argument("--sealed-root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--dev", action="store_true")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--role", required=True, choices=("primary", "confirm"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--soft-wall-s", type=float, default=None)
    p.add_argument("--cpus", default=None)
    p = sub.add_parser("sums")
    p.add_argument("--role", required=True, choices=("primary", "confirm"))
    p.add_argument("--out", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--arm", required=True)
    p.add_argument("--role", default="primary", choices=("primary", "confirm"))
    p = sub.add_parser("score")
    p.add_argument("--arm", required=True)
    p.add_argument("--role", default="primary", choices=("primary", "confirm"))
    p.add_argument("--types", default=None)
    p.add_argument("--dev", action="store_true", help="smoke only: the development blocks")
    p.add_argument("--extension", action="store_true", help="also the descriptive 1e7 checkpoints (ppo, ppo_icm)")
    p = sub.add_parser("confirm-plan")
    p.add_argument("--force", default=None, help="smoke only: arm:type:g,... (exercises the confirmation path)")
    p = sub.add_parser("contrast")
    p.add_argument("--m-star", type=float, default=None, help="smoke only")
    p = sub.add_parser("mark-incomplete", help="LEAD ONLY (D6-111): declare a run INCOMPLETE")
    p.add_argument("--run", required=True)
    p.add_argument("--reason", required=True)
    sub.add_parser("status")
    sub.add_parser("compute-view")
    a = ap.parse_args(argv)
    ctx = Ctx(a.smoke, a.root, a.sealed_root)
    signal.signal(signal.SIGTERM, _sigterm)
    fn = {"pools": cmd_pools, "train": cmd_train, "sums": cmd_sums, "evaluate": cmd_evaluate, "score": cmd_score,
          "confirm-plan": cmd_confirm_plan, "contrast": cmd_contrast, "status": cmd_status,
          "compute-view": cmd_compute_view, "mark-incomplete": cmd_mark_incomplete}[a.cmd]
    return fn(ctx, a)


if __name__ == "__main__":
    main()
