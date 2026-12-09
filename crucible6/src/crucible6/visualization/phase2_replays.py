"""Evaluator-side replay records of the Phase 2 pilot's frozen checkpoints (R1 round 4, WS-OBS).

The pilot (c6-phase2-dev-pilot-1) wrote no trajectory records. This module regenerates them with the evaluator-side
recorder that already exists (discovery/trajectory.py: header.json + trajectory.npz, the records the Observatory's
replay viewer reads), from the pilot's own frozen checkpoints, READ-ONLY and sha256-checked:

* per run: the initial checkpoint (target 0) and the final one (the largest target with a kept checkpoint file and an
  evaluation record), plus PPO's 1e6 checkpoint (the budget every other arm reached) — a run still training gets its
  latest kept, evaluated checkpoint; a later invocation adds the new ones;
* the same held-out worlds for every arm (the first world of each mechanism type in the held-out pool's order: one
  world per type, chosen before looking at any behaviour), so the side-by-side view compares arms on identical
  worlds (equal WorldSet content hash);
* FUSED arms (random, frozen, ppo, wm_dreamer, wm_dreamer_frozen, ppo_icm): the pilot's evaluation is re-run EXACTLY
  (the whole held-out set tiled 4x, the evaluator's policy key `crucible6/phase2/eval/heldout/<arm>/s<seed>`, the
  same detector and ticks), the per-world metrics of the replayed worlds are checked against the run record's
  evaluation (all must be equal: then the record IS the recorded evaluation's episode), and the first episode copy of
  the chosen worlds is kept;
* CAM arms (object path; about 6 GB RSS per model, slow): only a handful of episodes, one per chosen world, after a
  free-memory check; this is a RE-RUN of the frozen checkpoint on those worlds, not the recorded evaluation episode
  (labelled so; its per-world values are shown beside the recorded ones, never in their place).

Records go to an Observatory-owned directory (default /workspace/crucible6-runs/obs/replays/phase2/<run>/<target>/),
never into a run directory; each is written to a temporary directory and renamed, so an existing record is complete.
Idempotent: a record whose header names the same checkpoint sha256 and generator version is skipped. Nothing flows
back to any learner: the records are evaluator-side (PRIVILEGED: world params and hidden laws), outside every
learner-visible path.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

GENERATOR = "crucible6.visualization.phase2_replays/1"
DEFAULT_RUNS_ROOT = Path("/workspace/crucible6-runs/exp/phase2")
DEFAULT_OUT = Path("/workspace/crucible6-runs/obs/replays/phase2")
EVAL_SET = "heldout"
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
CAM_ARMS = ("cam", "cam60")
EXTRA_TARGETS = {"ppo": (1_000_000,)}            # matched budget beside PPO's 1e7 final checkpoint
CAM_MIN_FREE_GB = 16.0                            # a CAM model needs about 6 GB RSS


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        return None
    return None


def target_dir(t: int) -> str:
    return f"t{int(t):09d}"


# ------------------------------------------------------------------------------------------------ plan
def _records(run) -> tuple[list, list]:
    cks = [r for r in run.lines if r["record_type"] == "checkpoint"]
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    return cks, evs


def plan(runs_root=DEFAULT_RUNS_ROOT, out=DEFAULT_OUT, arms=None, seeds=None, cam_seeds=(0,)) -> list:
    """The jobs to run: [{run_id, arm, seed, target, at, sha256, path, path_kind, out_dir, cam, done}]."""
    from ..telemetry.loader import load_run
    from .phase2 import cam_identity
    runs_root, out = Path(runs_root), Path(out)
    jobs = []
    for d in sorted((runs_root / "runs").iterdir()) if (runs_root / "runs").is_dir() else []:
        rr = d / "run_record.jsonl"
        if not rr.is_file():
            continue
        run = load_run(rr)
        if run.header is None or run.chain_errors or run.invalid_lines:
            continue
        arm, seed = str(run.header["condition"]), run.header.get("learner_seed")
        if arms and arm not in arms:
            continue
        if (cam_seeds if arm in CAM_ARMS else seeds) is not None and \
                seed not in (cam_seeds if arm in CAM_ARMS else seeds):
            continue
        cks, evs = _records(run)
        by_sha = {c.get("checkpoint_sha256"): c for c in cks}
        kept = {}
        for e in evs:
            c = by_sha.get(e.get("checkpoint_sha256"))
            if c is None or not c.get("path") or not Path(c["path"]).is_file():
                continue
            for t in e.get("targets") or []:
                kept.setdefault(int(t), (e, c))
        if not kept:
            continue
        want = {0, max(kept)} | {t for t in EXTRA_TARGETS.get(arm, ()) if t in kept}
        cam = cam_identity(run) if run.header["architecture"]["family"] == "cam" else None
        for t in sorted(want):
            if t not in kept:
                continue
            e, c = kept[t]
            od = out / run.run_id / target_dir(t)
            done = False
            h = od / "header.json"
            if h.is_file() and (od / "trajectory.npz").is_file():
                try:
                    ob = json.loads(h.read_text()).get("observatory") or {}
                    done = ob.get("generator") == GENERATOR and (ob.get("checkpoint") or {}).get("sha256") == \
                        c.get("checkpoint_sha256")
                except ValueError:
                    done = False
            jobs.append({"run_id": run.run_id, "run_record": str(rr), "experiment_id": run.experiment_id,
                         "arm": arm, "seed": seed, "family": run.header["architecture"]["family"], "target": t,
                         "at": e.get("at_agent_environment_transitions"), "sha256": c.get("checkpoint_sha256"),
                         "path": c.get("path"), "bytes": c.get("bytes"), "path_kind": e.get("evaluation_path"),
                         "evaluation_seq": e.get("seq"), "out_dir": str(od), "cam": cam, "done": done,
                         "status": run.status})
    return jobs


# ------------------------------------------------------------------------------------------------ worlds
class HeldoutSet:
    """The pilot's held-out WorldSet and evaluator records, checked against the pool manifest (read-only)."""

    def __init__(self, runs_root=DEFAULT_RUNS_ROOT, set_name: str = EVAL_SET):
        from ..discovery import worlds as WD
        from ..env.pool import WorldPool
        from ..gen import disc
        runs_root = Path(runs_root)
        man = json.loads((runs_root / "pools" / "manifest.json").read_text())
        m = man["pools"][set_name]
        cfg = disc.family_config(m["family"])
        pool = WorldPool._load(cfg, runs_root / "pools", set_name)
        if pool is None:
            raise FileNotFoundError(f"pool {set_name} not found under {runs_root / 'pools'}")
        ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                         [f"{set_name}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                         {"kind": "phase2 development set", "pool": set_name, "family": m["family"],
                          "split": m["split"], "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
        ws.provenance["set_id"] = ws.content_sha256()[:16]
        if ws.content_sha256() != m["content_sha256"]:
            raise RuntimeError(f"{set_name}: WorldSet content differs from the pool manifest")
        rp = runs_root / "evaluator" / f"records-{set_name}.json"
        if sha256_file(rp) != m["records_sha256"]:
            raise RuntimeError(f"{set_name}: evaluator records differ from the pool manifest")
        self.name, self.cfg, self.ws, self.records = set_name, pool.cfg, ws, json.loads(rp.read_text())
        self.manifest = {k: m.get(k) for k in ("family", "split", "n_worlds", "content_sha256", "records_sha256")}
        self.idx = self.choose()
        self.sub = ws.subset(self.idx)

    def choose(self) -> list:
        """The first world of each mechanism type, in the pool's order (fixed before any behaviour is seen)."""
        idx = []
        for mt in MTYPES:
            i = next((i for i, r in enumerate(self.records) if r["mtype"] == mt), None)
            if i is not None:
                idx.append(i)
        return sorted(idx)

    def worlds(self) -> list:
        return [{"index": i, "alias": self.ws.aliases[i], "world_id": f"{self.name}|{self.ws.aliases[i]}",
                 "mtype": self.records[i]["mtype"]} for i in self.idx]


# ------------------------------------------------------------------------------------------------ learners
CAM_ARM_THREADS = {"cam": None, "cam60": 2}    # the pilot's CAM configuration (part of the checkpoint's config)


def make_learner(arm: str, cfg, seed: int, cam_version: str | None = None, threads: int = 2):
    """The pilot's learner constructors (phase2_pilot.make_learner). CAM is constructed with the pilot's own
    configuration (its checkpoints must match it) and then limited to `threads` torch threads (thread count never
    enters a checkpoint and is not a numerics setting of the evaluation)."""
    if arm == "random":
        from ..learners.baselines import RandomLearner
        return RandomLearner(cfg, seed)
    from ..benchmarks.runner import L1_PPO
    from ..learn.ppo_rnn import PPOHParams
    hp = PPOHParams(**L1_PPO)
    if arm == "frozen":
        from ..learners.baselines import FrozenLearner
        return FrozenLearner(cfg, seed, hp=hp)
    if arm == "ppo":
        from ..learners.ppo_adapter import RecurrentPPO
        return RecurrentPPO(cfg, seed, hp=hp)
    if arm in CAM_ARMS:
        import torch

        from ..learners.cam_adapter import CamAdapter
        th = CAM_ARM_THREADS.get(arm)
        L = CamAdapter("CAM-baseline", overrides={"threads": th} if th else None,
                       adapter_version=cam_version or ("5.0" if arm == "cam" else "6.0"))
        L.initialize(cfg, seed)
        torch.set_num_threads(int(threads))      # initialize() applied the configured count; bound it here
        return L
    if arm in ("wm_dreamer", "wm_dreamer_frozen"):
        from ..learners.world_model_adapter import make_wm_learner
        return make_wm_learner(arm, cfg, seed)
    if arm == "ppo_icm":
        from ..learners.curiosity_adapter import make_curiosity_learner
        return make_curiosity_learner("ppo_icm", cfg, seed, hp)
    raise ValueError(f"no learner constructor for arm {arm!r}")


# ------------------------------------------------------------------------------------------------ metrics
def per_world_metrics(ep, W: int, E: int) -> dict:
    """phase2_pilot.episode_metrics per world: mean over E episodes x agents alive at the start."""
    tot = ep.totals()
    valid = ep.rec["valid"].astype(bool)
    alive0 = valid[0]
    agent = {"caused": tot["caused"].astype(np.float64), "return": tot["net_chem"] / 16.0,
             "net_chem": tot["net_chem"].astype(np.float64), "ep_len": tot["ep_len"].astype(np.float64),
             "react_ok": tot["react_ok"].astype(np.float64)}
    m0 = alive0.reshape(E, W, -1)
    out = {}
    for k, v in agent.items():
        v = v.reshape(E, W, -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(m0.any((0, 2)), (v * m0).sum((0, 2)) / np.maximum(m0.sum((0, 2)), 1), np.nan)
    return out


def _sub_episode(ep, sel: list):
    from ..discovery.rollout import Episode
    rec = {k: np.asarray(v)[:, sel] for k, v in ep.rec.items()}
    world = {k: np.asarray(v)[:, sel] for k, v in ep.world.items()}
    return Episode(rec, world, dict(ep.checks), ep.T, len(sel), ep.A)


# ------------------------------------------------------------------------------------------------ run one job
class Generator:
    def __init__(self, runs_root=DEFAULT_RUNS_ROOT, out=DEFAULT_OUT, cam_min_free_gb: float = CAM_MIN_FREE_GB,
                 log=print, source_commit: str | None = None):
        self.runs_root, self.out = Path(runs_root), Path(out)
        self.cam_min_free_gb, self.log = cam_min_free_gb, log
        self.source_commit = source_commit
        self._hs = None
        self._cores = {}

    @property
    def hs(self) -> HeldoutSet:
        if self._hs is None:
            self._hs = HeldoutSet(self.runs_root)
        return self._hs

    def _recorded(self, job) -> dict:
        """The run record's evaluation at this checkpoint: per-world metrics of the chosen worlds + evaluator."""
        from ..telemetry.loader import load_run
        run = load_run(job["run_record"])
        e = next(r for r in run.lines if r["record_type"] == "evaluation" and r.get("seq") == job["evaluation_seq"])
        pw = {w["world_id"]: w for w in e.get("per_world") or []}
        return {"evaluator": e.get("evaluator") or {}, "evaluation_path": e.get("evaluation_path"),
                "per_world": {w["world_id"]: (pw.get(w["world_id"]) or {}).get("metrics") for w in self.hs.worlds()},
                "per_world_all": {k: v.get("metrics") for k, v in pw.items()},
                "checkpoint_sha256": e.get("checkpoint_sha256")}

    def run(self, job) -> dict:
        t0, c0 = time.time(), time.process_time()
        blob = Path(job["path"]).read_bytes()                 # read-only
        sha = hashlib.sha256(blob).hexdigest()
        if sha != job["sha256"]:
            raise RuntimeError(f"{job['run_id']} @ {job['target']}: checkpoint bytes differ from the recorded sha256")
        rec = self._recorded(job)
        if rec["checkpoint_sha256"] != sha:
            raise RuntimeError(f"{job['run_id']} @ {job['target']}: evaluation names another checkpoint")
        hs = self.hs
        ev = rec["evaluator"]
        T = int(ev.get("ticks") or hs.cfg.horizon)
        E = int((ev.get("episodes_per_world") or {}).get(hs.name) or 1)
        if job["path_kind"] == "object" or job["arm"] in CAM_ARMS:
            ep, mode, check = self._object(job, blob, T)
        else:
            ep, mode, check = self._fused(job, blob, T, E, rec)
        from ..discovery import trajectory as TR
        tr = TR.from_episode(ep, hs.sub, run_id=job["run_id"], learner_id=job["run_id"],
                             checkpoint={"id": f"t{job['target']}", "transitions": job["at"], "target": job["target"],
                                         "sha256": sha}, source="evaluation", development=True)
        tr.header["observatory"] = {
            "generator": GENERATOR, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_commit": self.source_commit, "experiment_id": job["experiment_id"], "arm": job["arm"],
            "seed": job["seed"], "family": job["family"], "cam_adapter": job.get("cam"),
            "run_record": job["run_record"], "run_status": job["status"],
            "checkpoint": {"target": job["target"], "transitions": job["at"], "sha256": sha, "path": job["path"],
                           "bytes": len(blob)},
            "set": hs.name, "pool": hs.manifest, "worlds": hs.worlds(), "mode": mode, "check": check,
            "ticks": T, "detector": "disc_metric.attributed_detector (DISC_D3 v1 attribution, as the pilot recorded)",
            "signal": ev.get("signal"), "development": True,
            "compute": {"wall_s": round(time.time() - t0, 2), "cpu_s_main": round(time.process_time() - c0, 2)},
            "privileged": "evaluator-side record (world params and hidden laws); never learner-visible"}
        od = Path(job["out_dir"])
        od.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{od.name}-", dir=od.parent))
        TR.save(tr, tmp)
        if od.exists():
            shutil.rmtree(od)                                  # an older generator version or another checkpoint
        os.rename(tmp, od)
        size = sum(p.stat().st_size for p in od.iterdir())
        self.log(json.dumps({"replay": job["run_id"], "target": job["target"], "mode": mode,
                             "check": check.get("summary"), "bytes": size,
                             "wall_s": round(time.time() - t0, 1)}))
        return {"out_dir": str(od), "bytes": size, "mode": mode, "check": check}

    def _fused(self, job, blob: bytes, T: int, E: int, rec: dict):
        import jax.numpy as jnp

        from ..discovery import disc_metric as DM
        from ..discovery import rollout as RO
        from ..learners.interface import EvaluationViolation, FrozenView
        hs = self.hs
        L = make_learner(job["arm"], hs.cfg, int(job["seed"]))
        L.load_checkpoint(blob)
        before = L.knowledge_state()
        fv = FrozenView(L)
        core = fv.fused_core()
        if core is None:
            raise RuntimeError(f"{job['arm']}: no fused core (recorded path {job['path_kind']})")
        core0 = self._cores.get(job["arm"])
        if core0 is None or type(core0) is not type(core) or core0.hparams() != core.hparams():
            core0 = self._cores[job["arm"]] = core
        tiled = hs.ws.tile(E) if E > 1 else hs.ws
        aux = {k: jnp.asarray(v) for k, v in DM.record_aux(hs.records * E).items()}
        key = RO.policy_key(f"crucible6/phase2/eval/{hs.name}/{job['arm']}/s{int(job['seed'])}")
        ep = RO.run_episode(hs.cfg, core0, core.policy_params(fv.state), tiled, key, T=T, padded=tiled.padded(),
                            detector=DM.attributed_detector(hs.cfg), aux=aux)
        fv.close()
        if L.knowledge_state() != before:
            raise EvaluationViolation(f"{job['arm']}: knowledge state changed during the replay")
        W = len(hs.ws)
        mine = per_world_metrics(ep, W, E)
        n_all = n_eq = 0                                       # every world of the set, not only the kept ones
        for i, alias in enumerate(hs.ws.aliases):
            want = rec["per_world_all"].get(f"{hs.name}|{alias}")
            if want is None:
                continue
            n_all += 1
            n_eq += all(want.get(k) == (None if np.isnan(mine[k][i]) else float(mine[k][i]))
                        for k in ("caused", "return", "ep_len"))
        rows, equal = [], n_all == W and n_eq == n_all
        for w in hs.worlds():
            got = {k: (None if np.isnan(v[w["index"]]) else float(v[w["index"]])) for k, v in mine.items()}
            want = rec["per_world"].get(w["world_id"]) or {}
            eq = all(want.get(k) == got[k] for k in ("caused", "return", "ep_len"))
            equal &= eq
            rows.append({"world_id": w["world_id"], "mtype": w["mtype"], "recorded": {k: want.get(k) for k in (
                "caused", "return", "ep_len")}, "replay": {k: got[k] for k in ("caused", "return", "ep_len")},
                "equal": eq})
        sel = list(hs.idx)                                     # episode copy 0 of each chosen world (copy-major tile)
        check = {"per_world": rows, "all_equal": bool(equal), "episodes_per_world_recorded": E,
                 "worlds_compared": n_all, "worlds_equal": n_eq,
                 "episode_kept": "copy 0 of the recorded evaluation's tiled batch",
                 "summary": (f"EXACT: per-world caused / return / ep_len of all {n_all} {hs.name} worlds equal the run "
                             f"record's evaluation (mean over {E} episodes)") if equal else
                            f"MISMATCH: {n_eq} of {n_all} worlds reproduce the recorded evaluation"}
        mode = "exact re-run of the recorded frozen evaluation (fused path)" if equal else \
            "re-run of the frozen checkpoint (fused path; did NOT reproduce the recorded evaluation)"
        return _sub_episode(ep, sel), mode, check

    def _object(self, job, blob: bytes, T: int):
        from ..discovery import disc_metric as DM
        from ..discovery import rollout as RO
        from ..learners.interface import EvaluationViolation, FrozenView
        free = mem_available_gb()
        if free is None or free < self.cam_min_free_gb:
            raise MemoryError(f"MemAvailable {free} GB < {self.cam_min_free_gb} GB: CAM model not loaded")
        try:
            import torch
            torch.set_num_threads(2)
        except ImportError:
            pass
        hs = self.hs
        ver = (job.get("cam") or {}).get("version")
        L = make_learner(job["arm"], hs.cfg, int(job["seed"]), cam_version=ver, threads=2)
        L.load_checkpoint(blob)
        before = L.knowledge_state()
        fv = FrozenView(L)
        sub_recs = [hs.records[i] for i in hs.idx]
        ep = RO.run_object_episode(hs.cfg, fv, hs.sub, T=T, padded=hs.sub.padded(),
                                   detector=DM.attributed_detector(hs.cfg), aux=DM.record_aux(sub_recs),
                                   mode="intake")
        fv.close()
        if L.knowledge_state() != before:
            raise EvaluationViolation(f"{job['arm']}: knowledge state changed during the replay")
        mine = per_world_metrics(ep, len(hs.idx), 1)
        rec = self._recorded(job)
        rows = []
        for j, w in enumerate(hs.worlds()):
            rows.append({"world_id": w["world_id"], "mtype": w["mtype"],
                         "recorded": {k: (rec["per_world"].get(w["world_id"]) or {}).get(k)
                                      for k in ("caused", "return", "ep_len")},
                         "replay": {k: (None if np.isnan(mine[k][j]) else float(mine[k][j]))
                                    for k in ("caused", "return", "ep_len")}})
        check = {"per_world": rows, "all_equal": None, "episodes_per_world_replayed": 1,
                 "summary": "RE-RUN (CAM, object path, 1 episode per world): not the recorded evaluation episode; "
                            "the recorded per-world values (mean over the recorded episodes) are shown beside it",
                 "knowledge_state_unchanged": True, "mem_available_gb_before": round(free, 1)}
        return ep, "re-run of the frozen checkpoint (object path, 1 episode per world; CAM)", check


def write_index(out=DEFAULT_OUT) -> dict:
    """out/index.json: every record under `out` (atomic rewrite)."""
    out = Path(out)
    ents = []
    for h in sorted(out.glob("*/t*/header.json")):
        try:
            hd = json.loads(h.read_text())
        except ValueError:
            continue
        ob = hd.get("observatory") or {}
        ents.append({"dir": str(h.parent.relative_to(out)), "run_id": hd.get("run_id"), "arm": ob.get("arm"),
                     "seed": ob.get("seed"), "target": (ob.get("checkpoint") or {}).get("target"),
                     "transitions": (ob.get("checkpoint") or {}).get("transitions"),
                     "checkpoint_sha256": (ob.get("checkpoint") or {}).get("sha256"), "mode": ob.get("mode"),
                     "check": (ob.get("check") or {}).get("summary"),
                     "world_set": (hd.get("world_set") or {}).get("content_sha256"),
                     "bytes": sum(p.stat().st_size for p in h.parent.iterdir())})
    doc = {"schema": "crucible6.observatory.phase2-replays/1", "generator": GENERATOR, "records": ents,
           "total_bytes": sum(e["bytes"] for e in ents)}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".index.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out / "index.json")
    return doc


def generate(runs_root=DEFAULT_RUNS_ROOT, out=DEFAULT_OUT, arms=None, seeds=None, cam_seeds=(0,), dry_run=False,
             cam_min_free_gb: float = CAM_MIN_FREE_GB, log=print, source_commit: str | None = None,
             max_jobs: int | None = None) -> dict:
    jobs = plan(runs_root, out, arms, seeds, cam_seeds)
    todo = [j for j in jobs if not j["done"]]
    res = {"planned": len(jobs), "skipped_existing": len(jobs) - len(todo), "generated": [], "failed": []}
    if dry_run:
        res["todo"] = [{k: j[k] for k in ("run_id", "target", "at", "path_kind", "out_dir")} for j in todo]
        return res
    # fused arms first (cheap), CAM last, one model at a time
    todo.sort(key=lambda j: (j["arm"] in CAM_ARMS, j["arm"], j["seed"], j["target"]))
    G = Generator(runs_root, out, cam_min_free_gb, log, source_commit)
    for j in todo[:max_jobs] if max_jobs else todo:
        try:
            r = G.run(j)
            res["generated"].append({"run_id": j["run_id"], "target": j["target"], **r})
        except Exception as e:  # noqa: BLE001  (one failed record never stops the others; reported)
            res["failed"].append({"run_id": j["run_id"], "target": j["target"], "error": f"{type(e).__name__}: {e}"})
            log(json.dumps({"replay_failed": j["run_id"], "target": j["target"], "error": f"{type(e).__name__}: {e}"}))
    res["index"] = {k: v for k, v in write_index(out).items() if k != "records"}
    return res
