"""One stream unit (condition x learner seed x replicate) through the v5 harness (docs/CONTINUAL_PROTOCOL.md sections
2, 7, 10, 12). HARNESS SIDE.

    u = StreamRunner(spec, "continual", seed=0, learner="ppo", root="/workspace/crucible6-runs/cl/demo-1")
    u.run()                     # resumable: completed phases are skipped, an interrupted phase restarts from its start

Layout under `root` (the Observatory reads run_record*.jsonl):

    <root>/spec/<stream_id>.json                          the stream specification (+ sha256)
    <root>/<stream_id>/worlds/        (0700)              pools, evaluation sets, mechanism records, manifest
    <root>/<stream_id>/chance/        (0700)              chance-control caches (shared by every unit)
    <root>/<stream_id>/<condition>-s<seed>/state.json     atomic unit state, exact resume command
    <root>/<stream_id>/<condition>-s<seed>/initial.ckpt   the seed's recorded initial state
    <root>/<stream_id>/<condition>-s<seed>/p<k>/          the phase's harness run (run_record.jsonl, checkpoints/)
    <root>/<stream_id>/<condition>-s<seed>/run_record.jsonl   the stream record (written by continual.analysis)

The same learner object persists across phases in the `continual` condition. Phases are switched only by giving the
harness a new environment over the next phase's training pool: the learner is never told that a phase changed, which
capability it trains, or anything an evaluation found. Its ledger's world id is opaque (`cl-pool-<sha16>`).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

from . import transfer as TR
from .capability import CapabilityEvaluator, EvalSet, assert_disjoint, atomic_write, build_set, private_dir
from .spec import StreamSpec, capability

STATE_SCHEMA = "crucible6/continual/unit-state/v1"


# ------------------------------------------------------------------------------------------------ learners
def ppo_hp():
    from ..benchmarks.runner import L1_PPO
    from ..learn.ppo_rnn import PPOHParams
    return PPOHParams(**L1_PPO)


def learner_factory(kind: str, cfg, hp_overrides: dict | None = None):
    """make(seed) -> a fresh initialised v5 learner of a declared kind (the same constructor for training, every
    transfer operator and every evaluation)."""
    if kind == "ppo":
        from ..learn.ppo_rnn import PPOHParams
        from ..learners.ppo_adapter import RecurrentPPO
        hp = ppo_hp() if not hp_overrides else PPOHParams(**dict(ppo_hp().to_dict(), **hp_overrides))
        return lambda s: RecurrentPPO(cfg, int(s), hp=hp)
    if kind == "random":
        from ..learners.baselines import RandomLearner
        return lambda s: RandomLearner(cfg, int(s))
    if kind == "frozen":
        from ..learners.baselines import FrozenLearner
        return lambda s: FrozenLearner(cfg, int(s), hp=ppo_hp())
    if kind.startswith("CAM-"):
        from ..learners.cam_adapter import CamAdapter

        def make(s):
            L = CamAdapter(kind, overrides=hp_overrides)
            L.initialize(cfg, int(s))
            return L
        return make
    if kind in ("wm_dreamer", "wm_mpc"):
        from ..learners import world_model_adapter as W
        cls = W.WorldModelLearner if kind == "wm_dreamer" else W.WorldModelMPCLearner

        def make_wm(s):
            L = cls(hp_overrides) if hp_overrides is not None else cls()
            L.initialize(cfg, int(s))
            return L
        return make_wm
    raise ValueError(f"unknown learner kind {kind!r}")


# ------------------------------------------------------------------------------------------------ worlds
def _opaque(pool) -> str:
    from ..benchmarks.evaluator_stream import pool_content_sha256
    return f"cl-pool-{pool_content_sha256(pool)[:16]}"


class StreamWorlds:
    """Every world block of a stream (training pools, evaluation sets), built once per replicate and cached in the
    stream's private worlds directory; disjointness of every block is checked on build and on load."""

    def __init__(self, spec: StreamSpec, root, workers: int = 1, roles=("acq", "ret", "novel"), log=print):
        self.spec, self.log = spec, log
        self.dir = private_dir(Path(root) / spec.stream_id / "worlds")
        self.workers, self.roles = int(workers), tuple(roles)
        self._pools, self._sets = {}, {}

    def _path(self, cid, role):
        return self.dir / f"{cid}.{role}.pkl"

    def _load_or_build(self, cid, role):
        f = self._path(cid, role)
        if f.exists():
            obj = pickle.loads(f.read_bytes())
        else:
            t0 = time.time()
            seeds = self.spec.seeds(cid, role)
            obj = build_set(cid, role, seeds, self.spec.episodes, self.workers)
            atomic_write(f, pickle.dumps(obj))
            self.log(f"[worlds] {self.spec.stream_id} {cid} {role}: {len(seeds)} worlds in {time.time() - t0:.1f}s")
        return obj

    def pool(self, cid):
        if cid not in self._pools:
            self._pools[cid] = self._load_or_build(cid, "train")
        return self._pools[cid]

    def eval_sets(self) -> dict:
        for cid in self.spec.evaluated:
            for role in self.roles:
                if self.spec.n_worlds(role) and (cid, role) not in self._sets:
                    es = self._load_or_build(cid, role)
                    self._sets[(cid, role)] = EvalSet(es.capability, es.role, es.ws, es.records, es.episodes,
                                                      es.metric)
        out = {}
        for (cid, role), es in self._sets.items():
            out.setdefault(cid, {})[role] = es
        return out

    def check(self) -> dict:
        named = {f"{c}/train": self.pool(c)[0] for c in self.spec.order}
        for cid, d in self.eval_sets().items():
            for role, es in d.items():
                named[f"{cid}/{role}"] = es
        assert_disjoint(named)
        return self.manifest()

    def manifest(self) -> dict:
        from ..benchmarks.evaluator_stream import pool_content_sha256
        m = {"stream_id": self.spec.stream_id, "spec_sha256": self.spec.sha256(), "blocks": {}}
        for c in self.spec.order:
            p, _ = self.pool(c)
            m["blocks"][f"{c}/train"] = {"n": len(p), "split": "train", "seeds_requested": [int(s) for s in p.seeds],
                                         "seeds_used": [int(s) for s in p.seeds_used],
                                         "content_sha256": pool_content_sha256(p), "world_id": _opaque(p)}
        for cid, d in self.eval_sets().items():
            for role, es in d.items():
                m["blocks"][f"{cid}/{role}"] = {"n": len(es), "split": es.ws.provenance["split"],
                                                "seeds_requested": [int(s) for s in es.ws.seeds],
                                                "seeds_used": es.ws.provenance["seeds_used"],
                                                "content_sha256": es.ws.content_sha256(), "set_id": es.set_id}
        m["disjoint"] = True
        atomic_write(self.dir / "manifest.json", json.dumps(m, indent=1, sort_keys=True).encode())
        return m


# ------------------------------------------------------------------------------------------------ keys
def _key(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()[:4], "little") & 0x7FFFFFFF


def phase_keys(spec: StreamSpec, seed: int, phase: int) -> tuple[int, int]:
    """(env_key, rollout_key) of a phase: a function of (stream, seed, phase) only, never of the condition."""
    return _key(spec.stream_id, seed, phase, "env"), _key(spec.stream_id, seed, phase, "rollout")


# ------------------------------------------------------------------------------------------------ the unit
class StreamRunner:
    def __init__(self, spec: StreamSpec, condition: str, seed: int, learner: str, root, make_learner=None,
                 wall_limit_s: float | None = None, workers: int = 1, keep: str = "phase_final+first_met",
                 log=print, hp_overrides: dict | None = None, roles=("acq", "ret"), argv=None):
        if condition not in TR.RUN_CONDITIONS:
            raise ValueError(f"condition {condition!r} has no training run (run conditions: {TR.RUN_CONDITIONS})")
        self.spec, self.condition, self.seed, self.kind = spec, condition, int(seed), learner
        self.root = Path(root)
        self.unit_id = f"{condition}-s{self.seed}"
        self.dir = self.root / spec.stream_id / self.unit_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log, self.wall, self.keep = log, wall_limit_s, keep
        self.worlds = StreamWorlds(spec, self.root, workers, roles=roles + (("novel",) if spec.n_novel_worlds and
                                                                           "novel" not in roles else ()), log=log)
        self.roles = tuple(roles)
        self._make = make_learner
        self.hp_overrides = hp_overrides
        self.argv = list(argv) if argv is not None else list(sys.argv)

    # ---------------------------------------------------------------- state
    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"schema": STATE_SCHEMA, "stream_id": self.spec.stream_id, "spec_sha256": self.spec.sha256(),
                "experiment_id": self.spec.experiment_id, "condition": self.condition, "seed": self.seed,
                "learner": self.kind, "replicate": self.spec.replicate, "order": list(self.spec.order),
                "status": "new", "phases": {}, "attempts": 0}

    def save_state(self, st: dict) -> None:
        st["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        st["resume_command"] = " ".join(self.argv)
        atomic_write(self.state_path, json.dumps(st, indent=1, sort_keys=True).encode(), mode=0o644)

    # ---------------------------------------------------------------- pieces
    def cfg(self):
        return self.worlds.pool(self.spec.order[0])[0].cfg

    def make_learner(self):
        if self._make is None:
            self._make = learner_factory(self.kind, self.cfg(), self.hp_overrides)
        return self._make

    def initial_checkpoint(self) -> bytes:
        f = self.dir / "initial.ckpt"
        if f.exists():
            return f.read_bytes()
        blob = self.make_learner()(self.seed).save_checkpoint()
        atomic_write(f, blob, mode=0o644)
        return blob

    def evaluator(self) -> CapabilityEvaluator:
        sets = {c: {r: es for r, es in d.items() if r in self.roles} for c, d in self.worlds.eval_sets().items()}
        return CapabilityEvaluator(self.cfg(), sets, self.make_learner(), self.seed,
                                   cache_dir=self.root / self.spec.stream_id / "chance",
                                   T=self.spec.eval_ticks, signal=self.spec.signal, roles=self.roles, log=self.log)

    def _phase_dir(self, k: int) -> Path:
        return self.dir / f"p{k}"

    def _supersede(self, k: int, st: dict) -> None:
        d = self._phase_dir(k)
        if d.exists():
            n = 1
            while (self.dir / f"p{k}.superseded-{n}").exists():
                n += 1
            os.replace(d, self.dir / f"p{k}.superseded-{n}")
            st.setdefault("superseded", []).append({"phase": k, "dir": str(self.dir / f"p{k}.superseded-{n}")})

    def _prune(self, k: int, res: dict) -> list:
        """Keep the phase-final checkpoint and the first checkpoint at which the phase's capability met CRIT-B on
        E_acq (D3 confirmation); delete the others (sha256 stay in the run record). keep="all" keeps everything."""
        if self.keep == "all":
            return []
        keep = {res["checkpoints"][-1]["path"]} if res["checkpoints"] else set()
        cid = self.spec.order[k - 1]
        if "first_met" in self.keep:
            for ev in res["evaluations"]:
                if ((ev["metrics"]["capabilities"].get(cid) or {}).get("acq") or {}).get("met"):
                    ck = next((c for c in res["checkpoints"] if c["checkpoint_id"] == ev["checkpoint_id"]), None)
                    if ck is not None:
                        keep.add(ck["path"])
                    break
        removed = []
        for c in res["checkpoints"]:
            if c["path"] and c["path"] not in keep and Path(c["path"]).exists():
                Path(c["path"]).unlink()
                removed.append({"path": c["path"], "sha256": c["checkpoint_sha256"]})
        return removed

    # ---------------------------------------------------------------- run
    def run(self) -> dict:
        from ..benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
        from ..env import VecEnv
        spec = self.spec
        st = self.load_state()
        if st["spec_sha256"] != spec.sha256():
            raise RuntimeError("the unit's state belongs to another stream specification")
        st["attempts"] = int(st.get("attempts", 0)) + 1
        st["status"] = "running"
        spec_dir = self.root / "spec"
        spec_dir.mkdir(parents=True, exist_ok=True)
        sp = spec_dir / f"{spec.stream_id}.json"
        if not sp.exists():
            atomic_write(sp, json.dumps(dict(spec.to_dict(), sha256=spec.sha256()), indent=1, sort_keys=True)
                         .encode(), mode=0o644)
        st["worlds_manifest_sha256"] = hashlib.sha256(json.dumps(self.worlds.check(), sort_keys=True).encode()) \
            .hexdigest()
        initial = self.initial_checkpoint()
        st["initial_checkpoint_sha256"] = hashlib.sha256(initial).hexdigest()
        self.save_state(st)
        make = self.make_learner()
        evaluator = self.evaluator()
        prev = None
        t_unit = time.monotonic()
        for k, cid in enumerate(spec.order, 1):
            ph = st["phases"].get(str(k))
            if ph and ph.get("status") == "completed":
                prev = None
                continue
            if k > 1 and prev is None:                       # resume: the learner at the end of phase k-1
                prev = make(self.seed)
                prev.load_checkpoint(Path(st["phases"][str(k - 1)]["final_checkpoint"]["path"]).read_bytes())
            self._supersede(k, st)
            L, info = TR.apply(self.condition, prev, make, self.seed, initial, k)
            if info.get("prior_inherited") and k > 1 and not isinstance(getattr(L, "meta", None), dict):
                # adapters that keep no accounting meta in their checkpoints (WS-WM CoreLearner): the harness's
                # prior experience comes from the unit state (the previous phase's final ledger)
                L.meta = {"experience": st["phases"][str(k - 1)].get("experience_meta")}
            elif info.get("prior_inherited") and k > 1 and L.meta.get("experience") is None:
                L.meta["experience"] = st["phases"][str(k - 1)].get("experience_meta")
            pool, _records = self.worlds.pool(cid)
            wid = _opaque(pool)
            env_key, rollout_key = phase_keys(spec, self.seed, k)
            remaining = None if self.wall is None else max(60.0, self.wall - (time.monotonic() - t_unit))
            rc = RunConfig(run_id=f"{spec.stream_id}-{self.unit_id}-p{k}", out_dir=self._phase_dir(k),
                           max_transitions=int(spec.budget), budgets=tuple(spec.targets()), chunk=spec.chunk,
                           wall_limit_s=remaining, world_id=wid, experiment_id=spec.experiment_id,
                           development=spec.development, condition=self.condition, env_key=env_key,
                           rollout_key=rollout_key, signal_mode=spec.signal,
                           world_distribution={"family": cid, "split": "train", "n_worlds": len(pool),
                                               "pool": wid, "development": True},
                           extra={"continual": {"stream_id": spec.stream_id, "replicate": spec.replicate,
                                                "phase": k, "capability": cid, "position": k,
                                                "operator": info, "spec_sha256": spec.sha256()}})
            st["phases"][str(k)] = {"status": "running", "capability": cid, "run_id": rc.run_id,
                                    "dir": str(self._phase_dir(k)), "operator": info, "world_id": wid,
                                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self.save_state(st)
            self.log(f"[unit {spec.stream_id}/{self.unit_id}] phase {k} ({cid}): {info['operator']}")
            t0 = time.monotonic()
            if L.fused_core() is not None:
                fe = VecEnv(pool.cfg, "jax", n_worlds=spec.n_world_slots, mode=spec.signal, pool=pool).functional()
                res = FusedRunner(L, fe, rc, evaluator=evaluator).run()
            else:
                env = VecEnv(pool.cfg, "jax", n_worlds=spec.n_world_slots, mode=spec.signal, pool=pool)
                res = ObjectRunner(L, env, rc, evaluator=evaluator).run()
            completed = res["termination_reason"] == "budget_reached"
            fin = res["checkpoints"][-1]
            removed = self._prune(k, res)
            st["phases"][str(k)].update(
                status="completed" if completed else "truncated", termination_reason=res["termination_reason"],
                wall_s=time.monotonic() - t0, record=res["record"],
                final_checkpoint={"path": fin["path"], "sha256": fin["checkpoint_sha256"],
                                  "agent_environment_transitions": fin["agent_environment_transitions"],
                                  "lifetime_transitions": fin["lifetime_transitions"]},
                experience=res["experience"], compute=res["compute"], pruned=removed,
                experience_meta={"lifetime": res["experience"]["lifetime"], "worlds": res["experience"]["worlds"],
                                 "pretraining": res["experience"]["pretraining"]},
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            self.save_state(st)
            if not completed:
                st["status"] = "truncated"
                self.save_state(st)
                self.log(f"[unit {spec.stream_id}/{self.unit_id}] phase {k} truncated ({res['termination_reason']});"
                         " the stream stops here (protocol 2.3)")
                return st
            prev = L
        st["status"] = "completed"
        self.save_state(st)
        return st


def run_units(specs, conditions, seeds, learner: str, root, log=print, **kw) -> list:
    out = []
    for spec in specs:
        for seed in seeds:
            for cond in conditions:
                out.append(StreamRunner(spec, cond, seed, learner, root, log=log, **kw).run())
    return out


def cleanup_unit(root, stream_id: str, unit_id: str) -> None:
    """Remove a unit's directory (tests and failed development attempts only)."""
    shutil.rmtree(Path(root) / stream_id / unit_id, ignore_errors=True)
