"""The Mode B persistent Universe runner (docs/UNIVERSE_MODE_B.md sections 5, 7, 10, 11).

    u = Universe.create(dir, spec)        # resolves the world (gen / gen.disc), writes universe.json
    u = Universe.open(dir)                # an existing universe (resume after a crash or a pause)
    status = u.run(until_tick=..., wall_limit_s=..., disk_cap_bytes=...)   # "paused" at the target, or a stop reason
    u.finish()                            # run_end in the run record (the universe can still be reopened and read)
    u.close()

Layout of a universe directory (everything here is HARNESS / EVALUATOR side; a learner never opens it):

    universe.json                  declared spec (+ sha256 identity), world provenance, created_utc
    universe_state.json            atomic: tick, last checkpoint sha, history digest, status, totals, resume command
    store/                         kernel run store; the main line is run "main" (packed actions, checkpoints)
    telemetry/run_record.jsonl     crucible6.run_record v2 (run_start, progress per epoch, checkpoint, run_end)
    telemetry/universe_epochs.jsonl  one evaluator line per epoch (telemetry.EpochStats)
    telemetry/artifact_lineage.jsonl archived lineage of artifacts / records that no longer exist
    evaluator/world_record.json    a family world's hidden mechanism record (family source only)
    branches/                      evaluator-side counterfactual branch store (universe.branch)
    pruned_learner_blobs.jsonl     learner blobs of intermediate checkpoints deleted under the retention rule

The main line is driven by kernel.runner.run in segments of `checkpoint_every` ticks: each segment resumes from the
last joint checkpoint (kernel.store.resume) and ends with one, so a killed process is resumed by re-invoking the same
command and continues bit-identically. Telemetry is written only after a segment's checkpoint is committed and is
deduplicated by tick. No world edit ever happens on the main line: every state change comes from the transition.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from ..env.observe import observe
from ..env.public import cell_solid, public_params, sensing_v3
from ..env.signals import signal
from ..kernel import runner as kernel_runner
from ..kernel.store import RunStore, atomic_write, code_commit
from ..telemetry import schema as TS
from ..telemetry.writer import RunRecordWriter, compute_block
from .accounting import Accounting
from .codec import ActionCodec, make_step
from .population import Population
from .spec import UniverseSpec, resolve_world, world_config
from .telemetry import EpochStats

UNIVERSE_FORMAT = "crucible6.universe/1"
STATE_FORMAT = "crucible6.universe.state/1"
BLOB_MAGIC = b"C6UB1\n"
MAIN = "main"
STOP_STATUSES = ("paused", "wall_limit", "disk_cap", "disk_reserve")


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _h32(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little") & 0x7FFFFFFF


def acting_seed(learner_seed: int, tick: int) -> int:
    """The opaque acting seed of tick `tick` (harness side; minds never receive the tick itself)."""
    return _h32(f"crucible6/universe/act/{int(learner_seed)}/{int(tick)}")


def mind_seed(learner_seed: int, mind_id: int) -> int:
    return _h32(f"crucible6/universe/mind/{int(learner_seed)}/{int(mind_id)}")


def pack_blob(sections: dict) -> bytes:
    """Deterministic container of named byte sections (the kernel store's opaque learner blob)."""
    names = sorted(sections)
    head = {"format": "crucible6.universe.blob/1",
            "sections": [[n, len(sections[n]), hashlib.sha256(sections[n]).hexdigest()] for n in names]}
    hb = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
    return BLOB_MAGIC + len(hb).to_bytes(8, "little") + hb + b"".join(sections[n] for n in names)


def unpack_blob(data: bytes) -> dict:
    if not data.startswith(BLOB_MAGIC):
        raise ValueError("not a universe checkpoint blob")
    off = len(BLOB_MAGIC)
    n = int.from_bytes(data[off:off + 8], "little")
    off += 8
    head = json.loads(data[off:off + n].decode())
    off += n
    out = {}
    for name, size, sha in head["sections"]:
        b = data[off:off + size]
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"blob section {name} does not match its hash")
        out[name] = b
        off += size
    if off != len(data):
        raise ValueError("trailing bytes in a universe blob")
    return out


def world_observation(cfg, params, state, pp=None) -> dict:
    """WORLD SIDE: the packed v5 observation {"grid": f32[A, V, V, C], "vec": f32[A, D]} of every slot, computed
    exactly as VecEnv does (env.observe on public params, with the simulator-side v3 sensing input or the solidity
    map). Only this output reaches the minds."""
    pp = public_params(params) if pp is None else pp
    if getattr(cfg, "m3", None) is not None:
        o = observe(np, cfg, pp, state, sensing=sensing_v3(cfg, params, state))
    else:
        o = observe(np, cfg, pp, state, solid=cell_solid(np, cfg, params, state))
    return {"grid": np.asarray(o["grid"], np.float32), "vec": np.asarray(o["vec"], np.float32)}


def transition_flags(state, new_state, events):
    """(valid, done, born, died) per slot for one tick (VecEnv v3 semantics without a horizon): valid = alive at the
    start; done = died this tick or born this tick (the newborn's first action then has first = True)."""
    valid = np.asarray(state["agent_alive"]) > 0
    alive1 = np.asarray(new_state["agent_alive"]) > 0
    born = (np.asarray(events["born"]) > 0) if "born" in events else np.zeros_like(valid)
    died = np.asarray(events["died"]) > 0
    return valid, (valid & ~alive1) | born, born, died


def dir_bytes(path) -> int:
    total = 0
    for dp, _dn, fn in os.walk(path):
        for f in fn:
            try:
                total += os.lstat(os.path.join(dp, f)).st_size
            except FileNotFoundError:
                pass
    return total


def _last_jsonl_value(path: Path, key: str):
    if not path.exists():
        return None
    last = None
    with open(path, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                last = json.loads(line).get(key, last)
            except json.JSONDecodeError:              # a torn final line (crash mid-write) is ignored
                continue
    return last


class Universe:
    def __init__(self, root, spec: UniverseSpec, cfg, params, state0, world_info: dict, hooks=None):
        self.root = Path(root)
        self.spec = spec
        self.cfg, self.params = cfg, params
        self.state0 = state0
        self.world_info = {k: v for k, v in world_info.items() if k != "record"}
        self.spec_sha = spec.sha256()
        self.run_id = f"persist-{self.spec_sha[:12]}"
        self.codec = ActionCodec(cfg)
        self.step_fn = make_step(cfg, spec.backend)
        self.v3 = getattr(cfg, "m3", None) is not None
        self.pp = public_params(params)
        self.hp = spec.ppo_hparams()
        self.pop = Population(cfg, spec.slots, spec.learner_seed, hp=self.hp)
        self.acct = Accounting(spec.slots, spec.newborn)
        self.store = RunStore(self.root / "store", MAIN)
        started = self.store.exists() and self.store.start_tick is not None
        s0 = state0 if state0 is not None else self.store.load(self.store.lineage_checkpoints()[0]["state_sha"])
        self.stats = EpochStats(cfg, params, s0, spec.epoch_ticks, newborn=spec.newborn, hooks=hooks)
        self.first = np.ones(cfg.n_agents, bool)
        self._obs_cache: tuple | None = None
        self.tel = self.root / "telemetry"
        self.tel.mkdir(parents=True, exist_ok=True)
        self.writer: RunRecordWriter | None = None
        self.t_open = time.monotonic()
        self.tick = int(self.store.latest_checkpoint()["tick"]) if started else 0
        self.sha = self.store.latest_checkpoint()["state_sha"] if started else None
        self.segments = 0
        self.resume_command = None
        self.finished = False
        self._rr_last = {"progress": None, "checkpoint": None}

    # ------------------------------------------------------------------ construction
    @classmethod
    def create(cls, root, spec: UniverseSpec, hooks=None) -> "Universe":
        root = Path(root)
        if (root / "universe.json").exists():
            raise FileExistsError(f"a universe already exists at {root}")
        spec.check(world_config(spec))
        cfg, params, state0, info = resolve_world(spec)
        spec.check(cfg)
        root.mkdir(parents=True, exist_ok=True)
        if info.get("record") is not None:
            (root / "evaluator").mkdir(exist_ok=True)
            from ..gen.disc import common
            atomic_write(root / "evaluator" / "world_record.json",
                         json.dumps(info["record"], sort_keys=True, default=common._jsonable).encode())
        doc = {"format": UNIVERSE_FORMAT, "spec": spec.to_dict(), "spec_sha256": spec.sha256(),
               "world": {k: v for k, v in info.items() if k != "record"}, "created_utc": _utc(),
               "code": code_commit(), "design": "docs/UNIVERSE_MODE_B.md"}
        atomic_write(root / "universe.json", json.dumps(doc, sort_keys=True, indent=1).encode())
        u = cls(root, spec, cfg, params, state0, info, hooks=hooks)
        u._open_writer()
        u._write_state("created")
        return u

    @classmethod
    def open(cls, root, hooks=None) -> "Universe":
        root = Path(root)
        doc = json.loads((root / "universe.json").read_text())
        if doc.get("format") != UNIVERSE_FORMAT:
            raise ValueError(f"{root} is not a universe directory")
        spec = UniverseSpec.from_json(json.dumps(doc["spec"]))
        if spec.sha256() != doc["spec_sha256"]:
            raise ValueError("universe.json spec does not match its recorded identity")
        store = RunStore(root / "store", MAIN)
        if store.exists() and store.start_tick is not None:
            cfg, params, state0 = store.cfg, store.params, None
            info = doc["world"]
        else:                                             # created but never checkpointed: regenerate (deterministic)
            cfg, params, state0, info = resolve_world(spec)
        store.close()
        spec.check(cfg)
        u = cls(root, spec, cfg, params, state0, info, hooks=hooks)
        u._open_writer()
        if state0 is None:                                # restore the last joint checkpoint (kernel resume rule)
            rp = u.store.resume()
            u.tick, u.sha = int(rp.tick), rp.sha
            u._load(rp.learner_state)
        return u

    # ------------------------------------------------------------------ world side: observations
    def world_obs(self, state) -> dict:
        return world_observation(self.cfg, self.params, state, self.pp)

    def _obs_for(self, state) -> dict:
        t = int(state["tick"])
        if self._obs_cache is not None and self._obs_cache[0] == t:
            return self._obs_cache[1]
        obs = self.world_obs(state)
        self._obs_cache = (t, obs)
        return obs

    # ------------------------------------------------------------------ the per-tick loop (kernel.runner hooks)
    def _policy(self, state):
        t = int(state["tick"])
        a, u = self.pop.act(self._obs_for(state), self.first, acting_seed(self.spec.learner_seed, t))
        return self.codec.encode(a, u if self.codec.B else None)

    def _on_step(self, state, packed, new_state, events):
        t1 = int(new_state["tick"])
        valid, done, born, died = transition_flags(state, new_state, events)
        reward = np.asarray(signal(np, self.cfg, self.spec.signal, state, new_state), np.float32)
        obs1 = self.world_obs(new_state)
        self._obs_cache = (t1, obs1)
        report = self.pop.observe(reward, done, valid, obs1, done)
        self.first = done.copy()
        if report is not None:
            self.acct.record_update(report)
            self.stats.learner_update(report)
        self.acct.tick(t1, valid, born, died)
        self.stats.on_tick(state, new_state, events, valid, born, died, list(self.acct.slot_mind))
        for s in np.flatnonzero(born):
            old = self.acct.slot_mind[int(s)]
            new = self.acct.birth(int(s), t1)
            if new is not None:                           # newcomer: a fresh mind in this slot (declared condition)
                self.stats.retire(old)
                dropped = self.pop.replace(int(s), mind_seed(self.spec.learner_seed, new))
                self.acct.record_discard(old, dropped)
        if t1 % self.spec.epoch_ticks == 0:
            self.stats.end_epoch(new_state, self.acct, extra={"condition": self.spec.condition,
                                                              "universe": self.run_id})

    def _save(self) -> bytes:
        harness = json.dumps({"format": "crucible6.universe.harness/1", "first": self.first.astype(int).tolist(),
                              "accounting": self.acct.to_json()}, sort_keys=True, separators=(",", ":")).encode()
        return pack_blob({"learner": self.pop.save(), "harness": harness, "evaluator": self.stats.to_bytes()})

    def _load(self, data: bytes) -> None:
        sec = unpack_blob(bytes(data))
        self.pop.load(sec["learner"])
        h = json.loads(sec["harness"].decode())
        self.first = np.asarray(h["first"], bool)
        self.acct = Accounting.from_json(h["accounting"])
        self.stats.load_bytes(sec["evaluator"])
        self._obs_cache = None
        self._flush_outboxes()

    # ------------------------------------------------------------------ running
    def run(self, until_tick: int, wall_limit_s: float | None = None, disk_cap_bytes: int | None = None,
            min_free_bytes: int | None = None) -> str:
        until = int(until_tick)
        if self.finished:
            raise RuntimeError("this universe was finished (run_end written); open it for reading or branching only")
        if until % self.spec.rollout or until % self.spec.epoch_ticks:
            raise ValueError("until_tick must be a multiple of rollout and epoch_ticks (update / epoch boundaries)")
        t0 = time.monotonic()
        status = "running"
        self._write_state(status)
        try:
            while True:
                if self.tick >= until:
                    status = "paused"
                    break
                ce = self.spec.checkpoint_every
                target = min(until, (self.tick // ce + 1) * ce)
                seg0 = time.monotonic()
                res = kernel_runner.run(
                    self.cfg, int(self.spec.world["seed"]), self._policy, target, self.store, checkpoint_every=ce,
                    trace_level=self.spec.trace_level, step_fn=self.step_fn, params=self.params, state0=self.state0,
                    chunk_ticks=self.spec.chunk_ticks, save_learner=self._save, load_learner=self._load,
                    on_step=self._on_step, meta=self._meta())
                self.tick, self.sha = int(res.tick), res.sha
                self.segments += 1
                self._flush_outboxes()
                self._checkpoint_record(res)
                self._prune()
                self._write_state("running")
                seg = time.monotonic() - seg0
                if self.tick >= until:
                    status = "paused"
                    break
                if wall_limit_s is not None and (time.monotonic() - t0) + seg > float(wall_limit_s):
                    status = "wall_limit"
                    break
                if disk_cap_bytes is not None and dir_bytes(self.root) > int(disk_cap_bytes):
                    status = "disk_cap"
                    break
                if min_free_bytes is not None and shutil.disk_usage(self.root).free < int(min_free_bytes):
                    status = "disk_reserve"
                    break
        except BaseException as e:
            status = "killed" if isinstance(e, KeyboardInterrupt) else "failed"
            try:
                w = self._open_writer()
                if w is not None:
                    w.write("failure", error=f"{type(e).__name__}: {e}", kind="crash" if status == "failed"
                            else "killed", fatal=True, experience=self._experience(),
                            compute=compute_block(self.t_open))
            except Exception:                                # noqa: BLE001 (never mask the original error)
                pass
            raise
        finally:
            self._write_state(status)
        return status

    def finish(self, reason: str = "target reached") -> None:
        """Close the run record with run_end (status completed). The universe stays readable and branchable."""
        w = self._open_writer()
        if w is None:
            raise RuntimeError("this universe was already finished")
        w.write("run_end", termination_reason=reason, status="completed", experience=self._experience(),
                compute=compute_block(self.t_open), evidence_paths=[str(self.tel / "universe_epochs.jsonl")])
        w.close()
        self.writer, self.finished = None, True
        self._write_state("completed")

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ telemetry
    def _meta(self) -> dict:
        return {"universe": {"format": UNIVERSE_FORMAT, "spec_sha256": self.spec_sha, "condition": self.spec.condition,
                             "newborn": self.spec.newborn, "slots": list(self.spec.slots),
                             "signal": self.spec.signal, "world": self.world_info}}

    def _experience(self) -> dict:
        run = self.acct.step_counters()
        return TS.experience_block(run=run, world_id=f"universe:{self.run_id}")

    def _open_writer(self) -> RunRecordWriter | None:
        if self.writer is not None or self.finished:
            return self.writer
        path = self.tel / "run_record.jsonl"
        exists = path.exists() and path.stat().st_size > 0
        if exists:
            from ..telemetry.loader import load_run
            run = load_run(path)
            if run.end is not None:                        # a finished universe is read-only for telemetry
                self.finished = True
                return None
            for rec in run.lines:
                rt = rec.get("record_type")
                tick = (rec.get("training_metrics") or {}).get("end_tick") if rt == "progress" else \
                    (rec.get("universe") or {}).get("tick") if rt == "checkpoint" else None
                if tick is not None and rt in self._rr_last:
                    self._rr_last[rt] = max(tick, self._rr_last[rt] or -1)
        self.writer = RunRecordWriter(path, self.run_id, resume=exists)
        if not exists:
            self._run_start()
        return self.writer

    def _run_start(self) -> None:
        cc = code_commit()
        desc = self.pop.describe()
        arch = {"learner": "mode_b_population", "contract_version": "crucible6.learner/v5",
                "declared_priors": desc, "parameter_count": (desc.get("ppo") or {}).get("parameter_count", 0),
                "external_memory": None, "training_mechanisms": ["factorised recurrent PPO per independent mind "
                                                                 "(learn.pop.PopLearner)"] if self.pop.ppo_slots else [],
                "compute_counters": {k: None for k in ("training_flops", "planning_flops", "inference_flops")},
                "capabilities": [], "trains": bool(self.pop.ppo_slots)}
        kinds = {k: list(self.spec.slots).count(k) for k in sorted(set(self.spec.slots))}
        label = "+".join(f"{n}{k}" for k, n in kinds.items())
        self.writer.write(
            "run_start", path="universe", architecture=arch, learner=f"mode_b:{label}",
            learner_seed=int(self.spec.learner_seed),
            configuration={"universe_spec": self.spec.to_dict(), "spec_sha256": self.spec_sha},
            run_config={"run_id": self.run_id, "world_id": f"universe:{self.run_id}",
                        "world_distribution": {"family": f"mode_b:{self.spec.world['source']}", "split": "development",
                                               "n_worlds": 1, "seeds": [int(self.spec.world["seed"])]},
                        "signal_mode": self.spec.signal, "horizon": None, "development": True,
                        "experiment_id": self.spec.experiment_id or f"PERSIST-{self.spec_sha[:8]}",
                        "condition": self.spec.condition, "newborn": self.spec.newborn,
                        "rollout": self.spec.rollout, "epoch_ticks": self.spec.epoch_ticks,
                        "checkpoint_every": self.spec.checkpoint_every, "mode": "B (persistent, never reset)"},
            environment={"world_config": json.loads(self.cfg.to_json()), "backend": self.spec.backend,
                         "schema_version": int(self.cfg.schema_version), "world": self.world_info},
            budget_targets=[], experience_prior=None, pretraining=None, not_measured=TS.not_measured_block(),
            not_measured_status=TS.NOT_MEASURED_STATUS, source_commit=cc.get("commit"),
            worktree_dirty=cc.get("dirty"), phase=self.spec.phase, track=self.spec.track,
            condition=self.spec.condition, discovery_protocol=False,
            experiment_id=self.spec.experiment_id or f"PERSIST-{self.spec_sha[:8]}")

    def _flush_outboxes(self) -> None:
        """Write the finished epoch lines and archived lineage (deduplicated by tick), then clear the outboxes."""
        ep_path = self.tel / "universe_epochs.jsonl"
        last = _last_jsonl_value(ep_path, "end_tick")
        new = [ln for ln in self.stats.outbox if last is None or ln["end_tick"] > last]
        if new:
            with open(ep_path, "a") as f:
                for ln in new:
                    f.write(json.dumps(TS.encode_nonfinite(ln), sort_keys=True, default=TS.json_default) + "\n")
                f.flush()
                os.fsync(f.fileno())
        lin_path = self.tel / "artifact_lineage.jsonl"
        last_l = _last_jsonl_value(lin_path, "archived_tick")
        newl = [ln for ln in self.stats.lineage_outbox if last_l is None or ln["archived_tick"] > last_l]
        if newl:
            with open(lin_path, "a") as f:
                for ln in newl:
                    f.write(json.dumps(ln, sort_keys=True, default=TS.json_default) + "\n")
                f.flush()
                os.fsync(f.fileno())
        w = self._open_writer()
        for ln in (self.stats.outbox if w is not None else ()):
            if self._rr_last["progress"] is not None and ln["end_tick"] <= self._rr_last["progress"]:
                continue
            tm = {"end_tick": ln["end_tick"], "epoch": ln["epoch"], **{
                f"world/{k}": v for k, v in (
                    ("alive_mean", ln["population"]["alive_mean"]), ("births", ln["population"]["births"]),
                    ("deaths", ln["population"]["deaths"]),
                    ("reactions_spontaneous", ln["reactions"]["spontaneous"]),
                    ("reactions_agent", ln["reactions"]["agent_catalysed"]),
                    ("symbols_sent", ln["communication"]["symbols_sent"]),
                    ("matter_displaced_l1", ln["modification"]["matter_displaced_l1"]),
                    ("artifacts_live", (ln.get("artifacts") or {}).get("live")),
                    ("record_cells", ln["inscriptions"].get("record_cells")),
                    ("marked_cells", ln["inscriptions"].get("marked_cells")))},
                **{f"learner/{k}": v for k, v in ln["learners"]["metrics_mean"].items()},
                "learner/updates": ln["learners"]["updates"]}
            exp = TS.experience_block(run=ln["experience"]["cumulative"]["step_counters"],
                                      world_id=f"universe:{self.run_id}")
            w.write("progress", training_metrics=tm, experience=exp, compute=compute_block(self.t_open),
                    phase_id=f"epoch-{ln['epoch']}")
            self._rr_last["progress"] = ln["end_tick"]
        self.stats.outbox = []
        self.stats.lineage_outbox = []

    def _checkpoint_record(self, res) -> None:
        if self._rr_last["checkpoint"] is not None and self.tick <= self._rr_last["checkpoint"]:
            return
        rec = self.store.latest_checkpoint()
        w = self._open_writer()
        if w is None:
            return
        w.write(
            "checkpoint", agent_environment_transitions=self.acct.active, checkpoint_sha256=rec["state_sha"],
            lifetime_transitions=self.acct.active, learner_updates=self.acct.population()["all"]["updates"],
            bytes=rec.get("learner_size"), path=str(self.store.run_dir()), experience=self._experience(),
            compute=compute_block(self.t_open), checkpoint_id=f"tick-{self.tick}",
            parameter_count=(self.pop.describe().get("ppo") or {}).get("parameter_count"),
            universe={"tick": self.tick, "learner_sha": rec.get("learner_sha"), "history_digest": res.history_digest})
        self._rr_last["checkpoint"] = self.tick

    # ------------------------------------------------------------------ retention and state file
    def _prune(self) -> None:
        every = int(self.spec.keep_every_ticks)
        if every <= 0:
            return
        ckpts = sorted(self.store.checkpoints(), key=lambda r: int(r["tick"]))
        keep_ticks = {int(r["tick"]) for r in ckpts[-int(self.spec.keep_last):]} | {int(ckpts[0]["tick"])}
        keep_ticks |= {int(r["tick"]) for r in ckpts if int(r["tick"]) % every == 0}
        keep_sha = {r.get("learner_sha") for r in ckpts if int(r["tick"]) in keep_ticks}
        log = self.root / "pruned_learner_blobs.jsonl"
        for r in ckpts:
            sha = r.get("learner_sha")
            if not sha or int(r["tick"]) in keep_ticks or sha in keep_sha:
                continue
            p = self.store.blob_path(sha, ".lrn")
            if not p.exists():
                continue
            size = p.stat().st_size
            with open(log, "a") as f:
                f.write(json.dumps({"tick": int(r["tick"]), "learner_sha256": sha, "bytes": size,
                                    "pruned_utc": _utc()}, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            p.unlink()

    def _write_state(self, status: str) -> None:
        latest = self.store.latest_checkpoint() if self.store.exists() and self.store.start_tick is not None else None
        doc = {"format": STATE_FORMAT, "universe": self.run_id, "spec_sha256": self.spec_sha, "status": status,
               "tick": self.tick, "checkpoint_sha": None if latest is None else latest["state_sha"],
               "learner_sha": None if latest is None else latest.get("learner_sha"),
               "history_digest": self.store.history_digest if latest is not None else None,
               "segments_this_process": self.segments, "process_wall_s": round(time.monotonic() - self.t_open, 3),
               "process_cpu_s": round(sum(os.times()[:2]), 3), "updated_utc": _utc(),
               "experience": self.acct.step_counters(), "resume_command": self.resume_command}
        atomic_write(self.root / "universe_state.json", json.dumps(doc, sort_keys=True, indent=1).encode())


__all__ = ["Universe", "acting_seed", "mind_seed", "pack_blob", "unpack_blob", "world_observation",
           "transition_flags", "MAIN"]
