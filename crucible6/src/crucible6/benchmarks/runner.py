"""Unified batched training harness (directive Part III section 6; contract v5 sections 5-7).

    cfg_run = RunConfig(run_id=..., out_dir=..., max_transitions=10**6, world_id=...)
    result = FusedRunner(learner, fe_train, cfg_run, evaluator=FrozenEvaluator(fe_eval, make_learner)).run()
    result = ObjectRunner(learner, env, cfg_run).run()          # learners without a fused core

The conceptual loop of section 6 (observe, act, step, observe(transition), update, account, checkpoint, evaluate)
runs batched:

* FusedRunner (learners with `fused_core()`): one jitted call advances every actor of every world by `chunk`
  rollouts of T steps. A training core runs inside learn.train.FusedTrainer itself (the same compiled rollout + update,
  so the numerics are those of the existing path bit for bit); a non-training core runs a rollout-only scan built
  from learn.train.make_rollout. No per-action Python.
* ObjectRunner (any v5 Learner): one batched act / observe / update call per environment step for all actors.
* Optional evaluator-side event stream (WS-DX / WS-FAM; `evaluator_stream=env.experience.EvaluatorStream(...)` with
  VecEnv(..., evaluator_events=...)): per-tick provenance leaves the environment in info["ev"] and is written to an
  evaluator-private directory; it never enters a learner batch or input (tests/test_v5_evaluator_stream.py).

Between jitted calls the harness accounts exactly (benchmarks.step_accounting): active transitions only (FusedTrainer
reports valid_frac = n_valid / (T x N) in float32, from which n_valid is recovered exactly for T x N < 2^22;
the rollout-only scan returns the integer count), environment ticks, episodes, gradient updates, replayed
transitions, FLOP estimates (benchmarks.compute_accounting), CPU / GPU / wall time and peak RSS.

Checkpoints are taken at the log-spaced cumulative real-transition budgets 1e3, 3e3, ..., 1e8 (cut to max_transitions
and, with a wall limit, to the throughput measured after warm-up): at the first chunk boundary whose cumulative count
reaches a target (the exact count is recorded; one checkpoint serves every target reached in the same chunk), plus
the initial state (0 transitions) and the final state. Each checkpoint is evaluated by the frozen evaluator, if given
(FrozenEvaluator): a FRESH learner per rollout, loaded from the checkpoint bytes and acting through FrozenView
(evaluation mode: act / observe update episode state only; object path) or a jitted rollout given only the policy
params (fused path); its knowledge_state() must be byte-identical afterwards, so evaluation can change neither weights,
optimiser nor memory. Evaluation transitions are counted separately. k-episode same-world trials come from the
environment (VecEnv trial_episodes); the object path calls learner.reset_trial_state at trial ends.

Every run writes an append-only, hash-chained JSONL run record (step_accounting.RunRecordWriter).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..env.capabilities import action_space
from ..env.experience import EpisodeClock, split_step
from ..env.observation import ObservationLayout
from ..learners.interface import EvaluationViolation, FrozenView, UpdateBudget, validate_architecture_description
from .compute_accounting import ComputeMeter, estimate_flops
from ..telemetry import RunRecordWriter, not_measured_block
from .step_accounting import LOG_BUDGETS, ExperienceLedger, budget_schedule, cut_to_throughput

F32 = jnp.float32


@dataclass
class RunConfig:
    run_id: str
    out_dir: str | os.PathLike
    max_transitions: int
    budgets: tuple = LOG_BUDGETS
    chunk: int = 1                         # rollouts (and updates) per jitted call
    rollout_steps: int | None = None       # T; default: the core's hp.n_steps, else 64
    wall_limit_s: float | None = None      # cut the schedule to the measured throughput within this wall time
    warmup_chunks: int = 2                 # chunks before the throughput is measured (the first one compiles)
    progress_every_s: float = 60.0
    keep_checkpoints: bool = True          # write checkpoint bytes under out_dir/checkpoints (always hashed)
    world_id: str = "unspecified"
    world_distribution: dict = field(default_factory=dict)
    signal_mode: str | None = None
    horizon: int | None = None
    development: bool = True               # development runs are labelled; confirmatory runs need a registry entry
    experiment_id: str | None = None       # REQUIRED (lead, 2026-12-08): the Observatory groups runs by it
    registry_entry: str | None = None      # EXPERIMENT_REGISTRY.json entry; required for a confirmatory run
    env_key: int = 0
    rollout_key: int = 1
    update_budget: UpdateBudget | None = None     # object path: the budget handed to learner.update each step
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.experiment_id or not isinstance(self.experiment_id, str):
            raise ValueError("RunConfig.experiment_id is required (a string; the Observatory groups runs by it)")
        if not self.development and not self.registry_entry:
            raise ValueError("a confirmatory run (development=False) needs registry_entry")

    @property
    def phase(self) -> str:
        return "development" if self.development else "confirmatory"

    def describe(self) -> dict:
        d = {k: getattr(self, k) for k in ("run_id", "max_transitions", "chunk", "rollout_steps", "wall_limit_s",
                                           "warmup_chunks", "keep_checkpoints", "world_id", "world_distribution",
                                           "signal_mode", "horizon", "development", "experiment_id",
                                           "registry_entry", "env_key",
                                           "rollout_key", "extra")}
        d["budgets"] = [int(b) for b in self.budgets]
        d["out_dir"] = str(self.out_dir)
        d["update_budget"] = None if self.update_budget is None else vars(self.update_budget)
        return d


# ------------------------------------------------------------------------------------------------ provenance
def _git(*args) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def provenance() -> dict:
    status = _git("status", "--porcelain", "--", ".")
    import flax
    import optax
    model = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"source_commit": _git("rev-parse", "HEAD"), "worktree_dirty": None if status is None else bool(status),
            "versions": {"python": sys.version.split()[0], "jax": jax.__version__, "flax": flax.__version__,
                         "optax": optax.__version__, "numpy": np.__version__},
            "hardware": {"cpu_model": model, "affinity": sorted(os.sched_getaffinity(0)), "host": platform.node(),
                         "jax_devices": [str(d) for d in jax.devices()], "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
                         "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                         "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                         "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS")}}


def _config_json(cfg):
    return json.loads(cfg.to_json()) if hasattr(cfg, "to_json") else {
        "obs_shapes": {k: list(v) for k, v in cfg.obs_shapes.items()}, "n_actions": int(cfg.n_actions)}


# ------------------------------------------------------------------------------------------------ frozen evaluation
STAT_KEYS = ("ep_return", "ep_len", "ep_energy_net", "ep_energy_in", "ep_react_ok", "ep_chem_net")


def make_eval_rollout(fe, core, n_steps: int):
    """jit(params, env_key, key) -> per-step evaluator arrays of one rollout of n_steps over every actor of every
    eval world slot (ep_done, ep_* statistics, valid [T, B, A]; trial_done, trial_episode [T, B] with trials). Built
    from learn.train.make_rollout; reduced on the host by first_trial_metrics."""
    from ..learn.train import make_rollout
    N = fe.n_worlds * fe.n_agents
    rollout = make_rollout(fe, core, n_steps, keep_obs=False)

    def run(params, env_key, key):
        env_state, obs = fe.reset(env_key)
        carry = (env_state, obs, jnp.ones((N,), bool), core.initial_hidden(N), key)
        _, tr = rollout(params, carry)
        info = tr["info"]
        out = {k: v for k, v in info.items() if k in STAT_KEYS + ("ep_done", "valid", "trial_done", "trial_episode")}
        return out

    return jax.jit(run)


def first_trial_metrics(steps: dict, trial_episodes: int) -> dict:
    """Host reduction of per-step evaluator arrays ([T, B, A], trial arrays [T, B]): means of every ep_* statistic
    over the episodes of each world slot's FIRST trial (k = 1: each agent slot's first episode, the rule of
    learn.train.make_evaluator), overall and per episode index within the trial; counts of executed active
    transitions."""
    ended = np.asarray(steps["ep_done"], bool)
    K = int(trial_episodes)
    if K > 1:
        tdone = np.asarray(steps["trial_done"], bool)
        tep = np.asarray(steps["trial_episode"])
        before = np.cumsum(tdone, axis=0) - tdone                      # trials completed before this step
        sel = [ended & ((before == 0) & (tep == j))[..., None] for j in range(K)]
    else:
        seen = np.cumsum(ended, axis=0)
        sel = [ended & (seen == 1)]
    allsel = np.any(np.stack(sel), axis=0)

    def means(m):
        c = int(m.sum())
        return dict({k: (float(np.asarray(steps[k], np.float64)[m].mean()) if c else None) for k in STAT_KEYS
                     if k in steps}, episodes=c)

    out = means(allsel)
    out["first_episodes"] = out.pop("episodes")
    if K > 1:
        out["by_trial_episode"] = [means(m) for m in sel]
    out["n_active"] = int(np.asarray(steps["valid"], bool).sum())
    return out


class FrozenEvaluator:
    """Frozen-checkpoint evaluation hook (Part III 12; lead ruling of 2026-12-08). For every evaluation rollout a
    FRESH learner is built by `make_learner()`, loaded from the checkpoint bytes and wrapped in FrozenView
    (evaluation mode). Its knowledge_state() must be byte-identical after the rollout (EvaluationViolation
    otherwise), so evaluation can neither change weights, optimiser or memory nor insert into buffers, and nothing
    persists across rollouts or flows back into training.

    path: "fused" (a jitted rollout given only the policy params of the learner's fused core; all episode state is
    the core's recurrent state), "object" (FrozenView act / observe / reset_episode_state / reset_trial_state per
    step: the learner receives the declared reward and episode flags exactly as in training), or "auto" (fused when
    the learner has a fused core). With k-episode trials (fe_eval.trial_episodes = k) the default rollout is
    k x horizon steps and metrics cover each world slot's first trial. Object-path rollouts sample with the learner's
    own RNG from the checkpoint, so n_episodes > 1 repeats are identical there (refused)."""

    def __init__(self, fe_eval, make_learner, n_steps: int | None = None, n_episodes: int = 1, env_seed: int = 0,
                 key_seed: int = 12_345, eval_set_id: str = "unspecified", path: str = "auto"):
        if path not in ("auto", "fused", "object"):
            raise ValueError("path must be auto, fused or object")
        self.fe, self.make_learner = fe_eval, make_learner
        self.K = int(getattr(fe_eval, "trial_episodes", 1) or 1)
        self.n_steps = int(n_steps or fe_eval.horizon * self.K)
        self.n_episodes, self.env_seed, self.key_seed = int(n_episodes), int(env_seed), int(key_seed)
        self.eval_set_id, self.path = eval_set_id, path
        self._fn = {}
        self._env = None

    def _fresh(self, checkpoint: bytes):
        learner = self.make_learner()
        learner.load_checkpoint(checkpoint)
        return learner, learner.knowledge_state()

    def _check(self, learner, before: bytes, view) -> None:
        after = learner.knowledge_state()
        view.close()
        if after != before:
            raise EvaluationViolation("knowledge state (weights, optimiser, memory, buffers) changed during evaluation")

    def __call__(self, checkpoint: bytes) -> dict:
        sha = hashlib.sha256(checkpoint).hexdigest()
        rows, used = [], None
        for e in range(self.n_episodes):
            learner, before = self._fresh(checkpoint)
            view = FrozenView(learner)
            core = view.fused_core()
            path = self.path if self.path != "auto" else ("fused" if core is not None else "object")
            if path == "fused":
                if core is None:
                    raise ValueError(f"{learner.name} has no fused core")
                key = (type(core).__name__, json.dumps(core.hparams(), sort_keys=True))
                if key not in self._fn:
                    self._fn[key] = make_eval_rollout(self.fe, core, self.n_steps)
                steps = jax.device_get(self._fn[key](core.policy_params(learner.state),
                                                     jax.random.PRNGKey(self.env_seed),
                                                     jax.random.PRNGKey(self.key_seed + e)))
            else:
                if self.n_episodes > 1:
                    raise ValueError("object-path evaluation repeats would be identical (learner-owned RNG); "
                                     "use n_episodes = 1")
                steps = self._object_rollout(view, learner)
            self._check(learner, before, view)
            rows.append(first_trial_metrics(steps, self.K))
            used = path
        n_active = int(sum(r.pop("n_active") for r in rows))
        metrics = rows[0] if len(rows) == 1 else {
            k: (float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows)
                else None) for k in rows[0] if k.startswith("ep_")}
        if len(rows) > 1:
            metrics["first_episodes"] = int(sum(r["first_episodes"] for r in rows))
        return {"checkpoint_sha256": sha, "eval_set_id": self.eval_set_id, "evaluation_transitions": n_active,
                "evaluation_environment_ticks": self.n_steps * self.fe.n_worlds * self.n_episodes,
                "n_steps": self.n_steps, "n_episodes": self.n_episodes, "metrics": metrics, "frozen": True,
                "evaluation_path": used, "trial_episodes": self.K, "knowledge_state_unchanged": True}

    def _object_rollout(self, view, learner) -> dict:
        from ..env.functional import ObjectEnv
        if self._env is None:
            self._env = ObjectEnv(self.fe)
        env = self._env
        B, A = self.fe.n_worlds, self.fe.n_agents
        layout = ObservationLayout(learner.config)
        obs = env.reset(jax.random.PRNGKey(self.env_seed))
        clock = EpisodeClock(B, self.fe.horizon)
        view.reset_episode_state(np.ones((B * A,), bool))
        keys = STAT_KEYS + ("ep_done", "valid", "trial_done", "trial_episode")
        seq = {}
        for _ in range(self.n_steps):
            action = view.act(layout.split({k: np.asarray(v) for k, v in obs.items()}))
            phys = np.asarray(action.physical_action_id).reshape(B, A)
            sym = None if action.communication_symbols is None else \
                np.asarray(action.communication_symbols).reshape(B, A, -1)
            obs2, r, done, info = env.step(phys) if sym is None else env.step(phys, sym)
            tr, _ = split_step(obs, action, obs2, r, done, info, clock.step(info["world_done"]))
            view.observe(tr)
            view.reset_episode_state(np.asarray(done, bool).reshape(-1))
            tend = np.asarray(info.get("trial_done", info["world_done"]), bool)
            if tend.any():
                view.reset_trial_state(np.repeat(tend, A))
            for k in keys:
                if k in info:
                    seq.setdefault(k, []).append(np.asarray(info[k]))
            obs = obs2
        return {k: np.stack(v) for k, v in seq.items()}


# ------------------------------------------------------------------------------------------------ harness base
class _Harness:
    path_kind = "base"

    def __init__(self, learner, config: RunConfig, evaluator=None):
        self.L, self.cfg, self.evaluator = learner, config, evaluator
        self.out = Path(config.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        prior = (getattr(learner, "meta", None) or {}).get("experience")
        self.ledger = ExperienceLedger(config.world_id, prior=prior)
        self.targets = budget_schedule(config.max_transitions, config.budgets)
        self.effective_max = int(config.max_transitions)
        self.censored: list[int] = []
        self.checkpoints: list[dict] = []
        self.evaluations: list[dict] = []
        self.compute = {"training_flops": 0.0, "inference_flops": 0.0, "planning_flops": 0.0}
        self.chunk_walls: list[float] = []
        self.chunk_active: list[int] = []
        self.curve: list[dict] = []

    # ---------------------------------------------------------------- records
    def _start(self, env_desc: dict) -> None:
        arch = self.L.describe_architecture()
        validate_architecture_description(arch)
        self.writer = RunRecordWriter(self.out / "run_record.jsonl", self.cfg.run_id)
        self.meter = ComputeMeter()
        self.writer.write("run_start", path=self.path_kind, architecture=arch, learner=self.L.name,
                          learner_seed=getattr(self.L, "seed", None),
                          configuration=_config_json(self.L.config) if getattr(self.L, "config", None) is not None
                          else None,
                          run_config=self.cfg.describe(), environment=env_desc, budget_targets=self.targets,
                          experience_prior=self.ledger.snapshot()["prior_environmental"],
                          pretraining=self.ledger.pretraining, not_measured=not_measured_block(),
                          not_measured_status="NOT_MEASURED", experiment_id=self.cfg.experiment_id,
                          phase=self.cfg.phase, registry_entry=self.cfg.registry_entry,
                          world_distribution=dict(self.cfg.world_distribution, world_id=self.cfg.world_id),
                          **({"track": arch["declared_priors"]["track"]} if arch.get("declared_priors", {}).get(
                              "track") in ("A", "B", "C", "D") else {}), **provenance())

    def _snapshot(self) -> dict:
        return {"experience": self.ledger.snapshot(), "compute": dict(self.meter.snapshot(), **self.compute,
                                                                     flops_method=self.flops_method)}

    def _progress(self, last_metrics: dict | None = None) -> None:
        self.writer.write("progress", training_metrics=last_metrics, **self._snapshot())
        self._last_progress = time.monotonic()

    def _checkpoint(self, targets: list) -> None:
        if hasattr(self.L, "meta") and isinstance(self.L.meta, dict):
            self.L.meta["experience"] = self.ledger.to_meta()
        blob = self.L.save_checkpoint()
        sha = hashlib.sha256(blob).hexdigest()
        n = self.ledger.run.agent_environment_transitions
        path = None
        if self.cfg.keep_checkpoints:
            d = self.out / "checkpoints"
            d.mkdir(exist_ok=True)
            path = d / f"ckpt-{n:012d}.v5.msgpack"
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, path)
        rec = {"targets": targets, "agent_environment_transitions": n,
               "lifetime_transitions": self.ledger.lifetime().agent_environment_transitions,
               "learner_updates": self.ledger.run.learner_updates, "checkpoint_sha256": sha, "bytes": len(blob),
               "path": None if path is None else str(path)}
        self.checkpoints.append(rec)
        self.writer.write("checkpoint", **rec, **self._snapshot())
        if self.evaluator is not None:
            ev = self.evaluator(blob)
            self.ledger.record_evaluation(ev["evaluation_transitions"], ev["evaluation_environment_ticks"])
            ev = dict(ev, at_agent_environment_transitions=n, targets=targets)
            self.evaluations.append(ev)
            self.writer.write("evaluation", **ev, **self._snapshot())

    def _after_chunk(self, wall: float, active: int, metrics: dict | None) -> None:
        self.chunk_walls.append(wall)
        self.chunk_active.append(active)
        n = self.ledger.run.agent_environment_transitions
        cfg = self.cfg
        if cfg.wall_limit_s is not None and len(self.chunk_walls) == cfg.warmup_chunks + 1:
            self._cut_schedule("cut to measured throughput within wall limit")
        reached = [t for t in self.targets if t <= n and t not in self._done_targets]
        if reached:
            self._done_targets.update(reached)
            self._checkpoint(reached)
        elif time.monotonic() - self._last_progress > cfg.progress_every_s:
            self._progress(metrics)

    def _cut_schedule(self, reason: str) -> None:
        n = self.ledger.run.agent_environment_transitions
        rate = self.steady_rate() if self.chunk_walls else 0.0
        elapsed = self.meter.snapshot()["wall_clock_seconds"]
        self.effective_max = min(int(self.cfg.max_transitions),
                                 cut_to_throughput(rate, self.cfg.wall_limit_s - elapsed, self.cfg.max_transitions, n))
        self.censored = [t for t in self.targets if t > self.effective_max]
        self._schedule_written = True
        self.writer.write("schedule", measured_active_transitions_per_s=rate, effective_max=self.effective_max,
                          censored_targets=self.censored, reason=reason, chunks_measured=len(self.chunk_walls))

    def steady_rate(self) -> float:
        w = self.chunk_walls[1:] or self.chunk_walls
        a = self.chunk_active[1:] or self.chunk_active
        return float(sum(a) / max(sum(w), 1e-9))

    def _should_continue(self) -> tuple[bool, str]:
        n = self.ledger.run.agent_environment_transitions
        if n >= self.effective_max:
            return False, "budget_reached" if self.effective_max == self.cfg.max_transitions else "throughput_cut"
        if self.cfg.wall_limit_s is not None and self.meter.snapshot()["wall_clock_seconds"] >= self.cfg.wall_limit_s:
            return False, "wall_limit"
        return True, ""

    def run(self) -> dict:
        self._done_targets: set = set()
        self._start(self.env_description())
        self._last_progress = time.monotonic()
        reason = "error"
        try:
            self._checkpoint([0])
            while True:
                go, why = self._should_continue()
                if not go:
                    reason = why
                    break
                self._advance()
            if self.cfg.wall_limit_s is not None and not getattr(self, "_schedule_written", False):
                self._cut_schedule("wall limit reached before the throughput measurement (warm-up)")
            if not self.checkpoints or self.checkpoints[-1]["agent_environment_transitions"] != \
                    self.ledger.run.agent_environment_transitions:
                self._checkpoint(["final"])
        except Exception as e:
            self.writer.write("failure", error=f"{type(e).__name__}: {e}", **self._snapshot())
            self.writer.write("run_end", termination_reason="error", **self._snapshot())
            self.writer.close()
            raise
        res = self._snapshot()
        res.update(steady_active_transitions_per_s=self.steady_rate(), first_chunk_wall_s=self.chunk_walls[0]
                   if self.chunk_walls else None, chunks=len(self.chunk_walls), censored_targets=self.censored,
                   budget_targets=self.targets,
                   unreached_targets=[t for t in self.targets if t not in self._done_targets])
        self.writer.write("run_end", termination_reason=reason, **res)
        self.writer.close()
        res.update(termination_reason=reason, checkpoints=self.checkpoints, evaluations=self.evaluations,
                   record=str(self.out / "run_record.jsonl"), curve=self.curve)
        return res


# ------------------------------------------------------------------------------------------------ fused path
def make_rollout_chunk(fe, core, n_steps: int, chunk: int, side_keys=None):
    """jit(carry) -> (carry, per-rollout stats) for a non-training core: `chunk` rollouts of n_steps over every
    actor; stats are learn.train.episode_stats plus the exact integer count of active transitions. With side_keys
    (e.g. ("ev",)), the stats are (stats, {key: info[key] per step}) for the evaluator-side stream."""
    from ..learn.train import episode_stats, make_rollout
    rollout = make_rollout(fe, core, n_steps, keep_obs=False)

    def one(carry, _):
        params, inner = carry
        inner, tr = rollout(params, inner)
        st = episode_stats(tr["info"], tr["action"], tr["valid"], tr["reward"], fe.n_actions)
        st["n_active"] = jnp.sum(tr["valid"].astype(jnp.int32))
        st["n_episodes"] = jnp.sum(tr["info"]["ep_done"].astype(jnp.int32))
        if side_keys:
            return (params, inner), (st, {k: tr["info"][k] for k in side_keys})
        return (params, inner), st

    return jax.jit(lambda carry: jax.lax.scan(one, carry, None, chunk))


class FusedRunner(_Harness):
    """evaluator_stream: an env.experience.EvaluatorStream; needs fe built with VecEnv(..., evaluator_events=...).
    The per-step info["ev"] arrays leave the jitted chunk as a side output written to the stream only (evaluator
    side); the learner's rollout, batch and update are the computation without it."""
    path_kind = "fused"

    def __init__(self, learner, fe, config: RunConfig, evaluator=None, evaluator_stream=None):
        super().__init__(learner, config, evaluator)
        self.stream = evaluator_stream
        if evaluator_stream is not None and not getattr(fe, "evaluator_events", False):
            raise ValueError("an evaluator stream needs VecEnv(..., evaluator_events=True | {'detector': f})")
        side = ("ev",) if evaluator_stream is not None else None
        core = learner.fused_core()
        if core is None:
            raise ValueError(f"{learner.name} has no fused core; use ObjectRunner")
        if int(getattr(fe, "utter_bandwidth", 0) or 0):
            raise NotImplementedError("v3 parallel worlds (utterances) are not on the fused v5 path yet "
                                      "(INTERFACE_CONTRACTS_v5 9.2)")
        self.core, self.fe = core, fe
        self.B, self.A = fe.n_worlds, fe.n_agents
        self.N = self.B * self.A
        hp = getattr(core, "hp", None)
        self.T = int(config.rollout_steps or (hp.n_steps if hp is not None else 64))
        if self.T * self.N >= 2 ** 22:
            raise ValueError("T x actors must be < 2^22 for exact transition counts from FusedTrainer's valid_frac")
        self.trains = bool(core.trains)
        self.flops = estimate_flops(core, learner.state, self.N, self.T)
        self.flops_method = self.flops.method
        env_key, rollout_key = jax.random.PRNGKey(config.env_key), jax.random.PRNGKey(config.rollout_key)
        self._keys = (env_key, rollout_key)
        if self.trains:
            from ..learn.train import FusedTrainer
            self.trainer = FusedTrainer(fe, core, n_steps=self.T, chunk=config.chunk, info_sink_keys=side)
            self.carry = None
            self.grads_per_update = int(hp.update_epochs * hp.n_minibatches)
            self.extra_passes = int(hp.update_epochs - 1)
        else:
            self._chunk_fn = make_rollout_chunk(fe, core, self.T, config.chunk, side_keys=side)
            env_state, obs = fe.reset(env_key)
            inner = (env_state, obs, jnp.ones((self.N,), bool), core.initial_hidden(self.N), rollout_key)
            self.carry = (core.policy_params(learner.state), inner)

    def env_description(self) -> dict:
        return {"n_worlds": self.B, "n_agents": self.A, "n_actors": self.N, "rollout_steps": self.T,
                "n_actions": self.fe.n_actions, "horizon": self.fe.horizon,
                "trial_episodes": int(getattr(self.fe, "trial_episodes", 1) or 1), "obs_shapes":
                {k: list(v) for k, v in self.fe.obs_shapes.items()},
                "flops": {"inference_per_actor_step": self.flops.inference_per_actor_step,
                          "forward_per_sample": self.flops.forward_per_sample,
                          "training_per_update": self.flops.training_per_update, "method": self.flops.method}}

    def _advance(self) -> None:
        c, T, N, B = self.cfg.chunk, self.T, self.N, self.B
        t0 = time.monotonic()
        side = None
        if self.trains:
            ls, self.carry, rows = self.trainer.run(self.L.state, c, *self._keys, carry=self.carry)
            if self.stream is not None:
                side = self.trainer.last_side
            self.L.state = ls
            actives, eps = [], []
            for r in rows:
                x = r["valid_frac"] * T * N
                n = int(round(x))
                if abs(x - n) > 0.25:
                    raise RuntimeError(f"valid_frac {r['valid_frac']} does not give an integer count")
                actives.append(n)
                eps.append(int(round(r["episodes"])))
            metrics = {k: v for k, v in rows[-1].items() if k not in ("action_hist", "update", "agent_steps", "wall_s")}
        else:
            self.carry, st = self._chunk_fn(self.carry)
            st = jax.device_get(st)
            if self.stream is not None:
                st, side = st
            actives = [int(v) for v in st["n_active"]]
            eps = [int(v) for v in st["n_episodes"]]
            metrics = {k: float(np.asarray(v)[-1]) for k, v in st.items() if k not in ("action_hist",)}
        wall = time.monotonic() - t0
        if side is not None:                                       # evaluator side only: written, never returned
            n0 = self.ledger.lifetime().agent_environment_transitions
            for u, a in enumerate(actives):
                ev = {k: np.asarray(v[u]) for k, v in side["ev"].items()}
                if int(ev["valid"].sum()) != a:
                    raise RuntimeError("evaluator stream and transition accounting disagree")
                self.stream.write(ev, transition_start=n0, update_index=self.ledger.run.learner_updates + u + 1
                                  if self.trains else None)
                n0 += a
        for a, e in zip(actives, eps):
            self.ledger.record_rollout(env_ticks=T * B, active=a, slot_steps=T * N, episodes=e)
            if self.trains:
                self.ledger.record_update(gradient_updates=self.grads_per_update, replayed=self.extra_passes * a)
        inf = self.flops.inference_per_actor_step
        add = {"inference_flops": None if inf is None else inf * T * N * c,
               "training_flops": (self.flops.training_per_update or 0.0) * c if self.trains else 0.0,
               "gradient_updates": self.grads_per_update * c if self.trains else 0,
               "replayed_transitions": self.extra_passes * sum(actives) if self.trains else 0}
        if self.trains and self.flops.training_per_update is None:
            add["training_flops"] = None
        for k in ("inference_flops", "training_flops"):
            self.compute[k] = None if (add[k] is None or self.compute[k] is None) else self.compute[k] + add[k]
        if hasattr(self.L, "add_counters"):
            self.L.add_counters(**add)
        self.curve.append(dict(metrics, agent_environment_transitions=self.ledger.run.agent_environment_transitions,
                               chunk_wall_s=wall))
        self._after_chunk(wall, sum(actives), metrics)


# ------------------------------------------------------------------------------------------------ object path
class ObjectRunner(_Harness):
    """One batched act / observe / update per environment step (learners without a fused core, e.g. a non-JAX CAM).
    `env`: object API (VecEnv or env.functional.ObjectEnv) with n_worlds, n_agents, horizon."""
    path_kind = "object"

    def __init__(self, learner, env, config: RunConfig, evaluator=None, evaluator_stream=None):
        super().__init__(learner, config, evaluator)
        self.env = env
        self.stream = evaluator_stream
        if evaluator_stream is not None and not getattr(env, "evaluator_events", False):
            raise ValueError("an evaluator stream needs VecEnv(..., evaluator_events=True | {'detector': f})")
        self.B, self.A = env.n_worlds, env.n_agents
        self.layout = ObservationLayout(learner.config)
        self.space = action_space(learner.config)
        self.flops_method = "learner-reported (UpdateReport) and adapter counters"
        self.obs = None

    def env_description(self) -> dict:
        return {"n_worlds": self.B, "n_agents": self.A, "n_actors": self.B * self.A, "horizon": self.env.horizon,
                "n_actions": self.space.n_physical, "communication_bandwidth": self.space.communication_bandwidth,
                "trial_episodes": int(getattr(self.env, "trial_episodes", 1) or 1)}

    def _advance(self) -> None:
        if self.obs is None:
            self.obs = self.env.reset(jax.random.PRNGKey(self.cfg.env_key))
            self.clock = EpisodeClock(self.B, self.env.horizon)
            self.L.reset_episode_state(np.ones((self.B * self.A,), bool))     # every actor starts an episode
        t0 = time.monotonic()
        L, B, A = self.L, self.B, self.A
        active_sum = 0
        last = None
        n0 = self.ledger.lifetime().agent_environment_transitions
        evs = []
        for _ in range(int(self.cfg.rollout_steps or 1) * self.cfg.chunk):
            o5 = self.layout.split({k: np.asarray(v) for k, v in self.obs.items()})
            action = L.act(o5)
            phys = np.asarray(action.physical_action_id).reshape(B, A)
            sym = None if action.communication_symbols is None else \
                np.asarray(action.communication_symbols).reshape(B, A, -1)
            self.space.validate(type(action)(phys, sym))
            obs2, r, done, info = self.env.step(phys) if sym is None else self.env.step(phys, sym)
            hh = self.clock.step(info["world_done"])
            tr, ev = split_step(self.obs, action, obs2, r, done, info, hh)
            L.observe(tr)
            if self.stream is not None:
                evs.append(ev.info["ev"])
            n_act = int(tr.active.sum())
            active_sum += n_act
            self.ledger.record_rollout(env_ticks=B, active=n_act, slot_steps=B * A,
                                       episodes=int(np.asarray(ev.info["ep_done"]).sum()),
                                       terminated=int(tr.terminated.sum()), truncated=int(tr.truncated.sum()))
            L.reset_episode_state(np.asarray(done, bool).reshape(-1))
            tend = np.asarray(info.get("trial_done", info["world_done"]), bool)    # k = 1: a new world = new trial
            if tend.any():
                L.reset_trial_state(np.repeat(tend, A))
            rep = L.update(self.cfg.update_budget)
            if rep.performed:
                self.ledger.record_update(rep.gradient_updates, rep.replayed_transitions, rep.imagined_transitions)
                for k in ("training_flops", "planning_flops"):
                    v = getattr(rep, k)
                    self.compute[k] = None if (v is None or self.compute[k] is None) else self.compute[k] + v
                last = rep.metrics
            self.obs = obs2
        if evs:
            self.stream.write({k: np.stack([np.asarray(e[k]) for e in evs]) for k in evs[0]}, transition_start=n0)
        c = (getattr(L, "meta", None) or {}).get("counters", {})
        self.compute["inference_flops"] = c.get("inference_flops")
        self.curve.append({"agent_environment_transitions": self.ledger.run.agent_environment_transitions,
                           "metrics": last})
        self._after_chunk(time.monotonic() - t0, active_sum, last)

    def _checkpoint(self, targets: list) -> None:
        pending = getattr(self.L, "buffered_steps", lambda: 0)()
        if pending:                                  # checkpoints only at update boundaries
            self._deferred = getattr(self, "_deferred", []) + list(targets)
            return
        targets = getattr(self, "_deferred", []) + list(targets)
        self._deferred = []
        super()._checkpoint(targets)

    def _after_chunk(self, wall, active, metrics):
        if getattr(self, "_deferred", None) and not getattr(self.L, "buffered_steps", lambda: 0)():
            self._checkpoint([])
        super()._after_chunk(wall, active, metrics)


# ------------------------------------------------------------------------------------------------ CLI: throughput
L1_PPO = dict(lr=3e-4, anneal_lr=False, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.05, vf_coef=0.5,
              max_grad_norm=0.5, update_epochs=4, n_minibatches=4, n_steps=64, hidden=128, conv_channels=16,
              vec_hidden=64, head_gain=0.01)    # scripts/l1_common.PPO (L1-A) without lr annealing


def _level_pool(level: int, n: int, workers: int, cache_dir: str):
    from ..env import ladder
    from ..env.pool import WorldPool
    cfg = ladder.level_cfg(level)
    return cfg, WorldPool.build_selected(cfg, ladder.train_seeds(level, 20 * n), n, level, workers, cache_dir,
                                         lambda m: print(m, flush=True))


def _pool_sha(pool) -> str:
    from ..env.experience import pool_content_sha256
    return pool_content_sha256(pool)


def throughput_main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="v5 harness throughput on ladder worlds (development measurement)")
    ap.add_argument("--learner", choices=("random", "frozen", "ppo"), required=True)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--pool-size", type=int, default=64)
    ap.add_argument("--n-worlds", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--max-transitions", type=float, default=1e8)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pool-cache", default="/workspace/crucible6-runs/li/pools")
    ap.add_argument("--out", default="/workspace/crucible6-runs/li/throughput")
    a = ap.parse_args(argv)
    from ..env import VecEnv
    from ..learn.ppo_rnn import PPOHParams
    from ..learners.baselines import FrozenLearner, RandomLearner
    from ..learners.ppo_adapter import RecurrentPPO
    t0 = time.monotonic()
    cfg, pool = _level_pool(a.level, a.pool_size, a.workers, a.pool_cache)
    pool_wall = time.monotonic() - t0
    fe = VecEnv(cfg, "jax", n_worlds=a.n_worlds, mode="viability", pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    hp = PPOHParams(**L1_PPO)
    L = {"random": lambda: RandomLearner(cfg, a.seed), "frozen": lambda: FrozenLearner(cfg, a.seed, hp=hp),
         "ppo": lambda: RecurrentPPO(cfg, a.seed, hp=hp)}[a.learner]()
    run_id = f"throughput-{a.learner}-L{a.level}-{time.strftime('%Y%m%dT%H%M%S')}"
    rc = RunConfig(run_id=run_id, out_dir=Path(a.out) / run_id, max_transitions=int(a.max_transitions),
                   chunk=a.chunk, rollout_steps=hp.n_steps, wall_limit_s=a.seconds, keep_checkpoints=False,
                   world_id=f"ladder-L{a.level}-train-{a.pool_size}", signal_mode="viability", horizon=cfg.horizon,
                   world_distribution={"ladder_level": a.level, "pool_size": len(pool), "pool_sha256": _pool_sha(pool),
                                       "seeds": "ladder.train_seeds (development; never sealed)"},
                   development=True, experiment_id=f"WS-LI/throughput/{a.learner}/L{a.level}",
                   extra={"purpose": "throughput measurement (development)"})
    res = FusedRunner(L, fe, rc).run()
    out = {"learner": a.learner, "level": a.level, "n_worlds": a.n_worlds, "n_agents": cfg.n_agents,
           "actors": a.n_worlds * cfg.n_agents, "rollout_steps": hp.n_steps, "chunk": a.chunk,
           "steady_active_transitions_per_s": res["steady_active_transitions_per_s"],
           "first_chunk_wall_s_incl_compile": res["first_chunk_wall_s"], "chunks": res["chunks"],
           "transitions": res["experience"]["run"]["agent_environment_transitions"],
           "inactive_slot_steps": res["experience"]["run"]["inactive_slot_steps"],
           "environment_ticks": res["experience"]["run"]["environment_ticks"],
           "gradient_updates": res["experience"]["run"]["gradient_updates"],
           "cpu_seconds": res["compute"]["cpu_seconds"], "wall_clock_seconds": res["compute"]["wall_clock_seconds"],
           "peak_rss_bytes": res["compute"]["peak_rss_bytes"], "inference_flops": res["compute"]["inference_flops"],
           "training_flops": res["compute"]["training_flops"], "pool_build_wall_s": pool_wall,
           "termination_reason": res["termination_reason"], "checkpoints": len(res["checkpoints"]),
           "record": res["record"], "affinity": sorted(os.sched_getaffinity(0))}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "throughput":
        throughput_main(sys.argv[2:])
    else:
        raise SystemExit("usage: python -m crucible6.benchmarks.runner throughput --learner random|frozen|ppo ...")
