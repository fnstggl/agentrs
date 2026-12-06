"""A resumable recording loop over one world (INTERFACE_CONTRACTS section 4).

    res = run(cfg, seed, policy_fn, n_ticks, store, checkpoint_every=1000, trace_level=1, step_fn=None)

* A fresh store run is initialised (params/state0 from ``gen`` unless given) and its initial state checkpointed.
* A run that already exists is resumed from its last joint checkpoint (``RunStore.resume``), the learner state is
  restored through ``load_learner``, and the loop continues: re-invoking the same command after a crash finishes
  the run with the same final hash as an uninterrupted run (acceptance E12), as long as the policy is a
  deterministic function of (its checkpointed state, the world state).
* ``n_ticks`` counts from the run's start tick, so the target is the same on every invocation.
* Actions are buffered and committed one segment at a time; segment boundaries are absolute
  (``tick % chunk_ticks == 0``, checkpoint ticks, and the final tick), so a resumed run writes the same chunks.
* Checkpoints at ``tick % checkpoint_every == 0`` and at the final tick, each with ``save_learner()`` bytes.
* Wall time is written to ``runner.jsonl`` metadata only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from ..config import WorldConfig
from . import canon
from .store import RunStore, StoreError, resolve_step

PolicyFn = Callable[[Mapping], np.ndarray]


@dataclass
class RunResult:
    run_id: str
    state: dict
    tick: int
    sha: str
    ticks_run: int
    resumed_from: int | None
    wall_s: float
    history_digest: str | None = None

    @property
    def ticks_per_s(self) -> float:
        return self.ticks_run / self.wall_s if self.wall_s > 0 else float("nan")


def generate_world(cfg: WorldConfig, seed: int, with_info: bool = False):
    """(params, state0) of the admitted world for (cfg, seed) from ``gen.generate_admitted`` (which walks seeds
    deterministically until a world is admitted). ``with_info`` adds {"seed_used", "tries", "rejections"}."""
    from .. import gen
    params, state0, report, seed_used = gen.generate_admitted(cfg, seed)
    info = {"seed_used": int(seed_used), "tries": int(report.get("tries", 1)),
            "rejections": len(report.get("rejections", []))}
    return (params, state0, info) if with_info else (params, state0)


def run(cfg: WorldConfig, seed: int, policy_fn: PolicyFn, n_ticks: int, store: RunStore,
        checkpoint_every: int = 1000, trace_level: int = 1, step_fn=None, *, backend: str = "ref",
        params: Mapping | None = None, state0: Mapping | None = None, chunk_ticks: int = 64,
        save_learner: Callable[[], bytes] | None = None, load_learner: Callable[[bytes], None] | None = None,
        on_step: Callable | None = None, meta: Mapping | None = None) -> RunResult:
    if checkpoint_every < 1 or chunk_ticks < 1 or n_ticks < 0:
        raise ValueError("checkpoint_every and chunk_ticks must be >= 1, n_ticks >= 0")
    step = step_fn or resolve_step(backend)
    resumed_from = None
    if store.run_id is None or not store.exists():
        m = dict(meta or {})
        if params is None:
            params, gstate, m["generator"] = generate_world(cfg, seed, with_info=True)
            state0 = gstate if state0 is None else state0
        elif state0 is None:
            from .. import gen
            state0 = gen.initial_state(cfg, params, int(np.asarray(params["seed"])))
        m.update(checkpoint_every=checkpoint_every, chunk_ticks=chunk_ticks)
        store.init(cfg, seed, params, m, trace_level=trace_level)
    else:
        man = store.manifest
        if man["cfg_json"] != cfg.to_json() or int(man["seed"]) != int(seed):
            raise StoreError(f"run {store.run_id} exists with a different cfg/seed")
        if params is not None and canon.params_hash(params, cfg) != man["params_hash"]:
            raise StoreError(f"run {store.run_id} exists with different params")
        if int(man["trace_level"]) != int(trace_level):
            raise StoreError(f"run {store.run_id} was created with trace level {man['trace_level']}")
    params = store.params
    if store.start_tick is None:
        if state0 is None:                     # crashed between init and the first checkpoint
            from .. import gen
            state0 = gen.initial_state(cfg, params, int(np.asarray(params["seed"])))
        state = {k: np.asarray(v) for k, v in state0.items()}
        sha = store.checkpoint(state, save_learner() if save_learner else None)
    else:
        rp = store.resume()
        state, sha, resumed_from = rp.state, rp.sha, rp.tick
        if load_learner is not None:
            if rp.learner_state is None:
                raise StoreError(f"checkpoint at tick {rp.tick} has no learner state to restore")
            load_learner(rp.learner_state)
    tick = int(state["tick"])
    end = store.start_tick + int(n_ticks)
    from_tick = tick
    level = int(trace_level)
    buf_a, buf_e, buf_h = [], [], []
    chunk0 = tick
    w0 = time.perf_counter()
    started = time.time()
    while tick < end:
        actions = np.asarray(policy_fn(state))
        new_state, events = step(cfg, params, state, actions)
        if on_step is not None:
            on_step(state, actions, new_state, events)
        state = new_state
        tick += 1
        if int(np.asarray(state["tick"])) != tick:
            raise StoreError(f"step returned tick {int(state['tick'])}, expected {tick}")
        buf_a.append(actions)
        if level >= 1:
            buf_e.append(events)
        if level >= 3:
            buf_h.append(canon.state_digest(state, cfg))
        is_ckpt = tick % checkpoint_every == 0 or tick == end
        if is_ckpt or tick % chunk_ticks == 0:
            end_hash = None
            if level >= 1:
                end_hash = buf_h[-1].hex() if buf_h else canon.state_hash(state, cfg)
            store.append(chunk0, np.stack(buf_a), buf_e or None, tick_hashes=buf_h or None,
                         end_state_hash=end_hash, trace_level=level)
            buf_a, buf_e, buf_h = [], [], []
            chunk0 = tick
            if is_ckpt:
                sha = store.checkpoint(state, save_learner() if save_learner else None)
    wall = time.perf_counter() - w0
    if tick != int(np.asarray(state["tick"])):
        raise StoreError("internal: tick bookkeeping mismatch")
    if not sha or int(store.latest_checkpoint()["tick"]) != tick:
        sha = store.checkpoint(state, save_learner() if save_learner else None)
    store.write_runner_meta({"kind": "session", "started_at": started, "from_tick": from_tick, "to_tick": tick,
                             "resumed_from": resumed_from, "wall_s": round(wall, 6),
                             "ticks_per_s": round((tick - from_tick) / wall, 3) if wall > 0 else None,
                             "trace_level": level, "chunk_ticks": chunk_ticks, "checkpoint_every": checkpoint_every,
                             "final_sha": sha, "history_digest": store.history_digest})
    return RunResult(store.run_id, state, tick, sha, tick - from_tick, resumed_from, wall, store.history_digest)


__all__ = ["run", "RunResult", "generate_world"]
