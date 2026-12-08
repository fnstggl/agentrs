"""v5 transitions and the learner / evaluator split of one environment step (contract v5 section 4).

    tr, ev = split_step(obs_t, action_t, obs_t1, reward, done, info, horizon_hit)
    # tr: Transition (learner path): o_t, a_t, o_t+1, declared_reward, terminated, truncated, active
    # ev: EvaluatorRecord (evaluator path only): the environment's info dict and the episode bookkeeping

What the learner path may carry is closed: LEARNER_BATCH_KEYS lists every key a packed training batch may hold
(the batch FusedTrainer builds today); `check_learner_batch` rejects anything else (e.g. any VecEnv info key).

Episode flags. VecEnv merges death and the horizon in `done` and auto-resets (the observation returned with done is
the first observation of the next episode in that slot, purejaxrl convention; the final observation of an ended
episode is not exposed by env v1). The harness splits `done` with the episode clock it owns:
    terminated = active & done & ~horizon_hit      (the agent died, or every agent of the world died)
    truncated  = active & done &  horizon_hit      (the world reached the experiment's horizon)
An agent that dies exactly on the horizon tick is reported as truncated (env v1 does not expose alive_next).
`active` (the agent was alive and acted) is the packing mask of a batch: inactive slots hold no transition, are never
counted as experience and never enter a loss.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

# keys a packed learner batch may carry (learn.train.FusedTrainer / train_python): observations, the learner's own
# outputs (logp, value, init_hidden, last_value), the declared reward and the episode / packing flags
LEARNER_BATCH_KEYS = frozenset({"grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid",
                                "init_hidden", "last_value", "last_grid", "last_vec", "utter", "terminated",
                                "truncated"})
# keys of the environment's info dict (crucible6.env.vecenv): evaluator side only. `valid` is the one info entry the
# learner path receives, re-labelled as the `active` packing mask (it is the agent's own aliveness, not world state)
EVALUATOR_INFO_KEYS = frozenset({"ep_done", "ep_return", "ep_len", "ep_energy_net", "ep_energy_in", "ep_react_ok",
                                 "ep_chem_net", "world_done", "chem_step", "born", "heard_count", "sent", "reach",
                                 "trial_done", "trial_episode", "ev"})


class Transition(NamedTuple):
    """One batched v5 transition (leading actor axes). Fields as in Part III section 3 plus the `active` mask."""
    observation_t: Any            # packed {"grid", "vec"} or env.observation.Observation
    action_t: Any                 # env.capabilities.Action
    observation_t_plus_1: Any     # packed or Observation (after auto-reset where done)
    declared_reward: Any          # f32[...]: the experiment's declared signal mode only (env.signals)
    terminated: Any               # bool[...]
    truncated: Any                # bool[...]
    active: Any                   # bool[...]: the slot holds a real transition (agent alive when it acted)


class EvaluatorRecord(NamedTuple):
    """Evaluator-side record of the same step: never passed to a learner."""
    info: dict
    horizon_hit: Any


class LearnerPathViolation(ValueError):
    pass


def episode_flags(done, active, horizon_hit):
    """(terminated, truncated) per actor from done / active [..., A] and the world clock's horizon_hit [..., ] (or
    broadcastable)."""
    done = np.asarray(done, bool)
    active = np.asarray(active, bool)
    hh = np.asarray(horizon_hit, bool)
    if hh.ndim == done.ndim - 1:
        hh = hh[..., None]
    end = active & done
    return end & ~hh, end & hh


def split_step(obs_t, action_t, obs_t1, reward, done, info: dict, horizon_hit) -> tuple[Transition, EvaluatorRecord]:
    """The learner's Transition and the evaluator's record of one VecEnv step (object path)."""
    active = np.asarray(info["valid"], bool)
    term, trunc = episode_flags(done, active, horizon_hit)
    r = np.where(active, np.asarray(reward, np.float32), np.float32(0.0))
    tr = Transition(obs_t, action_t, obs_t1, r, term, trunc, active)
    return tr, EvaluatorRecord(dict(info), np.asarray(horizon_hit, bool))


def check_learner_batch(batch: dict) -> None:
    """Raise LearnerPathViolation if a packed learner batch carries any key outside LEARNER_BATCH_KEYS."""
    extra = set(batch) - LEARNER_BATCH_KEYS
    if extra:
        raise LearnerPathViolation(f"keys not allowed on the learner path: {sorted(extra)}")


class EpisodeClock:
    """The harness's per-world tick counter (mirrors VecEnv's own `t`: 0 at a world's reset, +1 per step, back to 0
    where info['world_done']), used only to split done into terminated / truncated."""

    def __init__(self, n_worlds: int, horizon: int):
        self.t = np.zeros((int(n_worlds),), np.int64)
        self.horizon = int(horizon)

    def step(self, world_done) -> np.ndarray:
        """Call once per env step with that step's info['world_done']; returns horizon_hit of the step."""
        hh = (self.t + 1) >= self.horizon
        self.t = np.where(np.asarray(world_done, bool), 0, self.t + 1)
        return hh


# ================================================================================ evaluator-side event stream
# Lead request for WS-DX / WS-FAM (2026-12-08). Field names are those of the WS-DX rollout engine
# (crucible6.discovery.rollout REC_KEYS / WORLD_KEYS on c6/dx-1), computed world-side by env.vecenv
# (evaluator_events=...) with the same functions; agreed with WS-DX.
EV_REC_KEYS = ("actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos", "dir",
               "carry_units")                                    # [T, B, A] (pos [T, B, A, 2]); pre-tick state
EV_WORLD_KEYS = ("rx_cell", "rx_agent")                          # [T, B, R] (jaxb-padded R)
EV_SLOT_KEYS = ("slot_world", "tick")                            # [T, B]: pool world held by the slot, world tick
EV_DISC_KEYS = ("disc_trigger", "disc_observed", "disc_stage", "disc_agents")   # [T, B] ([T, B, A] for disc_agents)
EVENT_STREAM_SCHEMA = "crucible6/evaluator-stream/v1"


def pool_content_sha256(pool) -> str:
    """sha256 over the seeds actually used and every param / initial-state array of a WorldPool (pool order)."""
    import hashlib
    import json as _json
    h = hashlib.sha256()
    h.update(_json.dumps([int(x) for x in pool.seeds_used]).encode())
    for p, s in zip(pool.params, pool.states):
        for d in (p, s):
            for k in sorted(d):
                h.update(k.encode())
                h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


class EvaluatorStreamError(ValueError):
    pass


class EvaluatorStream:
    """EVALUATOR-SIDE, append-only event stream of one run, in an evaluator-private directory (mode 0700):

        header.json        schema, run_id, cfg, source, development, field lists, pool provenance (seeds, content hash)
        pool_params.npz    unpadded params of every pool world (params/<w>/<name>): fingerprinting, never a learner input
        chunk-NNNNNN.npz   rec/<EV_REC_KEYS>, world/<EV_WORLD_KEYS>, slot_world, tick, transition_index [T, B] (the
                           learner's exact LIFETIME active-transition count at the start of each tick), disc_* if any
        index.jsonl        one line per chunk: file, sha256, T, transition_start, transitions, update_index

    Nothing here is read by a learner; the harness writes it from VecEnv info["ev"] (never part of a learner batch)."""

    def __init__(self, directory, run_id: str, cfg, pool=None, development: bool = True, source: str = "training"):
        import json as _json
        import os
        from pathlib import Path
        if source not in ("training", "evaluation"):
            raise EvaluatorStreamError("source is 'training' or 'evaluation'")
        self.dir = Path(directory)
        if (self.dir / "header.json").exists():
            raise EvaluatorStreamError(f"{self.dir} already holds a stream (append-only: use a new directory)")
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        header = {"schema": EVENT_STREAM_SCHEMA, "run_id": str(run_id), "source": source,
                  "development": bool(development), "exact_transitions": True,
                  "cfg": _json.loads(cfg.to_json()) if hasattr(cfg, "to_json") else None,
                  "rec_keys": list(EV_REC_KEYS), "world_keys": list(EV_WORLD_KEYS), "slot_keys": list(EV_SLOT_KEYS),
                  "disc_keys": list(EV_DISC_KEYS), "pool": None}
        if pool is not None:
            header["pool"] = {"n_worlds": len(pool), "seeds_requested": [int(x) for x in pool.seeds],
                              "seeds_used": [int(x) for x in pool.seeds_used],
                              "content_sha256": pool_content_sha256(pool)}
            arrays = {f"params/{w}/{k}": np.asarray(v) for w, p in enumerate(pool.params) for k, v in p.items()}
            np.savez_compressed(self.dir / "pool_params.npz", **arrays)
        (self.dir / "header.json").write_text(_json.dumps(header, indent=1, sort_keys=True))
        self.n = 0

    def write(self, ev: dict, transition_start: int, update_index: int | None = None) -> dict:
        """One stretch of T steps: ev = VecEnv info["ev"] stacked over steps ([T, B, ...] numpy)."""
        import hashlib
        import json as _json
        import os
        valid = np.asarray(ev["valid"], bool)
        T, B = valid.shape[:2]
        per = valid.reshape(T, -1).sum(1).astype(np.int64)
        start = int(transition_start) + np.concatenate([[0], np.cumsum(per)[:-1]]).astype(np.int64)
        arrays = {f"rec/{k}": np.asarray(ev[k]) for k in EV_REC_KEYS}
        arrays.update({f"world/{k}": np.asarray(ev[k]) for k in EV_WORLD_KEYS})
        arrays.update({k: np.asarray(ev[k]) for k in EV_SLOT_KEYS + EV_DISC_KEYS if k in ev})
        arrays["transition_index"] = np.repeat(start[:, None], B, axis=1)
        name = f"chunk-{self.n:06d}.npz"
        tmp = self.dir / (name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, self.dir / name)
        sha = hashlib.sha256((self.dir / name).read_bytes()).hexdigest()
        row = {"chunk": self.n, "file": name, "sha256": sha, "T": int(T), "transition_start": int(transition_start),
               "transitions": int(per.sum()), "update_index": update_index}
        fd = os.open(self.dir / "index.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, (_json.dumps(row, sort_keys=True) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        self.n += 1
        return row

    @staticmethod
    def read(directory) -> tuple[dict, list[dict]]:
        """(header, [chunk arrays]) with every chunk's sha256 verified against index.jsonl."""
        import hashlib
        import json as _json
        from pathlib import Path
        d = Path(directory)
        header = _json.loads((d / "header.json").read_text())
        if header.get("schema") != EVENT_STREAM_SCHEMA:
            raise EvaluatorStreamError(f"{d}: not a {EVENT_STREAM_SCHEMA} stream")
        rows = [_json.loads(x) for x in (d / "index.jsonl").read_text().splitlines()] if (d / "index.jsonl").exists() \
            else []
        out = []
        for i, row in enumerate(rows):
            if row["chunk"] != i:
                raise EvaluatorStreamError("index out of order")
            raw = (d / row["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise EvaluatorStreamError(f"{row['file']}: sha256 mismatch")
            z = np.load(d / row["file"])
            out.append({k: z[k] for k in z.files})
        return header, out
