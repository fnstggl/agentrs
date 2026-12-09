"""EVALUATOR-SIDE consequences of primitive actions (docs/SKILLS.md section 2): per-tick physical provenance of every
agent, computed from the simulator state before and after the tick, and the effect-window predicates of segments.
Nothing here is ever an input of a learner; none of it is the learner's reward.

    F = tick_features(jnp, cfg, s, s1, act, rec)     # one batched tick: dict of [B, A] arrays (jitted by the engine)
    E = per_tick_events(F)                           # [T, B, A, P] bool: the predicate's per-tick event
    X = window_predicates(F, segs, lag)              # [n_segments, P] bool: predicate over each effect window
"""
from __future__ import annotations

import numpy as np

from .. import schema
from .protocol import PREDICATES

FEATURE_KEYS = ("valid", "grasp", "release", "react", "credit", "heat", "front_matter", "face0", "face1", "pos0",
                "dir0", "pos1", "dir1")


def tick_features(jnp, cfg, s, s1, act, rec) -> dict:
    """One batched tick (B worlds x A agents). `act` is the EXECUTED action [B, A]; `rec` the discovery.rollout tick
    provenance (valid, credited, r_star). Own-action events use the action's success flag after the tick
    (agent_last_ok: the action had its effect; ref.step)."""
    K = cfg.chemistry.n_species
    g0, r0, react, heat = schema.a_grasp(cfg, 0), schema.a_release(cfg, 0), schema.a_react(cfg), schema.a_heat(cfg)
    valid = rec["valid"]
    ok = (s1["agent_last_ok"] > 0) & valid
    is_grasp = (act >= g0) & (act < g0 + K)
    is_rel = (act >= r0) & (act < r0 + K)
    dirs = jnp.asarray(schema.DIRS, jnp.int32)
    H, W = cfg.height, cfg.width

    def facing_matter(st):
        pos = st["agent_pos"].astype(jnp.int32)
        fr = pos + dirs[st["agent_dir"].astype(jnp.int32)]
        inb = (fr[..., 0] >= 0) & (fr[..., 0] < H) & (fr[..., 1] >= 0) & (fr[..., 1] < W)
        fy, fx = jnp.clip(fr[..., 0], 0, H - 1), jnp.clip(fr[..., 1], 0, W - 1)
        bi = jnp.arange(pos.shape[0])[:, None]
        m = jnp.sum(st["cell_matter"][bi, fy, fx], axis=-1)
        return inb & (m > 0)

    grasp = is_grasp & ok
    release = is_rel & ok
    return {"valid": valid, "grasp": grasp, "release": release,
            "react": (act == react) & ok & (rec["r_star"] >= 0),
            "credit": jnp.where(valid, rec["credited"], 0).astype(jnp.int32),
            "heat": (act == heat) & ok, "front_matter": grasp | release,
            "face0": facing_matter(s) & valid, "face1": facing_matter(s1) & valid,
            "pos0": s["agent_pos"].astype(jnp.int16), "dir0": s["agent_dir"].astype(jnp.int8),
            "pos1": s1["agent_pos"].astype(jnp.int16), "dir1": s1["agent_dir"].astype(jnp.int8)}


def per_tick_events(F: dict) -> np.ndarray:
    """[T, B, A, P] per-tick event of each predicate (PREDICATES order), used for episode event counts (criterion
    (iv)): own grasp / release / react / positive credit / heat / faced-cell change; face_matter = the agent came to
    face matter this tick; moved = its position changed; turned = its heading changed."""
    v = F["valid"].astype(bool)
    ev = {"grasp": F["grasp"], "release": F["release"], "react": F["react"], "credit_pos": F["credit"] > 0,
          "heat_front": F["heat"], "front_matter": F["front_matter"],
          "face_matter": F["face1"].astype(bool) & ~F["face0"].astype(bool),
          "moved": np.any(F["pos1"] != F["pos0"], axis=-1), "turned": F["dir1"] != F["dir0"]}
    return np.stack([np.asarray(ev[p], bool) & v for p in PREDICATES], axis=-1)


def last_valid_tick(valid: np.ndarray) -> np.ndarray:
    """[B, A] last tick at which the agent was alive (-1 if never)."""
    T = valid.shape[0]
    any_v = valid.any(0)
    last = T - 1 - np.argmax(valid[::-1], axis=0)
    return np.where(any_v, last, -1)


def window_predicates(F: dict, b, a, t0, t1, lag: int, events: np.ndarray | None = None) -> np.ndarray:
    """[n, P] predicate of each segment of agent (b, a). EVENT predicates (grasp, release, react, credit_pos,
    heat_front, front_matter) look at the effect window [t0, min(t1 + lag, the agent's last valid tick)] (delayed
    physical effects); STATE predicates (face_matter, moved, turned) compare the state before t0 with the state after
    the segment's own last tick t1 (the state the skill terminates in; protocol v1.1)."""
    b, a, t0, t1 = (np.asarray(x, np.int64) for x in (b, a, t0, t1))
    n = b.size
    if n == 0:
        return np.zeros((0, len(PREDICATES)), bool)
    valid = F["valid"].astype(bool)
    E = per_tick_events(F) if events is None else events
    last = last_valid_tick(valid)[b, a]
    te = np.minimum(t1 + int(lag), np.maximum(last, t0))
    cs = np.concatenate([np.zeros((1,) + E.shape[1:], np.int32), np.cumsum(E, axis=0, dtype=np.int32)], axis=0)
    cnt = cs[te + 1, b, a] - cs[t0, b, a]                            # [n, P] events within the window
    credit = np.concatenate([np.zeros((1,) + F["credit"].shape[1:], np.int64),
                             np.cumsum(np.asarray(F["credit"], np.int64), axis=0)], axis=0)
    csum = credit[te + 1, b, a] - credit[t0, b, a]
    out = {}
    for i, p in enumerate(PREDICATES):
        out[p] = cnt[:, i] > 0
    out["credit_pos"] = csum > 0
    ts = np.minimum(t1, np.maximum(last, t0))                        # state at the segment's own end
    out["face_matter"] = F["face1"][ts, b, a].astype(bool) & ~F["face0"][t0, b, a].astype(bool)
    d = np.abs(F["pos1"][ts, b, a].astype(np.int64) - F["pos0"][t0, b, a].astype(np.int64)).sum(-1)
    out["moved"] = d >= 2
    out["turned"] = F["dir1"][ts, b, a] != F["dir0"][t0, b, a]
    return np.stack([out[p] for p in PREDICATES], axis=-1)


def episode_event_counts(F: dict, events: np.ndarray | None = None) -> np.ndarray:
    """[B, A, P] number of each predicate's per-tick events over the agent's episode."""
    E = per_tick_events(F) if events is None else events
    return E.sum(0)
