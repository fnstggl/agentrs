"""EVALUATOR-SIDE in-sample mining of implicit candidates from a training run's evaluator event stream (WS-LI's
benchmarks/evaluator_stream.py; docs/SKILLS.md section 6). Reported as in-sample CANDIDATES only: the gating tests of
the verifier never use training worlds.

    ep = stream_episodes(directory)            # executed actions / valid [T_max, n_episodes, A] + event predicates
    cands = mine_stream_candidates(directory)  # frequent motifs with in-sample counts and own-action event rates

Events available from the stream without re-simulation (EV_REC_KEYS): own GRASP / RELEASE / APPLY_HEAT success
(actions + ok), own REACT applied (r_star >= 0), credited chemistry. State predicates (face_matter, moved, turned)
need the replay (evaluator_stream.replay_episode) and are not computed here.
"""
from __future__ import annotations

import numpy as np

from .. import schema
from . import segments as SG


def stream_episodes(directory, verify: bool = True) -> dict:
    """Every world episode of the stream as a column: actions / valid / ok / r_star / credited [T_max, E, A] (padding
    invalid), with each episode's pool world, transition indices and supported checkpoint interval."""
    from ..benchmarks.evaluator_stream import read_stream, world_episodes
    s = read_stream(directory, verify=verify)
    a = s.concat()
    eps = world_episodes(s, a)
    if not eps:
        return {"episodes": [], "cfg": s.cfg()}
    A = a["rec/actions"].shape[-1]
    Tm = max(e["ticks"] for e in eps)
    out = {k: np.zeros((Tm, len(eps), A), dt) for k, dt in (("actions", np.int64), ("valid", bool), ("ok", bool),
                                                             ("r_star", np.int64), ("credited", np.int64))}
    out["r_star"][:] = -1
    for j, e in enumerate(eps):
        sl = slice(e["step_start"], e["step_end"])
        n = e["ticks"]
        b = e["slot"]
        out["actions"][:n, j] = a["rec/actions"][sl, b]
        out["valid"][:n, j] = a["rec/valid"][sl, b].astype(bool)
        out["ok"][:n, j] = a["rec/ok"][sl, b].astype(bool) if a["rec/ok"].ndim == 3 else \
            np.repeat(a["rec/ok"][sl, b][:, None], A, 1).astype(bool)
        out["r_star"][:n, j] = a["rec/r_star"][sl, b]
        out["credited"][:n, j] = a["rec/credited"][sl, b]
    out["episodes"] = eps
    out["cfg"] = s.cfg()
    out["run"] = s.run
    return out


def own_events(ep: dict) -> dict:
    """[T, E, A] own-action events available in the stream."""
    cfg = ep["cfg"]
    K = cfg.chemistry.n_species
    act, v, ok = ep["actions"], ep["valid"], ep["ok"] & ep["valid"]
    g0, r0 = schema.a_grasp(cfg, 0), schema.a_release(cfg, 0)
    return {"grasp": (act >= g0) & (act < g0 + K) & ok, "release": (act >= r0) & (act < r0 + K) & ok,
            "react": (act == schema.a_react(cfg)) & (ep["r_star"] >= 0) & v,
            "credit_pos": (ep["credited"] > 0) & v, "heat_front": (act == schema.a_heat(cfg)) & ok}


def mine_stream_candidates(directory, lengths=(2, 3, 4, 5, 6), min_count: int = 20, top: int = 40,
                           lag: int = 2) -> dict:
    """In-sample implicit candidates: the `top` most frequent motifs of the run's executed actions, each with its
    occurrence count and the rate of each own-action event in its effect windows ([t0, t1 + lag]) and in matched
    placebo windows. Candidates only; never verified here."""
    ep = stream_episodes(directory)
    if not ep["episodes"]:
        return {"candidates": [], "n_episodes": 0}
    ev = own_events(ep)
    rng = np.random.default_rng(0)
    cs = {k: np.concatenate([np.zeros((1,) + x.shape[1:], np.int64), np.cumsum(x, 0)]) for k, x in ev.items()}
    last = np.maximum(SG.last_valid_tick(ep["valid"]), 0)

    def rates(segs):
        if segs["b"].size == 0:
            return {k: None for k in ev}
        te = np.minimum(segs["t1"] + lag, last[segs["b"], segs["a"]])
        te = np.maximum(te, segs["t0"])
        return {k: float(((c[te + 1, segs["b"], segs["a"]] - c[segs["t0"], segs["b"], segs["a"]]) > 0).mean())
                for k, c in cs.items()}
    out = []
    for motif, cnt in SG.mine_motifs(ep["actions"], ep["valid"], lengths, min_count=min_count)[:top]:
        occ = SG.motif_occurrences(ep["actions"], ep["valid"], motif)
        pw = SG.placebo_windows(occ, ep["valid"], SG.occupancy(occ, ep["valid"].shape), rng)
        out.append({"motif": list(motif), "count_overlapping": cnt, "occurrences": int(occ["b"].size),
                    "rate": rates(occ), "placebo_rate": rates(pw)})
    return {"candidates": out, "n_episodes": len(ep["episodes"]),
            "transitions": int(ep["valid"].sum()), "note": "in-sample (training worlds): candidates only"}
