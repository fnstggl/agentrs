"""EXPERIMENTER SIDE: measurements of an episode. Nothing here is visible to the agent (the agent module never imports
this one): the held-out probe trajectory, experimenter error scales, and the control score, which uses crucible's
PRIVATE evaluator (``mechanisms.evaluator.mean_net``) and the task's private reference nets for normalisation only.

Metrics of one episode (all arms of one world see identical data, so they are paired exactly):

* ``preq``    prequential (predict-then-observe) normalised error of the agent's model on ticks calls[0]..T-1 of its
              own stream, and persistence's error on the same ticks; ``preq_ratio`` = model / persistence;
* ``probe``   for every checkpoint c (each model call, and the end T): the model in force after c, fitted on the
              agent's first c ticks, predicts a held-out probe trajectory of the same world (independent noise and
              design) one step ahead; ``probe_ratio[c]`` = its error / persistence's error on the probe;
* ``ticks_to_threshold`` (ADAPTATION COST): the first checkpoint c whose probe ratio <= ``THRESHOLD``
              (``CENSOR`` when never reached);
* ``control`` the settings that maximise the final model's predicted net income (model rollouts over a fixed
              candidate set), scored by the evaluator: 0 = the defaults, 1 = the task's reference policy.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import metrics as M
from .agent import Episode, EpisodeConfig
from .sandbox import run_job
from .schemas import Library
from .worlds import World, collect, design, design_seed, probe_seed

PROBE_TICKS = 24
PROBE_FROM = 4
THRESHOLD = 0.99          # = min(1.00, median pilot probe ratio at c=36), PREREG amendment 1, before any eval world
CENSOR = 48
ROLL_STEPS = 6
ROLL_KEEP = 4             # predicted net averaged over the last ROLL_KEEP rollout steps
N_RANDOM_CANDS = 40
EVAL_SEEDS = (424_201, 424_202, 424_203)


def probe_trajectory(world: World, spec: dict) -> list[dict]:
    return collect(world, design(spec, design_seed(world, "probe"), PROBE_TICKS), probe_seed(world))


def probe_eval(ep: Episode, spec: dict, hist: list[dict], probe: list[dict], cfg: EpisodeConfig,
               library: Library | None) -> dict:
    sc = M.scales(hist + probe, spec["targets"])
    ticks = list(range(PROBE_FROM, len(probe)))
    base = M.mean(M.persistence_errors(probe, ticks, sc))
    out = {}
    lib = library.entries() if library is not None and len(library) else None
    for c in [x for x in cfg.calls if x < cfg.ticks] + [cfg.ticks]:
        v = ep.program_at(c if c < cfg.ticks else cfg.ticks - 1)
        res = run_job([v.program], spec, {"main": hist[:c], "probe": probe},
                      [{"op": "heldout", "fit_hist": "main", "fit_n": c, "hist": "probe", "from": PROBE_FROM,
                        "to": len(probe)}], lib)[0]
        if res.get("load") or not res.get("ops"):
            preds = [None] * len(ticks)
        else:
            preds = M.preds_of(res["ops"][0])
        model = M.mean(M.series_errors(preds, probe, ticks, sc))
        out[str(c)] = {"model": model, "persist": base, "ratio": M.ratio(model, base), "version_call": v.call,
                       "failed": sum(1 for p in preds if p is None)}
    return out


def ticks_to_threshold(probe: dict, thr: float = THRESHOLD) -> int:
    for c in sorted(probe, key=int):
        r = probe[c]["ratio"]
        if r is not None and r <= thr:
            return int(c)
    return CENSOR


def preq_eval(ep: Episode, spec: dict, hist: list[dict], probe: list[dict], cfg: EpisodeConfig) -> dict:
    sc = M.scales(hist + probe, spec["targets"])
    first = min(cfg.calls)
    ticks = list(range(first, cfg.ticks))
    e = M.series_errors([ep.preds.get(t) for t in ticks], hist, ticks, sc)
    b = M.persistence_errors(hist, ticks, sc)
    blocks = {}
    bounds = [c for c in cfg.calls if c < cfg.ticks] + [cfg.ticks]
    for a, z in zip(bounds, bounds[1:]):
        idx = [i for i, t in enumerate(ticks) if a <= t < z]
        bm, bb = M.mean([e[i] for i in idx]), M.mean([b[i] for i in idx])
        blocks[f"{a}-{z}"] = {"model": bm, "persist": bb, "ratio": M.ratio(bm, bb)}
    m, p = M.mean(e), M.mean(b)
    return {"nae": m, "persist": p, "ratio": M.ratio(m, p), "blocks": blocks,
            "curve": [None if x is None else round(x, 5) for x in e],
            "persist_curve": [None if x is None else round(x, 5) for x in b],
            "failed_ticks": sum(1 for t in ticks if ep.preds.get(t) is None)}


# ====================================================================== control (secondary)
def candidates(world: World, spec: dict, hist: list[dict]) -> list[dict[str, float]]:
    cands, seen = [], set()

    def add(x):
        key = tuple(round(float(x[lv["name"]]), 6) for lv in spec["levers"])
        if key not in seen:
            seen.add(key)
            cands.append({lv["name"]: float(x[lv["name"]]) for lv in spec["levers"]})
    add({lv["name"]: lv["default"] for lv in spec["levers"]})
    for r in hist:
        add(r["settings"])
    rng = np.random.default_rng([design_seed(world, "control") % (2 ** 32), 7])
    for _ in range(N_RANDOM_CANDS):
        x = {}
        for lv in spec["levers"]:
            v = float(lv["min"]) + float(rng.random()) * (float(lv["max"]) - float(lv["min"]))
            x[lv["name"]] = float(round(v)) if lv["integer"] else v
        add(x)
    return cands


def choose_settings(program: str, world: World, spec: dict, hist: list[dict], library: Library | None) -> dict:
    cands = candidates(world, spec, hist)
    lib = library.entries() if library is not None and len(library) else None
    res = run_job([program], spec, {"main": hist}, [{"op": "rollout", "fit_hist": "main", "fit_n": len(hist),
                                                    "cands": cands, "steps": ROLL_STEPS}], lib)[0]
    vals = []
    ops = res.get("ops") or [[]]
    for i, cand in enumerate(cands):
        r = ops[0][i] if i < len(ops[0]) else {"err": "missing"}
        if "traj" not in r:
            vals.append(-math.inf)
            continue
        nets = [(s["revenue"] or 0.0) - (s["cost"] or 0.0) for s in r["traj"][-ROLL_KEEP:]]
        v = sum(nets) / len(nets)
        vals.append(v if math.isfinite(v) else -math.inf)
    best = int(np.argmax(vals)) if vals and max(vals) > -math.inf else 0
    return {"settings": cands[best], "index": best, "n_cands": len(cands),
            "failed": sum(1 for v in vals if v == -math.inf)}


def best_observed(spec: dict, hist: list[dict]) -> dict[str, float]:
    """Reference identical for every arm: the design settings with the highest mean observed net."""
    groups: dict[tuple, list[float]] = {}
    for r in hist:
        key = tuple(round(r["settings"][lv["name"]], 6) for lv in spec["levers"])
        groups.setdefault(key, []).append(r["revenue"] - r["cost"])
    key = max(groups, key=lambda k: sum(groups[k]) / len(groups[k]))
    return {lv["name"]: float(v) for lv, v in zip(spec["levers"], key)}


def control_score(world: World, settings: dict[str, float]) -> dict | None:
    """Evaluator (private): mean net per tick of holding ``settings`` over the horizon on fixed fresh seeds,
    normalised by the task's private references (0 = defaults, 1 = reference)."""
    t = world._task
    if t is None or t.reference_net is None:
        return None
    from crucible.mechanisms.evaluator import mean_net
    net, se = mean_net(world._mech, [{"from": 0, "settings": dict(settings)}], list(EVAL_SEEDS), int(t.horizon))
    return {"net": net, "se": se, "score": t.score(net)}


__all__ = ["PROBE_TICKS", "PROBE_FROM", "THRESHOLD", "CENSOR", "probe_trajectory", "probe_eval", "preq_eval",
           "ticks_to_threshold", "choose_settings", "best_observed", "control_score", "candidates"]
_ = Any
