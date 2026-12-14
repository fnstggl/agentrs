"""Runtime advice and offline decision-utility estimates.

``Advisor.advise(context, candidate_action) -> {p_error, known_fix, confidence, ...}`` is the call a runtime
controller would make before executing an action. The decision-utility functions replay *logged* episodes: they
count what a predictor would have flagged, they do not show what an agent would have done instead. They are
offline estimates, not live results.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from swm2.envs.ab import ab_action_key

from .context import (EpisodeContext, body_fields, call_sig, family_of, method_of, route_of, service_of,
                      soql_object, unit_of)
from .data import Episode, Step, arg_pattern
from .metrics import cluster_index, prf, resamples, threshold_for_precision
from .predictors import ABSTAIN, Compositional, Predictor, episodes_of

RAW_TOOLS = ("api_fetch", "api_search", "base64_encode")


def normalise_candidate(candidate: Any) -> tuple[str, dict[str, Any]]:
    """Accepts ``(action_key, args)``, ``{"action": key, "args": {...}}`` or a raw tool call
    ``{"name": "api_fetch", "args": {"method": ..., "url": ...}}`` (also ``("api_fetch", {...})``)."""
    if isinstance(candidate, dict):
        name = candidate.get("name") or candidate.get("action") or ""
        args = candidate.get("args") or candidate.get("arguments") or {}
    else:
        name, args = candidate
    if name in RAW_TOOLS:
        return ab_action_key(name, dict(args))
    return str(name), dict(args or {})


class Advisor:
    def __init__(self, predictor: Predictor | None = None, fix_window: int = 6, min_p_for_fix: float = 0.2) -> None:
        self.p = predictor or Compositional()
        self.fix_window = fix_window
        self.min_p_for_fix = min_p_for_fix
        self.repl: dict[str, Counter] = defaultdict(Counter)  # failed action key -> (key, arg pattern) that then worked
        self.ok_by_unit: dict[str, Counter] = defaultdict(Counter)  # unit -> successful (method, key)
        self.ok_objects: Counter = Counter()
        self.fields: dict[str, set[str]] = defaultdict(set)  # collection -> body fields of successful writes

    def fit(self, transitions: Iterable[Step]) -> "Advisor":
        steps = list(transitions)
        self.p.fit(steps)
        for ep in episodes_of(steps):
            for i, s in enumerate(ep):
                if "/" not in s.action:
                    continue
                unit = unit_of(s.action)
                if s.status == "ok":
                    self.ok_by_unit[unit][(method_of(s.action, s.args), s.action)] += 1
                    obj = soql_object(s.args)
                    if obj:
                        self.ok_objects[obj] += 1
                    if method_of(s.action, s.args) in ("post", "patch", "put"):
                        self.fields[family_of(s.action)].update(body_fields(s.args))
                    continue
                for r in ep[i + 1:i + 1 + self.fix_window]:  # what worked right after this call failed
                    if r.status == "ok" and "/" in r.action and service_of(r.action) == service_of(s.action) and (
                            r.action != s.action or arg_pattern(r.args) != arg_pattern(s.args)):
                        self.repl[s.action][(r.action, arg_pattern(r.args))] += 1
                        break
        return self

    def advise(self, context: EpisodeContext | None, candidate_action: Any) -> dict[str, Any]:
        action, args = normalise_candidate(candidate_action)
        d = self.p.predict_proba(context, action, args, "status")
        abstained = d is ABSTAIN
        p_error = None if abstained else float(d["err"])
        rule = None
        w3 = getattr(self.p, "w3", None)
        if w3 is not None:
            rule = w3.explain(context, action, args)
        w1 = getattr(self.p, "w1", None) or getattr(getattr(self.p, "w2", None), "w1", None)
        if rule is not None:
            n, why = rule.n, rule.text()
            confidence = n / (n + 5.0)
        elif w1 is not None:
            depth, n = w1.support(action, args)
            why = ("frequency at backoff level %d (3 = action key + arg pattern, 0 = global), support %d, "
                   "adjusted for episode context") % (depth, n)
            confidence = (n / (n + 5.0)) * (0.25 + 0.25 * depth)
        else:
            n, why, confidence = self.p.n_fit, "frequency", self.p.n_fit / (self.p.n_fit + 50.0)
        if abstained:
            confidence = 0.0
        fix = self.known_fix(context, action, args) if (p_error is not None and p_error >= self.min_p_for_fix) \
            else None
        return {"p_error": None if p_error is None else round(p_error, 4), "known_fix": fix,
                "confidence": round(float(confidence), 4), "abstained": abstained, "basis": why,
                "action": action}

    def known_fix(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if "/" not in action:
            return None
        unit, method = unit_of(action), method_of(action, args)
        if context is not None:
            if unit in context.auth_units:
                return {"kind": "service_not_connected",
                        "text": f"{unit} answered 401 'no account connected' earlier in this episode; calls to it "
                                "fail for the rest of the episode -- do not retry, use another source or report it"}
            if context.call_prev.get(call_sig(action, args)) is False:
                return {"kind": "identical_call_failed",
                        "text": "this exact call already failed in this episode; change the route or arguments"}
        obj = soql_object(args)
        if obj and obj not in self.ok_objects and self.ok_objects:
            return {"kind": "unknown_object", "text": f"object {obj!r} never queried successfully in training",
                    "known_objects": [o for o, _ in self.ok_objects.most_common(8)]}
        if self.repl.get(action):
            (key, pattern), n = self.repl[action].most_common(1)[0]
            return {"kind": "replacement_seen", "action": key, "arg_pattern": pattern, "support": n,
                    "text": f"after {action} failed in training, {key} succeeded next ({n}x)"}
        if context is not None and context.n_search and context.advertised(route_of(action)) is None:
            adv = sorted(r for r in context.routes if r.split("/")[0] == route_of(action).split("/")[0])
            if adv:
                return {"kind": "route_not_advertised", "routes": adv[:5],
                        "text": "this route was not in any api_search result of this episode; advertised routes of "
                                "the service are listed"}
        if method in ("post", "patch", "put"):
            fields, known = body_fields(args), self.fields.get(family_of(action), set())
            extra = [f for f in fields if f not in known]
            if known and extra:
                return {"kind": "unknown_field", "fields": extra, "known_fields": sorted(known)[:20],
                        "text": "body fields never used in a successful write to this collection in training"}
        good = [(k, n) for (m, k), n in self.ok_by_unit.get(unit, Counter()).most_common() if m == method
                and k != action]
        if good and action not in {k for (_m, k) in self.ok_by_unit.get(unit, {})}:
            return {"kind": "known_good_route", "action": good[0][0], "support": good[0][1],
                    "text": f"{action} never succeeded in training; {good[0][0]} did ({good[0][1]}x)"}
        return None


# ====================================================================================== offline decision utility
def choose_thresholds(train_tab: Any, precision: float = 0.8, min_flagged: int = 5,
                      mask: np.ndarray | None = None) -> dict[str, float | None]:
    """Per predictor: lowest P(err) threshold whose flags have ``precision`` on the training-stream prequential
    predictions (abstentions answered by W1). None: no threshold reaches it (the predictor then never flags)."""
    out = {}
    base = train_tab.arr.get("W1")
    for name, a in train_tab.arr.items():
        p = np.where(a["abst"], base["p_pos"], a["p_pos"]) if base is not None else a["p_pos"]
        y = a["y"]
        if mask is not None:
            p, y = p[mask], y[mask]
        out[name] = threshold_for_precision(p, y, precision, min_flagged)
    return out


def flag_utility(tab: Any, thresholds: dict[str, float | None], n_episodes: int, precision: float = 0.8,
                 b: int = 1000, seed: int = 0) -> dict[str, Any]:
    """How many executed actions of the logged episodes were errors a predictor flagged in advance.

    Three thresholds per predictor: ``calibrated`` (flag when P(err) >= 0.8: precision >= 0.8 if the predictor is
    calibrated), ``train`` (chosen on the training stream, see ``choose_thresholds``) and ``oracle`` (lowest
    threshold with precision >= 0.8 on the test rows themselves -- an optimistic upper bound, not attainable)."""
    cl, c = cluster_index(tab.clusters)
    idx = resamples(c, b, seed)
    eps_per_cluster = np.zeros(c)
    seen = set()
    for m, ci in zip(tab.meta, cl):
        if m["episode"] not in seen:
            seen.add(m["episode"])
            eps_per_cluster[ci] += 1
    out: dict[str, Any] = {"n_actions": len(tab.clusters), "n_episodes": n_episodes,
                           "n_errors": int(tab.arr["W1"]["y"].sum()),
                           "errors_per_episode": round(float(tab.arr["W1"]["y"].sum()) / max(1, n_episodes), 4),
                           "predictors": {}}
    base = tab.arr["W1"]
    for name, a in tab.arr.items():
        p = np.where(a["abst"], base["p_pos"], a["p_pos"])
        y = a["y"]
        modes = {"calibrated_0.8": 0.8, "oracle": threshold_for_precision(p, y, precision, 1)}
        if name in thresholds:
            modes["train"] = thresholds[name]
        r: dict[str, Any] = {}
        for mode, thr in modes.items():
            if thr is None:
                r[mode] = {"threshold": None, "flagged": 0, "tp": 0, "fp": 0, "precision": None, "recall": 0.0,
                           "avoidable_per_episode": {"est": 0.0, "lo": 0.0, "hi": 0.0}, "false_alarms_per_episode": 0.0}
                continue
            flag = p >= thr
            st = prf(flag, y)
            tp_c = np.zeros(c)
            np.add.at(tp_c, cl, (flag & (y == 1)).astype(float))
            boots = tp_c[idx].sum(1) / np.maximum(1.0, eps_per_cluster[idx].sum(1))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            st.update({"threshold": round(float(thr), 4),
                       "avoidable_per_episode": {"est": round(st["tp"] / max(1, n_episodes), 4),
                                                 "lo": round(float(lo), 4), "hi": round(float(hi), 4)},
                       "false_alarms_per_episode": round(st["fp"] / max(1, n_episodes), 4)})
            r[mode] = st
        out["predictors"][name] = r
    return out


def redundant_discovery(train: Sequence[Step], test: Sequence[Episode]) -> dict[str, Any]:
    """api_search calls of the logged test episodes that looked up operations the training data already contained.

    For each search: the api_fetch calls later in the episode whose route is among the search's results (``used``).
    * ``redundant``: it has used routes and every one of them is an action key that already succeeded in training;
    * ``needed``: at least one used route never succeeded in training;
    * ``unused``: none of its results was called afterwards.
    Secondary definition (``next_fetch_known``): the first api_fetch after the search is a training-known key."""
    known = {s.action for s in train if s.status == "ok" and "/" in s.action}
    tot = Counter()
    per_task: dict[str, list[float]] = defaultdict(list)
    for ep in test:
        red = 0
        for i, s in enumerate(ep.steps):
            if s.action != "search_api":
                continue
            tot["searches"] += 1
            ctx = EpisodeContext()
            ctx.observe(s.action, s.args, s.status == "ok", s.obs, record=False)
            later = [r for r in ep.steps[i + 1:] if "/" in r.action]
            used = {r.action for r in later if ctx.advertised(route_of(r.action)) is not None}
            if not used:
                tot["unused"] += 1
            elif used <= known:
                tot["redundant"] += 1
                red += 1
            else:
                tot["needed"] += 1
            if later and later[0].action in known:
                tot["next_fetch_known"] += 1
        per_task[ep.task].append(red)
    n_eps = len(test)
    tasks = sorted(per_task)
    means = np.array([np.mean(per_task[t]) for t in tasks]) if tasks else np.zeros(0)
    rng = np.random.default_rng(0)
    boots = [float(np.mean(rng.choice(means, len(means)))) for _ in range(1000)] if len(means) else [0.0]
    return {"searches": tot["searches"], "redundant": tot["redundant"], "needed": tot["needed"],
            "unused": tot["unused"], "next_fetch_known": tot["next_fetch_known"],
            "redundant_share": round(tot["redundant"] / max(1, tot["searches"]), 4),
            "searches_per_episode": round(tot["searches"] / max(1, n_eps), 3),
            "redundant_per_episode": round(tot["redundant"] / max(1, n_eps), 3),
            "redundant_per_task_mean": {"est": round(float(means.mean()), 3) if len(means) else None,
                                        "lo": round(float(np.percentile(boots, 2.5)), 3),
                                        "hi": round(float(np.percentile(boots, 97.5)), 3)},
            "per_task": {t: round(float(np.mean(per_task[t])), 3) for t in tasks}}


def saveable_per_task(tab: Any, name: str, threshold: float | None, redundant: dict[str, Any]) -> dict[str, Any]:
    """Per-task estimate of actions saveable per episode: errors flagged in advance by ``name`` at ``threshold``
    plus redundant searches; false alarms (correct actions that would have been flagged) are listed separately."""
    base = tab.arr["W1"]
    a = tab.arr[name]
    p = np.where(a["abst"], base["p_pos"], a["p_pos"])
    flag = (p >= threshold) if threshold is not None else np.zeros(len(p), dtype=bool)
    tp: dict[str, float] = defaultdict(float)
    fp: dict[str, float] = defaultdict(float)
    n_act: dict[str, float] = defaultdict(float)
    eps: dict[str, set] = defaultdict(set)
    for i, m in enumerate(tab.meta):
        t = m["task"]
        eps[t].add(m["episode"])
        n_act[t] += 1
        if flag[i]:
            (tp if a["y"][i] == 1 else fp)[t] += 1
    per = {}
    for t in sorted(eps):
        n = len(eps[t])
        red = redundant["per_task"].get(t, 0.0)
        per[t] = {"episodes": n, "actions_per_episode": round(n_act[t] / n, 2),
                  "flagged_errors_per_episode": round(tp[t] / n, 3), "redundant_searches_per_episode": red,
                  "saveable_per_episode": round(tp[t] / n + red, 3), "false_alarms_per_episode": round(fp[t] / n, 3)}
    vals = np.array([v["saveable_per_episode"] for v in per.values()])
    acts = np.array([v["actions_per_episode"] for v in per.values()])
    rng = np.random.default_rng(0)
    bi = rng.integers(0, len(vals), size=(1000, len(vals))) if len(vals) else np.zeros((1, 0), dtype=int)
    boots = vals[bi].mean(1) if len(vals) else np.zeros(1)
    return {"predictor": name, "threshold": threshold,
            "mean_saveable_per_episode": {"est": round(float(vals.mean()), 3),
                                          "lo": round(float(np.percentile(boots, 2.5)), 3),
                                          "hi": round(float(np.percentile(boots, 97.5)), 3)},
            "mean_actions_per_episode": round(float(acts.mean()), 2),
            "share_of_actions": round(float(vals.sum() / acts.sum()), 4) if acts.sum() else None,
            "tasks_with_any_saving": int((vals > 0).sum()), "n_tasks": int(len(vals)), "per_task": per}
