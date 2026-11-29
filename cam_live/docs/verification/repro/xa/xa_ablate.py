"""XA stage 6: do useful predictions reach selection? Offline replay of rule ``calibrated_residual``
(``predict.trust.EarnedTrust``, frozen code) over recorded decisions, in decision order, with the recorded choice and
the recorded behaviour probabilities fed back (valid off-policy increments), the run's verified readings
(``la.verified``) and executed results (``la.result``) applied as the agent applies them, and every resolved
prediction scored from the run's prediction registry.

Arms (only the predictions the rule reads are changed; candidates, prior, choices and outcomes are the recorded ones):
  rec       recorded predictions (sanity: reproduces the recorded selection)
  abl       declared (goal-relevant) family predictions set to the family's running reference level at decision
            time (``cal.target``): Q keeps only the structural part (an action without an attributed outcome has 0)
  abl_all   abl + every undeclared family (action.succeeded / action.refused / result.new) at its reference level
  orc       evaluation-only counterfactual: each workshop.run candidate's ``workshop.units.from.<aid>`` mean := the
            hidden expected units (cooldown-aware, ~0 in cooldown), the recorded shape kept; its nll recomputed under
            the injected distribution, so its reliability is earned from its own accuracy on the realised outcomes
  hist      oracle-free: the same prediction := mean realised units of the same station x recipe earlier in the run
            (then the station's, then the run's, 1.0 if none), 0 in cooldown per the run's own earlier runs
  orc_kl0   orc with the KL budget held at kl0 (no off-policy growth of authority)
  orc_kl1   orc with the KL budget at kl_max = 1 nat from the start (authority given)
  hist_kl1  hist with the KL budget at 1 nat from the start

Measures per decision: TV(executed arm, recorded executed), TV(pi_learned, pi0), argmax(pi_learned) != argmax(pi0),
expected oracle quality (hidden mechanics / the world's best, cooldown-aware) of the executed arm distribution, of the
prior as executed (sharpened as the rule sharpens, same floor) and of pi0; KL used / budget, alpha, the declared
family's reliability, the learned-vs-prior wealth.

    python xa_ablate.py OUT.json
"""
from __future__ import annotations

import copy
import dataclasses
import glob
import json
import math
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from xa_common import WS_RUNS, X, Oracle, boot_mean, load_ds, run_meta  # noqa: E402
from xa_recorded import History  # noqa: E402

A5 = "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z"
EPS = 0.02
UNITS = "workshop.units.from."


def registry(path):
    res = {}
    for line in open(path):
        r = json.loads(line)
        d = r.get("data") or {}
        if r.get("op") == "resolve":
            res[d["prediction_id"]] = d
    return res


class Reg:
    """The run's registry; a prediction the arm changed is scored under the changed distribution."""

    def __init__(self, res, mods):
        self.res, self.mods = res, mods

    def get(self, pid):
        from cam_live.predict.dists import record_log_prob
        d = self.res.get(pid)
        if d is None:
            return SimpleNamespace(resolved_at=None)
        nll = d["nll"]
        if pid in self.mods and d.get("resolved_value") is not None and str(d.get("resolved_status")) == "observed":
            try:
                nll = -record_log_prob(self.mods[pid], float(d["resolved_value"]), "observed")
            except Exception:  # noqa: BLE001
                nll = d["nll"]
        return SimpleNamespace(resolved_at=d["resolved_at"], resolved_value=d["resolved_value"],
                               resolved_status=d["resolved_status"], nll=nll)


def set_mean(pd, m):
    """Change a recorded prediction's mean in place, keeping its shape (NB concentration, Bernoulli family)."""
    dist = pd["dist"]
    fam = dist.get("family")
    p = dist.setdefault("params", {})
    if fam == "neg_binomial":
        m = max(float(m), 1e-3)
        p["rate"] = m
        k = float(p.get("concentration") or 1.0)
        dist["std"] = math.sqrt(m + m * m / max(k, 1e-6))
    elif fam == "poisson":
        m = max(float(m), 1e-3)
        p["rate"] = m
        dist["std"] = math.sqrt(m)
    elif fam == "bernoulli":
        m = min(max(float(m), 1e-4), 1 - 1e-4)
        p["p"] = m
        p["logit"] = math.log(m / (1 - m))
        dist["std"] = math.sqrt(m * (1 - m))
    elif fam in ("normal", "student_t"):
        p["loc"] = float(m)
    else:
        return False
    dist["mean"] = float(m)
    return True


def tv(a, b):
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def floor(p, feas):
    nf = max(1, sum(1 for f in feas if f))
    return [(1 - EPS) * a + (EPS / nf if f else 0.0) for a, f in zip(p, feas)]


def trust_cfg(la_config, overrides):
    from cam_live.predict import trust as T
    known = {f.name for f in dataclasses.fields(T.TrustConfig)}
    kw = {k: v for k, v in (la_config or {}).items() if k in known}
    kw.setdefault("prior_pool", "flat")            # the run's code had no pooling / sharpening yet
    kw.setdefault("follow_temperature", 1.0)
    kw.setdefault("sharpen_level", "candidate")
    kw.setdefault("interactions", True)            # the calibrated arms' setting (B runs did not record it)
    kw.update(overrides)
    return T.TrustConfig(**kw)


ARMS = {"rec": {}, "abl": {}, "abl_all": {}, "orc": {}, "hist": {}, "orc_kl0": {"kl_max": 0.1},
        "orc_kl1": {"kl0": 1.0, "kl_max": 1.0}, "hist_kl1": {"kl0": 1.0, "kl_max": 1.0}}


def replay(objdirs, reg_path, la_config, arm, *, ws=None, ds_rows=None):
    """One arm over one run. ws: (Oracle, cooldown) for workshop runs (None: live). Returns per-decision rows."""
    from cam_live.contracts import CandidateEvaluation, OutcomeQuery
    from cam_live.predict import trust as T
    from cam_live.predict.heads import canonical_query
    from cam_live.contracts import Distribution
    base = arm.split("_kl")[0]
    cfg = trust_cfg(la_config, ARMS[arm])
    la = T.EarnedTrust(cfg)
    res = registry(reg_path)
    mods = {}
    reg = Reg(res, mods)
    out = []
    hist = History()
    byd = {r["decision_id"]: r for r in (ds_rows or [])}
    for od in objdirs:
        decs, ver, results = [], [], {}
        for line in open(os.path.join(od, "decisions.jsonl")):
            d = (json.loads(line).get("data") or {}).get("decision")
            if d:
                decs.append(d)
        for line in open(os.path.join(od, "events.jsonl")):
            r = json.loads(line)
            t = r.get("type")
            if t == "verified_outcome" and (r.get("data") or {}).get("signature_checked"):
                o = r["data"]["outcome"]
                ver.append((float(o["evaluated_at"]), float(o["value"]), o["objective_id"]))
            elif t == "action_result":
                results[r["data"]["decision_id"]] = r["data"]
        decs.sort(key=lambda d: float(d["ts"]))
        ver.sort()
        vi = 0
        if ws is not None:
            ws.reset()
            hist.new_objective()
        for d in decs:
            ts = float(d["ts"])
            while vi < len(ver) and ver[vi][0] <= ts:
                la.verified(ver[vi][1], ver[vi][0], ver[vi][2])
                vi += 1
            ar = results.get(d["decision_id"])
            now = float((ar or {}).get("started") or ts)
            cands = copy.deepcopy(d["candidates"])
            for c in cands:
                aid = c["action"]["action_id"]
                op, args = c["action"]["operation"], c["action"]["arguments"] or {}
                for p in c.get("predictions") or []:
                    q = p["query"]
                    f = canonical_query(OutcomeQuery.from_dict(q), [aid]).metric
                    newm = None
                    if base in ("abl", "abl_all") and (q.get("goal_relevant") or base == "abl_all"):
                        tgt = la.cal.target(f, level=T.is_level(f))
                        if tgt is not None and (q.get("goal_relevant") or p["dist"].get("family") == "bernoulli"):
                            newm = tgt
                    elif base == "orc" and ws is not None and q["metric"].startswith(UNITS) and op == "workshop.run":
                        newm = ws.value(op, args, now) * ws.best
                    elif base == "hist" and ws is not None and q["metric"].startswith(UNITS) and op == "workshop.run":
                        newm = hist.est(op, args, now, "life", ws.cooldown)
                    if newm is not None and set_mean(p, newm):
                        mods[p["prediction_id"]] = Distribution.from_dict(p["dist"])
            evs = [CandidateEvaluation.from_dict(c) for c in cands]
            prior = [float((e.extras or {}).get("prior_logp", 0.0)) for e in evs]
            feas = [bool(e.feasible) for e in evs]
            p, info = la.decide(evs, prior, feas)
            pf = floor(p, feas)
            keys = [T._class_key(e.action) for e in evs]
            if cfg.follow_temperature < 1.0:
                px = (T.sharpen_classes(info["pi0"], keys, cfg.follow_temperature, within=cfg.sharpen_level == "class")
                      if cfg.sharpen_level != "candidate" else T.sharpen(info["pi0"], cfg.follow_temperature))
            else:
                px = list(info["pi0"])
            pxf = floor(px, feas)
            rec_p = [float(x) for x in (d.get("probabilities") or pf)]
            row = {"decision_id": d["decision_id"], "pf": pf, "kl": float(info["kl"]),
                   "budget": float(info["kl_budget"]), "alpha": float(info["alpha"]),
                   "tv_rec": tv(pf, rec_p) if len(rec_p) == len(pf) else None,
                   "tv_pi0": tv(info["pi_learned"], info["pi0"]),
                   "tv_exec_prior": tv(pf, pxf),
                   "argmax_changed": float(int(np.argmax(info["pi_learned"])) != int(np.argmax(info["pi0"]))),
                   "w_plus": float(la.learned.w_plus), "validated": bool(info["validated"])}
            rel = [r for r, e in zip(info["reliability"], evs) if r is not None and e.action.operation == "workshop.run"]
            row["rho_runs"] = float(np.mean(rel)) if rel else None
            if ws is not None:
                qs = [ws.value(e.action.operation, e.action.arguments or {}, now) for e in evs]
                row["q_arm"] = sum(a * b for a, b in zip(pf, qs))
                row["q_prior_exec"] = sum(a * b for a, b in zip(pxf, qs))
                row["q_pi0"] = sum(a * b for a, b in zip(info["pi0"], qs))
                row["q_recorded"] = sum(a * b for a, b in zip(rec_p, qs)) if len(rec_p) == len(qs) else None
                fb = ws.feasible_best(now)
                row["q_best_in_set"] = max(qs)
                row["q_feasible_best"] = fb
            out.append(row)
            chosen = int(d["chosen_index"])
            la.note(d["decision_id"], chosen, rec_p if len(rec_p) == len(pf) else pf, evs, info)
            if ar is not None and str(ar.get("status")) != "needs_approval":
                a = evs[chosen].action
                issued = {canonical_query(OutcomeQuery.from_dict(q), [a.action_id]).metric
                          for q in ar.get("expected_outcomes") or []}
                la.result(d["decision_id"], issued)
            if ws is not None:
                r = byd.get(d["decision_id"])
                if r is not None:
                    ws.observe(r, now)
                    hist.observe(r, now)
            la.refresh(reg)
        while vi < len(ver):
            la.verified(ver[vi][1], ver[vi][0], ver[vi][2])
            vi += 1
        la.refresh(reg)
    return out, la.summary() if hasattr(la, "summary") else {}


def summarise(rows, ref_rows=None):
    s = {}
    for k in ("q_arm", "q_prior_exec", "q_pi0", "q_recorded", "tv_rec", "tv_pi0", "tv_exec_prior", "argmax_changed",
              "kl", "budget", "alpha", "rho_runs", "q_best_in_set", "q_feasible_best"):
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            s[k] = float(np.mean(v))
    if "q_arm" in s:
        d = [r["q_arm"] - r["q_prior_exec"] for r in rows if r.get("q_arm") is not None]
        s["q_arm_minus_prior_exec"] = boot_mean(d)
    if ref_rows is not None:
        s["tv_vs_arm_rec"] = float(np.mean([tv(a["pf"], b["pf"]) for a, b in zip(rows, ref_rows)]))
        s["argmax_vs_arm_rec"] = float(np.mean([float(int(np.argmax(a["pf"])) != int(np.argmax(b["pf"])))
                                                for a, b in zip(rows, ref_rows)]))
    s["final_w_plus"] = rows[-1]["w_plus"] if rows else None
    s["validated_share"] = float(np.mean([r["validated"] for r in rows])) if rows else None
    s["n"] = len(rows)
    return s


def main(out):
    result = {"workshop": {"per_run": {}, "pooled": {}}, "live_a5": {}}
    pooled = defaultdict(list)
    for name in WS_RUNS:
        meta = run_meta(name)
        run = f"{X}/data/la/{name[3:]}"
        objdirs = sorted(glob.glob(run + "/obj*"))
        rows_ds = load_ds(name)["rows"]
        per = {}
        ref = None
        for arm in ARMS:
            ws = Oracle(int(meta["world_seed"]), float(meta.get("cooldown_s") or 0.0))
            rows, _ = replay(objdirs, run + "/prediction_registry.jsonl", meta.get("la_config"), arm, ws=ws,
                             ds_rows=rows_ds)
            if arm == "rec":
                ref = rows
            per[arm] = summarise(rows, ref)
            pooled[arm].append((rows, ref))
            print(name, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in per[arm].items()
                                         if k in ("q_arm", "q_prior_exec", "q_recorded", "tv_rec", "tv_pi0",
                                                  "argmax_changed", "kl", "budget", "rho_runs", "final_w_plus")}),
                  flush=True)
        result["workshop"]["per_run"][name] = {"arm": meta["arm"], "world_seed": meta["world_seed"], "arms": per}
    for arm, lst in pooled.items():
        rows = [r for rr, _ in lst for r in rr]
        refs = [r for _, ref in lst for r in ref]
        result["workshop"]["pooled"][arm] = summarise(rows, refs)
    # live attempt 5 (Ornith): no oracle; recorded vs ablated
    la_cfg = {"interactions": True, "prior_pool": "generated", "prior_strength": 1.0, "follow_temperature": 0.5,
              "sharpen_level": "candidate"}
    ref = None
    for arm in ("rec", "abl", "abl_all"):
        rows, _ = replay([A5], A5 + "/learner/prediction_registry.jsonl", la_cfg, arm)
        if arm == "rec":
            ref = rows
        result["live_a5"][arm] = summarise(rows, ref)
        print("live_a5", arm, json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                          for k, v in result["live_a5"][arm].items()}), flush=True)
    json.dump(result, open(out, "w"), indent=1, default=float)
    print("POOLED")
    for arm, s in result["workshop"]["pooled"].items():
        print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                               if not isinstance(v, dict)}), "dq", s.get("q_arm_minus_prior_exec"))


if __name__ == "__main__":
    main(sys.argv[1])
