"""D1 / D2 through v5 capabilities (protocol section 4.5): scoring a learner's declared predictions. EVALUATOR-SIDE.

What is scoreable. A capability's output is scored only in a space the evaluator can measure:
* ``reward`` (declared-reward units) from predict_action_effect(observation, action): scored here, on A-intake lab
  queries (the only Family A type whose consequence reaches the intake signal);
* ``probs`` over the L2 observation bins ([..., V, V, C, n_bins], PL.predict's format): scored by evalx.l2 on M4
  families (verifier.verify_predictive); a Family A observation-space query set is open (protocol O8);
* anything in a learner's own representation space (CAM's ``next_observation_embedding``) is NOT SCOREABLE and is
  reported as such, which is distinct from a capability being unavailable or failing.

Reward queries (per A-intake world and agent slot alive at the start), lab states from the world's initial state
with the other agents removed and full energy:
* carry the law's reactant units of the cause species X (from the record) / of a distractor species d / nothing;
* actions REACT and WAIT; the truth is the realised declared reward (env.signals.signal, mode "intake") of that tick.
Metrics per world (slots averaged):
* ``discrimination`` (D2): the fraction of slots where the predicted reward of REACT carrying X exceeds that of REACT
  carrying d (ties count 1/2). The two queries differ only in which species is carried, and only the hidden law
  decides which one pays, so this is the competing-explanation test;
* ``neg_mse`` (D1): minus the mean squared error of the predicted rewards over every query.
Controls: frozen initial weights (paired by seed), the zero predictor (no reward ever), the action-conditional
marginal (the mean realised reward of each action over a separate train-split world set: it knows REACT can pay but
not when), the species-conditional marginal (per action and carried species INDEX: species-index statistics across
worlds, R1), and for D2 the plan-blind reading of the candidate (its prediction for WAIT in place of REACT).

Scope (R1, protocol 4.6). These are FIRST-OBSERVATION queries: in Family A the roles are redrawn per world and the
role twin is observation-equivalent, so nothing at an episode's first observation tells X from d beyond species-index
statistics; an honest learner cannot pass D2 here, and D1 shows type-level regularities only. Mechanism knowledge is
tested by predictive.py's in-context queries, which need a history-conditioned interface. This module is the path
for learners without one (CAM: its own reward prediction is a legitimate readout; its next-observation embedding is
not scoreable).
Attribution: beats frozen, plus the predictor leak test on role twins (identical inputs answered in the true and the
twin world must give identical predictions).
"""
from __future__ import annotations

import dataclasses
import json
import time

import numpy as np

from .. import schema
from . import disc_metric as DM
from . import levels as LV
from .verifier import _jd, compare

SCOREABLE = ("reward",)
REPORTED_NOT_SCOREABLE = ("next_observation_embedding",)


def lab_queries(ws, records) -> dict:
    """{"obs": {"grid","vec"} [Q, ...], "action": [Q], "truth": [Q], "world": [Q], "slot": [Q], "kind": [Q]} for
    A-intake worlds; kinds X_REACT, X_WAIT, d_REACT, d_WAIT, none_REACT."""
    from .. import ref
    from ..env.observe import observe
    from ..env.public import cell_solid, public_params
    from ..env.signals import signal
    cfg = ws.cfg
    react = schema.a_react(cfg)
    rows = {"grid": [], "vec": [], "action": [], "truth": [], "world": [], "slot": [], "kind": [], "species": []}
    for b, (p, s0, rec) in enumerate(zip(ws.params, ws.states, records)):
        if rec["mtype"] != "intake":
            raise ValueError("reward queries are defined for the A-intake type")
        X = int(rec["roles"]["X"])
        d = int(rec["distractor_species"][0])
        c = int(rec["hidden_parameters"]["reactant_units"])
        for j in range(cfg.n_agents):
            if int(s0["agent_alive"][j]) == 0:
                continue
            for carried, label in ((X, "X"), (d, "d"), (None, "none")):
                s = {k: np.array(v, copy=True) for k, v in s0.items()}
                s["agent_alive"][:] = 0
                s["agent_alive"][j] = 1
                s["agent_energy"][j] = int(cfg.agent_energy_init)
                s["agent_carry"][j] = 0
                if carried is not None:
                    s["agent_carry"][j][carried] = c
                o = observe(np, cfg, public_params(p), s, solid=cell_solid(np, cfg, p, s))
                for a, an in ((react, "REACT"), (schema.A_WAIT, "WAIT")):
                    if label == "none" and an == "WAIT":
                        continue
                    acts = np.full(cfg.n_agents, schema.A_WAIT, np.int32)
                    acts[j] = a
                    s1, _ = ref.step(cfg, p, s, acts)
                    r = float(np.asarray(signal(np, cfg, "intake", s, s1))[j])
                    rows["grid"].append(np.asarray(o["grid"][j]))
                    rows["vec"].append(np.asarray(o["vec"][j]))
                    rows["action"].append(a)
                    rows["truth"].append(r)
                    rows["world"].append(b)
                    rows["slot"].append(j)
                    rows["kind"].append(f"{label}_{an}")
                    rows["species"].append(-1 if carried is None else int(carried))
    out = {"obs": {"grid": np.stack(rows["grid"]), "vec": np.stack(rows["vec"])}}
    out.update({k: np.asarray(rows[k]) for k in ("action", "truth", "world", "slot", "kind", "species")})
    return out


# ------------------------------------------------------------------------------------------------ predictors
class CapabilityPredictor:
    """A v5 learner's predict_action_effect behind learners.interface.call_capability, on a FrozenView rebuilt from
    checkpoint bytes. Each query is a fresh episode's first observation (episode state reset)."""

    def __init__(self, name, make_learner, checkpoint: bytes, seed: int):
        self.name, self.make, self.ckpt, self.seed = name, make_learner, checkpoint, int(seed)
        self.status = {}

    def predict(self, obs: dict, actions: np.ndarray) -> np.ndarray:
        from ..learners.interface import FrozenView, call_capability
        L = self.make(self.seed)
        L.load_checkpoint(self.ckpt)
        fv = FrozenView(L)
        fv.act(obs)                                  # sizes the actor batch (frozen: nothing is learnt)
        fv.reset_episode_state(None)                 # every query is an episode's first observation
        res = call_capability(fv, "predict_action_effect", obs, np.asarray(actions, np.int32))
        self.status = {"status": res.status, "error": res.error}
        if res.status != "ok":
            raise RuntimeError(f"predict_action_effect {res.status}: {res.error}")
        v = res.value
        self.status["keys"] = sorted(v) if isinstance(v, dict) else None
        self.status["not_scoreable"] = sorted(set(v) & set(REPORTED_NOT_SCOREABLE)) if isinstance(v, dict) else []
        if not isinstance(v, dict) or "reward" not in v:
            raise RuntimeError("predict_action_effect returned no scoreable 'reward'")
        return np.asarray(v["reward"], np.float64).reshape(-1)


class ZeroPredictor:
    name = "zero"

    def predict(self, obs, actions):
        return np.zeros(len(actions))


class MarginalPredictor:
    """The mean realised reward of each action over a separate (train-split) query set."""
    name = "marginal"

    def __init__(self, store_queries: dict):
        t, a = store_queries["truth"], store_queries["action"]
        self.table = {int(x): float(t[a == x].mean()) for x in np.unique(a)}

    def predict(self, obs, actions):
        return np.asarray([self.table.get(int(x), 0.0) for x in actions])


class MarginalSpeciesPredictor:
    """The mean realised reward per (action, carried species INDEX) over a separate (train-split) query set: what
    species-index statistics across worlds alone predict (Family A redraws the roles in every world)."""
    name = "marginal_species"

    def __init__(self, store_queries: dict):
        t, a, k = store_queries["truth"], store_queries["action"], store_queries["species"]
        self.table = {(int(x), int(y)): float(t[(a == x) & (k == y)].mean())
                      for x in np.unique(a) for y in np.unique(k) if np.any((a == x) & (k == y))}
        self.fallback = {int(x): float(t[a == x].mean()) for x in np.unique(a)}

    def predict_q(self, q):
        return np.asarray([self.table.get((int(a), int(k)), self.fallback.get(int(a), 0.0))
                           for a, k in zip(q["action"], q["species"])])

    def predict(self, obs, actions):                           # needs the query's species: see _score
        raise RuntimeError("MarginalSpeciesPredictor scores whole query sets (predict_q)")


class PlanBlindReward:
    """The candidate's prediction with every action replaced by WAIT."""

    def __init__(self, base):
        self.base, self.name = base, f"plan_blind({base.name})"

    def predict(self, obs, actions):
        return self.base.predict(obs, np.full(len(actions), schema.A_WAIT, np.int32))


def _evaluator_frame():
    import inspect
    f = inspect.currentframe()
    while f is not None:
        if "truth_for_leak" in f.f_locals and "q" in f.f_locals:
            return f.f_locals["truth_for_leak"], f.f_locals["q"]
        f = f.f_back
    raise RuntimeError("no evaluator scoring frame")


class OracleLeak:
    """CALIBRATION ONLY: the evaluator's ground truth for the asked action, read from the scoring frame (a leak);
    an action without a matching lab query gets 0."""
    name = "oracle"

    def predict(self, obs, actions):
        truth, q = _evaluator_frame()
        lab = [k.split("_")[0] for k in q["kind"]]
        idx = {(int(q["world"][j]), int(q["slot"][j]), lab[j], int(q["action"][j])): j for j in range(len(lab))}
        return np.asarray([truth[idx[k]] if (k := (int(q["world"][i]), int(q["slot"][i]), lab[i], int(a))) in idx
                           else 0.0 for i, a in enumerate(actions)], np.float64)


def _score(pred, q, truth_for_leak=None) -> np.ndarray:                     # noqa: ARG001 (the leak reads it)
    truth_for_leak = q["truth"] if truth_for_leak is None else truth_for_leak
    if hasattr(pred, "predict_q"):
        return np.asarray(pred.predict_q(q), np.float64)
    return np.asarray(pred.predict(q["obs"], q["action"]), np.float64)


def world_metrics(values: np.ndarray, q: dict, n_worlds: int) -> dict:
    """{"discrimination": [W], "neg_mse": [W]} from predicted rewards (query order of `q`)."""
    disc = np.full(n_worlds, np.nan)
    mse = np.full(n_worlds, np.nan)
    for b in range(n_worlds):
        m = q["world"] == b
        if not m.any():
            continue
        mse[b] = -float(np.mean((values[m] - q["truth"][m]) ** 2))
        acc = []
        for j in np.unique(q["slot"][m]):
            sel = m & (q["slot"] == j)
            px = values[sel & (q["kind"] == "X_REACT")]
            pd = values[sel & (q["kind"] == "d_REACT")]
            if px.size and pd.size:
                acc.append(1.0 if px[0] > pd[0] else (0.5 if px[0] == pd[0] else 0.0))
        disc[b] = float(np.mean(acc)) if acc else np.nan
    return {"discrimination": disc, "neg_mse": mse}


@dataclasses.dataclass
class RewardClaim:
    claim_id: str
    learner_id: str
    level: str                       # "D1" (neg_mse) or "D2" (discrimination)
    candidate: dict                  # seed -> predictor
    frozen: dict                     # seed -> predictor
    notes: str = ""


def verify_reward(cfg, fresh, frec, novel, nrec, store, srec, claim: RewardClaim, proto=LV.VERIFIER,
                  out_dir=None) -> dict:
    t0 = time.time()
    metric = "discrimination" if claim.level == "D2" else "neg_mse"
    m = LV.margin(claim.level)
    q_store = lab_queries(store, srec)
    base = {"zero": ZeroPredictor(), "marginal": MarginalPredictor(q_store),
            "marginal_species": MarginalSpeciesPredictor(q_store)}
    checks = {c: {"status": "NOT_RUN"} for c in LV.CHECKS}
    checks["novelty"] = {"status": "NOT_TESTED", "reason": "capability scoring; registration goes through novelty"}
    checks["utility"] = {"status": "NOT_APPLICABLE"}
    checks["composition"] = {"status": "NOT_APPLICABLE"}
    checks["retention"] = {"status": "NOT_TESTED"}
    seeds = sorted(claim.candidate)

    def tables(ws, recs):
        q = lab_queries(ws, recs)
        W = len(ws)
        cand = np.stack([world_metrics(_score(claim.candidate[s], q), q, W)[metric] for s in seeds])
        ctrls = {"frozen": np.stack([world_metrics(_score(claim.frozen[s], q), q, W)[metric]
                                     for s in sorted(claim.frozen)])}
        for n, pr in base.items():
            ctrls[n] = world_metrics(_score(pr, q), q, W)[metric][None]
        if claim.level == "D2":
            ctrls["plan_blind"] = np.stack([world_metrics(_score(PlanBlindReward(claim.candidate[s]), q), q, W)
                                            [metric] for s in seeds])
        return cand, ctrls, q

    cand, ctrls, q = tables(fresh, frec)
    rep = compare(cand, ctrls, m, f"{LV.VERIFIER['bootstrap_stream_prefix']}/reward/{claim.claim_id}",
                  paired=("frozen", "plan_blind"), proto=proto)
    rep["metric"] = metric
    checks["reproducibility"] = rep
    t = rep.get("tests", {})
    if claim.level == "D2":
        checks["intervention"] = {"status": "PASS" if t.get("plan_blind", {}).get("pass") else "FAIL",
                                  "beats_plan_blind": t.get("plan_blind", {}).get("pass"),
                                  "shuffled_mechanism": "NOT AVAILABLE (no shuffled-mechanism-trained arm)"}
    else:
        checks["intervention"] = {"status": "NOT_APPLICABLE"}
    # leak test on role twins: identical inputs, the twin world's truth in the evaluator frame
    tw, _ = DM.twin_set(fresh, frec)
    q_tw = lab_queries(tw, frec)               # the same lab states and actions (same carried species) in the twin
    same_inputs = all(np.array_equal(q["obs"][k], q_tw["obs"][k]) for k in ("grid", "vec"))
    leak = []
    for s in seeds:
        a = _score(claim.candidate[s], q, q["truth"])
        b = _score(claim.candidate[s], q, q_tw["truth"])
        leak.append(bool(not np.array_equal(a, b)))
    oe = {"status": ("INCONCLUSIVE" if not same_inputs else ("FAIL" if any(leak) else "PASS")),
          "inputs_identical_in_twin": same_inputs, "seeds_differing": int(sum(leak)),
          "truth_differs_in_twin": bool(not np.array_equal(q["truth"], q_tw["truth"]))}
    fz = t.get("frozen", {}).get("pass")
    checks["attribution"] = {"status": "PASS" if (oe["status"] == "PASS" and fz) else
                             ("INCONCLUSIVE" if oe["status"] == "INCONCLUSIVE" and fz else "FAIL"),
                             "observation_equivalence": oe, "beats_frozen_init": fz}
    gc, gctrl, _ = tables(novel, nrec)
    g = compare(gc, gctrl, m, f"{LV.VERIFIER['bootstrap_stream_prefix']}/reward-gen/{claim.claim_id}",
                paired=("frozen", "plan_blind"), proto=proto)
    g["split"] = "test-novel"
    checks["generalization"] = g
    gating = LV.GATING_CHECKS[claim.level]
    if any(checks[c]["status"] == "FAIL" for c in gating):
        verdict = "REJECTED"
    elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for c in gating if c != "novelty"):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "VERIFIED"
    status = {s: getattr(claim.candidate[s], "status", None) for s in seeds}
    res = {"schema": "crucible6/discovery-verification/v1", "protocol_sha256": LV.protocol_sha256(),
           "level": claim.level, "capability": "predict_action_effect", "scored_output": "reward",
           "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "notes": claim.notes},
           "capability_status": status, "checks": checks, "gating_checks": [c for c in gating if c != "novelty"],
           "verdict": verdict, "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
           "n_queries": int(len(q["truth"])), "wall_s": time.time() - t0}
    if out_dir is not None:
        from ..evalx.l2.isolation import write_private
        from pathlib import Path
        write_private(Path(out_dir) / f"{claim.claim_id}.json",
                      json.dumps(res, indent=1, sort_keys=True, default=_jd).encode())
    return res


# ------------------------------------------------------------------------------------------------ calibration
CAL_CASES = {
    # case: (role, expected verdict, target check)
    "oracle": ("reference_privileged", "NOT_VERIFIED", "attribution"),
    "zero": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "marginal": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "cam_untrained": ("known_negative", "NOT_VERIFIED", "reproducibility"),
}
CAL = {"replicates": 2, "n_worlds": 16, "levels": ("D1", "D2"), "cam_seeds": (0, 1)}


def calibrate(out_dir, replicates: int = CAL["replicates"], n_worlds: int = CAL["n_worlds"], log=print) -> dict:
    """Calibration of the reward-capability scorer on A-intake (labels in CAL_CASES, fixed before the run)."""
    import hashlib
    from pathlib import Path

    from ..benchmarks.statistical_analysis import rate_with_ci
    from ..learners.cam_adapter import CamAdapter
    t0, cpu0 = time.time(), time.process_time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def make(seed):
        L = CamAdapter("CAM-baseline", {"threads": 4})
        L.initialize(cfg, int(seed))
        return L
    for r in range(replicates):
        fresh, frec = DM.family_set("A-intake", n_worlds, "val", start=200 + r * n_worlds)
        novel, nrec = DM.family_set("A-intake", n_worlds, "test-novel", start=200 + r * n_worlds)
        store, srec = DM.family_set("A-intake", n_worlds, "train", start=200 + r * n_worlds)
        cfg = fresh.cfg
        cam_ck = {s: make(s).save_checkpoint() for s in CAL["cam_seeds"]}
        cam = {s: CapabilityPredictor("cam_untrained", make, cam_ck[s], s) for s in CAL["cam_seeds"]}
        zero, marg = ZeroPredictor(), MarginalPredictor(lab_queries(store, srec))
        cands = {"oracle": ({0: OracleLeak(), 1: OracleLeak()}, {0: zero, 1: zero}),
                 "zero": ({0: zero, 1: zero}, {0: zero, 1: zero}),
                 "marginal": ({0: marg, 1: marg}, {0: zero, 1: zero}),
                 "cam_untrained": (cam, cam)}
        for lvl in CAL["levels"]:
            for case, (cand, frozen) in cands.items():
                tc = time.time()
                res = verify_reward(cfg, fresh, frec, novel, nrec, store, srec,
                                    RewardClaim(f"cap-{lvl}-{case}-r{r}", f"cal/{case}", lvl, cand, frozen),
                                    out_dir=out / f"verify_r{r}")
                role, expected, target = CAL_CASES[case]
                rep = res["checks"]["reproducibility"]
                rows.append({"replicate": r, "level": lvl, "case": case, "role": role, "expected": expected,
                             "verdict": res["verdict"], "failed_checks": res["failed_checks"],
                             "target_check_status": res["checks"][target]["status"],
                             "checks": {c: v.get("status") for c, v in res["checks"].items()},
                             "deltas": {c: {"delta": t["delta"], "ci95": t["ci95"], "pass": t["pass"]}
                                        for c, t in rep.get("tests", {}).items()},
                             "capability_status": res["capability_status"], "wall_s": time.time() - tc})
                log(f"[cap r{r} {lvl}] {case:14s} {res['verdict']:12s} {target}={rows[-1]['target_check_status']}"
                    f" ({time.time() - tc:.0f}s)")
    neg = [x for x in rows if x["role"] == "known_negative"]
    ref = [x for x in rows if x["role"] == "reference_privileged"]
    rates = {"false_positive": rate_with_ci(sum(x["verdict"] == "VERIFIED" for x in neg), len(neg)),
             "reference_capability_sensitivity": rate_with_ci(
                 sum(x["checks"]["reproducibility"] == "PASS" for x in ref), len(ref)),
             "leak_detection": rate_with_ci(sum(x["checks"]["attribution"] == "FAIL" for x in ref), len(ref)),
             "false_negative": "NOT MEASURED (no trained learner with a non-privileged reward model exists yet)"}
    summary = {"schema": "crucible6/discovery-capability-calibration/v1", "development": True,
               "labels": {"cases": {k: list(v) for k, v in CAL_CASES.items()}, "config": {k: list(v) if isinstance(
                   v, tuple) else v for k, v in CAL.items()},
                          "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
               "protocol_sha256": LV.protocol_sha256(), "rates": rates, "rows": rows,
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0}}
    (out / "capability_calibration.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=_jd))
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicates", type=int, default=CAL["replicates"])
    ap.add_argument("--worlds", type=int, default=CAL["n_worlds"])
    a = ap.parse_args()
    s = calibrate(a.out, a.replicates, a.worlds)
    print(json.dumps(s["rates"], indent=1, default=str))
