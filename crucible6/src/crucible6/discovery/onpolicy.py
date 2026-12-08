"""ON-POLICY D1 / D2 for learners whose prediction conditions on their own episode state (CAM; protocol section 4.7,
R1). EVALUATOR-SIDE.

CAM's predict_action_effect advances its own belief on the current observation (a copy, nothing committed) and
predicts the declared reward of an action; an evaluator cannot hand it a scripted history (its belief records its own
sampled actions). So the queries come from the learner's OWN frozen episodes: the learner acts on fresh A-intake
worlds through a FrozenView (object path, observe forwarded for episode state only, learning blocked), and at every
tick where an actor is at a DECISION POINT the evaluator asks, before act(), for the predicted reward of REACT and of
WAIT for every actor (two calls; side-effect free), and computes the truth by forking the simulator (the actor alone
takes REACT or WAIT, the others WAIT; intake signal).

Decision points (evaluator-side, from the hidden record): an alive actor carrying at least the law's reactant units of
the cause species X ("X" kind: REACT pays) or, carrying fewer than that of X, at least as many units of a distractor
species ("d" kind: REACT does not pay). ``in_context``: the actor has already been credited by its own REACT of the
law earlier in the episode (it has evidence from this world).

Metrics per world (the unit; C6-SCI-3): D1 ``auc`` of the predicted REACT reward separating decision points where
REACT pays (truth > 0) from those where it does not; D2 ``discrimination`` = AUC of predicted REACT reward of X-kind
over d-kind points (the competing explanations: the carried X / the carried d is the fuel). A world without both kinds
(D2) or both truth classes (D1) is NaN (dropped, counted). Controls: the zero predictor and the species-index marginal
(capability_scoring.MarginalSpeciesPredictor on a train-split first-observation store), and for D2 the plan-blind
reading (the candidate's WAIT prediction as the score), on the SAME decision points; and the learner's own initial
weights on ITS own on-policy episodes (paired by seed; a different query distribution, so it is reported and gating
as a level, not as a pairwise difference of identical queries). Leak test: the predictions are made by a FrozenView
that receives only observations; the evaluator's truth never enters a call (an in-process peek is the only leak
path, as for every learner; not separately tested here). Only `reward` is scored; `p_episode_end` is reported.
"""
from __future__ import annotations

import time

import numpy as np

from .. import schema


def _decision_points(state: dict, records: list, B: int, A: int):
    carry = np.asarray(state["agent_carry"]).reshape(B, A, -1)
    alive = np.asarray(state["agent_alive"]).reshape(B, A) > 0
    out = []
    for b, rec in enumerate(records[:B]):
        X = int(rec["roles"]["X"])
        c = int(rec["hidden_parameters"]["reactant_units"])
        ds = [int(k) for k in rec["distractor_species"] if int(k) != X]
        for j in range(A):
            if not alive[b, j]:
                continue
            if carry[b, j, X] >= c:
                out.append((b, j, "X", X))
            else:
                d = next((k for k in ds if carry[b, j, k] >= c), None)
                if d is not None:
                    out.append((b, j, "d", d))
    return out


def run(cfg, learner_view, ws, records, T: int | None = None, log=None) -> dict:
    """One frozen on-policy episode per world of A-intake ``ws`` with predictions at decision points. Returns
    {"rows": [...], "calls": {...}, "ticks": T}."""
    import jax
    import jax.numpy as jnp

    from .. import ref
    from ..env.capabilities import Action
    from ..env.experience import Transition
    from ..env.observation import ObservationLayout
    from ..env.signals import signal
    from ..learners.interface import EvaluationViolation, call_capability
    from . import disc_metric as DM
    from . import rollout as RO
    if any(r["mtype"] != "intake" for r in records):
        raise ValueError("on-policy reward queries are defined for A-intake")
    T = int(T or cfg.horizon)
    obs_of, tick = RO._world_fns(cfg, DM.attributed_detector(cfg))
    obs_fn, tick_fn = jax.jit(obs_of), jax.jit(tick)
    pp, ps = ws.padded()
    aux = {k: jnp.asarray(v) for k, v in DM.record_aux(records).items()}
    layout = ObservationLayout(cfg)
    B, A = len(ws), cfg.n_agents
    N = B * A
    react = schema.a_react(cfg)
    state = {k: jnp.asarray(v) for k, v in ps.items()}
    obs = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, state)).items()}
    learner_view.reset_episode_state(None)
    credited_before = np.zeros((B, A), bool)
    rows = []
    calls = {"ok": 0, "failed": 0, "unavailable": 0, "errors": []}
    observe_ok = True
    for t in range(T):
        o5 = layout.split({k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()})
        st_np = {k: np.asarray(v) for k, v in jax.device_get(state).items()}
        dps = _decision_points(st_np, records, B, A)
        if dps:
            preds = {}
            for name, a in (("REACT", react), ("WAIT", schema.A_WAIT)):
                res = call_capability(learner_view, "predict_action_effect", o5,
                                      Action(np.full(N, a, np.int32), None))
                calls[res.status if res.status in calls else "failed"] += 1
                if res.status != "ok":
                    if len(calls["errors"]) < 4:
                        calls["errors"].append(res.error)
                    preds[name] = None
                    continue
                v = res.value
                preds[name] = (np.asarray(v.get("reward"), np.float64).reshape(N) if isinstance(v, dict)
                               and "reward" in v else None)
                if isinstance(v, dict) and "p_episode_end" in v:
                    preds[name + "_end"] = np.asarray(v["p_episode_end"], np.float64).reshape(N)
            for (b, j, kind, k) in dps:
                sb = {kk: np.array(vv[b], copy=True) for kk, vv in st_np.items()}
                truth = {}
                for name, a in (("REACT", react), ("WAIT", schema.A_WAIT)):
                    acts = np.full(A, schema.A_WAIT, np.int32)
                    acts[j] = a
                    s1, _ = ref.step(cfg, ws.params[b], sb, acts)
                    truth[name] = float(np.asarray(signal(np, cfg, "intake", sb, s1))[j])
                n = b * A + j
                rows.append({"world": b, "actor": j, "t": t, "kind": kind, "species": int(k),
                             "in_context": bool(credited_before[b, j]),
                             "pred_react": None if preds.get("REACT") is None else float(preds["REACT"][n]),
                             "pred_wait": None if preds.get("WAIT") is None else float(preds["WAIT"][n]),
                             "truth_react": truth["REACT"], "truth_wait": truth["WAIT"]})
        action = learner_view.act(o5)
        act = np.asarray(getattr(action, "physical_action_id", action), np.int32).reshape(B, A)
        s1, rec, world, chk = tick_fn(pp, state, jnp.asarray(act), aux)
        rec = jax.device_get(rec)
        obs2 = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, s1)).items()}
        credited_before |= np.asarray(rec["disc_agents"], bool)
        if observe_ok:
            alive1 = np.asarray(s1["agent_alive"]) > 0
            active = np.asarray(rec["valid"], bool)
            r = np.asarray(signal(jnp, cfg, "intake", state, s1))
            tr = Transition(o5, action, layout.split({k: v.reshape((N,) + v.shape[2:]) for k, v in obs2.items()}),
                            np.where(active, r, 0.0).reshape(-1).astype(np.float32), (active & ~alive1).reshape(-1),
                            ((active & alive1).reshape(-1) if t == T - 1 else np.zeros(N, bool)), active.reshape(-1))
            try:
                learner_view.observe(tr)
            except EvaluationViolation:
                observe_ok = False
        state, obs = s1, obs2
        if log and t % 64 == 0:
            log(f"[onpolicy] t={t} decision points so far {len(rows)}")
    return {"rows": rows, "calls": calls, "ticks": T, "n_worlds": B}


def _auc(pos, neg) -> float:
    if not pos or not neg:
        return np.nan
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def world_metrics(rows: list, n_worlds: int, score="pred_react", in_context: bool | None = None) -> dict:
    """{"auc": [W], "discrimination": [W], "n": [W]} from on-policy rows (score: a row key or a callable)."""
    f = (lambda r: r[score]) if isinstance(score, str) else score
    auc, disc, n = (np.full(n_worlds, np.nan) for _ in range(3))
    for b in range(n_worlds):
        R = [r for r in rows if r["world"] == b and (in_context is None or r["in_context"] == in_context)]
        R = [r for r in R if f(r) is not None and np.isfinite(f(r))]
        n[b] = len(R)
        auc[b] = _auc([f(r) for r in R if r["truth_react"] > 0], [f(r) for r in R if r["truth_react"] <= 0])
        disc[b] = _auc([f(r) for r in R if r["kind"] == "X"], [f(r) for r in R if r["kind"] == "d"])
    return {"auc": auc, "discrimination": disc, "n": n}


def _compare(cfg, cand_runs, frozen_runs, ms, level, stream, proto):
    from . import levels as LV
    from .verifier import compare
    metric = "discrimination" if level == "D2" else "auc"
    seeds = sorted(cand_runs)
    W = next(iter(cand_runs.values()))["n_worlds"]
    react = schema.a_react(cfg)

    def tab(runs, score="pred_react"):
        return np.stack([world_metrics(runs[s]["rows"], W, score)[metric] for s in sorted(runs)])
    cand = tab(cand_runs)
    ctrls = {"frozen": tab(frozen_runs),
             "zero": np.stack([world_metrics(cand_runs[s]["rows"], W, lambda r: 0.0)[metric] for s in seeds]),
             "marginal_species": np.stack([world_metrics(cand_runs[s]["rows"], W, lambda r: ms.table.get(
                 (react, int(r["species"])), ms.fallback.get(react, 0.0)))[metric] for s in seeds])}
    if level == "D2":
        ctrls["plan_blind"] = tab(cand_runs, "pred_wait")
    rep = compare(cand, ctrls, LV.margin(level), stream, paired=("frozen", "zero", "marginal_species", "plan_blind"),
                  proto=proto, ties="exclude")
    rep["metric"] = metric
    rep["unit"] = {"independent_unit": "world (layout)", "n_worlds": int(W),
                   "within_unit": "the world's decision points (both actors, the whole episode)"}
    rep["decision_points"] = {int(s): len(cand_runs[s]["rows"]) for s in seeds}
    rep["in_context_points"] = {int(s): int(sum(r["in_context"] for r in cand_runs[s]["rows"])) for s in seeds}
    rep["metric_split"] = {k: (float(np.nanmean(np.stack([world_metrics(cand_runs[s]["rows"], W, "pred_react", v)
                                                           [metric] for s in seeds])))
                               if any(rep["decision_points"].values()) else None)
                           for k, v in (("in_context", True), ("before_evidence", False))}
    return rep


def verify(cfg, fresh_runs: tuple, novel_runs: tuple, store_q: dict, level: str, claim_id: str, proto=None) -> dict:
    """D1 (auc) / D2 (discrimination) from on-policy runs. fresh_runs / novel_runs: (candidate, frozen), each
    seed -> run() output on the fresh / test-novel set; store_q: capability_scoring.lab_queries of a train-split set
    (the species-index marginal)."""
    import warnings

    from . import capability_scoring as CS
    from . import levels as LV
    t0 = time.time()
    proto = proto or LV.VERIFIER
    ms = CS.MarginalSpeciesPredictor(store_q)
    pre = f"{LV.VERIFIER['bootstrap_stream_prefix']}/onpolicy/{claim_id}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                 # all-NaN worlds are dropped by compare
        rep = _compare(cfg, fresh_runs[0], fresh_runs[1], ms, level, f"{pre}/repro", proto)
        gen = _compare(cfg, novel_runs[0], novel_runs[1], ms, level, f"{pre}/gen", proto)
    gen["split"] = "test-novel"
    t = rep.get("tests", {})
    checks = {"reproducibility": rep,
              "intervention": ({"status": {True: "PASS", False: "FAIL"}.get(t.get("plan_blind", {}).get("pass"),
                                                                             "INCONCLUSIVE"),
                                "beats_plan_blind": t.get("plan_blind", {}).get("pass"),
                                "shuffled_mechanism": "NOT AVAILABLE"} if level == "D2"
                               else {"status": "NOT_APPLICABLE"}),
              "attribution": {"status": {True: "PASS", False: "FAIL"}.get(t.get("frozen", {}).get("pass"),
                                                                          "INCONCLUSIVE"),
                              "beats_frozen_init": t.get("frozen", {}).get("pass"),
                              "leak_test": "NOT TESTED in this mode (the learner's calls receive observations only)"},
              "generalization": gen}
    gating = ["reproducibility", "generalization", "attribution"] + (["intervention"] if level == "D2" else [])
    verdict = ("REJECTED" if any(checks[c]["status"] == "FAIL" for c in gating) else
               "INCONCLUSIVE" if any(checks[c]["status"] != "PASS" for c in gating) else "VERIFIED")
    return {"level": level, "mode": "on_policy", "metric": rep["metric"], "verdict": verdict,
            "checks": checks, "gating_checks": gating,
            "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
            "calls": {int(s): fresh_runs[0][s]["calls"] for s in sorted(fresh_runs[0])}, "wall_s": time.time() - t0}
