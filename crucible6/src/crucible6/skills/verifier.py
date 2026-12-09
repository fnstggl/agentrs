"""EVALUATOR-SIDE skill verification (docs/SKILLS.md section 3): criteria (0), (i)-(vi), verdicts, composition and
dependency edges, and the section 4 metrics for one frozen policy (a learner checkpoint or a calibration controller).

    res = verify_policy(make_policy, cfg, sets={"D": ws_D, "V": ws_V, "N": ws_N}, episodes=2, label="...")
    res["candidates"][cid]["verdict"]     # VERIFIED | REJECTED | INCONCLUSIVE | MOTOR_ROUTINE
    res["metrics"], res["edges"]

`make_policy()` returns a fresh rollout policy (skills.rollout.LearnerPolicy / ControllerPolicy) for every rollout.
The world is the statistical unit; bootstrap draws are shared by the arms of a comparison (paired by world) and come
from declared streams (evalx.l1a2.resample_indices). Nothing here touches a learner's training path.
"""
from __future__ import annotations

import time

import numpy as np

from . import effects as FX
from . import rollout as RO
from . import segments as SG
from .protocol import (LOCOMOTION_PREDICATES, PREDICATE_CLASS, PREDICATES, SKILL_PREDICATES, SKILL_PROTOCOL,
                       USEFUL_EVENT, protocol_sha256)

P_IDX = {p: i for i, p in enumerate(PREDICATES)}
PROTO = SKILL_PROTOCOL


# ================================================================================================ statistics
def _reps(stream: str, W: int, n: int | None = None) -> np.ndarray:
    from ..evalx.l1a2 import resample_indices
    return resample_indices(f"{PROTO['bootstrap_stream_prefix']}/{stream}", int(n or PROTO["bootstrap_resamples"]), W)


def boot_mean(x: np.ndarray, stream: str) -> dict:
    """World-cluster bootstrap of the mean of per-world values x [W] (NaN worlds dropped)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_worlds": 0, "reps": np.zeros(0)}
    idx = _reps(stream, x.size)
    reps = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)),
            "n_worlds": int(x.size), "reps": reps}


def per_world(values: np.ndarray, worlds: np.ndarray, W: int) -> np.ndarray:
    """values [n, ...] -> [W, ...] mean per world (NaN where the world has none)."""
    values = np.asarray(values, np.float64)
    out = np.full((W,) + values.shape[1:], np.nan)
    if values.shape[0] == 0:
        return out
    s = np.zeros((W,) + values.shape[1:])
    c = np.zeros(W)
    np.add.at(s, worlds, values)
    np.add.at(c, worlds, 1.0)
    ok = c > 0
    out[ok] = s[ok] / c[ok].reshape((-1,) + (1,) * (values.ndim - 1))
    return out


def holm(pvals: dict, alpha: float) -> dict:
    from ..evalx.l1a2 import holm as _holm
    return _holm(pvals, alpha) if pvals else {}


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "reps"}


# ================================================================================================ candidates
def _segs(tr: RO.Trace, cand: dict, cache: dict) -> dict:
    if cand["tier"] == "explicit":
        key = ("lvl", cand["level"])
        if key not in cache:
            cache[key] = SG.explicit_segments(tr.skills, tr.started, tr.valid, cand["level"])
        return cache[key].get(cand["label"], SG._empty())
    key = ("motif", cand["motif"])
    if key not in cache:
        cache[key] = SG.motif_occurrences(tr.executed, tr.valid, cand["motif"])
    return cache[key]


def excess(tr: RO.Trace, segs: dict, events: np.ndarray, stream: str, rng: np.random.Generator) -> dict:
    """Per predicate: per-world rates in the skill's effect windows and in matched placebo windows, their difference
    with a world-cluster bootstrap (criterion (i)), the per-world positivity (iii) and use statistics (0)."""
    lag = int(PROTO["effect_lag_ticks"])
    W = tr.W
    wb = tr.world
    X = FX.window_predicates(tr.F, segs["b"], segs["a"], segs["t0"], segs["t1"], lag, events)
    excl = SG.occupancy(segs, tr.valid.shape)
    pw = SG.placebo_windows(segs, tr.valid, excl, rng)
    Y = FX.window_predicates(tr.F, pw["b"], pw["a"], pw["t0"], pw["t1"], lag, events)
    rs = per_world(X, wb[segs["b"]], W)                 # [W, P]
    rp = per_world(Y, wb[pw["b"]], W)
    diff = rs - rp
    out = {"n_segments": int(segs["b"].size), "n_placebo": int(pw["b"].size),
           "worlds_used": int(np.isfinite(rs[:, 0]).sum()) if segs["b"].size else 0,
           "per_world_skill": rs, "per_world_placebo": rp, "per_world_diff": diff, "pred": {}}
    for p, i in P_IDX.items():
        bm = boot_mean(diff[:, i], f"{stream}/{p}")
        d = diff[:, i]
        used = np.isfinite(d)
        bm.update(rate_skill=float(np.nanmean(rs[:, i])) if used.any() else None,
                  rate_placebo=float(np.nanmean(rp[:, i])) if np.isfinite(rp[:, i]).any() else None,
                  positive_world_fraction=float((d[used] > 0).mean()) if used.any() else None)
        m = float(PROTO["i_margin"])
        bm["p_value"] = float((1 + np.sum(bm["reps"] <= m)) / (bm["reps"].size + 1)) if bm["reps"].size else 1.0
        out["pred"][p] = bm
    ext = (segs["t1"] - segs["t0"] + 1) if segs["b"].size else np.zeros(0)
    out["median_extent"] = float(np.median(ext)) if ext.size else None
    out["mean_extent"] = float(np.mean(ext)) if ext.size else None
    out["switch_end_fraction"] = float(segs["switch_end"].mean()) if segs["b"].size else None
    out["time_share"] = float(excl.sum() / max(int(tr.valid.sum()), 1))
    eps = max(int(tr.valid.any(0).sum()), 1)
    out["segments_per_agent_episode"] = float(segs["b"].size / eps)
    return out


def choose_predicate(ex_D: dict, pool) -> str | None:
    """The predicate (among `pool`) with the largest CI95 lower bound of excess on D; None if no lower bound > 0."""
    best, lb = None, 0.0
    for p in pool:
        s = ex_D["pred"][p]
        if s["lo"] is not None and s["lo"] > lb:
            best, lb = p, s["lo"]
    return best


def use_check(ex: dict, W: int) -> dict:
    need_w = max(int(PROTO["min_worlds_V"]["absolute"]), int(np.ceil(PROTO["min_worlds_V"]["fraction"] * W)))
    st = "PASS"
    why = []
    if ex["n_segments"] < PROTO["min_segments_V"] or ex["worlds_used"] < need_w:
        st, why = "INCONCLUSIVE", [f"insufficient use ({ex['n_segments']} segments in {ex['worlds_used']} worlds; "
                                   f"need {PROTO['min_segments_V']} in {need_w})"]
    if ex["median_extent"] is not None and ex["median_extent"] < PROTO["min_median_extent"]:
        st, why = "FAIL", why + [f"median extent {ex['median_extent']} < {PROTO['min_median_extent']}"]
    if ex["time_share"] > PROTO.get("max_time_share", 1.0):
        st, why = "FAIL", why + [f"time share {ex['time_share']:.2f} > {PROTO['max_time_share']} (whole-policy)"]
    return {"status": st, "reasons": why, "needed_worlds": need_w}


def crit_i(ex: dict, p: str, holm_rej: bool | None) -> dict:
    s = ex["pred"][p]
    m = float(PROTO["i_margin"])
    if s["mean"] is None:
        st = "INCONCLUSIVE"
    elif s["lo"] > m and holm_rej is not False:
        st = "PASS"
    elif s["mean"] <= m:
        st = "FAIL"
    else:
        st = "INCONCLUSIVE"
    return {"status": st, "predicate": p, "margin": m, **_strip(s), "holm_rejected": holm_rej}


def crit_iii(ex: dict, p: str, use: dict) -> dict:
    s = ex["pred"][p]
    f = s["positive_world_fraction"]
    st = "PASS" if (f is not None and f >= PROTO["iii_min_positive_world_fraction"]
                    and ex["worlds_used"] >= use["needed_worlds"]) else (
        "INCONCLUSIVE" if ex["worlds_used"] < use["needed_worlds"] else "FAIL")
    return {"status": st, "positive_world_fraction": f, "worlds_used": ex["worlds_used"]}


def crit_ii(ex: dict, tier: str) -> dict:
    if tier != "explicit":
        return {"status": "NOT_APPLICABLE", "reason": "implicit tier: the miner sets the boundaries"}
    f = ex["switch_end_fraction"]
    st = "PASS" if (f is not None and f >= PROTO["ii_min_learner_terminated_fraction"]) else "FAIL"
    return {"status": st, "learner_terminated_fraction": f}


def episode_counts(tr: RO.Trace, events: np.ndarray, p: str) -> np.ndarray:
    """[W] mean count of predicate p's per-tick events per agent-episode (agents alive at the start)."""
    c = events[..., P_IDX[p]].sum(0).astype(np.float64)          # [B, A]
    alive0 = tr.valid[0]
    v = np.where(alive0, c, np.nan)
    per_slot = np.nanmean(np.where(alive0.any(1, keepdims=True), v, np.nan), axis=1)
    return per_world(per_slot[:, None], tr.world, tr.W)[:, 0]


def crit_iv_segment(base: np.ndarray, sup: np.ndarray, plc: np.ndarray, stream: str) -> dict:
    """Per-segment part of (iv): base / sup / plc [W] per-world consequence rates over the skill's OWN segments in
    each arm. The consequence must disappear when the skill's actions are suppressed and stay when matched placebo
    segments are suppressed: PASS iff CI95 lower bounds of (base - sup) and (plc - sup) are > 0."""
    keep = np.isfinite(base) & np.isfinite(sup) & np.isfinite(plc)
    b, s, q = base[keep], sup[keep], plc[keep]
    if keep.sum() == 0:
        return {"status": "INCONCLUSIVE", "reason": "no worlds with segments in every arm"}
    idx = _reps(stream, int(keep.sum()))
    d1, d2 = (b - s)[idx].mean(1), (q - s)[idx].mean(1)
    lo1, lo2 = float(np.percentile(d1, 2.5)), float(np.percentile(d2, 2.5))
    if lo1 > 0 and lo2 > 0:
        st = "PASS"
    elif (b - s).mean() <= 0 or (q - s).mean() <= 0:
        st = "FAIL"
    else:
        st = "INCONCLUSIVE"
    return {"status": st, "rate_base": float(b.mean()), "rate_suppressed": float(s.mean()),
            "rate_placebo": float(q.mean()), "drop_ci95_lo": lo1, "placebo_minus_suppressed_ci95_lo": lo2,
            "n_worlds": int(keep.sum())}


def _combine(*parts) -> str:
    st = [p["status"] for p in parts]
    return "FAIL" if "FAIL" in st else ("INCONCLUSIVE" if "INCONCLUSIVE" in st else "PASS")


def _arm_segs(tr: RO.Trace, c: dict, suppressed_arm: bool) -> dict:
    """The candidate's own segments in a rollout arm: explicit labels as reported; an implicit motif's occurrences in
    the executed actions, or, in its suppression arm (where the completing action was replaced), the windows ending
    at the suppressed ticks."""
    if c["tier"] == "explicit" or not suppressed_arm:
        return _segs(tr, c, {})
    t, b, a = np.nonzero(tr.suppressed)
    k = len(c["motif"])
    return {"b": b.astype(np.int64), "a": a.astype(np.int64), "t0": np.maximum(t - k + 1, 0).astype(np.int64),
            "t1": t.astype(np.int64), "switch_end": np.ones(t.size, bool)}


def crit_iv(base: np.ndarray, sup: np.ndarray, plc: np.ndarray, stream: str) -> dict:
    """Episode part of (iv): base / sup / plc [W] per-world event counts per agent-episode (same worlds, same
    keys)."""
    keep = np.isfinite(base) & np.isfinite(sup) & np.isfinite(plc)
    b, s, q = base[keep], sup[keep], plc[keep]
    if keep.sum() == 0:
        return {"status": "INCONCLUSIVE", "reason": "no worlds"}
    idx = _reps(stream, int(keep.sum()))
    d1, d2 = (b - s)[idx].mean(1), (q - s)[idx].mean(1)
    lo1, lo2 = float(np.percentile(d1, 2.5)), float(np.percentile(d2, 2.5))
    share = float((b - s).mean() / b.mean()) if b.mean() > 0 else None
    ok_share = share is not None and share >= PROTO["iv_min_attributable_share"]
    if lo1 > 0 and lo2 > 0 and ok_share:
        st = "PASS"
    elif (b - s).mean() <= 0 or (q - s).mean() <= 0 or not ok_share:
        st = "FAIL"
    else:
        st = "INCONCLUSIVE"
    return {"status": st, "base": float(b.mean()), "suppressed": float(s.mean()), "placebo": float(q.mean()),
            "drop": float((b - s).mean()), "drop_ci95_lo": lo1, "placebo_minus_suppressed": float((q - s).mean()),
            "placebo_minus_suppressed_ci95_lo": lo2, "attributable_share": share, "n_worlds": int(keep.sum())}


# ================================================================================================ the verifier
def _count_supp(tr: RO.Trace) -> float:
    return float(tr.suppressed.sum() / max(int(tr.valid[0].sum()), 1))


def candidate_list(tr_D: RO.Trace, implicit: bool, n_skills=None) -> list:
    cands = []
    if tr_D.skills is not None:
        L = tr_D.skills.shape[-1]
        for lvl in range(L):
            labels = sorted(int(x) for x in np.unique(tr_D.skills[..., lvl][tr_D.valid]))
            if n_skills is not None and lvl == 0:
                labels = sorted(set(labels) | set(range(int(n_skills))))
            for k in labels:
                cands.append({"cid": f"L{lvl}:{k}", "tier": "explicit", "level": lvl, "label": k, "motif": None})
    if implicit:
        mined = SG.mine_motifs(tr_D.executed, tr_D.valid, tuple(PROTO["implicit_motif_lengths"]),
                               min_count=PROTO["implicit_min_occurrences_D"])
        for motif, cnt in mined[:PROTO["implicit_screen_most_frequent"]]:
            cands.append({"cid": "M:" + "-".join(map(str, motif)), "tier": "implicit", "level": None, "label": None,
                          "motif": tuple(motif), "count_D": cnt})
    return cands


def verify_policy(make_policy, cfg, sets: dict, episodes: int = 2, T: int | None = None, label: str = "policy",
                  implicit: bool = True, control: dict | None = None, mode: str = "intake", log=None,
                  learner: bool = True) -> dict:
    """Run the protocol for one frozen policy. sets: {"D": WorldSet, "V": WorldSet, optional "N", optional "train"}.
    control: the verify_policy result of the matched untrained control (criterion (vi)); learner=False marks a
    scripted calibration controller ((vi) NOT APPLICABLE)."""
    log = log or (lambda *a: None)
    t_start = time.time()
    T = int(T or cfg.horizon)
    rng = np.random.default_rng(int.from_bytes(label.encode()[:8].ljust(8, b"\0"), "little") % (2 ** 32))
    eval_tr = 0
    traces = {}
    for name in ("D", "V", "N", "train"):
        if name in sets and sets[name] is not None:
            traces[name] = RO.rollout(cfg, sets[name], make_policy(), T=T, episodes=episodes, mode=mode)
            eval_tr += traces[name].transitions()
            log(f"{label}: base rollout {name} ({len(sets[name])} worlds x {episodes})")
    tD, tV = traces["D"], traces["V"]
    events = {k: FX.per_tick_events(t.F) for k, t in traces.items()}
    probe = make_policy()
    n_sk = getattr(probe, "n_skills", None)
    can_mask = bool(getattr(probe, "can_mask", False))
    cands = candidate_list(tD, implicit, n_sk)
    caches = {k: {} for k in traces}
    res = {}
    # ---------------------------------------------------------------- identification on D, statistics on V
    for c in cands:                    # identification on D (every candidate)
        cid = c["cid"]
        sD = _segs(tD, c, caches["D"])
        exD = excess(tD, sD, events["D"], f"{label}/D/{cid}", rng)
        res[cid] = {"candidate": c, "D": exD, "predicate": choose_predicate(exD, SKILL_PREDICATES),
                    "locomotion_predicate": choose_predicate(exD, LOCOMOTION_PREDICATES)}
    if implicit:      # keep the implicit candidates with the largest identified excess on D (declared cap)
        imp = [cid for cid, r in res.items() if r["candidate"]["tier"] == "implicit"]

        def score(cid):
            r = res[cid]
            q = r["predicate"] or r["locomotion_predicate"]
            return r["D"]["pred"][q]["lo"] if q else -1.0
        keep = set(sorted(imp, key=lambda k: -score(k))[:PROTO["implicit_max_candidates"]])
        for cid in imp:
            if cid not in keep:
                res[cid]["dropped"] = "not among the implicit candidates with the largest D excess (cap)"
    for cid, r in res.items():        # statistics on V (and N, train) for the retained candidates
        if "dropped" in r:
            continue
        c = r["candidate"]
        p, pl, exD = r["predicate"], r["locomotion_predicate"], r["D"]
        sV = _segs(tV, c, caches["V"])
        exV = excess(tV, sV, events["V"], f"{label}/V/{cid}", rng)
        res[cid] = {"candidate": c, "D": exD, "V": exV, "predicate": p, "locomotion_predicate": pl,
                    "use": use_check(exV, tV.W)}
        for extra in ("N", "train"):
            if extra in traces:
                res[cid][extra] = excess(traces[extra], _segs(traces[extra], c, caches[extra]), events[extra],
                                         f"{label}/{extra}/{cid}", rng)
    active = [cid for cid, r in res.items() if "dropped" not in r]
    # ---------------------------------------------------------------- (i) with Holm over this policy's candidates
    pv = {cid: res[cid]["V"]["pred"][res[cid]["predicate"]]["p_value"] for cid in active if res[cid]["predicate"]}
    hr = holm(pv, PROTO["i_alpha_holm"])
    for cid in active:
        r = res[cid]
        p = r["predicate"]
        r["criteria"] = {"0_use": r["use"], "ii_control": crit_ii(r["V"], r["candidate"]["tier"])}
        if p is None:
            r["criteria"]["i_consequence"] = {"status": "FAIL", "reason": "no external / relational predicate with "
                                                                          "excess CI95 lower bound > 0 on D"}
        else:
            r["criteria"]["i_consequence"] = crit_i(r["V"], p, hr.get(cid, (None, None))[1])
            r["criteria"]["iii_reuse"] = crit_iii(r["V"], p, r["use"])
    # ---------------------------------------------------------------- (iv) interventions on V
    sup_traces = {}
    for cid in active:
        r = res[cid]
        c = r["candidate"]
        crit = r["criteria"]
        p = r["predicate"]
        want_skill = p is not None and crit["i_consequence"]["status"] != "FAIL" and \
            crit.get("iii_reuse", {}).get("status") != "FAIL" and r["use"]["status"] != "FAIL"
        pl = r["locomotion_predicate"]
        want_loco = (not want_skill) and pl is not None and r["use"]["status"] != "FAIL" and \
            r["V"]["pred"][pl]["lo"] is not None and r["V"]["pred"][pl]["lo"] > PROTO["i_margin"]
        if not (want_skill or want_loco):
            continue
        sV = _segs(tV, c, caches["V"])
        excl = SG.occupancy(sV, tV.valid.shape)
        if c["tier"] == "explicit":
            iv_sup = RO.SkillSuppress(c["level"], c["label"])
            sched = SG.placebo_schedule(sV, tV.valid, excl, tV.A, rng)
            iv_plc = RO.ScheduledSuppress(sched, T, c["level"], c["label"])
        else:
            iv_sup = RO.MotifSuppress(c["motif"])
            sched = SG.placebo_schedule(sV, tV.valid, excl, tV.A, rng, single_step=True)
            iv_plc = RO.ScheduledSuppress(sched, T)
        ts = RO.rollout(cfg, sets["V"], make_policy(), T=T, episodes=episodes, intervention=iv_sup, mode=mode)
        tp = RO.rollout(cfg, sets["V"], make_policy(), T=T, episodes=episodes, intervention=iv_plc, mode=mode)
        eval_tr += ts.transitions() + tp.transitions()
        sup_traces[cid] = ts
        es, ep = FX.per_tick_events(ts.F), FX.per_tick_events(tp.F)
        q = p if want_skill else pl
        ep_part = crit_iv(episode_counts(tV, events["V"], q), episode_counts(ts, es, q), episode_counts(tp, ep, q),
                          f"{label}/iv/{cid}")
        seg_part = crit_iv_segment(_seg_rate(tV, sV, q, events["V"]), _seg_rate(ts, _arm_segs(ts, c, True), q, es),
                                   _seg_rate(tp, _arm_segs(tp, c, False), q, ep), f"{label}/iv-seg/{cid}")
        iv = {"status": _combine(seg_part, ep_part), "per_segment": seg_part, "episode": ep_part,
              "drop": ep_part.get("drop"), "drop_ci95_lo": ep_part.get("drop_ci95_lo"),
              "placebo_minus_suppressed_ci95_lo": ep_part.get("placebo_minus_suppressed_ci95_lo"),
              "attributable_share": ep_part.get("attributable_share")}
        iv.update(predicate=q, suppressed_steps_per_agent_episode=_count_supp(ts),
                  placebo_steps_per_agent_episode=_count_supp(tp))
        iv["useful_events"] = {"base": float(np.nanmean(episode_counts(tV, events["V"], USEFUL_EVENT))),
                               "suppressed": float(np.nanmean(episode_counts(ts, es, USEFUL_EVENT)))}
        if c["tier"] == "explicit" and c["level"] == 0 and can_mask and n_sk:
            mask = np.ones(int(n_sk), bool)
            mask[c["label"]] = False
            if mask.any():
                tm = RO.rollout(cfg, sets["V"], make_policy(), T=T, episodes=episodes, mask=mask, mode=mode)
                eval_tr += tm.transitions()
                em = FX.per_tick_events(tm.F)
                bm = boot_mean(episode_counts(tV, events["V"], q) - episode_counts(tm, em, q),
                               f"{label}/mask/{cid}")
                iv["selection_suppression"] = {"drop": bm["mean"], "drop_ci95": [bm["lo"], bm["hi"]],
                                               "note": "reported, not gated (other skills may substitute)"}
        else:
            iv["selection_suppression"] = "UNAVAILABLE"
        if want_skill:
            r["criteria"]["iv_necessity"] = iv
        else:
            r["motor"] = {"predicate": pl, "i": crit_i(r["V"], pl, None), "iii": crit_iii(r["V"], pl, r["use"]),
                          "iv": iv}
    # ---------------------------------------------------------------- (vi) acquisition and verdicts
    for cid in active:
        r = res[cid]
        r["criteria"]["vi_acquisition"] = acquisition(r, control, learner)
        r["verdict"], r["verdict_reasons"] = verdict(r)
    for cid, r in res.items():
        if "dropped" in r:
            r["verdict"], r["verdict_reasons"] = "NOT_EVALUATED", [r["dropped"]]
    edges = composition_edges(res, tV, sup_traces, events["V"], label, caches["V"])
    metrics = summarise(res, edges, traces, events, sup_traces)
    metrics["evaluation_transitions"] = int(eval_tr)
    metrics["wall_seconds"] = float(time.time() - t_start)
    return {"label": label, "protocol_sha256": protocol_sha256(), "protocol_version": PROTO["version"],
            "episodes": episodes, "T": T, "sets": {k: {"set_id": v.provenance.get("set_id"), "n_worlds": len(v),
                                                        "content_sha256": v.content_sha256()}
                                                    for k, v in sets.items() if v is not None},
            "policy": traces["V"].meta, "candidates": {cid: compact(r) for cid, r in res.items()},
            "_full": res, "edges": edges, "metrics": metrics}


def same_kind(a: dict, b: dict) -> bool:
    """Protocol v1.2 (vi): a control candidate is comparable iff it has the same tier and level (explicit options of
    the same level; for implicit motifs, the same motif)."""
    if a["tier"] != b["tier"]:
        return False
    if a["tier"] == "explicit":
        return a["level"] == b["level"]
    return tuple(a["motif"]) == tuple(b["motif"])


def acquisition(r: dict, control: dict | None, learner: bool) -> dict:
    if not learner:
        return {"status": "NOT_APPLICABLE", "reason": "scripted calibration controller (not a learner)"}
    if control is None:
        return {"status": "UNAVAILABLE", "reason": "no matched untrained control evaluated"}
    p = r["predicate"]
    if p is None:
        return {"status": "NOT_APPLICABLE", "reason": "no consequence"}
    i = P_IDX[p]
    m = float(PROTO["i_margin"])
    best, best_d = None, None
    for cid, rc in control["_full"].items():
        if "dropped" in rc or "V" not in rc or not same_kind(r["candidate"], rc["candidate"]):
            continue
        s = rc["V"]["pred"][p]
        if s["mean"] is not None and (best is None or s["mean"] > best["mean"]):
            best, best_d = s | {"cid": cid}, rc["V"]["per_world_diff"][:, i]
    if best is None or best["lo"] is None or best["lo"] <= m:
        return {"status": "PASS", "control_best_excess": None if best is None else _strip(best),
                "reason": "no control candidate passes (i) with this predicate"}
    bm = boot_mean(r["V"]["per_world_diff"][:, i] - best_d, f"acq/{p}")
    st = "PASS" if (bm["lo"] is not None and bm["lo"] > 0) else ("FAIL" if (bm["mean"] or 0) <= 0 else "INCONCLUSIVE")
    return {"status": st, "control_best_excess": _strip(best), "difference": _strip(bm)}


def verdict(r: dict) -> tuple:
    c = r["criteria"]
    if r["D"]["n_segments"] == 0 and r["V"]["n_segments"] == 0:
        return "UNUSED", ["the policy never selected this label on D or V"]
    if c["0_use"]["status"] == "INCONCLUSIVE" and not any("extent" in w or "time share" in w
                                                           for w in c["0_use"]["reasons"]):
        return "INCONCLUSIVE", c["0_use"]["reasons"]
    gating = ["0_use", "i_consequence"]
    if "iii_reuse" in c:
        gating.append("iii_reuse")
    if "iv_necessity" in c:
        gating.append("iv_necessity")
    if c["ii_control"]["status"] != "NOT_APPLICABLE":
        gating.append("ii_control")
    if c["vi_acquisition"]["status"] in ("PASS", "FAIL", "INCONCLUSIVE"):
        gating.append("vi_acquisition")
    st = {g: c[g]["status"] for g in gating}
    fails = [g for g, s in st.items() if s == "FAIL"]
    inc = [g for g, s in st.items() if s == "INCONCLUSIVE"]
    if not fails and not inc and "iv_necessity" in c and "iii_reuse" in c:
        return "VERIFIED", []
    m = r.get("motor")
    if m is not None and all(m[k]["status"] == "PASS" for k in ("i", "iii", "iv")) and c["0_use"]["status"] == "PASS" \
            and c["ii_control"]["status"] in ("PASS", "NOT_APPLICABLE"):
        return "MOTOR_ROUTINE", [f"reproducible locomotion consequence only ({m['predicate']})"]
    if fails:
        return "REJECTED", [f"{g}: FAIL" for g in fails]
    if inc:
        return "INCONCLUSIVE", [f"{g}: INCONCLUSIVE" for g in inc]
    return "REJECTED", ["necessity not tested (earlier criterion did not pass)"]


# ================================================================================================ (v) composition
def _contains(parent: dict, child: dict) -> np.ndarray:
    """[n_parent] bool: the parent segment contains at least one child segment (same agent-episode)."""
    out = np.zeros(parent["b"].size, bool)
    if child["b"].size == 0:
        return out
    key_c = child["b"] * 1000 + child["a"]
    for i, (b, a, t0, t1) in enumerate(zip(parent["b"], parent["a"], parent["t0"], parent["t1"])):
        m = (key_c == b * 1000 + a) & (child["t0"] >= t0) & (child["t1"] <= t1)
        out[i] = bool(m.any())
    return out


def _seg_rate(tr: RO.Trace, segs: dict, p: str, events) -> np.ndarray:
    X = FX.window_predicates(tr.F, segs["b"], segs["a"], segs["t0"], segs["t1"], PROTO["effect_lag_ticks"], events)
    return per_world(X[:, P_IDX[p]], tr.world[segs["b"]], tr.W)


def _nested(cp: dict, cc: dict) -> bool | None:
    """True if cp can contain cc structurally (higher explicit level; a motif containing the other motif), False if
    neither can contain the other (same explicit level; disjoint motifs), None for mixed or reverse nesting."""
    if cp["tier"] == "explicit" and cc["tier"] == "explicit":
        return True if cp["level"] > cc["level"] else (False if cp["level"] == cc["level"] else None)
    if cp["tier"] == "implicit" and cc["tier"] == "implicit":
        a, b = cp["motif"], cc["motif"]

        def inside(x, y):
            return len(x) > len(y) and any(x[i:i + len(y)] == y for i in range(len(x) - len(y) + 1))
        return True if inside(a, b) else (None if inside(b, a) else False)
    return None


def composition_edges(res: dict, tV: RO.Trace, sup_traces: dict, eV, label: str, cache: dict) -> list:
    """(v): composition edges (parent contains child structurally, in >= 50% of its segments, and the child's
    suppression lowers the parent's per-segment consequence rate) and dependency edges between skills that cannot
    contain one another (same explicit level / disjoint motifs). One-sided bootstrap p-values, Holm over every edge
    test of the policy."""
    ver = [cid for cid, r in res.items() if r.get("verdict") == "VERIFIED"]
    tests = []
    for par in ver:
        rp = res[par]
        cp = rp["candidate"]
        segs_p = _segs(tV, cp, cache)
        base_rate = _seg_rate(tV, segs_p, rp["predicate"], eV)
        for ch in ver:
            if ch == par or ch not in sup_traces:
                continue
            cc = res[ch]["candidate"]
            nest = _nested(cp, cc)
            if nest is None:
                continue
            ts = sup_traces[ch]
            es = FX.per_tick_events(ts.F)
            sup_rate = _seg_rate(ts, _segs(ts, cp, {}), rp["predicate"], es)
            bm = boot_mean(base_rate - sup_rate, f"{label}/edge/{par}/{ch}")
            pval = float((1 + np.sum(bm["reps"] <= 0)) / (bm["reps"].size + 1)) if bm["reps"].size else 1.0
            frac = float(_contains(segs_p, _segs(tV, cc, cache)).mean()) if (nest and segs_p["b"].size) else None
            tests.append((par, ch, nest, frac, bm, pval))
    hr = holm({f"{t[0]}|{t[1]}": t[5] for t in tests}, 0.05)
    edges = []
    for par, ch, nest, frac, bm, pval in tests:
        rej = hr[f"{par}|{ch}"][1]
        if not (rej and bm["lo"] is not None and bm["lo"] > 0):
            continue
        if nest and frac >= PROTO["v_min_containment_fraction"]:
            edges.append({"kind": "composition", "parent": par, "child": ch, "containment_fraction": frac,
                          "parent_rate_drop": _strip(bm), "p_holm": hr[f"{par}|{ch}"][0]})
        elif not nest:
            edges.append({"kind": "dependency", "from": ch, "to": par, "rate_drop": _strip(bm),
                          "p_holm": hr[f"{par}|{ch}"][0],
                          "note": f"{par}'s per-segment consequence rate drops when {ch} is suppressed"})
    return edges


def depths(ver: list, edges: list) -> dict:
    kids = {v: [e["child"] for e in edges if e["kind"] == "composition" and e["parent"] == v] for v in ver}
    memo = {}

    def d(v, seen=()):
        if v in memo:
            return memo[v]
        ks = [k for k in kids.get(v, []) if k not in seen]
        memo[v] = 1 + max((d(k, seen + (v,)) for k in ks), default=0)
        return memo[v]
    return {v: d(v) for v in ver}


# ================================================================================================ metrics
def summarise(res: dict, edges: list, traces: dict, events: dict, sup_traces: dict) -> dict:
    ver = [cid for cid, r in res.items() if r.get("verdict") == "VERIFIED"]
    dep = depths(ver, edges)
    tV = traces["V"]
    eV = events["V"]
    # contribution: share of useful events (positive credit ticks) inside verified skills' effect windows on V
    useful = eV[..., P_IDX[USEFUL_EVENT]]
    cover = np.zeros(useful.shape, bool)
    lag = PROTO["effect_lag_ticks"]
    last = FX.last_valid_tick(tV.valid)
    for cid in ver:
        s = _segs(tV, res[cid]["candidate"], {})
        for b, a, t0, t1 in zip(s["b"], s["a"], s["t0"], s["t1"]):
            cover[t0:min(t1 + lag, max(last[b, a], t0)) + 1, b, a] = True
    n_useful = int(useful.sum())
    per = {}
    for cid in ver:
        r = res[cid]
        per[cid] = {"mean_extent": r["V"]["mean_extent"], "reuse_per_agent_episode": r["V"]["segments_per_agent_episode"],
                    "reliability": r["V"]["pred"][r["predicate"]]["rate_skill"], "depth": dep[cid]}
        if "N" in r:
            rn = r["N"]["pred"][r["predicate"]]["rate_skill"]
            per[cid]["generalisation_N_over_V"] = (rn / per[cid]["reliability"]) if (
                rn is not None and per[cid]["reliability"]) else None
        if "train" in r:
            rt = r["train"]["pred"][r["predicate"]]["rate_skill"]
            per[cid]["generalisation_V_over_train"] = (per[cid]["reliability"] / rt) if (rt and per[cid]["reliability"]
                                                                                         is not None) else None
    verdicts = [r.get("verdict") for r in res.values()]

    def mean_of(k):
        xs = [v[k] for v in per.values() if v.get(k) is not None]
        return float(np.mean(xs)) if xs else None
    return {"n_validated_skills": len(ver),
            "n_verified_explicit": sum(res[c]["candidate"]["tier"] == "explicit" for c in ver),
            "n_verified_implicit": sum(res[c]["candidate"]["tier"] == "implicit" for c in ver),
            "n_candidates": sum(v not in ("NOT_EVALUATED", "UNUSED") for v in verdicts),
            "n_motor_routines": verdicts.count("MOTOR_ROUTINE"), "n_inconclusive": verdicts.count("INCONCLUSIVE"),
            "n_rejected": verdicts.count("REJECTED"),
            "mean_temporal_extent": mean_of("mean_extent"), "max_composition_depth": max(dep.values(), default=0),
            "reuse_frequency": mean_of("reuse_per_agent_episode"), "reliability": mean_of("reliability"),
            "generalisation_N_over_V": mean_of("generalisation_N_over_V"),
            "useful_events_V": n_useful,
            "useful_event_share_in_verified_skills": (float((useful & cover).sum() / n_useful) if n_useful else None),
            "planning_efficiency": "UNAVAILABLE (no plan capability)", "per_skill": per}


def compact(r: dict) -> dict:
    """JSON-ready view of one candidate's result (per-world arrays and bootstrap replicates dropped)."""
    def ex(e):
        if e is None:
            return None
        keep = ("n_segments", "n_placebo", "worlds_used", "median_extent", "mean_extent", "switch_end_fraction",
                "time_share", "segments_per_agent_episode")
        out = {k: e[k] for k in keep}
        out["pred"] = {p: _strip(s) for p, s in e["pred"].items()}
        return out
    out = {"candidate": {k: (list(v) if isinstance(v, tuple) else v) for k, v in r["candidate"].items()},
           "predicate": r.get("predicate"), "predicate_class": PREDICATE_CLASS.get(r.get("predicate")),
           "locomotion_predicate": r.get("locomotion_predicate"), "D": ex(r.get("D")), "V": ex(r.get("V")),
           "N": ex(r.get("N")), "train": ex(r.get("train")), "criteria": r.get("criteria"), "motor": r.get("motor"),
           "verdict": r.get("verdict"), "verdict_reasons": r.get("verdict_reasons")}
    return out
