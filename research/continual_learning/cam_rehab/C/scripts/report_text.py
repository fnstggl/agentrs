"""Narrative of REPORT.md, computed from the summaries (imported by make_report.py). Every claim below is a rule applied
to the numbers; wording changes with the outcome (CI signs), so the text cannot drift from the data."""
from __future__ import annotations

CONTROLLED = ["markov", "recurring", "delayed"]
ALL = ["markov", "recurring", "delayed", "silent_rare", "labworld"]


def _c(s1, t, a, pa, b, pb):
    return s1["contrasts"].get(t, {}).get(f"{a}:{pa} - {b}:{pb}")


def level6(s1, f, sig):
    """Part 5 §29 Level 6 at research scale: learned parameters causally improve verified returns relative to the
    same agent with its parametric knowledge at the initial state AND relative to the memory-only control (kNN)."""
    rows = []
    for t in ALL:
        for arm in ("cam_live", "rehab", "rex", "mech", "mech_gated"):
            for pol in ("ordinary", "learned"):
                vs_init = _c(s1, t, arm, pol, arm, "param_init")
                if vs_init is None:
                    continue
                vs_knn = s1["contrasts"].get(t, {}).get(f"{arm}:{pol} - retrieval:ordinary")
                if vs_knn is None:
                    from math import nan  # noqa: F401
                rows.append((t, arm, pol, vs_init, vs_knn))
    return rows


def computed_verdict(s1, s2, f, sig):
    """The honest verdict, computed: genuine parametric learning in CAM at research scale requires a CAM-type NEURAL
    learner (cam_live, rehab, rex) to pass Level 6 (vs its own initial parameters AND vs the kNN memory-only control)."""
    rows = level6(s1, f, sig)
    passed = [(t, a, p) for t, a, p, vi, vk in rows if sig(vi) == ">0" and vk is not None and sig(vk) == ">0"]
    neural = [x for x in passed if x[1] in ("cam_live", "rehab", "rex")]
    useful = [(t, a, p) for t, a, p, vi, vk in rows if sig(vi) == ">0" and a in ("cam_live", "rehab", "rex")]
    below_knn = [(t, a, p) for t, a, p, vi, vk in rows if vk is not None and sig(vk) == "<0" and a in ("cam_live", "rehab", "rex")]
    L = ["## Verdict (computed from the tables below)", ""]
    if neural:
        L.append("- Genuine parametric learning in a CAM-type neural learner IS established at research scale for: "
                 + ", ".join(f"{t}/{a}/{p}" for t, a, p in neural) + " (Level 6: both paired CIs > 0).")
    else:
        L.append("- Genuine parametric learning in CAM is NOT established at research scale: no CAM-type neural learner "
                 "(existing CAM, rehabilitated CAM, REX-CAM) beats BOTH its own initial parameters and the kNN memory-only "
                 "control with paired CIs excluding 0 on any task / policy.")
    if useful:
        L.append("- Learned neural parameters do causally improve verified returns over the same agent with its "
                 "parametric knowledge at the initial state in: " + ", ".join(f"{t}/{a}/{p}" for t, a, p in useful) + ".")
    if below_knn:
        L.append("- They are significantly WORSE than kNN retrieval over the same verified experience in: "
                 + ", ".join(f"{t}/{a}/{p}" for t, a, p in below_knn) + ".")
    mech = [x for x in passed if x[1] in ("mech", "mech_gated")]
    if mech:
        L.append("- Level 6 passes only for the mechanism-library arms (" + ", ".join(f"{t}/{a}/{p}" for t, a, p in mech) +
                 "): RES-E MechLearner's NIG statistics (not neural parameters) + a planner that parses the public typed "
                 "goal vector into a reward function (CAM's learned values must learn the goal from verified outcomes); "
                 "`mech` acts at fixed authority 4, `mech_gated` only where CAM's betting test grants authority.")
    if s2:
        for regime, agg in s2["aggregate"].items():
            x = agg.get("cam_live")
            if x:
                L.append(f"- Warm-start drift ({regime}): existing CAM's parameter drift is {x.get('form', 'n/a')} "
                         f"(registered random-walk test {x.get('random_walk')}); rehab / CAM across-warm-start displacement "
                         f"{f(agg.get('rehab_over_cam_displacement'), signed=False)} (registered 'stops it' iff the CI is "
                         f"below 0.5: {agg.get('rehab_stops_it')}).")
    L.append("")
    return L


def NARRATIVE(s0, s1, s2, f, sig, con):
    L = computed_verdict(s1, s2, f, sig)
    L += ["## Coordinator note (added after REHAB-C ended; POST HOC — read with the verdict above)", "",
          "- The Level-6 rule above is applied without a multiplicity correction across 30 CAM-type neural (task, arm, "
          "policy) combinations. With a Holm correction (intersection-union p, one-sided paired t; "
          "`results/cam_rehab/C/CAM-REHAB-C1/LEVEL6_HOLM.md`, `cam_rehab/C/scripts/coord_level6_holm.py`) NO CAM-type "
          "neural combination passes; the single uncorrected pass (silent_rare / rehab / full-authority counterfactual, "
          "n = 10, vs kNN +0.20 [+0.00, +0.39]) has Holm p 0.69, and the executed policy shows no effect. Read the "
          "'IS established' line above as 'not established after correction'.",
          "- Mechanism-library passes survive the correction (7 of 16), but the independent review "
          "(`reviews/repro/REHAB-C-VERIFY_INDEX.md`, 20 fresh seeds) found that on `delayed` the same planner with a "
          "global ridge or a memory-only kNN world model does as well: the advantage there is the planner's hand-coded "
          "goal parse, not learned mechanism statistics. Versioned statistics were needed only on `recurring`. "
          "`silent_rare` was not covered by that review; the same goal-parse confound applies to it untested.",
          "- Evaluation episode ids encode the hidden regime (`rehab_c/tasks.py`); no arm reads them (REHAB-C-VERIFY "
          "LEAKS). The operator does not seal the context / retrieval memories (REHAB-C-VERIFY OPERATOR).", ""]
    L += ["## Summary", ""]
    # ---------------------------------------------------------------- Stage F
    L += ["**Stage F (item 6) — which conditions improve verified held-out returns** (paired Δ normalised return, "
          "with the Δ raw discounted return and its CI sign; ordinary = the policy CAM's betting test lets act; "
          "learned = full-authority counterfactual; '>0' / '<0' = 95 % CI excludes 0):", ""]
    keys = [("cam_live", "learned", "cam_frozen", "learned"), ("cam_live", "ordinary", "cam_frozen", "ordinary"),
            ("cam_live", "ordinary", "cam_live", "param_init"), ("cam_live", "learned", "cam_live", "param_init"),
            ("rehab_off", "ordinary", "cam_live", "ordinary"), ("rehab", "ordinary", "rehab_off", "ordinary"),
            ("rehab", "learned", "rehab_off", "learned"), ("rehab", "ordinary", "cam_live", "ordinary"),
            ("rehab", "ordinary", "rehab", "param_init"), ("rehab", "learned", "rehab", "param_init"),
            ("rehab", "ordinary", "rehab_noretr", "ordinary"), ("retrieval", "ordinary", "cam_live", "ordinary"),
            ("cam_live", "learned", "retrieval", "ordinary"), ("cam_live", "learned", "cam_live", "ordinary"),
            ("rehab", "learned", "rehab", "ordinary")]
    L += ["| contrast | " + " | ".join(ALL) + " |", "|---|" + "---|" * len(ALL)]
    for a, pa, b, pb in keys:
        cells = []
        lab = None
        for t in ALL:
            c = _c(s1, t, a, pa, b, pb)
            if c:
                lab = c["label"]
            if not c or c.get("mean") is None:
                cells.append("—")
            else:
                rr = c.get("return", {})
                raw = f"; raw {rr['mean']:+.3f} ({sig(rr)})" if rr and rr.get("mean") is not None else ""
                cells.append(f"{c['mean']:+.2f} ({sig(c)}{raw}, n={c['n']})")
        if lab:
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    # ---------------------------------------------------------------- item 10
    rc = s1.get("rex_criteria", {})
    L += ["**Item 10 — REX-CAM against existing CAM (SYN-SIMPLE §7 criteria as registered; success after 120 "
          "episodes, 3 controlled tasks):**", ""]
    for pol in ("ordinary", "learned"):
        r = rc.get(pol)
        if not r:
            continue
        per = "; ".join(f"{t}: (ii)-(iii) {f(r['per_task'][t]['ii_minus_iii_success'])}, (iii)-(iv) "
                        f"{f(r['per_task'][t]['iii_minus_iv_success'])}" for t in CONTROLLED if t in r["per_task"])
        verdict = ("REFUTED (existing CAM beats REX-CAM by >= 0.05 on >= 2 of 3 tasks)" if r["refuted_by_cam_win"] else
                   "REFUTED ((iii) - (iv) <= 0)" if r["refuted_by_iii_minus_iv"] else "not refuted")
        L.append(f"- {pol} policy: {verdict}; CAM beats REX by >= 0.05 on {r['tasks_where_cam_beats_rex']}/3 tasks; "
                 f"pooled (iii)-(iv) {f(r['pooled_iii_minus_iv_success'])}. {per}.")
    arm = s1["arms"]
    vv = [arm[t]["rex"]["rex_v_vi"] for t in arm if "rex" in arm[t] and "rex_v_vi" in arm[t]["rex"]]
    if vv:
        n = sum(x["n"] for x in vv)
        L.append(f"- (v) archive deleted after training: identical decisions in {sum(x['v_bitwise_decisions'] for x in vv)}"
                 f"/{n} cells; (vi) fresh process after a hard kill + load: identical decisions in "
                 f"{sum(x['vi_bitwise_decisions'] for x in vv)}/{n} cells (bitwise: chosen indices and U values).")
    L.append("")
    # ---------------------------------------------------------------- mech
    L += ["**VMWM `mech` / `mech_gated` (run where C0 passed; RES-E MechLearner world model):**", ""]
    for t in ALL:
        m1 = _c(s1, t, "mech", "ordinary", "cam_live", "ordinary")
        if not m1:
            continue
        m2 = _c(s1, t, "mech", "ordinary", "cam_live", "learned")
        m3 = _c(s1, t, "mech", "ordinary", "mech", "param_init")
        m4 = _c(s1, t, "mech_gated", "ordinary", "cam_live", "ordinary")
        m5 = _c(s1, t, "mech", "ordinary", "rex", "ordinary")
        m6 = _c(s1, t, "mech", "ordinary", "retrieval", "ordinary")
        ok1 = m1 and m1["mean"] is not None and m1["mean"] >= 0.25
        ok3 = m3 and m3["mean"] is not None and m3["mean"] >= 0.20
        L.append(f"- {t}: mech - cam_live {f(m1)} (registered >= +0.25: {'met' if ok1 else 'not met'}); mech - "
                 f"cam_live full authority {f(m2)}; mech - mech_reset {f(m3)} (registered >= +0.20: "
                 f"{'met' if ok3 else 'not met'}); mech_gated - cam_live {f(m4)}; mech - REX {f(m5)}; mech - kNN {f(m6)}; "
                 f"executed actions changed by mech_gated "
                 f"{f(arm[t].get('mech_gated', {}).get('executed_changed_frac'), signed=False)}.")
    L.append("")
    # ---------------------------------------------------------------- level 6
    L += ["**Level 6 at research scale** (learned parameters causally improve verified returns relative to the same "
          "agent with parametric knowledge at its initial state AND to the memory-only kNN control; both paired CIs "
          "> 0):", "", "| task | arm | policy | vs initial parameters | vs kNN retrieval | Level 6 |", "|---|---|---|---|---|---|"]
    n_pass = 0
    for t, a, pol, vi, vk in level6(s1, f, sig):
        ok = sig(vi) == ">0" and vk is not None and sig(vk) == ">0"
        n_pass += int(ok)
        L.append(f"| {t} | {a} | {pol} | {f(vi)} | {f(vk) if vk else '—'} | {'PASS' if ok else 'no'} |")
    L += ["", f"Level-6 passes: {n_pass} (task, arm, policy) combinations.", ""]
    # ---------------------------------------------------------------- components
    L += ["**Components: effect on verified returns vs effect on parameters** (per task; Δ = paired contrast of "
          "normalised return, executed / full-authority policy; parameter-side statistics from the learner's own logs):",
          "", "| task | component (contrast) | Δ return executed | Δ return full authority | parameter-side effect |",
          "|---|---|---|---|---|"]
    arms = s1["arms"]
    for t in ALL:
        A = arms.get(t, {})
        if not A:
            continue
        r, ro, cl = A.get("rehab", {}), A.get("rehab_off", {}), A.get("cam_live", {})
        if ro and cl:
            L.append(f"| {t} | operator + information gate + lineage gate (rehab_off - cam_live) | "
                     f"{f(_c(s1, t, 'rehab_off', 'ordinary', 'cam_live', 'ordinary'))} | — | "
                     f"skipped updates {f(ro.get('gate_skip_frac'), signed=False)} (per-decision "
                     f"{f(ro.get('per_decision_skip_frac'), signed=False)}); lineage refusals "
                     f"{f(ro.get('lineage_refused'), signed=False)}; drift {f(ro.get('drift_total'), signed=False)} vs "
                     f"CAM {f(cl.get('drift_total'), signed=False)} |")
        if r and ro:
            L.append(f"| {t} | analytic head in U (rehab - rehab_off) | "
                     f"{f(_c(s1, t, 'rehab', 'ordinary', 'rehab_off', 'ordinary'))} | "
                     f"{f(_c(s1, t, 'rehab', 'learned', 'rehab_off', 'learned'))} | analytic rows "
                     f"{f(r.get('analytic_n'), 0, signed=False)}, re-versions accepted "
                     f"{f(r.get('reversions_accepted'), signed=False)} |")
        if r and A.get("rehab_noretr"):
            L.append(f"| {t} | episodic retrieval / context prior (rehab - rehab_noretr) | "
                     f"{f(_c(s1, t, 'rehab', 'ordinary', 'rehab_noretr', 'ordinary'))} | — | — |")
        for a in ("cam_live", "rehab", "rex", "mech", "mech_gated"):
            if A.get(a):
                L.append(f"| {t} | learned parameters of {a} (vs initial state) | "
                         f"{f(_c(s1, t, a, 'ordinary', a, 'param_init'))} | {f(_c(s1, t, a, 'learned', a, 'param_init'))} | "
                         f"alpha>0 in {f(A[a].get('alpha_pos_frac'), signed=False)} of learning decisions; drift "
                         f"{f(A[a].get('drift_total'), signed=False)} |")
    L.append("")
    # ---------------------------------------------------------------- C2
    if s2:
        L += ["**Warm-start drift (C2):**", ""]
        for regime, agg in s2["aggregate"].items():
            for a in ("cam_live", "rehab"):
                x = agg.get(a)
                if x:
                    L.append(f"- {regime} / {a}: successive-increment cosine {f(x['cos_mean'])}, R {f(x['R'], signed=False)}, "
                             f"MSD exponent {f(x['msd_exponent'], signed=False)} -> {x.get('form', 'n/a')} "
                             f"(registered random-walk test: {x.get('random_walk')}); capability slope "
                             f"{f(x['capability_slope_learned'], 3)} per run.")
            if "rehab_over_cam_displacement" in agg:
                L.append(f"- {regime}: rehab / cam_live across-warm-start displacement {f(agg['rehab_over_cam_displacement'], signed=False)}"
                         f" (registered 'stops it' iff CI < 0.5: {agg['rehab_stops_it']}); functional (U) ratio "
                         f"{f(agg['rehab_over_cam_U_displacement'], signed=False)}.")
        L.append("")
    return L
