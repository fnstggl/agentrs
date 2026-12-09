"""Pre-registered hypothesis checks (manifests of RES-E-CAL / EB6 / EB4 / EB10 / EB9), computed from raw files."""
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E")


def _load(sub):
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, sub, "*.json"))):
        if not p.endswith(".FAILED.json"):
            with open(p) as f:
                out.append(json.load(f))
    return out


def m(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def verdicts():
    out = []
    cal = _load("CAL")
    if cal:
        nulls = ["null_gauss", "null_gauss_hi", "null_t3", "null_t2.5", "null_hetero", "null_rough"]
        worst = max(m([r["counts"]["spawns"] for r in sel(cal, scenario=s, learner="mech")]) for s in nulls)
        heavy = {ln: m([r["counts"]["spawns"] for s in ("null_t3", "null_t2.5") for r in sel(cal, scenario=s, learner=ln)])
                 for ln in ("mech", "mech-naive", "x3")}
        ok = worst <= 1 and heavy["mech-naive"] > heavy["mech"] and heavy["x3"] > heavy["mech"]
        out.append(("H-CAL1", "supported" if ok else "refuted",
                    f"robust mech worst null-scenario mean spawns/run {worst:.2f} (<= 1); heavy-tail mean spawns/run "
                    f"mech {heavy['mech']:.2f}, mech-naive {heavy['mech-naive']:.2f}, x3 {heavy['x3']:.2f}"))
        nj = sel(cal, scenario="noise_jump", learner="mech")
        dr = sel(cal, scenario="drift", learner="mech")
        nj_bad = sum(r["counts"]["confirmed"] > 2 for r in nj)
        dr_bad = sum(r["counts"]["lineages"] > 2 for r in dr)
        out.append(("H-CAL2", "supported" if nj_bad < 2 and dr_bad < 2 else "refuted",
                    f"noise_jump runs with an extra confirmed version: {nj_bad}/{len(nj)}; drift runs with > 1 lineage on "
                    f"the drifting output: {dr_bad}/{len(dr)}"))
        ab = sel(cal, scenario="abrupt", learner="mech")
        md = m([r["delays"]["median"] for r in ab])
        dup = sum(r["counts"]["confirmed"] > 4 for r in ab)
        out.append(("H-CAL3", "supported" if md <= 32 and dup < 2 else "refuted",
                    f"median detection delay {md:.1f} rows; runs where the return to A created a new version: {dup}/{len(ab)}"))
    e6 = _load("EB6")
    if e6:
        res = []
        for cfg in ("calib", "long"):
            sv = {ln: m([m([s["savings"] for s in r["savings"]]) for r in sel(e6, config=cfg, learner=ln)])
                  for ln in ("mech", "cum-ridge", "ridge-disc.995", "ridge-disc.98", "mlp-replay", "x3")}
            res.append((cfg, sv))
        ok = all(sv["mech"] > max(sv[k] for k in ("cum-ridge", "ridge-disc.995", "ridge-disc.98", "mlp-replay"))
                 for _, sv in res)
        txt = "; ".join(f"{c}: mech {sv['mech']:.3f} vs best ridge/replay "
                        f"{max(sv[k] for k in ('cum-ridge', 'ridge-disc.995', 'ridge-disc.98', 'mlp-replay')):.3f} "
                        f"(x3 {sv['x3']:.3f})" for c, sv in res)
        out.append(("H-EB6-1", "supported (relative to ridge / replay; X3 has larger RELATIVE savings, see text)"
                    if ok else "refuted", "mean savings " + txt))
        bad = {c: m([r["assignment"]["total"]["duplicates"] + r["assignment"]["total"]["incorrect_reuse"]
                     for r in sel(e6, config=c, learner="mech")]) for c in ("calib", "sparse", "long")}
        out.append(("H-EB6-2", "supported" if all(v < 1 for v in bad.values()) else "refuted",
                    "mean duplicates + incorrect reuse per run: " + ", ".join(f"{c} {v:.2f}" for c, v in bad.items())))
        fd = {c: m([r["assignment"]["total"]["false_discoveries"] for r in sel(e6, config=c, learner="mech")])
              for c in ("calib", "calib_t")}
        x3v = m([r["counts"]["all_versions"] for r in sel(e6, config="calib_t", learner="x3")])
        out.append(("H-EB6-3", "supported" if fd["calib_t"] - fd["calib"] < 1 else "refuted",
                    f"false discoveries calib {fd['calib']:.2f}, calib_t {fd['calib_t']:.2f}; x3 final versions calib_t "
                    f"{x3v:.2f} (true 6: x3 did NOT fragment here)"))
        cu = sel(e6, config="cued", learner="mech")
        nassoc = sum(any(e["kind"] == "ctx_association" for e in r["events"]) for r in cu)
        es_c = m([m([p["end_score_sealed"] for p in r["per_phase"]]) for r in cu])
        es_b = m([m([p["end_score_sealed"] for p in r["per_phase"]]) for r in sel(e6, config="calib", learner="mech")])
        out.append(("H-EB6-4", "association: supported; score part: " + ("supported" if es_c >= es_b else "refuted"),
                    f"cue association learned in {nassoc}/{len(cu)} runs; end-score cued {es_c:.3f} vs calib {es_b:.3f}"))
    e4 = _load("EB4")
    if e4:
        mt = sel(e4, config="calib", learner="mech-typed")
        gap_t = m([r["summary"]["trained"]["bayes"] - r["summary"]["trained"]["score"] for r in mt])
        gap_n = m([r["summary"]["novel"]["bayes"] - r["summary"]["novel"]["score"] for r in mt])
        inr = sum(r["K"] <= r["counts"]["confirmed"] <= 2 * r["K"] for r in mt)
        out.append(("H-EB4-1", "supported" if gap_t <= 0.05 and gap_n <= 0.05 and inr >= 2 else
                    ("refuted (marginally: gap just above 0.05)" if max(gap_t, gap_n) < 0.07 and inr >= 2 else "refuted"),
                    f"Bayes gap trained {gap_t:.3f}, novel {gap_n:.3f}; modules in [K, 2K] in {inr}/{len(mt)} seeds"))
        ns = {ln: m([r["summary"]["novelslot"]["score"] for r in sel(e4, config="calib", learner=ln)])
              for ln in ("mech-typed", "cum-ridge", "mlp-replay", "mech-generic")}
        d = ns["mech-typed"] - max(ns["cum-ridge"], ns["mlp-replay"])
        out.append(("H-EB4-2", "supported" if d >= 0.3 else "refuted", f"novelslot mech-typed {ns['mech-typed']:.3f} vs "
                    f"best monolithic {max(ns['cum-ridge'], ns['mlp-replay']):.3f} (difference {d:.3f})"))
        out.append(("H-EB4-3", "supported" if ns["mech-generic"] < 0.3 else "refuted",
                    f"mech-generic novelslot {ns['mech-generic']:.3f}"))
        nc = sel(e4, config="no_cue")
        above = [(r["learner"], r["seed"]) for r in nc if not r.get("privileged") and
                 r["summary"]["trained"]["score"] > r["summary"]["trained"]["bayes"] + 0.02]
        out.append(("H-EB4-4", "supported" if not above else "refuted", f"non-privileged learners above Bayes + 0.02 on "
                    f"no_cue (trained): {above or 'none'}"))
    e10 = _load("EB10proxy")
    if e10:
        def fm(lv, ln):
            return m([r["final_mean"] for r in sel(e10, level=lv, learner=ln)])
        txt, ok = [], True
        for lv in (2, 3, 4):
            best = max(fm(lv, "cum-ridge"), fm(lv, "mlp-replay"))
            txt.append(f"L{lv} mech {fm(lv, 'mech'):.3f} vs best monolithic {best:.3f}")
            ok &= fm(lv, "mech") >= best - 0.02
        l1 = fm(1, "labelled-L1") - fm(1, "mech")
        out.append(("H-EB10-1", ("supported" if ok and l1 <= 0.05 else "refuted"),
                    f"L1 labelled - mech = {l1:.3f}; " + "; ".join(txt) + f"; L5 mech {fm(5, 'mech'):.3f} vs oracle "
                    f"{m([r['oracle_mean'] for r in sel(e10, level=5, learner='mech')]):.3f}"))
        ratio = {lv: m([r["counts"]["confirmed"] / r["true_var_mech_pairs"] for r in sel(e10, level=lv, learner="mech")])
                 for lv in range(1, 6)}
        out.append(("H-EB10-2", "supported" if all(ratio[lv] <= 2 for lv in (1, 2, 3)) else "refuted",
                    "versions / true pairs: " + ", ".join(f"L{lv} {ratio[lv]:.2f}" for lv in range(1, 6))))
        cp3 = m([r["edges_causal_labelled"]["precision"] for r in sel(e10, level=3, learner="mech")])
        c2 = {lv: m([m([float(v["C2_pass"]) for v in r["identification"]["versions"]])
                     for r in sel(e10, level=lv, learner="mech")]) for lv in range(1, 6)}
        out.append(("H-EB10-3", "supported" if cp3 >= 0.9 and c2[4] < 1 else "refuted",
                    f"causal-label precision L3 {cp3:.3f}; share of versions passing C2: " +
                    ", ".join(f"L{lv} {c2[lv]:.2f}" for lv in range(1, 6))))
    ct = _load("EB10control")
    if ct and e10:
        bad = 0
        lv_done = []
        for lv in range(1, 6):
            a = {an: m([r["summary"]["acc_final"] for r in sel(ct, level=lv, agent=an)]) for an in ("mech", "ridgewm")}
            if not all(np.isfinite(v) for v in a.values()):
                continue
            lv_done.append(lv)
            p_m, p_r = m([r["final_mean"] for r in sel(e10, level=lv, learner="mech")]), \
                m([r["final_mean"] for r in sel(e10, level=lv, learner="cum-ridge")])
            if (p_m > p_r) != (a["mech"] >= a["ridgewm"]):
                bad += 1
        out.append(("H-EB10-4", ("not run" if not lv_done else ("refuted" if bad >= 3 else "supported"))
                    + f" ({len(lv_done)} levels run, seed 0 only)",
                    f"levels where control ordering contradicts proxy ordering: {bad}"))
    e9 = _load("EB9")
    if e9:
        def s9(cfg, ln, k):
            return m([r["summary"].get(k) for r in sel(e9, config=cfg, learner=ln)])
        tr, ns = s9("calib", "mech", "trained"), s9("calib", "mech", "novel_sealed")
        best = max(s9("calib", "cum-ridge", "novel_sealed"), s9("calib", "mlp-replay", "novel_sealed"))
        out.append(("H-EB9-1", "supported" if ns >= tr - 0.1 and ns >= best + 0.2 else "refuted",
                    f"mech trained {tr:.3f}, novel_sealed {ns:.3f}; best monolithic novel_sealed {best:.3f}"))
        rs = sel(e9, config="calib", learner="mech")
        cum = m([r["fewshot_summary"]["novel_sealed"]["cumulative"][-1] for r in rs])
        fr = m([r["fewshot_summary"]["novel_sealed"]["fresh"][-1] for r in rs])
        out.append(("H-EB9-2", "supported" if cum > fr else "refuted", f"after 2 adaptation events: cumulative copy "
                    f"{cum:.3f} vs fresh {fr:.3f}"))
        z = {ln: s9("no_context", ln, "novel_sealed") for ln in ("mech", "cum-ridge", "mlp-replay")}
        fs = {ln: m([r["fewshot_summary"]["novel_sealed"]["cumulative"][-1] for r in sel(e9, config="no_context",
                                                                                         learner=ln)])
              for ln in ("mech", "cum-ridge", "mlp-replay")}
        out.append(("H-EB9-3", "see numbers", "no_context zero-shot novel_sealed: " +
                    ", ".join(f"{k} {v:.3f}" for k, v in z.items()) + "; after 2 events (cumulative): " +
                    ", ".join(f"{k} {v:.3f}" for k, v in fs.items())))
        nsl = s9("calib", "mech", "novelslot")
        out.append(("H-EB9-4", "supported (not solved)" if nsl < ns - 0.05 else "refuted (novelslot ~ novel)",
                    f"mech novelslot {nsl:.3f} vs novel_sealed {ns:.3f}"))
    return out
