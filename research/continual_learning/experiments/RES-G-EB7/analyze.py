"""Analysis of RES-G-EB7 (reads only evaluator outputs in results/RES-G-EB7/*/; writes results/RES-G/eb7/).

Per (mode, arm): per-seed and mean +- 95% t-interval of phase-1 forgetting (sealed split, F_i = max(0, max_{k>=l_i}
R[k,i] - R[T,i]), mean and worst over phase-1 capabilities), phase-1 / phase-2 / shell final R2, overall final mean,
max persistent bytes over evaluation rows, admissions and their labels, taints, persistence (bitwise), integrity.
H-G7b: backfill vs joint final outputs aligned by (split, capability, item).
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "RES-G-EB7")
OUT = os.path.join(ROOT, "results", "RES-G", "eb7")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262}


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    m = float(v.mean())
    h = float(T975.get(len(v), 2.0) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return {"mean": m, "ci95_half": h, "n": int(len(v)), "per_seed": [float(x) for x in v]}


def cell(d):
    if not os.path.exists(os.path.join(d, "DONE.json")):
        return None
    R = np.load(os.path.join(d, "R.npz"))
    chk = json.load(open(os.path.join(d, "checks.json")))
    rp = os.path.join(d, "metrics.recomputed.json")      # evalx remetric (current metrics code) when present
    met = json.load(open(rp))["metrics"] if os.path.exists(rp) else json.load(open(os.path.join(d, "metrics.json")))
    res = json.load(open(os.path.join(d, "resources.json")))
    ids = [c["id"] for c in chk["caps"]]
    Rs, lr = R["R_sealed"], R["learned_row"].astype(int)
    T = Rs.shape[0] - 1
    forg = {}
    for i, cid in enumerate(ids):
        if lr[i] < 0:
            continue
        forg[cid] = float(max(0.0, np.nanmax(Rs[lr[i]:, i]) - Rs[T, i]))
    p1 = [c for c in ids if c.startswith("phase1")]
    p2 = [c for c in ids if c.startswith("phase2")]
    fin = {cid: float(Rs[T, i]) for i, cid in enumerate(ids)}
    pers = chk.get("persistence") or []
    integ = chk.get("integrity") or {}
    units_ok = None
    if integ.get("checks"):
        allu = [u for c in integ["checks"] for u in c["units"].values()]
        units_ok = bool(allu) and all(u["unchanged_since_registration"] for u in allu) if allu else None
    rlast = res[-1] if res else {}
    return {"phase1_forgetting_mean": float(np.mean([forg[c] for c in p1])),
            "phase1_forgetting_worst": float(np.max([forg[c] for c in p1])),
            "phase1_final_mean": float(np.mean([fin[c] for c in p1])),
            "phase2_final_mean": float(np.mean([fin[c] for c in p2])),
            "shell_final": fin.get("shell"), "final_mean": met["C"].get("final_mean"),
            "forgetting_mean_all": met["C"].get("forgetting_mean"),
            "max_persistent_bytes": int(max(r.get("persistent_bytes", 0) for r in res)) if res else None,
            "admissions": [(a.get("event"), a.get("label")) for a in rlast.get("admissions", [])],
            "taints": rlast.get("taints", []), "n_families": rlast.get("n_families"),
            "persistence_bitwise": all(p["outputs"]["bitwise_all"] for p in pers) if pers else None,
            "integrity_units_unchanged": units_ok, "flags": {k: v for k, v in met["flags"].items() if v}}


def aligned_out(d):
    it = np.load(os.path.join(d, "items.npz"))
    key = np.stack([it["query_split"].astype(np.int64), it["query_cap"].astype(np.int64),
                    it["query_item"].astype(np.int64)], 1)
    o = np.lexsort(key.T[::-1])
    return key[o], it["final_out"][o]


def main():
    os.makedirs(OUT, exist_ok=True)
    cells = {}
    for d in sorted(glob.glob(os.path.join(RES, "*__s*"))):
        lab = os.path.basename(d)
        cfg, seed = lab.rsplit("__s", 1)
        c = cell(d)
        if c is not None:
            cells.setdefault(cfg, {})[int(seed)] = c
    summary = {}
    for cfg, by in sorted(cells.items()):
        seeds = sorted(by)
        agg = {k: ci([by[s][k] for s in seeds]) for k in ("phase1_forgetting_mean", "phase1_forgetting_worst",
                                                          "phase1_final_mean", "phase2_final_mean", "shell_final",
                                                          "final_mean", "max_persistent_bytes")}
        agg["seeds"] = seeds
        agg["admissions"] = {s: by[s]["admissions"] for s in seeds}
        agg["taints"] = {s: by[s]["taints"] for s in seeds}
        agg["persistence_bitwise_all"] = all(by[s]["persistence_bitwise"] for s in seeds)
        agg["integrity_units_unchanged"] = {s: by[s]["integrity_units_unchanged"] for s in seeds}
        agg["flags"] = {s: by[s]["flags"] for s in seeds}
        summary[cfg] = agg
    # H-G7b: backfill vs joint
    h7b = {}
    for mode in ("zero", "overlap"):
        for s in (0, 1, 2):
            a = os.path.join(RES, f"{mode}-backfill__s{s}")
            b = os.path.join(RES, f"{mode}-joint__s{s}")
            if os.path.exists(os.path.join(a, "DONE.json")) and os.path.exists(os.path.join(b, "DONE.json")):
                ka, oa = aligned_out(a)
                kb, ob = aligned_out(b)
                if ka.shape == kb.shape and np.array_equal(ka, kb):
                    diff = np.abs(oa - ob)
                    h7b[f"{mode}|s{s}"] = {"max_abs": float(diff.max()),
                                           "max_rel": float(diff.max() / max(np.abs(oa).max(), 1e-300)),
                                           "bitwise": bool(np.array_equal(oa, ob)), "n": int(len(oa))}
    out = {"summary": summary, "H-G7b_backfill_vs_joint": h7b}
    tmp = os.path.join(OUT, "analysis.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(tmp, os.path.join(OUT, "analysis.json"))

    def fmt(x, nd=3):
        if x is None:
            return "—"
        h = x["ci95_half"]
        return f"{x['mean']:.{nd}f}" + (f" ± {h:.{nd}f}" if h is not None else "")

    lines = ["# RES-G-EB7 results (dev seeds 0-2; evaluator clr.evalx; sealed split scored)", "",
             "Each cell: mean ± 95% t-interval half-width over 3 dev seeds [EMP-ours]. phase-1 forgetting = mean over "
             "phase-1 capabilities of max(0, best score since learned − final score). Bytes = max persistent bytes "
             "over evaluation rows (everything the learner needs to resume, incl. window, probes, archive).", ""]
    for mode in ("zero", "overlap"):
        lines += [f"## history_mode = {mode}", "",
                  "| arm | phase-1 forgetting (mean) | phase-1 forgetting (worst) | phase-1 final R2 | phase-2 final R2 "
                  "| shell R2 | max bytes | admissions (labels, seed 0) | persistence bitwise |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for cfg, a in summary.items():
            if not cfg.startswith(mode + "-"):
                continue
            adm = a["admissions"].get(0) or a["admissions"].get(min(a["seeds"]))
            labs = sorted({lb for _, lb in adm}) if adm else []
            lines.append(f"| {cfg[len(mode) + 1:]} | {fmt(a['phase1_forgetting_mean'])} | "
                         f"{fmt(a['phase1_forgetting_worst'])} | {fmt(a['phase1_final_mean'])} | "
                         f"{fmt(a['phase2_final_mean'])} | {fmt(a['shell_final'])} | "
                         f"{fmt(a['max_persistent_bytes'], 0)} | {len(adm) if adm else 0}: {', '.join(labs) or '—'} | "
                         f"{a['persistence_bitwise_all']} |")
        lines.append("")
    lines += ["## H-G7b: exact backfill vs joint retraining (final outputs aligned by split, capability, item)", "",
              "| cell | max abs diff | max rel diff | bitwise |", "|---|---|---|---|"]
    for k, v in h7b.items():
        lines.append(f"| {k} | {v['max_abs']:.2e} | {v['max_rel']:.2e} | {v['bitwise']} |")
    with open(os.path.join(OUT, "RESULTS_TABLES.md.tmp"), "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(os.path.join(OUT, "RESULTS_TABLES.md.tmp"), os.path.join(OUT, "RESULTS_TABLES.md"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
