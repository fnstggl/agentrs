"""Analysis of RES-G-G (evaluator outputs only) -> results/RES-G/g/analysis.json, RESULTS_TABLES.md."""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "RES-G-G")
OUT = os.path.join(ROOT, "results", "RES-G", "g")
T975 = {2: 12.706, 3: 4.303}


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {"mean": float(v.mean()), "ci95_half": float(T975.get(len(v), 2.0) * v.std(ddof=1) / np.sqrt(len(v)))
            if len(v) > 1 else None, "per_seed": v.tolist()}


def cell(d):
    if not os.path.exists(os.path.join(d, "DONE.json")):
        return None
    R = np.load(os.path.join(d, "R.npz"))
    chk = json.load(open(os.path.join(d, "checks.json")))
    rp = os.path.join(d, "metrics.recomputed.json")      # evalx remetric (current metrics code) when present
    met = json.load(open(rp))["metrics"] if os.path.exists(rp) else json.load(open(os.path.join(d, "metrics.json")))
    res = json.load(open(os.path.join(d, "resources.json")))
    T = R["R_sealed"].shape[0] - 1
    trained = [i for i, c in enumerate(chk["caps"]) if c["learned_row"] is not None and c["learned_row"] >= 0
               and not c.get("novel")]
    novel = [i for i, c in enumerate(chk["caps"]) if c.get("novel")]
    prot = R["R_protected"][T, trained] if "R_protected" in R.files else None
    last = res[-1] if res else {}
    maxb = max(r.get("persistent_bytes", 0) for r in res) if res else None
    budget = last.get("budget_bytes")
    pers = chk.get("persistence") or []
    return {"final_sealed": float(np.nanmean(R["R_sealed"][T, trained])),
            "final_protected": float(np.nanmean(prot)) if prot is not None else None,
            "novel_final": float(np.nanmean(R["R_sealed"][T, novel])) if novel else None,
            "forgetting_mean": met["C"].get("forgetting_mean"), "forgetting_worst": met["C"].get("forgetting_worst"),
            "max_bytes": maxb, "budget": budget,
            "within_budget": (maxb is not None and budget is not None and maxb <= budget) if budget else None,
            "diag": last.get("diag"), "name": last.get("notes"),
            "persistence_bitwise": all(p["outputs"]["bitwise_all"] for p in pers) if pers else None,
            "batch_dependence": met["flags"].get("batch_dependence")}


def main():
    os.makedirs(OUT, exist_ok=True)
    cells = {}
    for d in sorted(glob.glob(os.path.join(RES, "*__s*"))):
        cfg, s = os.path.basename(d).rsplit("__s", 1)
        c = cell(d)
        if c:
            cells.setdefault(cfg, {})[int(s)] = c
    summ = {}
    for cfg, by in cells.items():
        ss = sorted(by)
        summ[cfg] = {k: ci([by[s][k] for s in ss]) for k in ("final_sealed", "final_protected", "novel_final",
                                                              "forgetting_mean", "forgetting_worst", "max_bytes")}
        summ[cfg]["within_budget_all"] = all(by[s]["within_budget"] for s in ss if by[s]["within_budget"]
                                             is not None)
        summ[cfg]["diag_seed0"] = by[ss[0]]["diag"]
        summ[cfg]["persistence_bitwise_all"] = all(bool(by[s]["persistence_bitwise"]) for s in ss)
        summ[cfg]["batch_dependence_any"] = any(bool(by[s]["batch_dependence"]) for s in ss)
    with open(os.path.join(OUT, "analysis.json.tmp"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    os.replace(os.path.join(OUT, "analysis.json.tmp"), os.path.join(OUT, "analysis.json"))

    def f(x, nd=3):
        if x is None:
            return "—"
        return f"{x['mean']:.{nd}f}" + (f" ± {x['ci95_half']:.{nd}f}" if x.get("ci95_half") is not None else "")

    lines = ["# RES-G-G results (Component G probe; dev seeds 0-1; clr.evalx; mean ± 95% t half-width) [EMP-ours]", ""]
    for base, metric in (("EB2", "accuracy"), ("EB4", "R2")):
        lines += [f"## {base} ({'E-B12 over E-B2: random associations, recall' if base == 'EB2' else 'E-B12 over E-B4: hidden mechanisms, generalisation'})",
                  "", f"| memory | budget | sealed final {metric} | protected final | novel final | forgetting mean | "
                  "forgetting worst | max bytes | within budget | diagnostics (seed 0) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for cfg in sorted(summ, key=lambda c: (c.split("-")[1], int(c.split("-")[2][:-1]))):
            if not cfg.startswith(base):
                continue
            a = summ[cfg]
            _, mem, B = cfg.split("-")
            dg = a["diag_seed0"] or {}
            dstr = ", ".join(f"{k}={v}" for k, v in dg.items())
            lines.append(f"| {mem} | {B} | {f(a['final_sealed'])} | {f(a['final_protected'])} | "
                         f"{f(a['novel_final'])} | {f(a['forgetting_mean'])} | {f(a['forgetting_worst'])} | "
                         f"{f(a['max_bytes'], 0)} | {a['within_budget_all']} | {dstr} |")
        lines.append("")
    with open(os.path.join(OUT, "RESULTS_TABLES.md.tmp"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(os.path.join(OUT, "RESULTS_TABLES.md.tmp"), os.path.join(OUT, "RESULTS_TABLES.md"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
