"""Summarise results/RES-G/solvers/rows.jsonl -> results/RES-G/solvers/SUMMARY.md + summary.json."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "results", "RES-G", "solvers")


def group_of(cond: str) -> str:
    parts = cond.split("|")
    if parts[0].startswith("synth"):
        return f"{parts[0]}|{parts[1]}|{parts[2]}|{parts[4]}"       # synth|d64|kappa|lam (seeds pooled)
    return f"{parts[0]}|{parts[2]}"                                    # family|lam (seeds pooled)


def main():
    rows = [json.loads(l) for l in open(os.path.join(D, "rows.jsonl"))]
    rows = [r for r in rows if "solver_spec" in r]
    G = defaultdict(lambda: defaultdict(list))
    for r in rows:
        name = r.get("solver") or r["solver_spec"]["kind"]
        G[group_of(r["condition"])][name].append(r)
    out, lines = {}, ["# RES-G solver study (float64; dev seeds; reference = QR + long-double refinement)", "",
                      "Per group: max over seeds. relW = ||W - W_ref||_F / ||W_ref||_F; probe err = max |Z_probe (W - "
                      "W_ref)| / max |Z_probe W_ref| (E-B1: span split; synth: 1,000 held-out rows). low-E R2: R2 on the "
                      "E-B1 late low-energy unit probes vs the noise-free oracle (reference value in the header). "
                      "Failures are listed, never dropped. [EMP-ours]", ""]
    for g in sorted(G):
        any_r = next(iter(G[g].values()))[0]
        ref_r2 = [r.get("probe_low_energy_unit_r2_reference") for rs in G[g].values() for r in rs
                  if r.get("probe_low_energy_unit_r2_reference") is not None]
        kap = max(r["reference"]["cond_A"] for rs in G[g].values() for r in rs)
        lines += [f"## {g}  (d = {any_r['d']}, n = {any_r['n']}, max cond(A) = {kap:.2e}"
                  + (f", reference low-E R2 = {np.mean(ref_r2):.3f}" if ref_r2 else "") + ")", "",
                  "| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | "
                  "diagnostics / failures |", "|---|---|---|---|---|---|---|---|"]
        out[g] = {}
        for name, rs in sorted(G[g].items(), key=lambda kv: (kv[1][0].get("label", "z"), kv[0])):
            ok = [r for r in rs if r.get("ok")]
            fails = [f"{r.get('failure')}" for r in rs if not r.get("ok")]
            relw = max((r["rel_err_W"] for r in ok), default=None)
            pk = [k for k in (ok[0] if ok else {}) if k.endswith("_rel_err") and k.startswith("probe_")
                  and "low_energy" not in k]
            perr = max((r[pk[0]] for r in ok), default=None) if pk else None
            le = [r.get("probe_low_energy_unit_r2_vs_truth") for r in ok
                  if r.get("probe_low_energy_unit_r2_vs_truth") is not None]
            tm = np.mean([r["t_update_s"] + r["t_solve_s"] for r in ok]) if ok else None
            sb = max((r["state_bytes"] for r in ok), default=None)
            diag = {}
            for r in ok:
                for k, v in (r.get("diagnostics") or {}).items():
                    if isinstance(v, (int, float)) and v is not None:
                        diag[k] = max(diag.get(k, -np.inf), v) if k not in ("min_eig_P",) else min(
                            diag.get(k, np.inf), v)
            dstr = ", ".join(f"{k}={v:.2g}" for k, v in diag.items() if k in (
                "omitted_rel_fro", "discarded_spectral_fraction", "S_rel_err_fro", "true_rel_residual",
                "W_err_bound_fro", "iterations", "sym_err_rel", "min_eig_P", "delta", "density"))
            if fails:
                dstr += ("; " if dstr else "") + f"FAILED {len(fails)}/{len(rs)}: {sorted(set(fails))}"
            label = rs[0].get("label", "?")
            lines.append(f"| {name} | {label} | {relw:.1e} | {perr:.1e} | "
                         f"{(np.mean(le) if le else float('nan')):.3f} | {tm:.3f} | {sb} | {dstr} |"
                         if relw is not None else f"| {name} | {label} | — | — | — | — | — | {dstr} |")
            out[g][name] = {"label": label, "relW_max": relw, "probe_rel_err_max": perr,
                            "low_energy_r2_mean": float(np.mean(le)) if le else None, "time_mean_s": tm,
                            "state_bytes": sb, "diagnostics": diag, "failures": fails, "n": len(rs)}
        lines.append("")
    with open(os.path.join(D, "summary.json.tmp"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(os.path.join(D, "summary.json.tmp"), os.path.join(D, "summary.json"))
    with open(os.path.join(D, "SUMMARY.md.tmp"), "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(os.path.join(D, "SUMMARY.md.tmp"), os.path.join(D, "SUMMARY.md"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
