"""Summarise E-A1 rows.jsonl into results/E-A1/RESULTS.md tables (max over seeds of relative errors)."""
import json, collections, math
rows = [json.loads(l) for l in open("results/E-A1/rows.jsonl")]
methods = ["ridge_f64", "cholrls_f64", "rlsinv_f64", "ridge_f32", "rlsinv_f32"]
key = lambda r: (r["kind"], r["d"], r["lam"], r["kappa_target"], r["n"])
g = collections.defaultdict(list)
for r in rows:
    g[key(r)].append(r)
lines = ["| data | d | λ | κ target | n | κ(A) max | tol f64 | " + " | ".join(m + " relW (max) / fail" for m in methods) + " |",
         "|" + "---|" * (6 + 1 + len(methods))]
viol = []
for k in sorted(g, key=lambda k: (k[0], k[1], k[2], k[3] or 0, k[4])):
    rs = g[k]
    cells = []
    for m in methods:
        vals = [r.get(f"{m}_relW") for r in rs if f"{m}_relW" in r]
        fails = sum(r.get(f"{m}_failed", False) for r in rs)
        if not vals:
            cells.append("—")
            continue
        fin = [v for v in vals if v is not None and math.isfinite(v)]
        cells.append(f"{max(fin):.2g}" + (f" / {fails} fail" if fails else "") if fin else f"all {fails} fail")
    tol = max(r["tol_f64"] for r in rs)
    for r in rs:
        if r.get("ridge_f64_relW", 0) > r["tol_f64"]:
            viol.append((k, r["seed"], r["ridge_f64_relW"], r["tol_f64"]))
    lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {max(r['kappa_A'] for r in rs):.2g} | {tol:.2g} | "
                 + " | ".join(cells) + f" |  (seeds={len(rs)})")
out = ["# E-A1 results", "", f"Rows: {len(rows)} (manifest planned 84). Cells: max over seeds of ‖W−W_ref‖/‖W_ref‖; "
       "'fail' = Cholesky/LinAlg failure or non-finite W.", "",
       f"Pre-registered refutation test (ridge_f64 above tolerance at any checkpoint): {len(viol)} violations.", ""]
out += [f"- violation {v}" for v in viol]
out += [""] + lines
open("results/E-A1/RESULTS.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[:8])); print(len(lines))
