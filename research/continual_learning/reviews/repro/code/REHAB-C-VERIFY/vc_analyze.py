"""Analysis of CAM-REHAB-VC1 / VC2 (reviewer code, written before the VC1 / VC2 results were read).
Per seed: nr = mean over evaluation regimes of the evaluator's norm_return; ret = mean over regimes of the raw return;
paired differences over seeds present in both cells (DONE only), mean + 95 % t-interval + exact sign-flip p.
usage: python vc_analyze.py -> results/cam_rehab/VERIFY-C/{CAM-REHAB-VC1,CAM-REHAB-VC2}/summary.json + TABLES_VC.md
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from vc_common import OUT_ROOT, atomic_json, boot_ratio, fmt_ci, signflip_p, t_ci  # noqa: E402


def load(exp: str):
    D = {}
    for f in glob.glob(os.path.join(OUT_ROOT, exp, "*", "*", "seed*", "result.json")):
        task, arm, sd = f.split(os.sep)[-4:-1]
        if task == "persist" or not os.path.exists(os.path.join(os.path.dirname(f), "DONE.json")):
            continue
        r = json.load(open(f))
        if r.get("failed"):
            continue
        D.setdefault(task, {}).setdefault(arm, {})[int(sd[4:])] = r
    return D


def m(r, pol, key="norm_return"):
    v = [x[key] for k, x in r["eval"].items() if k.split("/")[0] == pol]
    return float(np.mean(v)) if v else None


def per_reg(r, pol, key="norm_return"):
    return {k.split("/")[1]: x[key] for k, x in r["eval"].items() if k.split("/")[0] == pol}


def contrast(DA, pa, DB, pb):
    s = sorted(set(DA) & set(DB))
    rows = [(k, m(DA[k], pa), m(DB[k], pb), m(DA[k], pa, "return"), m(DB[k], pb, "return")) for k in s]
    rows = [x for x in rows if None not in x]
    bad = [k for k in s if DA[k]["sealed_hash"] != DB[k]["sealed_hash"]]
    d = [a - b for _, a, b, _, _ in rows]
    dr = [a - b for _, _, _, a, b in rows]
    return {"seeds": [x[0] for x in rows], "sealed_mismatch": bad, "nr": t_ci(d), "nr_p": signflip_p(d),
            "ret": t_ci(dr), "ret_p": signflip_p(dr), "d_nr": d, "d_ret": dr}


def above(c):
    return c["lo"] is not None and c["lo"] > 0


def includes0_or_below(c):
    return c["lo"] is not None and c["lo"] <= 0


def vc1(D):
    out = {"tasks": {}}
    for task, A in D.items():
        T = {"n_cells": {a: len(v) for a, v in A.items()}, "arms": {}, "contrasts": {}}
        for a, cells in A.items():
            pols = sorted({k.split("/")[0] for k in next(iter(cells.values()))["eval"]})
            T["arms"][a] = {p: {"nr": t_ci([m(r, p) for r in cells.values()]),
                                "ret": t_ci([m(r, p, "return") for r in cells.values()]),
                                "succ": t_ci([m(r, p, "success") for r in cells.values()]),
                                "per_regime_nr": {rg: t_ci([per_reg(r, p)[rg] for r in cells.values()])
                                                  for rg in per_reg(next(iter(cells.values())), p)}}
                            for p in pols}
        C = [("P1", "mech", "ordinary", "retrieval", "ordinary"), ("P2", "mech", "ordinary", "mech", "param_init"),
             ("P3", "pknn", "ordinary", "retrieval", "ordinary"), ("P4", "mech", "ordinary", "pknn", "ordinary"),
             ("S1", "pridge", "ordinary", "retrieval", "ordinary"), ("S2", "mech", "ordinary", "pridge", "ordinary"),
             ("S3", "pknnh", "ordinary", "retrieval", "ordinary"), ("S4", "mech", "ordinary", "pknnh", "ordinary"),
             ("L6a", "pknn", "ordinary", "pknn", "param_init"), ("L6b", "pridge", "ordinary", "pridge", "param_init"),
             ("L6c", "pknnh", "ordinary", "pknnh", "param_init"),
             ("G1", "mech_gated", "learned", "retrieval", "ordinary"),
             ("G2", "mech_gated", "learned", "mech_gated", "param_init"),
             ("G3", "mech_gated", "ordinary", "retrieval", "ordinary"),
             ("G4", "mech_gated", "ordinary", "mech_gated", "param_init"),
             ("G5", "mech_gated", "learned", "pknn", "ordinary")]
        for cid, a, pa, b, pb in C:
            if a in A and b in A:
                c = contrast(A[a], pa, A[b], pb)
                c["label"] = f"{a}/{pa} - {b}/{pb}"
                T["contrasts"][cid] = c
        # param_init of every planner arm should equal mech_reset (empty model -> uniform tilt): check
        chk = {}
        for a in ("pknn", "pridge", "pknnh"):
            if a in A and "mech" in A:
                s = sorted(set(A[a]) & set(A["mech"]))
                chk[a] = int(sum(1 for k in s if json.dumps(A[a][k]["eval"].get("param_init/r0"), sort_keys=True) ==
                                 json.dumps(A["mech"][k]["eval"].get("param_init/r0"), sort_keys=True)))
                chk[a + "_n"] = len(s)
        T["param_init_equals_mech_reset"] = chk
        Cn = T["contrasts"]
        if all(k in Cn for k in ("P1", "P3", "P4")):
            T["share_P3_over_P1"] = boot_ratio(Cn["P3"]["d_nr"], Cn["P1"]["d_nr"]) if len(Cn["P3"]["d_nr"]) == len(
                Cn["P1"]["d_nr"]) and Cn["P3"]["seeds"] == Cn["P1"]["seeds"] else None
            p1, p3, p4 = Cn["P1"]["nr"], Cn["P3"]["nr"], Cn["P4"]["nr"]
            if above(p1) and above(p4):
                dec = "SUPPORTED (statistics beyond memory-only dynamics)" if not above(p3) else \
                      "BOTH CONTRIBUTE (P3 > 0 and P4 > 0)"
            elif above(p3) and includes0_or_below(p4):
                dec = "REFUTED: advantage attributable to goal parse + planner (memory-only dynamics suffice)"
            elif above(p3) and above(p4):
                dec = "BOTH CONTRIBUTE"
            else:
                dec = "INCONCLUSIVE"
            T["decision"] = dec
            T["pknn_passes_rehabc_level6"] = bool("L6a" in Cn and above(Cn["L6a"]["nr"]) and above(p3))
        out["tasks"][task] = T
    return out


def vc2(D2, D1):
    out = {}
    for task, A in D2.items():
        if "rex" not in A:
            continue
        retr = D1.get(task, {}).get("retrieval", {})
        T = {"n": len(A["rex"])}
        for pol in ("ordinary", "learned"):
            ci = contrast(A["rex"], pol, A["rex"], "param_init")
            cr = contrast(A["rex"], pol, retr, "ordinary") if retr else None
            T[pol] = {"vs_init": ci, "vs_retrieval": cr,
                      "level6_nr": bool(cr and above(ci["nr"]) and above(cr["nr"])),
                      "level6_ret": bool(cr and above(ci["ret"]) and above(cr["ret"]))}
        T["arm"] = {p: t_ci([m(r, p) for r in A["rex"].values()]) for p in ("ordinary", "learned", "param_init")}
        out[task] = T
    return out


def main():
    D1, D2 = load("CAM-REHAB-VC1"), load("CAM-REHAB-VC2")
    s1, s2 = vc1(D1), vc2(D2, D1)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_json(os.path.join(OUT_ROOT, "CAM-REHAB-VC1", "summary.json"), {"time": stamp, **s1})
    atomic_json(os.path.join(OUT_ROOT, "CAM-REHAB-VC2", "summary.json"), {"time": stamp, "tasks": s2})
    L = [f"# VC1 / VC2 tables (generated by vc_analyze.py at {stamp}; reviewer code)", ""]
    for task, T in s1["tasks"].items():
        L += [f"## VC1 {task} (cells per arm: {T['n_cells']})", "",
              "| arm | policy | norm. return | raw return | success | per regime (norm.) |", "|---|---|---|---|---|---|"]
        for a, P in sorted(T["arms"].items()):
            for p, v in P.items():
                pr = "; ".join(f"{rg} {fmt_ci(c)}" for rg, c in v["per_regime_nr"].items()) if len(v["per_regime_nr"]) > 1 else ""
                L.append(f"| {a} | {p} | {fmt_ci(v['nr'])} | {fmt_ci(v['ret'], 3)} | {fmt_ci(v['succ'])} | {pr} |")
        L += ["", "| id | contrast | Δ norm. return | p | Δ raw return | p | sealed mismatches |", "|---|---|---|---|---|---|---|"]
        for cid, c in T["contrasts"].items():
            L.append(f"| {cid} | {c['label']} | {fmt_ci(c['nr'])} | {c['nr_p']:.4f} | {fmt_ci(c['ret'], 3)} | "
                     f"{c['ret_p']:.4f} | {len(c['sealed_mismatch'])} |")
        if "decision" in T:
            sh = T.get("share_P3_over_P1")
            sh_txt = "—" if not sh or sh.get("ratio") is None else f"{sh['ratio']:.2f} [{sh['lo']:.2f}, {sh['hi']:.2f}]"
            L += ["", f"Decision (registered rule): **{T['decision']}**; pknn passes REHAB-C's Level-6 criterion: "
                      f"{T['pknn_passes_rehabc_level6']}; share P3/P1 = {sh_txt}",
                  f"param_init identical to mech_reset (cells): {T['param_init_equals_mech_reset']}", ""]
    L += ["## VC2 REX-CAM on fresh seeds (Level 6 = vs readouts reset AND vs VC1 retrieval, both CIs > 0)", "",
          "| task | policy | vs readouts reset (norm.) | vs retrieval (norm.) | Level 6 norm. | vs reset (raw) | vs retrieval (raw) | Level 6 raw |",
          "|---|---|---|---|---|---|---|---|"]
    for task, T in s2.items():
        for pol in ("ordinary", "learned"):
            v = T[pol]
            cr = v["vs_retrieval"]
            L.append(f"| {task} | {pol} | {fmt_ci(v['vs_init']['nr'])} | {fmt_ci(cr['nr']) if cr else '—'} | "
                     f"{v['level6_nr']} | {fmt_ci(v['vs_init']['ret'], 3)} | {fmt_ci(cr['ret'], 3) if cr else '—'} | "
                     f"{v['level6_ret']} |")
    with open(os.path.join(OUT_ROOT, "TABLES_VC.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
