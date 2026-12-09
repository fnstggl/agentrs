"""Level-by-level summary (DIRECTIVE Part 5 §15 levels 1-5) computed from results/RES-E raw files; used by
write_report.py. Returns markdown lines and a dict of headline numbers."""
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


def f3(x):
    return "n/a" if not np.isfinite(x) else f"{x:.3f}"


PRIV = {1: "parents + mechanism ids declared (PRIVILEGED level)", 2: "parents declared; identity from history only",
        3: "parents unknown; exact per-variable codes", 4: "parents unknown; noisy codes, hidden confounders, obs. noise",
        5: "parents unknown; no context, delay 1, noise x4, sparse silent shifts"}


def level_table():
    px = _load("EB10proxy")
    ct = _load("EB10control")
    H = {}
    lines = ["| level | privileges | mech R² (proxy) | labelled-L1 | cum-ridge | mlp-replay | x3 | mech versions / true pairs |"
             " ARI | ctx chunk correct | causal-label precision / recall | control: mech / ridgewm / mlpwm / random |"
             " seeds (proxy / control) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lv in range(1, 6):
        def pick(ln):
            return [r for r in px if r["level"] == lv and r["learner"] == ln]
        me = pick("mech")
        vals = {ln: m([r["final_mean"] for r in pick(ln)]) for ln in ("mech", "labelled-L1", "cum-ridge", "mlp-replay",
                                                                        "x3")}
        ver = m([r["counts"].get("confirmed") for r in me])
        tp = m([r["true_var_mech_pairs"] for r in me])
        ari = m([r["assignment"]["total"]["ari_mean"] for r in me])
        cc = [np.mean([c == j for j, c in enumerate(r["ctx_chunk"])]) for r in me
              if any(c is not None for c in r["ctx_chunk"])]
        cp = m([r["edges_causal_labelled"]["precision"] for r in me])
        cr = m([r["edges_causal_labelled"]["recall"] for r in me])
        cv = {an: m([r["summary"]["acc_final"] for r in ct if r["level"] == lv and r["agent"] == an])
              for an in ("mech", "ridgewm", "mlpwm", "random")}
        nct = len([r for r in ct if r["level"] == lv and r["agent"] == "mech"])
        H[lv] = {"proxy": vals, "versions": ver, "true_pairs": tp, "ari": ari, "ctx": m(cc) if cc else None,
                 "causal_p": cp, "causal_r": cr, "control": cv, "n_proxy": len(me), "n_control": nct}
        lines.append(f"| {lv} | {PRIV[lv]} | {f3(vals['mech'])} | {f3(vals['labelled-L1']) if lv == 1 else '-'} | "
                     f"{f3(vals['cum-ridge'])} | {f3(vals['mlp-replay'])} | {f3(vals['x3'])} | {ver:.1f} / {tp:.1f} | "
                     f"{f3(ari)} | {f3(m(cc)) if cc else '- (no context)'} | {f3(cp)} / {f3(cr)} | "
                     + " / ".join(f3(cv[a]) for a in ("mech", "ridgewm", "mlpwm", "random")) + f" | {len(me)} / {nct} |")
    return lines, H
