"""Aggregate X2 prototype results into markdown tables (mean +- std over seeds)."""
import glob
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def ms(v, p=3):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.{p}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{p}f}"


def size_of(s):
    for k in ("lazy_ints", "lazy_floats", "floats", "ints"):
        if k in s:
            return s[k]
    return s.get("params", 0) + s.get("buffer_ints", 0)


def summarize_a(d):
    rows, by = [], {}
    for f in sorted(glob.glob(os.path.join(d, "*_s*.json"))):
        r = json.load(open(f))
        by.setdefault(r["method"], []).append(r)
    order = ["lace", "lace_p", "lace4", "dictridge", "rfridge", "mlp_joint", "mlp_replay", "mlp_seq", "knn"]
    out = ["| method | seeds | final acc, seen tasks | worst seen task | held-out (unseen combos) | mean forgetting | max forgetting | "
           "BWT | just-learned acc R[i,i] | persistent state (numbers; mlp_joint incl. stored data) | time s |", "|" + "---|" * 11]
    curves = {}
    for m in order:
        if m not in by:
            continue
        acc, worst, held, mf, xf, bwt, dg, sz, tm = [], [], [], [], [], [], [], [], []
        for r in by[m]:
            R, ck = r["R"], r["ckpts"]
            T = ck[-1]
            final = np.array(R[-1])
            acc.append(final.mean()); worst.append(final.min()); held.append(r["heldout"][-1])
            F = []
            for i in range(T):
                prev = [R[k][i] for k in range(len(ck) - 1) if ck[k] > i]
                if r["diag"]:
                    prev.append(r["diag"][i])
                F.append(max(prev) - final[i] if prev else 0.0)
            mf.append(np.mean(F)); xf.append(np.max(F))
            if r["diag"]:
                bwt.append(np.mean(final - np.array(r["diag"]))); dg.append(np.mean(r["diag"]))
            extra_data = 0
            if m == "mlp_joint":   # joint training must keep every sample: (inputs + outputs) ints per sample
                a = r["args"]; extra_data = a["T"] * a["n_train"] * (a["d"] + 1 + a["d"])
            sz.append(size_of(r["size"][-1]) + extra_data); tm.append(r["time_s"])
            curves.setdefault(m, []).append(r["heldout"])
        out.append(f"| {m} | {len(by[m])} | {ms(acc)} | {ms(worst)} | {ms(held)} | {ms(mf)} | {ms(xf)} | "
                   f"{ms(bwt) if bwt else 'n/a'} | {ms(dg) if dg else 'n/a'} | {int(np.mean(sz)):,} | {np.mean(tm):.0f} |")
    ck = by[order[0]][0]["ckpts"] if order[0] in by else []
    out.append("\nHeld-out (unseen task combinations) accuracy vs number of training tasks (mean over seeds):\n")
    out.append("| method | " + " | ".join(str(c) for c in ck) + " |")
    out.append("|" + "---|" * (len(ck) + 1))
    for m in order:
        if m in curves:
            c = np.mean(np.array(curves[m]), 0)
            out.append(f"| {m} | " + " | ".join(f"{x:.3f}" for x in c) + " |")
    if "lace" in by:
        out.append("\nLACE structure recovery (fraction of outputs whose MAP group = true parents+action) and "
                   "active parameters per checkpoint (seed mean):\n")
        sr = np.mean([r["structure_recovery"] for r in by["lace"]], 0)
        ap = np.mean([r["active_params"] for r in by["lace"]], 0)
        vc = np.mean([[s["visited_cells"] for s in r["size"]] for r in by["lace"]], 0)
        out.append("| t | " + " | ".join(str(c) for c in ck) + " |")
        out.append("|" + "---|" * (len(ck) + 1))
        out.append("| structure recovery | " + " | ".join(f"{x:.2f}" for x in sr) + " |")
        out.append("| active params | " + " | ".join(f"{x:.0f}" for x in ap) + " |")
        out.append("| instantiated cells | " + " | ".join(f"{x:.0f}" for x in vc) + " |")
        if "lace_p" in by:
            rp = by["lace_p"]
            out.append("\nlace_p (order-3 + promotion with exact ledger backfill every 5 tasks), final checkpoint, seed mean: "
                       f"structure recovery {np.mean([r['structure_recovery'][-1] for r in rp]):.2f}; "
                       f"promotions {np.mean([r['size'][-1]['promotions'] for r in rp]):.1f}; "
                       f"statistics {np.mean([r['size'][-1]['lazy_ints'] for r in rp]):,.0f} ints + ledger "
                       f"{np.mean([r['size'][-1]['ledger_ints'] for r in rp]):,.0f} ints; samples re-read for backfill "
                       f"{np.mean([r['size'][-1]['backfill_samples'] for r in rp]):,.0f}; active params "
                       f"{np.mean([r['active_params'][-1] for r in rp]):,.0f}")
            k = [r["ckpts"].index(t) for t in (5, 10, 20)]
            out.append("lace_p structure recovery at t=5/10/20: " + " / ".join(
                f"{np.mean([r['structure_recovery'][i] for r in rp]):.2f}" for i in k))
        nov = [r["heldout_config_novelty"] for r in by["lace"]]
        out.append(f"\nFraction of held-out test inputs whose full joint configuration never occurs in training: {ms(nov)}")
    return "\n".join(out)


def summarize_b(d):
    by = {}
    for f in sorted(glob.glob(os.path.join(d, "*_s*.json"))):
        r = json.load(open(f))
        by.setdefault(r["method"], []).append(r)
    keys = ["phase_A0_affected", "phase_B30_affected", "phase_A50_affected", "phase_B70_affected",
            "phase_B30_unaffected", "phase_A50_unaffected"]
    out = ["| method | seeds | " + " | ".join(k.replace("phase_", "").replace("_affected", " aff").replace("_unaffected", " unaff")
                                         for k in keys) + " | first 50 after B@30 | first 50 after A@50 | first 50 after B@70 | contexts per output |",
           "|" + "---|" * (len(keys) + 6)]
    for m in ["fork", "decay", "static", "mlp_replay", "mlp_seq"]:
        if m not in by:
            continue
        rs = by[m]
        cells = [ms([r[k] for r in rs]) for k in keys]
        sw = [ms([r["switch_first50_affected"][k] for r in rs]) for k in ("B@30", "A@50", "B@70")]
        ctx = "; ".join(str(r.get("n_contexts", "-")) for r in rs)
        out.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + " | " + " | ".join(sw) + f" | {ctx} |")
    return "\n".join(out)


if __name__ == "__main__":
    parts = []
    for sub, fn, title in (("a", summarize_a, "Experiment A: compositional stream, mechanisms of order 3 (in the dictionary)"),
                           ("a2", summarize_a, "Experiment A2: mechanisms of order 4 (NOT in the order-3 dictionary)"),
                           ("b", summarize_b, "Experiment B: changing mechanisms and recurrence (prequential accuracy)")):
        d = os.path.join(HERE, "results", sub)
        if glob.glob(os.path.join(d, "*.json")):
            parts.append(f"## {title}\n\n" + fn(d))
    # growth vs number of mechanisms (d) and number of tasks
    rows = []
    for d, path in ((6, "growth/d6"), (10, "a"), (14, "growth/d14")):
        fs = sorted(glob.glob(os.path.join(HERE, "results", path, "lace_s*.json")))
        if not fs:
            continue
        rs = [json.load(open(f)) for f in fs]
        ck = rs[0]["ckpts"]
        pick = [ck.index(t) for t in (10, 50, 100) if t in ck]
        ap = np.mean([[r["active_params"][i] for i in pick] for r in rs], 0)
        vc = np.mean([[r["size"][i]["visited_cells"] for i in pick] for r in rs], 0)
        li = np.mean([[r["size"][i]["lazy_ints"] for i in pick] for r in rs], 0)
        dense = rs[0]["size"][-1]["dense_ints"]
        held = np.mean([r["heldout"][-1] for r in rs])
        rows.append(f"| {d} | {len(rs)} | " + " / ".join(f"{x:.0f}" for x in ap) + " | " +
                    " / ".join(f"{x:.0f}" for x in vc) + " | " + " / ".join(f"{x:,.0f}" for x in li) +
                    f" | {dense:,} | {held:.3f} |")
    if rows:
        parts.append("## Growth: LACE state vs number of mechanisms (d) and tasks (t = 10 / 50 / 100)\n\n"
                     "| d (= #mechanisms) | seeds | active params | instantiated cells | stored counts (lazy) | "
                     "dense pre-allocated counts | held-out acc @100 |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    cf = sorted(glob.glob(os.path.join(HERE, "results", "c", "c_s*.json")))
    if cf:
        rs = [json.load(open(f)) for f in cf]
        lines = ["| learner | mean recall | first 10 tasks | last 10 tasks | order-invariant |", "|---|---|---|---|---|"]
        for m in ("hashmem", "mlp_seq", "mlp_replay"):
            a = np.array([r[m] for r in rs])
            inv = str(all(r["hashmem_order_invariant"] for r in rs)) if m == "hashmem" else "-"
            lines.append(f"| {m} | {ms(a.mean(1))} | {ms(a[:, :10].mean(1))} | {ms(a[:, -10:].mean(1))} | {inv} |")
        parts.append(f"## Experiment C: {rs[0]['facts']} incompressible random facts, equal budget of "
                     f"{rs[0]['budget_numbers']:,} stored numbers (MLP hidden={rs[0]['mlp_hidden']}; replay buffer of "
                     "1000 facts is extra)\n\n" + "\n".join(lines))
    txt = "\n\n".join(parts)
    with open(os.path.join(HERE, "results", "SUMMARY.md"), "w") as f:
        f.write(txt + "\n")
    print(txt)
