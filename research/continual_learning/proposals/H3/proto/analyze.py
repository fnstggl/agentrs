"""Aggregate H3 results into markdown tables (mean and 95% t-interval over seeds). Writes ../results/tables.md"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from clr.core import RunResult  # noqa: E402
from clr.metrics import diag_scores, mean_ci, pre_scores, summarize  # noqa: E402

RES = os.path.join(HERE, "..", "results")


def fmt(vals, digits=3, sci=False):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "n/a"
    m, lo, hi = mean_ci(vals)
    if sci:
        return f"{m:.1e} (max {max(vals):.1e})"
    if len(vals) < 2:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {(hi - lo) / 2:.{digits}f}"


def rr(d: dict) -> RunResult:
    r = d["result"]
    return RunResult(r["learner"], r["stream"], r["setting"], np.array(r["R"], float), r["eval_rows"], r["curves"],
                     r["resources"], r["wall_s"], r["meta"])


# ---------------------------------------------------------------------------------------------------------------------
def exact_tables(lines: list[str]) -> None:
    p = os.path.join(RES, "exact.json")
    if not os.path.exists(p):
        lines.append("exact.json missing\n")
        return
    E = json.load(open(p))
    lines.append("## E1 optimiser x projection (max relative deviation on all protected samples; 3 seeds)\n")
    lines.append("| optimiser | none | grad (raw-gradient projection) | disp (committed displacement) | both | plasticity loss ratio (disp) |")
    lines.append("|---|---|---|---|---|---|")
    g = defaultdict(list)
    pl = defaultdict(list)
    for r in E["part1"]:
        if r.get("note") == "float32":
            continue
        g[(r["opt"], r["proj"])].append(r["max_rel_dev_all_protected"])
        if r["proj"] == "disp":
            pl[r["opt"]].append(r["plasticity_loss_ratio"])
    for o in ("sgd", "momentum", "adam", "adamw"):
        lines.append(f"| {o} | " + " | ".join(f"{max(g[(o, pj)]):.1e}" for pj in ("none", "grad", "disp", "both")) +
                     f" | {np.mean(pl[o]):.3f} |")
    f32 = [r for r in E["part1"] if r.get("note") == "float32"]
    if f32:
        lines.append(f"\nfloat32 (adam, disp): max rel dev {max(r['max_rel_dev_all_protected'] for r in f32):.1e}\n")
    lines.append("\n## E1b first-order OGD vs exact layer-wise projection (max rel dev on 20 probes after 200 SGD steps)\n")
    lines.append("| lr | OGD | layer-wise | OGD final new-task loss | layer-wise final new-task loss |")
    lines.append("|---|---|---|---|---|")
    for lr in (1e-3, 1e-2, 1e-1):
        a = [r for r in E["part1b"] if r["lr"] == lr and r["method"] == "ogd"]
        b = [r for r in E["part1b"] if r["lr"] == lr and r["method"] == "layerwise"]
        lines.append(f"| {lr:g} | {np.mean([r['max_rel_dev'] for r in a]):.1e} | {max(r['max_rel_dev'] for r in b):.1e} | "
                     f"{np.mean([r['final_new_loss'] for r in a]):.3f} | {np.mean([r['final_new_loss'] for r in b]):.3f} |")
    lines.append("\n## E2 component breakers (Adam, committed-displacement projection on every linear map; max rel dev)\n")
    lines.append("| case | max rel dev (3 seeds, max) | in mixed batch | new-data loss first10 -> last10 |")
    lines.append("|---|---|---|---|")
    cases = []
    for r in E["part2"]:
        if r["case"] not in cases:
            cases.append(r["case"])
    for c in cases:
        rs = [r for r in E["part2"] if r["case"] == c]
        mixed = [r.get("max_rel_dev_in_mixed_batch") for r in rs if r.get("max_rel_dev_in_mixed_batch") is not None]
        lines.append(f"| {c} | {max(r['max_rel_dev'] for r in rs):.1e} | {('%.1e' % max(mixed)) if mixed else ''} | "
                     f"{np.mean([r['loss_first10'] for r in rs]):.2f} -> {np.mean([r['loss_last10'] for r in rs]):.3f} |")
    lines.append("\n## E1c floating point over 2000 committed Adam steps (projection of grad and displacement)\n")
    lines.append("| mode | dtype | max rel dev @1 | @2000 | bitwise-equal probe rows @2000 | new-data loss first -> final |")
    lines.append("|---|---|---|---|---|---|")
    for mode in ("exact", "slot"):
        for dt in ("torch.float64", "torch.float32"):
            rs = [r for r in E["part3"] if r["mode"] == mode and r["dtype"] == dt]
            if not rs:
                continue
            lines.append(f"| {mode} | {dt.split('.')[-1]} | {max(r['curve'][0]['max_rel_dev'] for r in rs):.1e} | "
                         f"{max(r['curve'][-1]['max_rel_dev'] for r in rs):.1e} | "
                         f"{np.mean([r['curve'][-1]['bitwise_row_frac'] for r in rs]):.3f} | "
                         f"{np.mean([r['loss_first'] for r in rs]):.3f} -> {np.mean([r['loss_final'] for r in rs]):.3f} |")
    lines.append("\nRestart persistence: " + ", ".join(f"seed {r['seed']}: bitwise={r['bitwise_equal_after_restart']}"
                                                     for r in E["part4"]) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
def superpos_tables(lines: list[str]) -> None:
    p = os.path.join(RES, "superpos.json")
    if not os.path.exists(p):
        lines.append("superpos.json missing\n")
        return
    E = json.load(open(p))
    lines.append("## E4a interference law (random incoherent models): E[eps^2]/sigma^2 and tails\n")
    lines.append("| D | K | E eps^2 / sigma^2 (Thm B1 = 1) | P(|z|>=2) emp / Hoeffding | P(|z|>=3) emp / bound | rel. interference rms | incoherent prediction |")
    lines.append("|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in E["a"]:
        by[(r["D"], r["K"])].append(r)
    for (D, K), rs in sorted(by.items()):
        lines.append(f"| {D} | {K} | {fmt([r['E_eps2_over_sigma2'] for r in rs], 3)} | "
                     f"{np.mean([r['tail_emp']['2'] for r in rs]):.3f} / {rs[0]['tail_hoeffding']['2']:.3f} | "
                     f"{np.mean([r['tail_emp']['3'] for r in rs]):.4f} / {rs[0]['tail_hoeffding']['3']:.4f} | "
                     f"{np.mean([r['rel_interference_rms'] for r in rs]):.2f} | {rs[0]['pred_rel_rms_incoherent']:.2f} |")
    lines.append("\n## E4b classification flips vs exact Hoeffding union bound (D=2048, C=10, 20k queries/seed)\n")
    lines.append("| coherent | K | flip rate | mean per-query bound | acc clean | acc superposed | acc exact partition (D/K coords) |")
    lines.append("|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in E["b"]:
        by[(r["coherent"], r["K"])].append(r)
    for (coh, K), rs in sorted(by.items(), key=lambda t: (not t[0][0], t[0][1])):
        acc = (f"{np.mean([r['acc_clean'] for r in rs]):.4f} | {np.mean([r['acc_superpos'] for r in rs]):.4f} | "
               f"{np.mean([r['acc_partition'] for r in rs]):.4f}") if coh else "| |"
        lines.append(f"| {coh} | {K} | {np.mean([r['flip_rate'] for r in rs]):.2e} | "
                     f"{np.mean([r['mean_union_bound'] for r in rs]):.2e} | {acc} |")
    lines.append("\n## E4b' 12-nines capacity implied by Thm B1 (delocalised queries; ratio = v/gamma^2, 4 for prototypes)\n")
    lines.append("| D | ratio | K_max at delta=1e-12 | K_max at 1e-3 |")
    lines.append("|---|---|---|---|")
    for r in E["capacity_12_nines"]:
        lines.append(f"| {r['D']} | {r['ratio_v_over_gamma2']:g} | {r['K_max_1e-12']:.1f} | {r['K_max_1e-3']:.1f} |")
    lines.append("\n## E4c conflicting regression tasks (oracle context): mean test R^2 over tasks\n")
    lines.append("| D | K | own model only | random-key superposition | B1 prediction | keyed joint ridge | disjoint masks (exact) | shared, no context |")
    lines.append("|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in E["c"]:
        by[(r["D"], r["K"])].append(r)
    for (D, K), rs in sorted(by.items()):
        lines.append(f"| {D} | {K} | " + " | ".join(fmt([r[k] for r in rs], 3) for k in
                                                     ("own_only", "superpos", "superpos_pred", "keyed_joint", "masks",
                                                      "shared")) + " |")
    lines.append("\n## E4d orthogonal keys vs disjoint masks (D=1024, K=64)\n")
    d = E["d"][0]
    lines.append(f"Hadamard (mutually orthogonal +-1) keys: rms interference {d['hadamard_orthogonal_pm1']['rms_eps']:.2f} "
                 f"vs signal {d['hadamard_orthogonal_pm1']['rms_signal']:.2f}; random keys {d['random_pm1']['rms_eps']:.2f}; "
                 f"disjoint masks bitwise exact: {all(x['disjoint_masks']['bitwise_equal'] for x in E['d'])} "
                 f"(capacity K <= D/s = {d['disjoint_masks']['capacity_K_max']})\n")


# ---------------------------------------------------------------------------------------------------------------------
def stream_tables(lines: list[str]) -> dict:
    files = sorted(glob.glob(os.path.join(RES, "streams", "*.json")))
    runs = defaultdict(dict)
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        runs[(d["stream"], d["learner"])][d["seed"]] = d
    streams = sorted({s for s, _ in runs})
    order = ["ft", "fresh", "replay", "analytic", "nsp-exact", "nsp-probe", "nsp-probe-m2", "nsp-gpm", "nsp-slot",
             "psp-oracle", "psp-ridge", "kns-ridge", "kns-ridge-m2", "evo-repair"]
    agg = {}
    for s in streams:
        lines.append(f"\n## Stream {s} (mean ± 95% CI half-width over seeds; T >= 100 tasks)\n")
        lines.append("| learner | n | ACC final | min task final | just-trained (diag) | forgetting mean | forgetting max | "
                     "plasticity vs fresh | late plasticity vs fresh | zero-shot FWT vs fresh | probe max rel dev | probe bitwise | "
                     "routing acc | params / active | persistent MB |")
        lines.append("|" + "---|" * 15)
        for l in order:
            if (s, l) not in runs:
                continue
            seeds = runs[(s, l)]
            M = defaultdict(list)
            for sd, d in seeds.items():
                fr = runs.get((s, "fresh"), {}).get(sd)
                sm = summarize(rr(d), fresh=rr(fr) if fr else None)
                for k in ("acc_final", "acc_final_min", "learning_acc", "forgetting_mean", "forgetting_max",
                          "adaptation_ratio_vs_fresh", "plasticity_late_vs_fresh", "fwt_vs_fresh_zero_shot"):
                    M[k].append(sm.get(k))
                a = d.get("audit", {})
                M["probe_dev"].append(a.get("audit_max_rel"))
                M["probe_bit"].append(a.get("audit_bitwise_frac"))
                M["routing"].append(d.get("routing_acc"))
                M["held"].append(float(np.mean(d["heldout_scores"])) if d.get("heldout_scores") else None)
                res = d["result"]["resources"][-1]
                M["params"].append(res.get("n_params_total"))
                M["active"].append(res.get("n_params_active"))
                M["mb"].append(res.get("persistent_bytes", 0) / 1e6)
                if d.get("log") and d["log"][-1].get("nullity") is not None:
                    M["nullity_final"].append(d["log"][-1]["nullity"])
                    sat = [i for i, x in enumerate(d["log"]) if x.get("nullity") and x["nullity"][-1] == 0]
                    M["sat_task"].append(sat[0] if sat else None)
            agg[(s, l)] = M
            lines.append(f"| {l} | {len(seeds)} | {fmt(M['acc_final'])} | {fmt(M['acc_final_min'])} | {fmt(M['learning_acc'])} | "
                         f"{fmt(M['forgetting_mean'])} | {fmt(M['forgetting_max'])} | {fmt(M['adaptation_ratio_vs_fresh'])} | "
                         f"{fmt(M['plasticity_late_vs_fresh'])} | {fmt(M['fwt_vs_fresh_zero_shot'])} | "
                         f"{fmt(M['probe_dev'], sci=True) if any(v is not None for v in M['probe_dev']) else 'n/a'} | "
                         f"{fmt(M['probe_bit'])} | {fmt(M['routing'])} | "
                         f"{int(np.mean([p for p in M['params'] if p])) if any(M['params']) else 'n/a'} / "
                         f"{int(np.mean([p for p in M['active'] if p])) if any(M['active']) else 'n/a'} | {fmt(M['mb'], 2)} |")
        if any(agg.get((s, l), {}).get("held") and any(v is not None for v in agg[(s, l)]["held"]) for l in order):
            lines.append("\nHeld-out (never trained) compositional tasks, final R^2: " + "; ".join(
                f"{l} {fmt(agg[(s, l)]['held'])}" for l in order if (s, l) in agg and any(
                    v is not None for v in agg[(s, l)]["held"])))
        nl = [(l, agg[(s, l)]) for l in order if (s, l) in agg and agg[(s, l)].get("nullity_final")]
        if nl:
            lines.append("\nFinal per-layer nullity (input layer, hidden..., head input) and first task index with zero "
                         "head-input nullity: " + "; ".join(
                             f"{l} {np.mean(np.array(M['nullity_final']), 0).astype(int).tolist()} sat@"
                             f"{[x for x in M['sat_task']]}" for l, M in nl))
    return agg


def capacity_tables(lines: list[str]) -> None:
    files = sorted(glob.glob(os.path.join(RES, "capacity", "*.json")))
    if not files:
        return
    by = defaultdict(list)
    for f in files:
        d = json.load(open(f))
        by[d["config"]].append(d)
    lines.append("\n## E6 capacity of exact protection: random facts (100 tasks x 10 facts), per-task just-trained R^2\n")
    lines.append("| config | params | predicted freeze (facts) | facts learned (10 x #tasks with diag R^2 >= 0.9) | first task where 5-task moving avg of diag < 0.5 | diag tasks 0-9 | diag 40-49 | diag 90-99 | final mean R^2 (all 1000 facts) | probe max rel dev |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    pred = {"dense-w128-d1": 129, "dense-w128-d2": 129, "dense-w128-d4": 129, "dense-w512-d1": 513,
            "dense-w512-d2": 513, "routed-16x64-d1": 16 * 65, "routed-16x64-d2": 16 * 65, "ft-w128-d2": None,
            "analytic-D128": 128, "analytic-D512": 512, "analytic-D1040": 1040}
    for c in pred:
        rs = by.get(c)
        if not rs:
            continue
        dg = [np.array([x[-1] for x in d["result"]["curves"]]) for d in rs]
        first = []
        for x in dg:
            ma = np.convolve(x, np.ones(5) / 5, mode="valid")
            idx = np.nonzero(ma < 0.5)[0]
            first.append(int(idx[0]) if len(idx) else None)
        learned = [int(10 * (x >= 0.9).sum()) for x in dg]
        fin = [float(np.mean(np.array(d["result"]["R"])[-1])) for d in rs]
        dev = [d.get("audit", {}).get("audit_max_rel") for d in rs]
        lines.append(f"| {c} | {rs[0]['n_params']} | {pred[c] if pred[c] else '-'} | {learned} | {first} | "
                     f"{fmt([x[:10].mean() for x in dg])} | {fmt([x[40:50].mean() for x in dg])} | "
                     f"{fmt([x[90:].mean() for x in dg])} | {fmt(fin)} | "
                     f"{('%.1e' % max(v for v in dev if v is not None)) if any(v is not None for v in dev) else 'n/a'} |")


def saturation_tables(lines: list[str]) -> None:
    """Per stream x protected learner: protected rank per site and residual ('available plasticity') energy fraction of
    the just-finished task's protected inputs at the head input, at tasks 1/10/25/50/100; plus just-trained score
    (mean of a 5-task window) and off-probe test residual of old tasks at the end."""
    files = sorted(glob.glob(os.path.join(RES, "streams", "*.json")))
    by = defaultdict(list)
    for f in files:
        d = json.load(open(f))
        if d.get("log") and d["log"][0].get("rank") is not None:
            by[(d["stream"], d["learner"])].append(d)
    if not by:
        return
    lines.append("\n## Saturation: protected rank per site [input, hidden1, head-input] / residual energy fraction of the "
                 "task's protected inputs at the head input before protection / just-trained score (5-task window); seed 0\n")
    lines.append("| stream | learner | task 1 | task 10 | task 25 | task 50 | task 100 | old-task test residual at head input (end) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for (s, l), ds in sorted(by.items()):
        d = sorted(ds, key=lambda x: x["seed"])[0]
        lg = d["log"]
        dg = np.array([c[-1] for c in d["result"]["curves"]])
        cells = []
        for t in (1, 10, 25, 50, 100):
            i = min(t, len(lg)) - 1
            rf = lg[i].get("resid_frac_before")
            cells.append(f"{lg[i]['rank']} / {rf[-1]:.2f} / {dg[max(0, i - 2):i + 3].mean():.2f}" if rf else str(lg[i]["rank"]))
        tr = d.get("test_resid_frac_every10")
        trs = f"{np.mean([x[-1] for x in tr]):.3f}" if tr else "n/a"
        lines.append(f"| {s} | {l} | " + " | ".join(cells) + f" | {trs} |")


def main():
    lines = ["# H3 result tables (generated by proto/analyze.py)\n"]
    exact_tables(lines)
    superpos_tables(lines)
    stream_tables(lines)
    saturation_tables(lines)
    capacity_tables(lines)
    out = "\n".join(lines) + "\n"
    with open(os.path.join(RES, "tables.md"), "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
