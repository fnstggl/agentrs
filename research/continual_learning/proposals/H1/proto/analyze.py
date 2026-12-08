"""Aggregate H1 results into markdown tables (mean and 95% t-CI over seeds) -> results/SUMMARY.md."""
from __future__ import annotations

import collections
import json
import os

import common  # noqa: F401
import numpy as np
from scipy import stats

from common import RESULTS
from clr.metrics import mean_ci

OUT = []


def P(s=""):
    OUT.append(s)


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def fmt(vals, d=3, sci=False):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "n/a"
    m, lo, hi = mean_ci(vals)
    if sci:
        return f"{m:.2e} [{lo:.1e}, {hi:.1e}]"
    return f"{m:.{d}f} ± {(hi - lo) / 2:.{d}f}"


def e0():
    R = load("E0_exactness.json")
    if not R:
        return
    P("### E0 exactness (max over seeds; compositional T=12 + random facts)")
    P("| learner | max abs diff vs joint ridge (QR) | max rel diff | max abs diff reversed order + 1 batch/task |")
    P("|---|---|---|---|")
    by = collections.defaultdict(list)
    for r in R:
        by[r["learner"]].append(r)
    for k, rs in by.items():
        P(f"| {k} | {max(r['max_abs_diff_vs_joint'] for r in rs):.1e} | {max(r['rel_diff_vs_joint'] for r in rs):.1e} | "
          f"{max(r['max_abs_diff_order'] for r in rs):.1e} |")
    P()


def eps_capacity_bb(b, frac=0.01):
    """rho such that the fraction of facts in overflowing blocks (Poisson loads, mean rho b) equals frac."""
    def f(rho):
        lamb = rho * b
        k = np.arange(b + 1, int(lamb + 20 * np.sqrt(lamb) + 50))
        return float((k * stats.poisson.pmf(k, lamb)).sum() / lamb)
    lo, hi = 0.3, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < frac else (lo, mid)
    return lo


def e2():
    files = [f for f in sorted(os.listdir(RESULTS)) if f.startswith("E2_capacity_")]
    if not files:
        return
    P("### E2 capacity and saturation on random facts (3 seeds, mean ± 95% CI half-width)")
    P("e = squared retrieval error / Var(y) over all stored facts. Prediction columns: dense least squares (1-D/N)_+ ; "
      "routed balls-in-bins; per-fact P(e<=1e-2) = P(|g| <= sqrt(0.01 N/(N-D))).")
    P()
    for fn in files:
        R = load(fn)
        by = collections.defaultdict(list)
        for r in R:
            by[r["config"]].append(r)
        P(f"**{fn}**")
        P()
        P("| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | "
          "frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |")
        P("|---|---|---|---|---|---|---|---|")
        for c, rs in by.items():
            curve = lambda k, key: [r["curve"][k][key] for r in rs]
            rhos = [p["rho"] for p in rs[0]["curve"]]
            cap = 0.0
            for k, rho in enumerate(rhos):
                if min(r["curve"][k]["frac_le"]["0.01"] for r in rs) >= 0.99:
                    cap = rho
                else:
                    break
            k10, k11, k20, k05 = rhos.index(1.0), rhos.index(1.1), rhos.index(2.0), rhos.index(0.5)
            pt = rs[0]["curve"][k11]
            D = rs[0]["D"]
            pf = 2 * stats.norm.cdf(np.sqrt(0.01 * pt["N"] / max(pt["N"] - D, 1))) - 1
            pb = f" / bb {pt['pred_balls_bins']:.3f}" if "pred_balls_bins" in pt else ""
            P(f"| {c} | {len(rs)} | {cap:.2f} D | {fmt(curve(k10, 'mean_err'), 4)} | {fmt(curve(k11, 'mean_err'), 4)} "
              f"({pt['pred_dense_ls']:.3f}{pb}) | {fmt([r['curve'][k11]['frac_le']['0.01'] for r in rs], 3)} ({pf:.3f}) | "
              f"{fmt(curve(k20, 'mean_err'), 4)} ({rs[0]['curve'][k20]['pred_dense_ls']:.3f}) | "
              f"{max(curve(k05, 'max_err')):.1e} |")
        P()
    P("Balls-in-bins eps-capacity prediction (99% of facts in non-overflowing blocks): " +
      ", ".join(f"b={b}: {eps_capacity_bb(b):.3f} D" for b in (64, 256)))
    P()


def e3():
    R = load("E3_interference.json")
    if not R:
        return
    P("### E3 interference of one new fact (dense relu D=1024, d=64; per seed the median over 8 new facts; "
      "reported: median (min-max) over 3 seeds)")
    P("| lam | N/D | rms Delta on stored facts | max |Delta| | novelty ||z_perp||^2/||z||^2 | rms Delta / (lam e_n/||z_perp||^2) (T4) | "
      "max SM-identity error | Spearman(|Delta|, |cos|) |")
    P("|---|---|---|---|---|---|---|---|")
    by = collections.defaultdict(list)
    for r in R["dense"]:
        by[r["lam"]].append(r)
    def rng(v):
        v = sorted(v)
        return f"{np.median(v):.1e} ({v[0]:.1e}-{v[-1]:.1e})"
    for lam, rs in sorted(by.items()):
        for k in range(len(rs[0]["curve"])):
            pts = [r["curve"][k] for r in rs]
            sat = pts[0]["novelty"] < 1e-20
            ratio = "saturated (novelty 0)" if sat else rng([p["rms_delta"] / p["pred_null_space_scale"] for p in pts])
            P(f"| {lam:g} | {pts[0]['rho']} | {rng([p['rms_delta'] for p in pts])} | "
              f"{rng([p['max_delta'] for p in pts])} | {rng([p['novelty'] for p in pts])} | "
              f"{ratio} | {max(p['sm_identity_err'] for p in pts):.1e} | "
              f"{fmt([p['spearman_absdelta_abscos'] for p in pts], 2)} |")
    rt = [x for r in R["routed"] for x in r["res"]]
    P()
    P(f"Routed (D=1024, B=16, b=64, N=0.75D): fraction of stored facts in other blocks {np.mean([x['frac_other_block'] for x in rt]):.3f}; "
      f"bit-identical in ALL {len(rt)} trials: {all(x['other_block_bit_identical'] for x in rt)}; "
      f"same-block rms Delta {np.mean([x['same_block_rms_delta'] for x in rt]):.2e}.")
    wt = [x for r in R["wta"] for x in r["res"]]
    P(f"WTA k=16 of D=1024 (exact sparse LU, N=0.5D, lam=1e-3): stored facts with support disjoint from the new key "
      f"{np.mean([x['frac_disjoint'] for x in wt]):.3f}; of those, exactly unchanged {np.mean([x['disjoint_frac_exact_zero'] for x in wt]):.3f}; "
      f"rms Delta disjoint {np.mean([x['disjoint_rms_delta'] for x in wt]):.2e} vs overlapping {np.mean([x['overlap_rms_delta'] for x in wt]):.2e}; "
      f"Spearman(|Delta|, overlap) {np.mean([x['spearman_delta_overlap'] for x in wt]):.2f}.")
    P()


def e4():
    for stream in ("comp", "cigauss", "digits"):
        rows = []
        for g in ("hybrid", "kernel", "tpr", "routed", "sketch", "mlp"):
            R = load(f"E4_{stream}_{g}.json")
            if R:
                rows += R
        if not rows:
            continue
        by = collections.defaultdict(list)
        for r in rows:
            by[r["config"]].append(r)
        tune = load(f"E4_tune_{stream}.json")
        hp = "n/a"
        if tune:
            b = tune["best"]
            hp = (f"rff scale {b['hybrid']['scale']}, lam {b['hybrid']['lam']}"
                  + (f"; relu lam {b['relu']['lam']}" if "relu" in b else "")
                  + f"; MLP lr {b['mlp']['lr']}, {b['mlp']['iters']} Adam steps/task")
        P(f"### E4/E5 stream `{stream}` (seeds {sorted({r['seed'] for r in rows})}; tuned on seed 99: {hp})")
        P("Score = R^2 (comp) or accuracy (cigauss, digits); `held-out` = 20 never-trained combinations (comp only); "
          "`learning acc` = score right after a task's own training (n/a for D >= 16k: checkpoint evaluation only); "
          "`forgetting max` = max over tasks of (best earlier score - final score).")
        P("| config | n | final mean score (trained tasks) | final min | held-out (unseen combos) | learning acc | "
          "forgetting max | persistent bytes | stored samples | wall s |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for c, rs in by.items():
            res = rs[0]["resources"]
            P(f"| {c} | {len(rs)} | {fmt([r['acc_final'] for r in rs])} | {fmt([r['acc_final_min'] for r in rs])} | "
              f"{fmt([r['heldout_final'] for r in rs])} | {fmt([r['learning_acc'] for r in rs])} | "
              f"{fmt([r['forgetting_max'] for r in rs])} | {res.get('persistent_bytes')} | {res.get('stored_samples')} | "
              f"{np.mean([r['wall_s'] for r in rs]):.0f} |")
        P()


def routed_lam():
    R = load("E4_routed_lam_sweep.json")
    if not R:
        return
    P("### E4 post-hoc fairness check: lam sweep for routed blocks (tuning seed 99, b = 256)")
    P("| stream | B | " + " | ".join(f"lam={r['lam']:g}" for r in R if r['stream'] == R[0]['stream'] and r['B'] == R[0]['B']) + " |")
    P("|---|---|" + "---|" * len([r for r in R if r['stream'] == R[0]['stream'] and r['B'] == R[0]['B']]))
    by = collections.defaultdict(list)
    for r in R:
        by[(r["stream"], r["B"])].append(r)
    for (st, B), rs in by.items():
        P(f"| {st} | {B} | " + " | ".join(f"{r['acc']:.3f}" + (f" / {r['held']:.3f}" if r['held'] == r['held'] else "") for r in rs) + " |")
    P("(comp: final trained R^2 / held-out R^2; cigauss: accuracy)")
    P()


def e6():
    R = load("E6_persistence.json")
    if not R:
        return
    P(f"### E6 persistence (fresh process; numpy {R['numpy']}, threads {R['threads']})")
    P("| learner | state file bytes | reload bit-identical | resume (5 more tasks) bit-identical | batch vs single-row bit-identical | max |batch - single| |")
    P("|---|---|---|---|---|---|")
    for r in R["results"]:
        P(f"| {r['learner']} | {r['state_file_bytes']} | {r['reload_bit_identical']} | {r['resume_bit_identical']} | "
          f"{r['batch_composition_bit_identical']} | {r['max_abs_batch_diff']:.1e} |")
    P()


def e1():
    R = load("E1_storage_measured.json")
    if R:
        P("### E1 measured storage/time (2 BLAS threads, shared CPUs; 1,024-sample updates, m = 10 outputs)")
        P("| structure | D | persistent GB | update s / 1024 samples | solve+predict s | peak RSS GB (cumulative max of the measuring process) | active FLOPs/query |")
        P("|---|---|---|---|---|---|---|")
        for r in R:
            if "status" in r:
                P(f"| {r['structure']} | {r['D']} | 34.4 (S alone) | {r['status']} | | | |")
                continue
            P(f"| {r['structure']} | {r['D']} | {r['persistent_GB']:.3f} | {r['update_s_per_1024']:.2f} | "
              f"{r['solve_plus_predict_s']:.2f} | {r['peak_rss_GB_process']:.2f} | {r['active_flops_per_query']} |")
        P()
    R = load("E8_wta_nnz.json")
    if R:
        P("### E8 nnz(S) growth for k-of-D WTA features (d = 64 Gaussian inputs)")
        P("| D | k | N | nnz/D^2 | uniform-pair prediction 1-exp(-N k^2/D^2) | sparse GB | dense GB |")
        P("|---|---|---|---|---|---|---|")
        for r in R:
            P(f"| {r['D']} | {r['k']} | {r['N']} | {r['frac_of_dense']:.4f} | {r['uniform_pred_frac']:.4f} | "
              f"{r['sparse_bytes_GB']:.3f} | {r['dense_bytes_GB']:.2f} |")
        P()
    R = load("E1_rff_to_kernel.json")
    if R:
        P("### T8 check: RFF exact ridge (dual) vs Gaussian-kernel ridge (D = inf), N = 300, d = 16, 3 seeds")
        P("| lam | D | max rel. prediction gap | max abs Gram error |")
        P("|---|---|---|---|")
        by = collections.defaultdict(list)
        for r in R:
            by[(r["lam"], r["D"])].append(r)
        for (lam, D), rs in sorted(by.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
            P(f"| {lam:g} | {D} | {fmt([r['pred_rel_diff'] for r in rs], 4)} | {fmt([r['gram_max_abs_err'] for r in rs], 4)} |")
        P()
    R = load("E1_span_dim.json")
    if R:
        P("### E1-span: K = dim span{z z^T} (exact-state size, T2) at D = 24")
        P("| features | K measured | D(D+1)/2 | B b(b+1)/2 |")
        P("|---|---|---|---|")
        for r in R:
            P(f"| {r['features']} | {r['dim_span_zzT']} | {r['D(D+1)/2']} | {r['B*b(b+1)/2']} |")
        P()


def e9():
    R = load("E9_protect.json")
    if not R:
        return
    P("### E9 structural retention (routed D = 65,536, 3 seeds)")
    for r in R["A"]:
        P(f"- A: {r['n_protected_facts']} protected facts in {r['n_protected_blocks']} blocks, {r['n_stream']} new facts "
          f"streamed ({r['rejected_samples']} rejected), {r['bit_checks']} bit-comparisons, mismatches {r['bit_mismatches']}, "
          f"checksum mismatches {r['checksum_mismatches']}, single-query bit-identical {r['single_query_bit_identical_after']}, "
          f"batch-vs-single identical {r['batch_vs_single_bit_identical']}, rule-of-three bound {r['rule_of_three_95pct_upper_per_check']:.1e}")
    for r in R["B"]:
        P(f"- B: {r['frac_old_facts_in_untouched_cells']:.3f} of old facts in untouched cells, all bit-identical "
          f"{r['untouched_all_bit_identical']}; touched cells: {r['touched_frac_changed']:.3f} changed, rms change "
          f"{r['touched_rms_change']:.2e}, rms retrieval error of old facts in touched cells {r['touched_rms_err_before']:.2e} -> {r['touched_rms_err_after']:.2e}")
    P()


def main():
    for f in (e0, e1, e2, e3, e4, paired, routed_lam, e6, e9):
        try:
            f()
        except Exception as ex:  # keep going; report
            P(f"(analysis of {f.__name__} failed: {ex!r})")
    with open(os.path.join(RESULTS, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(OUT) + "\n")
    print("\n".join(OUT))


def paired():
    """Paired (same stream seed) differences on the compositional stream, held-out and final scores."""
    rows = []
    for g in ("hybrid", "kernel", "tpr", "routed", "sketch", "mlp"):
        R = load(f"E4_comp_{g}.json")
        if R:
            rows += R
    if not rows:
        return
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["config"]][r["seed"]] = r
    pairs = [("rff-D65536", "rff-D4096"), ("rff-D16384", "rff-D4096"), ("rbf-Dinf", "rff-D65536"),
             ("tpr-dx512-lam0.01", "rbf-Dinf"), ("tpr-dx512-lam0.01", "rff-D4096"), ("rbf-Dinf", "mlp-replay-full"),
             ("tpr-dx512-lam0.01", "mlp-replay-full"), ("rff-D4096", "mlp-replay-full"),
             ("arrow-B64-b256-g1024", "rff-D1024"), ("routed-B64-b256", "rff-D16384")]
    P("### E4 paired differences (comp stream, same stream seeds; mean ± 95% CI half-width; n = #common seeds)")
    P("| A - B | n | held-out R^2 diff | final trained R^2 diff |")
    P("|---|---|---|---|")
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        common = sorted(set(by[a]) & set(by[b]))
        if not common:
            continue
        dh = [by[a][s]["heldout_final"] - by[b][s]["heldout_final"] for s in common]
        df = [by[a][s]["acc_final"] - by[b][s]["acc_final"] for s in common]
        P(f"| {a} - {b} | {len(common)} | {fmt(dh, 4)} | {fmt(df, 4)} |")
    P()


if __name__ == "__main__":
    main()
