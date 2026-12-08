"""Apply the data-driven editorial edits to the assembled H1 PROPOSAL (each old string must occur exactly once)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

E = [
    # 0: editor's provenance note after the preamble
    ("hypothesis test with its evidence tag, to be rerun independently.\n\n## 0. Verdict (short)",
     "hypothesis test with its evidence tag, to be rerun independently.\n\n"
     "Final assembly (session 2, H1-FIN, editor only): the section drafts of 12:22-13:10 were folded in, the result tables\n"
     "below are `results/SUMMARY.md` regenerated from the raw JSON after the last run (13:02), and numbers that disagreed\n"
     "with the raw data were corrected; every change is listed in `FINALIZATION.md`. No claim was added or removed.\n\n"
     "## 0. Verdict (short)"),
    # §0
    ("class-incremental Gaussian 0.51-0.77 vs 0.999 dense", "class-incremental Gaussian 0.51-0.78 vs 0.999 dense"),
    # §1 H1.e
    ("arrowhead 66.5k in 0.68 GB", "arrowhead D = 66,560 in 0.68 GB"),
    # §1 H1.f
    ("**only up to the kernel limit** (held-out R^2 0.59 -> 0.90 from D = 256 to 65k, 0.905 at D = inf); a structured "
     "tensor-product map beats every D; routing destroys generalisation; retention of exact learners is joint-optimal for "
     "every D >= 1k |",
     "**only up to the kernel limit** (comp held-out R^2 0.59 -> 0.90 from D = 256 to 65k, 0.905 at D = inf; 65k - 4k = "
     "+0.037 ± 0.004, inf - 65k = +0.004 ± 0.003); a structured tensor-product map (D ~ 4.6k) beats every D (+0.013 ± 0.001 "
     "over D = inf); routing destroys generalisation (held-out 0.56 -> -0.11 for B = 16 -> 256); retention of exact "
     "learners is joint-optimal (T1) and near-lossless for every D >= 1k (forgetting_max <= 0.03 on comp / Gaussian CI / "
     "digits vs 0.12 / 0.16 / 0.015 at D = 256), with no resolvable trend above 1k (E5 streams at ceiling; D >= 16k "
     "evaluated at checkpoints only) |"),
    # T3(c)
    ("0.73 D for b = 64 (Poisson loads), measured between 0.75 D and 0.9 D, and 0.75 D (E2 checkpoint grid).",
     "0.73 D for b = 64 (Poisson loads), measured between 0.75 D and 0.9 D (0.9 D at D = 1,024), and 0.75 D (0.5 D at\n"
     "D = 16,384, where one seed kept 98.6% of facts at 0.75 D) (E2 checkpoint grid)."),
    # T7
    ("the same input in a batch vs alone differ by up to 2e-14 for every learner, including MLPs -- so a protected query must\n"
     "use a canonical evaluation path)",
     "the same input in a batch vs alone differ in the last bits for every learner, including MLPs: up to 2.3e-14 in float64,\n"
     "8.2e-12 for the exact kernel learner, 6e-7 for the fp32 MLP -- so a protected query must use a canonical evaluation\n"
     "path)"),
    # T8
    ("relative prediction gap 0.025 (lam = 1) but 0.063", "relative prediction gap 0.026 (lam = 1) but 0.063"),
    # narrative E2 dense
    ("with lam = 1e-6 every fact is retrieved to e <= 1e-7 up to N = D for\n  D = 256, 1,024, 4,096 (max e at N = D/2 is 1e-13).",
     "with lam = 1e-6 every fact is retrieved to e <= 1e-10 up to N = 0.9 D\n"
     "  and to e <= 4e-4 at N = D for D = 256, 1,024, 4,096 (max e at N = D/2 is 1e-13)."),
    ("(D = 4,096: 0.0913 ± 0.0085 at 1.1 D vs 0.0909 predicted;", "(D = 4,096: 0.0913 ± 0.0085 at 1.1 D vs 0.0908 predicted;"),
    # narrative E2 routed
    ("between 0.75 and 0.9 D for b = 256 (predicted 0.73 D / 0.86 D), constant from D = 1,024 to D = 65,536, i.e. capacity\n"
     "  grows linearly in D",
     "between 0.75 and 0.9 D for b = 256 (predicted 0.73 D / 0.86 D), constant from D = 1,024 to D = 65,536 at grid\n"
     "  resolution except two configurations (b = 64 at D = 16,384: 0.5 D, one seed kept 98.6% at 0.75 D; b = 256 at\n"
     "  D = 1,024: 0.9 D), i.e. capacity grows linearly in D"),
    # narrative E2 approx
    ("readout over dense relu features has mean error\n  26-400 x Var(y)",
     "readout over dense relu features has mean error\n  26-344 x Var(y) at N = D"),
    # narrative E3
    ("A; <= 1e-10 elsewhere)", "A; <= 1.6e-10 elsewhere)"),
    ("(0.11 at N = D/4 -> 7e-4 at 0.99 D;", "(0.11 at N = D/4 -> 7.5e-4 at 0.99 D;"),
    # narrative E6
    ("differs by up to 2e-14 (float64) / 6e-7 (fp32 MLP).",
     "differs by up to 2.3e-14 (float64; 8.2e-12 for the exact kernel learner) / 6e-7\n(fp32 MLP)."),
    # narrative E4 routed / arrowhead
    ("global block (arrowhead, g = 1,024) recovers most of it (0.77 held-out) but stays below dense D = 1k (0.81).",
     "global block (arrowhead, g = 1,024) recovers most of it (0.75 held-out, 3 seeds) but stays below dense D = 1k\n"
     "  (0.81; paired -0.061 ± 0.027)."),
    # narrative E5
    ("Routed blocks lose 3-8 points on digits (0.92-0.96) and\n23-49 points on the Gaussian stream (0.51-0.77); the arrowhead "
     "recovers digits to 0.971 but not the Gaussian stream\n(0.73 at seed 0).",
     "Routed blocks lose 3-7 points on digits (0.92-0.96) and\n22-49 points on the Gaussian stream (0.51-0.78); the arrowhead "
     "recovers digits to 0.971 but not the Gaussian stream\n(0.74, 3 seeds)."),
    # narrative E7
    ("ell = 256 (8.7 MB) costs 0.002 / 0.020 /\n0.027; ell = 64 costs 0.019 / 0.125 and collapses",
     "ell = 256 (8.7 MB) costs 0.003 / 0.019 /\n0.027; ell = 64 costs 0.019 / 0.124 and collapses"),
    # F10
    ("same input in a batch vs alone differs by up to 2e-14 (6e-7 for fp32 MLP);",
     "same input in a batch vs alone differs by up to 2.3e-14 (8.2e-12 for the exact kernel learner, 6e-7 for fp32 MLP);"),
    # F13
    ("| measured (E1); worked around by 4,096-blocked accumulation, Cholesky and triangular solves (`blocked_cholesky_solve`, "
     "agrees with LAPACK to 2e-11) |",
     "| measured (E1; the segfault is in `logs/queue.log`, the D = 12,288 run and the 2e-11 agreement are not recorded in "
     "`results/` or `logs/`); worked around by 4,096-blocked accumulation, Cholesky and triangular solves "
     "(`blocked_cholesky_solve`, agrees with LAPACK to 2e-11) |"),
    # F14
    ("comp held-out R^2 0.56 / 0.20 / -0.16 for B = 16 / 64 / 256; Gaussian CI accuracy 0.51-0.78 vs 0.999",
     "comp held-out R^2 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256 (3 seeds); Gaussian CI accuracy 0.51-0.78 vs 0.999"),
    # P1
    ("(e.g. 0.0913 ± 0.0085 vs 0.0909 at 1.1 D)", "(e.g. 0.0913 ± 0.0085 vs 0.0908 at 1.1 D)"),
    # P2
    ("| E2 | **confirmed** (0.258-0.267 vs 0.260 at 1.1 D; 0.113 vs 0.112 at 2 D) |",
     "| E2 | **confirmed** for D = 1,024-4,096 (0.258-0.267 vs 0.260 at 1.1 D; 0.113-0.114 vs 0.112 at 2 D); D = 256 is "
     "noisier (0.32 ± 0.32 vs 0.263 at 1.1 D) |"),
    # P4
    ("| E2 | **consistent** at grid resolution (0.75 D pass / 0.9 D fail for both b), D = 1k-65k |",
     "| E2 | **consistent** at grid resolution (0.75 D pass / 0.9 D fail for both b), D = 1k-65k, in 6 of 8 configurations; "
     "exceptions: b = 64 at D = 16,384 fails at 0.75 D (one seed 98.6%), b = 256 at D = 1,024 passes 0.9 D |"),
    # P11
    ("**first half confirmed, far stronger than expected** (comp held-out 0.56 / 0.20 / -0.16 for B = 16 / 64 / 256; not a "
     "lam artefact); **second half only on digits** (0.971 vs 0.991), not on the Gaussian CI stream (0.73) |",
     "**first half confirmed, far stronger than expected** (comp held-out 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256, "
     "3 seeds; not a lam artefact); **second half on digits** (0.971 vs 0.991) **and comp** (arrowhead held-out 0.75 vs "
     "routed B = 64 0.25 and dense D = 1k 0.81), not on the Gaussian CI stream (0.74) |"),
    # §8 rec 3
    ("capacity grows linearly with D (0.73-0.86 D; 0.9 D with a global\n   block)",
     "capacity grows linearly with D (0.73-0.86 D predicted, 0.5-0.9 D on the E2 grid; 0.9 D with a global\n   block)"),
    # §9
    ("the comp-stream dense\n  runs at D = 65,536 therefore use checkpoint evaluation only (no per-task diagonal)",
     "the dense\n  runs at D >= 16,384 (all three streams) therefore use checkpoint evaluation only (no per-task diagonal)"),
    ("(E2 with d = 8 keys, if completed).", "(E2 with d = 8 keys, completed for 3 seeds; P14)."),
]
for i, (a, b) in enumerate(E):
    n = s.count(a)
    if n != 1:
        sys.exit(f"edit {i}: found {n} times: {a[:80]!r}")
    s = s.replace(a, b)
open(dst, "w").write(s)
print(f"applied {len(E)} edits")
