# H1 finalization record (H1-FIN, session 2, 2026-12-08 ~21:30-21:55 UTC)

Editor's record for the assembly of `proposals/H1/PROPOSAL.md` from the ARCH-H1 section drafts. No new science and no
new experiment: the only computations were (a) re-running the team's own `proto/analyze.py` on the existing raw JSON and
(b) a read-only recomputation of quoted numbers from the raw JSON (`finalization/verify_final_numbers.py`).
Inputs as recovered in commit `2399e4f61` (PROPOSAL.md 12:33, drafts 12:22-13:10 / 10:42-11:56, SUMMARY.md 13:00,
last result `results/E4_comp_routed.json` 13:02, `logs/queue.log` ends `QUEUE_DONE`). Compute: 1 thread; CPU 44 for the
analyze.py rerun, CPU 51 for everything after the coordinator's lane change (~21:40 UTC).

## 1. Draft -> PROPOSAL.md section mapping

Line numbers refer to the 12:33 `PROPOSAL.md` (git `2399e4f61`). "identical" = byte-identical to that section (`diff`).

| draft (mtime) | supersedes (12:33 PROPOSAL.md) | what the draft changed vs PROPOSAL.md | in the final PROPOSAL.md |
|---|---|---|---|
| `header_draft.md` (13:00) | title, preamble, §0 Verdict (l. 1-41) | §0 routed held-out "0.56 -> -0.16" -> "-0.11" (3 seeds); Practicality bullet rewritten with E1 measured numbers (4k: 0.13 GB, 1.3 s; 16k: 2.1 GB, 29 s, blocked Cholesky; routed 0.14 / 0.56 GB, 0.12 / 0.29 s; arrowhead 66,560 in 0.68 GB) | folded in; + 1 data fix (D1), + 4-line editor's provenance note after the preamble |
| `spec_draft.md` (13:07) | §1 claims table + §2 specification (l. 43-79) | H1.d wording ("k-of-D WTA sparsity lowered it"); H1.e with E1 numbers; **H1.f filled** (was "to be read from E4/E5"); new §2 row `make_tpr` (TPR features) | folded in; H1.e fix (D2); H1.f completed from E4/E5 (D3) |
| `theory_draft.md` (13:10) | §3 T1-T8 (l. 81-216) | T2(b) lemma hypothesis narrowed (V = Sym(D) or the full block-diagonal algebra, I in V); T2(d) WTA co-activation is geometric, E8 numbers, [HYP] Q-H1-1; T3(c) predicted vs measured eps-capacity; T3(d) routed storage per fact 2.0 -> ~1.2 kB packed (2.4 kB as stored); T7 statistics from the real 760,900 checks (3/n = 3.9e-6; was "~10^7 per seed, 3e-7"); T8 Gram errors updated to the E1 T8 check (was 0.10 / 0.046 / 0.025 / 0.013 / 0.0063), new prediction-gap sentence, P10 falsification acknowledged; Rudi-Rosasco "n = 6,400 -> ~700" sentence dropped | folded in; 3 data fixes (D4-D6) |
| `protocol_draft.md` (10:46) | §4 intro, experiment table, retention definition (l. 218-243) | identical | folded in unchanged |
| (no draft) | §4 result tables (l. 245-514) | - | replaced by `results/SUMMARY.md` regenerated 21:36 (§2); verified byte-equal to SUMMARY.md |
| `results_narrative_draft.md` (13:00) | §4 "Reading of the results" (l. 516-602) | new E2 bullet on d = 8 keys; E4 routed bullet with 3-seed numbers, paired routed - dense, arrowhead on comp; E7 rewritten with 3-seed sketch numbers | folded in; 10 data fixes (D7-D16) |
| `failure_draft.md` (12:46) | §5 failure table (l. 604-619) | F6 rewritten (E8 numbers, sub-uniform growth); F8 removed and replaced by F14 (fragmentation, with numbers); new F13 (BLAS/LAPACK segfault >= 2^31 bytes) | folded in (authors' numbering kept: F8 absent, F13/F14 new); fixes D17-D19 |
| `pred_draft.md` (12:53) | §6 predictions (l. 621-644) | new P14 (*post hoc*, d = 8 keys), placed before P13 by the authors | folded in (order kept); fixes D20-D23 |
| `tail_draft.md` (10:42) | §7 resource table (l. 646-661) | identical | folded in unchanged |
| `recs_draft.md` (12:46) | §8 recommendations + §9 limitations (l. 663-701) | rec 5: routed "2.0 kB/fact" -> "~1.2 kB/fact (b = 256, packed)", dense "(packed)" | folded in; fixes D24-D26 |
| `refs_draft.md` (11:35) | §10 citations (l. 703-723) | identical | folded in unchanged |
| `repro_draft.md` (11:56) | Appendix: reproduce (l. 725-747) | identical | folded in unchanged |

So 7 drafts carried newer text (header, spec, theory, results_narrative, failure, pred, recs) and 4 were the sources the
12:33 PROPOSAL.md had already been assembled from (protocol, tail, refs, repro). All 11 are superseded by the final
PROPOSAL.md and were moved to `drafts/` (§6).

## 2. SUMMARY.md regeneration

Command (from `proposals/H1/proto`): `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=<research>/src taskset -c 44 /workspace/venvs/clr/bin/python analyze.py` -> exit 0, 2.1 s, `results/SUMMARY.md`
rewritten 21:36:28. The 13:00 version (identical to git `2399e4f61`) was kept in the session scratchpad for the diff.

Differences vs the 13:00 version (3 lines; everything else byte-identical):

| line | 13:00 | regenerated | cause |
|---|---|---|---|
| E1 header | `peak RSS GB (process)` | `peak RSS GB (cumulative max of the measuring process)` | `analyze.py` header edited at 13:00:21, after SUMMARY.md was written (13:00:08); text only |
| comp `arrow-B64-b256-g1024` | n = 2: final 0.801 ± 0.068, held-out 0.767 ± 0.144, fmax 0.054 ± 0.099 | **n = 3**: final 0.803 ± 0.015, held-out **0.752 ± 0.069**, fmax 0.047 ± 0.033 | third seed written by the last run (`E4_comp_routed.json`, 13:02) |
| paired `arrow - rff-D1024` | n = 2: -0.0555 ± 0.0708 / -0.0586 ± 0.0302 | n = 3: **-0.0609 ± 0.0269** / -0.0566 ± 0.0105 | same |

Consequence: the draft value "arrowhead ... 0.77 held-out" (2 seeds) is stale; the data say 0.75 (3 seeds) (D14).
Relative to the tables in the 12:33 PROPOSAL.md, the regenerated tables also change: E1 measured (1 row -> 7 rows; dense
4,096 update / solve 1.41 / 2.90 s -> 0.71 / 1.34 s from the 12:47 rerun), E2 d = 8 (D = 4,096, lam = 1e-3 n = 1 -> 3;
lam = 0.1 row added), comp routed (n = 1 -> 3), comp arrowhead and FD 256 / 1,024 (added), comp exact / FD 64 (n = 1 -> 3),
cigauss routed / exact / FD (n = 1-2 -> 3), paired routed - dense (n = 1, -0.697 -> n = 3, -0.645), compact
hyper-parameter captions + column legend. Every E4/E5 row now has 3 seeds (check 56).

## 3. Data-driven edits (data win; each value recomputed from raw JSON, check number in §5)

| id | location in final PROPOSAL.md | draft text | final text (data) | evidence |
|---|---|---|---|---|
| D1 | §0 Generalisation | Gaussian CI routed "0.51-0.77" | 0.51-0.78 | 3-seed means 0.506-0.776 (check 46) |
| D2 | §1 H1.e | "arrowhead 66.5k" | arrowhead D = 66,560 | E1_storage_measured D = 66560 (check 7) |
| D3 | §1 H1.f | "**only up to the kernel limit** (held-out 0.59 -> 0.90 ...); TPR beats every D; routing destroys generalisation; retention ... joint-optimal for every D >= 1k" | same verdict and wording, with the E4/E5 numbers added: 65k - 4k = +0.037 ± 0.004, inf - 65k = +0.004 ± 0.003, TPR +0.013 ± 0.001 over D = inf, routed 0.56 -> -0.11; retention: forgetting_max <= 0.03 for every exact learner with D >= 1k on all three streams vs 0.12 / 0.16 / 0.015 at D = 256, no resolvable trend above 1k (E5 at ceiling; D >= 16k checkpoint-evaluated) | checks 32-34, 39, 40, 54, 55 |
| D4 | §3 T3(c) | "measured between 0.75 D and 0.9 D, and 0.75 D" | adds the two grid exceptions: b = 256 at D = 1,024 passes 0.9 D; b = 64 at D = 16,384 is 0.5 D (one seed kept 98.6% at 0.75 D) | check 21 |
| D5 | §3 T7 | batch vs alone "differ by up to 2e-14 for every learner, including MLPs" | differ in the last bits for every learner: up to 2.3e-14 in float64, 8.2e-12 for the exact kernel learner, 6e-7 for the fp32 MLP | E6 kernel_inf 8.2e-12, mlp 6.0e-7 (check 57) |
| D6 | §3 T8 | prediction gap "0.025 (lam = 1)" | 0.026 | mean 0.02575 (check 11) |
| D7 | §4 E2 dense | "every fact is retrieved to e <= 1e-7 up to N = D" | e <= 1e-10 up to N = 0.9 D and e <= 4e-4 at N = D | max_err 6.5e-11 at 0.9 D, 4.0e-4 at 1.0 D (D = 4,096 seed 1) (check 16) |
| D8 | §4 E2 dense, §6 P1, KB C-H1-3 | "vs 0.0909 predicted" | 0.0908 | stored pred_dense_ls at N = 4,505 = 0.09079 (0.0909 is 1 - 1/1.1) (check 12) |
| D9 | §4 E2 routed | eps-capacity "constant from D = 1,024 to D = 65,536" | adds "at grid resolution except two configurations" (as D4) | check 21 |
| D10 | §4 E2 approx | diagonal readout "26-400 x Var(y)" | 26-344 x Var(y) at N = D | means 26.2 / 344.4 (check 25) |
| D11 | §4 E3 | SM identity "<= 1e-10 elsewhere" | <= 1.6e-10 elsewhere | max 1.59e-10 outside the worst cell (check 28) |
| D12 | §4 E3 | novelty "-> 7e-4 at 0.99 D" | 7.5e-4 | median 7.54e-4 (check 29) |
| D13 | §4 E6 | "differs by up to 2e-14 (float64)" | up to 2.3e-14 (float64; 8.2e-12 for the exact kernel learner) | check 57 |
| D14 | §4 E4 routed | arrowhead "(0.77 held-out)" | 0.75 held-out, 3 seeds; paired vs dense D = 1k -0.061 ± 0.027 | check 43 (0.77 was the 2-seed value at 13:00) |
| D15 | §4 E5 | "lose 3-8 points on digits", "23-49 points ... (0.51-0.77)", arrowhead "(0.73 at seed 0)" | 3-7 points; 22-49 points (0.51-0.78); 0.74, 3 seeds | checks 46, 48 (vs rff-D4096-exact 0.991 / 0.999) |
| D16 | §4 E7 | ell = 256 costs "0.002 / 0.020 / 0.027", ell = 64 "0.019 / 0.125"; sizes "34 MB", "134 MB", "8.7 MB" | 0.003 / 0.019 / 0.027; 0.019 / 0.124 (differences of raw means; the draft subtracted rounded table means); sizes 34-37 / 134-137 / 8.5-11.7 MB (stream-dependent m) | checks 50, 51 |
| D17 | §5 F10 | "up to 2e-14 (6e-7 for fp32 MLP)" | up to 2.3e-14 (8.2e-12 for the exact kernel learner, 6e-7 for fp32 MLP) | check 57 |
| D18 | §5 F13 | "measured (E1)" | measured (E1; segfault in `logs/queue.log`; the D = 12,288 run and the 2e-11 agreement are not recorded in `results/` or `logs/`) | see §4 below |
| D19 | §5 F14 | comp held-out "0.56 / 0.20 / -0.16" | 0.56 / 0.25 / -0.11 (3 seeds) | check 40; the draft values are seed 0 only (check 41) |
| D20 | §6 P2 | "confirmed (0.258-0.267 vs 0.260 at 1.1 D; 0.113 vs 0.112 at 2 D)" | confirmed for D = 1,024-4,096 (0.258-0.267; 0.113-0.114 vs 0.112); D = 256 noisier (0.32 ± 0.32 vs 0.263) | checks 14, 15 (D = 256 mean 0.318 at 1.1 D, 0.119 at 2 D) |
| D21 | §6 P4 | "consistent at grid resolution (0.75 D pass / 0.9 D fail for both b), D = 1k-65k" | verdict kept; "in 6 of 8 configurations" + the two exceptions | check 21 |
| D22 | §6 P11 | "0.56 / 0.20 / -0.16"; "second half only on digits ..., not on the Gaussian CI stream (0.73)" | 0.56 / 0.25 / -0.11 (3 seeds); second half on digits **and comp** (arrowhead 0.75 vs routed 0.25, dense D = 1k 0.81), not on Gaussian CI (0.74) | checks 40, 43, 46, 48. The comp arrowhead finished after P11 was written (2 seeds 13:00, 3 seeds 13:02); the authors' own 13:00 narrative already says it "recovers most of it" on comp |
| D23 | §6 P1 | "vs 0.0909" | 0.0908 | as D8 |
| D24 | §8 rec 3 | "capacity grows linearly with D (0.73-0.86 D; ...)" | (0.73-0.86 D predicted, 0.5-0.9 D on the E2 grid; ...) | check 21 |
| D25 | §9 | "the comp-stream dense runs at D = 65,536 therefore use checkpoint evaluation only" | the dense runs at D >= 16,384 (all three streams) | learning_acc n/a for rff-D16384 and D65536 on comp, cigauss, digits (check 55) |
| D26 | §9 | "(E2 with d = 8 keys, if completed)" | completed for 3 seeds; P14 | E2_capacity_dense_d8.json: 9 configs x 3 seeds (check 18) |

Internal-consistency edit (not data): §9 "The storage lower bound (T2) is proven for V = Sym(D) or inverse-closed V"
-> "V = Sym(D) or the full block-diagonal algebra of a fixed partition (inverse-closed, containing I; T2(b))", to match
the authors' own 13:10 statement of Lemma T2(b) (`theory_draft.md`), which narrowed the hypothesis. KB C-H1-2 aligned
the same way.

Edits D1-D26 except the E7 sizes (D16, second half) and the §9 T2 alignment were applied by
`finalization/apply_edits.py` (exact-once string replacements on the assembled text); those three were applied with the
same exact-once rule afterwards.

## 4. Noted but not changed

- **F13 / blocked Cholesky.** The segfault is evidenced by `logs/queue.log` and the code comments in `proto/hdam.py`
  (l. 41-66, 107-108); the statements "D = 12,288 (1.2 GB) runs" and "agrees with LAPACK to 2e-11" have no saved
  artifact (presumably interactive checks in the lost session-1 transcript). Kept as the authors' statements with the
  qualifier of D18; re-checking them would be a new experiment (out of scope). Candidate item for REPRO-1.
- **F7 and §8 rec 3** keep the balls-in-bins predictions 0.73 / 0.86 D as the failure-mode values; measured grid values
  are now stated next to them (D24) and in P4 (D21). For b = 64 the prediction 0.732 D lies just below the 0.75 D grid
  point, so a 0.75 D pass (6 configs) is slightly better than predicted and the 0.5 D result at D = 16,384 is consistent
  with it; the authors' verdict "consistent at grid resolution" was therefore kept.
- **"0-0.25 D"** (P14, d = 8, lam = 0.1) reads as an interval: two configurations fail at the first grid point 0.25 D
  (reported 0.00 D), D = 4,096 passes 0.25 D. Matches the data (check 18).
- **forgetting_max for D >= 16k** is computed from checkpoint evaluations only (no per-task diagonal), so it can be
  biased low relative to D <= 4k; stated in H1.f (D3) and §9 (D25), not otherwise corrected.
- **Numbering**: F8 was deleted by the authors (replaced by F14) and P14 precedes P13; kept so that external references
  to F9-F12 / P13 stay valid.
- **Evidence tags**: every result bullet keeps the authors' "[EMP-ours] unless tagged"; all results are single-team and
  not yet independently rerun (README rule 7).
- The draft numbers that match the data were left exactly as written even where more digits are available.

## 5. Spot checks (61 numbers / number groups in the final text vs raw JSON)

Recomputed with `finalization/verify_final_numbers.py` (output `finalization/verify_final_numbers_output.md`; run
from the research root under `taskset -c 51`, 1 thread; means and 95% t-CIs with `clr.metrics.mean_ci`, the function
analyze.py uses). The table states the value as it appears in the final text; "[draft: ...]" marks the value the draft
had before a D-edit. A first pass of the script against the draft values found 3 mismatches (checks 12, 16, 50 -> D8,
D7, D16); the remaining draft-vs-data disagreements (D1-D26) were found by the checks marked with "[draft ...]" and by
reading SUMMARY.md. After the edits: 61/61 match.

| # | number(s) in final text | file | key / computation | raw value | result |
|---|---|---|---|---|---|
| 1 | <= 4.9e-11 (also '<= 5e-11') abs diff vs joint ridge | `E0_exactness.json` | max over rows of max_abs_diff_vs_joint | 4.90e-11 | match |
| 2 | <= 1.2e-11 relative | `E0_exactness.json` | max rel_diff_vs_joint | 1.19e-11 | match |
| 3 | order/chunk invariant to <= 1.3e-11 | `E0_exactness.json` | max max_abs_diff_order | 1.32e-11 | match |
| 4 | dense D=4,096: 0.13 GB, 1.3 s solve | `E1_storage_measured.json` | dense/4096 persistent_GB, solve_plus_predict_s | 0.1345 GB, 1.343 s | match |
| 5 | dense D=16,384: 2.1 GB, 29 s solve | `E1_storage_measured.json` | dense/16384 persistent_GB, solve_plus_predict_s | 2.1488 GB, 29.06 s | match |
| 6 | routed b=256 D=65,536/262,144: 0.14/0.56 GB, 0.12/0.29 s per 1,024-sample update | `E1_storage_measured.json` | routed_b256 persistent_GB, update_s_per_1024 | 0.1395/0.5578 GB, 0.1180/0.2905 s | match |
| 7 | arrowhead D=66,560: 0.68 GB | `E1_storage_measured.json` | arrow_b256_g1024 persistent_GB | 0.6848 | match |
| 8 | D=65,536: dense 34.4 GB (17.2 packed); routed 0.14; arrowhead 0.68; FD 0.54; dual N=1e5 0.06 | `E1_storage_formulas.json` | D=65536: dense_full/packed, routed_b256, arrow_b256_g1024, fd_ell1024, dual_N1e5_d64 (GB) | 34.365, 17.185, 0.139, 0.685, 0.542, 0.059 | match |
| 9 | E1-span D=24: dense 300/300, routed 82 <= 84, WTA 180-201 | `E1_span_dim.json` | dim_span_zzT per features | {'dense_relu': 300, 'routed_B4_b6': 82, 'wta_k3_binary': 180, 'wta_k3_valued': 201} | match |
| 10 | T8: max Gram error 0.091, 0.053, 0.024, 0.013, 0.0062 | `E1_rff_to_kernel.json` | mean over 3 seeds of gram_max_abs_err, lam=1 | 0.0908, 0.0530, 0.0242, 0.0134, 0.0062 | match |
| 11 | T8: relative prediction gap 0.026 (lam=1) / 0.063 (lam=0.01) at D=262,144 [draft said 0.025] | `E1_rff_to_kernel.json` | mean pred_rel_diff, D=262144 | 0.02575 / 0.06329 | match |
| 12 | P1/C-H1-3: D=4,096 mean e at 1.1 D 0.0913 ± 0.0085 vs 0.0908 (N = 4,505) [drafts: 0.0909 = 1 - 1/1.1] | `E2_capacity_dense_d64.json` | dense-relu-D4096-lam1e-06 curve[rho=1.1].mean_err / pred_dense_ls | 0.0913 ± 0.0085 vs 0.0908 | match |
| 13 | D=4,096 mean e at 2 D 0.506 ± 0.027 vs 0.500 | `E2_capacity_dense_d64.json` | dense-relu-D4096-lam1e-06 curve[rho=2.0].mean_err | 0.5063 ± 0.0270 | match |
| 14 | P2/C-H1-3: frac e<=1e-2 at 1.1 D 0.267 ± 0.017 (pred 0.260) | `E2_capacity_dense_d64.json` | dense-relu-D4096-lam1e-06 curve[rho=1.1].frac_le['0.01'] | 0.2670 ± 0.0169 | match |
| 15 | P2: 0.113 vs 0.112 at 2 D | `E2_capacity_dense_d64.json` | frac_le['0.01'] at rho=2.0 (D=1024, 4096, lam=1e-6); pred P(|g|<=sqrt(0.02)) | 0.1138, 0.1129 vs 0.1125 | match |
| 16 | lam=1e-6: every fact e <= 1e-10 up to N = 0.9 D, <= 4e-4 at N = D; max e at D/2 1e-13 [drafts: 'e <= 1e-7 up to N = D'] | `E2_capacity_dense_d64.json` | max max_err at rho=0.9 / 1.0 / 0.5, lam=1e-6, D=256/1k/4k | 6.5e-11 / 4.0e-04 / 1.4e-13 | match |
| 17 | eps-capacity 1.0 D (lam 1e-6), 0.9 D (1e-3), 0.5-0.9 D (0.1) | `E2_capacity_dense_d64.json` | eps-capacity per config (analyze.py rule) | D256-lam1e-06:1.0, D256-lam0.001:0.9, D256-lam0.1:0.5, D1024-lam1e-06:1.0, D1024-lam0.001:0.9, D1024-lam0.1:0.75, D4096-lam1e-06:1.0, D4096-lam0.001:0.9, D4096-lam0.1:0.9 | match |
| 18 | d=8 keys: 0.9-1.0 D at lam <= 1e-3; 0-0.25 D at lam = 0.1 | `E2_capacity_dense_d8.json` | eps-capacity per config, 3 seeds each | D256-lam1e-06:0.9, D256-lam0.001:0.9, D256-lam0.1:0.0, D1024-lam1e-06:0.9, D1024-lam0.001:0.9, D1024-lam0.1:0.0, D4096-lam1e-06:1.0, D4096-lam0.001:0.9, D4096-lam0.1:0.25 | match |
| 19 | routed D=65,536 b=64 mean e at N = D 0.0504 ± 0.0012 vs 0.050 | `E2_capacity_routed_d64.json` | routed-D65536-b64 rho=1.0 mean_err / pred_balls_bins | 0.0504 ± 0.0012 vs 0.0498 | match |
| 20 | routed b=256 0.0251 ± 0.0024 vs 0.025 | `E2_capacity_routed_d64.json` | routed-D65536-b256 rho=1.0 mean_err / pred_balls_bins | 0.0251 ± 0.0024 vs 0.0249 | match |
| 21 | routed eps-capacity: b=64 0.75 D at D=1k/4k/65k but 0.50 D at 16k (min seed 0.986 at 0.75 D); b=256 0.90 D at 1k, 0.75 D at 4k-65k | `E2_capacity_routed_d64.json` | eps-capacity per config; min frac_le at rho=0.75 for D16384-b64 | D1024-b64:0.75, D1024-b256:0.9, D4096-b64:0.75, D4096-b256:0.75, D16384-b64:0.5, D16384-b256:0.75, D65536-b64:0.75, D65536-b256:0.75; min f@0.75 = 0.9855 | match |
| 22 | at 1.1 D routed b=64 keeps 44% within 1e-2 vs 26% dense | `E2_capacity_routed_d64.json / _dense_d64.json` | frac_le at rho=1.1 (routed-D65536-b64; dense-D1024-lam1e-6) | 0.440 vs 0.259 | match |
| 23 | arrowhead eps-capacity 0.9 (D+g); mean e at 1.1 0.0924 ± 0.0065 vs 0.091 | `E2_capacity_arrow_d64.json` | arrow-D4096+g256-b64 eps-capacity, rho=1.1 mean_err | cap 0.9, 0.9; 0.0924 ± 0.0065 | match |
| 24 | WTA mean e at N = D: 0.001 (k=128), 0.052 (k=32), 0.26-0.37 (k=8) | `E2_capacity_wta_d64.json` | mean_err at rho=1.0 | 0.0010, 0.0520, 0.2580, 0.3639 | match |
| 25 | diagonal readout mean e 26-344 x Var(y) at N = D [draft: 26-400]; WTA-Hebbian 0.94 | `E2_capacity_approx_d64.json` | mean_err rho=1.0 (diag-D1024, diag-D4096, diagwta-D1024-k32) | 26.2, 344.4, 0.9385 | match |
| 26 | FD eps-capacity = ell (ell=512 of D=1,024 -> 0.5 D; passes 0.5, fails 0.75) | `E2_capacity_approx_d64.json` | eps-capacity fd-D1024-ell512, fd-D4096-ell2048 | 0.5, 0.5 | match |
| 27 | rms Delta at N = D/4: 9e-10 / 9e-7 / 9e-5 for lam = 1e-6 / 1e-3 / 0.1 | `E3_interference.json` | median over seeds dense.curve[rho=0.25].rms_delta | 9.13e-10, 9.13e-07, 9.10e-05 | match |
| 28 | SM identity <= 6e-8 (worst: N = D, lam 1e-6); elsewhere <= 1.6e-10 [draft: <= 1e-10] | `E3_interference.json` | max sm_identity_err per (lam, rho) | worst 6.19e-08 at (1e-06, 1.0); rest max 1.59e-10 | match |
| 29 | novelty 0.11 at N = D/4 -> 7.5e-4 at 0.99 D | `E3_interference.json` | median novelty rho=0.25 / 0.99 | 0.108 -> 7.54e-04 | match |
| 30 | Spearman(|Delta|,|cos|) 0.01-0.19 (KB: <= 0.19) | `E3_interference.json` | seed-mean range / per-seed max of spearman_absdelta_abscos | means 0.009-0.170; per-seed max 0.190 | match |
| 31 | routed: other-block facts bit-identical 24/24; WTA disjoint-support facts unchanged 0% | `E3_interference.json` | routed[].res other_block_bit_identical; wta[].res disjoint_frac_exact_zero | 24/24; 0.000 | match |
| 32 | comp held-out 0.592 / 0.813 / 0.864 / 0.892 / 0.902 / 0.905 (D = 256..65k, inf) | `E4_comp_hybrid.json, E4_comp_kernel.json` | mean heldout_final, 3 seeds | 0.5916, 0.8131, 0.8645, 0.8921, 0.9015, 0.9051 | match |
| 33 | paired 65k - 4k = +0.037 ± 0.004; inf - 65k = +0.0036 ± 0.0028 | `E4_comp_hybrid.json, E4_comp_kernel.json` | paired heldout_final diffs (same seeds) | 0.0371 ± 0.0044 (n=3); 0.0036 ± 0.0028 | match |
| 34 | TPR dx=512 (D = 4,609): held-out 0.918, +0.0133 ± 0.0009 vs D = inf, +0.054 ± 0.008 vs RFF 4k | `E4_comp_tpr.json` | heldout_final, paired diffs, resources.D | 0.9185; 0.0133 ± 0.0009; 0.0540 ± 0.0075; D=4609 | match |
| 35 | TPR lam = 1e-3 variant worse: 0.875 | `E4_comp_tpr.json` | tpr-dx512-lam0.001 mean heldout_final | 0.8753 | match |
| 36 | MLP + full replay: 0.851 held-out, 0.898 trained, 1.31 MB, 6,400 samples | `E4_comp_mlp.json` | mlp-replay-full heldout_final, acc_final, resources | 0.8507, 0.8978, 1309704 B, 6400 | match |
| 37 | kernel - MLP +0.055 ± 0.029 held-out (table 0.0545), +0.020 ± 0.003 trained; TPR - MLP +0.068 ± 0.030; RFF 4k - MLP +0.014 ± 0.025 | `E4_comp_*.json` | paired diffs | 0.05449 ± 0.0294; 0.0204 ± 0.0026; 0.0678 ± 0.0302; 0.0138 ± 0.0251 | match |
| 38 | MLP 10% buffer: 0.826 held-out; forgetting_max 0.021 -> 0.061 | `E4_comp_mlp.json` | mlp-replay-tight10pct heldout_final; forgetting_max full/tight | 0.8264; 0.0207 -> 0.0612 | match |
| 39 | comp forgetting_max <= 0.02 for exact learners with D >= 1k; 0.119 at D = 256 | `E4_comp_hybrid.json, E4_comp_kernel.json` | mean forgetting_max | rff-D256:0.119, rff-D1024:0.018, rff-D4096:0.016, rff-D16384:0.004, rff-D65536:0.003, rbf-Dinf:0.004 | match |
| 40 | comp routed held-out 0.56 / 0.25 / -0.11 (B = 16/64/256, 3 seeds) [F14/P11/C-H1-10 drafts: 0.56 / 0.20 / -0.16 = seed 0] | `E4_comp_routed.json` | mean heldout_final routed-B*-b256; n seeds | 0.5601, 0.2471, -0.1089; n=[3, 3, 3] | match |
| 41 | (provenance of the stale draft values) seed-0 routed held-out 0.56 / 0.20 / -0.16 | `E4_comp_routed.json` | seed 0 heldout_final | 0.5581, 0.2025, -0.1596 | match |
| 42 | routed B=64 - dense D=16k = -0.645 ± 0.153 | `E4_comp_routed.json, E4_comp_hybrid.json` | paired heldout_final | -0.6450 ± 0.1529 (n=3) | match |
| 43 | arrowhead g=1,024 comp held-out 0.75 (3 seeds) [draft 0.77 = 2-seed value at 13:00]; minus dense D=1k -0.061 ± 0.027 | `E4_comp_routed.json` | arrow-B64-b256-g1024 mean heldout_final; paired vs rff-D1024 | 0.7522 (n=3); -0.0609 ± 0.0269 (n=3) | match |
| 44 | cigauss exact D >= 1k: 0.996-0.999, forgetting_max <= 0.03; D = 256: 0.940 | `E4_cigauss_hybrid.json, _kernel, _sketch` | mean acc_final / forgetting_max | acc 0.9963-0.9993; fmax 0.0300; D256 0.9397 | match |
| 45 | cigauss MLP full 0.948 (fmax 0.17); 10% buffer 0.54 (fmax 0.81) | `E4_cigauss_mlp.json` | mean acc_final, forgetting_max | 0.9479, 0.1733, 0.5391, 0.8067 | match |
| 46 | cigauss routed 0.51-0.78 (3 seeds) [header draft 0.51-0.77]; loss vs dense exact 22-49 pts [draft 23-49]; arrowhead 0.74 (3 seeds) [drafts: 0.73 at seed 0] | `E4_cigauss_routed.json, E4_cigauss_sketch.json` | mean acc_final routed-B*, arrow; rff-D4096-exact | 0.7756, 0.6521, 0.5063; arrow 0.7363 (n=3); ref 0.9986; loss 22.3-49.2 | match |
| 47 | digits exact D >= 1k 0.989-0.991; MLP full 0.930 (fmax 0.145); 10% buffer 0.868 | `E4_digits_*.json` | mean acc_final / forgetting_max | 0.9887-0.9912; 0.9301, 0.1451, 0.8684 | match |
| 48 | digits routed 0.92-0.96, loses 3-7 pts vs dense exact [drafts: 3-8]; arrowhead 0.971 vs 0.991 | `E4_digits_routed.json, E4_digits_sketch.json` | mean acc_final | 0.9588, 0.9372, 0.9210; arrow 0.9713; ref 0.9912; loss 3.2-7.0 | match |
| 49 | E7: fd1024 vs exact: digits 0.991/0.991, Gaussian 0.998/0.999, comp held-out 0.862/0.867 | `E4_*_sketch.json` | mean acc_final / heldout_final | 0.9912, 0.9980, 0.8624, 0.9912, 0.9986, 0.8666 | match |
| 50 | E7: ell=256 costs 0.003 / 0.019 / 0.027; ell=64 costs 0.019 / 0.124, comp held-out 0.28 [draft: 0.002 / 0.020 / 0.027 and 0.019 / 0.125 = differences of rounded table means] | `E4_*_sketch.json` | exact minus fd (raw means) | 0.00250, 0.01933, 0.02660 | 0.01877, 0.12420, 0.27710 | match |
| 51 | E7 sizes: ell=1,024 34-37 MB, exact primal 134-137 MB, ell=256 8.5-11.7 MB (stream-dependent m) [draft: 34 / 134 / 8.7 MB] | `E4_*_sketch.json` | resources.persistent_bytes per stream | comp: 33.62/134.28/8.45; cigauss: 36.83/137.49/11.67; digits: 33.88/134.55/8.72 | match |
| 52 | comp lam sweep: best held-out lam is the one used (0.01) | `E4_routed_lam_sweep.json, E4_tune_comp.json` | argmax held per B vs best.hybrid.lam | B16 best (0.6237942213672147, 0.01), B64 best (0.3311367119313767, 0.01), used 0.01 | match |
| 53 | P1: (1 - D/N)_+ inside the 3-seed CI at every checkpoint rho >= 1, D = 256-4,096, lam = 1e-6 | `E2_capacity_dense_d64.json` | mean_ci(mean_err) vs pred_dense_ls, 15 checkpoints | 15/15 inside | match |
| 54 | H1.f: forgetting_max at D = 256 0.12 / 0.16 / 0.015 (comp / Gaussian CI / digits); <= 0.03 for every exact RFF/kernel learner with D >= 1k | `E4_{comp,cigauss,digits}_{hybrid,kernel}.json` | mean forgetting_max | 0.1194, 0.1633, 0.0154; max D>=1k 0.0300 | match |
| 55 | §9/H1.f: D >= 16,384 runs use checkpoint evaluation only (learning_acc n/a) on all three streams [draft §9: 'comp-stream dense runs at D = 65,536'] | `E4_*_hybrid.json` | learning_acc for rff-D16384/65536 | 6/6 configs n/a | match |
| 56 | §4 protocol: seeds 0, 1, 2 for every E4/E5 row (no n < 3 left after the 13:02 run) | `E4_*.json` | number of seeds per config | {'comp': [3], 'cigauss': [3], 'digits': [3]} | match |
| 57 | E6: 9 learners reload + resume bit-identical; batch vs single up to 8.2e-12 float64 (kernel; others <= 2.3e-14), 6.0e-7 fp32 MLP [drafts: 'up to 2e-14 (float64)'] | `E6_persistence.json` | results[].reload/resume_bit_identical, max_abs_batch_diff | n=9; all True=True; kernel 8.2e-12; max other f64 2.3e-14; mlp 6.0e-07 | match |
| 58 | E8: 0.035 vs 0.091 (D=16k,k=16,N=1e5); 0.128 vs 0.367 (k=64,N=3e4); 0.25 GB vs 34 GB (D=65k,k=32,N=3e4) | `E8_wta_nnz.json` | frac_of_dense, uniform_pred_frac, sparse/dense_bytes_GB | 0.0354/0.0910; 0.1284/0.3673; 0.253/34.36 | match |
| 59 | E9 A: 0 mismatches in 760,900 comparisons; 3 x 10^6 facts; 12.5% rejected; ~2.5k protected facts in 32 blocks; 3/n = 3.9e-6 | `E9_protect.json` | A[].bit_checks, bit_mismatches, checksum_mismatches, n_stream, rejected_samples, n_protected_facts | n=760900, mismatches=0, streamed=3000000, rejected 0.1249, facts [2561, 2519, 2529], 3/n=3.94e-06 | match |
| 60 | E9 B: ~75% of old facts in untouched cells, all bit-identical; touched cells change ~2e-4 rms | `E9_protect.json` | B[].frac_old_facts_in_untouched_cells, untouched_all_bit_identical, touched_rms_change | 0.757, 0.747, 0.751; True; 2.35e-04, 2.10e-04, 1.84e-04 | match |
| 61 | T3(d)/§8: 16.4 kB/fact dense D=4,096 packed; routed b=256 ~1.2 kB packed / 2.4 kB as stored at 0.86 D; raw 0.52 kB (m = 1, d = 64) | `(arithmetic; formulas of §7)` | 8(D(D+1)/2+D)/D; 8((b+1)/2+1)/0.86; 8(b+1)/0.86; 8(d+m) | 16.40 kB; 1.20 kB; 2.39 kB; 0.52 kB | match |

TOTAL 61 checks, mismatches 0

## 6. KB_ENTRIES.md

Format `kb/SCHEMA.md`, ids C-H1-n / Q-H1-n / D-H1-n. Changes: C-H1-2 lemma scope aligned with T2(b); C-H1-3 0.0909 ->
0.0908; C-H1-4 eps-capacity stated as predicted (0.73 / 0.86 D) vs measured on the grid (0.75 D, 0.5 D at D = 16,384;
0.75-0.9 D); C-H1-7 statistic made explicit (760,900 comparisons, 3 seeds x 10^6 facts) and batch-composition bound
corrected (8.2e-12 kernel); C-H1-10 3-seed routed numbers (0.56 / 0.25 / -0.11, -0.645 ± 0.153) and the arrowhead on comp
(0.75, -0.061 ± 0.027 vs dense D = 1k) and Gaussian CI (0.74). Added C-H1-13 (E1 practicality), C-H1-14 (E7 sketches),
C-H1-15 (P14 d = 8, *post hoc*), C-H1-16 (F13 BLAS segfault, with the unrecorded parts flagged), C-H1-17 (H1.f
retention vs D): each restates a finding already in the final PROPOSAL.md that had no KB line. Q-H1-1..5 and D-H1-1
unchanged (consistent with the final text).

## 7. Files

- written: `PROPOSAL.md` (final), `FINALIZATION.md`, `KB_ENTRIES.md`, `PROGRESS.md`, `results/SUMMARY.md` (regenerated),
  `finalization/verify_final_numbers.py`, `finalization/verify_final_numbers_output.md`, `finalization/apply_edits.py`,
  `FINAL` (empty marker, written last)
- moved (plain `mv`, originals in git `2399e4f61`): the 11 `*_draft.md` -> `drafts/`
- untouched: `proto/`, all raw `results/*.json`, `logs/`
