# ADV-FAIR KB entries (Round 4; proposed for kb/claims.md, kb/open_questions.md, kb/disagreements.md)

All [EMP-ours] entries are dev seeds 0–2 (tuning seed 100) through BENCH's in-process harness (`clr.bench.calibrate`),
single reviewer, not the independent evaluator, not sealed seeds.

## claims

- [C-ADVFAIR-1] Both Round-3 freezes verify: sha256(reviews/R3/SYN-VCEN/PREDICTIONS_FROZEN.md) = 99eeaa6b…c2d2 and
  sha256(reviews/R3/SYN-SIMPLE/PREREG_FROZEN_DESIGN.md) = aa2fd748…8738, equal to the git HEAD blobs; VCEN DESIGN §5 and
  REX DESIGN §1–§7 differ from the frozen copies only by formatting. Each frozen file entered git in the same commit as
  its post-freeze checks, so git provides no independent pre-data timestamp; ordering rests on mtimes and PROGRESS logs
  — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_{VCEN,REX}_prereg.{py,out}
- [C-ADVFAIR-2] Every dev number in REX DESIGN §8.1 re-derives from the 94 raw check-B files, except two label slips
  (P4b "novel 0.082" is novel_comp_mean 0.082 ± 0.876; P9a "0.345" is the DEV novel pool, pooled 0.315) — [EMP-ours]
  reviews/R4/checks/ADV-FAIR_on_REX_devnumbers.{py,out}
- [C-ADVFAIR-3] REX's check A was not byte-matched (REX 1.93× replay's bytes on cls, 1.65× on comp). With replay's
  buffer enlarged to REX's bytes, on comp REX − replay = final −0.017 ± 0.031, just-trained −0.183 ± 0.116, min task
  −0.105 ± 0.077, mean forgetting −0.026 ± 0.020 (0.007 vs 0.033). The forgetting advantage survives byte matching; the
  "matches replay's final" claim (C-SYNSIMPLE-3, C-SYNSIMPLE-10 "at equal persistent bytes") does not — [EMP-ours,
  sanity seeds 0–2] reviews/R4/checks/ADV-FAIR_on_REX_accounting.out §A
- [C-ADVFAIR-4] REX's check-B prototype holds 1.37–1.77× the bytes its §3 formula reports (dense Λ, unpacked A,
  int64 stratum / event-index arrays, fp64 REX-C retraction window), while replay is charged its measured allocation.
  The irreducible uncounted state is small (≥ 6 KB REX-C window as raw rows, event indices, CUSUM state) — [EMP-ours]
  reviews/R4/checks/ADV-FAIR_on_REX_accounting.out §B
- [C-ADVFAIR-5] At B* = 1 MiB the byte budget binds on only 2 of 8 calib families (E-B8 h1000, E-B9): on E-B1, E-B3,
  E-B4, E-B5 history, E-B6 and E-B7 both REX's archive and replay's buffer hold the whole stream, so "byte-matched"
  comparisons there compare training procedures, not memory efficiency — [EMP-ours] same file §B
- [C-ADVFAIR-6] REX's reported train_flops (encoder steps only) are 0.29–0.30× replay's, but measured CPU of its training
  loop is 0.95× (E-B4) and 1.90× (E-B8 h1000) replay's; its pre-registered compute-matching trigger (> 1.5×) cannot
  fire as instrumented — [EMP-ours] same file §C
- [C-ADVFAIR-7] REX's frozen spec contradicts itself: V (arrival ≡ 0 mod 5) is "never used in gradient steps" (§1.1, G3
  premise) but §1.3 step 4 trains on all incoming rows; measured 512/512 (E-B4) and 6,400/6,400 (E-B8 h1000) V rows
  were in a gradient step. Holding V out changes E-B8 commit counts (16/18/20 → 20/19/22) but finals by ≤ 0.012
  — [EMP-ours] same file §D
- [C-ADVFAIR-8] On E-B6 a byte-matched discounted RF ridge (D 352, γ 0.995 tuned on seed 100 among 8 configs) reaches
  current-regime final 0.976 ± 0.030 (REX-C 0.970 ± 0.023), same-regime old phases 0.975 ± 0.036, sparse final
  0.978 ± 0.010, with savings −0.62 ± 1.16 (REX-C 0.740 ± 0.142). Current-regime accuracy does not separate
  versioned learners from discounting; recurrence savings does — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_REX_discount_eb6.out
- [C-ADVFAIR-9] VCEN's declared arm uses generator structure beyond the x_layout strings: the bilinear family
  φ(x) ⊗ [e, 1] is the exact form of the E-B3/E-B8 targets (f = eᵀP g(x)); E-B4's slot map; E-B9's per-variable code
  split. Static exact ridges given only that structure (no versions, routing or NIG; one λ from 3) reach on E-B8 h1000
  final 0.925 ± 0.034, acq_new_mech 0.727, acq_novel 0.896 (P8.1 thresholds 0.90 / 0.60 / 0.90; 9.85 MB) and on E-B4
  novel_comp 0.617 ± 0.112 at 267 KB (P4.1 threshold 0.55; B-RF 0.069), but NOT P3.1 on E-B3 (fresh 0.892, novel
  0.600 vs 0.93 / 0.75) — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_VCEN_declared_static.out
- [C-ADVFAIR-10] VCEN's E-B12 feasibility numbers (D_j ≤ 20 / 52 / 113 / 234 at 64 KB … 4 MB) count only version
  statistics; with the pending windows and stream filters of its own §3.2 formula (73,728 B on E-B4) they become
  0 / 40 / 105 / 227, so V1-declared is infeasible at 64 KB and P12.1's 64 KB clause is untestable as configured
  — [THM-ours, arithmetic] reviews/R4/checks/ADV-FAIR_on_VCEN_bytes.{py,out}

## open questions

- [Q-ADVFAIR-1] (EVAL) Persistent bytes should be measured by the evaluator, identically for every learner, as the size
  of the serialized state needed for a bitwise resume (E-B11-style), instead of each learner's own formula. Who owns
  this, and does it apply retroactively to Round-5 manifests?
- [Q-ADVFAIR-2] (EVAL / BENCH) Should every compositional family (E-B3, E-B8 as well as E-B4, E-B9) carry a
  descriptor-removed or descriptor-shuffled control arm for designs that use a declared schema, so that L4 claims are
  separated from generator-shaped priors?
- [Q-ADVFAIR-3] (EVAL) Exact specification of the schema-matched baselines B-RP-L (per-slot MLP + replay) and B-RF-L
  (per-slot exact ridge) — inputs per slot (cue/ctx included?), widths, byte budget, buffer, tuning grid — before any
  VCEN run; without it F2 is not decidable.
- [Q-ADVFAIR-4] (EVAL) Harmonise head-to-head protocols: sealed seeds (VCEN 5, REX ≥ 10), tuning budgets (VCEN ≤ 4,
  REX ≤ 8, BENCH 3–4), refutation reading (point vs CI; REX P12a is ambiguous), and fix the rung/arm per test in advance
  (VCEN F1 uses "best rung").

## disagreements

- [D-ADVFAIR-1] SYN-SIMPLE (C-SYNSIMPLE-10): an exact gated readout cuts forgetting 3–10× "at equal persistent bytes"
  vs ADV-FAIR: of the four cited cases, comp was at 1.65× bytes (4.7× at equal bytes, with lower final and
  acquisition); E-B4 at 1 MiB and E-B12 at 4 MiB (base E-B4, 2,560 rows) are memory-unconstrained for both learners,
  and on E-B4 the ratio is confounded by 3.6× lower acquisition (0.122 vs 0.439); only E-B8 h1000 (binding budget,
  acquisition 0.824 vs 0.853, forgetting 0.014 vs 0.038) supports it — open (Round-5 experiment in
  ADV-FAIR_on_REX.md §5)
- [D-ADVFAIR-2] SYN-VCEN (P4.4): "V1 − V0+ ≥ 0.15: versioning carries E-B4" vs ADV-FAIR: V0+ as specified has no cue
  family on E-B4, so P4.4 measures cue vs no cue; a cue-aware static per-slot ridge reaches novel_comp 0.617 at VCEN-scale
  bytes — open (compare V1 with B-RF-L at matched bytes)
- [D-ADVFAIR-3] SYN-VCEN / SYN-SIMPLE (E-B6 predictions vs replay and γ = 1 ridge) vs ADV-FAIR: the registered E-B6
  manifest's discounted ridge matches both designs' current-regime scores; only savings separates them — open
