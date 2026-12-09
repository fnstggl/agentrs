# ADV-FAIR on REX (SYN-SIMPLE) — pre-registration, matched budgets, privileged information, baselines, leakage

Round 4 adversarial review, session 2. Reviewer ADV-FAIR (authored no design or proposal). CPU 52, 1 thread.
Design reviewed: `reviews/R3/SYN-SIMPLE/DESIGN.md` (REX), frozen copy `PREREG_FROZEN_DESIGN.md`, prototypes and raw
outputs in `reviews/R3/SYN-SIMPLE/checks/` (all at commit `f4a0b2a93`). Every number below is either re-derived from
those raw files or produced by a check script in `reviews/R4/checks/ADV-FAIR_on_REX_*` (dev / sanity seeds 0-2,
in-process BENCH harness, **not** the independent evaluator, **not** sealed seeds) [EMP-ours, dev].

## 1. Restatement (faithful)

REX = (i) a small MLP encoder trained continually by reservoir replay from a fixed-byte raw archive; (ii) a frozen,
hash-pinned snapshot E_v of that encoder, the only encoder that serves predictions; (iii) an exact float64 ridge
readout over `[x, ψ(x), φ_v(x), 1]` that accumulates every event and is rebuilt from the Horvitz–Thompson-weighted
archive at each commit; (iv) a commit gate (exact weighted-ridge LOO on a validation slice V of the archive: no mean
loss increase and ≤ 10% in each of 8 arrival bins). Optional REX-C adds a readout library switched by a prequential
local-vs-cumulative CUSUM, for current-regime queries. All state is sized from a byte budget B by a fixed rule (§3);
default B\* = 1 MiB. REX is offered as the matched-memory, matched-compute reference every complex design must beat.

Stakes (≈ 40 predictions, §5): win or tie at B\* on E-B1, E-B3 (fresh-sample retention vs exact protection), E-B8
(final, plasticity), E-B12 256 KiB–4 MiB, E-B11, E-B6 (within 0.15 of versioned-mechanism designs; ≥ replay + 0.05);
lose on E-B4/E-B9 novel compositions, E-B7 phase 1, E-B2, E-B5 history, E-B9 few-shot, E-B12 ≤ 64 KiB. Headline
dev claim (KB C-SYNSIMPLE-10): "at equal persistent bytes … mean forgetting 3–10× lower than MLP+replay".

## 2. Pre-registration audit

**Hash.** `sha256(PREREG_FROZEN_DESIGN.md)` = `aa2fd7483e0dd9a69b23a95fd4ab47d02651f5847d1cfea56b82325074d18738` =
the stated hash = the git HEAD blob [EMP-ours, `checks/ADV-FAIR_on_REX_prereg.{py,out,json}`]. `git log -p` shows a
single commit touching the file (`f4a0b2a93`, 23:25:22Z) with no removed lines.

**What the hash does and does not prove.** The freeze, the post-freeze checks (94 raw files) and DESIGN.md §8.1 were
committed together, so git gives **no independent pre-data timestamp**. Ordering rests on file mtimes (freeze
23:03:30Z; first E-B output 23:05:56Z) and the author's PROGRESS log — consistent, not verifiable. Check A (IMPL-N
sanity streams, 27 raw files + summary, 22:49–22:56Z) ran **before** the freeze and is disclosed; P4d's 0.5× threshold and PX1's
premise were set with it in view. Round 5 must commit (or register in the hash-chained evalx registry) every manifest
before any sealed seed is drawn.

**Post-freeze edits.** DESIGN vs frozen copy: §8.1 appended, plus `|`→`\|` escapes (P1c, P3c, P9c) and `|P|`→`#P`,
`|V_b|`→`#V_b` in G3/G4. Wording otherwise identical; §5 unchanged [EMP-ours, diff]. Candidate revisions R1–R4 (§8.1)
were *not* applied. If Round 5 adopts any of them (R1 overlap-conditioned spawning would directly target the refuted
P6e false-spawn control), the affected predictions (P6e, P12a, P3b, P7b, P8c) must be re-registered as new hypotheses
and judged on fresh sealed seeds; dev seeds 0–2 are spent (they are also BENCH's calibration seeds whose numbers set
several thresholds).

**Predictions that cannot count as evidence for REX.**
- *Controls / bounds every learner satisfies:* P2a (Fano bound), P5e (≤ Bayes + 0.02).
- *Predictions of REX's own failure* (a weak implementation satisfies them; they localise where others should win and
  must not be tallied as REX successes): P2b, P4b, P5c (upper half), P5d, P5f, P6a, P8c (lag half), P8d, P9a (first
  half), P9b, P12b, P12c, P12d — 13 of ~40.
- *Predictions about other designs* (untestable unless those designs are built end-to-end; P9a's MECH clause is
  conditional on MECH ≥ 0.8): P1c, P3d, P4c, P6d, P7c, P9a.
- *Dead zones / weak criteria:* P3a predicts gap < 0.05 but is refuted only at > 0.1; P8c "lag 0–0.15" with
  refutation at +0.02 / −0.15; P8e (acq_minus_fresh > 0, refuted only if the CI is entirely ≤ 0 — dev REX +0.059 ±
  0.141 while byte-matched replay is +0.373 ± 0.196 [EMP-ours, re-aggregated]); **P12a** states point-mean refutation
  ("REX < replay − 0.02 at ≥ 2 of 3 budgets") while the protocol says CI-based unless stated — ambiguous. Dev paired
  REX − replay: 256 KiB −0.048 ± 0.058, 1 MiB −0.024 ± 0.102, 4 MiB +0.033 ± 0.092: "refuted" under the point reading,
  inconclusive under the CI reading. Fix the reading before sealed runs.

**Post-freeze dev numbers vs raw files** (`checks/ADV-FAIR_on_REX_devnumbers.{py,out,json}`). All ≈ 55 numbers quoted in
§8.1 re-derive exactly from `out_b/*.json` except two label slips: P4b "novel 0.082" is `extras.novel_comp_mean`
(0.082 ± 0.876; seed 0 = 0.314 > the 0.3 bound), not the pooled `novel_mean` (−0.080); P9a "zero-shot 0.345" is the
DEV novel pool (`novel_dev_zero_shot`), pooled novel_mean 0.315. Neither changes a verdict. Material omissions: E-B4
just-trained acquisition REX 0.122 ± 0.235 vs replay 0.439 ± 0.096; E-B8 h1000 acq_minus_fresh REX +0.059 vs replay
+0.373; E-B6 REX-C on other regimes −0.732 vs replay −0.310.

## 3. Strongest objections (executable)

**O1 — "Byte-matched" is not one accounting, and at B\* = 1 MiB it mostly does not bind.**
`checks/ADV-FAIR_on_REX_accounting.py` + `_summary.py`, `.out`.
- *Check A was not matched, but is cited as if it were.* Raw: REX 654,504 B vs replay 339,576 B on cls (1.93×), 442,456
  vs 267,376 on comp (1.65×). Re-running replay with its buffer enlarged to REX's bytes (2,387 / 2,688 rows): on comp,
  REX − replay = final −0.017 ± 0.031, just-trained −0.183 ± 0.116, min task −0.105 ± 0.077, forgetting −0.026 ±
  0.020 (forgetting 0.007 vs 0.033: 4.7× instead of 5.9×). So C-SYNSIMPLE-3 "matches replay's final R²" and
  C-SYNSIMPLE-10 "at equal persistent bytes … comp 0.007 vs 0.041" are not equal-byte results: the forgetting
  advantage survives, the final / acquisition parity does not. On cls REX keeps +0.252 ± 0.299 final, but REX on cls
  *is* the frozen v0 random-feature readout (gate rejected 20/20 commits), i.e. an RF-ridge result (analytic-rf1024
  0.990 in baselines_sanity), not evidence for the trained encoder.
- *Check B uses two conventions.* REX is charged by the §3 formula (packed A, int16 tag, no stratum / event-index
  arrays, Λ as a vector); replay by measured allocation, including an unused int64 task counter per buffer row. The
  prototype that produced every check-B number actually holds **1.37–1.77×** the bytes it reports (E-B4 REX-0: 1.45 MB
  allocated vs 1.05 MB counted; dense Λ 180 KB, full A, int64 stratum/event arrays, REX-C's fp64 retraction window
  78 KB). The irreducible uncounted state is small (retraction window ≥ 6 KB as raw rows, event indices, CUSUM state),
  so the *formula* is nearly honest; the *experiment* was not run on the formula.
- *The budget binds on only 2 of 8 calib families.* At 1 MiB REX-0's archive and replay's buffer both exceed the whole
  stream on E-B1, E-B3, E-B4, E-B5 history, E-B6, E-B7 (e.g. E-B4: 2,560 rows vs archive 7,391, buffer 7,706); only
  E-B8 h1000 (32,000 rows) and E-B9 (7,200) bind. "Byte-matched" comparisons there are "both store everything"
  comparisons of training procedure, not of memory efficiency. Also G1 ("exact cumulative ridge") holds after a
  commit only when the archive holds every row, i.e. exactly where the budget does not bind.

**O2 — Compute matching cannot trigger as instrumented.** §3 promises a compute-matched replay arm when REX's train
FLOPs exceed replay's by > 1.5×. The prototype's `train_flops` counts encoder steps only (0.29–0.30× replay's), while
measured CPU of the training loop is **0.95×** replay's on E-B4 and **1.90×** on E-B8 h1000 (readout accumulation,
per-event Cholesky, commit re-encoding, LOO). With honest accounting the rule fires on E-B8; as coded it never does.

**O3 — The E-B6 comparator is the weak one; the manifest's discounted ridge matches REX-C's current-regime score.**
DIRECTIVE §25 E-B6 and `experiments/E-B6/MANIFEST.md` (H6b, §6) require discounted ridge; P6b compares only with
replay. `checks/ADV-FAIR_on_REX_discount_eb6.{py,out}`: byte-matched RF ridge (D 352, strict bytes 1.02 MB), γ/λ tuned
on seed 100 over 8 configurations (REX's own tuning budget) → γ 0.995: current-regime final **0.976 ± 0.030** (REX-C
0.970 ± 0.023), mean over phase ends 0.978 ± 0.013 (REX-C 0.967 ± 0.012), sparse 0.978 ± 0.010 (REX-C 0.980), but
savings **−0.62 ± 1.16** (REX-C 0.740 ± 0.142). REX-C's real, surviving advantage on E-B6 is recurrence savings, not
current-regime accuracy; P6b should be restated against discounted ridge.

**O4 — The validation slice is not held out, contradicting the frozen spec and G3's premise.** §1.1 and G3: V
(arrival index ≡ 0 mod 5) is "never used in gradient steps"; §1.3 step 4 trains on *all incoming rows*, and
`checks/rex2.py:303-305` does so. Measured: 512/512 (E-B4) and 6,400/6,400 (E-B8 h1000) V rows received 4 Adam steps at
arrival. With V really held out, E-B8 commits change (16/18/20 → 20/19/22) while finals move ≤ 0.012 (paired
held-out − as-specified: E-B4 −0.005 ± 0.015; E-B8 +0.002 ± 0.004). The as-specified arm reproduces SYN-SIMPLE's raw
finals bit-for-bit (e.g. E-B4 seed 0 0.5770257212611885), so the subclass changes only the V rule. The gate's statistical guarantee (G3) is void as specified; the practical effect is small
at dev scale.

**O5 — "3–10× lower forgetting" is partly lower acquisition.** Forgetting = max(history) − final. On E-B4 REX's
just-trained score is 0.122 vs replay 0.439 (deployment lag: 3 commits in 160 events), so REX's capabilities peak late
and have less to lose; finals are equal (0.609 vs 0.633). The forgetting ratio is meaningful only where acquisition
matches (E-B8 h1000: 0.824 vs 0.853 → forgetting 0.014 vs 0.038 holds). Report retention as final + acquisition +
area-under-retention, not forgetting alone.

**Privileged information.** None found in the learner path: REX never parses x, receives no task ids, boundaries or
evaluator windows, and its gate uses only its own archive. Two declared-protocol items: (a) the REX-0 / REX-C mode is
chosen per family from the evaluator's query protocol (static vs prequential) — a configuration rule with registered
cross-arms (P5d, P6a, P6e), acceptable if REX-C-everywhere (the CAM mode) is also reported; (b) like every learner,
REX's E-B3/E-B4/E-B9 scores include the descriptor / cue / code columns (REPRO-2) — REX predicts failure there anyway.
**Tuning parity:** REX ≤ 8 configurations, BENCH ridge 3 / replay 4, VCEN ≤ 4: harmonise before head-to-heads. In check B
REX was untuned while comparators were tuned (conservative for REX).

## 4. Guarantees that survive, with scope

- **G1** exact cumulative weighted ridge on pinned features: float64 tolerance; exact w.r.t. full history only between
  commits or when the archive holds the whole stream; otherwise HT-approximate after each rebuild [THM-ours as stated].
- **G2** deployed closure bit-identical between commits: bitwise by construction under an identical numerical
  environment; *untested* (no manifest, no `load_state_dict` in the prototype).
- **G3** gate: statistical, optimistic (adaptive reuse) and, as specified, its independence premise is false (O4).
  Not a guarantee.
- **G4** protected set P via KKT: finite set only, float64 tolerance, untested. Nothing off P.
- **G5 / P11a** persistence: untested.

## 5. Minimal decisive experiment (Round 5): REX vs MLP+replay at *binding* matched memory

Families where N ≫ archive: E-B8 h10000 and E-B12 (base E-B4 with n_tasks raised so N ≥ 4× the archive at every
budget), budgets 64 KiB / 256 KiB / 1 MiB; E-B6 calib for REX-C. Bytes = size of the serialized state needed for a
bitwise resume, measured by the evaluator identically for every learner; compute = measured CPU and full FLOPs
(readout, solves, commits). Arms: REX-0, REX-v0 (frozen), MLP+replay byte-matched and (if REX > 1.5× CPU)
compute-matched, RF ridge byte-matched, discounted ridge (E-B6). ≥ 10 sealed seeds, tuning ≤ 4 configs each.
**Success:** at ≥ 2 of 3 budgets, paired REX − replay final_mean CI lower bound > −0.02 **and** forgetting_mean ratio
≤ 0.5 with acquisition ratio ≥ 0.9; on E-B6, REX-C savings − discounted-ridge savings ≥ 0.3 (CI lower > 0) with
current-regime final ≥ discounted − 0.02. **Refutation:** paired CI entirely below −0.02 at ≥ 2 budgets, or the
forgetting advantage vanishes when acquisition is matched.

## 6. Verdict

**Proceed with named changes.** REX is the right reference design and its pre-registration is the stronger of the two
reviewed here (B\*, ≥ 10 seeds, compute-matching rule, explicit failure predictions). Before Phase 5: (1) one byte
convention for all learners (evaluator-measured serialized state); (2) fix the V-slice contradiction (exclude incoming
V rows from gradient steps) and restate G3; (3) count readout/commit FLOPs; (4) add discounted ridge (E-B6) and
byte-matched RF ridge as registered comparators; (5) evaluate where memory binds; (6) relabel C-SYNSIMPLE-3/-10 (comp
was not byte-matched) and stop counting failure predictions as successes. Implement first: REX-0 (readout + gate) —
its forgetting reduction at matched acquisition (E-B8) is the most robust effect; then REX-C, whose savings advantage
survived the discounted-ridge baseline.
