# SYN-VCEN proposed KB entries (format kb/SCHEMA.md; the coordinator merges them; nothing appended to kb/ here)

Source: reviews/R3/SYN-VCEN/DESIGN.md (design + pre-registered predictions, frozen copy PREDICTIONS_FROZEN.md) and
reviews/R3/SYN-VCEN/checks/ (post-registration feasibility checks on this team's own synthetic streams).

## for kb/claims.md

- [C-SYNVCEN-1] Byte break-even of exact evidence vs raw data: a dense per-version statistic over D features costs
  ≈ 4D² bytes. It is cheaper than the raw rows it summarises only after n* ≈ D(D+1)/(2(d+k+2)) rows: 53 at D = 52,
  1,492 at D = 278, 4,529 at D = 512. On E-B4 calib (2,560 samples, 492 KB raw):
  - 18 schema-free per-channel versions at D = 278 cost 5.86 MB;
  - 18 declared per-slot versions at D = 52 cost 246 KB.

  On E-B8 h1000 a declared tensor statistic (D = 2,053; 16.9 MB) exceeds the raw stream (4.9 MB); at h10000 it does
  not (37.9 vs 69.1 MB). "Statistics instead of data" saves memory only on long streams or at small per-version D —
  [THM-ours, arithmetic] DESIGN.md §3.3
- [C-SYNVCEN-2] Any learner that admits feature families active on its past with exact (Case-2) backfill must retain
  the past, so its persistent memory is linear in experiences. Bounded memory together with representational
  expansion is possible only through families certified zero on the historical support (new-region knowledge) or
  through explicitly labelled approximate backfill — [THM-ours, from X1 Prop 3 / C-REPRO1-10] DESIGN.md §3.2, G3.4
- [C-SYNVCEN-3] Region guarantee for new nonlinear knowledge: a family certified zero on the historical envelope box,
  attached as a gated residual to a frozen base, leaves outputs bitwise unchanged (up to the sign of exact zeros) on
  every input in the box, not only on stored samples. In a fixed registry, new learning inside the historical support
  and bitwise retention there are mutually exclusive unless separated by legitimate context. Three outcomes are
  possible per expansion: joint re-solve (revision, no retention guarantee), copy-on-write (old version kept), or
  gated residual (region guarantee, no learning inside the box) — [THM-ours, from RG Lemma Z + Thm 1, Thm 4(e),
  THEORY-R2 C11] DESIGN.md G3.3/G3.4
- [C-SYNVCEN-4] "Do not version what you cannot route": a version that no legitimate inference channel can select
  (query cue separation or stream-history identification within a small fraction of a segment) cannot yield
  end-to-end retention and only fragments evidence. Version admission should require routability — [THM-ours,
  corollary of RI Cor R1.2/R1.3, Thm Q3] DESIGN.md §0, §1.3
- [C-SYNVCEN-5] The NIG log marginal likelihood depends only on the sufficient statistics (S, B, Σy², n). Per-family
  prior precisions (ridge λ) can therefore be re-selected exactly from the statistics at any time, without data. The
  selection inherits the statistics' order invariance: bitwise in canonical/exact-accumulation mode, to tolerance in
  float64 (last-bit grid ties can flip) — [THM-ours, standard conjugate algebra] DESIGN.md §1.4 V0+, G0+.2
- [C-SYNVCEN-6] In a simplified batch-level assignment operator (NIG versions on 64 RFF + affine features, τ = 10,
  persistence 2), a drift alternative that accumulates (discounted shadow, γ 0.98) set against a non-accumulating
  per-batch prior-predictive "new" hypothesis absorbed genuine A/B regime switches in 2/3 seeds: one version instead
  of two, with B's evidence written into A's version. A BOCPD-style "new" (candidates accumulating from each of the
  last 8 batch starts) restored 2/2 versions in 3/3 seeds. With BOCPD-new and without the drift alternative, one seed
  produced a duplicate (3 versions) and the drift stream a chain of up to 3 — [EMP-ours, 3 seeds, synthetic]
  reviews/R3/SYN-VCEN/checks/check1{,b}.json
- [C-SYNVCEN-7] In the same operator, NIG versions with a learned noise posterior made 0 spurious spawns in every arm
  (3 seeds each) on:
  - 2,000 random facts far beyond capacity (69 features);
  - a ×3 noise-scale jump;
  - Student-t(3) noise;
  - a 9,600-sample stationary stream.

  An X3-like rule (prior-predictive "new", no extra hypotheses) matched or beat the elaborate arms on all six
  synthetic streams. Not a frequentist bound; operator-specific — [EMP-ours] checks/check1{,b}.json
- [C-SYNVCEN-8] [HYP] The calibration finding "RF ridge loses late low-energy directions on E-B1" (−0.324) is a
  prior-choice artefact: a fixed λ ∈ {1e-3, 0.1, 10} on RF features without an affine family. It is predicted to
  vanish with an affine family and evidence-optimal per-family priors (P1.1: ≥ 0.90), i.e. it is not a limit of exact
  cumulative evidence — DESIGN.md §5.1 (pre-registered)

## for kb/open_questions.md

- [Q-SYNVCEN-1] BENCH: can E-B5 (and E-B6 cued) declare `x_layout` as E-B3/4/8/9/10 do? Without it, history-level
  regime inference can only be learned from raw columns, and no structured learner can use the history block
  legitimately (DESIGN P5.4)
- [Q-SYNVCEN-2] BENCH: a ≥ 1,000-shift stream with never-recurring regimes, and a recurring-regime stream with slow
  drift. These are the only settings where consolidation (V5) or renewable capacity (V6) could earn their complexity,
  and the current bench has neither (DESIGN NW3/NW4)
- [Q-SYNVCEN-3] EVAL: add "B-RP-L", MLP + replay given the same declared schema as a structured learner (per-slot
  sub-networks, multiplicative descriptor interaction). Without it, gains of structured designs cannot be attributed
  to their learning operator rather than to the declared prior (DESIGN F2, P4.8, P12.3)
- [Q-SYNVCEN-4] THEORY: a frequentist false-spawn bound for a BOCPD-new / robust Student-t assignment operator under
  misspecified noise. THEORY-R2 C1's corrected X3 T4 covers only Bayesian well-specification

## for kb/disagreements.md

- [D-SYNVCEN-1] DIRECTIVE §23 ladder (V0 … V6 as cumulative additions) vs SYN-VCEN: insert a substrate rung V0+
  (structured registry + evidence-optimal priors), because the predicted gains on E-B1/E-B3/E-B8 are substrate
  effects that would otherwise be credited to versioning. Gate V2, V4, V5, V6 by pre-registered criteria; they are
  predicted not to be worth their complexity on the current bench — open; decided by NW1-NW7 (DESIGN §5.13)
- [D-SYNVCEN-2] R2-CAUSAL (C-R2CAUSAL-7: a σ × 3 noise jump spawns a duplicate version in X3, 3/3 seeds) vs SYN-VCEN
  checks (0 duplicates in a simplified NIG operator with learned noise posterior, τ = 10, persistence 2, all arms,
  3 seeds) — open; the failure is operator-specific; re-test X3's and VCEN's operators side by side on E-B6-style
  streams
- [D-SYNVCEN-3] DIRECTIVE §15 six-step protocol (always check reliability and drift before allocating) vs SYN-VCEN §9:
  on synthetic streams the extra hypotheses added no measured benefit. An accumulating drift hypothesis contaminated
  versions (C-SYNVCEN-6). The simplest rule surviving the controls should be the default, with reliability/drift as
  ablations — open
