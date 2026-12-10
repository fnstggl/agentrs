# CLR — scientific report (sessions 2-3)

**Status: FINAL for session 2, 2026-12-09 ~08:30 UTC; Round 7 (session 3, the E-B4 follow-up) folded in
2026-12-10 ~02:45 UTC.** All evidence streams are complete:
- the Round 5 sealed screening (`reviews/R5/REPORT.md`, generated from raw files: 1,005 cells, 1,000 done, 5 failed);
- the Round 6 byte-matched confirmation (`reviews/R6/REPORT.md`: 880 cells, 10 new paired sealed seeds per family,
  0 failed);
- the CAM workstream: REHAB-C's results, REHAB-C-VERIFY and `cam_rehab/INTEGRATION_REPORT.md`;
- the Round 7 E-B4 follow-up (`reviews/R7/REPORT.md`: 510 sealed cells on 60 new paired seeds, 0 failed; 26
  registered predictions plus 12 labelled post hoc).

Evidence tags follow README rule 5. "Sealed" means seeds drawn from a salt outside the repository, never seen by any
learner or tuner and recorded only as commitments. "Byte-matched" means within the same evaluator-measured state
budget in every seed. Intervals are 95 % t-intervals over seeds of paired differences.

## 0. Bottom line

1. **What works, exactly and verifiably:**
   - *Restricted model classes.* A linear readout over fixed or versioned features, trained by cumulative sufficient
     statistics, is exactly joint-equivalent, restart-safe and, with exact accumulation, bitwise order-invariant.
     On the benchmark built for it (E-B1) the exact learners (REX-0, REX-C, VCEN V0+) score **1.000 vs 0.856** for
     the best byte-matched baseline (kNN): paired +0.144 [0.133, 0.154], 5 sealed seeds, within 1 MiB.
     [EMP-ours R5; THM-src/ours]
   - *Protected computations.* Declared protected computations can be made tamper-evident and fail-closed.
     [EMP-ours RES-F]
2. **No candidate beats strong matched baselines in general.**
   - At the 1 MiB budget, the best byte-matched baseline wins or ties every other family:
     - replay on E-B4, E-B5, E-B8 and E-B9;
     - DER++ or replay on E-B12 at every budget;
     - kNN on E-B7;
     - exact ridge on E-B3;
     - discounted ridge on E-B6.
   - Every candidate "win" outside E-B1 comes from an arm that uses more state than the budget (Pareto points, not
     matched):
     - E-B4: the label-free mechanism learner *given the public typed layout* (+0.164, 1.5 MiB);
     - E-B3: CRISP and VCEN *given the declared schema* (+0.07 to +0.09, 2.5-7.9 MB).
   - **Round 6** (10 new sealed seeds; baselines given the candidate's measured bytes; on E-B3 / E-B4 also given the
     same public layout) removed almost all of them:
     - E-B3: all reversed, tied or post hoc. VCEN V0+-schema and V1 are reversed at matched bytes. CRISP-design-schema
       ties ridge at 4 MiB and loses to the layout-given ridge. CRISP-posthoc100-schema (post-hoc rule) ties the
       layout-given ridge.
     - E-B7: certgate is equivalent to kNN.
     - E-B6: V1 and REX-C are equivalent to discounted ridge.
     - **E-B4 is the one surviving advantage outside E-B1.** The mechanism learner beats replay at matched 2 MiB by
       +0.202 [0.172, 0.232], and beats a replay given the same public layout by a small margin, +0.028 [0.016, 0.040].
       The layout alone recovers about 86 % of the gap.
   - **Round 7** (the E-B4 follow-up, 60 new sealed seeds) located that residual margin:
     - It is real (+0.025 [0.021, 0.029] over the layout-given replay, 50 sealed seeds pooled over R6 and R7) but not
       specific to the mechanism learner. The same layout-given replay with 2-4× more optimisation steps ties it, and
       a constant-memory ridge routed by the public cue beats it, +0.022 [0.018, 0.026] (post-hoc threshold). The
       learner's archive-backed refits contribute nothing (equivalent when disabled).
     - It survives, and grows, under a weak cue: there the mechanism learner beats every layout-given baseline tried
       by +0.031 to +0.096 (10 seeds, baselines with calib-tuned settings). Versions discovered from outcomes beat
       versions discovered from the cue alone when the cue is noisy.
     - On a long stream (30,720 rows) its raw archive grows to 8-9 MiB and it falls behind 1 MiB constant-memory
       layout-given baselines (−0.010 to −0.011; −0.013 against plain replay).
3. **Where structure helps:**
   - On E-B4 the mechanism learner with the layout generalises to novel compositions (0.907 vs replay 0.245).
   - On E-B6, versioned learners re-use old regimes when they recur (savings 0.83-0.88 vs discounted ridge −0.47),
     although final current-regime accuracy ties (0.971 vs 0.971).
   - These are real advantages *conditional on given structure*. Without the layout the same mechanism learner
     collapses (E-B4: −0.321, forgetting 1.29).
4. **CAM Live learning (research copy, never deployed):**
   - CAM-type neural learning improves verified returns over its own initial parameters on the informative task, but
     never beats a kNN memory of the same verified experience.
   - The mechanism-library arms beat both, but an independent check (REHAB-C-VERIFY, 20 fresh seeds) narrows why.
     - On the delayed task the gain comes from the planner's hand-coded goal parse: the same planner with a global
       ridge model matches it, and with a memory-only kNN transition store it passes the same test.
     - Only on the recurring task are the versioned mechanism statistics needed, and there all of the margin is on
       the older regime.
     - On markov, mech loses to kNN.
   - See §4.

**Classification (final, session 2):**
- **Reached:** "Exact cumulative learning in restricted model classes" and "Exact protected-computation retention".
- **Holds, but not uniquely:** "Near-zero observed behavioural forgetting in specified environments" holds on E-B7
  at sealed seeds. A plain kNN baseline achieves it as well (forgetting 0.001) with an equal or higher score, so it
  is not a property of any candidate.
- **Not reached:**
  - "outperforms strong matched baselines": only on E-B1, plus, on E-B4 given a public layout, a margin that holds
    only under a weak cue (with a clean cue a layout-given replay with more optimisation ties it and a cue-routed
    ridge beats it; on a long stream it loses at matched memory);
  - "general cumulative intelligence";
  - "genuine parametric learning that improves CAM's decisions".

## 1. What was done (sessions 1-2)

**Session 1 — Round 1 (19 teams):**
- literature A-E;
- audits of CAM Live and other learners;
- first-principles theory;
- ICL mathematics and reproduction;
- retention definitions and a verifier;
- 22 neural baselines;
- causal-world benchmarks;
- six architecture proposals (X1-X3, H1-H3).

**Session 2:**
- **Recovery and catch-up:** recovery (RECOVERY.md); H1 finalised; Round 2 (12 cross-examinations plus a
  79-row theorem audit); independent reproductions REPRO-1 and REPRO-2; E-A1b; consolidated literature (499
  deduplicated papers).
- **Theory:** routing impossibility; a forgetting taxonomy.
- **Infrastructure:** a hardened process-separated evaluator `clr.evalx` v1.4 (sealed seeds, 12+ negative controls,
  evaluator-measured bytes and CPU, hash-chained registry); benchmarks E-B1…E-B12.
- **Research workstreams:** RES-E (mechanisms), RES-F (routing / protection / constrained learning), RES-G (feature
  registry, exact evidence, sparse memory).
- **Design rounds:** Round 3 (VCEN, VMWM, REX, CRISP); Round 4 (adversarial review).
- **Implementations:** IMPL-A (VCEN V0+/V1, REX-0/C) and IMPL-B (certgate, CRISP-lite), by non-designers.
- **Round 5:** EVAL-P5 ran baselines and candidates under one byte rule, with 8 configurations per arm tuned on dev
  seeds. 21 manifests and 273 frozen predictions were registered before any sealed run.
- **Round 6 (R6-CONFIRM):** byte-matched confirmation, 10 new paired sealed seeds, new layout-given baselines.
  6 manifests and 28 frozen predictions were registered before running.
- **CAM Live learning rehabilitation (Part 6):** REHAB-A, REHAB-B, REHAB-VERIFY, REHAB-C.
- **Tooling:** Observatory (`PYTHONPATH=src python -m observatory.build`: 125 pages, 3,678 runs, 0 warnings);
  REPRODUCE.md.

**Session 3:**
- **Round 7 (R7-EB4):** the E-B4 follow-up. Three new layout-given learners
  (`experiments/R7-PLAN/learners/r7lb.py`: a cue-routed exact ridge, its one-route ablation and a layout-given
  DER++), a longer-optimised replay, and an archive-ablated mechanism learner. Run on calib, hard_cue and a 30,720-row
  stream. 26 predictions were frozen before any sealed run; two post-hoc addenda (R7-DEC-1, R7-DEC-2) were frozen
  before their cells ran and are labelled post hoc throughout.
- **Tooling:** Observatory rebuilt (133 pages, 4,396 runs, 0 warnings); REPRODUCE.md regenerated (80 manifests).

## 2. Round 5 sealed screening (5 paired sealed seeds per family)

Source: `reviews/R5/REPORT.md` §0 and §2. "best baseline" = the best byte-matched baseline arm among replay, DER++,
exact RF ridge, discounted ridge and kNN, at 1 MiB. Δ = the best candidate's paired difference.

| family (what it tests) | best baseline | best candidate arm | Δ vs best baseline | candidate bytes | reading |
|---|---|---|---|---|---|
| E-B1 exact compatible learning | kNN 0.856 | REX-0 / REX-C / V0+ 1.000 | **+0.144 [0.133, 0.154]** | ≤ 1 MiB | exact learning wins where its model class is right |
| E-B3 generalisation under protected updates | ridge 0.848 | CRISP-posthoc100-schema 0.941 | +0.094 [0.072, 0.115] | 2.4 MiB, schema given | unmatched; best schema-free matched candidate CRISP-posthoc100 +0.039 [0.031, 0.047] at 1.2 MiB (post-hoc rule, over budget) |
| E-B4 hidden recurring mechanisms | replay 0.764 | mech-layout 0.928 | +0.164 [0.135, 0.192] | 1.5 MiB, layout given | without layout −1.09; VCEN V0+/V1 −0.18 / −0.09 |
| E-B5 contextual conflict | replay 0.687 | REX-0 0.679 | −0.008 [−0.043, 0.028] | ≤ 1 MiB | tie; on the indistinguishable level V1 is within 0.015 of the Bayes bound (VCEN P5.5 held) |
| E-B6 revision and recurrence | discounted ridge 0.979 | V1 0.981 | +0.002 [−0.003, 0.007] | 3.4 MiB | tie on accuracy; versioned savings 0.88 (V1), 0.83 (mech) vs −0.47 |
| E-B7 feature expansion | kNN 0.898 | certgate 0.893 | −0.005 [−0.026, 0.017] | ≤ 1 MiB | tie; CRISP-design forgetting 0.000 but score −0.104 vs kNN |
| E-B8 1,000 shifts | replay 0.937 | V0+-schema 0.921 | −0.016 [−0.027, −0.005] | 11.5 MiB | baseline wins; REX-0 −0.042 matched |
| E-B9 novel causal compositions | replay 0.846 | REX-0 0.796 | −0.050 [−0.065, −0.034] | ≤ 1 MiB | baseline wins; REX-C crashed on 5 of 10 cells |
| E-B12 fixed-memory frontier | DER++/replay (0.65 / 0.86 / 0.94 at 64K / 256K / 1M) | REX-0 (0.34 / 0.70 / 0.89) | −0.31 / −0.16 / −0.05 | matched | baseline dominates the frontier |

Further results:
- **Pre-registered predictions** (273 frozen, `reviews/R5/REPORT.md` §4), as claim-for-design held / refuted / not
  testable:
  - VCEN 8 / 11 / 36;
  - REX 9 / 8 / 13 (+2 held on mean only);
  - CRISP 1 / 6 / 27;
  - RES-E mechanism learner 4 / 2 / 9;
  - VMWM 0 / 0 / 70 (not built).
  "Not testable" mostly means the arm or benchmark level was not in the screening set (V2-V6, E-B2, Round-1 arms).
- **Persistence (E-B11):** every arm restarted bitwise at every restart point (1,000/1,000 cells; save → SIGKILL →
  fresh process → load).
- **Accounting:** the evaluator measured state bytes itself. 45/1,000 cells under-reported their bytes, all of them
  the RES-E mechanism-learner wrapper, so all comparisons use the measured bytes.
- **Level-3 (all five checks):** no arm passes the registered checks in any family except under the post-hoc
  float-noise tolerance (R5-DEC-8, decided after seeing results). Under that tolerance REX-0, REX-C and V0+ pass on
  E-B1 only.

## 3. Round 6 byte-matched confirmation (10 new paired sealed seeds per family)

Source: `reviews/R6/REPORT.md` §1, generated from raw files; `reviews/R6/PLAN.md` was registered before running.
The comparator is R5's best baseline re-sized to the candidate's matched budget: its measured R5 maximum, rounded up
to 2 / 4 / 8 / 16 MiB. "Layout-given" = ridge / replay / kNN given the same public `x_layout` as the candidate
(`experiments/R6-PLAN/learners/r6lb.py`). Verdict rule: advantage if lo > 0, reversed if hi < 0, equivalent if
inside ±0.02.

| family | candidate | vs best baseline @1 MiB | vs best baseline @matched | vs layout-given @matched | verdict |
|---|---|---|---|---|---|
| E-B4 | mech-layout (RES-E MechLearner + public layout) | +0.202 [0.172, 0.232] | +0.202 [0.172, 0.232] (2 MiB) | **+0.028 [0.016, 0.040]** | advantage at matched bytes; small over layout-given replay |
| E-B3 | CRISP-design-schema | +0.067 [0.048, 0.086] | +0.001 [−0.019, 0.022] (4 MiB) | −0.023 [−0.040, −0.005] | advantage only at unmatched bytes |
| E-B3 | CRISP-posthoc100-schema (post-hoc rule) | +0.087 [0.078, 0.095] | +0.021 [0.016, 0.026] (4 MiB) | −0.003 [−0.008, 0.002] | ties the layout-given ridge |
| E-B3 | VCEN V0+-schema | +0.063 [0.054, 0.073] | −0.022 [−0.028, −0.017] (8 MiB) | −0.040 [−0.046, −0.033] | reversed |
| E-B3 | VCEN V1 (schema-free) | +0.051 [0.041, 0.061] | −0.049 [−0.057, −0.042] (16 MiB) | — | reversed |
| E-B7 | certgate | −0.001 [−0.017, 0.014] | same (128 KiB) | n/a | equivalent to kNN |
| E-B7 | CRISP-posthoc100 | −0.137 [−0.192, −0.083] | same (512 KiB) | n/a | reversed (forgetting 0.001) |
| E-B6 | VCEN V1 | +0.007 [0.002, 0.012] | −0.000 [−0.004, 0.004] (4 MiB) | n/a | equivalent |
| E-B6 | REX-C | −0.000 [−0.005, 0.004] | −0.003 [−0.006, 0.001] (4 MiB) | n/a | equivalent |

Further results:
- **Frozen predictions:** 20 of 28 held and 8 were refuted.
- **What a budget actually binds:** at ≥ 1 MiB the replay, DER++ and kNN buffers already hold the entire stream on
  all four families, and network width is capped at 128. Larger budgets therefore only widen ridge.
  - The 1 MiB comparisons are against baselines with complete memory of the stream.
  - E-B12 (64 KiB / 256 KiB) is where memory binds, and there the baselines still dominate (§2).

## 3b. Round 7: where the E-B4 margin comes from (60 new paired sealed seeds)

Source: `reviews/R7/REPORT.md`, generated from raw files; design `reviews/R7/PLAN.md` (registered before running;
post-hoc addenda §8-9). All arms are given the public `x_layout`. "routeL" = sequential clustering of the public cue
(≤ 16 routes) with an exact per-route ridge on [relu-RF(x_j), 1]: constant memory, no change detection, no versions
from outcomes, no archive. Differences are a − mech-layout unless stated.

| setting | comparator | Δ | reading |
|---|---|---|---|
| calib, 2 MiB (n 50 pooled R6+R7) | replay, layout-given, 8 steps (R6) | mech +0.025 [0.021, 0.029] | margin replicates |
| calib, 2 MiB (n 20) | same replay, 16 / 32 steps | −0.005 [−0.012, 0.003] / +0.001 [−0.006, 0.009] | equivalent: more optimisation closes it |
| calib, 2 MiB (n 20) | routeL, threshold re-tuned (post hoc) | **+0.022 [0.018, 0.026]** for routeL | cue-routed exact statistics beat mech |
| calib, 2 MiB (n 20) | routeL, registered threshold (merges two mechanisms on 18/40 dev episodes) | −0.035 [−0.080, 0.010] | inconclusive |
| calib, 2 MiB (n 20) | routeL with one route | −0.915 | the per-route split is what matters |
| calib (n 20) | mech without archive refits | +0.001 [−0.000, 0.003] | equivalent: refits irrelevant |
| hard cue, 2 MiB (n 10) | routeL (both thresholds), replay (8 / 16 steps), kNN, DER++ | mech ahead by +0.031 … +0.096 | **mech wins under a weak cue** |
| long stream, mech 8-9 MiB (n 10) | 1 MiB replay / routeL (layout-given) | −0.011 [−0.019, −0.003] / −0.010 [−0.017, −0.002] for mech | archive grows; constant-memory baselines win |

Further results:
- **Frozen predictions:** 17 of 26 held, 9 refuted (routeL beating mech at the registered threshold; more replay
  steps not mattering; the weak cue removing mech's margin; buffer size not mattering on the long stream). Post hoc:
  7 of 12 held.
- **Mechanism (dev seeds only, exploratory):** routeL's quality depends on whether two mechanisms' cue clusters
  merge. Under the weak cue (cue noise 0.35, Bayes ceiling 0.750) a tighter threshold splits noisy clusters and
  scores worse (0.653 vs 0.677). The mechanism learner, which assigns training rows to versions by their outcomes,
  reaches 0.708.
- **Binding budget:** at 1 MiB (≈ a quarter of the 30,720-row stream) replay and routeL are equivalent; a 16× larger
  buffer adds +0.003 (replay) and +0.011 (kNN).

## 4. CAM Live learning rehabilitation (Part 6; research copy at 316 k parameters, never deployed)

- **REHAB-A** built a faithful CPU-scale research copy (`cam_rehab/common/camlive_c8db8c48a`, byte-identical CAM
  blobs) and reproduced the audit's failure modes [EMP-ours, reproduced by REHAB-VERIFY]:
  - per-decision steps make up 86 % of step length;
  - authority stays at 0;
  - the promotion gate misses warm-start degradation.
- **REHAB-B** built:
  - a unified learning operator over every write path (bitwise; it missed the Python RNG and the train/eval flag,
    both fixed in REHAB-C);
  - information-gated updates;
  - a versioned analytic head;
  - a lineage gate (an oracle-capability gate, 2/5 false blocks);
  - fresh-process persistence (bitwise).
- **REHAB-C (final; 652 registered cells)**, with held-out verified returns, paired, family label withheld; n = 20
  on markov / recurring / delayed and n = 10 on silent_rare and CAM's own LabWorld:
  - *Existing CAM's learned parameters vs its initial state:* markov +0.42 [0.29, 0.55], LabWorld +0.30 (both > 0).
    On recurring, delayed and silent_rare they make no significant difference.
  - *kNN retrieval over the same verified experience vs existing CAM (executed):* markov +0.21 [0.10, 0.31],
    recurring +0.12 (both > 0); elsewhere n.s.
  - *Level 6 (beats both its initial parameters and kNN):* with a Holm correction, 0 of 30 CAM-type neural (task,
    arm, policy) combinations pass. The one uncorrected pass (silent_rare, rehab, full-authority counterfactual,
    n = 10) has Holm p 0.69 (`results/cam_rehab/C/CAM-REHAB-C1/LEVEL6_HOLM.md`, post hoc).
  - *Rehabilitated CAM vs existing CAM:* −0.09 (< 0) on markov and n.s. elsewhere. No component changes returns:
    - analytic head enabled vs disabled: n.s. on every task;
    - operator + information gate + lineage gate: n.s.
  - *REX-CAM (item 10):* not refuted against existing CAM. Its decisions survive archive deletion and a hard-kill
    fresh-process reload bitwise in 86/86 cells.
  - *Mechanism-library arms (RES-E MechLearner + a planner):* beat both their reset state and kNN on recurring
    (+0.18 [0.04, 0.32]) and delayed (+0.31 [0.22, 0.41]). The planner is handed the goal's reward function by
    parsing the public goal vector, which CAM's learners must learn from outcomes.
    - *REHAB-C-VERIFY's independent check* (registered CAM-REHAB-VC1/VC2, 20 fresh seeds) reproduced the numbers:
      mech − kNN +0.25 [0.13, 0.37] / +0.40 [0.23, 0.57]. It narrowed what they mean, using mech's own planner with
      only the world model swapped. Note also that "mech_reset" is a uniform-random policy.
    - *Delayed:* a global linear ridge matches mech, +0.01 [−0.06, 0.08]. A memory-only kNN transition store passes
      REHAB-C's Level-6 test itself. The gain is the goal parse plus planner.
    - *Recurring:* pooled models gain nothing over kNN (+0.01), so the versioned statistics are needed. Exploratory
      VC3 puts all of the margin on the older regime: +0.39 [0.25, 0.53] over a recency-window ridge.
    - *Markov:* mech − kNN is −0.16 [−0.24, −0.07].
    - *Leaks:* evaluation episode ids encode the hidden regime, and the training regime is decodable from the episode
      counter. No arm reads them, but REHAB-C's leak test missed them.
    - *Operator gaps:* the operator does not seal the context or retrieval memories, the store records, the archive
      or the model_init flag.
  - *Warm-start drift:* existing CAM's parameter drift across warm starts is directed, not a random walk, with a
    capability slope of 0.000 per run in the sparse regime. The rehabilitated copy moves 0.47 [0.44, 0.50] as far,
    which just misses the registered "stops it" criterion.
  - *Synthesis by stage and item:* `cam_rehab/INTEGRATION_REPORT.md`.

## 5. Answers to the fourteen verdict questions (DIRECTIVE Part 5 §35)

1. **Which categories of forgetting have been eliminated?**
   - *Optimisation-induced forgetting relative to the joint objective*, for models linear in their parameters over
     fixed or versioned features. Cumulative statistics reproduce joint ridge [THM; E-A1 0/84 violations; REPRO-1
     ≤ 7.2e-13]. This is bitwise with exact accumulation and a tolerance in float64. On sealed E-B1 the exact
     learners' forgetting is 0.000 at 1.000 accuracy.
   - *Silent corruption of declared protected computations*, given a checksummed closure plus an out-of-band
     ledger: 0 silent outcomes over every attack [RES-F].
   - *Loss across process restarts*: 1,000/1,000 sealed cells bitwise.
   - **Not eliminated:**
     - capacity interference: on E-B7, exact backfill equals joint retraining and still forgets 0.46-1.74, and
       every exact learner forgets 0.70-1.09 at sealed seeds;
     - representation drift;
     - routing-induced forgetting between indistinguishable regimes (impossible, theory/ROUTING_IMPOSSIBILITY.md;
       on E-B4 nocue the Bayes bound is 0.189 and the best learners only reach it);
     - forgetting off protected sample sets.
2. **Which guarantees are mathematically established?**
   - joint equivalence of additive sufficient statistics (X1 Thm 1, scope broader than claimed);
   - exact protected-sample preservation by projecting the final optimiser displacement, for SGD, momentum, Adam
     and AdamW;
   - bitwise invariance of a protected computation with an unchanged closure;
   - bitwise retention on certified-zero gated regions;
   - routing impossibility with quantitative bounds.

   THEORY-R2 found 8 of 79 stated guarantees wrong and 17 overbroad; Round 4 found more in VCEN and VMWM.
3. **Which hold only on finite protected sample sets?** All projection protection: off-probe drift 0.15-0.84.
   H2-style slot protection. CRISP box certificates, which protect boxes, not capabilities.
4. **Which capabilities generalise to unseen instances?**
   - Novel compositions, when the structure is given: E-B4 mech-layout scores 0.907 on novel compositions vs replay
     0.245 (sealed). In Round 6 a replay given the same public layout recovered about 86 % of mech-layout's overall
     margin, leaving +0.028. In Round 7 the cue-routed ridge (0.922) and the longer-optimised layout-given replay
     (0.900) match or exceed mech-layout (0.895) on novel compositions too.
   - Fresh old-task inputs under certified gating on E-B7, and CRISP-design with 0.000 forgetting on fresh inputs
     (sealed); but kNN retains as well.
   - Without the descriptor or layout every learner fails on compositional streams.
5. **Can it keep learning after prolonged training?**
   - Over 1,000 shifts (E-B8, sealed) replay keeps 0.937. The candidates keep 0.69-0.92 and none exceeds replay.
   - The exact learners' late acquisition stays at fresh level (E-B1).
   - CAM's research copy keeps functional plasticity.
   - 10,000-shift candidate runs were not done.
6. **Can it discover reusable nonlinear representations?** Not demonstrated.
7. **Can it infer mechanisms without privileged identities?** Partly.
   - Label-free version recovery works on E-B6: current-regime accuracy tied with the best baseline, with large
     recurrence savings.
   - Mechanism identification on E-B4 needs the public typed layout: with it 0.928, without it −0.321. With the layout
     it keeps a small margin over a layout-given replay at matched bytes (+0.028 [0.016, 0.040], Round 6).
   - Round 7: with a clean cue, clustering the public cue alone (routeL) identifies the mechanisms as well or better
     (+0.022 over mech-layout). With a noisy cue, inferring versions from outcomes is better than clustering the cue
     (mech-layout +0.031 to +0.054 over routeL): the one place where outcome-based mechanism inference earned a
     margin over every equally informed baseline tried.
   - It fails when there is no cue (the Bayes bound).
8. **Contradictory and changing mechanisms?** Versioned learners re-use recurring regimes (savings 0.83-0.88) where
   averaging and discounting cannot. Indistinguishable regimes stay impossible.
9. **Does growth track mechanisms rather than experiences?**
   - On E-B6 the version count equalled the truth: 3 ± 1 per slot in 5/5 seeds (VCEN P6.2 held).
   - Elsewhere VCEN's versions per slot ran 3-5 where 1 was predicted (P1.3 refuted), and V1's state grew to 3.5-29
     MiB.
   - Mixed.
10. **Does knowledge survive complete restarts?** Yes, bitwise, for every arm (§2).
11. **Does it improve CAM's actual decisions?** Not established for neural parametric learning.
    - It beats CAM's initial parameters where outcomes are informative (markov, CAM's own LabWorld), but never beats
      verified-experience retrieval: 0/30 Holm-corrected Level-6 passes. This was re-derived independently, and REX
      fails on 20 fresh seeds.
    - The rehabilitated CAM is not better than existing CAM (markov −0.09).
    - A mechanism library plus planner beats retrieval on history-dependent tasks.
    - Independent controls show that on the delayed task this is the hand-coded goal parse, not learning.
    - Learned versioned mechanism statistics are needed only where old regimes recur (§4).
    - Nothing was deployed.
12. **Does it outperform strong matched baselines?**
    - On E-B1, the exact-compatible family: +0.144.
    - On E-B4, given the public layout: +0.202 over replay at matched bytes, +0.025 (n 50) over a replay given the
      same layout. Round 7 removed the clean-cue part: that replay with more optimisation ties it, and a
      constant-memory cue-routed ridge beats it (+0.022). What remains is the weak-cue setting (+0.031 to +0.096 over
      every layout-given baseline, 10 seeds). On a long stream it loses to 1 MiB baselines while using 8-9 MiB.
    - Everywhere else the candidate ties or loses at matched bytes and matched structure (Round 6: E-B3 reversed /
      tied, E-B6 and E-B7 equivalent; Round 5: E-B5, E-B8, E-B9 and E-B12 lost or tied).
13. **Fundamental limitations remaining:**
    - protection vs generalisation;
    - the pool-vs-isolate rule (unsolved);
    - routing bounded by the information available;
    - structure must be given (layout or schema) for the mechanism and compositional wins;
    - the candidates' state growth (3.5-240 MiB unsized; mech-layout's raw archive reaches 8-9 MiB at 30,720 rows);
    - no demonstrated nonlinear representation learning without an archive or drift.
14. **Strongest defensible claim:** within restricted model classes, cumulative learning is exactly joint-equivalent,
    bitwise-restartable, and beats strong matched baselines on the benchmark where that class is correct.
    Mechanism-versioned learners add recurrence savings, and given a public typed layout and a noisy cue they beat
    equally informed baselines at equal memory (E-B4 hard_cue, +0.031 or more, 10 sealed seeds). With a clean cue, an
    exact ridge routed by the cue does as well or better with constant memory (Round 7). Outside these conditions,
    simple replay and retrieval remain as good or better at equal memory and equal information.

## 6. Threats to validity

- **Seeds.** 5 sealed seeds per family in Round 5; 10 new ones in Round 6 for the families where a candidate won or
  tied; 60 new ones in Round 7 for E-B4 only (calib 20 + 20, hard_cue 10, long 10).
- **Round 7 tuning.** The registered routeL threshold was chosen on 2 dev seeds and merged mechanisms; the re-tuned
  threshold (10 dev seeds) and the 32-step replay are post hoc (R7-DEC-1 / -2, labelled). Every hard_cue and long
  arm used its calib selection, mech-layout included; a hard_cue-tuned baseline might narrow the weak-cue margin.
- **Budgets mostly do not bind.** At ≥ 1 MiB the replay and kNN buffers already hold the entire stream on the
  screening families. "Byte-matched" there means "baselines with full memory"; only E-B12 tests a binding budget.
- **Benchmark artefacts flagged by the evaluator:**
  - E-B3 cells carry `privileged_context_in_x` for every arm, the same for all;
  - E-B7 sealed seed 0 shares one row between training and the sealed split, again for all arms (`train_eval_overlap`);
  - VCEN on E-B3 / E-B6 is flagged `routing_impure`.
- **Tuning.** One dev tuning seed per family, 8 configurations per arm, the same for all arms.
- **CPU-scale benchmarks.** The CAM research copy has 316 k parameters vs 85.6 M live.
- **Post-hoc choices.** R5-DEC-8 (trend tolerance) and the CRISP post-hoc 100-nat rule are labelled wherever used.
- **Builder and evaluator separation.** The evaluator was written by a team that also wrote baselines (EVAL-P5);
  candidates were implemented by non-designers. Reproductions REPRO-1, REPRO-2 and REHAB-VERIFY were independent.
  REHAB-C's claims were independently reviewed (REHAB-C-VERIFY: 2 reproduced, 6 with narrower scope).

## 7. Where to look

- Round digests: reviews/R2/SUMMARY.md, reviews/R4/SUMMARY.md; Round 5: reviews/R5/REPORT.md, PLAN.md,
  DECISIONS.md; Round 6: reviews/R6/REPORT.md, PLAN.md; Round 7: reviews/R7/REPORT.md, PLAN.md, KB_ENTRIES.md.
- CAM: cam_rehab/INTEGRATION_REPORT.md (start here); results/cam_rehab/C/REPORT.md; cam_rehab/A|B/RESULTS.md;
  reviews/repro/REHAB-VERIFY_INDEX.md; reviews/repro/REHAB-C-VERIFY_INDEX.md.
- Knowledge base: kb/claims.md, kb/disagreements.md, kb/open_questions.md.
- Status: STATUS.md; resume: NEXT_SESSION.md; reproduce: REPRODUCE.md.
- Observatory: `PYTHONPATH=src python -m observatory.build`, then observatory/site/index.html.
