# CLR status (resume here)

Updated by the coordinator only. Read `NEXT_SESSION.md` (when present) and `RECOVERY.md` first. Round structure:
DIRECTIVE Part 2 §3; phase order: DIRECTIVE Part 5 §34; CAM rehabilitation: DIRECTIVE Part 6.

Last update: 2026-12-10 ~04:50 UTC (session 3: DIRECTIVE Part 7 received; DNI wave 1 running).

## Session 1 (2026-12-08 ~09:40–13:13 UTC): Round 1 complete

All 19 Round-1 teams finished. 18 committed (see RECOVERY.md §5 for commits). ARCH-H1 completed its experiments but not
its write-up when the session hit the usage limit; its files were recovered intact and committed in session 2.

## Session 2 (from 2026-12-08 ~21:20 UTC)

CPU lane: **48-55, 96-103 (16 logical CPUs)** — Crucible 6's recovery round (its WORKSTREAMS_R.md, D6-92, 21:33 UTC)
reserves exactly these for CLR and claims 40-47 and 104-111; the session-2 launch lane 44-55/96-111 was cut back at ~22:15 UTC
(agents told, running processes re-pinned).
1 BLAS / torch thread per process unless the team's sub-lane allows more. No GPU.

| id | workstream (Part 5 §7) | brief | writes | CPUs | state |
|---|---|---|---|---|---|
| H1-FIN | A | assemble H1 PROPOSAL.md from the section drafts; merge-ready KB lines | proposals/H1/ | 51 | DONE (proposals/H1/FINAL; 26 draft-vs-data corrections, 61 spot checks; FINALIZATION.md) |
| R2-NUM | B/C | Round 2: X1, H1 (numerical exactness, sufficient statistics, solvers) | reviews/R2/ | 48 | DONE (X1 maths holds, exactness is tolerance not bitwise; H1 theory holds, wording needs tightening) |
| R2-CAP | B/C | Round 2: H1, X2 (capacity, memory/compute complexity) | reviews/R2/ | 49 | DONE (X2 beats baselines at its budget but growth claim overstated: V^4.1, ledger 6.8x at 3,000 tasks; H1 routed store 4.4-63x less efficient than a dict) |
| R2-GEN | B/C | Round 2: X1, H2 (generalisation, unseen combinations, baseline fairness) | reviews/R2/ | 50 | DONE (X1 advantage only on trained regions, no compositional generalisation from discovered views; H2: 88% of gap is the sparse-lookup function class, 0/3,840 fresh inputs certified) |
| R2-ROUTE | B/C | Round 2: X3, H3 (routing, privileged information, conflict, recurrence) | reviews/R2/ | 48 | DONE (X3 headline numbers use oracle context-pure windows; H3 router is a boundary-trained task-id classifier; replay at true matched memory beats kns-ridge-m2) |
| R2-PROT | B/C | Round 2: H2, H3 (protection, dependency closure, integrity) | reviews/R2/ | 49 | DONE (H2 Thm 1 holds but digest misses closure elements; H3 A1 right, "both" projection far more plastic) |
| R2-CAUSAL | B/C | Round 2: X2, X3 (mechanisms, change detection, causal identification) | reviews/R2/ | 49 (from 50) | DONE (X2 forks per block with no memory, greedy promotion misses synergy; X3 stronger: parents truly discovered, but causal only by world construction, 0.93 needs the window (online 0.58-0.85)) |
| THEORY-R2 | B | mathematical claims of all six; routing impossibility (Part 5 §16); forgetting taxonomy (§11) | reviews/R2/, theory/ | 51 | DONE (79 theorem rows: 46 correct, 17 overbroad, 8 wrong, 6 gaps, 4 non-theorems; ROUTING_IMPOSSIBILITY.md, FORGETTING_TAXONOMY.md) |
| E-A1b | A/G | float32 inverse-form RLS factorial (Part 5 §24) | experiments/E-A1b, results/E-A1b | 52-53 | DONE (D-COORD-1 resolved: lambda relative to ||z||^2 (56%) + missing re-symmetrisation (17%, interacting) explain float32 failure; inverse form itself refuted) |
| REPRO-1 | J | independent reproduction: ICL, layer-wise displacement projection, PSM integrity, X1 exactness, H1 claims | reviews/repro/ | 98-99 | DONE (items 1,2,3,4,9 reproduced with builder-code reruns + independent implementations; scopes narrowed) |
| REPRO-2 | J | independent reproduction: X2 toy, X3 recurrence/novel objective, factored worlds, best neural baselines | reviews/repro/ | 100-101 | DONE (items 5-8 reproduced under narrower conditions; privileged-information audit per item) |
| LIT-MATRIX | D | dedupe kb/papers_*.jsonl, literature matrix | kb/ | 54 | DONE (467 deduped papers, 28 repos, lit_matrix.csv) |
| LIT-SYNTH | D | consolidated literature review + targeted gap questions (Part 5 §9) | lit/ | 54 | DONE (lit/CONSOLIDATED_REVIEW.md; 39 new verified papers; D-A-1/D-ICLMATH-3 settled) |
| EVAL-HARDEN | I/J | independent evaluator process, registry, resumable runner, §11 metrics, negative controls | src/clr/evalx/, experiments/ | 55 | DONE (independent evaluator, uid-isolated learner, 12 negative controls detected, EVALX-VALIDATION 24/24 bitwise vs in-process; metrics.py forgetting clipping fix) |
| BENCH | I | E-B1…E-B12 generators + pre-registered manifests | src/clr/bench/, experiments/ | 96-97 | DONE (E-B1..E-B12 generators, 67 tests, manifests registered-design, calibration 335 cells) |
| REHAB-A | K (Part 6) | faithful CAM research baseline, controlled tasks, measurement + ablation suite | cam_rehab/ | 96, 100, 102, 103 | DONE (faithful 316k-param research copy; audit failure modes reproduce; parametric = kNN retrieval in decision usefulness; betting gate withholds +0.55; only the decision path matters in ablations) |
| REHAB-B | K (Part 6) | unified learning operator, evidence-aware updates, persistent analytic head, lineage retention | cam_rehab/ | 97, 101, 103 | DONE (unified operator 0 bypasses / bitwise rollback; info-gating skips 73% at no loss; persisted analytic head; lineage gate 0/24 degraded promoted vs CAM 14/24; fresh-process bitwise) |
| REHAB-C | K (Part 6) | rehabilitated CAM variant (B components in A copy), Stage F usefulness arms, item 10 REX-CAM / VMWM-mech vs existing CAM, warm-start random walk | cam_rehab/C/ | 100-103 | DONE (652 C1 cells + C2; final results/cam_rehab/C/REPORT.md with coordinator post-hoc note; Holm-corrected Level 6: 0/30 neural, 7/16 mech; rehab vs CAM −0.09 markov, n.s. elsewhere; synthesis cam_rehab/INTEGRATION_REPORT.md) |
| REHAB-VERIFY | J | independent rerun of REHAB-A/B headline claims + faithfulness audit | reviews/repro/ | 53, 96 | DONE (A1, B1, B5 reproduced; A2 partial: parametric +0.34 not +0.94, worse than kNN retrieval, gate withholds +0.08 not +0.55; A4 partial; B2 no-loss not established; B4 0/76 degraded admitted but false blocks 2/5 and oracle-capability gate) |
| REHAB-C-VERIFY | J (Part 6) | independent check of REHAB-C claims: goal-parse/planner confound in mech Level-6, re-derivation of Stage F contrasts, leak audit, REX-CAM persistence, C2 drift statistic, C0 specificity | reviews/repro/REHAB-C-VERIFY_*, reviews/repro/code/REHAB-C-VERIFY/, results/cam_rehab/VERIFY-C/, experiments/CAM-REHAB-VC*/ | 96 | DONE (8 claims: 2 reproduced, 6 narrower scope. Mech Level-6 on delayed = goal-parse planner + any dynamics model (ridge matches mech, kNN transitions pass Level 6); on recurring versioned statistics needed (pooled models +0.01); markov mech < kNN. No CAM-type neural learner passes Level 6 (REX fails on 20 fresh seeds). Regime id leaks in eval episode ids (no arm reads them). Operator does not seal ctx/retrieval memories) |
| OBSERVATORY | L | Continual Learning Observatory: static report + dashboard from real artefacts only | observatory/ | 54 | DONE v1 (77 pages, provenance per number; rebuild: PYTHONPATH=src python -m observatory.build) |
| RES-G | G | Components A (versioned feature registry), B (exact local evidence), G (sparse memory); solver study; E-B7, E-B2/E-B12 dev runs | src/clr/components/, results/RES-G/ | 48 | DONE (Components A+B built, exact integer-accumulation mode bitwise order-invariant; solver study; E-B7: certified gated features retain phase 1, exact dense backfill = joint but forgets; routed memory loses to a hash map) |
| RES-F | F | Components D (routing on E-B5/E-B6), E (protected computations integrity), F (constrained nonlinear learner, grad/disp/both projection) | src/clr/routing/, src/clr/protect/, results/RES-F/ | 51 | DONE (both-projection fixes H3 plasticity; E-B3 protected-fresh gap 0.07-1.19, unprotected exact RF ridge best on every split; red team 0 silent outcomes with closure+ledger; Bayesian router 0.982 vs oracle 0.984, label-free) |
| RES-E | E | label-free mechanism discovery, change detection, recurrence; E-B4/E-B6/E-B9/E-B10 levels 1-5 | src/clr/mech/, results/RES-E/ | 98-99 | DONE (label-free MechLearner: robust spawning, E-B6 versions = truth 15/15, E-B4 finds K mechanisms; breaks on context-to-variable assignment (L3), no-cue query routing, L3-L5 control) |
| SYN-VCEN | H | Round 3: VCEN V0-V6 ladder made precise | reviews/R3/SYN-VCEN/ | 52 | DONE (DESIGN.md; predictions frozen sha256 99eeaa6b…; V4-V6 predicted not worth complexity) |
| SYN-MECH | H | Round 3: mechanism-first world model, learned parents/versions, online regime inference | reviews/R3/SYN-MECH/ | 53 | DONE (VMWM design; change-detection check: fixes X3 noise-jump/drift/heavy-tail spawns 5/5 seeds, abrupt detection slower 6-8 steps, refuted P-CD-5) |
| SYN-SIMPLE | H | Round 3: strongest minimal (replay-based) design at matched memory | reviews/R3/SYN-SIMPLE/ | 54 | DONE (REX design; ~40 frozen predictions; dev checks: E-B6 0.970 vs replay 0.743, E-B8 holds; E-B3, E-B7, E-B12 and false-spawn predictions look wrong) |
| SYN-WILD | H | Round 3: fundamentally different operator/representation | reviews/R3/SYN-WILD/ | 49 | DONE (CRISP: certified-region protection, gated local blocks, MDL consolidation; sealed E-B7 bitwise on fresh phase-1 inputs; pool-vs-isolate rule unsolved) |
| ADV-MATH | B (R4) | Round 4: guarantees/proofs of VCEN, VMWM | reviews/R4/ | 49 | DONE (VCEN: proceed V0+ and V1; routability rule heuristic not theorem, G2.3 margin certificate wrong; VMWM: proceed with change core; G4 proof misses its start rule (false alarm 0.40 vs 0.018), G3 bound false, S4 fails for CAM) |
| ADV-EMP | J (R4) | Round 4: executable counterexamples vs REX, CRISP | reviews/R4/ | 50, 55 | DONE (REX proceed with changes: commit gate near coin flip, detector fires on task switches, state_dict incomplete; CRISP proceed only on E-B7/E-B3: protection covers boxes not capability, pool-vs-isolate unsolved) |
| ADV-FAIR | J (R4) | Round 4: pre-registration / budgets / leakage audit of VCEN, REX | reviews/R4/ | 52 | DONE (hashes verified; VCEN: proceed V0+ and V1 only, declared schema carries much of the predicted gain, budgets unmatched; REX: proceed with changes, byte-matching not honest as claimed, savings is its real advantage on E-B6) |
| ADV-CAM | K (R4) | Round 4: implementability and CAM path of VMWM, CRISP | reviews/R4/ | 97 | DONE (both CAM paths not ready: VMWM proceed with changes (silence triggers false drift, no operator, unearned authority); CRISP CAM path rejected as specified (binary zero-heavy outcomes pin the head; certificates not computable in CAM coordinates)) |
| EVAL-P5 | J (R5) | evaluator byte/CPU accounting, baselines, sealed screening manifests, runs + scores every arm, R5 REPORT | src/clr/evalx, src/clr/baselines, results/R5, reviews/R5 | 48-52, 54-55, 97-99 | agent DONE (hand-back); its 10 drive.py workers continue unattended; coordinator finalises. REX-C crashes (IndexError, rex/learner.py:547) on 5 E-B9 sealed cells — reported as candidate failures |
| R6-CONFIRM | J (R6) | Round 6: 10 new paired sealed seeds, baselines at the candidate's measured bytes + 1 MiB, schema-matched baseline (B-RP-L) where a candidate is schema-conditional; E-B4 mech-layout, E-B3 CRISP-schema / V1 / V0+-schema, E-B7 certgate / CRISP, E-B6 ties | reviews/R6/, experiments/R6-*/, results/R6-*/ | 48-52, 54-55, 97-103 (widened 07:50Z) | DONE (880 cells, 0 failed, 20/28 predictions held; E-B4 mech-layout advantage at matched bytes, +0.028 over layout-given replay; E-B3 reversed / tied / post hoc; E-B6, E-B7 equivalent; reviews/R6/REPORT.md) |
| R7-EB4 | J (R7) | Round 7 (session 3, operator "Yes, run E-B4 follow-up"): E-B4 follow-up of Q-R6-1 — 20 new sealed calib seeds vs replayL / knnL / derppL / replayLx (more optimisation); versioned-statistics test routeL (cue-routed exact ridge) vs pooledL; diag-mech-norefit; hard_cue (10 seeds); long stream n_tasks 480 at 1 / 16 MiB (10 seeds); POST HOC R7-DEC-1 re-tune of routeL / replayLx2 confirmed on 20 more sealed seeds | reviews/R7/, experiments/R7-*/, results/R7-*/ | 48-55, 100-103 (12 workers, PIDs in experiments/R7-PLAN/logs/pids.log) | DONE 2026-12-10 ~02:30Z (510 / 510 sealed cells, 0 failed; registered 17 / 26 held, post hoc 7 / 12; R7-DEC-2 added routeL tau 0.8 on hard_cue / long, CPUs 98-99. Calib margin over replayL +0.025 pooled n 50, tied by replayLx/x2, beaten by re-tuned routeL +0.022; archive refits irrelevant; hard_cue: mech beats every layout-given arm +0.031..+0.096; long: mech 8-9 MiB, behind 1 MiB replayL / routeL. reviews/R7/REPORT.md, KB C-R7-1..7, Q-R7-1..3, D-R7-1) |
| DNI | Part 7 | Developmental Neural Intelligence programme (operator DIRECTIVE Part 7, 2026-12-10): charter, frontier, hypothesis registry, discovery harness (dni/lab), wave-1 teams R8 / A / RD / E / D / F / I1 / I2 / J / KS | dni/ | 48-55, 96-103 split per dni/TEAMS.md | RUNNING (wave 1 started ~04:45Z) |
| R8-HARD | J (R8) | Round 8 = Tier-1 diagnostic workstream of DNI (Part 7 §16): Split CIFAR-100, 1,000-task MNIST, frozen-CLIP heads; expandable arms and realistic budgets added | reviews/R8/PLAN.md, dni/teams/R8/ | 100-102 | ENGINEERING (team R8) |
| IMPL-A | H→impl (R5) | implements VCEN V0+/V1 and REX as evalx learners (non-designer, never scores) | src/clr/candidates/{vcen,rex} | 49, 97 | DONE (vcen: build_v0p/build_v1 + schema-labelled + routability-off; rex: repaired build_rex0/build_rexc + faithful _design variants; READY markers; 22 tests) |
| IMPL-B | H→impl (R5) | implements certgate (RES-G certified gated features) and CRISP-lite (design rule + labelled post-hoc 100-nat rule) for E-B7/E-B3 | src/clr/candidates/{certgate,crisp} | 98-99 | DONE (certgate = RES-G certzero reused bitwise; crisp build_design / build_posthoc100 with Round-4 changes; 30 tests; READY) |

Planned next (wave 2): Round 3 synthesis (several designs incl. VCEN), Round 4 adversarial review, V0–V3 prototypes vs
simple alternatives on the hardened evaluator, Observatory (Part 5 §31), CAM-REHAB items 6, 9, 10.

## Accepted findings (carried from session 1; each still needs the independent rerun noted)

- RET-G Thm 3 [THM-ours]: exact joint equivalence does NOT imply per-task output retention when capacity is shared.
- RET-G determinism [EMP-ours]: thread count changes LAPACK solves (≤ 6.1e-15) ⇒ frozen analytic modules must store W.
- 12 nines cannot be certified empirically (≈ 3·10^12 independent representative trials); only by construction.
- AUDIT-1 [EMP-ours]: learned weights had no decision authority in live run 22; 81% of core step length from
  near-zero-information LCL steps; promotion gate blind to forgetting across warm starts.
- AUDIT-2: no learner in the repo has measured retention on genuinely held-out tasks.
- E-A1 [EMP-ours]: float64 incremental ridge exact within tolerance over 2e5 updates (0/84 violations).
- Convergent [THM, THEORY 3.3-3.5, ICL-MATH E1, LIT-B Adam-NSCL, H3 A1]: projecting the FINAL optimiser displacement onto
  each layer's protected-input annihilator preserves protected-sample outputs exactly (exact arithmetic) at any step
  size; nothing is guaranteed off the protected set (ICL-MATH E2: 192/200 runs raise held-out old-task error; H3: worst
  task −13…−35 pts).
- H2 [EMP-ours, needs rerun]: bit-exact protected probes (0/895,063 failures) but generalisation far below analytic.
- H1 [EMP-ours, needs rerun]: exact joint equivalence for all exact variants; capacity = rank ≤ D per output; dense exact
  state Θ(min(ND, D²)); structured (tensor-product) features beat any unstructured D including the kernel limit.

## Compute ledger
Session 1: CPU 48-55, 96-103 (shared, oversubscribed). Session 2: see lane above.
