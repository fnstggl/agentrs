# Failed ideas and negative results (cumulative; never delete an entry)

Format: `- [F-<id>] <idea> — what happened — what it taught — evidence`. Discovery-mode discards are added here by the
team that ran them, with the LOG.jsonl run ids.

## Carried over from Rounds 1-7 (sessions 1-3)

- [F-R-1] Exact protection of stored probe samples (null-space / GPM-style projection) as retention — exact on the probes,
  held-out old-task error still rises (192/200 runs, ICL-MATH E2; off-probe drift 0.15-0.84) — protecting samples is not
  protecting a function — theory/RETENTION_GUARANTEES.md, REPORT.md §5 Q3.
- [F-R-2] CRISP box certificates — protect input boxes, not capabilities; pool-vs-isolate rule unsolved — reviews/R4.
- [F-R-3] VCEN V1 versioned features — state grew to 3.5-29 MiB; E-B3 "wins" reversed against ridge at matched bytes —
  growth without a useful-growth criterion buys nothing — reviews/R6/REPORT.md.
- [F-R-4] REX commit gate — near coin flip; detector fires on task switches; crashes on E-B9 — reviews/R4, R5.
- [F-R-5] Exact backfill on a fixed feature map (E-B7) — equals joint retraining and still forgets 0.46-1.74 — the limit is
  capacity / representation, not the optimiser — REPORT.md §5 Q1.
- [F-R-6] Label-free mechanism learner without the public layout — E-B4 −0.321 (R5: −1.09) — the learner did not discover
  the slot structure itself — reviews/R5.
- [F-R-7] More confirmation rounds on E-B4 — +0.025 over a layout-given replay; matched by more replay steps, beaten by a
  cue-routed ridge — a confirmation campaign on a toy margin teaches little — reviews/R7/REPORT.md.
- [F-R-8] CAM-type neural parametric learning vs retrieval of the same verified experience — 0/30 Level-6 passes; the
  rehabilitated copy is not better than existing CAM — parametric learning must add something retrieval cannot —
  cam_rehab/INTEGRATION_REPORT.md.
- [F-R-9] Benchmarks whose memory budget never binds — at ≥ 1 MiB replay / kNN held the whole stream on every R5-R7
  family, so "forgetting" barely occurred — benchmarks must bind memory or require feature learning — C-R6-7.

## Session 3 (DNI wave 1)

- [F-J-1] CLE, SkillLearnBench, LifelongAgentBench as Tier-4 benchmarks — rejected: Docker required, missing licences,
  frontier solver / judge dependence, no held-out split separating memorisation from generalisation, SkillLearnBench
  evaluates on its seed instance — published agent-learning benchmarks target frontier models and context learners;
  the lab must build the contextual / parametric separation itself — dni/teams/J/BENCHMARK_AUDIT.md.
- [F-J-2] (prior art, not our run) Weight training from outcome-only serving feedback without an exploration budget —
  ServeLearnBench App. D.5: SFT / GRPO at 14-32B could not obtain successful trajectories — give verified retries or
  demonstrations a cost, and gate on parametric acquisition before comparing to memory — dni/teams/J/DEMO_DESIGN.md.
- [F-I1-1] Syntactic-only refactoring for library learning — misses reuse hidden by commuting / rewritten variants —
  refactor modulo behavioural equivalence — dni/teams/I1/FAILED.md.
- [F-I1-2] Cache prior mass proportional to the number of stored items — dilutes the base grammar, solve rate drops —
  prior mass must track observed reuse (H-I1-2) — dni/teams/I1/FAILED.md.
- [F-I1-3] "Freeze every solution as a macro" (OOPS-style) — strong under exact repetition, below the frozen model under
  nuisance (0.51 vs 0.90 L1) and on unstructured streams (0.33 vs 0.92) — storing everything is not compounding —
  LOG 8b409146e893.
