# Team A — progress log (resume from here)

Brief: RQ-A (developmental growth without overwriting), CPUs 48-49 only, files only in dni/teams/A/.

## Status (2026-12-10 ~05:45 UTC) — wave-1 work complete; final report sent to the coordinator
- [x] Reading: preamble, charter, frontier, hypotheses, DIRECTIVE Part 7 §6-13, ROUTING_IMPOSSIBILITY, lit review.
- [x] Literature verified from primary sources (SEMA, LMC+code, MNTDP, LTG, GradMax+code, NORTH*, DEN, HAT+code).
- [x] SYNTHESIS.md — eleven questions per paper, test-time-label table, combinations (a)-(f), evidence, RQ-A answer.
- [x] PROPOSAL_A1.md — CRG (conformal region-gated growth): math, closure, Props 1-3, failure modes, kill tests K1-K8,
      all discovery tables (§7), next steps (§9).
- [x] Code: alab.py (columns, Region v0, CRGD v1-v3 + hybrid trunk, PNN, Single ft/er/er_large/knn), run.py, rec.py,
      summ.py, launch.sh / seq.sh (PIDs in logs/PIDS.txt), test_alab.py (4 invariant tests, pass),
      diag/region_sep.py, diag/cifar_gate_ceiling.py.
- [x] FAILED.md (A-F1..A-F7), PROPOSED_REGISTRY_EDITS.md (H-A1 split, H-A2 refuted, H-F1 split, new H-A3, H-A4).

## Key results (seed 0 unless noted; run ids in LOG.jsonl)
- mix-50: certified CRG-D v2 forgetting 0.002 / integrity bitwise, perm 0.863 (≈ dense-8M+replay 0.850), rot 0.486
  (dense 0.881) -> overall 0.675 vs 0.866. One-class regions (v0), constant alpha (v1), takeover (v3), hybrid all
  documented.
- perm-100: CRG-D v2 0.861 (seed 1: 0.862), forgetting 0.002 / 0.001 vs dense 1.8M + equal-byte replay 0.809.
- CIFAR-100 class-IL: certified gate never opens (0.040); replay 0.144; gate ceiling diagnostic shows the overlap.
- H-A2: no forward transfer from read-only laterals (200 and 1,000 ex/task).

## Open / next
- Interference-triggered growth on a plastic replay trunk (H-A4 v2) — recommended next experiment.
- Equal-TOTAL-params dense baseline on perm-100 (~90 CPU-min) not run.

## Wave 1b (coordinator request after merge 80fde32fd): CPU 48 ONLY (49 is Team B's), ~3 h wall
1. H-F1 missing control: dense MLP width 3730 (16.88M = CRG-D v2 total) + replay 10,000 on perm-100 seed 0
   (logs/perm100_er_total.log, PID in logs/PIDS.txt). Declared > 30 CPU-min (~75).
2. H-A4 (ITG, interference-triggered growth): card HYPOTHESIS_CARD_HA4.md written BEFORE runs. Code: alab.ITG
   (trunk = Single MLP 1000 with replay of trunk-served buffers; candidate update measured on held-out buffer halves;
   revert + certified column if mean drop > delta = 0.02; trunk-served tasks get a gated "trunk pointer" so older
   columns cannot claim them). Smoke (seed 1, 8 tasks) found and fixed: without trunk pointers older columns' gates
   claimed new trunk-served permutations (acq 0.12) — fixed before the seed-0 run.
   Main run: logs/mix100_itg.log (seed 0, 100-task mix, pre-registered config).
   Then: KILLER-T (equal total), KILLER-A (equal active), D-1000, CRG-D v2, fresh on the same stream.
- 06:12 critique received (dni/teams/K/A/CRITIQUE.md). Done: errata §0 in PROPOSAL_A1, §1.5 + correction in SYNTHESIS,
  alpha_eff accounting in code (alab.effective_alpha; run.py reports alpha_eff_sum), NC-route baseline in the harness
  (method ncroute).
- H-A4 ITG (pre-registered) mix-100 s0: 0.746 -> discard (fa5783412c41); FAILED A-F8. Early stop (rule 4): KILLER-T/A
  not run; D-1000 (1.8M, smaller on both axes) = 0.856 (8fc485452cd9), NC-route 0.773 (cfeeda65db5a), fresh 0.873.
- New card HYPOTHESIS_CARD_HA5.md (separability-triggered growth, theta 0.9), written before its run; STG seed 0
  running (logs/mix100_stg.log). NC-route perm-100 s0 0.865 (b2b9e20246d7); s1 running.
- H-F1 control (width 3730) still running, slow because CPU 48 is shared.
- 07:05 STG (H-A5, card written first) mix-100 s0 pointer v2: 0.816 -> discard (597d19959eec); FAILED A-F9.
  Pointer-v1 attempt stopped at task 29 (capture bug suspicion), documented in the card.
- 07:10 critique V8 closed: diag/region_sep.out and diag/cifar_gate_ceiling.out (2 task pairs) saved + recorded
  (a9cd374b3210, 7d0e2242f4b9). NC-route perm-100: s0 0.865 (b2b9e20246d7), s1 0.866 (39899cfb5ad4).
- Remaining: H-F1 equal-total control (width 3730, ~1 min/task alone), expected to finish ~08:15; then report.
- 08:21 H-F1 control done: dense 16.9M + replay on perm-100 s0 = 0.824, forgetting 0.079 (f5160f9b9726, 114 CPU-min).
  All wave-1b runs finished; no Team A process running. Report sent.

## Wave 1b summary
- H-F1 (perm-100, separable): isolated experts (CRG-D 0.861, NC-route 0.865) > dense + replay at equal total params
  (0.824). The certificate is not what wins.
- H-A4 ITG refuted (0.746); H-A5 STG refuted (0.816). Killers: dense 1.8M + replay 0.856, NC-route 0.773 (100-mix).
- Lesson: past-certified one-sided gate chains are not future-proof; label-free routing needs a global comparison.
