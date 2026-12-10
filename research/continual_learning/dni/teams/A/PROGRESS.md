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
