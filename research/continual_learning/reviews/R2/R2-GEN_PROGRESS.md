# R2-GEN progress (reviewer: generalisation / baseline fairness; CPU 50 since ~21:55, was 47; shared with R2-CAUSAL)

## Done
- Read preamble, README, RECOVERY, STATUS, kb/SCHEMA, BRIEF (+ s2 revision), DIRECTIVE P5 §5 §10 §11 §25 §27
- Read X1 PROPOSAL, APPENDIX_PROOFS, proto (aen.py, aen_growth.py, baselines.py, streams.py, exp1/exp2, dev_tune logs)
- Read H2 PROPOSAL, proto (slotmem.py, exp_general.py, tune_general.py, results summaries)
- Read RET-G Thm 3, baselines_sanity REPORT, src/clr/streams.py

## Key reading notes (to verify by checks)
- X1: AEN-1 receives the TRUE k (=2) of the hidden subspace (exp2.py passes S["k"]) -> privileged hyper-parameter.
- X1: test sets are fresh samples from the SAME blob (never boundary / unvisited regions); 60/100 tasks are revisits.
- X1: MLP baselines got 0 tuning configs (lr 1e-3 fixed); AEN 10 configs, RF ~9; kNN-over-log named but never run.
- X1: never run on lab standard streams (src/clr/streams.py).
- H2: product-key queries are L2-normalised halves of a bias-free random linear map -> addresses are invariant to
  x -> a x (a > 0): the function class is constant along rays (artefact of addressing, not of slot memory).
- H2: PSM just-trained R2 on comp is 0.31 (bitwise) / 0.44 (none) vs analytic 0.81: within-task generalisation
  failure, not only forgetting.

## Planned checks (reviews/R2/checks/)
X1: regions (in-blob/boundary/unseen/global), novelcombo (additive target, joint vs additive views, AGOP),
    stdstreams (AEN-0 on compositional_nonlinear), fairness (kNN-over-log, tuned MLP), admission (existing R).
H2: decomp (joint ridge on PSM features: addressing vs write rule; scale invariance; learned addressing),
    region (protection radius, probe vs fresh retention; learned addressing + bit-identity check).

Running: X1 regions check, then queue reviews/R2/checks/R2-GEN_queue.sh (log R2-GEN_queue.log), CPU 50, one process at a time.

## Update (after first checks)
- DONE X1-a regions (3 seeds): AEN-hat in-blob 0.0125 -> tail 0.063 / unseen 0.085 / hull 0.071; MLP+replay 0.010 -> 0.032/0.027/0.022.
- DONE X1-e admission analysis: log-mode admissions mostly benign (supports X1); zero-mode harmful.
- X1-b novelcombo: seeds done; joint 2-D family ~0.75-1.4 nMSE on novel combos vs additive oracle 0.002, RF 0.29-0.48.
- X1 review: sections 1, 2, 6 drafted. Queue continues: H2 decomp, H2 region x3, X1 stdstream, X1 fairness, H2 region s1,s2.
- DONE H2-a decomp (3 seeds, T=50): ridge-on-PSM-features ceiling 0.430 vs analytic 0.786; seq PSM-none 0.380;
  affine +0.05; causal learned map no gain; oracle learned map 0.688 < analytic. H2 review §2 drafted.
- Running: H2-b region randlin s0 (then learned s0, causal s0, X1 stdstream, X1 fairness, region randlin s1/s2).
- DONE H2-b region seed 0 (randlin, learned, causal): Thm 1 holds (934/934 probes); r50 0.007/0.02; fresh certified 0/1280, 4/1280.
- H2 review: §2 O1-O7, §4, §5, §6 drafted; X1 review: §2-§6 drafted (pending stdstream/fairness/order numbers).
- KB entries drafted: reviews/R2/R2-GEN_KB_ENTRIES.md (C-R2GEN-1..9, Q-R2GEN-1..3, D-R2GEN-1..2).
- X1 stdstream aborted (lam grid edge) -> requeued in queue4 with lam up to 1000.
- Queues: queue.sh (fairness, randlin s1/s2) -> queue2 (X1 order) -> queue3 (learned/causal s1,s2; T=100) -> queue4 (stdstream).
- DONE H2-b randlin seeds 1,2 (consistent); DONE X1-f order/k (G2 fails for AEN-1 system; k leak not inflating).
- Fairness dev (MLP 6 configs) done: tuned MLP does not close AEN worst-task/forgetting gap on dev seed (supports X1).
- Running: queue3 (learned/causal s1,s2; T=100) -> queue4 (X1 stdstream) -> queue5 (fairness resume).
- DONE H2-b all arms x 3 seeds + T=100 (4398/4398 probes bit-identical; Q-H2-1 modest positive). H2 review complete
  except §7 KB copy.
- DONE X1-c stdstream: AEN-0 variants -0.04..0.41 vs analytic 0.786 (held-out -0.39..0.10 vs 0.755).
- Running: X1-d fairness resume (kNN dev, then MLP/kNN seeds 0-2). After it: finalize X1 §2 O5, §3, §6 Q15, KB copies.

## FINAL (all checks done; reviews complete)
- Reviews: R2-GEN_on_X1.md, R2-GEN_on_H2.md (STATUS complete). KB: R2-GEN_KB_ENTRIES.md (C-R2GEN-1..13, Q-R2GEN-1..3, D-R2GEN-1..2).
- Checks (reviews/R2/checks/): X1 regions, novelcombo, stdstream, fairness, admission, order; H2 decomp, region (9 runs T=40 + 2 runs T=100).
- Deviations: X1-a ran on CPU 47 before the lane change (then CPU 50); X1-d fairness used ~43 CPU-min (> 15-min budget;
  kNN distance evaluation), stdstream first attempt aborted (lam grid edge) and rerun with a wider grid; decomp first
  attempt killed after 36 s (inefficiency) and rerun; fairness killed once mid-dev and resumed from its JSON cache.
- Nothing running.
