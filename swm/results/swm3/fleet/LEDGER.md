# Failure ledger of the A40 work (G-numbers; V-numbers are in `investigation/FAILURE_LEDGER.md`)

## G1. Researchers fall off the edge of stability (2026-12-27, family `wide`, widths 48, 192, 512)

- **Seen:** 24 researchers per width, constant step size: single seeds jump between 0.81 and 1.02 from one check to the next; 512 wide is worst. Decay and averaging of weights do not cure it: 4-6 of 32 seeds end at 0.90-1.04.
- **Competing explanations:** (a) meta-gradient noise from 16 problems, (b) single diverged networks dominate the gradient, (c) a dead zone: when early stopping rejects every later state there is no gradient, (d) too large a step size of practice.
- **Test:** gradient norm, share of rejected trainings and written step size for good and bad seeds. Good seeds: norm 0.1-0.4. Bad seeds: 3e7, 1e9 or not a number; written step size at the upper end; start state chosen in 62-75% of trainings against 12-25%. (b) and (c) hold; (d) alone does not explain it (failures at both step sizes); (a) is not needed.
- **Repair and result:** `engine.Guard`; 0 of 64 failed at 256 steps. Median also better (0.807 against 0.814), so the disease cost all seeds something.
- **Open:** which part of the guard matters (ablation `guard`, without the extra loss).

## G2. Wasted GPU time, my own (2026-12-27)

- Two jobs died because a third took their memory; four compiled the same shapes at once on 7.65 processor cores (GPU at 3-18% for about 10 minutes); a shared process kept old problem pools on the device. Repairs: `jobs.py` (declared memory is enforced per job), `together.py` (one compilation for many experiments, one copy of the pools), fillers that sleep while the main job computes.
