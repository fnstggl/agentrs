# Failure ledger of the A40 work (G-numbers; V-numbers are in `investigation/FAILURE_LEDGER.md`)

## G1. Researchers fall off the edge of stability (2026-12-27, family `wide`, widths 48, 192, 512)

- **Seen:** 24 researchers per width, constant step size: single seeds jump between 0.81 and 1.02 from one check to the next; 512 wide is worst. Decay and averaging of weights do not cure it: 4-6 of 32 seeds end at 0.90-1.04.
- **Competing explanations:** (a) meta-gradient noise from 16 problems, (b) single diverged networks dominate the gradient, (c) a dead zone: when early stopping rejects every later state there is no gradient, (d) too large a step size of practice.
- **Test:** gradient norm, share of rejected trainings and written step size for good and bad seeds. Good seeds: norm 0.1-0.4. Bad seeds: 3e7, 1e9 or not a number; written step size at the upper end; start state chosen in 62-75% of trainings against 12-25%. (b) and (c) hold; (d) alone does not explain it (failures at both step sizes); (a) is not needed.
- **Repair and result:** `engine.Guard`; 0 of 32 seeds failed at 256 steps, at either step size. Median also better (0.807 against 0.814), so the disease cost all seeds something.
- **Open:** which part of the guard matters (ablation `guard`, without the extra loss).

## G2. Wasted GPU time, my own (2026-12-27)

- Two jobs died because a third took their memory; four compiled the same shapes at once on 7.65 processor cores (GPU at 3-18% for about 10 minutes); a shared process kept old problem pools on the device. Repairs: `jobs.py` (declared memory is enforced per job), `together.py` (one compilation for many experiments, one copy of the pools), fillers that sleep while the main job computes.

## G3. One set of recipients cannot rank editors (2026-12-27)

- **Seen:** the same fixed rule (AdamW 0.005) on the same recipients, streams and problems gave 0.8307 in a batch of 44 recipients and 0.8399 in a batch of 128; AdamW 0.001 gave 0.8619 both times (difference below 0.0001).
- **Cause:** batch shapes change the last bits of matrix products; 32 practice steps near the edge of stability amplify them. Rows inside one batch stay bit-identical (the renamed-ancestor check is not affected), and arms of a lineage share a batch.
- **Consequence:** a single edit has a spread of the size of the effects of interest. The table in RESULTS section 3 is one draw per rule. Repair: every editor group and every fixed rule is judged on 16 sets of recipients with their own streams and problems; lineages are the unit and there are 48 of them.
