# ADV-CAM proposed KB entries (Round 4; the coordinator merges)

Format: kb/SCHEMA.md. Ids C-ADVCAM-n / Q-ADVCAM-n / D-ADVCAM-n. All [EMP-ours] are single-reviewer, synthetic,
CPU 97, not yet independently rerun.

## claims.md

- [C-ADVCAM-1] VMWM's §7 CAM path tests VMWM where S1-S3 hold by construction: REHAB-A's decision world is a
  clr.worlds WorldFamily with 4 typed state variables, 2-d actions and sparse parents, exposes the family label in
  begin_episode and hands the goal as a typed (variable, threshold, direction) vector — [CODE
  cam_rehab/common/camrehab/envs.py:23-26, 59, 88-89, 115] (review reviews/R4/ADV-CAM_on_VMWM.md O1)
- [C-ADVCAM-2] CAM Live's typed data are Quantity(name, value, kind) records with free-form dotted metric keys, mostly
  COUNT/BINARY (also censored TIME_TO_EVENT and CATEGORICAL), emitted only by the tool call that reads them, with
  UNTRUSTED provenance by default; only VerifiedOutcome / verifier-measured OutcomeObservation are signed; actions are
  text ActionSpecs — [CODE cam_live/src/cam_live/contracts.py:98-104, 197-212, 241-249, 390-400, 498-511;
  agent.py:362-405; harness/discord.py:1235-1330 @c8db8c48a]
- [C-ADVCAM-3] On a stationary zero-inflated count stream (p_A = 0.05, exogenous actions, 3,000 steps) SYN-MECH's
  VMWM change-core prototype stays at 1 version with 0 spawns / switches / drift episodes in 5/5 seeds and estimates the
  action effect without bias (0.0097-0.0123 vs 0.0115) — [EMP-ours: ADV-CAM,
  reviews/R4/checks/ADV-CAM_on_VMWM_rare_counts.py/.json]
- [C-ADVCAM-4] The same prototype enters a false drift episode during a stretch of exactly-zero outcomes (CAM's live
  regime) at t = 434 in 5/5 seeds, suspending commits for ~1,600 steps; when an action then starts working (p = 0.10)
  its predicted effect needs 540-777 steps to reach half the truth (1/5 seeds never within 1,000 steps, with 3
  versions and 62 switches), against 15-178 for RLS with forgetting 0.98; cumulative least squares never reaches it
  within 1,000 steps — [EMP-ours: ADV-CAM, same files]
- [C-ADVCAM-5] VMWM per observed transition at CAM-like sizes (measured primitives, 1 thread): REHAB-A world (J = 4,
  F = 37) 1.8-3.5 ms and 0.3-1.2 MB; ~30 typed CAM quantities with a frozen 16-d action code (F = 51) 19-38 ms and
  4-17 MB; the same with raw 768-d action embeddings (F = 801) 76-204 s and 0.9-3.9 GB; 768 latent b coordinates
  ~2-5·10^6 ms and 22-99 GB — [EMP-ours: ADV-CAM timings; THM-ours arithmetic for bytes from SYN-MECH DESIGN §3;
  reviews/R4/checks/ADV-CAM_on_VMWM_cost.py/.json]
- [C-ADVCAM-6] VMWM's dithering (§1.9), identification bonus (§1.10) and full-authority `mech` scorer (§7.3) change
  executed actions; in CAM Live learned values act only through LCL's tilt with alpha from betting tests and
  exploration only through bounded probe/experiment channels with exact logged propensities, which also supply the
  importance weights VMWM's S4 lacks under CAM's LLM policy — [CODE cam_live/src/cam_live/predict/lcl.py:35-56,
  103-104 @c8db8c48a] (review O3)
- [C-ADVCAM-7] CAM Live's pinned source contains a CAM-contract controlled world (LabWorld) with typed count
  quantities, 1 h-3 day outcome delays, a delayed dependency, a noisy TV, an optional mechanism change and a signing
  verifier — a CAM-native test bed for mechanism-world-model assumptions — [CODE
  cam_live/src/cam_live/diagnostics/world.py:1-60, 100-122, 155-174, 325-371 @c8db8c48a]

- [C-ADVCAM-8] On a CAM-like stream of binary verified outcomes (batches of 8, p = 0.03 background), SYN-WILD's own
  CRISP-0b (banded, ReLU-RF 512) and CRISP-0c (sealed, affine) freeze the global block when the first certified batch
  is all zeros: every band term vanishes (rms y = 0, sigma_k^2 at its 1e-12 floor, std y = 0), so eps_k ~ 1e-6 and every
  later batch is pinned; a new working action (p = 0.6) is learned in 2/6 CRISP runs (final p-hat <= 0.20 otherwise)
  vs 3/3 for pooled ridge W0 and 3/3 for forgetting ridge — [EMP-ours: ADV-CAM,
  reviews/R4/checks/ADV-CAM_on_CRISP_cam_stream.py, runs R1_*; CODE reviews/R3/SYN-WILD/checks/crisp0b.py:42, 54-66,
  236; crisp0.py:249-253]
- [C-ADVCAM-9] When the onset happens inside established regions (the working action was tried and failed earlier),
  its successes are CRISP conflict points (|1 - 0.03| > 4 sigma_k) and CRISP-0b / CRISP-0c learn it in 0/6 runs
  (final p-hat <= 0.10, 28-472 conflict points, pinned or anchored in every phase-2 batch), while forgetting ridge does in
  3/3 (13-36 batches) and pooled ridge ranks it first in 3/3 — [EMP-ours: ADV-CAM, runs R2_*]
- [C-ADVCAM-10] CRISP §7.1 puts region boxes in a d_p = 8-16 projection of (b, e_a, e_g) while the head is linear in
  phi_v in R^128; f is then not a function of the box coordinates, so only the sampled grade (G3: "only a monitor")
  exists and its audit points must be stored real inputs (contradicting G6) — [THM-ours, elementary; review
  reviews/R4/ADV-CAM_on_CRISP.md O2]
- [C-ADVCAM-11] CRISP-0/0b's dense evidence layout at CAM sizes (phi_v 128-d, local blocks 129, measured Cholesky
  0.44 s at D = 2,048 and 2.06 s at D = 4,096, 1 thread): 100 local blocks -> D = 13,028 -> ~225 s per quiet batch
  and ~1,400 s per interference batch; goal(768) (x) phi_v -> D = 98,304 -> ~38-46 GB of evidence before any growth;
  explicit excluded-box specs 1.2-18 GB at 10^4 shifts — [EMP-ours: ADV-CAM timings, THM-ours arithmetic;
  reviews/R4/checks/ADV-CAM_on_CRISP_cost.py/.json]
- [C-ADVCAM-12] CAM Live's FastBeliefState is outcome-kind aware (GLM updates for binary, count and censored
  time-to-event outcomes); a Gaussian analytic head (CRISP's CrispHead, VMWM's templates, REHAB-B's NIG head) replacing
  it is a likelihood downgrade for those kinds — [CODE cam_live/src/cam_live/nn/fast.py:704-713, 924-945 @c8db8c48a]

- [C-ADVCAM-13] Under a labelling fault on an established binary capability (truth 0.60, labels flipped to 0 with
  probability rising 0 -> 1), CRISP-0b (RF) followed the corrupted labels exactly as pooled ridge did where it had
  acquired the capability (0.48 -> 0.39, 0.42 -> 0.37; 0-3 certificate violations; seed 1 trace identical to W0), and
  "held" only where it had never acquired it (p-hat 0.02-0.22) — [EMP-ours: ADV-CAM, runs R3_*]

## open_questions.md

- [Q-ADVCAM-1] Does VMWM's C0 (sparse in-degree, recurring versions) hold for CAM-contract typed quantities on
  LabWorld (irregular observation, hours-days delays, counts), and with what pre-registered statistic and threshold?
- [Q-ADVCAM-2] Can the change core keep VMWM's robustness to noise jumps / drift / heavy tails while fixing the false
  drift under exact-zero silence (variance floor, count likelihood) and reaching forgetting-RLS onset latency?

- [Q-ADVCAM-3] With region coordinates = phi_v (128-d boxes, closed-form sup for the linear family), do CAM-like
  capabilities stay box-separable enough that CRISP pools instead of pinning or fragmenting?
- [Q-ADVCAM-4] What kind-aware consistency test and absolute band floor let CRISP keep its sealed-region guarantee
  on binary/count outcomes without freezing under silence or suppressing onsets?

## disagreements.md

- [D-ADVCAM-1] SYN-MECH §7.5: `mech` ≥ `cam_live` + 0.25 and ≥ `parametric` + 0.15 on REHAB-A's world is the
  item-10 test vs ADV-CAM: that contrast is confounded by authority (betting gate withheld +0.55 of cam_live's own
  improvement in REHAB-A A2), omits retrieval (which matched parametric), is under-powered at 5 seeds (paired sd ≈ 0.31)
  and runs in VMWM's own model class — open
- [D-ADVCAM-2] SYN-WILD §7.3: CRISP's region ledger is a persistent lineage-wide retention baseline that can replace
  anchors in the promotion gate vs ADV-CAM: certificates are relative to the last certification (G3), so data that
  pass the kappa*sigma test (any binary label at p near 1/2) re-certify a region; slow destructive revision or labelling
  faults pass every certificate, and REHAB-B's LineageGate (historical best) must stay in front — open
