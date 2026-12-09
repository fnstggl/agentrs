# REHAB-C-VERIFY — claim 6: C2 warm-start drift ("directed, not a random walk"; rehab / CAM displacement ~0.47-0.52)

Reviewer code: `code/REHAB-C-VERIFY/indep_c2.py` (does not import `analyze_c2.py` or `camrehab.metrics`); output
`results/cam_rehab/VERIFY-C/indep_c2.json`, log `code/REHAB-C-VERIFY/logs/indep_c2.log`. Input: REHAB-C's raw weight
snapshots `results/cam_rehab/C/CAM-REHAB-C2/<regime>/<arm>/seed<k>/weights/run{0..8}.npz`, DONE cells only (seeds 0-4 per
arm and regime at 06:05Z; seed 5 still queued in REHAB-C's lanes). Builder code read: `cam_rehab/C/scripts/c2_randomwalk.py`,
`analyze_c2.py`, registered rule in `experiments/CAM-REHAB-C2/manifest.json`.

## Verdict: REPRODUCED-WITH-NARROWER-SCOPE

| statistic (sparse regime, cam_live, n = 5) | REHAB-C REPORT | reviewer (own code) |
|---|---|---|
| successive-increment cosine c | +0.27 [+0.24, +0.30] | +0.27 [+0.24, +0.30] [EMP-ours] |
| diffusion ratio R | 2.10 [2.01, 2.18] | 2.10 [2.01, 2.18] [EMP-ours] |
| MSD exponent, as computed by analyze_c2.py (time-averaged over origins) | 1.33 [1.29, 1.38] | 1.33 [1.29, 1.38] |
| MSD exponent, as REGISTERED (single origin theta_1: \|theta_{1+m} - theta_1\|^2, m = 1..6) | not computed | **0.86 [0.70, 1.03] — includes 1** |
| exact sign-flip randomisation test of R (null: symmetric independent increments with the observed lengths, 2^7 patterns; min attainable p = 2/128) | — | p = 0.016, 0.016, 0.016, 0.016, 0.031 (per seed) |
| share of increment energy along theta_{k-1} (radial / weight-decay direction) | — | 0.00 [0.00, 0.00]; \|theta\| grows 62.5 -> 63.7 |
| rehab / cam_live across-warm-start displacement (sparse) | 0.47 [0.43, 0.51] | 0.47 [0.43, 0.51] (stops it: False, as reported) |
| rehab / cam_live displacement (informative) | 0.52 [0.01, 1.04] (n = 4) | 0.55 [0.19, 0.90] (n = 5; one more rehab cell finished since) |

[CODE cam_rehab/C/scripts/analyze_c2.py:40 @ 2a3849285 (unchanged since 6669006ba)] `msd = [np.mean([|th[1+i+m] - th[1+i]|^2 for i in
range(0, K-m)]) for m in lags]` is a time-averaged MSD over all origins; the manifest's refutation text registers
"slope of log mean |theta_{1+m} - theta_1|^2 over m = 1..6" (origin fixed at theta_1; the "mean" can only range over
seeds — the reviewer fits the slope per seed and takes the CI over seeds). With the registered formula the b
condition of the random-walk rule is MET for sparse cam_live (CI includes 1). The registered verdict does not change
(the rule needs c within [-0.2, 0.2] AND R's CI including 1; both fail), so "directed, not a random walk" holds, but the
reported "MSD exponent 1.33" is not the registered statistic. The single-origin version is fragile (informative / rehab
seed 1 gives b_reg = 471 because rehab barely moves after run 1: total across-warm-start displacement 0.99 vs 11-16 in
the other seeds), which is a reason to prefer the time-averaged version — but that is a post-hoc change that should
have been recorded as a deviation.

Additional evidence that the drift is directed and not an artefact [EMP-ours]:
- The model-free sign-flip test rejects the symmetric random walk in every sparse cam_live seed at (or next to) the
  minimum attainable p; informative cam_live p = 0.016-0.047 per seed.
- The direction is not weight-decay shrinkage or norm growth: the radial share of the increments is 0.00 (cos(D_k,
  theta_{k-1}) +0.04 [+0.04, +0.04]); |theta| grows by only ~1 unit over 8 runs while the summed displacement is ~11.5.
- By parameter group (first name component), the sparse-regime across-warm-start displacement energy sits in `heads`
  (0.45, c = 0.46, R = 2.35) and `core` (0.41, c = 0.20, R = 2.06); `trunk` 0.08 (c = 0.02, R = 1.12, close to diffusive).
- In the sparse regime success is impossible by construction, so this directed drift carries zero verified
  information (REHAB-C's capability slope 0.000 [0.000, 0.000]); rehab halves the displacement but its remaining drift
  is MORE directed (c +0.48 [+0.39, +0.57], R 2.92 [2.66, 3.18]).

Scope: n = 5 seeds (0-4, REHAB-C's own); not rerun on fresh seeds (C2 cells cost minutes each and REHAB-C's lanes
still own the C2 queue); the reviewer did not re-derive the U-space (functional) statistics.
