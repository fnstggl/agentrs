# Better early experiments change what a later learner can build

[Plan locked before evaluation](sections_plan.md) at 24d912d2c1d8dba6bfe36e3c46dbd290d75644e5. [Implementation](sections.cjs) · [All contrasts](sections_results.json). The [preceding study](lag.md) found that errors in learned components could spoil the choice of a program much later. This test uses no oracle components.

## Mechanism

Each of two component functions gets 128 noisy input-output observations. In the adaptive condition fit an initial response surface to 96. When a split is found, choose four separated lines crossing it, preferring places where the two fitted responses disagree. Buy eight values per line. Each reply votes for the branch whose prediction it more closely matches. Narrow the bracket after each observation. Estimate the line through consistent crossings by median pairwise slope and median intercept, then refit the two polynomials. A batch control uses the same four sections with eight evenly spaced measurements per line. The old estimator uses all 128 points drawn uniformly. The comparison matches label counts. It assumes that the learner can set component inputs.

Use the learned components in the [temporal search](temporal.cjs) with the fixed disagreement buyer. Each recipient has eight settled examples. Choose four of 24 transients sequentially, then serialize one program. Fit the output from scratch on those 12 labels. Separately refit the same program with all 32. Score each on 96 fresh windows. No change to the recipient search language or number of candidates.

## Results

All 96 histories, two recipients each. Mean squared error, lower is better. Exact recovery means the program uses the correct time index for all four inputs, regardless of the rest of its computation.

| Earlier component measurements | Split component error | Exact recovery | 12 labels | Refit at 32 |
|---|---:|---:|---:|---:|
| Uniform | .004667 | 168/192 | .021739 | .017106 |
| Batch | .001990 | 179/192 | .008085 | .007460 |
| Adaptive | .000399 | 182/192 | .005270 | .004966 |
| Adaptive, later purchases fixed to uniform IDs | .000399 | 179/192 | .007019 | .006614 |

Both locked decisions passed. Compared with uniform, the 12-label mean fell 75.8%, a paired gap of .01647 [.00399, .03481]. At the common refit the gap was .01214 [.00381, .02259]. Compared with batch the gaps were .002815 [.000135, .006455] and .002494 [.000038, .005695]. These are pointwise 95% intervals from 10,000 resamples of histories. Holding later purchases fixed preserved the advantage over uniform at both endpoints (.01472 and .01049), but the corresponding contrasts against batch included zero. The experiments support better reusable components in this setting. They do not establish that the learned buyer beat the fixed buyer.

## How fragile is the win?

At 12, adaptive beat uniform in 58 histories, hurt 24 and tied 14. It hurt 58 of the 192 individual recipients. History 101449 supplied 44% of the total advantage. Removing it leaves .00926. Removing the five largest advantages leaves .00243 over uniform and eliminates the average gain over batch. Median history loss fell from .002306 to .001451. Much of the benefit comes from avoiding a few large errors.

In three histories the initial estimate found no split for the second component. In 19 it found a split but no usable slope and retained its earlier 96-point fit despite paying for 128. These 22 histories together averaged .00676 versus .00276 for uniform. This retrospective grouping is diagnostic.

[Changed boundary check](curve_host.cjs), on 16 earlier development histories 100200–100215 only, holds noise and inputs fixed while bending the true boundary. The direct component advantage disappears. Mean uniform vs adaptive is .00506 vs .00033 for a line, .00932 vs .01000 for an arc and .01549 vs .01657 for a wave. The learner always fits a line. These [diagnostics](curve_diagnostic.jsonl) neither include full temporal deployment nor count as another confirmation. General nonlinear transfer remains open.

## Costs and audit

Each history gives each method 256 component examples, shared by two recipients. Own and fixed-ID replays together use 223,948,800 candidate readout evaluations including rejected programs. There were 72,186 surface candidates attempted on 128 rows and 72,186 on 96, with additional local regressions. The host also regenerates the 128-row fits in setup and grading. Summed end-to-end history time was 115.329 seconds in Node 24. Pilots, the changed-boundary diagnostic, design, and independent checks are additional. No equal all-in compute or human-efficiency inference.

Run `python evidence/audit_sections.py` and `node evidence/verify_sections.cjs`. The second check regenerates component fits, independently grades serialized programs and verifies bought replies. Maximum discrepancy across 6,912 checks was below 5e-16. Changing the third response on a pilot moved the fourth probe in adaptive mode, left batch positions unchanged, and restoration recovered the original sequence. A mutated grade was rejected. The acquisition strategy itself was written by the researcher. This result demonstrates a useful intervention, not autonomous algorithm discovery or recursion.
