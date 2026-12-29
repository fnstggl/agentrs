# A structural alternative to polynomial switch estimation

[Privileged substitutions](retain_source.md) suggest the old switch is a major cause of avoidable error. Do two distinct repairs help? Search for a variable number of changes in slope in the boundary. Separately transfer learned patterns of sparsity and coefficient magnitudes from smooth operations to the two conditional functions. Both mechanisms use only measurements already available. No simulator variables enter the new operator.

## Design before testing

Use fresh source IDs 2100 through 2195. Their ordinary source histories were generated using challenge_history.cjs before this comparison, without reading any test performance on them. New measurement seed 33273001, same four worlds and family weights as [retain](retain_plan.md). Pilot IDs 6, 7 and four handpicked failure histories 1105, 1172, 1175 and 1195 are excluded. All variants retain the original source wiring estimate to isolate the intervention. Each sees the same 128 observations of the switch, including the old procedure's adaptive probes. The smooth part and hierarchy prior use the same previous eight tasks. These are simulated calibrated devices.

* original uses the frozen earlier procedure, including the learned correction law and roster.
* segments replaces the polynomial boundary with a piecewise linear function chosen by residual evidence and complexity penalty. Candidate locations are supplied. The program searches zero to four knots and refines them.
* leaves re-estimates conditional functions under the previously learned prior. The boundary stays fixed.
* full revises both, refining the conditional functions again after the new boundary. This is an interaction, not an additive factorial effect.
* fixed uses full with the original buyer's measurements in their original order.

Same new eight-row prefix. Eight additional distinct measurements from 24. Retain at 1, 2, 4, 8. Cold fit at common 32 including all purchases using the frozen final roster. 96 independent noisy queries per device and condition, shared across variants. All pay for the same number of source and target observations. The segmented model pays additional search. No equal compute claim. Source acquisition can be reproduced with Node 24 by running challenge_history.cjs with each consecutive group of four IDs as arguments from evidence into forkbase_j.jsonl (j from 0 to 23). Then `node hinge_panel.cjs forkbase_j.jsonl > hinge_j.jsonl` and `node hinge_read.cjs > hinge_results.json`.

## Rules

Same 95% paired, stratified, 10,000 draw rule as retain, seed 83751. Positive requires a positive lower bound, separate positive means on both clock families and a positive mean omitting the largest win. Development tests, no multiplicity correction.

Promote the combined method only if it beats original after eight purchases and at cold refit, both live and fixed on related changes, both related families separately positive in mean for live, and the upper harm bound against original is below .005 on misleading and stable for the average over 1/2/4/8, eight and cold. Attribute to geometry only if segments beats original and full beats leaves after eight and cold. Attribute to transfer only if leaves beats original and full beats segments at both. If unsupported, retain the old method. Investigate errors via new held-out cases rather than retuning on this panel.
