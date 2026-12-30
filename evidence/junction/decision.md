# Junctions are useful and reconstructible

[Plan fixed before new cases](https://github.com/fnstggl/agentrs/blob/d33f0d660626d33547a0f74d0d0580c7983e95fa/evidence/junction/plan.md). Eight histories, six structural edits and two controls each. This is an internal development veto. Hold G2. Retire circuit screens. Leave E through H untouched.

| Fraction of unseen load settings within 1% | 16 | 32 |
| --- | ---: | ---: |
| Incidence grouping, locked at 16 | 95.522% | 99.999% |
| Pooled restart, same operations | 95.522% | 99.999% |
| Pooled analytic inversion | 95.522% | 99.999% |
| Raw pairs, fresh search | 13.131% | 19.398% |
| Raw pairs, locked | 13.131% | 17.188% |
| Attempted clamp, all 48 retained | 4.780% | 9.198% |
| Restored | 95.522% | 99.999% |

[All layouts, work and paired intervals](summary.txt). 103,897 held-out settings per arm and horizon, weighted equally by case. Only eight history clusters. The measured advantage over both strong controls is exactly zero with paired bootstrap bounds [0,0] at each horizon. This measures equality on these runs, not population equivalence. Rebuilding from just the measurements produced the same VM bytes on 48/48 structural cases. The analytic control gave identical predictions on 48/48, including eight with different VM bytes. Both strong controls also tie when locked at 16. All no-change and sign controls scored 100%. Only 45/48 edits have a separable additive root connection. The other three have a nonlinear root and are unchanged under the attempted cut. They fail the causal requirement. Restoration was exact in every case.

## What the learner built

A supplied search for binary sums of monomials finds a common denominator for three meter readings. The learner groups numerator terms by which readings contain them. This finds an internal coordinate system and then a tree for attaching two new loads. The exported arithmetic uses quantized functions of settings, addition and reciprocal lookups. The host alone has access to wiring. The unquantized symbolic expressions fit all 128 fresh continuous inputs in each case to relative error below 8e-15. This stress test uses the magnitude before readout, outside the integer VM. It does not identify the true internal wiring.

When each term belongs to exactly two readings, let u0, u1, u2 be the three values. Summing and dividing by two counts every term once. Subtracting ui leaves exactly the terms absent from reading i. This is precisely the grouping algorithm on the observed patterns. A missing group gives zero on the line layout. Analytic inversion uses the same fitted meter functions. Both solvers still have to find the attachment. The weak raw control has no subtraction in its final grammar. Beating it establishes the usefulness of the new coordinates within that grammar. All data needed to derive them are in the final log.

## What failed

The frozen live chooser separates predicted responses, then repeatedly selects extremes measured from the population mean. It never conditions the next calibration point on the coverage of the already purchased readings. [Diagnostics](explain.txt) show that in history 6216 on line the VM's uncalibrated relative error stayed below 0.59%. Fitting on outputs from 5.65 to 6.897 produces slope 0.9641 and intercept 0.2024. When applied down to 1.715 the calibrated worst error reached 8.26%. Only 23.79% passed. Refitting the same computation with 16 extra readings recovered 100%. All five imperfect cases were already within 1% before the required head fit. Removing that fit would violate the benchmark. The later gain is readout calibration shared by both restarts.

The inverse control evaluates a zero at the center terminal of a line. [Warnings](main.err) retained. Checked all 8,258,112 inverse tree responses on these layouts with the alternative ab/(a+b). All finite and equal within 1e-12 absolute plus relative tolerance. The first verifier attempt lost tuples on JSON reload. [Trace](audit_v0.err) and partial results retained. The corrected reader converts lists back into tuples before VM reconstruction. No outcomes rerun or replaced.

[Audit](audit.py) replayed 512 forecast-bound purchases after the initial eights, recomputed meter targets from determinants, reconstructed and regraded 960 program scores, checked refits and VM hashes. Same author, shared host draw, candidate replay and compiler. This is not external verification. [117 selected tests passed](tests.log). Records 6210.jsonl through 6217.jsonl contain all outcomes. Live considered 57,248 attachment proposals and rejected 57,184. Its combination count was 220,029,696 against 643,424 at 16 for pooled grouping on the already acquired rows. Search timings have different scopes and exclude common costs. No matched compute or autonomous acquisition claim.

## Research decision

Keep pooled inversion as the cheap incumbent on this domain. Stop circuit tuning. The missing effect is a useful change to the search procedure. A prospective test on a different source should hold the learned primitives, observed rows, memory capacity and total work fixed while replacing only the learned proposal rule with a fresh conventional search using those same primitives. Include a chronological replay as a reproducibility check. A fresh search can always replay a deterministic editor from a complete ordered log at the original cost. The target is an advantage over strong independently specified pooled solvers, never an unrestricted claim against every restart.
