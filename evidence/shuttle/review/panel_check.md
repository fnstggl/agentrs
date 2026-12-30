# Routing pilot replay

The reader matched all 320 recorded trajectories and their grade reports
across two identification engines. The SAT runs made 5,120 paid calls,
costing 40,960 load bits, 20,480 presses and 20,480 returned bits. The
factor runs replayed those acquisitions. Controls and repeated arms
share devices and inputs. These counts measure work, not independent
sample size.

## Evidence checked

* Rebuilt each device, calibration certificate, host response and
  assessment word. Verified the acquisition prefix hashes, paid
  transcripts, opening, uniform stream, fixed design and adaptive menu.
* Tested all 21,872 stored candidate occurrences by direct bit movement
  on the matching 16 or 32 rows. Recovered every 1,024-word proxy
  digest and medoid by summing pairwise Hamming distances, with both
  uniform and type-adjusted masses. Replayed tie order, the installation
  override, unavailable plain candidates and coding.
* Reconstructed graph bytes and read every stored graph through the
  shared D01 parser. An independent vector evaluator checked all binary
  register states and all five input symbols, including the loader.
  One complete framed word per graph also ran through the ordinary VM.
  From these transitions the reader recalibrated the two outputs from
  zero, replayed training and assessment, and recovered 2,058 distinct
  body-score entries across the records. Comparisons include every output
  digest, final bit string, complete-journey count, exact-equivalence
  flag and shortest separating witness. A reachable product traversal
  checks equivalence of deployed and true behavior from all legal loads.
* Completeness flags agree at every paired prefix. Both banks were
  complete for 102 of 160 prefixes at 16 and 156 of 160 at 32, with
  identical mechanism sets in all those comparisons. Both stopped at
  the model limit otherwise. These checks compare the retained witnesses
  and independently built solvers. They supply no standalone proof that
  neither enumeration missed a mechanism.

The additional buyer reader reproduced all 1,200 dispute and 840 adaptive
forecast records, including the selected votes and offers. Dispute
records hold intermediate candidate digests only. This reviewer also
contributed the SAT implementation and reused it to restore those banks.
The check expands ternary prefix trees independently from all 256 loads
to recover all 20,736 predictions per candidate and the selected trial.
There were 561 incomplete intermediate banks and 560 zero-disagreement
fallbacks. These events need not coincide. The logical work was
1,602,478,080 model-step forecasts. Shared prefixes can reduce the
executed work.

For adaptive acquisition the reader independently rebuilt first-press
source possibilities and second-press constraints over permutation
domains, drew from their weighted sizes and ranked sampled models by
remaining errors. It recovered the menu, forecasts and seeded tie
break. On 781 of 840 steps none of the 2,048 samples fitted every
previous reply. These votes are an approximate design heuristic.

## Interpretation

For the two reversal categories pooled over eight groups, the weighted
dispute choice reached 1,540 of 2,048 last bits by SAT and 1,538 by
factorization at 16. A cold 32-row refit kept both results. In fact
no first, uniform-medoid or weighted-medoid arm changed its two output
bits after refitting the frozen graph in either engine. Direct
installation and plain-only fallbacks sometimes changed. Fresh fitting
at 32 with dispute acquisition reached full agreement in both engines,
including exact behavior from every initial load for all 16 changed
cases. This comparison concerns that acquisition policy, solver family
and development split. It establishes no general identification guarantee
or learned improvement.

Checks reconstruct the contents and their consistency. They do not
prove commit time, process isolation, CPU bills or independent collection.
The listed acquisition source hashes matched at inspection. The keys
omit native solver binaries and the factor join source. The summary
field `profiles.cost` counts reported conflicts for SAT and reported
join work for factorization. The units differ. In `changed_weighted`
the two numbers name graph fit size and head refit size.

## Reproduction

From the evidence directory with the original local pilot and score
records and the provisioned SAT package, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest shuttle.review.test_panel_check
python -m shuttle.review.panel_check shuttle/.cache/pilot shuttle/.cache/scores | cmp - shuttle/review/panel_check.json
export PYTHONPATH="$PWD/shuttle/.cache/solver:$PWD"
python -m shuttle.review.panel_buy shuttle/.cache/pilot | cmp - shuttle/review/panel_buy.json
```

The four tests cover latch direction, loading, fixed-code separation and
mutations of replies and graph outputs. The core reader needs NumPy and
the D01 parser. Replaying intermediate SAT banks also depends on the
original backend and search order.
