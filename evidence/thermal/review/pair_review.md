# Replay of the held paired-edit diagnostic

The reviewer implemented the statistical tempering comparator. This check
covers the editor, its input data and comparisons. It does not independently
attest the tempering algorithm or repeat either expensive comparator search.
The deployed graphs for both comparators are checked as recorded.

The reader imports no study modules. It regenerates the devices, reset tapes,
noise and terminal questions. It reconstructs initialization, 672 single
substitutions, the 32 retained proposals and their features. It verifies
the two analytical rankings and the random ranking. The local checkpoint
option also checks fingerprints and recomputes learned, additive and
untrained scores with separate Torch inference code. Every score digest and
rank matched across 192 cases. The local run checked the full feature and
label arrays of practice episodes 0, 99 and 999 from each history. It did
not retrain the networks or audit all practice arrays.

The reviewed forward path uses the first eight measured tapes, the candidate
graph and the individual substitution simulations. The joint proposals are
ranked before any joint execution. No future utility or hidden plant edge
enters that path. This is a source and data-flow observation. The evaluator
and policy share a process. The archived lock binds choices and graph bytes,
without independently proving time of execution. Search keeps the starting
candidate on ties, which can already include initialization edits.

All 86,016 held pair effects matched, including the four-way identity from
the corresponding integer error sums. The reader checks prefix losses,
choices, exact serialized D01 digests, offset fits, latent terminal questions,
prediction digests and grades by direct recurrence. This does not exercise
the VM runtime. The reconstructed results matched all five panels, four
history summaries, 36 paired contrasts and the terminal interval arithmetic.

| Method | Forced future gain | Searched gain | Best among eight with stay | Prediction MSE |
| --- | ---: | ---: | ---: | ---: |
| Trained on 100 | 0.06021 | 0.05570 | 0.25459 | 0.27184 |
| Trained on 1,000 | 0.05346 | 0.06959 | 0.24327 | 0.32695 |
| Rotated 1,000 | −0.26263 | 0.01131 | 0.17136 | 0.50643 |
| Interaction muted | 0.00438 | 0.04542 | 0.21182 | 0.41016 |
| Superposition | 0.01984 | 0.02124 | 0.24878 | 0.34031 |

The forced gain advantage of 1,000 over rotated returns was positive in all
four histories. The advantages over muted interaction and superposition
were each positive in three histories. More practice reduced mean forced
gain and worsened prediction error while improving the searched choice.
Four histories give little precision. No promotion follows.

The following extra checks use hindsight. Allowing the starting candidate,
the best future gain across all 448 pairs averaged 0.43677. A positive pair
was available in 191 cases. In 136 cases a pair improved future utility
while both components alone failed to improve it. The 1,000-example
network and superposition each forced such a pair five times. The larger
network's top eight offered less hindsight gain than superposition on
average. Those results limit attribution to discovering complementary
edits. Exact integer tie-breaking changes three marginal-only forced picks,
all tied at the exact maximum. Their overall gain moves from −0.02207 to
−0.02239. Superposition keeps all its forced picks.

## Reproduction

From the evidence directory, use the reader path relative to that directory.
The archive-only command verifies decisions from recorded neural ranks and
checks their reported error aggregates. Recomputing those neural scores
requires local checkpoints and Torch. Both runs emit the same compact report.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python thermal/review/pair_review.py | cmp - thermal/review/pair_review.json
python thermal/review/pair_review.py --cache thermal/.cache | cmp - thermal/review/pair_review.json
python thermal/review/test_pair_review.py
```
