# Project the existing search onto its best paid fits

This comparator changes a decision at the end of the conventional search.
It receives only the ordered paid prefix. It preserves the candidate
stream, temperatures, acceptances, restart, literal bypass, first overall
minimum, original forecast and deterministic ties. It imports the
conventional search kernels and independently drives their sequence. No
generating model or grading data enters either decision.

The offset is (first reply − 2) modulo 7. Remove that offset before
evaluating a forecast. The search uses an integer loss of four per wrong
reading plus the absolute error, summed over the prefix. The first row of
the choice slate is the running minimum over all candidates, including the
literal and independent restart. The other rows are the 768 terminal
particles in original order, with repeats. Keep only rows matching the
running minimum loss for both decisions. This is the best observed loss
in a bounded search and can exceed zero. A subsequent deployment fits
its own display head.

* **Restricted.** Use the original predictive distribution on the same
  128 simulated longer observations. Each terminal copy has mass
  softmax(log mode weight)[mode] / 256. Maximize expected agreements on
  that distribution over the eligible rows.
* **Conditioned.** Retain only eligible terminal copies in the distribution
  as well. Renormalize their original per-copy weights globally, preserving
  multiplicity. Subtract the largest surviving log weight before
  exponentiation to recover ratios even if the old probabilities rounded
  to zero. The extra first row has no original particle weight. When no
  terminal copy attains the minimum this first row is the only admissible
  answer, and the receipt records a null conditional mode distribution.

Both comparisons round agreement to twelve decimal places and choose the
earliest eligible row on ties. The two graphs share a run. Each can be
charged for that whole run plus separate deployment. Full search includes
one literal, 69,120 proposed candidates, all rejections and 769 × 128
synthetic forecasts, computed once. The literal bypass evaluates one
candidate. Logs count paid and synthetic simulation paths. The
`comparisons` field counts eligible scores examined across the two new
argmax operations. Full timing also includes scoring all rows, hashes
and diagnostics.

## Checks

In ten synthetic fits the original work fields, including all proposal
and forecast digests, matched the reference search exactly on this build.
At 16 both decisions returned the same graph on all five examples.
At 32 the original forecast choice missed the best observed loss three
times, and conditioning changed the restricted graph in three cases.
These are method checks. There is no comparison to fresh jobs here.
The original finite particles and mode weights can be biased. Reweighting
cannot restore an absent terminal program, apart from retaining the one
running minimum among the choices.

The tests also compare 64 small forecasts to direct agreement totals,
check offset controls and exercise a tied, underflowing and empty
conditional support. From the evidence root with the same numerical
libraries as the original experiment run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/carousel
g++ -O3 -std=c++17 -shared -fPIC carousel/motion.cpp -o work/.cache/carousel/motion.so
python -B -m unittest carousel.review.test_extra
python -B -m carousel.review.test_extra --examples | cmp - carousel/review/extra_examples.json
```
