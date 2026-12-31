# Survey readback

From the evidence root, in the project Python environment with the survey
dependencies available, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/work/.cache/survey-deps:$PWD"
python -B -m unittest survey.review.test_survey_math survey.review.test_survey_records
for name in read_survey read_fields read_deploy read_frontier
do
  python -B -m "survey.review.$name" | cmp - "survey/review/$name.json"
done
```

The ten tests use invented examples, covering all first site/move pairs,
wrap, reset, head ties, charges, counterfeited logs and an exhaustive
three-site consistency check. The four readers use the public archives.
They share NumPy's specified generators. Direct 13×13 circular convolution
replaces the host filter. The smallest absolute margin to the threshold
is about 0.000026. Cumulative displacements and segment indexing give a
separate measurement path. No reader calls the fitting or grading code.

* **Buying.** All 200 tapes and repeat seals agree, including 6,400 orders,
  76,800 replies, 96,000 actions and 122,880 separate fresh values. The
  action totals at 16 and 32 are 240 and 480 per case. The reader checks
  all four Python choices, including the 215,040 Mesh and Adapt options,
  geometry, uncertainty hashes, tie choices and eight Adapt contrasts.
  Rival's pre-reply supports, six acquisition branches and explicit
  contrasts are checked. Its random paths and beam selections are inputs.
  Native coverage counts omit the stationary orders. Each additional
  stationary singleton contributes both a visit and a component, so the
  number of free signs is unchanged.
* **Ambiguity.** The reader derives relative signs per order and reconciles
  common sites. Counts in `read_survey.json` are sums over eight groups
  per law. Both laws fit eight of the 16 structural Mesh prefixes at 16
  and one Lag prefix at 32. Adapt has no such ties by 16. On Strips,
  four Key devices allow Flat and every non-east Key. All eight Strips
  Key tapes also admit fields under both temporal rules. A different
  output under a shared field need not rule out a different field.
* **Nominations.** All 88,400 fixed-library losses and first minima agree.
  Taking the recorded orientations as given, Fourier autocorrelation and
  a dense linear solve reproduce 836 orientation energies to relative
  tolerance 1e−10 and absolute tolerance 1e−9. All 460,800 nonrandom field
  bits agree, with no projection within 1e−10 of zero. Random maps are
  checked at visited sites and against their own field digests. The reader
  checks the supplied Rival law weights' ordering and empirical errors.
  The RNG for fitting, optimization trajectories, native sampler, and
  floating-point estimate digests of interpolated fields are outside scope.
* **Execution.** A separate restricted D01 reader reconstructs the exact
  template bytes and table charges, executes delayed writes, and compares
  outputs with direct motion equations. All 3,600 artifacts pass the
  recorded caps. All 5,600 readouts agree, including paid refits,
  confusion tables, raw and signed hashes and both goal regimes.
  Repeat fit seals cover all five plain archives plus Rival on Rival.
  All frozen scores are unchanged because the stationary readings make
  the correct sign strictly better for these magnitude templates.
* **Ceilings.** On Rival's own tapes the fresh 32 rebuild reaches
  24,310 / 24,576 Lag and 24,426 / 24,576 Run. Even perfect prediction
  could gain at most 1.09 and 0.62 percentage points on those means.
  The original 16 selection at both deadlines yields 21,287 and 20,936.
  The two over-budget checks independently reconstruct the cycle, final
  split, unique behavior, programs and grades. Both get 122,880 / 122,880,
  at 765 or 1,470 actions per case on separate clones.

Commitments establish consistency with the archived chronology. Timing,
peak memory and process separation cannot be independently certified
from archived values. These results describe the development panel.
