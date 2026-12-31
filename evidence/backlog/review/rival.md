# Full gain census and one-type adaptive control

This conventional method was designed using the public laws. It has no learned
weights, device identifiers or scoring inputs. The solver accepts mixed tapes.
The buyer uses only single-type orders and keeps the observed prefix.

## Historical fault and repair

The original source `rival.cpp` reused a conditional entropy accumulator across
17 direction scripts. The response probability tables were overwritten correctly.
The first script's information gain was correct. Later scripts subtracted all
earlier conditional entropies, so the original was effectively restricted to
script zero, twelve positive directions, with adaptive type selection.

This restriction follows for **every** paid prefix. The script value before any
stale subtraction is at most log₂(10) + .35 × 5 + 2 × .5 < 6.072. The compressed
reply law has ten labels, the zero predictor bounds median error by five, and
minority probability is at most one half. For any dynamic label the conditional
entropy of the whole order is at least
1 + H₂(.3) + H₂(.2) + 9 H₂(.1) > 6.82 bits. The first three queue depths bound
the largest possible magnitudes by zero, four and six. Subsequent magnitudes
are at most eight. A static label gives 12 H₂(.25), even higher. Thus all
later scripts received strictly negative scores, whereas the correct script
zero value is nonnegative.

`rival_reset.patch` zeroes each conditional entropy before computing it.
The correction leaves the inference code unchanged. Both competitors and both
sets of synthetic observations are retained. The original selected-action
tests could not expose this problem because script zero's calculation is
correct. The regression now examines **all** candidate scores.

## Inference

Absorb orientation into signed effective gains. Type one is then ±2 and
all other nonzero types have independent gain values −2, −1, 1, 2. For a fixed
law every previously stored job index and direction is known from the paid
requests and outcomes. Hence every conditional likelihood factor depends on
at most three gains. This conditioning uses the actual intervening responses.
We multiply likelihoods relative to independent fair bits, using one plus the
product of observed sign, direction and signed queue level divided by ten.
All worlds have positive probability. In units of one signed dynamic assignment
the prior weights are 2 × 4¹² for each constant and 4¹²/13 for each signed Stripe.

For each law and sign split the twelve unknown gains into eight plus four.
A factor touching zero, one or two of the last four goes into an array indexed
by the first eight and the values of the touched digits. A factor touching
three has no remaining prefix input, and goes in a separate suffix table.
Thus 1 + 4 × 4 + 6 × 16 columns of length 65,536 and one 256-entry table suffice.
Form products in blocks of 128 prefixes and enumerate 67,108,864 complete
dynamic assignments plus 28 controls. Store prefix sums, the peak and exact
marginal totals up to rounding. The sample stage stratifies over prefix masses,
then restores the selected prefixes' conditional suffix laws. A full-fit
receipt's `mass`, `orientation`, and `effective` are full-enumeration quantities.
The last contains marginal masses for types 2..13 conditional on either dynamic
law. The reported MAP orientation is that of the source hypothesis. Its program
already embeds orientation in dynamic loads. All programs refit a likelihood
head independently.

## Forecast decision

Simulate 8,192 fresh 24-step trajectories from those posterior draws using
independent random uniform requests. A trajectory follows its sampled host
responses, never a candidate's predictions. Shuffle the draws, use 2,048
trajectories for proposal construction and 6,144 for selection. Include the
peak, zero and static programs. If any dynamic draw occurs, seed both canonical
wirings from effective gain medians, rounded means, and the peak when dynamic.
Test twelve readouts and up to four exact one-coordinate sweeps with the other
loads held fixed. Repeated contributions of the same input are combined before
an edit. From the best each time, perform two rounds of legal one-source
substitutions and nearby readouts with coefficient L1 norm at most four. Refit
loads on the four best proposals from each round. Calibration factors the
integer likelihood ratio into prime powers, with positive sign at equality.

Score the peak, neutral, all static keys and up to 32 additional ranked graphs
in the selection sample. The simulation scores (`optimization`, `estimate`, and
`map.estimate`) are approximate and the selected estimate can be optimistic.
The search does not optimize over all legal graphs or a later sign refit. No
simulation draws are physical measurements. All selection and simulation counts
are in the work receipt.

## Acquisition

The mandatory openings are followed by one order per previously unused type
until all thirteen nonzero types are covered. The final seventeen decisions are
unrestricted among these types. For these one-type orders, conditional on law,
the signed effective gain posterior factors by type. The two orientations at
type one account for its known magnitude. A prospective type's reply distribution
depends only on the law and its gain, or on its signed static response. This gives
eight dynamic and two static local labels.

The corrected method enumerates all 4,096 output sequences per candidate using
the actual branch responses. It scores 5,304 candidate words over 30 adaptive
orders. The heuristic adds information gain in bits, .35 times expected reduction
in absolute posterior-median error of the local label value, and twice expected
reduction in the smaller unconditional mass of the two dynamic laws. The latter
is the expected reduction in the error of choosing between dynamic laws, weighted
by posterior dynamic mass. The label values use the signed effective gain for
a dynamic case or ±5 for a control. This is a one-order objective. It does not
prove optimality for the eventual forecast. Pre-reply commitments hash compact
JSON of preceding words, preceding answers and the chosen word. The score digest
covers the script-major 17 by 13 by four score array, including skipped candidates.

## Reproduction and limitations

From the evidence directory, keep both libraries separate. If only the patch
is present, apply it to an output copy of the original source.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/backlog
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC backlog/review/rival.cpp -o work/.cache/backlog/rival.so
patch -o work/.cache/backlog/rival_reset.cpp backlog/review/rival.cpp < backlog/review/rival_reset.patch
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC work/.cache/backlog/rival_reset.cpp -o work/.cache/backlog/reset.so
python -B -m unittest backlog.review.test_rival
python -B -m backlog.review.rival_regression
python -B -m backlog.review.rival_check
BACKLOG_RIVAL_LIB=work/.cache/backlog/reset.so python -B -m backlog.review.rival_check
```

`BACKLOG_RIVAL_LIB` selects the ordinary binding. In the regression it selects
the historical library and `BACKLOG_RESET_LIB` selects the corrected one.
An independent five-active-type reduction checks the posterior against direct
enumeration, including interactions across the eight/four boundary. Other tests
check the conditional buyer values, one-type posterior against the full solver,
head behavior and validation. On two diagnostic prefixes all 442 corrected
score vectors matched independent integration within 1.4 × 10⁻¹³. The original
matched the accumulated-error formula and its largest information error was
183.20 bits.

`rival_check.py` integrates the joint true and predicted queues over 125 × 125
states, 28 requests and two possible host responses for 24 steps. It separately
checks head choices by integer products. In both synthetic receipts modes 0..4
denote Hold, Undo, Keep, Flip, Stripe. On the same three paired dynamic examples
and three controls the correction changed one Undo example's population scores
from .86950 to .94162 at 16 and .97571 to .98331 at 32. The other eight examples
kept their population scores. Exact posterior inference does not imply exact
forecast recovery. The largest measured CPU times across these engineering runs
were 3.573 seconds per buyer and 1.882 per fit, with peak process RSS 90,112 KiB.
These measurements depend on the machine and competing work. They provide no
gate approval or guarantee of performance on other draws.
