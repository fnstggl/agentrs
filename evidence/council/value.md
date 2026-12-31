# Can early acquisition address the deficit before freeze?

Second and final development revision here. Preserve the eight pilot
groups, all observed schedules, controls, paid caps, programs, held
goals and calibration. Keep the first revision Both solver fixed.
A late observation corrected the policy on the deliberately delayed
pairs. On ordinary adaptive purchases the deficit largely persisted
when there was no policy error. Even choosing the best program with
hindsight left both changed means below cold reconstruction at 32.
Test whether learning to expose useful comparisons early improves the
quality of frozen programs. Improvements shared with conventional
search pertain to investigation. They cannot establish invention.

## Train on purchases from new smaller devices

Use the frozen hard exception forecaster (1,000 prior devices in
each history) to value potential purchases. Its six-channel counts
avoid an extra posterior pass for every branch. The released Both
solver still uses uncertain opponent assignment. Neither forecast
nor value update receives unobserved states. Hold the entire 24-role,
three-voter system out. For h=0..7 generate 10,000 independent
12-role exception devices plus 256 validation devices. Same distribution
as [practice](smoothing.md), with base seed 7100000+20000h+i,
exception seed +800000, prefix schedule seed +200000, common displayed
noise seed +400000 and trial seed +600000. No overlapping ranges.

From the original 16 exploratory orders take a prefix of length
2,4,8,12 or 14 with uniform probability. Reset to the identical
paid initial trajectory on each of two branches. Draw two distinct
members of a six-word public menu uniformly without replacement.
Choose the next word on each branch by rescoring roles after the
first purchase and putting a common nine-role sample in increasing
order of expected duel wins. Buy it. Use the same 12 fresh assessment
words in both arms, six full and six limited to a random sextet, with
nine non-idle tokens and independent draws with replacement. Each
branch pays the entire prefix, both interventions and 12 assessments.
No free answer, grant or attempt to access the deployment scorer.

Compare pre-intervention prediction, prediction after one and
prediction after two on exactly the same displayed assessment bits.
Form a surrogate probability by rolling the frozen duel and route
forecasts through the nine positions with a distribution on leaders,
integrating over a single shared route choice per word. Enforce
idle, repetition and equal-opponent constraints. Apply the same
symmetric display floor as practice and estimated orientation.
Target one minus mean squared error on actual measured bits. This
is a short, paid proxy for predicting unseen sequences. Neither
D01 calibration nor goal truth is the training label.

Each menu contains a random nine-item permutation, an increasing
strength reordering of that sample, a least-used nine, a repeated
triple, an alternating two-role idle probe and a random sextet word.
The action features describe novelty, diversity, expected outcomes,
uncertainty, reliance on the temporal rule and strengths along the
forecast. Include interactions with the current evidence volume
and policy belief. Avoid action IDs and case labels. Regress paired
differences in achieved terminal utility on paired feature differences
with ridge shrinkage .01 per coefficient on standardized features,
summing squared residuals. The common starting value cancels. Also
fit a one-step objective, a shuffled two-step return contrast and
a blind two-step regression on word geometry and exposure alone.
Fit nested 100, 1,000 and 10,000 curves. Shuffle complete return
differences with seed 8100000+h. Estimate validation preference
accuracy and regret, including ties. No validation retuning.

## Deployment

Recreate the six candidates from the available history before every
discretionary purchase. Use Random(382612) consistently for all
menus, separate random selection for a zero-practice control.
Break ties by menu order. The blind buyer uses only position counts
and frequency to make its ascending order, no response, network
or transfer from earlier episodes. Include an uncertainty buyer
using the sum of the eight marginal display variances. Retain the
ordinary adaptive planner as well as blind, triple and climb.
Measure how observed, withheld and exchanged responses change the
proposal, action and early program. Diagnose late word utility.
Log forecasts, relative preferences, full words, charges and
evidence before replies. Use only complete observations.

Measure Q under the same fixed Both procedure at 16 and 32 on
every purchased schedule including the dose, one-step, blind,
uncertainty and shuffled controls. Compare with cold reconstruction
and the earlier fixed policies. Run all the existing structural
competitors and checks on the primary 10,000 two-step purchases.
Retain the strongest earlier comparisons independent of outcomes.
Report zero through sixteen primitive-action deadlines separately.
Since a purchase costs 11 actions there is no complete answer at
1,2,4 or 8 actions, and just one calibration opening by 16.
Do not confuse acquisition practice dose with prior structure
training. Use .97 as the fixed criterion. Preserve the hold on any
loss. This final revision cannot promote an exposed panel.
