# Design the inputs as well as the moves

The unused label bins in [the completed study](decision.md) motivate
this code. No new tests on the retired interfaces. No change to their
scores. These are software checks in the copy language.

## Why this works

Assume a reset before each word, switches independent of nonzero payload
identity, and distinct positive input tags within the word. Position j
starts with token j. Suppose a forecast returns tokens 0, 2, 3, 2.
Change the tag at position 2 to an uncalibrated value and the tag at 3
to another. The same positions become observable. The structural edit
still sees 0, 2, 3, 2 after inverting the assignment. Only the head sees
the raw observed values and colors. By induction on moves the property
holds through guarded copies since emptiness is unchanged. The guarantee
does not extend to a source that inspects the value or changes the color
map, or arbitrary fresh tags when the previous state is not reset.

For the same action word, let U be the positions appearing in every
predicted reply. A previously unseen tag can be guaranteed only if its
unique occurrence is assigned to U. Assign unused tags there first,
up to the number missing. This meets the upper bound given the forecast
bank. It is a statement about individual guaranteed slots, weaker than
maximizing the expected task score. Some replies may be outside the
bank. The exhaustive check covers 1,280 combinations of two sets of
exposed positions and five counts of missing tags under all 24 assignments.

## Implementation and controls

[palette.py](palette.py) calls the existing C08 Margins and investigate,
compares predicted benefit with a fee and commits a word, assigned tags
and forecasts before a real callback. Evidence is inverted for register
induction, then the actual tags and colors fit a fresh table. The
commitment is an in-process event, not an independent receipt. A repeated
single command is also available for calibration. Margins learns values
from paired after-minus-before accuracy following 354 forced offers on
12 practice graphs (4,920 action calls for the forced words alone).
A second fit hides forecast diversity, still seeing guaranteed coverage.
The blind name in the trace refers only to this restricted cut, not a
fully feedback-blind baseline for G2.

* [practice.json](practice.json) contains weights and four live checks.
  The learner, restricted buyer, canonical tags and pure coverage rule
  all choose the same 24-command all-write word and see all 25 slots
  including zero. All four seeds put the fresh write on command zero.
  At prohibitive price the learned policy stops. No learned advantage.
* [invariant.json](invariant.json) forces each of the 26 mixed-command
  offers on each of the same four fixtures with both assignments. Format
  per row is length, new slots before and after, correct cold colors
  before and after out of 72, and reply-in-bank. Each decision resets
  to the same eight records, so these are overlapping unit tests.
  The command sequence and recovered circuit match in 104/104 pairs.
  Each assignment costs 1,344 command calls over the forced words.
  Sum of new slots is 176 for positional tags and 552 for reassigned
  tags. Correct one-command predictions total 6,176 and 6,428 out of
  7,488. Two commands per fixture produce zero from reset, so much
  of this score is trivial. These are calibration queries, not memory
  tests. The bank missed the measured reply 10 times. The guaranteed
  set appeared on all 94 supported replies.

Retain the deterministic assignment rule within this language. A
minimal rival can apply the same assignment. The exercise also exposes
a reason to reject an expensive study here: an all-write word can
dominate when the mistakes are largely missing labels. Tests of a
learned research procedure need interventions with different structural
consequences at the same coverage. No result here satisfies D09.

    export PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python practice.py | cmp - practice.json
    python invariant.py | cmp - invariant.json

Exact floating weights can depend on the linear algebra build.
