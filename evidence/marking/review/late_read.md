# Late decisions and delayed disclosure

Run from the evidence root with the project CPU environment. Use the
independent span scanner built for `span_read`. To build another copy,
set `SPAN_LIB` to the output of this command.

```sh
export SPAN_LIB=/tmp/marking_span_read.so
c++ -O3 -std=c++17 -fPIC -shared marking/review/span_scan.cpp -o "$SPAN_LIB"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest marking.review.test_late_read
python -B -m marking.review.late_read
python -B -m marking.review.late_read archive
```

The full command requires the local 1,000-task NPZ weights for the eight
live histories. It checks weight hashes and reconstructs the descriptor
scores and nomination logs, including candidate loss vector digests for
5,424 proposed sites. The archive option takes the learned choice as given.
It verifies the selected site's minimum over the full factor bank and
both unedited alternatives when an edit was selected. A digest alone
cannot verify the unchosen sites or ranking. Nomination counts in that
mode follow the prescribed budget. Both commands check the same outcome
receipt. The code uses the independent search, source, deployment and
span readers. There is no new training or acquisition.

For 40 Ent and 32 paired installations, reconstruct 360 learned fits,
288 lexicographic conventional searches, the strict comparison on all
four evidence branches, 1,152 D01 grades and all sign refits. The
conventional scan retains the exact minimum and counts even with its
optional witness buffer limited to one. Its singleton count uses the
ordinary full grammar, quotienting the exchange of Concurrent spans.
It does not condition on the privileged design. Earlier Ent release and
grade identities match. Other cold misses in the receipt are transcribed
from their previously checked same-tape grades. They keep acquisition
and search fixed for comparison. No outside sign-off is implied.

## Measured effects

Each entry is the total missed marks across the 3,072 scored positions
per installation, using all original replies on the actual branch.

| Panel and law | Cases | Changed | Frozen | Fresh | Revised | Conventional |
|---|---:|---:|---:|---:|---:|---:|
| Ent controls | 24 | 0 | 0 | 0 | 0 | 0 |
| Ent Sequence | 8 | 7 | 2,407 | 226 | 226 | 0 |
| Ent Concurrent | 8 | 5 | 1,747 | 355 | 355 | 0 |
| Paired Sequence | 16 | 16 | 6,562 | 1,982 | 1,982 | 592 |
| Paired Concurrent | 16 | 13 | 4,071 | 164 | 164 | 0 |

Every actual revision released the fresh learner's exact program bytes.
The revision rule adds no observed benefit over rebuilding. In reversed
Sequence group 567405, strict training error fell from one to zero but
fresh misses rose from 88 to 155. All 72 original signs survived their
actual refits. A replay of the first 16 caused no changes. Repeating the
two anchors caused 12 changes without new observations. Anchors affect
the distribution of descriptors even when the salient marks stay fixed.
Replacing the last eight orders also reweights the first eight. This is
a control for access to late records. It does not isolate
the single revealing question.

On the paired histories, the two B flags agree through 24. Their
unordered pair is already the unique equal pair of columns on every
16-order prefix. Thus the examiner's design exposes roles. Swapping
the direction remains invisible until the fourth response of order 25.
A takes effect on line one. Original B cancels it on line two only in
the original orientation. C on line three and E on four reveal the
difference in both modes. All eight responses arrive together. The
paired installations reuse eight practice histories. These experiments
do not show that the learner could discover the test on its own.

If a shared graph produces the same bit vector on a twin pair and
only the sign can change, equal signs force at least one error wherever
the targets differ. Opposite signs force one wherever they agree.
The pair therefore incurs at least the smaller count. On the recorded
goals these bounds sum to 1,224 for Sequence and 1,871 for Concurrent.
The checker verifies this on all common decisions, including all three
branches withholding the distinction. The bound assumes identical
predictions before sign fitting and says nothing about independently
resampled decisions or graphs rebuilt using the revealing reply.

## Cost interpretation

Both 16 and 32 orders cost 26 actions per order. The controls reuse
paid readings. Revision charges the fresh fit and both head comparisons
at 32. The frozen eligibility check in `recheck.py` uses the initial fit
without an itemized new head charge. Adding the full measured comparison
as a proxy leaves every frozen case eligible, with maximum 1.584 CPU
seconds rounded up. Charging both the initial fit and revision together
stays below 3.121 seconds. Including the recorded acquisition stays below
3.126. All original grades passed the recorded caps. Clocks, host
isolation and historical order of execution cannot be authenticated here.
The receipt includes branch-wise errors, paired comparisons of goal
misses and counts of changes. Tail counts always use original paid
orders 25–32 after selection, even on controls where those orders were
withheld.
