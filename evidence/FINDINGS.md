# What the evidence branch learned

All values below are synthetic development results. Lower log loss is
better. There are no human participants. Within each comparison the same
donors are paired. Different panels cannot be compared by absolute loss.

## The decision error was real

On the 256 disclosed replacement problems, the strongest edit beat the
other alternatives on the observed likelihood in 107 of 113 non-edits.
An edit got 0.4/96 prior mass against 0.4 for keeping the old graph.
With evidence scaled by 0.6, an individual edit needed a log-likelihood
advantage above log(96)/0.6, about 7.61, to beat keep. Forcing the top
edit helped 87, harmed 25 and tied one. These are all-change tasks.
A better decision cannot by itself repair the operations being selected.

Consolidation across 64 extra unlabeled banks changed measured loss from
0.8840 to 0.7250 with the old decision rule, including 97 new edits among
the 113. This assumes repeated noisy copies of familiar operations.
On a separate mixed panel, historical memory with the same MAP procedure
was worse than peer-only alignment on eight withheld operations by
0.0104 [0.0018, 0.0194]. Reusing history indiscriminately is harmful here.

## What transferred

The correct unit of revision matters. On the mixed novel panel with fixed
purchases, fitting two readouts on the original features gained 0.0269
over one shared readout when only the readout changed. On replacement
twins a feature edit beat the split by 0.0931. A graph builder that could
add raw input branches looked promising until the easy unrelated case was
excluded. The apparent advantage over a fixed rank then reversed.

Allowing the model to keep uncertainty over graphs improved a second
unfamiliar-operation comparison. See challenge.md for the frozen decision
and confirm.json for all three starts. The 96 donor groups each have four
primary recipients. A fifth, easy raw-input case was excluded in advance.

| Labels | Learned mixture | Trained linear mixture | Best graph by learned weight |
| --- | ---: | ---: | ---: |
| 8 | 1.0739 | 1.0686 | 1.0839 |
| 12 | 1.0326 | 1.0414 | 1.0526 |
| 20 | 0.9966 | 0.9997 | 1.0326 |
| 32 | 0.9490 | 0.9551 | 0.9744 |

At 32 the paired gain over linear was 0.00610 [0.00433, 0.00809].
The gain over hard selection was 0.02541 [0.02056, 0.03042]. The
aggregate comparison passed the predeclared arm contrasts. The joint
swap interval included zero on one of three starts. Crossing only the
mixture weights produced a loss increase of 0.00064 with an interval
spanning zero. Crossing only calibration increased loss by 0.00621
[0.00435, 0.00814]. These interventions interact. They hold the
candidate graphs fixed. The result supports evidence-dependent
prediction and uncertainty handling. It does not demonstrate autonomous
invention of new operations.

## What failed

The first learned buyer beat a question-blind buyer. It lost to the
simple overlap rule by 0.0167 priced loss on 24 novel donor groups.
Learning directly from complete practice curves recovered the same
six-lot allocation as overlap in the opposite-question check. The
difference with the same graph builder was zero. No improvement in
experimental design over that cheap rule has been shown.

The lineage test failed its own replication requirement. The third
descendant reliably beat equal practice in two of three starts on the
pooled scorer, once on the pointwise scorer. On the pointwise scorer
the frozen initial teacher was better on average in every start. This
was a real intervention on how a graph scorer is trained, with the
same training stream and number of updates. Its scope excludes the
buyer's training, the graph vocabulary and the environment. There is
no demonstrated compounding advantage.

## Research decision

Retain distributions over competing structures as a baseline. Use the
cheap query-overlap buyer as the first control. Do not expand recursion
on this teacher yet. A stronger test needs a genuinely new representation
whose benefit survives fixed calibration and a new simulator without the
same anonymous tables, known variable slots, or sign boundary. No overall
compute or human-efficiency conclusion follows from these measurements.

## Does experience improve subsequent learning?

The balanced follow-up uses new random subset orders. It matches the
proportion of historical banks and holds training updates fixed. Eight
practice donor groups gave 1.0803 at eight labels and 0.9641 at 32.
With 96 practice groups this was 1.0662 and 0.9509. The better endpoint
is real for this panel. The extra reduction from labels 9 through 32
was -0.00082 [-0.00491, 0.00298]. The learner started ahead. There is
no clear faster within-task learning from greater practice diversity.

With 96 groups the model retrained without learned calibration reached
0.9489 at 32 but started at 1.0951. A damaged calibration channel and
training without that channel are different experiments. Neither is a
basis for treating confidence adjustment as representation discovery.

## Testing the updater from identical predictions

On a fourth operation set, 80 independent donor groups, 320 primary
recipients and three training starts, every arm began at 1.08894.
The 96-group residual reached 0.93976 at 32 labels versus 0.95211 for
the eight-group residual. But the unmodified starting model using all
the evidence already reached 0.94054. The paired improvement of 0.00078
had a 95% interval of -0.00058 to 0.00224. A current-only updater reached
0.93929. Crossed corrections reached 0.93940. The preregistered decision
for a beneficial recurrent update failed. The smaller practice pool
damaged the baseline. Additional diversity mainly undid that harm.

Keep the original learned mixture as the reference. Retire the extra
residual GRU. It could adjust confidence and weighting, but it could
never express a previously missing feature. The next mechanism should
change what candidate computations exist before the evidence is scored.

## Challenge without supplied inputs or operation tables

A separate synthetic experiment replaces numeric operation tables with a
device responding to ten unknown switches. The trained continuous mixer
transferred poorly. At 32 rows it had higher loss than a hand-designed
Bayesian predictor on three of four families. Seeking information about
wiring was inferior to maximizing predictive entropy on all three cases
within the vocabulary. Unknown table outputs matter even after the inputs
have been identified.

A second experiment supplied noiseless semantics to all methods and
tested 64 independent devices per family. On the five-input parity case,
fixed up-to-four input graphs gave 49.80% accuracy, growing from two up
to five when contradicted gave 82.13%, and a fixed up-to-five search gave
83.59%. Growing examined 10,784 candidate graphs on average versus
15,925 for fixed up-to-five. But the latter had lower mean log loss,
and even passive growth had better log loss on that family. On random
four-input functions the growing search got 99.01% accuracy and 0.1158
loss, well behind the 0.0016 loss of the fixed up-to-four search.
When the current vocabulary admits a spurious consistent graph,
contradiction-only expansion can leave the solver overconfident.

This experiment isolates the cost of an inadequate representation and
the cost of ignoring uncertainty about table outputs. It is a diagnostic
with an engineered search. It does not establish a general-purpose
learned method of constructing circuits. Retire this device as a primary
optimization target. Keep it as an independent negative transfer test.
