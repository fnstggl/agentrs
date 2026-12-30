# Frozen first check

Training produced 4,229 paired edit effects from 480 histories. Accuracy
changes on disjoint practice images in 120 histories were +0.756 points
for the learned choice, +1.050 if forced, +1.744 for the immediate rule
and -0.957 for a uniform choice. Training numbers in the same order were
+1.700, +1.700, +1.129 and -0.349. Pool size also changed from 75 to 35.
This is a negative result for beating the simple choice. No new symbols.

Check how much of this is ranking, retention and acquisition on disjoint
practice only. Seeds 91100 through 91111, both sides. Held image rows are
reused across episodes, no inference treating them as independent.
One pool per pair. The second stage is readout only. The fixed control
is the initial tree after eight labels frozen, plus unsupervised geometry
and fixed-kernel and graph estimators. Density search can use labels in
prototype generation. It is not an unsupervised fit. The learned decision
is the edit. The acquisition formula is engineered. Compare with the
same coverage formula with the predictions removed and with the first
available row. Identical seed across sides. Count attempts, edits and
fixed 16 plus 16 labels. The larger pooled arm uses more proposals per
node and the erased arm can regenerate all five early splits on twelve
labels. No claim of matched compute here.

Only advance to new symbols if the actual path beats greedy edit, strong
conventional (including propagation on coverage), restart, and no growth
at both points and fresh 32 at 32. Otherwise explain failure and retire
this configuration. This check can veto, never certify, the gate.
