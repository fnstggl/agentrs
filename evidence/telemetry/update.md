# Intervention on proposal generation

Use the [paid protocol](practice.md). Before any training, fix the
following update. Score forecasts on later paid validation probes, with
natural logarithms, lower is better. The eight histories pair by index
with the eight new installation groups. Do not share weights between
histories. No confirmation sample. The evidence from practice can
justify initial biases only for this particular supplied language.

From the two anchors infer one sign, correcting subsequent observations.
For every changed-pair candidate track its participation in each frame's
difference under two conjectures. One compares with the previous frame.
One compares with the most recent *reported* event in that trace.
That second routing is an approximation to the unobserved state and can
be wrong under noise. Score fully composed executable graphs with their
actual updates in the later deployment test.

Make a graph with observed frames and possible pair bindings as vertices.
Participation connects a frame to each pair in its difference. Start with
a score of −2 per binding. At each round let the logit l of each
binding imply probability sigmoid(l). Multiply the probabilities that
none of a frame's participating bindings is active. Use this
independent-edge approximation only as a feature. Pass aggregate
messages containing the observed event, prediction, residual and the
number of other possible causes back to the candidate pairs. Use the
same gated recurrent unit with 16 hidden values at every candidate for
four rounds. Read an updated logit per pair. Average states across pairs
to forecast the effect of changing memory. Every index participates
symmetrically. Give no bit identifier or case label to the network.

Combine the two sets of pair logits with the predicted probability of
the always-update rule. Predict normalized responses on the 120 later
pair checks with a .06 symmetric noise floor. Use the same floor for
the seven informative alternating singleton readings. Weight the two
mean log losses 1 and .20. This measures the actual repeat-test
outcomes, including the cost of anchoring a policy test on a spurious
selection. Do not replace any outcome with a training target from the
generator. A shuffle permutes all pair results indexed by binding,
their presence masks and the seven final results across whole devices.

Use a single CPU thread and deterministic PyTorch. Start each history
at manual_seed(724000+h). Adam at .004, batch size 32, gradient norm
clip 2. Train from the same initialization separately on the first
100 and all 1,000 examples. Use 12 epochs. On odd zero-based epochs
use the full prefix, otherwise draw an independent number from
4,8,12,16 traces with replacement. For each epoch use the same random
permutation and prefix schedule in the trained and shuffled arms.
Evaluate each frozen checkpoint on 64 fresh validation devices, at 16
traces. Compare to the initialization. Report training and evaluation
costs separately. A directional finite-difference test checks gradients.
No epoch or run selected by validation rank. Repeating the same
practice history does not create another independent unit.
