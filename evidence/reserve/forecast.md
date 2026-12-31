# Forecast contract for the continuation test

One model for both safety rules in each of the eight independent
practice histories. Use the full first sixteen orders to predict
every fourth answer on the sixteen later double-pair trials,
on the scale where one means refusal. Training sees these later
labels only in the loss. A pair sharing a bench is expected to give
a refusal. No code computes a target from eligibility. Reuse every
held-out practice trial only for diagnosis after the weights freeze.

Count arrivals separately by outcome, whether a copy of the same
class was already admitted, and five bins of prior occupancy (0–1,
2–3, 4–5, 6–7 and 8 or more). For each other class also count those
events when that class was admitted once or more than once. Never
carry admissions across the reset. Use both orientations and the
per-class marginals symmetrically. Apply a shared affine embedding
of width 32, then twice apply a shared update with the current
representation, its mean incident to each endpoint, and a matrix
product passing signals via each third role. Diagonal states stay
zero. Project to a single logit. The zero-step control omits the
two updates. Preserve a frozen random initial model. For scrambled
training, permute the sixteen replies within each practice episode
using one fixed permutation per episode. Train from identical
initial weights and identical example order.

Use AdamW, learning rate .003, default decay and gradient norm cap
one. Use seed 852400+h at initialization, 853400+h for row order and
854400+h for scrambled credit. Fit for twelve epochs of batches of
forty. Evaluate epochs 0, 1, 4, 8, 12 after locking all weights.
No selection by validation, trial or goal results. Limit all training
and inference to one thread per job. Archive optimizer checkpoints
locally and fingerprints of the frozen parameters plus rebuild code
in the evidence history. Compare log loss, squared error and fraction
correct at .5 to the constant estimated training frequency. Enforce
invariance to display reversal and role permutation. The evaluator
must withhold purchases after the specified prefix. A padding check
inserts blank positions without changing active order or counts.
