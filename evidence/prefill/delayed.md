# Selective assignment procedure

Use the [delayed probes](options.md) once in increasing order.
Each candidate reward is the binary match of a precommitted terminal
rating to the next rating. Suppress the impossible asymmetric choices
on a repeated key. With two distinct keys use independent Bernoulli
inclusion probabilities, one per writer-reader pair. With repeated
keys use one such probability. Multiply by the Bernoulli probability
of the hypothesized temporal update. The probabilities sum to one.
Let p be their sum on the options that were correct.

Use the [joint pair network](credit.md) trained from reset, seed
17296350, with one additional 24-wide shared network over local
evidence. Sum its scalar output over writers, then add the mean of
those sums over readers to each reader as a shared logit contribution.
This supplies the update logits. Do not use generator classes.
Use the same input normalization, two message rounds, optimizer and
checkpoint schedule as before. Learn by minimizing the average of
1−p minus 0.15 log(max(p,10⁻⁶)). Predictive only minimizes the log
loss without the expected return term. Blind receives only exposure
counts in both pathways. Individual cannot propagate link evidence
and receives only the within-reader update score. Shifted uses
rewards from ten rows away in each block in both terms. No training
on larger devices. Save all 500 updates, stop live at 50 and
check parity with a separately executed replay.

For each reader include writers with positive logits. Use Total
at a positive update logit and Last otherwise. Base uses the
untrained network. Freeze each policy before fitting from a tape.
Keep the commissioning and compatible empty dispatch. Record every
forecast and selected graph by digest. Fit a new reversal only.
Evaluate all schedules, both laws and all controls at 16, frozen
refit at 32 and new fit at 32, with 128 goals per device. Compare
to the full controls, fixed conservative subsets, constrained and
expanded conventional search, all on the same prefix. The primary
diagnostic is still the Information buyer on the two separate
structural changes. A loss against any genuine comparator retains
the hold. One history and these familiar development tapes suffice
for rejection only.
