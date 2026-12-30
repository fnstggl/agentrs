# Is one more recurrent bit sufficient?

The [incoming edge bound](split.md) falls short of fresh reconstruction
even with an arbitrary readout set by the evaluator. Test the specific
missing dependency. A delayed bit b starts at zero alongside the
projected baseline z. Every (z,event) has an independent unary bit
update, receiving the previous b. Both registers update together.
Choices are constant zero, constant one, copy and complement. This
makes every local edge predicate available and can propagate a split
through later indistinguishable calls. Encode as one reachable
register of at most eight states. The same majority refit is used.

Exhaust all 4^(3s) programs for each of the 96 frozen prior-project
tables with s states. Score the best early and best late refit, the
best sum across both, the best late score subject to matching the
original predictions on **all** nonempty words at 16, and a looser
upper bound where the judge can pick any readout on held words. A
separate baseline counts no split. Confirm each maximizing witness
with the D01 interpreter and product reachability. Small exhaustive
scalar fixtures must match the entire maximum calculation. Preserve
all cases including constants. The invariance condition checks
reachable refined states, not just observed states.

If even the hindsight score is too low to equal the fresh incumbent,
retire the proposed split at this scale before training it. Otherwise
quantify how much of the apparent headroom survives conditional
uncertainty. No maximizing bit, split label or judge output may enter
a training history, proposal procedure or test-time decision. These
are infeasibility checks on a fixed set of predictions.
