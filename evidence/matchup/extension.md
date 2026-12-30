# Can any 16-only decision outperform a legal cold rule in expectation?

The [first bound](review/limit.md) compared conditional risk on two
different sets of observations. It could not answer this question.
This diagnostic integrates over unobserved later answers conditional
on a fixed public purchase design and each opening. The experiment is
limited to the sampled designs and a declared uniform mixed prior.
It does not bound the risk on a particular realized extension.

Use the active pilot and separately the fixed-design development
paths. Use every change. Remove all family information, outcomes after
16, host laws, goals and twin data from the computation. Keep the
sixteen later pairs of schedules, which are generated in advance,
independently of the law. Condition on change for the diagnostic.
If the old rule also fits the opening, include the case and flag it.
Measure both panels regardless of the first result.

## A constructive 32-row option

For the first 16 purchases count the full feasible supports and take
8,192 with-replacement draws from the conditional prior. For every
draw simulate the sixteen later answers. Regress the 84 integer
weights of these sampled programs on those sixteen predicted bits
with centered ridge regression, adding 0.001 to the diagonal of the
empirical probability covariance. This uses only public constraints.
At deployment substitute the purchased bits and quantize the predicted
coefficients to one D01 program. A cold implementation can start from
all 32 purchases. A single bit of polarity learned from the opening
is still the only readout. This conventional rule has the option of
rebuilding the representation after 16. No claim that it is optimal.

## Simulate the same future for both predictors

Hold that regression fixed. Draw N=8,192 additional independent
compatible worlds and M=8,192 independent ten-shift pairs per
prefix. Simulate later replies in each world and compute the
corresponding integer deployment. Measure its disagreement with
each world on each pair. On the same pairs average the minority
fraction of the N true decisions. This estimates the smallest
possible error achievable by **any** 16-only method, even with
arbitrary computation. The fixed polarity arm does not gain more
information at 32. The difference of minority error minus the cold
error has downward bias by concavity, at most 1/(2√N).

The statistic changes by at most 2/N on replacing a world and
1.5/M on replacing a question. For k prefixes with independently
keyed simulation, use simultaneous 95% two-sided bounded-difference
intervals with two contrasts. Subtract
sqrt((4/N + 2.25/M) log(80)/(2k)) for the lower endpoint and
add that plus the bias bound for the upper. This is conditional on
the public designs, opening transcripts and fitted coefficients,
assuming ideal independent sampling. A positive lower endpoint
means a genuine feasible cold policy beats the unrestricted
16-only optimum **on average under these conditional priors**.
No grouping of actual test outcomes as independent draws, no
claim of universal impossibility and no change to the promotion
criteria. Generate the opening simulations from independent seeds.
Verify representative deployments by literal D01 execution.
