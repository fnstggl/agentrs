# Measuring the information left after the early purchases

Diagnostic only, on all 48 changed pilot prefixes. Separate the
shortage of evidence from the loss caused by freezing one
computation. Condition on the paid prefix, true operation type and
true orientation. Use the public prior over assignments and the
memoryless channel. Buyer randomness is independent of assignment
given the observations. Grant a predictor arbitrary complexity and
even allow the second readout to choose the better orientation for
the actual assignment. An input is one fresh history from the
goal law. The model cannot see other goal histories or labels.
These limits concern conditional expected accuracy, without any
assertion about the realized grades or the performance of a
different measurement policy.

Write t for the raw correct answer function, b for the starting
snapshot, and d for population disagreement on a random goal.
The [exact calculation](review/alias_limits.md) gives d(t,b) = q
for every assignment by exchangeability. Thus d(t,u) ≤ 2q for
any two possible assignments of the same operation. Write R for
the ordinary Bayes risk conditioned on the prefix, obtained by
predicting the more likely bit on each goal. A frozen prediction
function h with a free later reversal still has expected error
at least

    min(R, 1/2 − 2q).

If its best orientation for every t has loss at least the second
quantity this follows directly. Otherwise orient it to one t with
strictly smaller loss. By the triangle inequality every other u
is less than 1/2 away in that orientation. This is then an ordinary
common forecast with risk at least R. The free sign cannot evade
the bound. A later structural rebuild is outside this argument.

For each prefix draw 16,384 independent groups of one new goal
and 256 independent assignments conditional on that prefix, law
and sign. Work with raw bits. Use a separate random stream for
each prefix, no actual held goals or later replies. Take the mean
minority fraction. By concavity its expectation is at most R.
For 48 lower limits apply a simultaneous Hoeffding subtraction
sqrt(log(48/.05)/(8 × 16384)), using range 1/2. The simulation
precision is conditional on the observed prefixes and assumes the
specified pseudorandom streams. It says nothing about uncertainty
across new practice histories. Treat floating point categorical
sampling error conservatively with another 1e-6 subtraction.
Use all cases and preserve cost and sampled counts.

Compare to the same-data fitted learned and analytical programs
at 16 on the same fresh simulated histories, averaging the expected
fraction wrong across the 256 draws. Never use judge labels or
these simulations to rerank an existing choice. Also grant each
projection the true operation and the exact assignment to check
whether quadratic compression itself imposes a serious loss.
Do not subtract a conditional population limit at 16 and a fresh
observed score at 32 as a proof of universal impossibility.
