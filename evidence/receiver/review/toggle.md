# A conditional mode-change buyer

This hand-designed comparison shares the registered single-policy
posterior, support counting, calibration, canonical queries and fit.
It receives only the signed paid data. Its intervention changes inquiry
from purchase 3 through 16 inclusive.

Use the solver build in [solver.md](solver.md) and run from evidence

```sh
export RECEIVER_TOGGLE_LIB="$PWD/receiver/.cache/libtoggle.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/toggle.cpp -o "$RECEIVER_TOGGLE_LIB"
python -m unittest receiver.review.test_toggle
```

Use `toggle.Posterior` with the usual `append`, `propose` and `fit`.
At the proposed fork let x be the first stale context and z its
potential retry context. A change of mode changes the reply exactly
when A(x)=0, A(z)=1, D(x)=1 and D(z)=0. Within each posterior
rectangle the contribution is the product of the two corresponding
subset sizes. Sum across both modes. A compatible triple contributes
even if its opposite-mode counterpart would have contradicted past
replies. Direct and control contributions are zero. This statistic
measures sensitivity of the next response to changing the mode in
the fitted posterior. It can remain positive after a difference has
already been observed. It need not maximize identification probability
or expected fresh accuracy.

Include the usual control mass and reversal. Among unseen questions
require five times the smaller reply mass to be at least twice the
total. Maximize the change mass, break ties by nearest half then
smallest canonical code. If no action qualifies, take the ordinary
entropy maximizer. Route is fully determined and uses its ordinary
fallback. From purchase 17 onward use the unchanged entropy buyer.
Before that transition `toggle_units / prior_units` is the exact
counterfactual probability for the selected question, `eligible_queries`
counts qualifying actions, and `fallback` records empty eligibility.
Work counters include the additional packed intersections in Latch.

Tests use synthetic data. After a short transcript reducing approvals
to a single function, independently enumerate the compatible eligibility
functions under each mode and compare every counterfactual vote. Check
the threshold boundary, ties, Route, entropy fallback, and switching
back after the sixteenth purchase.
