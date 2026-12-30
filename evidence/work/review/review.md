# D09 internal challenge of ea936b8a

The verifier used the recorded synthetic residual case and a separate, standard
library implementation. From `evidence/` run `python work/review/check.py` and
`python work/review/test_check.py`. Compare stdout of the first command with
`result.json`. The reconstruction took about 0.12 CPU seconds locally.
Nine in-memory corruptions of the records failed their intended checks.

## Capability and source

The passive table makes 228 errors on 456 equally weighted reachable
(state, carry, action) triples. A deterministic head observing state and
action has at least 216 errors on this distribution. The archived prefixes
minimize total length. To minimize the longer prefix instead, use [2] and
[2,3], then [0]. Both reach state 1, with carries 1 and 2. Revealing carry
to an evaluator makes the loss floor zero. This is a diagnostic upper bound
on repair, with no learned split implied.

The two four-state alternatives agree on every paid passive bit and disagree
on [7,7,0,0,0], a shortest separator for these particular machines. Four
paid prefixes listed under `incompatible` in the result have differing replies
to pairwise shared observed suffixes, certifying a lower bound of four states.

On the active trace the verifier separately enumerated the residual solutions
for the two actual searches. The archived prior permits only XOR under the
reversibility test. Reset observations fix the first table. The next table
determines a latent discrepancy. Testing its one-step shifts for consistency
recovers the final table. Enumerating unseen terminal entries predicts the
two probes before the recorded replies are consumed. Five prefix hashes,
candidate graphs, forecasts, deployments, 162 proposals and 43,063 search
rows agree. Length-three deployments alone cannot distinguish these candidates.
The verifier checked the 32 final state/input transitions against an independent
carry machine and verified both identity refits. This does not replay the
original CPU measurements, all 64 cold searches or real-world acquisition.

## Scope of the restart claim

The clean same-procedure restart is explicitly competitive in
`structural_plan.md`. The later `workflow_plan.md` explicitly requires a
positive lower bound against chronological restart. The separate stream
study reserves chronology as a reproducibility check and compares distinct
reconstructions. These scopes differ. Under the stronger comparison, a fresh
copy given the same public ordered events, initial state, procedure, matched
random tape and cumulative work can perform exactly one update per event.
Induction gives equal states, exports and predictions under deterministic
execution. This rules out a strict gain against that copy. It says nothing
about wins against a different solver, latency restrictions, finite precision
differences or marginal recomputation at repeated deadlines. No measured
equality of total cost or approval of G2 follows.

## Review boundary

The reviewed regression contains local simulated traces and no observed
private material. The original routing fixture accepted false-valued trust
entries by membership and allowed unrelated artifact paths. Production trust
was empty. Keep the hold and test rejection of these defects before relying
on that path. Any future approval needs the actual independent review,
its reader identity and tests. This check is limited to the regression
and routing behavior at the named revision. No C14 review or external
sign-off is supplied here.
