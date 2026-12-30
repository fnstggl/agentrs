# Preventing investigation from crowding out coverage

This is a forward repair. The study in decision.md stays closed. No
rescoring. From evidence run `node latent_lab/cover_test.js`. Use
`cover.run(initial, weights, ask, slots, banned)` for new applications.
Each input is a length-12 string using symbols 0..5. Each reply gives
one binary observation per press. The callable ask gets the serialized
forecasts in addition to the proposed word before any new label is read.

For n symbols make n walks. Start at i, then move successively by
0,1,...,n-1 modulo n. For each displacement d the sources are a
translation of i. They cover all n sources exactly once. Every ordered
pair has one displacement, hence each occurs exactly once. The n
starting cells are covered too. Mark every walk containing at least one
unseen cell. The number of marked walks upper bounds the number of
additional words required. It can overestimate the minimum.

At each decision the same disclosure and ranking mechanism is used.
If there are only as many purchases left as marked walks, start the
beam from those walks. The learner still chooses the walk, its suffix
and any extra tests. Otherwise use free search. The reserve can never
increase and must fall on every forced turn. Fewer than 6^5 exclusions
including all previous and planned purchases leave a suffix for every
seven-symbol prefix. Reject unsupported budgets up front. This guarantee
is for reset plus adjacency. It does not cover hidden-state contexts.

The new beam ranks with additive integer points, replacing the original
log score. Each available dissent receives its quantized practice weight.
The silent control masks the dissent term. This intervention changes
the probes in each unit example. No causal performance estimate is
made. Only the primitive simulator and candidate counters are recorded.
The old proposal prior, per-cell version spaces and graph compiler remain.

Check results in cover_test.json include the repeated deterministic run.
Across n=2..9, 1,012 nonempty debt masks, 72 commitments, 280 competing
forecasts checked on preceding data and the chosen word, and 1,152
longer predictions across four arbitrary adjacent-rule tables, active,
silent and one repeated run. The exact table assertion also implies all
lengths on these deterministic inputs. No structural advantage, learned
acquisition or gate credit. This is an engineered safeguard.
