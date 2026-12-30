# Reconciliation event oracle

`host.answer(spec, tape)` returns one integer bit per event. Inputs are
a tuple or list for the rule and a list of 1–24 lists of exactly 16
integers for the tape. Each row contains eight keys in 0–3 followed by
eight bits. Boolean values, non-integers, repeated selectors within a
field family, incorrect lengths and invalid ranges raise `ValueError`.
Key positions range from 0 to 7. Flag selectors range from 1 to 7
because position 0 is the current bit.

| Rule | Returned observation |
|---|---|
| `('keep',)` | Current flag 0 |
| `('invert',)` | Complement of current flag 0 |
| `('wire', w)` | Current flag w |
| `('status', q, p, a, b, f, g, w)` | Current flag 0 XOR previous status |
| `('balance', q, p, a, b, c, f, g, w, u)` | Current flag 0 XOR positive balance |

Both relational rules start with the current key at q. The latest
earlier event with flag f and matching p supplies key a. Otherwise
the key stays unchanged. Only one link is followed, even if it maps
to zero or another linked key.

Status is flag w from the latest marked event with flag g and matching
b, defaulting to zero. Balance sums w minus u over earlier rows with
matching b from the latest matching reset through the preceding row.
The reset requires flag g and matching c. Its own contribution counts
if its b also matches. Without a reset the whole prefix counts. An
empty, zero or negative balance contributes zero.

The implementation uses static SQL with bound values on an in-memory
SQLite connection local to the calling thread. Both lookups finish
before the current event is inserted. A rollback discards all tape
rows on normal return or exception. No campaign inputs, seeds, learned
models or program representations are required. Run the hand-worked
tests from this directory with `python -m unittest -v test_host`.
