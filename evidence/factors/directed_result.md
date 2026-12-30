# Directed memory solves a limitation of parallel reuse

Development diagnostic after 16d9b19. Source fixed at f53172a,
launch repairs in 86b4c29 and 2ba65b5. Different histories from the
parallel screen. No pooling. Six commands, 12 paid actions per reset,
128 fresh 24-action questions. Each recipient follows one teacher at
96 practice resets. No extra donor probes in these eight histories.
No operational or statistical G2 pass. Keep the full cold control.

## What is impossible with the old representation

In case 302, 3311 requires final answer 0. The answer to 313311 is 1.
Take any learned local update, apply any permutation of the six
commands, and evaluate it from its reset state on both sequences.
Every such coordinate ends in the same local state for both words.
Every parallel tuple of those coordinates therefore collides. No
output function of that tuple can separate these words. Each of the
eight cases has such a pair in identity.jsonl. identity.py searches
using the subalphabet needed by a pair. A second direct enumeration
checked the eight witnesses over all 720 permutations each. This is a
bound on the learned update vocabulary with post-state readout, not
on general automata, extra input histories, or other initial states.

Another check is independent of which three-state update was learned.
For any repeated command sequence v, each independent coordinate with
at most three states obeys v^2 = v^8 as transformations. The longest
transient is two and periods divide six. Six of the seven three-state
banks exhibit different true final answers after such repetitions.
The other case 302 needs the more specific witness above. For 308
the chosen quotient had four states. Use only its bank-specific proof.

## What changed

The old writer composed copies that never changed one another's memory.
wire.js adds a candidate variable for the last observed bit. Each
command's new bit may depend on neither variable, just the old bit,
just the acquired control state, or both. Try both initial bit values.
Reject deterministic contradictions. For each command retain the first
consistent parent set in increasing truth table size, then rank
bindings by total table size. Fill unknown entries with rival 0 and 1
forecasts. Choose the experiment using the earlier disagreement and
coverage heuristic. Compile selected state reads and writes to D01.
No answer or plant-specific command name enters selection.

This is an engineered expansion of the search language. We suggested
delayed output as a candidate state, and the environment exposes the
latch exactly. The solver learned the particular transition functions,
parent sets, bindings and resulting executable program. It did not
invent its own search language or train a policy. Not every problem
will expose its memory so directly.

## Verification

| Model | Correct streams of 1,024 | Exact devices of 8 |
|---|---:|---:|
| After 8 | 694 | 3 |
| Passive 16 | 942 | 5 |
| Active 16 | 1024 | 8 |
| Active held graph at 32 | 1024 | 8 |
| Force source state to zero in the learned update | 3 | 0 |
| Add zero or restore | 1024 | 8 |
| Rebuild same 16, either order | 1024 | 8 |
| Rebuild all 32 | 1024 | 8 |
| Flat search at 16, 5 missing | 24 | 0 |

The Python reference re-derived every recipient label and confirmed
all eight acquired teachers by reachability. 150 isolated Python fits,
ten missing flat arm-by-cap records. Every successful live program
is equivalent for all finite streams under the simulated reset rules.
The cut at 16 and 32 forces the source class to zero before computing
the updated latch. This destroys the learned dependence but is not an
optimized competitor. Restored bytes are identical. Only 11 of 64
live purchases separated any of the recorded forecasts. The rest do
not establish intelligent experiment selection. Five graphs changed
between eight and sixteen. All cold orders reproduced live bytes at
16, and all full-32 reconstructions did too. No evidence for a quality
advantage over a same-prior restart or for an all-in compute saving.
The exact solution lies inside the grammar that both have.

## Reproduce from evidence

```sh
set -eo pipefail
node factors/wire_test.js
node factors/launch.js > /tmp/factors-reproduction.jsonl
cat factors/pair?.jsonl > /tmp/factors-records.jsonl
python3 factors/directed_check.py /tmp/factors-records.jsonl | cmp - factors/directed_grades.jsonl
python3 factors/identity.py /tmp/factors-records.jsonl | cmp - factors/identity.jsonl
```

The first two launches stopped because two private module helpers
were not exported. Neither produced a complete record. Their errors
and unchanged helper definitions are in run_directed.js and launch.js.
The completed launch was repeated and every field except flat CPU
timing was equal. pair1..4 contain full acquisition data and graph
bytes. directed_grades.jsonl gives the fitted score, shortest
counterexample or null for complete equivalence, and fitted head.
No independent external confirmation, no human or frontier comparison.
Retire this as a capacity screen. The next question is whether *the
learner* can propose a missing state dependency without being told
to use the visible output as the extra state. E through H stay gated.
