# G2 | Portable state, exact restart tie

A learned program component was useful in a new machine. Prior-aware
reconstruction reproduced the entire graph in every case. G2 stays
open. Retire the exact-copy source. Keep the cold solver and the
single-donor shortcut as controls.

## What was learned

The learner paid for resettable streams, inferred a finite control graph
from each practice box and found sets of states that move together
under every command. It kept their common transition rules after
removing the button names. It never received the hidden states.
All 16 active practice machines matched their reference on every
finite input. The common rule was present in 8/8 learned vocabularies
versus 6/8 for equal-length passive practice. The difference came from
only two histories. Practice cost 1,539 words including three extra
purchases, or 18,468 labelled actions across eight independent draws
of this one synthetic generator. Two practice devices per draw.

Each recipient had a fresh combination of one, two or three copies
of the same dynamic component. We supplied parallel composition, a
joint output lookup and search up to three copies. These assumptions
favor the learner. The binding, state update entries, copy count and
joint outputs were inferred. The solver synthesizes a single program
using a constraint that every pair of conflicting observations must
be separated by at least one state. It can reconsider the number of
components. The correct count was already selected at eight on all
structural cases. None needed a new kind of state evolution.

## Complete 24-step responses

Scores out of 1,024 per column. Each column is eight devices times
128 test streams. The same histories underlie the columns. One
training word contains twelve labelled steps. Missing exports score
zero. Table entries after eight use a fresh head at that point. Other
rows use 16 except where stated.

| Method | Two components | Three components |
|---|---:|---:|
| At 8 words, 96 actions | 851 | 362 |
| Keep 8-word wiring, relearn entire joint lookup on 16 | 874 | 622 |
| Passive acquisition, refit on own 16 | 985 | 941 |
| Active, locked at 16, refit at 16 or 32 | 1024 | 1024 |
| Remove final component from readout, 16 | 89 | 10 |
| Sham and restore, 16 and 32 | 1024 | 1024 |
| Cold on same 16, either order | 1024 | 1024 |
| Cold on all 32 | 1024 | 1024 |
| Best single component, 16 | 26 | 1 |
| Generic flat search, 16 | 22 | 0 |

The flat search exported on 2/16 structural cases and a wrong
vocabulary alone exported on none. These are weak controls. Wrong
with fallback reproduced flat performance. Both one-component
controls were perfect under active acquisition and cold fits.
Four of eight control histories give a constant response and their
relabel is also constant. This is not a safety bound. There is no
trained blind policy or all-in equal-time comparison in this screen.

## Causal check

Exact finite-state comparison after Python refitting verified all 16
structural devices for all finite input strings at both caps. Passive
acquisition reached 9/16 at 16. In 6/16 the actual transition tables
changed from eight to sixteen. Those six initial graphs had unavoidable
output conflicts. On the 49,152 held bits across the structural devices,
even an oracle assigning the best output separately to each old state
must miss at least 1,001 bits. Calculated only after locking by adding
the minority label count in each bin. The six changed bindings account
for the entire bound. Among the other ten graphs five gained new
lookup entries or changed lookup values and five were byte-identical.

In all six cases the first additional experiment separated predictions
at the offending position, and in four the set of forecasts contained
the exact full reply. This is existential support, not calibrated
selection. Example 102 with three components (raw3.jsonl). History
005 produced 1 and the new history 25 produced 0. Both landed in
(2,2,0). The locked graph sends 005 to (0,2,0). Reweighting the old
state cannot do that. The buyer is an engineered disagreement search.
Deleting the final component demonstrates dependence on that component,
not that every change of binding is necessary. The direct conflict
test addresses the latter question on this tape.

## Strongest alternatives

Both cold orders reproduced the exact live bytes on 32/32 cases.
At 32, 30/32 were still identical, and even the two differences were
functionally equivalent after fitting. Rebuilding from the same
observations suffices. These numbers give no support for an advantage
of accumulated reasoning. They also explain why increasing the sample
size of this comparison cannot produce an observed positive contrast
on these histories.

A post-hoc falsifier found a second simplification. Pick the quotient
with the most distinct input transformations from the first teacher
alone. Apply the same cold product search to the active tape.
shortcut.jsonl matches the live graph bytes on all 32 cases with
770 practice words across eight histories. This saves almost half
of practice in this reconstruction. It has access to the live
recipient tape. It does not establish the same acquisition decisions
or a prospective efficiency gain. Cross-source intersection is not
necessary to explain this result.

## Verification

Frozen induction source 70397bf0240bf2ff1a9c9d7ec13b35f42555b230.
Node 24.24.0 and Python 3.12.16. Raw results and grades at bfc90a3.
A full re-induction reproduced every measurement except excluded CPU
timings. grade.py independently reconstructs the reference, observations,
and questions. It uses the original Python graph engine in 696 isolated
successful fits. 104 arm-by-fit slots had no export. structure.py adds
96 diagnostic fits with the actual eight cap and larger lookup probes.
No external signoff. CPU timings are process microseconds and include
different operations in each arm. See the actual counters. Do not infer
speed from them. Reproduce from evidence with Bash and pipefail.

```sh
set -eo pipefail
(cd factors && sha256sum -c sources.txt)
node factors/test.js
node factors/replay.js
D=$(mktemp -d)
cat factors/raw?.jsonl > "$D/panel"
python3 -I factors/grade.py "$D/panel" > "$D/grades"
cmp "$D/grades" factors/grades.jsonl
python3 factors/summary.py "$D/panel" "$D/grades" | cmp - factors/summary.json
python3 factors/structure.py "$D/panel" | cmp - factors/structure.jsonl
python3 factors/challenge.py "$D/panel" | cmp - factors/challenge.jsonl
node factors/shortcut.js > "$D/shortcut"
```

For grades the first eight lines record active and passive recovery,
then rows list history, kind, arm, fit, and either null or whole streams,
bit count, fitted head and shortest counterexample (null for equivalence).
summary.json additionally records exact and available counts.
challenge.jsonl and structure.jsonl are retrospective. Neither selected
the learner. No claim about human efficiency, unrelated-domain
generalization or recursive improvement.
