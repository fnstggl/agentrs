# G2 • A rule for extending hidden memory

**Hold. Retire both interfaces.** Templates solve this comparison at
eight. A tagged history can also support discovery from a much less
specific prior, even when the length of a later excursion exceeds the
depth used to fit the topology. We have no evidence here for an advantage
over a strong equal-work restart or for autonomous discovery of the
underlying language.

## What actually ran

[Design](transport.md), [source at acquisition](https://github.com/fnstggl/agentrs/tree/e31fc6f4bb452b7ee6c56d605eddc116d9c4dce1/evidence/jointfit),
[transactions](tapes.jsonl), [initial outcomes](scores.jsonl), [repair
plan](extension.md), [post-hoc outcomes](post.jsonl), [audit](audit.txt).
The two adapters have different semantics but happened to draw the same
command permutation. One setting per site, no independent histories.
The same 128 queries per site are used twice. No population inference.

| Whole raw streams correct of 128 | deque | navigation |
|---|---:|---:|
| No hidden cells | 36 | 8 |
| Induce from 8 | 95 | 45 |
| Grow with experiments to 16 | 124 | 115 |
| Delete first incoming hidden edge | 36 | 8 |
| Restore | 124 | 115 |
| Enlarge to 32 disconnected cells total | 124 | 115 |
| Infer a translation rule at 8 | 95 | 45 |
| Infer the rule at 16 | 128 | 128 |
| Delete one derived returning edge | 124 | 123 |
| Restore | 128 | 128 |
| Reconstruct rule from all 32 | 128 | 128 |
| Exact family supplied, identified at 8 | 128 | 128 |

The first 96 repeated-tag random tests were already perfect on both
16-word graphs. All gains were on deep structured queries. No graph
change during either head refit. Refits of both the original and repaired
graphs achieve **97/128** color streams per site at 16 and **99/128** at
32. Exactly the same sets of failures as predicted from the unobserved
tags with nonzero colors on the repaired graph. Only tags 0 through
12, then 0 through 16, occurred as readings. Empty bins default to zero.
The output mapping is deterministic by construction. A learner that knew
its simple residue rule could solve the output task from far less data.
No claim that the colors are inherently unlearnable. The 16 and 32
acquisitions use 161 and 417 individual calls on deque, 205 and 461 on
navigation, plus resets. A tagged call provides more information than
a bit. No all-in compute advantage. Timings include reference work and
exclude other costs such as offline analysis.

## How the circuit is constructed

The solver knows no object names. Across distinct inputs, a disappearing
tag that later returns gives a path from the visible cell through unknown
storage back to the visible cell. Start with a fresh cell at every
intermediate position. Join destinations when forced by equal origins
and action. Join origins when forced by equal destinations and action.
The latter assumes one source per destination and no copying into two
cells. Track a boundary guard when the old visible tag stays put.
This is restrictive, e.g. a silent internal update could be missed.

At each purchase the procedure imagines deeper return paths, constructs
competing graphs and forecasts unseen words before consuming the reply.
It also uses a hand-authored return-count preference, pays even on
agreement, and recomputes proposals from scratch. It lacks a trained
buyer and does not establish that disagreement drove the gain.
Ignoring backward constraints requests 67 and 124 cells, exceeding the
limit. The full construction needs 12 and 17. This is inductive synthesis
of previously absent wiring in an engineered copy language.

The post-hoc repair solves for an injective integer coordinate on the
inferred circuit. Each command must translate surviving cells by one
common amount in {-1,0,1}. The occupied source regions are learned
separately on either side of zero and at zero. Repeat the rule into
unused capacity and reject inconsistent proposals. A translation is a
human-supplied hypothesis, the two displacement vectors and domains are
inferred. The graphs have 32 registers and 137 or 203 D01 nodes. The
navigation graph learned motion in both directions and deletion on just
one side on a new insertion. The other circuit has only one side.
The bound is real. On deque 33 insertions followed by 32 removals
require the first tag again. That tag has left this circuit after the
33rd insertion. Perfect test accuracy does not extend to arbitrary length.

## Falsification and stop

Chronological, shuffled and reversed rebuilding with the same prior
recover identical graphs. Refit from 32 cannot establish retention.
The conventional family identifies a single compatible item at eight.
It is a privileged ceiling check, not a measured CPU comparison. A
fresh Python child checked each of 44 feasible color/raw pairs with
the actual interpreter, including a no-op perturbation of an unreachable
input mapping. The sham is weak. A separately coded two-list reference,
a table evaluator, the logged purchases and forecasts, fresh counts,
targeted edits, restores and earlier failures were checked by the same
author. No independent signoff. No pass or move to E.

From this directory with PYTHONPATH=.. and one CPU thread:

    python interface.py > /tmp/transport_tapes
    python run.py /tmp/transport_tapes > /tmp/transport_scores
    python post.py > /tmp/transport_post
    python audit.py | cmp - audit.txt

Timings vary. post.py and audit.py use the saved receipts. The most
important next falsifier is whether a trained experimenter can protect
future readout coverage while generating structural tests, on a source
where a supplied exact family and canonical pooling cannot end the
comparison before it starts.
