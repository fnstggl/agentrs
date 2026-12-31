# Concealing one accepted handle

Use the same interpreter and environment as [the main checks](read.md).
An optional `--save` path emits the case rows underlying each digest.

```sh
python -B -m snap.review.read_hidden | cmp - snap/review/read_hidden.json
python -B -m snap.review.read_hidden active | cmp - snap/review/read_hidden_active.json
python -B -m snap.review.read_hidden rival | cmp - snap/review/read_hidden_rival.json
```

Consider one instance with the stipulated random prior. Give an
examiner the class, display polarity, all colors in original acceptance
order, and the locations of the first six accepted nonhome handles.
Hide the seventh location. Uniform proposal and rejection give a
uniform distribution on the remaining legal sites conditional on the
revealed prefix. Conditioning on colors adds no location information.
This relies on hiding the last **accepted** site, rather than choosing
one by its position in the sorted table.

For a fixed measured transcript, the likelihood of a candidate with
e displayed mismatches is proportional to 19 to the power −e. The
.05 channel acts after the orientation flip, independently at each
tick. The policy's earlier-action probabilities cancel on conditioning
on the same replies if its random choices are independent of the
device given its inputs. Each admissible site is compared using exact
squared distances, with its original position in the low bits of the
comparison key to break ties. The reader retains the acceptance order
and explicitly compares the true member with the physically sorted
simulation. It independently checks the largest differing alias in
each row against a freshly sorted simulation and paired-state witness.

For every goal tick the examiner can choose the more probable clean
bit given the posterior. This maximizes unrestricted expected tick
accuracy under the stated conditioning. All voting and evidence sums
use integer weights 19 to the power max(e)−e until final division.
`mass` is the mean largest posterior probability of a position.
`with_alias` counts measured tapes allowing a different clean goal
response with exactly the same clean paid vector and disclosed
parameters. `max_diff` is the largest number of disagreeing goal ticks
from such a single relocation. `jump`, `walk` and `q` average the
conditional optima, with equal total numbers of ticks for both types.

| Schedule | Orders | Nearest Q | Capture Q | Aliased Nearest | Aliased Capture |
|---|---:|---:|---:|---:|---:|
| Plain | 16 | .98384 | .98408 | 7 | 7 |
| Plain | 32 | .99334 | .99397 | 5 | 6 |
| Cover | 16 | .98995 | .98442 | 6 | 7 |
| Cover | 32 | .99674 | .99170 | 5 | 6 |
| Local | 16 | .98044 | .97467 | 8 | 7 |
| Local | 32 | .99131 | .98946 | 7 | 5 |
| Active | 16 | .99396 | .99500 | 4 | 3 |
| Active | 32 | .99984 | .99862 | 0 | 3 |
| Rival | 16 | .99871 | .99404 | 2 | 4 |
| Rival | 32 | .99999 | .99990 | 0 | 0 |

On Local Capture at 32 in group 1215201, moving the last accepted
positive handle from 30 to 162 preserves all 128 clean paid responses
but changes 199 of 3,072 clean goal responses. A command at 116 from
reset separates the two layouts and can be padded to a legal order.

This conditional calculation illustrates how exact position recovery
and useful prediction can differ. Each number bounds expected
performance under that particular posterior. It is neither a cap on
the realized score nor a confidence bound on a population. The
calculation assumes independent ideal draws for the stated prior,
conceals the generating seed and forbids side information from
another paired experiment. A solver given fewer observations can have
larger error. The result cannot establish how much larger or whether
learning is needed.
