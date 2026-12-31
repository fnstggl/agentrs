# Remaining predictive headroom on Rival at 32

After all selections, enumerate the **joint** conditional support from each
32-order Rival tape for the 24 changed devices. The calculation uses the
factor reader described in [the readback](read.md). Given a count table
for each variable conditioned on its remaining neighbors, traverse every
positive choice in reverse elimination order. The released bytes and
raw tape already passed the deployment reader. No goal-dependent program,
offset or optimizer choice is exported.

The terminal diagnostic finds 6,296 compatible law/table pairs across the
24 tapes. Each passes all 32 ordered replies. Every generating pair appears
exactly once. All twelve nonsingleton supports permit different replies on
the fixed fresh words. Only the Yield case in group 1046402 permits multiple
laws, with respective counts 4, 6,101 and 24 for Direct, Yield and Dwell.

Assume a single changed installation, equal prior on the three changed
laws, independent uniform ternary entries and the offset identified by the
openers. Use only its transcript, independent policy randomness and the
mechanics. Equal likelihood of recorded orders follows by induction on the
common replies. Thus each compatible pair has equal conditional mass.
Under this model, the unrestricted conditional optimum chooses the most
frequent reply on each word. Its accuracy is the sum of those frequencies
divided by 256 times the support size. The same denominator applies to
the vote counts for each fixed released predictor. The best score for a
single compatible body provides a tighter bound if that additional
restriction is imposed. Here it is an examiner diagnostic depending on
the word list. A second calculation conditions on the true law as well.

| Grouped by observed law | Unrestricted | Best compatible | Released Project and Medoid | Unrestricted with known law | Released with known law |
|---|---:|---:|---:|---:|---:|
| Direct | .828493 | .813792 | .813229 | .828493 | .813229 |
| Yield | .797346 | .780313 | .777102 | .797487 | .777212 |
| Dwell | .985107 | .985107 | .985107 | .985107 | .985107 |

All entries are averages of conditional expectations, equally weighting
the eight records in each row. Use the final two columns for conditioning
on membership in a law stratum. Even granting the law, average available
gain is under .021 here. Individual tapes can have more headroom. Realized
goals score one actual board per tape. These means do not limit a realized
paired gain, future groups, other policies, pooled evidence across related
devices or access to generation seeds. No uncertainty or promotion claim
follows. New development evidence is examined after release.

Using the environment and native helper in [the readback](read.md) run

```sh
python -B -m carousel.review.read_terminal | cmp - carousel/review/read_terminal.json
python -B -m carousel.review.read_grade restrict-plain restrict-pulse restrict-pairs restrict-mixed restrict-rival restrict-single | cmp - carousel/review/read_restrict.json
```

For the additional Restrict stage, all 960 released programs and 1,440
grades passed the deployment and fee checks. All were eligible with
perfect controls and stable calibrated offsets. This additional
verification takes the search and nomination decisions as supplied.
