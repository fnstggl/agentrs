# Independent check of shared field visibility

From the evidence root, run

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest -v prefill.review.test_visibility_check
OPENBLAS_NUM_THREADS=1 python -B -m prefill.review.visibility_check
```

Compare with [visibility_check.json](visibility_check.json). The checker
requires the recorded source files and verifies their digests. It draws
the 16 forms and all fresh words independently using the declared random
streams. For each writer it stores the three accepting keys affected by
an explicit entry. It then maintains a separate default value at each of
the 21 keys. Accepting a default has no write effect. A line break sets
the visible score and leaves the defaults unchanged.

The sole shared graph construction step calls the public compiler. The
checker verifies the serialized digest, parses the emitted D01 operations,
checks operand types, bounds and resource charges, then interprets the
nodes with simultaneous writes. Each intermediate rating agrees with
the independent field simulation for both the reference and the installed
behavior. The host port, source draws, goal words and host replies are
separate comparisons. The reader reconstructs every witness transcript,
prefix commitment, reversal fit, stored goal digest, installed hit count
and offset control. Elapsed times and peak memory are outside the check.

## Findings

All 80 records agree across 560 witness and 10,240 fresh replies.
The largest observed graph uses 76 nodes, 8 cells and 4,018 bytes.
Its static charge is 1,434. Installed hits out of 2,048 per kind
were 2,048 each for keep and invert, 949 for route, 957 for last and
881 for total. The two mandatory purchases suffice to recover the
reversal and identify every nonzero shift. Under both structural
changes, two linked probes have identical visible scores before
acceptance and different final replies. Their installed terminal values
also coincide. In all 16 pairs, the two structural laws differ precisely
on the double write and the write followed by zero. This witness choice
uses privileged addresses for diagnosis only.

| Count | Per seven-query witness | All 80 witnesses |
|---|---:|---:|
| Resets | 7 | 560 |
| Replies | 7 | 560 |
| Packed tokens | 25 | 2,000 |
| Rating settings | 20 | 1,600 |
| Explicit entries | 8 | 640 |
| Default invocations | 5 | 400 |
| Key choices | 13 | 1,040 |
| Line breaks | 5 | 400 |
| Legacy buttons | 18 | 1,440 |

Every leading value, explicit argument and line break sets a rating.
Explicit entries and default calls each select a key. The preserved
`buttons` field counts all tokens after the leading value, so it exceeds
key choices by exactly the number of line breaks. Fresh evaluation
counts in the receipt describe separate grading work. They consume no
purchases from a witness.

## Bound on exact identification

Partition the 21 writers into seven nonempty blocks. On adding a new
writer to a partition with j blocks, there are j existing blocks to
choose from. The other possibility creates a singleton from a partition
with j−1 blocks. This recurrence gives the number of write partitions
without naming slots. For each partition, order blocks by first writer,
then assign three readers per block by successive binomial choices.
This gives 15,022,520,701,756,680,706,513,920,000 distinct link relations.

A link can be tested by writing two once and accepting after a diagnostic
line break. Two writes of two distinguish the laws on any linked pair.
Each diagnostic operation separates the three arguments 0, 2 and 4,
including floor mean. Initial zero writes pad each witness to five
explicit entries with positive probability in the goal law. The link
relation also determines every transition of the per-reader simulator,
so slot renamings introduce no further distinctions.

At fixed sign, the two commissioning replies are constant over the two
structural families. With F link relations there are 2F functions and
at most 7ⁿ transcripts after n further purchases, even with adaptive
questions. Since 7³³ < 2F ≤ 7³⁴, guaranteed exact identification needs
at least 36 purchases. Under a uniform full-family prior, the probability
of exact identification by purchase 32 is at most 7³⁰/(2F), about
0.000750185. This bound concerns exact recovery under the full prior.
It gives no ceiling on partial prediction quality or on the finite
sixteen-group panel.
