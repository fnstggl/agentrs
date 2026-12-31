# Independent reconstruction of the two-bank practice

From the evidence root, with one CPU thread, run

```
python -B -m unittest reserve.review.test_practice_audit
python -B -m reserve.review.practice_audit
```

Adding `--cache work/.cache/reserve/practice` checks the original local files and reconciles the historical meter totals. New clocks on regenerated files will differ. The emitted JSON is the same for either check against the original records. Each archive entry gives the train and validation pairs of SHA-256 digests, first for ordered purchased histories and second for ordered inferred target triples.

The reader regenerates each random installation and order from the specified streams, with tail replacement or index rejection for sampling. It independently keeps all attainable bench sets as an integer bitset. A placement adds one currently free eligible bench to each possible set. An order under Fill needs a nonempty family of placements. Reserve additionally needs at least one placement omitting each bench, which can be a different placement for each outage. A refusal leaves all prior possibilities intact. Every bit also agrees with the separate Hall-constraint reader. Tests compare with explicit matching enumeration and challenge the reader with corrupt histories.

All 8,512 experiments match the individual and split commitments. The local cache check also matched all purchases, metadata fields, prices and reported sums or maxima. Total work was 272,384 resets, 3,813,376 tokens, 272,384 final reads, 3,813,376 replies and 4,358,144 charged actions. The logged wall and CPU values are sums across individual sessions and peak memory is the maximum reported process high-water mark. This does not certify clocks, process isolation or rerun speed.

The training data loader checks the history number and index, then retains only purchased words and displays. No source labels or endpoint assignments occur in that payload. Seeds are public and permit reconstruction by a reader. The verification of the code path does not establish secrecy. The supervision is deliberately equivalent to a structural label. Two distinct classes each need two placements in the future Fill experiment. The first three requests always fit. The fourth is denied exactly when their endpoint pairs intersect, even for a prefix collected under Reserve. Among 128,000 training and 8,192 validation interventions, 51,190 and 3,271 respectively yield this denial.

At least 3,998 training and 249 validation pairs already have a direct Fill probe in their own prefix. These counts require two occurrences of both classes before any third active class appears. Interleaving, idle inputs and excess repetitions are harmless. Indirect deductions can extend this subset. A new charged intervention need not add information. The paired labels are also correlated through shared devices.

Ignoring names, practice has just two graph shapes, the complete four-by-four bipartite graph with two incident or disjoint edges omitted. Both occur in both splits. Every larger paired support uses ten benches and contains a triangle. In group order the counts are 14, 14, 17, 14, 14, 18, 17 and 14. This tests structural extrapolation relative to practice, while validation shares the training shape family. The comparison does not establish discovery of the laws or a performance advantage.
