# Training-rule test on graph revision

Prospective decision for the evidence branch. This is a bounded test of the
training rule used by the deployed graph scorer. It is a development study.
The estimand does not include experimental purchase decisions. No change
to a worker's registered analysis.

Learn one function that assigns weights to observed candidate errors,
optimizing through four updates of a fresh graph scorer. First train the
common editor I0 with the equally weighted exam. Copy I0 and run two
lineages with identical data, starts, steps and optimizer resets. In
each of three rounds freeze the current editor as teacher of its own
successor. In the practised control always freeze I0 as teacher of the
continuing student. Both have the same number of memory slots (one frozen
teacher plus one student), gradient operations and examples. Compare both
to the frozen I0 discovery and uniform weighting. Identical generation-one
outputs are mandatory. No test selection among later generations.

The data are cached costs from real fresh fits on synthetic problems.
The editor gets costs on seed 930001. Independently initialized recipient
rankers receive a common 24-step stream from 933001. For each of three
editor starts evaluate eight paired recipient starts on both a pooled
ranker and a different pointwise architecture. Use 934001 with 96 donor
groups and eight withheld operations at 32 labels. No interval treats
the five recipients or eight starts as independent donor groups.

Require a positive mean loss reduction from the third descendant over
the third practised control, frozen I0 and equal weights for every start
and architecture. Require the donor-paired 95% lower bounds to be
positive and the last descendant to beat its previous generation.
Otherwise reject a robust recursive gain. Even success is specific to this
graph-scoring procedure. The two lineages share precomputed trajectories
and cannot change which evidence was gathered. No general RSI claim,
no human baseline and no claim of net computational savings.

```sh
python evidence/horizons.py actions.npz train_r.npz 932001 16 horizons.json
python evidence/routing.py recipient 933001 64
python evidence/routing.py evalnew 934001 96 --novel
python evidence/lineage.py train_r.npz recipient.npz evalnew.npz lineage.json
```
