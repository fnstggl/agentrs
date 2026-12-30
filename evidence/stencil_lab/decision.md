# D09 · frozen visual development draw finished, G2 fails

Keep the same-prior rebuild. Retire the image proxy after its second
study. No promotion. The design and rules date back to
the [frozen draw](https://github.com/fnstggl/agentrs/tree/e67ecc18faffbc4588f1ac0b08de4f8146d95510/evidence/stencil_lab).
All 64 cases are included. This is a controlled system identification
study with a supplied form (agreement of medians), passive examples and
a learned site-ranking prior. The join is engineered. The learner chooses
connections, the number of groups and a binary readout. No new primitive,
paid experiment policy, independent source transfer or recursion was shown.

## Three-group results

16 devices, each with 128 fair and 128 spatially correlated held sites.
An image reveals 16 binary labels. At 16 images there are 256 labels,
at 32 there are 512. Each column is a fresh fit of a binary head. Only
the locked arm tests the proposed retained representation under the
original criterion. Higher accuracy is better.

| Strategy | 16 | 32 |
|---|---:|---:|
| Fixed central site | 2893/4096 | 2893/4096 |
| Design with twice the initial eight | 2617 | 2893 |
| Retain from eight, lock at 16 | 3314 | 3485 |
| Reopen the graph at 32, secondary only | | 4096 |
| Fresh same-prior search | 3288 | 4096 |
| Conventional search including the join | 3030 | 4053 |
| Cold learned site scores without the join | 2706 | 3549 |
| Scrambled site scores | 2547 | 3244 |
| Random starts and ranking | 2534 | 2562 |
| Replace one site in the locked graph | 3165 | 3304 |
| Sham or restoration | 3314 | 3485 |

Real evidence beats replay by 17.02 points at 16. Compared with a fresh
search with the same prior the difference is +0.63 points [-0.61, 2.03]
at 16 and -14.92 [-22.44, -7.52] at 32. Even compared with conventional
search the 16 difference is +6.93 [-0.12, 14.99]. Paired bootstrap, 20,000
draws of 16 whole devices with seed 902. Descriptive intervals under
one trained prior, no simultaneous or independent-history claim.

## What failed

1. All eight wrong locks on the harder devices already made 30 to 47
   errors on the 256 paid responses. In every one, fewer than two of
   the three correct neighborhoods met the rank-product cutoff. Thus
   the exact graph was unreachable by joining eligible pairs. Local
   search also failed on these devices. Two hit join safeguards. The
   other eight locks recovered the exact grouping. This is direct
   evidence of a search bottleneck. It leaves open whether another
   algorithm could identify the answer from those observations.
2. Fresh head fitting at 32 changed seven heads, gaining 171 correct
   predictions. Even choosing each output by majority of the held
   answers within each feature bin leaves 606 mistakes out of the 611
   observed. This hindsight bound is computed after scoring. No held
   outcomes go to the learner. The lost distinctions are structural.
3. Reopening changed eight graphs. Both reopened and fresh searches
   recovered all 16 true layouts. The retained search cost 13.13 CPU
   seconds cumulatively versus 8.31 for the fresh 32 rebuild on the
   harder devices. It used 32,267,655 versus 18,438,660 candidate votes.
   Reuse did help some local searches avoid a join (11 exact versus 4).
   That saving did not repay the earlier search. These are search costs,
   not matched total compute. Practice used 1,191,168 responses. Full
   draw search across arms used 183.22 CPU seconds and deployment 48.02,
   excluding setup, practice, simulation, audits and interruption overhead.
4. The cut hurts performance but leaves it above fixed. The [exact
   control](influence.md) explains why even a correct graph retains
   predictive information. This does not excuse the failed comparison.

Two-group locks and same-prior restarts both got 4096/4096 at both caps.
The conventional solver also saturated at 32. Every keep and relabel
arm scored 4096/4096 at both caps. The control sample cannot certify
the required harm bound. Lack of a strict advantage independently vetoes
G2. No basis to run a confirmation campaign on this source.

## Reproducibility

[Recovery](recovery.md) preserves both interruptions. From evidence in
a clean working copy, use one OpenBLAS and OMP thread. Decode the two
earlier shards and then concatenate the four base64 chunks of part 3 in
numerical order before decoding. Check the payload digests in manifest.json.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base64 -d stencil_lab/weights.npz.b64 > stencil_lab/weights.npz
base64 -d stencil_lab/part1.xz.b64 | xz -d > part1.jsonl
base64 -d stencil_lab/part2.xz.b64 | xz -d > part2.jsonl
cat stencil_lab/part3.xz.*.b64 | base64 -d | xz -d > part3.jsonl
python -m stencil_lab.assemble draw_all.jsonl part1.jsonl part2.jsonl part3.jsonl | cmp - stencil_lab/manifest.json
for name in audit reproduce contrast localize
do
    python -m stencil_lab.$name draw_all.jsonl | cmp - stencil_lab/$name.json
done
node stencil_lab/influence.js | cmp - stencil_lab/influence.json
python -m unittest stencil_lab.test_recovery pool_lab.test_pool pool_lab.test_receiver
```

The audit checked 3,758 local starts and 1,728 fresh graph/head fits.
Replay matched all 64 eight-image prefixes and 123 retained initializations
across actual and repeated evidence. Eleven regression tests passed after
correcting an initial invocation of a nonexistent test_pool_lab module.
These checks use separately implemented scoring in the same development
workspace. No external approval, matched full-cost confirmation or gate
change follows.
