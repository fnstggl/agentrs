# Independent replay of terminal continuation training

All 256 batches reconstructed from the seed schedule. Each input array
and target stack matches its public batch digest. Bills match individually
and in total. The checks use independent transition simulation, extension
matching, deduplication, feature construction and pair tests. They also
compare every complete current-bit plus future vector to the exact stable
partition of the training device. The device classes enter this check
only. Replay receives event tokens, a signed sparse observation matrix
and purchased future bits. Only the first two enter the network.

There were 196,608 initial requests costing 811,823 events. Adding
continuation purchases brings these to 2,118,260 requests and 12,694,853
events. Some unmeasured positions name the same extension. Thus 2,192,349
such positions require 1,921,652 extra requests. The four passes reuse
the same data. The 3,493,902 eligible pairs are ordered with no diagonal,
so each unordered pair occurs twice. The two loss components separately
average over selected positions across each batch. Episodes with more
eligible pairs receive more weight in the pair term.

| Feedback | Positive pairs | Positive future bits | Source pairs outside source mask | Source bits already visible |
|---|---:|---:|---:|---:|
| True | 756,814 | 684,953 | 0 | 0 |
| Shift one | 1,568,430 | 685,142 | 1,076,580 | 129,267 |
| Shift two | 1,542,800 | 684,946 | 1,066,084 | 129,041 |

A shift moves complete future arrays within a batch. The receiving
example keeps its features and both scoring masks. Alternating device
sizes mean a shift of one always switches size, while a shift of two
preserves size. Both controls disturb the scored target distribution
as well as the pairing. Interpret a difference accordingly.

Eligibility checks shared measured extensions of lengths zero through
two. A longer paid suffix can still prove a conflict. Of the locally
eligible ordered pairs, 294 have such a witness across 130 episodes
(22 pairs at 16, 272 at 32). The direct fixture in the tests exposes this
distinction. Full depth-two measurement does recover the exact behavioral
distinctions on these devices. Its sufficiency follows by partition
refinement. The observational mask before extra measurements is weaker.

## Replay scope

Each of 1,024 updates per mode was repeated in memory. The reader
reconstructs labels, shuffling and losses, sharing PairNet and PyTorch's
optimizer with the run. All initial and pass-end weight digests, loss
means, peak norms and ordered batch/loss/gradient trace hashes match.
The maximum pre-clipping norm was 1.513, below the cutoff of five.
Local comparisons also matched the model and optimizer tensors and
step records in all twelve pass checkpoints. There is no elapsed-time
assertion. The compact replay digest for each mode commits to its full
history excluding times.

The small tests separately evaluate signed masks, pair features, both
rounds of GRU gates, logits, masked softplus loss and derivatives against
the implementation. Every parameter tensor has a finite nonzero gradient
on each checked batch. Other checks cover the six event permutations,
both polarities, the exact purchase boundary and changing every newly
purchased reply with unchanged network inputs. Source inspection and
these checks found no use of latent state or assessment replies by the
training model. This is a code and replay check, with no isolation proof
against arbitrary code execution and no deployment grade.

## Separate post-hoc overlap check

The training law uses independently drawn iid devices only. A different
generator can still produce a familiar function. On all nonempty words
there are 5,317 distinct training functions. Enumerating the copy family
gives 36 functions with two reachable response classes after the first
event and 96 with four. All 36 two-class functions occur in training,
in 274 episodes. No four-class copy function occurs there.

`check_overlap.py` reads no learner, transcripts, outcomes or scores.
It reconstructs device draws and compares all 786,432 training and
test-pair combinations. A product traversal starts at both resets and
compares the replies at the target of **every** reachable common event,
including a return to reset. This checks exactly the nonempty words.
A second check refines behavioral classes and numbers reachable
successors in access order. It agrees on every comparison, including
different nominal sizes. Event identities and output polarities are
held fixed. The check does not search for matches up to relabelling.

The vectors in `overlap.json` use index order 0 through 31. Exact training
matches occur for 19 iid3, 12 iid4 and 15 copy devices. In the copy
group the exact match flag coincides with the two-class behavior flag.
Consequently a comparison split by that flag also changes complexity.
Generator separation holds. Functional novelty is partial, and equal
functions need not imply equal input samples or memorization. The
diagnostic makes no change to the planned tests.

## Reproduction

From the evidence directory, using the original CPU PyTorch build for
bitwise replay, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest splice.review.test_course_check
python -m splice.review.check_overlap | cmp - splice/review/overlap.json
python -m splice.review.check_course | cmp - splice/review/course_check.json
```

Use `--purchases-only` for a shorter check. Add `--local` to full replay
when all original pass checkpoints are available. Neither command writes
weights. The tests and post-hoc comparison are separate from the training
entry points.
