# Reading the periodic and repeated delivery tests

This is an internal reconstruction of the two engineering diagnostics.
I contributed the Rival inverse. This check treats the reported search
offers as inputs. It does not approve that inverse, reproduce its
unselected trials or verify medoid ranks. The separate world, machine,
tape and target readers provide public stimuli, noise, truth,
canonical graph construction and independent D01 execution. The
new readers reconstruct the decisions that use those offers.

## Service

The [service reader](read_service.py) checked all 840 requested
releases on the 40 Cover histories. It regenerated the prefix, compared
the immutable graph and metadata, interpreted all samples, refit the
sign and checked all 4,096 target ticks for each release. It reconciled
the stated work counters, serialized state before and after each call,
input and artifact hashes, head cost, cumulative charges and eligibility.
An incremental update was checked by independent suffix losses and a
full prefix recount. The other caches recheck the entire prefix.
Repeated full and fast calls at identical deadlines agree with their
recorded cached counterparts whenever a rebuild was requested.

All releases were on time by their receipts and scored 1. Each cache
reused the preceding program in all 120 opportunities after its first
fit. There is no empirical evidence for refresh quality here. The
ordinary cache checked 3,040 old-program orders, versus 640 for the
incremental method plus 640 on initial recounts. Each stream also
refit the head on 3,680 orders in total. The maximum retained state
was 61 bytes for the ordinary caches and 82 for incremental.

| Mode | Requests | CPU seconds including common purchase |
|---|---:|---:|
| Fresh | 160 | 46.685 |
| Fast | 160 | 14.393 |
| Cache | 160 | 9.986 |
| Narrow | 160 | 3.173 |
| Increment | 160 | 9.050 |
| Final | 40 | 15.062 |

[The receipt](read_service.json) lists per-class means as quality,
individual request CPU, cumulative request CPU and cumulative CPU
including one common purchase. The pooled savings relative to Fresh
including purchase were 78.61 percent for Cache, 80.61 percent for
Increment and 93.20 percent for Narrow. Increment saved 9.37 percent
over Cache. No comparison in the receipt attains 20 percent savings
in every class at every deadline. The first deadline gives a cache
no preceding fit. The single Final call has a different workload.

## Late evidence

The [late reader](read_late.py) regenerated the openings, all periodic
and spread orders, their noisy replies and the common noise indexing
of both tails. Each case contains 24 shared orders and two eight-order
alternatives, hence 40 actual orders and 1,480 moves across both
branches. A real or neutral endpoint uses only 32. Duplicated and
mutated records add zero measurements. It checked the exact paid
losses of the old and proposed programs, earlier-program tie retention,
prefix data, charges and grades of all 320 scored decisions. The
mutation also has a reconstructed program and a post hoc sign fit.
Its goal hits are a sensitivity calculation, outside the scored arms.

[The late receipt](read_late.json) contains means by class and a
separate observational stratum. Each units row gives group, law,
zero-based first clean mismatch order, mutated sign and both losses,
mutated digest and post hoc hits, then measured arm qualities. No
recorded decision missed its cap. As an additional sensitivity, adding
all ancestor acquisition blocks and the initial fit and sign where
an earlier release is reused also gave zero misses.

* The 16-order program's sign was unchanged at 32 in all 40 cases.
  Warm reopening updated 22 programs. It retained 18 on ties.
  Reopening and Fresh Whole agreed on every resulting graph and
  calibrated score. Repetition retained all 40 earlier programs.
* Among 21 cases with a first clean mismatch after order 24, frozen
  mean accuracy was .37012, reopening and Fresh Whole both .72627,
  and the recorded Rival .80284. This subset conditions on realized
  outcomes. Replacing all final-eight replies by their complements
  changed all 40 offers and resulting programs, raw outputs and
  calibrated displayed outputs. A sensitivity to changed evidence
  alone does not establish useful transfer.

## Conditional limit from periodicity

This is a separate post hoc mathematical diagnostic. It assumes
uniform legal draws, a common buyer and algorithm stream, and goal
inputs and noise independent of the hidden ages under the stated
population law. It treats the fixed goal words as common stimuli.
Neither the evaluation seed nor the hidden orbit is available to
the live procedure.

The first 24 orders are constant or period four. Each measured tick
has a complete 32-age history, so every within-residue rearrangement
preserves its clean reply. In Wide and Deep simultaneously add
4j modulo 32 to all 15 active ages and recanonicalize. This gives
eight distinct equally likely partitions conditional on that orbit.
A nonidentity rotation has even cycle lengths and cannot stabilize
a 15-element active set. For Lag take all legal positive ages with
the same residue. For Keep and Reverse the orbit is trivial.
Noise has the same likelihood on these equivalent early transcripts.

Give a frozen method the entire orbit and the target input streams.
Allow any common vector of levels, even if infeasible as a graph,
and an arbitrary late sign for each possible hidden member. For a
pair of equiprobable alternatives A and B with N target ticks the
mean accuracy cannot exceed

    1 - min(Hamming(A,B), Hamming(A,7-B)) / (2N).

Each disagreement after choosing the relative sign costs at least
one error. The pair uses a shift of 16 for the eight-member orbits.
In the seven-member Lag orbit pair consecutive legal ages in order
and fix the last one. For the full orbit enumerate signs up to global
reversal, at most 128 patterns. For each pattern choose the modal
oriented level independently at each tick. Maximize the resulting
total hits over all sign patterns and divide by the number of
members times N. This gives the exact optimum of the relaxation.
A brute force test on short vectors checks the sign optimization.

| Law | Mean pair upper bound | Mean orbit upper bound |
|---|---:|---:|
| Lag | .57048 | .35289 |
| Wide | .71272 | .60582 |
| Deep | .70773 | .60149 |

These are conditional averages over hidden alternatives, then means
over the eight observed orbit and stream choices per law. A realized
score can exceed its conditional bound. In particular, the realized frozen Lag mean
.37769 exceeds its orbit bound. No result applies to freely redesigned
early inquiries, an actual rebuild or the full population without
further assumptions.

## Reproduction

From the evidence directory, use a single numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest despike.review.test_read_time
python -B -m despike.review.read_service | cmp - despike/review/read_service.json
python -B -m despike.review.read_late | cmp - despike/review/read_late.json
```

Negative checks alter the preceding state, comparison count, decision,
byte lock, prefix, sign, cumulative CPU, delayed evidence and retention
flag. These checks cover the delivered records only. They cannot
attest processor clocks, hidden state isolation or actual chronology.
