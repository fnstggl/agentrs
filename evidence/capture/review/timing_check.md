# Replaying the one-inquiry screen

Run from evidence with the raw paired, timing and per-prefix paired support
records in their original layout.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m capture.review.timing_check capture/.cache
python -m unittest -v capture.review.test_timing_check
```

The reader uses the public draw specifications and recorded first-15
program banks. It implements separate arithmetic, enumerates the syntactic
frequencies of the expressions in each bank and verifies truth membership,
exact fit, orientation and prior weights. It independently regenerates
the slate, calculates terminal votes on the specified mock inputs,
partitions replies, checks integer utilities, entropies and stable choices,
and filters the first-15 bank by each actual acquisition prefix.
It verifies every lock's selected tree, surviving count and mass, the
prefix commitments and scheduled measurements, the re-fitted signs,
fresh trajectory digests and reported score fields. The original 16 and
32 plans and scores agree with the earlier paired records.

All 80 cases, 2,560 offers, 480 arms, 1,440 selections and 2,880 grades
matched, including the 24-purchase diagnostics. The 400 replayed arms
charge 12,800 purchases. The 80 originals reuse existing tapes.

| Arm | Terminal errors at 16 | Fresh 24 | Fresh 32 | Frozen 16 at 32 |
|---|---:|---:|---:|---:|
| Original | 188 | 41 | 16 | 188 |
| Blind | 122 | 14 | 0 | 122 |
| Entropy | 0 | 0 | 0 | 0 |
| Value | 19 | 0 | 0 | 19 |
| Late | 188 | 41 | 0 | 188 |
| Repeat | 188 | 188 | 188 | 188 |

Each column sums over 10,240 terminal readings. Cases share groups and
the same goal inputs. No retained sign changed. The late schedule changes
the displaced measurement as well as the timing. It repeats a previous
query on 72 cases. The blind alternative also eliminates the residual
32-purchase error in this sample.

## Remaining ambiguity

Only nine histories had more than one program at 15. Entropy and value
chose different offers only for group 7 Copy. At 16 the entropy choice
left 183 programs with a disagreement on every fresh terminal input.
The selected program carried 384/38,240 of the compatible prior and
scored 128/128 against this draw. Its conditional mean accuracy on those
inputs was 3,054,752/4,894,720, with unrestricted conditional maximum
3,309,632/4,894,720. The value branch scored 109/128 with conditional
mean 3,566,496/5,234,688. On group 9 Copy both early policies retained
two alternatives disagreeing on 25 inputs. The original 32-purchase
choice on that case reached the unrestricted conditional mean maximum
46,976/49,152 and still missed 16 actual terminals. A realized score
can lie on either side of a mean over possible devices.

In the receipt, each non-singleton arm records counts at 16, 24 and 32,
then fresh terminal misses at those budgets and the number of final
goals with disagreement. The ambiguity section includes integer
numerators for the selected program and the best separate answer on
each observed terminal input. It uses the supplied single-device prior
and prefix evidence alone. These calculations follow selection.
A test fixture shows that forcing a compatible program after every
possible reply can sometimes reduce expected utility. No such negative
difference occurred among the recorded offers.

## Scope

The reader's author supplied the original inverse method. Completeness
of its initial recorded banks is assumed. The review does not rerun
that method, independently establish its coverage, recompile D01 bytes,
or reconstruct elapsed costs. Graph records are checked for consistency
and raw arithmetic predictions are compared with archived execution
digests. Hash agreement establishes record consistency. It cannot
establish physical timing. These are finite development observations
without evidence for a learned policy or a gate decision.
