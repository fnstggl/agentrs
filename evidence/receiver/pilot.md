# What a frozen graph could have learned from these purchases

[Decision rule](screen.md) on 16 paired generator draws. Development
only. No practice, deployment deadline or claim about general accuracy.
Both conditioning scales match every paid answer on a fresh fit.

| Buyer and selection | Latch at 16 | Recheck at 16 | Latch fresh 32 | Recheck fresh 32 |
|---|---:|---:|---:|---:|
| Fixed prior | 3,528 | 3,595 | 3,842 | 3,822 |
| Fixed extended | 3,521 | 3,598 | 3,840 | 3,819 |
| Entropy prior | 3,494 | 3,574 | 4,080 | 4,054 |
| Entropy extended | 3,503 | 3,574 | 4,080 | 4,054 |

Out of 4,096 per column. With the 16 program frozen the fresh
32 sign fit kept every structural result above at its 16 value.
Both scales score 4,096 in each control cell, including Route.
At 16 the extended solver on Entropy recovered 5 and 6 of the
16 approval predicates and no full behaviors. At 32 it recovered
all 32 approvals and 12 and 11 full behaviors. Each structural
posterior retained one or two descriptions. **None** of these
remaining disagreements is an unavoidable short-word alias of
the selected program and the truth. Shorter probes might have
sufficed had they been requested in a different order.

## Paired error bound

Fix the random tape for a generator group, including deployment
randomness. If both policy versions have identical first 16
purchases, every admissible deterministic construction given
that information must export identical bytes. Both see the same
256 goal words. Even giving the sign fitter an oracle, the
two output vectors must agree everywhere or disagree everywhere.
If the truths differ on d goals, the sum of their misses is
at least min(d,256−d). This is pathwise under the common tape,
and holds in expectation under the same conditional randomization
law by coupling. It need not hold for a single realization with
different coins.

In [the actual tapes](limit.json) all fixed pairs and 12 entropy
pairs have that collision. At 32 the Entropy floor of 78 already
exceeds the 58 misses of a genuine fresh competitor. Even a perfect
solver on separated pairs cannot win both 32 comparisons on this
panel. At least 21 of those 78 forced misses have to be released
to allow a strict pooled win against this score. This is a panel
bound for **this buyer**. A change to acquisition changes the
fresh solver's evidence and requires rerunning it. The fixed
floor of 123 permits a win in principle. Neither floor establishes
any population claim. See the [separate support argument](review/receiver_count.md)
for exact identification across the public prior.

## Cost and follow-up

The two screen runs took respectively 112.97 and 77.80 CPU
seconds including all acquisition and cold selection. Separate
16/32 grading used 28.38 and 32.98 seconds. Each bought 2,560
replies with one reset per reply. Fixed used 7,200 deliveries
and 1,120 retries, Entropy 6,980 and 1,010. Check the [recorded
costs](report.json) for work, peak resident KiB and all outcomes.
Compiler and design labor and independent checks are outside
these times. The diversity scan capped at a million descriptions
marks counts above the limit unknown. It never restricts either
competitor. Reproduce with the [libraries](review/solver.md)
and an empty writable scratch directory in `D`.

```sh
for b in fixed entropy
do
    for p in buy 16 32
    do
        python -m receiver.screen "$D" "$b" "$p" || break 2
    done
done
python -m receiver.archive match "$D"
python -m receiver.report | cmp - receiver/report.json
python -m receiver.limit | cmp - receiver/limit.json
```

The first revision will test learning to expose **conditional
loss of eligibility** before freezing. Keep all old tapes, compare
new purchases to exact planning, and give fresh solvers every
new observation. Distinguish better questions from better
construction of the executable guards.
