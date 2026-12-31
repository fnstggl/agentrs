# A change of reply can be a distraction

[First revision](practice.md), 16 independent generator groups.
Each entry uses all 4,096 terminal ratings in one law. A common
compiler, posterior and chooser separate the four buyers.
The [records](paired_report.json) include both search scales.

| Purchases | Pairs separated at 16 | Forced misses | Latch at 16 | Recheck at 16 | Latch fresh 32 | Recheck fresh 32 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 0 | 123 | 3,521 | 3,598 | 3,840 | 3,819 |
| Entropy | 4 | 78 | 3,503 | 3,574 | 4,080 | 4,054 |
| Seek | 12 | 34 | 3,305 | 3,384 | 4,088 | 4,080 |
| Toggle | 14 | 17 | 3,309 | 3,288 | 4,084 | 4,075 |

These are the extended conventional decisions. The original
programs scored identically after recalibration at 32. The
[paired floor](pilot.md) on Seek still exceeds 24 fresh errors.
On Toggle the lower bound of 17 is below the 33 observed errors,
so that argument cannot exclude a win on those observations.
The new measurements give no reason to favor mode discrimination
alone. On the earlier deadline, approval was recovered in only
3 of 32 Seek cases and 1 Toggle, against 11 on Entropy. Wrong
approval can affect every sequence. Only 123 of 4,096 queries
distinguish the true twins. This difference in consequences
motivates learning what a decision costs on future interventions.

The larger incidence of mode effects survives evaluator replay
of the opposite law on each buyer's 448 individual structural
probes between purchases 3 and 16. There were 49 on Seek and
70 on Toggle versus 13 for Entropy. These include actions after
a paired split and use the same known generator parameters on
the evaluator side. A recipient never observes the corresponding
opposite replies. They are diagnostic and count neither as new
paid evidence nor as independent observations.

## Experience and checks

* Both practice ports together yielded 640,000 replies, 1,880,000
  deliveries including 320,000 retries. Of 10,000 paired tapes,
  3,727 had a changed outcome through purchase 16, 1,975 first
  showed a change later and 4,298 never did. Generation took 6.74
  CPU seconds inside the recorded blocks. Training is offline.
  The schedule and prefix were committed prior to purchasing
  future outcomes. Forecasts were then computed from prefixes
  during replay before applying each update.
* The 1,451-parameter shared network trained for 500 updates.
  Over the last 50 blocks, mean log losses on later answers and
  paired changes were 0.510 and 0.197. Omitting the change
  objective gave 0.509 and 0.203. Blind gave 0.662 and 0.228.
  Cyclic displacement gave 0.666 and 0.229. These are practice
  predictions. Training cost 12.69 CPU seconds for live reading
  and updating and 74.18 for the six paths together, excluding
  initialization, snapshots and shutdown.
* A [separate implementation](review/practice_check.md) reproduced
  the 10,000 pairs, all measurements, the six update paths
  including interruption and all saved checkpoints. A replay
  of the [1,920 new grades](review/outcome_check.md) recovered
  the full predictions. One reader contributed to the earlier
  solver and the conventional buyer. Its role here is confined
  to the recorded grades and the irreducible paired losses.
* Each new buyer paid 2,560 resets and replies, with 6,996
  deliveries for Seek and 7,000 for Toggle. Acquisition took
  17.83 and 17.36 CPU seconds. Total inside the purchase and
  selection records was 85.85 and 86.40. Separate grading took
  42.57 and 42.76. The pilot used the same accounting. These
  are partial costs, with no claim about total efficiency.
