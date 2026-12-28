# Preregistration: networks written by a network against the strongest conventional learners, few rows

Written 2026-12-28 02:26 UTC. Known: ledger V37; one trained writer per core (seed 0) and one trained four times as long on the 128 development problems per kind (salt 0). Confirmatory: **writers with training seeds 1 to 4** (none trained yet) and **fresh problems, salts 1001 to 1003** (no learner has seen them; their identities were computed to count common problems).

**The writer (`investigator.py`, core without recurrence, 3.2 million numbers).** Reads the labelled rows of a new problem, writes the weights of four small networks and 12 numbers of an update rule per weight table; these then learn on the rows for a few updates. Trained on 96000 problems (half invented mechanisms of seven families, half practice tables), 3000 steps. **Blind writer:** the same training without seeing the rows: one start and one rule for all problems.

**Problems.** 384 per kind: `tables` (16 real tables that no training touches), `mech` (fresh mechanisms of the seven families of the training), `newmech` (six families that occur in no training). Nested rows; 8 and 32 labelled rows. Independent judging rows.

**Opponents.** Six conventional learners with settings chosen per number of rows and origin on practice problems (450 tries for ordinary networks), and **a mixture of all settings of all of them, 30 further networks and the class shares with the best convex weights on 256 practice problems**. The strongest is taken per kind *in hindsight on the examined problems*, which favours the opponents.

**Updates of the written networks:** 4 at 8 rows, 8 at 32 rows (chosen on salt 0). The blind writer gets the best of 0, 4, 8, 16 in hindsight.

| Claim | Comparison, every kind counts the same | Decision | Development (seed 0, salt 0) | Expectation |
|---|---|---|---|---|
| at 8 rows as good as the strongest conventional learner | strongest minus writer | not worse by 0.01: both lower ends above -0.01 | tables +0.005, mech -0.004, newmech -0.002 | SUPPORTED, less sure over sources |
| at 8 rows better | same | mean at least 0.01, both intervals above 0 | same | UNSUPPORTED or INCONCLUSIVE |
| at 32 rows as good | same | not worse by 0.01 | tables -0.015, mech -0.030, newmech -0.048 | **UNSUPPORTED** |
| reading the evidence matters | blind minus writer, 8 rows | mean at least 0.01, both intervals above 0 | mech 0.018, newmech 0.025 | SUPPORTED |
| a new problem costs 20 times less computation | processor time: mixture over writing and four updates | lower end above 20 | about 110 | SUPPORTED |

**Two intervals, both needed:** over the 4 training seeds; over sources of problems (16 tables, 7 and 6 families). UNSUPPORTED if one of them excludes the margin, else INCONCLUSIVE. Code: `evidence.claim_written`, `claim_written_cost`. Refused: a writer trained from stored weights, with other settings or length; learners that got different problems (compared by content); a problem that occurs in two examinations; a mixture other than the one chosen on practice; one network under two names; mixed code.

**Knowledge given by a person (Claude):** the architecture, the families of training, the shape of the written networks. **Learned:** what is written for which evidence, and the update rules.

**Reported without a test:** every kind by itself, 0 to 16 updates, an ordinary rule on the written weights, weights of another problem; the longer trained writer; the point at which the training has paid for itself in processor time.

**What a positive result would mean, and what not.** With eight labelled rows, one pass of a trained writer replaces fitting and mixing dozens of conventional learners at a small part of the computation per problem. Not better learning from the same rows: at best equal, and worse from 32 rows on. The training is paid back only after thousands of problems.

## Freeze (2026-12-28 02:26 UTC, before the first confirmatory run)

Code: export `c05e65ea05de`, queue `queue_spec.txt`, worker 16; it starts when development worker 11 has ended its last run. The mixtures for 8 and 32 rows were chosen before (`crowd_*.json`; tables at 32 rows is the last of them and comes from the development queue).
