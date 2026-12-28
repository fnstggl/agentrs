# Preregistration: does a life in many domains make a new kind of domain cheaper to learn?

Written 2026-12-28 05:25 UTC, after one development seed (0) on all four kinds. Confirmatory: **eight fresh seeds, 1001 to 1008**; no life, domain or task of them was generated.

**Question.** V41 left open whether experience of four other domains helps in a new one (0.08 [-0.00, 0.17]). There, all experience was melted into one expectation. Here the learner keeps what each old domain taught and finds, from the first tasks of the new one, which mixture of its old expectations makes them most likely. Three levels: a function is learned from rows, expectations about functions from tasks, and what new domains may be like from old domains.

**Life:** 48 domains of four kinds, 12 each, every one with a trait of its own (wavelength, direction), 64 tasks of 48 rows in each, nothing marked; expectations of each learned as in `prior.py`. **New domain:** of a kind that is **not** among the 48. Kinds: waves, rings, plaids, stripes; a fifth (smooth) occurs only in lives. Measured: mean log loss on 48 new tasks of 24, 48 and 96 rows after 0, 1, 2, 4, 8, 16 and 64 tasks in the new domain. **Unit: a seed** (a life of its own and one new domain of each kind, averaged).

| Arm | What it expects in the new domain |
|---|---|
| scratch | Claude's guess, then learned from the new tasks (the learner of V41) |
| average | the average of its 48 old expectations, then learned further |
| **mixture** | the weights of its old expectations that make the new tasks most likely, pulled to the average; how strongly is learned from old domains met as if new, each without the others of its kind; then learned further |
| one of each kind | mixture of 4 old domains instead of 48 |
| false lives | mixture of 48 lives in which the answers were dealt to other rows |
| usual kernels / chosen kernel / alone | **a person's list of 99 kernels**, 68 of them written for plaids and stripes: mixed and learned further by the same method / the best one for the new tasks, exact form / the best one for every single task |

| Claim | Comparison, mean after 1, 2, 4, 8 tasks unless stated | Margin | Development, seed 0 | Expectation |
|---|---|---|---|---|
| experience with other kinds of domains makes a new kind cheaper to learn | scratch minus mixture | 0.2 | 0.42 (waves 0.71, rings 0.17, plaids 0.31, stripes 0.50) | SUPPORTED |
| two tasks are worth more than sixteen without that experience | scratch after 16 minus mixture after 2 | 0.05 | 0.20 | SUPPORTED |
| finding the mixture beats expecting the average | average minus mixture | 0.05 | 0.12 | SUPPORTED |
| the old answers must be true | false lives minus mixture | 0.1 | 0.3 (three kinds) | SUPPORTED |
| more old domains, better learner of new ones | one of each kind minus mixture | 0.05 | 0.22 (three kinds) | SUPPORTED |
| no harm after 64 tasks | mixture minus scratch, upper end below | 0.05 | -0.15 | SUPPORTED |
| **as good as a person's 99 kernels** | mixture minus the best of the three (chosen on this examination), upper end below | 0.05 | 0.2 to 0.6 behind | **UNSUPPORTED** |

Decision: mean at least the margin and 95% interval over the eight seeds above 0; UNSUPPORTED if the interval lies below the margin; else INCONCLUSIVE (the last two the other way round, as stated). Code: `evidence.claim_families`. Refused: a kind of the new domain among the old ones, a life under two names, other settings, several versions of the code.

**Known and not claimed.** A second pass over the same life, in which every old domain is learned again with what the others taught, brought nothing in development (stripes, 64 tasks per old domain and 8): **no recursion at this level**. Without the learned pull, first impressions mislead (waves after one task -1.43 instead of -1.67; in plaids the pull costs 0.10).

**Given by a person (Claude):** two-input functions, one covariance per domain, the kinds of domains, the mixture, its estimation. **Learned:** 48 covariances, the pull, the weights in the new domain.

## Freeze (2026-12-28 05:25 UTC, before the first confirmatory run)

Code: export `73e354b63b43`, queue `queue_families.txt`, worker 19.
