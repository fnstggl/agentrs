# Preregistration: does experience change HOW the learner learns, when nothing it met ever comes back?

Written 2026-12-27 21:10 UTC. Known: development seeds 0, 1, 2 (four domains each) and the probes in ledger V29. Confirmatory: seeds 1001 to 1012; none of their functions, traits or tasks has been generated. **Frozen at commit `5f652853f54c`, 21:11 UTC, before the first confirmatory run (worker 10, `queue_expect.txt`).**

**Why.** An independent challenger found the main limitation of this whole track (`VERIFICATION.md`, V7): experience adds stored PARTS. Where a new task shares no part with old ones, a learner with much experience is exactly as good as one with none, because its guess about functions it does not know is written by a person and never changes. Here that guess is learned.

**Problem.** A *domain* is a family of functions of two quantities with a trait of its own, drawn per seed: `waves` (three plane waves of the domain's wavelength), `rings` (waves of the distance to a point), `plaids` (a wave of one quantity times a wave of the other), `stripes` (a sharp-edged wave in the domain's direction); `smooth` = functions for which the given guess was written. Every task has six inputs, a linear part, noise 0.2, and **a function of its own that never returns**; which two inputs matter is not told. Loss: mean squared error on independent rows relative to the best linear answer, log units, averaged over 24, 48 and 96 labelled rows; 48 new tasks per number of rows.

**Learner (`prior.py`).** An unknown function is 121 coefficients of a fixed basis (bumps on a grid). The ancestor takes all coefficients as alike and independent (`given`). The experienced learner estimates from its own tasks their covariance, 7381 numbers, and the noise: it decides itself which two inputs matter in each task, with the guess it has, and finds the covariance under which its experience is most likely (expectation-maximisation with acceleration; pull towards the given guess worth 16 functions). Then it learns new tasks with it. Everything else is the same for all arms: search over pairs of inputs, choice by likelihood.

**Knowledge given by a person (Claude):** the basis; the model (Gaussian coefficients next to a linear part); the estimation; that functions take two quantities. **Learned:** the covariance and the noise. The families are written by Claude, with traits the given guess does not expect; the test is about learning a trait, not about nature having such traits.

**Arms, experience of 128 tasks with 48 rows.** `given` (ancestor); `alone` (no experience: for every new task the most likely of 31 usual kernels, sizes and shapes; the strong conventional learner); `chosen` (the kernel most likely on the same experience; the list was written by Claude and holds the exactly right one for `waves`, a strong rival by construction); `learned 8`, `learned 32`, `learned 128`; `both` (learning starts from the chosen kernel); `other` (experience in another domain); `broad` (32 tasks from each of the four other domains); `exchanged` (answers dealt to other rows); `true` (covariance of 1000 true functions: ceiling).

**Second experiment, thin experience (512 tasks with 16 rows).** Here the ancestor reads its own experience badly (which inputs matter). `generation 1` learns from the tasks as the ancestor reads them, `generation 2` from the same rows as generation 1 reads them, and so on to 5. `longer`: the ancestor's reading, estimated until gains are a hundred times smaller. `half`: two readings of the first 256 tasks. `stranger`: read by the learner of another domain. `told`: the true inputs (ceiling).

| Claim | Comparison per seed, mean of four domains | Decision | Development, seed 0 | Expectation |
|---|---|---|---|---|
| experience with functions that never return makes a better learner | `given` minus `learned 128` | mean at least 0.3, 95% interval above 0 | 0.84 | SUPPORTED |
| more experience, better learner | smallest of the steps given, 8, 32, 128 | at least 0.05, interval above 0 | 0.26 | SUPPORTED |
| it is knowledge of this domain | `other` minus `learned 128` | at least 0.3, same | 0.98 | SUPPORTED |
| the answers must be true | `exchanged` minus `learned 128` | at least 0.3, same | 0.74 | SUPPORTED |
| beats the best usual kernel picked for each task | `alone` minus `learned 128` | at least 0.1, same | 0.24 | SUPPORTED |
| beats the best of 31 usual kernels | `chosen` minus `learned 128` | at least 0.1, same | 0.17 (loses in `waves` by 0.45) | uncertain |
| learning improves on the best usual kernel | `chosen` minus `both` | at least 0.1, same | 0.30 | SUPPORTED |
| experience in four other domains helps in a new one | `given` minus `broad` | at least 0.1, same | 0.08 | uncertain |
| no harm where the given guess was right | domain `smooth`: `learned 128` minus `given` | upper end below 0.1, and `other` shows that harm of 0.1 can be seen | 0.00 (`other` 0.51) | SUPPORTED |
| a better learner learns more from the same experience | best of `generation 1`, `longer`, minus `generation 2` | at least 0.05, same | 0.18 | SUPPORTED |
| and once more | `generation 2` minus `generation 3` | at least 0.05, same | 0.05 | uncertain |
| a second reading is worth more than twice the experience | `generation 1` minus `half` | mean and interval above 0 | 0.08 | uncertain |
| the reader must know the domain | `stranger` minus `generation 2` | at least 0.05, same | see V29 | uncertain |

Unit: seed (12), averaged over its four domains. UNSUPPORTED if the upper end is below the margin (superiority) or the lower end above it (equivalence); else INCONCLUSIVE. Code: `evidence.claim_guess`, `claim_guess_steps`. Refused: other amounts or rows than stated, one learner under two names, one domain under two names, missing arms, mixed code versions.

**Reported without a test:** each domain by itself; pairs read right; convergence (cycles, last gain); CPU seconds of learning and of use; how many labelled rows the ancestor needs for the same loss (it is also examined at 36, 72 and 144 rows) and after how many new tasks the experience is paid back; a network that reads the rows of a task, trained on 128 and on 1024 such tasks (development seeds only).

**What a positive result would mean, and what not.** Experience improves the *learning* of unfamiliar functions of a familiar kind; no stored part is reused. `generation 2` is improvement of the learner by the learner through better reading of the same evidence, with a frozen ancestor and matched rows; that it saturates is expected (the ceiling is `told`). It would not show that the learner invented this way of learning: the way is Claude's. It says nothing about kinds of functions the basis cannot hold.

## Changes in development, all before the freeze

1. Estimation: 30 plain rounds had given half of the gain; now accelerated and run until it converges (gain below 0.001 per task and cycle). A result with an unconverged learner would have been too low.
2. Choice of inputs by likelihood instead of left-out error, for all arms: better at few rows for every guess. It makes the ancestor a better reader and so *reduces* the room for `generation 2` at 24 rows (0.19 to 0.07); the second experiment was therefore moved to 16 rows and 512 tasks, where reading is the bottleneck. Margins stayed.
3. `alone` added: it is much stronger than `given` (-1.89 against -1.29), so a comparison with `given` alone would have oversold the result.
4. `half` added: value of reading better against value of more experience.
