# Negative results

What was tried and did not help, or helped less than expected. Numbers are development data (220 fresh worlds of practised laws) with 95% intervals, clustered by law. Score = mean log unexplained share, lower is better. Causes and controls are in `FAILURE_LEDGER.md` under the given number. Nothing here was removed because it was negative.

| Idea | Result | Why (as far as tested) |
|---|---|---|
| Learned choice of experiments beats the best fixed rule | tie: +0.006 of J (-0.013 to 0.023) | A privileged one-step planner gains only 0.054 of J over random choice: with these budgets almost any varied experiments will do (F0) |
| Activations grown inside one world from its own runs | +0.160 (-0.021 to 0.477) over four laws, all of it from `gyro` | Ten runs do not hold enough evidence for new functions (F10) |
| A learned forgetting rate or learned trust in single runs | small gains in `regime`, a price in stable worlds | Comparing whole hypotheses ("everything before run s no longer holds") was needed (F9) |
| Telling the learner the true nonlinear constants of the world | no gain | The constants are not what is missing (F11) |
| Forty runs instead of ten | long error 0.193 to 0.175 | Evidence is not the limit, the learned functions are (F15) |
| Orthogonalised momentum instead of Adam | -0.014 and +0.006 | not the optimiser (F15) |
| Larger batches, higher learning rate | +0.012, +0.042 | not the optimiser (F15) |
| A network with three times the compute | +0.019 | room alone does not help within the same steps (F15) |
| Reading evidence along the measured path | score -0.069 (-0.124 to -0.012), long predictions unchanged, 2.3 times the compute | errors at the start of a step matter for the next rate, not for whole courses (F12) |
| Twice the training of the closed-form learner | score still falls, long predictions do not | the belief treated every effect as its own number (F14) |
| Curricula: simple laws first, hard laws more often, laws with most progress more often | 0.001, 0.039 worse, 0.186 worse than even practice | laws share little, so extra practice for one is taken from the others |
| One half of the laws after the other | 0.145 worse, first half forgotten (+0.3) | a fifth of rehearsal prevents it |
| Fast weights and a recurrent world model as the learned update | -1.59 and -1.74 against -1.98 for the closed form on learned activations | they must learn what the closed form knows; still improving with training, so training-limited at this compute |
| A library of specialised activations, kinds found by the learner or given by name | -0.153 against its start, but **-0.001 (-0.037 to 0.036) against the same compute spent on shared practice** | a specialist learns its law faster but alone; both effects cancel (F15) |
| Self-improvement, first design (600 steps per round) | 0.000 (-0.005 to 0.006), no change accepted | F16 |
| Self-improvement, second design (small learners, 1,000 steps per round, blank improver) | 0.023 *worse* than the untouched ancestor (0.011 to 0.037) | 9 of 24 changes tried, the useful one not among them; restarts cost (F16) |
| Second sorting of practice worlds by the specialists themselves | kinds do not become purer | after 150 steps the specialists differ little and left-out errors are noisy |

## What the positive results do not show

- The learned form of laws, the reading along the path, the revision of old evidence and the library were designed by Claude after diagnosing failures. They are not discoveries of the learner. What the learner found itself: the activations, the form of the laws, when to drop old evidence, which worlds belong to one kind, which specialist fits a new world, and whether an entity is missing.
- All worlds are small simulated systems with 3 to 8 entities. An advantage here does not show that the same mechanisms work on larger systems.
- The privileged observer that knows the form of the law is still about ten times more precise than the best learner.
