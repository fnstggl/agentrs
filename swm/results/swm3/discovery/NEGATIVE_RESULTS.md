# Negative results

What was tried and did not help, or helped less than expected. Numbers in the first table are development data (220 fresh worlds of practised laws) with 95% intervals, clustered by law. Score = mean log unexplained share, lower is better. Causes and controls are in `FAILURE_LEDGER.md` under the given number. Nothing here was removed because it was negative.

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

## On the final worlds (after the freeze)

| Claim that failed | Result | Why (as far as tested) |
|---|---|---|
| The learner carries over to worlds written by others | Crucible -0.56 (-0.69 to -0.42) against the engineered learner | experience of the wrong kind is trusted fully; doubt repairs about 40% (F17) |
| It predicts whole courses of new laws better than the engineered learner | +0.027 of J (-0.011 to 0.061); other simulators -0.001 (-0.049 to 0.040) | functions for these laws are missing; errors adding up is ruled out (F19) |
| Learned choice of experiments beats the best fixed rule | -0.021 (-0.033 to -0.008) of J | little to gain in these worlds (F0) |
| Activations grown inside one world help | -0.042 (-0.082 to -0.007) | too little evidence in one world (F10) |
| Learned revision of old evidence helps in general | +0.011 (-0.027 to 0.069) | helps only where the law changes, +0.27 |
| Physics experience helps with real network training | -0.03 (24 practice worlds), -0.08 (88), -0.07 (264) | the same compute spent on lab worlds is worth +0.26 (F18) |
| 2,200 practice worlds are better than 64 for new laws | +0.033 (-0.041 to 0.102) beyond a second training | more of the same laws teaches nothing new (F20) |
| More variety of laws makes new laws easier to learn | +0.048 (-0.030 to 0.122) for 16 against 4 laws, development data | helps the first guess only (F20) |
| A start trained for quick adaptation learns new laws faster | -0.133 (-0.182 to -0.095) against ordinary practice, development data | it knows less when it meets the law and gains little extra (F21) |
| Unlabelled sorting costs nothing in familiar worlds | -0.022 (-0.090 to 0.046), allowed -0.05 | 44 worlds are too few to decide |
| An improver that starts blank, or edits itself, gets better | -0.011 (-0.035 to 0.007); -0.004 and -0.010 | too few trials per lineage (F16) |

## What the positive results do not show

- The learned form of laws, the reading along the path, the revision of old evidence and the library were designed by Claude after diagnosing failures. They are not discoveries of the learner. What the learner found itself: the activations, the form of the laws, when to drop old evidence, which worlds belong to one kind, which specialist fits a new world, and whether an entity is missing.
- All worlds are small simulated systems with 3 to 8 entities. An advantage here does not show that the same mechanisms work on larger systems.
- The privileged observer that knows the form of the law is still about ten times more precise than the best learner.
