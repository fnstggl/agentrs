# Failure ledger, AgentRS v2

Each entry: what was tried, what happened, at least two explanations, what separated them, what follows.

## V1. Choosing an update rule per task has almost no headroom (2026-12-27, before any training)

- **Tried:** an investigator that finds, for each real training problem, the best member of a 12-number family of stateful updates (contains SGD, momentum, AdamW, sign-like, layer-normalised rules). Before training it, the ceiling was measured: 320 rules on 42 real problems (train tables, digits, text; linear, MLP, residual), rule chosen on one set of initial weights and scored on private rows with another.
- **Result:** best rule per task against one tuned AdamW for all tasks: -0.645 against -0.623 in log loss ratio after 128 steps (median gain 0.003). At a horizon of 32 steps -0.502 against -0.448. Steps to the quality of the tuned AdamW: 1.0 to 1.4 times fewer, on 51 problems.
- **Explanation 1, the family is too small:** the free family is no better than the AdamW box for one universal rule (-0.621, -0.623), and the best of 320 on the *same* initial weights reaches only -0.706, most of which is luck of the draw.
- **Explanation 2, the problems are easy to optimise and limited by data:** supported. With 256 labelled rows ordinary learners reach 0.90 on tables where 16 rows give 1.25, worse than guessing the class shares (1.10). Differences between amounts of evidence are 10 to 30 times larger than differences between update rules.
- **Follows:** the quantity to learn is how to turn few labelled rows into a good network, not which optimizer to use. The generated object became the network itself plus its rule (`investigator.py`). The rule search stays as an engine with exact forks and as a test bed for structure search.
- **Caution:** small networks, inputs scaled to unit variance, at most 128 steps. It says nothing about large models, where update rules matter more.

## V2. Delayed credit from scratch ends in the myopic trap (twins, seed 0)

Observation: with everything trained at once (309 rounds, 585k branches) the policy ends at 0.690, exactly the value of the immediately useful action (ln 2), while the three-step path is worth 0. It never reverses its first action between twins.
Binding limitation: the *reading* of evidence, not the credit rule. Forcing the privileged plan and letting the learned answer read the result gives 1.391 (chance is 1.386), so no branch ever showed that the path pays; the measured return of the right key equalled that of the wrong one (0.690 each).
Test: first learn to read arbitrary evidence from random investigations (no plan shown), then investigate; same credit rule. Alternative explanation to be separated: too short a horizon (arm `myopic`), returns without information (arm `shuffled`).
Status: **explanation corrected on 2026-12-27.** An independent verifier showed that the policy's view carried no order of events: (read, key, lens) and (key, lens, read) looked identical to the network although only the second reading is valid. The evidence was unreadable, not merely unlearned; a calibrated reader could reach 0.70 on the right path, no better than the trap. So this run says nothing about cold start or about the credit rule. Repair: a time mark on every event, with a test that histories which look alike are worth alike (`test_decide.py`). The staged arms were stopped before finishing and start again on the repaired problem; a new `scratch` run is needed to test the cold-start explanation.

**Second correction, same day.** With readable histories the staged run (1500 reading steps on random investigations) still ended at 0.700 with the myopic action first. The exact answer on the right path has loss 0.0, the learned reader had 1.37 (chance 1.386): random investigations reach the path in under 1% of the histories, so the reader never learned what a valid reading looks like, and no return of the path could be seen. Replacement: reading histories that are partly privileged (answer head only, same for all arms). After 500 steps the reader has 0.13 on the path. **Binding limit: coverage of informative evidence in the reading stage.** 

**Third step.** With a reader that works (0.27 on the privileged path) the policy still chose the trap (0.702, no reversal between twins). Forced branches show why: after the right key the frozen continuation peeks, so the key is worth exactly as much as peeking. The policy had not learned what to do in the late states, because its own histories reach (right key, right lens) in about 2% of random episodes and less later. **Binding limit: coverage of late states, i.e. credit cannot travel backwards through states that are never visited.** Replacement: half of the episodes start with a partly privileged prefix (same for all arms, nothing imitated, actions judged by returns only). **Result (seed 0): solved.** Loss 0.093, equal to the privileged plan; the right key is chosen first in 100% of the problems although its immediate value equals doing nothing; twins with opposite signs reverse their choice in 100%. Controls with the same starts (myopic, shuffled returns, no sign) and more seeds decide whether the credit rule is the cause.

## V3. Defects found by the independent verifier (2026-12-27), all before any confirmatory run

| Defect | Could have produced | Repair |
|---|---|---|
| Six of twelve rule numbers start on a clamp edge and die once outside; the cooling exponent was cut at its start value; beta1 could turn negative | false negative for every generated rule, including the learned editors of the recursion test | gradient passes when it leads back inside (`rule.hold`); limits on beta1; test that all twelve numbers are alive at the usual start |
| Conventional learners tuned on real tables only, fewer tries at 128 rows, no shrinkage for the network | false positive on invented functions (0.04-0.05 of log loss at n=128) | separate tuning per origin, fixed number of tries, shrinkage for all |
| Fixed plans in the buying problem had to buy even when every trial looked bad | false positive for the learned policy (0.009) | plans with a threshold, chosen on practice problems |
| 11% of judging rows of held tables repeated a learning row | favours memorising | exact repeats removed, test |
| Arms stopped by the clock got different numbers of rounds | works against the slower arm | fixed numbers of rounds |

The parents `lr.*`, `main.gated.0` and `main.blind.0` were trained before these repairs and are developmental.

## V4. The inventor learns slowly from its own few proposals (2026-12-27)

Symptom: practice gain 0.51-0.55 over the first 200 steps with 8 evaluated proposals per turn, no better than untrained. Two explanations were compared: the reader cannot see which node is missing (representation), or 8 of about 129 possible labels are a weak signal. Controlled replacement: same network, every candidate labelled. After 70 steps it proposes clearly better than chance, so the representation is sufficient. The run on own proposals then began to improve as well (300 steps 0.60, 400 steps 0.86; part of this is the falling share of random proposals). **Verdict: training-limited, not blocked.** The finished run (1200 steps) learned from its own proposals alone, so full labels are not used. Lesson: 200 steps were too few to judge.

## V5. A diverged network gave no number (2026-12-27)

`researcher.blind.0` reached 960 steps with `nan` on one unseen set. A missing number would have made the whole comparison unusable, or, if skipped, hidden a failure. Now a run that ends without a number counts as the worst outcome (`nested.outcome`). Before any confirmatory run.

## V6. Observing did not pay for the researcher (2026-12-27)

Symptom: after practice, hiding or swapping the observations changes nothing (0.845 against 0.848), a researcher that never saw anything is as good. Explanations compared by privileged replacement on development targets (64 rules, picked by different knowledge): (a) nothing to know about the single problem: rejected, a perfect choice among three step sizes gives 0.832 against 0.899; (b) trials too short; (c) the wrong quantity is measured. Lowest *training* loss picks badly at every length (1.09 after 8 steps, 1.05 at the end), the loss on *kept-out learning rows* picks well at the end (0.853), barely after 32 steps (0.898), badly after 8 (0.963). **Binding limit: the measurement, and after that the length of the trial.**

*Correction (same day, during the handoff):* the numbers above for choices by a measured loss are for a choice among three step sizes. Among all 64 rules the same readings pick worse (kept-out loss after 8 / 16 / 32 / all steps: 1.160 / 1.069 / 0.961 / 0.890), because many candidates and few kept-out rows favour lucky ones. Chosen once per set of 12 problems instead of per problem, 32 steps give 0.862, slightly better than the best single rule (0.868).

## V7. Four defects found by the external review R000005 and its falsifiers (2026-12-27)

A trial leaked into the final training of weight-writing recipients (F14); the primary recursion contrast could not credit the editor (F15); practice without trials was shorter (F16); names were numbered in the order of all rows, judging rows included. While testing the last one a fifth was found: when a candidate problem was rejected, the next attempt drew a new split, so rows that later judged could have influenced a rejection. Now one split per problem and table. All before any confirmatory run; everything trained earlier is developmental.

## V8. The researcher with kept-out readings does not beat a fixed rule with early stopping (2026-12-27, development seed 0, salt 400)

- **Tried:** `researcher2`: a quarter of the learning rows gets no gradient, its loss is readable at every decision and picks the checkpoint. Loss on 16 unseen sets of 12 problems, relative to the start.
- **Result (240 / 960 practice steps):** sees everything 0.861 / 0.872; sees nothing at all (`dark`) 0.860 / 0.867; readings blanked in practice and test (`hidden`) 0.861 / 0.868; with two trials 0.873 / 0.878; without kept-out rows and early stopping 0.859 / 0.883. Hiding or swapping the readings of the finished `seen` researcher changes nothing (0.864, 0.871). **Best fixed universal rule with the same early stopping: 0.869**, better in 8 of 16 sets. Tuned AdamW 0.895.
- **What it means:** the gain of version one over its opponents (about 0.05) is explained by a learned schedule plus the missing early stopping of the opponents. No investigation is shown. Practice beyond 240 steps makes unseen targets slightly worse, so the practice family is also being fitted.
- **Explanation 1, too little to gain:** on the diagnostic targets (salt 300, no early stopping) a privileged choice per problem among 64 rules reaches 0.831, among three step sizes 0.832, the best single rule for all 0.868. The whole range is about 0.04, close to the spread between sets. Supported.
- **Explanation 2, the useful reading comes too late:** kept-out loss, choosing among three step sizes, picks well only at the end of training (0.853) and badly after 32 steps (0.898); choosing among all 64 rules it is worse than no choice even at the end (0.890). Supported by the headroom diagnostic, not yet separated from explanation 1.
- **Separating experiment:** measure the headroom first on targets that differ more (longer training, larger networks, different amounts of noise and of data), and train a researcher only where the privileged choice is worth at least 0.05. Do not register version two as it is.

## V9. The failure-conditioned inventor over sequences conditions on failure only where it practised (2026-12-27, development seed 0)

- **Result, log loss change at 12 / 96 steps:** new pairs -0.305 / -0.303, deeper -0.185 / -0.186, longer -0.316 / -0.294; random programs at the same number of evaluations -0.230 / -0.229, -0.128 / -0.132, -0.257 / -0.250; random with four times the evaluations -0.688 / -0.664, -0.391 / -0.368, -0.686 / -0.633; gated recurrent network trained by gradient descent -0.178 / +0.115, -0.045 / +0.199, -0.380 / -0.124. Exhaustive search on practice problems about -3.6.
- **Good:** what is built carries over to sequences eight times as long, the gradient-trained network does not.
- **Bad:** on unseen structures the finished inventor does as well without failure information (-0.295, -0.195, -0.309) as with it; only on practice structures does it use it (-0.864 against -0.444).
- **Explanations not yet separated:** (1) training-limited: the practice gain was still rising at the end (0.36, 0.49, 0.60, 0.64, 0.77 after 100, 500, 600, 700, 800 steps), and the static inventor needed 1200 steps; (2) the network reads 96 of 192 steps in shuffled order, so it cannot see the order in time that a state operation needs; (3) too few operation pairs in practice.
- **Next:** longer training of the same arm first, then a reader that sees time.

## V10. The credit rule chooses what was best in hindsight, not what is best on average (2026-12-27, twins without the sign, seed 0)

- **Symptom:** control `noclue` (the sign that names the right key is missing) should fall to the best uninformed plan, peeking (0.706). It ends at 1.148: it picks a key in 100% of the problems, the right one in 50%, and never peeks. Forced branches: right key 0.248, wrong key 2.051, mean 1.149; peek 0.706.
- **Cause (follows from the rule, matches the numbers, not yet tested by an intervention):** the actor's target is a softmax over the *measured returns of the single problem* (temperature 0.1). With a hidden key that target puts 0.99 on the key that happened to be right; averaged over problems the policy learns "a key, half each" instead of the action with the highest expected return. The critic is fitted with a Huber loss, which is not the mean either.
- **Alternative:** too little training of the critic or reader. Unlikely to be the main cause, since the policy is confident and exactly at the 50/50 mixture.
- **Consequences:** the success of `twins.full` is not touched (there the best action is known from what is seen). Any problem with real uncertainty is: buying labels or trials (`buy`), and possibly the inventor, whose actor uses the same kind of target.
- **Separating experiment:** build the actor's target from the critic's prediction fitted with squared error (expected return), same seeds. `noclue` must reach 0.706 and `full` must stay at 0.093. Do this before any confirmatory run of twins or `buy`.

## V11. A conventional search beats the learned inventor at the same number of validations (2026-12-27, development seed 0, salt 9)

- **Found by:** asking for the strongest cheap opponent instead of random programs. `screen` fits every possible next node on the learning rows (closed form), ranks them and validates the best 8 (or only the best one).
- **Result, log loss change on new pairs / deeper / longer:** screen with 8 validations -2.178 / -1.304 / -2.842, with 1 validation -1.854 / -1.076 / -2.352; learned inventor with 8 validations -1.165 / -0.883 / -1.476; random programs with 8 -0.307 / -0.244 / -0.376.
- **What it means:** the registered claim "beats random programs" may well be supported and would still say little. In this world looking at every candidate on the learning rows costs nothing, so a network that guesses which candidate is worth looking at has no job. The inventor learned a worse version of a calculation that is available exactly.
- **Where learning could have a job (each a prediction to test):** (1) few and noisy rows, where the best fit on the learning rows is often a lucky one and experience about what is plausible helps; (2) structures whose first part shows no gain by itself, where a greedy search stops; (3) candidates whose evaluation is expensive (training a network).
- **Next:** `screen` becomes a registered opponent (amendment 3 of the inventor's preregistration, written before any confirmatory result was read). The successor scores the *behaviour* of computed candidates, learns from independent outcomes, and is compared with greedy selection by leave-one-out error at equal numbers of labelled rows.

## V10, continued. The first repair of the credit rule stops the gambling and loses the discovery (2026-12-27, seed 0)

| credit rule | `full` (clue readable, key matters) | `noclue` (nothing announces the key) |
|---|---|---|
| imitate what was best in the single problem (old) | 0.093 | 1.148 |
| raise the average return of the policy's own probabilities (`full2`, `noclue2`) | **0.704** | 0.704 |
| always peek (fixed) | 0.704 | 0.703 |
| privileged | 0.057 | 0.049 |

- **Stated falsifier:** `noclue` must reach .706 and `full` must stay at .093. The first half holds, the second fails, so this repair is rejected.
- **Cause, from the formula:** the gradient of an action is multiplied by the probability with which the policy takes it. The two-step plan loses against peeking until both steps are learned, so the policy leaves it and then receives almost no signal about it, although every branch was measured.
- **Second repair (running, `full3`, `noclue3`):** a critic fitted with squared error predicts the expected return of every action; the policy imitates the choice this critic would make. This was the original plan of V10; the variant above was tried first because it needs no critic. Same falsifier.
- The arms `shuffled2` and `myopic2` were stopped, because the rule they belong to had been rejected.

## V10, second continuation. The critic alone does not find the plan either (2026-12-27, seed 0)

- `full3` (imitate the choice of a critic fitted with squared error) reaches 0.804; always peeking 0.721, old rule 0.093, privileged 0.177 on the same problems. The falsifier fails in its second half, so `noclue3` was stopped unread.
- **Comparison of the three rules:** the old one is optimistic (it imitates what was best in the single problem). Optimism finds the plan, whose first step shows no gain on average, and is wrong as soon as the outcome is uncertain. Both rules that aim at the expected return are right in the end, but the policy never reaches the plan whose return they would have to measure.
- **Competing explanations:** (a) the plan needs optimism to be found at all; (b) the critic is only undertrained at 60 rounds. (a) predicts that optimism first, expectation later solves both arms at the same budget; (b) predicts that this fails and more rounds of `critic` help.
- **Running, first half passed (`noclue4` 0.706, always peeking 0.706):** `cooling` = old target at first, critic's target after 60% of the rounds, same budget (`full4`, `noclue4`). Same falsifier: `noclue` at .706 and `full` at .093.

## V12. No fixed editing rule gains measurably over tuned AdamW, and none beats leaving mature recipients alone (2026-12-27, development lineages 100-102)

- **Question:** is there anything an editor of researchers could learn? 72 rules (random, then refined around the best four) were searched on lineages 100 and 101 with practice-type targets, the winner was judged on unseen targets, also of lineage 102 that the search never saw. Young recipients are edited for 64 steps, mature ones for 96.
- **Independent loss, lower is better, mean of young and mature:**

| lineage | not edited | searched rule | best AdamW (3e-4) | one random rule |
|---|---|---|---|---|
| 100 (searched on) | 0.912 | 0.925 | 0.918 | 0.927 |
| 101 (searched on) | 0.933 | 0.887 | 0.923 | 0.905 |
| 102 (never searched) | 0.900 | 0.909 | 0.903 | **0.894** |

- **Stated falsifier:** the searched rule beats the best AdamW by at least 0.02 on the unseen lineage. It is worse by 0.005: **fails**.
- **What it means:** on lineage 102 mature recipients become worse under every rule (0.847 before, 0.863 to 0.884 after), and a random rule is as good as the searched one. The effects are not larger than the differences between lineages. In this form an editor has little to learn, and an ancestor comparison would mostly compare noise.
- **Not shown:** that adaptive editing has no value. The search saw 72 rules and two lineages, 2 to 3 recipients per kind.
- **What would have to change before lineages are worth their cost:** a longer or more demanding improvement task in which tuned editing gains at least 0.02 over unedited recipients on unseen lineages, more recipients per kind, and practice targets that vary more.

## V10, third continuation. The binding limit was the critic's training, not the assignment of credit (2026-12-27, seed 0)

- **Result:** `cooling` (optimism first, expectation later) reaches 0.706 without the sign and 0.708 with it, both equal to always peeking. Explanation (a) of the previous entry predicted that it would solve both: **refuted**.
- **Direct test of the critics** in the state in which key and lens are already right and only the reading is missing. True return of reading against what the critic says:

| run | loss of the critic | true return | critic |
|---|---|---|---|
| `full` (old rule) | Huber | -0.09 | -0.19 |
| `full3` | squared error | -0.18 | **-0.93** |
| `full4` | squared error | -0.16 | **-1.43** |

- **So** the later rules imitated a critic that had not learned the values at all. Forced first actions show the same: whatever is done first, these policies then only peek.
- **Mechanism (inferred from the formulas, not yet isolated by an experiment):** a wrong confident answer costs many nats. These rare returns dominate the squared error, the gradient is clipped to length one, and little of it is left for everything else. The Huber critic learns, but it underrates rare large losses: without the sign it values the gamble at -0.77 where the average is -1.15 (peeking: -0.70).
- **Next (`full5`, `noclue5`):** the critic predicts a distribution over 31 return bins; its mean is not biased by rare losses and its gradient is bounded. **Prediction:** the critic becomes accurate in the state above, and then imitating it passes both halves of the falsifier. If the critic is accurate and `full5` still peeks, the missing part is exploration.

## V13. The first scout does not learn the delayed value of an inner computation: training-limited (2026-12-27, seed 0)

- **Task:** choose, from few rows, the inner computation that only pays off after a second one is built on it. Measure: is an almost best one among the first 8 of about 100 to 250?
- **Result:** practice loss 5.03 after 600 steps against 5.30 for no knowledge at all, flat from step 200 on; "found among 8" stays at 0.21. The run then crashed in its examination (the arm was called `full`, like the full search in the same record), so **no examination result exists**. Repaired, and the arm's name in the record is now `learned`.
- **Adequacy test (12 fixed problems, 60 steps):** at the learning rate used (0.001) the network does not even fit these 12 (loss 5.21; first 8 contain the right one in 33%). At 0.003 it does better (4.64; 67%). A network that multiplies learned functions of single quantities and averages over rows fits faster (4.39; 67%). New problems stay at 0.08 to 0.12, as expected after 12 problems.
- **Conclusion:** the failure says nothing about the idea. Two limits are shown: the learning rate, and an architecture that must discover products of three quantities by itself. A third is only suspected: every practice problem was new and expensive (0.8 s), so 600 steps meant 600 problems.
- **Next:** a bank of 3000 practice problems computed once and used by every arm; both architectures; learning rates 0.001, 0.003, 0.01; 1000 steps for choosing, then full length.

## V10, fourth continuation. Explore with optimism, decide by expectation (2026-12-27, seed 0)

- **Result of `full5` / `noclue5`** (critic over a distribution of returns, imitated by the policy): 0.707 / 0.710. Both peek, so the plan is lost again.
- **The critic is now right in every state examined except the decisive one.** With right key and right lens in place it values reading at -0.69; the truth is -0.04. It has learned the average over right and wrong keys and does not tell them apart. The prediction "an accurate critic solves both halves" is therefore **not tested by this run**, because the critic is not accurate where it matters.
- **Why there:** the policy that imitates the critic peeks, and hardly visits the states in which the difference shows. The old rule visits them, and its critic is right there (-0.19 against -0.09).
- **Consequence tried on the finished networks of the old rule, without any training:** let the critic decide and use the hopeful policy head only for exploring.

| network, 3000 new problems | policy head decides | critic decides | best without the plan |
|---|---|---|---|
| `full` (sign visible) | 0.093 | **0.093** | 0.698 |
| `noclue` (sign missing) | 1.155 | **0.699** | 0.698 |

- **So** the defect was one network head with two jobs. Hindsight is a good explorer and a bad judge; the expected return is a good judge and, imitated from the start, a bad explorer.
- **Limits:** one seed, found by looking at it. The old critic uses the Huber loss, which underrates rare large losses; the margin without the sign is narrow (-0.77 against -0.70).
- **Next:** `full6`/`noclue6` and `full7`/`noclue7` build this in from the start with the distributional critic (6: the explorer finishes the branches; 7: the critic does). Then fresh seeds with all controls, registered before.

**Result of rule 7, trained from the start (seed 0):** `full7` 0.022 (privileged plan 0.022, twins reversed in 100%), `noclue7` 0.707 (peeking 0.707). **Both halves of the falsifier are passed for the first time.** The exploring head does not gamble any more either (0.713), because its branches are now finished by the careful head. Rule 6 was stopped unfinished; it is not needed. Confirmation on fresh seeds: `PREREG_CREDIT.md`.

## V14. A search that takes the first small gain never finds a pair (2026-12-27, ladder worlds, development seed 0)

- **Failure:** in ladder worlds (every mechanism applies one mechanism of the level below to another) the self-made memory was used, but discovery faded: 3, 1, 0, 0 of 4 mechanisms in stages 1 to 4 with 16 tasks per stage.
- **Controlled replacement:** with the true parts in place of the found ones, 1.00, 0.62, 1.00 and 0.94 of the tasks are solved exactly. Every level is learnable, and level 2 fails for another reason than missing parts.
- **Cause:** the search tried pairs only when no single step promised anything. A single operation often gives a small gain first and blocks the pair. This was read off three failed programs.
- **Repair, the same for all arms:** on every turn the best pair competes with the best single step. With 24 tasks per stage: 3, 3, 4 found in stages 1 to 3 (the check was cut off before stage 4).
- **Consequence elsewhere:** `builder.grow_ahead`, used by the memory experiment, had the old order. First decision: leave it as registered. **Changed at 08:32 UTC**, before any confirmatory world existed, together with the repairs of V15 (`PREREG_MEMORY.md`, amendment 1); it applies to all arms.

## V15. Two registered comparisons were unfair to the opponents (2026-12-27, found by an independent reader before confirmation)

- **What was wrong.** (1) In the memory experiment the opponent `direct` solved other problems than everybody else. (2) The registration called the strongest search without memory infeasible; it takes 28 CPU seconds per problem and is as good as the memory on nested tasks. (3) The learned judge was compared with searches over single operations only; a search over computations of one *and* two operations with the same rule reaches -1.10 where the judge reaches -0.62.
- **Consequence.** Without the check, two claims would have been reported as positive that a stronger ordinary method removes. What remains open for memory is less computation at equal quality, and for the judge whether experience adds anything on top of the strongest search.
- **Why it happened.** I tuned the opponents' free numbers but not their search space. Rule from now on: before a registration, the opponent gets every operation, depth and unit of computation that the learner uses in any phase, including its experience phase.
- **Same fault looked for elsewhere:** the ladder experiment had no exhaustive and no conventional opponent; both were added before its registration.
- **Repair of the judge:** practice states are shortlists of the two-step search, computed once and shared by all arms of a seed (`builder.bank`, `learn_bank`); training on four worlds reaches the best possible gain on those same states, so the network can represent the choice.

## V16. A learner with a memory cannot tell when the memory does not apply (2026-12-27, ladder worlds 0 and 1, development)

- **Failure:** with a memory made in another world the search is worse than without any memory, and worse than doing nothing: log loss +0.06, +0.52, +0.58 on levels 2 to 4 (8 tasks each, 48 rows) against -0.15, +0.31, +0.21 without memory. The same shows in the memory experiment (`random ahead` +0.26 to +0.92).
- **Cause:** one threshold (0.2) on the leave-one-out gain for every search. The best of 150 thousand combinations promises more than that on pure noise; the promise grows with the number of hypotheses and shrinks with the rows. Without any memory the same threshold is already too low.
- **Competing repairs:** (a) thresholds per class tuned on rehearsals in the present world; (b) a learned regression of what comes true on what was promised; (c) the same search on residuals with exchanged rows, a class is believed only for its excess. (c) costs 2% more time, because the scrambled residuals are extra columns in the same products.
- **Development result:** (c) needs no experience: wrong memory -0.28, +0.16, +0.03; right memory -3.20, -3.10, -2.98 against -2.68, -2.80, -2.56 for the old rule. (a) and (b) reach the same after 4 rehearsals and are not better. A first run suggested that (b), learned where the memory was right, fails after a move; a second draw of the rehearsals did not repeat that. Open until the full version (16 rehearsals).
- **On real tables** (96 development problems per size, no memory): fixed thresholds below 0.2 do harm up to +0.48; (c) ends between -0.03 and +0.01 at every size and with both sizes of the search. It protects, but there is nothing to gain on these tables.
- **Not a discovery of the learner:** (c) is the known permutation test of the maximum statistic, put in by Claude.
- **Consequence for results so far:** all arms of the memory and ladder experiments use the old rule, so the comparisons are fair, but all their losses are higher than necessary, and the arms with wrong or random memories are punished by a defect of the rule and not only by a lack of knowledge. The claims "beats memories without the mechanisms" must be read with that.
- **Registered result (8 worlds, 21:13 UTC):** a memory from another world costs the usual rule 0.15 [0.09, 0.21]; the scrambled search removes that without experience (0.02 [-0.02, 0.06]) and keeps the right memory's worth (2.98 [2.85, 3.10]); so do thresholds tuned on rehearsals elsewhere (0.02 [-0.02, 0.05]). **Not supported:** the learned trust is no better than a tuned threshold or the scrambled search (-0.02 [-0.07, 0.02]) and is not lost after a move (-0.02 [-0.05, 0.01]). The learner's own experience adds nothing to a known test here.

## V17. Registered result: the inventor reads failures and still loses to greedy screening (2026-12-27, seeds 1 to 4)

| Registered claim (`PREREG_INVENTOR.md`) | Result | Log loss difference, 95% interval |
|---|---|---|
| beats random programs at equal evaluations | SUPPORTED | +0.869 [0.820, 0.918] |
| failure information is needed *(this arm hides the target as well, so it repeats the lead over random; what seeing the failure adds beyond the task is the next line but one, 0.32; V7)* | SUPPORTED | +0.852 [0.812, 0.893] |
| needs its own failure, not that of another problem | SUPPORTED | +0.840 [0.791, 0.889] |
| seeing where the program fails helps, beyond the task | SUPPORTED | +0.324 [0.300, 0.348] |
| beats greedy screening at equal validations | **UNSUPPORTED** | **-0.703 [-0.855, -0.550]** |

- **What this means.** The network learned to turn a failure into a useful next computation on structures it never practised. As a way to solve the problem it is not worth its price: fitting every possible next step in closed form and validating the best eight is far better, needs no training and takes 5 to 7 seconds per seed instead of about 10 CPU minutes (corrected after V6: "15 to 90 minutes" was wall time on a loaded machine). Screening wins even with **one** validation per turn against eight (0.38 [0.28, 0.48]).
- **Binding limitation:** the space of single next steps is small enough to try completely. A learned proposer can only pay where trying is expensive or the space is too large. In this track that is the pair search (14 million candidates), where stored computations cut the cost (`PREREG_MEMORY.md`), and real training runs (A40 worker).
- **Not repaired:** a larger or longer trained inventor was not tried; the training curves were flat after 900 of 1200 steps. With 0.70 to close, and a rival without training cost, this path is closed here.

**V16, full development runs (worlds 0 and 1, 16 rehearsals, 16 tasks per level).** The harm of the wrong memory (+0.24 in both worlds) disappears with the permutation test (-0.07, -0.01), with thresholds tuned on 16 rehearsals (-0.12, -0.05) and with thresholds taken over from another world (-0.11, -0.05). So the cause is confirmed by two different repairs: the learner believed too small gains. The flexible learned trust is never better than one tuned threshold. After a move it failed in one of two worlds (+0.17 against -0.03). Registered: `PREREG_DOUBT.md`.

## V18. Two planned claims would have passed for the wrong reason (2026-12-27, found by the second independent reader before registration)

- **Ladder:** the lead of the learners was averaged over levels 3 and 4. On level 3 there is none (a search over pairs of tools gains one level for free); the large lead on level 4 hid that.
- **Self-editing:** "recursion beats a frozen ancestor" was ordinary accumulation of edits. Two of the ten settings (how far an edit goes) could not be selected at all, because they have no effect inside one life: 14 of the 18 edits of the first lineage scored exactly like their parent.
- **Repair:** claims on level 4 only, equal computation for every rival, the two dead settings removed, a rival that inherits the last procedure without knowing the outcomes, and an auditor that checks whether every arm is what its name says (`VERIFICATION.md`, V2).
- **Pattern in V15 and V18:** my own review misses rivals that are cheap and simple. An independent reader before every registration stays the rule.
- **Seen on the way:** in world 1 the fourth discovery of level 3 was pushed out of the 12 places at hand by older tools with a larger total gain. The memory has no way to keep what will be needed next (H6c).

## V19. "New mechanisms" were 14 old ones (2026-12-27, found while scaling the memory)

- **What was wrong.** `memory.random_tree` was believed to give endless mechanisms. Its filters leave 14 different behaviours in 1500 draws. The scout's documentation said "fresh mechanisms in every problem, none seen in practice"; in truth practice and examination held the same 14.
- **Consequences.** (1) The memory worlds share mechanisms: `PREREG_MEMORY.md`, amendment 3, limits the claim to this family. (2) The scout's bank "a" and its examination are withdrawn; V13 is unaffected in its conclusion (training-limited) but a success there would have proved nothing about new mechanisms. (3) The ladder is not affected above level 1.
- **How it was found.** Drawing 16 mutually different mechanisms never came to an end.
- **Repair:** `pool.py`, a stock of about 650 mechanisms of two to four operations, no two alike, split into a practice half and an examination half without relatives.
- **Rule:** a generator is measured for how many different things it can make before "new" is said about it.

**A growing memory (development, tasks with one stored mechanism inside another, 48 rows, 8 tasks per size).**

| Stored mechanisms | all pairs: gain, candidates | chance 8 | present gain 8 | distance correlation 8 | screening with single operations 8 (candidates) |
|---|---|---|---|---|---|
| 4 | 1.82, 43 thousand | 0.06 | 0.50 | 0.67 | 0.48 (22 thousand) |
| 16 | 1.96, 0.45 million | 0.00 | 0.13 | 0.79 | 1.15 (73 thousand) |
| 48 | 1.91, 4.4 million | -0.08 | 0.12 | 0.29 | 0.29 (230 thousand) |

The full search keeps its quality and pays with the square of the memory; every cheap conventional choice of the first computation loses most of the gain. This is the first place in this track where a learned proposal has clear room (compare V17: where everything can be tried, it has none).

## V20. A general scout for delayed value loses to a one-line statistic; knowing one's own memory does not (2026-12-27, development)

- **Question:** can a network learn from practice which inner computation will pay only through a second one, and use that on mechanisms that have no relative in its practice (`pool.py`)?
- **Result after 1500 updates on 2000 practice problems** (right inner computation among the first 8 of about 200; 24, 48, 96 rows): network with learned products 0.06 to 0.25, plain network 0.06, 0.23, 0.23; chance 0.06, 0.02, 0.00; own gain 0.19 to 0.33; **distance correlation 0.28, 0.38, 0.38; screening with single operations 0.17, 0.42, 0.54**. Gain of the best 8 at 96 rows: 0.80 and 0.68 against 1.11 and 1.48, of 2.66 possible.
- **Reading:** it learned something general (well above chance on unrelated mechanisms), but less than what a simple measure of dependence gives for free. It was still improving slowly, so "training-limited" remains possible; more practice was not bought, because a stronger idea was at hand.
- **Competing explanation tested by replacement:** the scout does not know which outer computations are available, the full search does. A network that imitates the learner's OWN stored computations (`scout.Filters`, `distil`: 20 to 70 CPU seconds of practice on made-up inputs, no task) and compares all pairs with the residual in matrix products names the best pair among its first 256 of 0.45 million in 88 to 94% of the tasks with 16 stored mechanisms, and in 88% with 48 (rank 384; 62% with rank 128). The same network trained on another memory names nothing.
- **So the binding limitation was knowledge of one's own memory, not the recognition of delayed value.**
- **At equal time the lead is gone (2026-12-27 11:36 UTC, `scouting.alone.0`, one seed, 16 tasks).** First the proposal of the network was made 5 to 10 times faster (memory layout), then the rivals got the same care: a fast full search, and `scout.tabled`, which tabulates every stored computation once per task on a grid of its inner argument and needs no practice at all.

| Stored | tables | filters (72 s practice) | another memory's filters | screening | alternating | everything (seconds) |
|---|---|---|---|---|---|---|
| 16 | 1.94 in 0.12 s | 1.85 in 0.41 s | 0.80 | 1.73 | 1.28 | 2.02 (0.45) |
| 48 | **1.74 in 0.29 s** | 1.46 in 0.49 s | 0.74 | 1.54 | 0.86 | 2.14 (2.31) |
| 96 | **1.90 in 0.76 s** | 1.42 in 0.89 s (119 s practice) | 0.28 | 1.14 | 0.44 | 2.55 (10.96) |

- **Why:** imitation leaves 0.27 to 0.42 of a computation unexplained (0.42 at rank 128, 0.32 at rank 512), a table with 65 points misses only the standardisation of the actual inner value. Both cost one matrix product per task. A learned approximation has room only where the exact thing cannot be written down, and stored computations are written down.
- **Decision:** no claim about learned filters is registered. `tabled` stays as an ordinary tool: 75 to 80% of the gain of the full search in an eighth (48 stored) to a fourteenth (96 stored) of its time. The longer the memory, the larger its lead over screening and alternating search.
- **Lesson, third time (V8, V15):** my first comparison ran a slow rival. A learned method must meet the fastest conventional form somebody could write in an hour, not the one that lies around.

## V21. Two registered families could have been decided for the wrong reason (2026-12-27 11:38 UTC, found by an independent reader, before any result was read)

- **An equality with a yardstick that does nothing.** "Practice elsewhere is worth as much as practice on tables" compared two arms after 1500 further updates, where first practice of any kind no longer matters (development: -0.105 without, -0.096 with). Repair: the yardstick must beat its own absence.
- **A fairness rule that refutes.** Lineages whose rival looked at fewer candidates were set to at most 0. With experience, edits lead to longer searches, so the claim about experience would have been *refuted* by its own fairness rule. Repair: the rule can stop a claim, not refute it.
- **One table (`quakes`) carries 87% of the gain on real tables.** On the other fifteen, practice teaches the judge to do less harm; adding nothing is as good. A choice with independent rows gains 0.26 there, so the computations exist; 32 to 128 rows are not enough to recognise them by any rule tried so far.
- **What earlier lives teach is mostly where they ended.** Predicting which random edits help: Gaussian process on 72 true outcomes 0.61, "closer to the nearest end point of an earlier life" 0.78, exchanged outcomes 0.48 (inside a generation) and 0.01 (among all).
- **Competing explanation tested:** the process sees outcomes only as differences between copy and parent. Rewritten as values of procedures with one offset per world, and with a length scale per setting: 0.60 and 0.56. The form is not the limit; 72 noisy outcomes hold less than four selected end points. (One development lineage; the registered claims decide.)
- **Lesson:** every equality claim needs a sensitivity condition, every fairness rule needs a look at which verdict it produces when it fires, and every "learned from outcomes" needs the rival "copied the winners".

## V22. Few labels on real tables: three repairs of the choice bring nothing (2026-12-27 11:55 UTC, development, training tables only)

- **Observation:** on real tables a choice with independent rows gains 0.20, 0.12, 0.08 log units (32, 64, 128 labels, measured without optimism), while a judge trained on tables, on other domains, or on both adds next to nothing (V21).
- **Fact measured first:** among all possible first computations the leave-one-out promise is *negatively* correlated with the true gain (-0.18, -0.14, -0.07). What promises much from few rows is mostly noise. A high threshold is the right answer to that, and the ordinary rule has it.
- **Explanation 1, the judge cannot recognise good computations:** a network trained on real tables is no better than the tuned threshold (`crossing`).
- **Explanation 2, knowledge about the inputs is missing.** Rows without labels are plentiful, so the learner set itself tasks: predict every input from the others with 512 rows and prefer computations that help there (`selfset.py`). True evidence +0.020, +0.043, +0.068; **the same evidence dealt out at random +0.018, +0.041, +0.062**; the promise alone +0.005, +0.041, +0.079. How inputs hang together says almost nothing about the target (correlation 0.03 to 0.06).
- **Explanation 3, choosing one of 200 is the mistake.** Weighting all computations at once (ridge over all, strengths by leave-one-out error): +0.016, +0.007, -0.026 against choosing with a threshold +0.021, -0.063, -0.098 (lower is better here). Choosing wins from 64 labels on.
- **What follows, and what does not** (scope corrected after R000011/F33): none of these three repairs helps on the 22 training tables. That is a statement about the three, not a proof that no rule could read more out of the same rows; the ceiling of 0.08 to 0.20 was measured with independent rows and shows that better computations exist. My working assumption is that the labels hold too little information. What could change that is more or better chosen labels and inputs (`buy`, WS5) or knowledge from closely related tasks (the memory experiments, where tasks do share mechanisms), not a cleverer reading of the same rows. No further judge for single real tables is planned.

## V23. A learned order of tasks is no better than chance (2026-12-27 12:55 UTC, development, one world)

- **Expected:** a learner that predicts from its own earlier attempts which unsolved task it can solve now finds mechanisms sooner than one that tries tasks at random.
- **Seen** (`choosing.headroom.0`, 16 mechanisms on four levels plus tasks without any, 40 rounds, number found averaged over rounds): learned 8.4; the same with exchanged outcomes 10.8; random among unsolved 9.2; cheap trial first 9.4; "try again when the tools have changed" 11.8; told the level (privileged) 14.2; without memory 3.7.
- **Explanations tested against each other:** *no room* is excluded, the privileged order gains 5. *No memory effect* is excluded, without memory only the first level is found. What remains: 40 rounds give too few outcomes to learn from while the order already matters most (the learned order is behind from the 5th round on, 1 against 3 to 5), or the features do not show solvability. The simple rule uses the one fact that matters, that a new tool makes old failures worth a second look.
- **Limit:** one world, so differences of one or two points are not established. The lead of the memory (16 against 4) is large.
- **Consequence:** no learned order in further work. The pool version of self-made operations (`forms.live`) goes through all open tasks once a day, which is that simple rule.

## V24. Buying information with real outcomes: the old credit rule never tries anything, the new one does (2026-12-27 13:43 UTC, development, one training seed)

- **Setting** (`buy.py`): a trial costs a unit and brings no gain of its own; all outcomes are measured losses of really generated specialists on real tables and generated mechanisms.
- **Seen**, mean log loss against no inputs, 768 development problems: rule 7 with full returns -0.054 (5 trials and 1.2 purchases per problem); the same crediting the next state only -0.038 (0.3 trials); exchanged outcomes -0.028; old rule, where the head that explores also decides, -0.026 (0.1 trials); buying three groups blind -0.034; best of 68 fixed plans -0.060 (all six trials, then the best group).
- **Differences over 43 sources of problems** (95%): to the one-step credit 0.023 [0.011, 0.036], to exchanged outcomes 0.032 [0.021, 0.042], to the old rule 0.030 [0.019, 0.042], to blind buying 0.028 [0.016, 0.041]; to the best fixed plan **-0.006 [-0.010, -0.002]**.
- **Why the old rule fails here as on the twin problems (V10):** same explanation, now on real outcomes: imitating the best branch in hindsight rewards lucky purchases over trials. Separate heads repair it in both problems.
- **What is not reached:** the learned policy does not beat a simple plan a person would write. Two explanations are open. *Training:* the loss was still falling at round 200. **Excluded** (14:13 UTC): 600 rounds give -0.056 instead of -0.054, over sources 0.0008 [-0.0026, 0.0042], and stay behind the plan by 0.005 [0.000, 0.010]. *No room:* "try all, buy the best" may be nearly optimal here; the best affordable set in hindsight (-0.12) is no fair ceiling, because nobody can know it.
- **My error on the way:** the first intervals treated 768 problems as independent although they come from 43 sources. Found through R000012/F37 (the same fault elsewhere), repaired in the claim code before any confirmatory run; the measured tables now carry digests (F36).
- **Consequence:** `PREREG_BUY.md`.

## V25. Looking two steps ahead costs the memory its lead when rows are few (2026-12-27 13:56 UTC, registered worlds 1001-1012)

- **Registered expectation:** with 24 rows, sums of two or three known mechanisms are solved better with the memory than by any search without it. **Result: UNSUPPORTED**, -0.11 [-0.22, 0.01] against the exhaustive search over all single computations.
- **Seen** (mean log loss, 12 worlds, sums of two / three at 24 rows): memory with lookahead -1.42 / -0.08; the same memory **without** lookahead -2.13 / -0.90; exhaustive search -1.52 / -0.19; true mechanisms without lookahead -2.27 / -1.10, **with** lookahead -1.67 / -0.30.
- **Binding limitation, by replacement:** not the memory (with the true mechanisms the loss by lookahead is the same) but the search. Pairs multiply the candidates, and the leave-one-out error of 24 rows cannot tell the best of so many from chance. At 48 rows the damage is smaller, and nested tasks cannot be solved at all without pairs (-0.17 against -2.66).
- **After the fact:** without lookahead the memory beats the exhaustive search in all 12 worlds (0.01 to 1.35 per cell). This was not the learner of this claim and earns nothing: choosing the search per cell with hindsight is not something a learner can do. *(Corrected after V6: the registration does not name one learner for all cells. The claim code uses the one with lookahead, except for "selection and combination", which the registration gives to the one without. With lookahead that claim would be -0.13 [-0.24, -0.02], UNSUPPORTED: at 24 rows simply using all stored computations is better.)*
- **What would remove it:** a learner that decides from its own data whether looking ahead is worth the risk, for example by the scrambled search of `PREREG_DOUBT.md` (threshold from the same search on scrambled answers). To be tested on fresh worlds if it is pursued.
- The other seven claims of the family, two of them registered as open: better than memories without the mechanisms (2.86), each stored part needed (1.88), experience accumulates (2.04), selection and combination needed (0.45), as good as the pair search with 14 times fewer candidates (loss 0.11), not better than it, no lead on sums from 48 rows.

## V26. The computation of the improvers was overwritten in the records (2026-12-27 16:30 UTC, registered ladder worlds)

- **Seen:** all eight ladder worlds are complete; the claim "every generation makes better tools from the same experience" came out CONTAMINATED: a later improver seemed to have looked at more candidates than the one before it.
- **First explanation, wrong:** the loop that gives earlier improvers more computation stops after 12 repeats. A replay excluded that: it counted 7 million candidates in the first pass where the record says 2.3 million in all.
- **Cause:** a recording error of mine. The record is built as `candidates of the improver, then results of the examination`, and the examination returns a field of the same name. What was saved is the cost of the examination. Only the twelve `producers` cells of each world are affected; the counts per stage of the four lineages are stored elsewhere and are right.
- **Repair:** field order corrected; `climbing.matched` replays every improver of all eight worlds. It must reproduce the stored discoveries, the learners' results and the examination's count exactly, and stores the true count; where an earlier improver really had less, it goes on until it has as much, as registered. The claim code uses the replay and refuses one that does not match. The comparison, margin and units are unchanged. The number of discoveries was known when this was decided.
- **Why the audit caught it:** the claim checks computation between neighbours in every world. The generated table called the refusal "registered runs not complete"; it now says CONTAMINATED and why.

## V27. Editing its own search: one switch explains the gain, and no proof that memory of the edits pays (2026-12-27 16:30 UTC, eight registered lineages)

- **Supported:** `recursive 3` beats its frozen ancestor on new worlds (0.91 [0.40, 1.41]); `carried 3`, which knows four earlier lives, beats it on targets nobody practised on (0.12 [0.10, 0.15]: worlds without reuse 0.23, tables 0.17, **physics -0.03, not better**; with harm on tables counted as zero 0.06), and its harm on the worst of them stays below 0.1, barely (0.04 [-0.02, 0.097]); outcomes of earlier lives predict which random edits help in a new world (0.19 [0.07, 0.31] above exchanged outcomes).
- **What the gain is (found by an independent reader, V6; after the fact).** One setting: `support` 2 to 1, store a discovery after one task instead of two. In all lives that start from I0, first edits that set it bring 0.77 on average in practice (153 different edits), all others 0.01 (196). In the examination procedures with `support` 1 gain 1.13 over I0 on average (0.16 to 1.83, 69), those without it -0.01 (at most 0.37, 27); the two `recursive` lineages that never found it gain 0.09 and 0.30. The ancestor's value came from the ladder with 32 tasks per stage; these lives have 12, so it was a poor start. The lineage found and repaired one badly chosen default.
- **No sign that it makes better memories:** made by ancestor or descendant and used by the ancestor, no difference is seen (0.01 [-0.30, 0.31], a wide interval); used by the descendant it is worth 0.54 [0.28, 0.80] more. What improved is the use.
- **Not supported:** in the first generation knowing the outcomes is **worse** than inheriting the procedure the last life ended with (-0.25 [-0.41, -0.09]); after three generations no difference is seen (-0.01 [-0.15, 0.14], too wide to call them equal).
- **Prediction must be read with care:** that the outcomes tell more than "move towards where an earlier life ended" is INCONCLUSIVE (0.15 [-0.09, 0.38]), so, as registered, it only shows that earlier lives help, by whatever route. Also open: help from the first generation (0.06 [-0.12, 0.23]) and whether these outcomes must be true (0.02, not matched in computation).
- **Open:** learning from the outcomes of its own edits against blind edits (0.27 [-0.03, 0.58]); accumulating edits against as many edits of the ancestor (0.33 [0.00, 0.67] raw, 0.06 after the rule about equal computation); choosing by results (0.89 [0.27, 1.50] raw, 0.22 after the rule). Gains are not shown to be repeated: 0.54, 0.31, 0.06 per generation, no single interval above zero.
- **Why open, two explanations.** *Too few lineages:* the learner that remembers its edits was better in all eight, but one difference was 1.13 and the others 0.01 to 0.33. *Design:* rivals whose bad settings make searches short look at fewer candidates and then count as "no loss" at most. Both are removed in `PREREG_EDITS.md` (24 fresh lineages, rivals go on until equal, a control that remembers false outcomes).
- **Limit of the whole kind of experiment:** eight given settings with a plateau near -2.6 (best procedure per lineage -2.3 to -3.3) that one or two good edits reach. What improves is a choice of settings, not a way of learning.

## V28. Practice elsewhere speeds up a judge of computations, but the judge is no better than a permutation test (2026-12-27 16:30 UTC, six registered seeds)

- **Supported:** practice on mathematics and physics helps before short practice on real tables (0.13 [0.09, 0.16]) and true lessons more than false ones (0.05 [0.01, 0.09]). *(Corrected after V6:)* false lessons give **60% of that help** (0.076 [0.064, 0.088]), and what true ones add rests on one table: without `datasets/quakes` the difference is -0.02 [-0.06, 0.01]. The help is large at 32 rows (0.37), small at 64 (0.06) and **turns into harm at 128** (-0.05 [-0.10, -0.01]).
- **Not supported, as expected:** the trained judge does not beat the best rule without practice (0.002 [-0.007, 0.012]); mixed practice is worse than practice on tables alone (0.08).
- **Open, as expected after amendment 1:** equal worth after long practice on tables has no sensitivity, because first practice of any kind no longer matters then.
- **Binding limitation:** choice by independent rows reaches -0.33, the judge -0.10, the permutation test -0.10. Without the one table that contributes most the judge stays at -0.03. The room is in recognising good computations from few rows of one table, and three attempts to learn that failed (V22).
- **What transfers is mostly restraint:** without practice the judge adds computations blindly (+0.15); most of the gain is that it stops doing harm. On this problem transfer is a statement about learning speed, not about a better learner.


## V29. Experience added parts but never changed how the learner learns (2026-12-27, found by the architecture challenger 18:53 UTC, repaired in development 19:00 to 21:10 UTC)

- **Failure:** in every experiment on this track with stored computations, a learner with much experience is exactly as good as one with none when a new task shares no part with the old ones. What it expects of an unknown function (121 coefficients, alike and independent) was written by Claude and never changes.
- **Is there room?** On the smooth functions used so far hardly: the true covariance gains 0.1 to 0.3. In domains whose functions the given guess does not expect (waves, rings, plaids, stripes) it gains 1.2 log units on average.
- **Repair:** the learner estimates the covariance of the coefficients from its own tasks, although no function ever returns (`prior.py`). Development, seed 0, mean of four domains and of 24, 48, 96 rows: ancestor -1.29, experience of 8 / 32 / 128 tasks -1.57 / -1.83 / -2.14, ceiling -2.44. With experience in another domain -1.15, with exchanged answers -1.40.
- **A rival that would have been missed:** choosing the most likely of 31 usual kernels for every task, without experience, reaches -1.89. The gain over the ancestor (0.84) is mostly reached by that; what experience adds to a strong learner is 0.24. It is a registered claim of its own.
- **First version too weak, my error:** 30 rounds of the estimation are far from converged (stripes -1.75 instead of -2.14); the experiment would have underrated the idea. Found by looking at the likelihood, repaired by acceleration and a stopping rule.
- **Reading its own experience better:** with 16 rows per task the ancestor finds the right two inputs in half of its tasks; the learner made from them reads the same rows again (0.50 to 0.74 right on average) and learns more from them (+0.18), a third time +0.05, then nothing. Better reading of 256 tasks is worth about as much as 512 tasks read by the ancestor. With 48 rows a second reading adds nothing. So the gain repeats, and saturates at the ceiling set by perfect reading.
- **Registered:** `PREREG_EXPECT.md`, 12 fresh seeds.

## V30. The rule for delayed value worked on the seed it was found on and on none of six fresh ones (2026-12-27 21:13 UTC, registered)

| Registered claim (`PREREG_CREDIT.md`) | Result | Difference, 95% interval |
|---|---|---|
| learned plan beats the best one-step plan | **UNSUPPORTED** (expected: supported) | -0.016 [-0.026, -0.007] |
| needs complete returns | UNSUPPORTED | 0.001 [-0.002, 0.004] |
| does not gamble when the sign is missing | SUPPORTED | -0.001 [-0.003, 0.000] |
| one head for exploring and deciding gambles | SUPPORTED | 0.467 [0.423, 0.511] |
| needs true outcomes | SUPPORTED | 0.433 [0.215, 0.652] |

- **Symptom:** all six networks take the safe small reading (loss 0.70) and never, or by chance (seed 2: a key in 25%, the right one in 12%), the key that opens the large one (0.02 to 0.09). On seed 0 the same rule found it in every problem.
- **What the supported claims are worth now:** a learner that always peeks also "does not gamble". The two that remain show that the old rule was worse and that false outcomes hurt.
- **My error:** a rule found by diagnosis on one seed was registered on the strength of that seed. A second development seed would have shown it for 7 CPU minutes.
- **Where they stand:** seeds 3 and 6 have learned half of the way back (if the right key is forced, they end at 0.36 and 0.49 instead of 0.70); in seeds 1, 3 and 6 the exploring head opens a key in 93 to 100% of the problems, the right one in half of them: chance. (Corrected 23:14 UTC after the independent reader: I had taken this for "plays the path in half of the problems".) Seeds 2, 4, 5 show nothing of the path.
- **Explanations under test (development, these seeds are used up):** (a) too little training: 1000 instead of 250 rounds; (b) the exploring head collapses to peeking and stops producing the states in which the path pays: random histories instead (`wander7`, the simpler rival the challenger named). Results below when they are in.
- **Consequence:** WS5 has no confirmed learned plan with delayed value on this problem. Real purchases (`PREREG_BUY.md`) use the same rule and are judged on their own registered seeds.

## V31. False operations: judged by the tasks they were made from (2026-12-27 19:05 UTC, development, found by the architecture challenger)

- **Failure:** in the world without reuse 4 of 8 tasks whose function occurs once were "explained" by operations shaped from pairs of unrelated tasks; two tasks and 121 coefficients always find something in common. I had written "no false operation". And a fixed threshold of 0.1 made the learner 0.26 to 0.67 worse than doing nothing on tasks it cannot solve.
- **Repair:** an operation counts only for tasks it was shaped without; answers must beat 19 scrambled searches (V16). In development 0 of 32 false explanations, harm 0.00 to 0.04, and nothing lost on the solvable tasks.

## V32. The hierarchical core does not train through its full recurrence here (2026-12-27, development, one seed)

- **Symptom:** in a control problem that needs k steps of thought (following k links), the gated core trained with 8 passes solves k up to 5 and only with all its passes; the hierarchical core with 8 segments stays at chance (loss 2.77 = ln 16) at learning rates 0.001 and 0.0003, with gradients through all 24 calls and with upstream's truncated gradients.
- **In upstream's shape** (2 segments of 3 fast steps and one slow, truncated gradients) it trains and solves k = 2; with one segment k = 2 as well. One pass of any core solves k = 1 only.
- **So** the cores can use recurrence, and the finding "more passes change nothing" on the investigator's problems (H8) is a finding about those problems. A ranking of cores is not established: longer training and more seeds are queued.
- **More seeds (2026-12-28 05:30 UTC), links followed right in at least 90% of the cases, three seeds each, equal steps:** gated core with 8 passes 5, 5, **0** (the third seed is at 77% for one link and was still learning); gated core with one pass 1, 2, 3; flat core of the same size 1, 1, 2; hierarchical core in upstream's shape 2, 1, 0 (89% for one link), with four times the steps 2 (one seed). *Corrected: "one pass of any core solves k = 1 only" held for the first seed only.* Recurrence reaches further than any single pass (5 against 3) but trains less reliably; the longest chain asked for in training is 8, and with this training no core follows six.
- **The failed seed was training-limited (2026-12-28 07:14 UTC):** the same seed with four times the steps (16000) follows chains of **1 to 7 links** (100, 100, 100, 95, 100, 100, 100%; 8 links 24%) with its 8 passes, and none with a single pass or with 16. So thinking in steps can be learned up to one link less than the passes allow, and the number of passes is then built in: more passes than practised destroy the answer. The equally long control without recurrence (`depth.flat.0.001.0.long`) is running.

## V33. Thin experience did not transfer until the learner chose its own experiments (2026-12-27 22:00 to 22:55 UTC, development)

Real training of small networks with one of 256 update rules; 144 made-up targets as experience; examined on real tables, convolutional networks on digits, recurrent networks on sequences (`trials.py`, `tryouts.py`). Regret = log loss above the best rule of the target.

- **First failure: the learned belief.** Mean and covariance of the outcomes of all 256 rules, learned from complete outcomes on 192 targets, each next experiment chosen by its expected use: regret after four experiments 0.10 to 0.15. A fixed list made from the same outcomes: 0.055. Trying noise levels, pulls, sampling instead of formulas, and old targets as hypotheses (weights by agreement) did not reverse it (leave one kind out: 0.13 to 0.24 against 0.07).
- **Why:** outcomes have heavy tails (a rule works or fails), which a Gaussian belief smears; and a few rules are good almost everywhere, so that a list of complements leaves little for adapting to earn (own list of the kind examined: 0.03).
- **Second failure: thin experience.** With 16 random rules on each target (2304 trainings) nothing of the transfer to convolutional networks is left (regret before any experiment 0.80, all outcomes known 0.11). Learning which *properties* of a rule matter did not help.
- **Binding limitation found by replacement:** same number of trainings, other choice of experiments. A person's plan (all rules on three targets, then halving) recovers it (0.11). So the learner lacked neither capacity nor data but **the right data**.
- **Repair by the learner:** it draws one possible quality for every rule from what it still holds possible and tries the 16 that look best then. 0.11 to 0.21 with the same 2304 trainings.
- **Wrong first look, my error:** on the outcomes shown (one training each) investigators choosing for their successors by their lists seemed better than random choices (0.18 and 0.13 against 0.29 and 0.31 after four experiments); judged by three fresh trainings on new targets they were not. The best of noisy outcomes is not a judge of itself.
- **Does not transfer:** recurrent networks. A usual list (Adam at several step sizes first) is better there (0.15 against 0.19), and even complete outcomes of the made-up targets give 0.21.
- **Registered:** `PREREG_TRIALS.md`, 12 youths, new targets of all kinds.

## V34. Discovery by learned expectations is strong in one domain and absent in another (2026-12-27, development, seed 0)

Twelve hidden functions in three levels, tasks of 32 rows. Loss on new tasks, mean of six cells, ancestor / experienced / best usual kernel: stripes 0.00 / -1.08 / -0.86; waves -0.63 / -0.95 / -1.01; rings -1.05 / -1.03 / -0.99.

- **So** the large gain in learning single tasks (V29) carries over to discovery only where the ancestor finds nothing at all. Pooling many tasks of one function replaces a good expectation: the ancestor needs only a foothold.
- **Fourth domain (plaids, 2026-12-28 00:10 UTC):** -1.21 / -1.42 / -1.49; functions found 4 / 5 / 8 of 12. Over the four domains: share found 0.25 / 0.38 / 0.46, loss -0.72 / -1.12 / -1.11; experience in another domain 0.17 and -0.60, exchanged answers 0.23 and -0.77.
- **The ceiling is low:** with the true covariance of the domain 0.52 are found (-1.31), with all operations given -2.15. At 32 rows more is lost in the search over computations than in the expectation about functions.
- **Consequence:** the claims and margins stay as written before the other domains were seen; the expectations in the registration are lowered. In development the gain in functions found (0.125) lies below the registered margin (0.15).

## V35. Trying before buying, with outcomes of real learning: found, worth less than the margin (2026-12-27 23:00 UTC, registered, 6 seeds, 768 fresh problems, 43 sources)

| Registered claim (`PREREG_BUY.md`) | Result | Difference, 95% interval over seeds; over sources |
|---|---|---|
| later returns are what teaches it to try first | **INCONCLUSIVE** (expected: supported; margin 0.01) | 0.008 [0.003, 0.013]; 0.008 [0.002, 0.013] |
| the outcomes must be true | SUPPORTED | 0.025 [0.018, 0.033]; 0.026 [0.020, 0.032] |
| beats both registered plans without trials | SUPPORTED | 0.015 [0.010, 0.020]; 0.015 [0.008, 0.022] |
| as good as the best fixed plan with trials | INCONCLUSIVE | worse by 0.011 [0.006, 0.016] |
| better than the best fixed plan with trials | UNSUPPORTED (expected) | |

- **Behaviour:** with complete returns all six policies try first (in 65 to 100% of the problems, 2.4 to 5.6 trials, one or two purchases); with the credit of the next state only, none does (0 of 6; under one trial per problem). A trial brings no gain by itself. The plan is worth little here: 0.008 in log loss, less than the margin set beforehand.
- **Read by the independent verifier (23:12 UTC, V8), corrected:** I had written "so this is delayed value learned". Policies trained on *false* outcomes also open with a trial (seeds 2 and 4 always, seed 5 in 40%), and one-step credit cannot open with one by construction. The registered test of the sentence is the first row, INCONCLUSIVE. And "every plan without trials" was two plans: buying three blind, and stopping by the own checked loss. A better one (most columns first, at most three, stop at a checked loss below -0.1; chosen on the practice problems) is 0.009 [0.004, 0.014] behind the learner: below the margin. It is post hoc; a new registration needs a searched plan without trials.
- **What limits it:** the gap to the best of 68 fixed plans (six trials, one purchase, always) is larger than the gain over myopia. Seed 2 learned a weaker plan (2.4 trials). The practice return of a plan differs by hundredths while single outcomes spread by tenths; the deciding head has to tell values apart that hardly differ. A narrower range of values (challenger, V7) is the next controlled replacement.
- **The 18 stored policies**, examined again from their weights alone, gave the recorded losses exactly.

**V35, continued (2026-12-28 00:30 UTC, development, seed 0): neither repair closes the gap to the best fixed plan.** Mean change of the independent loss over the four exams (more negative is better): registered rule -0.054; with products of action and situation (V36) -0.049; learning values relative to the other actions in a narrower range -0.056; best of 68 fixed plans -0.061. Differences between the rules are as large as between repeated trainings. I stop here: on these problems one fixed plan is nearly the best possible policy that uses what the learner sees; an adaptive plan would need signs of *which* problem profits from what, and the learners did not find any.

**V30, continued (23:10 UTC): the way of thinking is not what decides it.** Reported controls of `PREREG_CREDIT.md`, three seeds each: one pass 0.71, 0.71, 0.71; one pass through twice as many layers 0.71, 0.71, **0.003**; four passes 0.71, 0.71, 0.70. With the seven runs of the registered core (one of them, the development seed, 0.02) two of sixteen trainings find the path, with and without recurrence. Three seeds per variant do not decide whether capacity or depth matter (the one success among them is the largest network).

## V36. The deciding head could not say "this action IF this sign" (2026-12-27 23:14 to 23:51 UTC, development; the cause of V30)

- **Measured in the finished networks of V30** (1000 fresh problems each, `D.branches` for true returns): in seeds 1 (after four times the training), 3 and 6 the right key really leads to 0.40, 0.34, 0.51 and the wrong one to 1.66, 1.07, 1.03. The deciding head predicts 0.71 to 0.75 for **both**; it orders the two keys correctly in 49 to 61% of the problems. The exploring head as well: 48 to 54%.
- **So neither explanation of V30 was right.** (a) Too little training: 1000 instead of 250 rounds, seed 1: still 0.69, still no order. (b) The exploring head stops producing useful histories: random histories, seed 1: 0.72, still no order, although the true values differ (0.59 against 1.05). The evidence was in the data. The network averaged over it.
- **Why:** what an action *is* and what the situation *shows* enter as sums and through one-headed attention. "Key A is good" is false on average, "sign 1 is good" is false on average, only the pair says something: a plateau on which the gradient is nothing.
- **Repair:** the features of the action are multiplied with a summary of the situation before values and preferences are read off (`Policy(bind=True)`, 66 thousand further weights). Same rule, same training. Seeds 1 and 2: loss 0.018 and 0.097 instead of 0.70, the right key valued higher in 100%, and the right lens after it.
- **A person's repair, and a known one** (bilinear or gated scoring); the learner did not find it. What it shows: the learning rule for delayed value was right, and the verdict on it in V30 was a verdict on the network.
- **Lesson:** "it does not find the plan" was three different statements: is the value visible in the data, does the network represent it, does the choice follow. I had tested only histories and training length. The independent reader's question (is it the *right* key?) found it in ten minutes.
- **Registered:** `PREREG_BOUND.md`, eight new seeds, with a control of the same number of weights that adds instead of multiplying.

**V36, continued (2026-12-28 00:15 UTC).** The third failed seed (3) still fails with products (0.71; keys told apart in 53%), so two of three. In seed 2 the plan appeared only in the last 25 of 250 rounds; the step comes suddenly after a plateau, at a time that varies. Seed 3 with 1000 rounds is queued: training-limited or not. Eight new seeds were registered at 250 rounds before this was known; the registration stays as it is. **Result (02:50 UTC): with 1000 rounds seed 3 finds the plan as well (0.007).** So it was training: with products all three formerly failed seeds are solved, without them none, not even after 1000 rounds. **On real purchases the products bring nothing** (development exams, seed 0: mean -0.049 against -0.054 with the old network, -0.060 for the best fixed plan): there the difficulty is another one.

## V37. The investigator was written off on an old exam and is good exactly where it should be; its opponents were tuned at the edge of their grid (2026-12-28 00:20 UTC, development)

- **What stood here:** "specialists from generated weights are clearly worse than a tuned forest at 128 rows (0.894 against 0.773)". True for the first network without updates on an exam that was replaced at 07:43 (R000006). The two records of 06:10 were still lying beside new ones; only the check of problem identities (`ids`) stopped a comparison across exams. They are now marked `superseded_`.
- **On the present exam** (128 problems per kind, core without recurrence, 8 updates of its own rule, minus the best of six tuned conventional learners): 8 rows: unseen mechanisms -0.052 [-0.062, -0.044], unseen *families* of mechanisms -0.043 [-0.058, -0.027], unseen tables -0.005 [-0.014, 0.004]. 32 rows: 0.004, 0.044, 0.014. 128 rows: -0.001 (16 updates), 0.130, 0.014. Against a tuned network of the same kind it is ahead at every size and kind.
- **Half of it is not reading.** The generator that never sees the evidence (one learned start and one learned rule for all problems) with its best number of updates also beats the tuned learners at 8 rows; reading adds 0.02 to 0.03.
- **My fault in the opponents:** at 8 rows every tuned learner chose the largest mixture with the class shares that the grid allowed (0.6). The strongest fixed opponent is a mixture of all settings of all learners with the best convex weights on practice problems; now built (`classic.crowd`). Until it has been measured the numbers above claim nothing.

**V37, a blind check:** `Exam.ids` covers row numbers only. For invented problems it is one and the same digest for every kind and salt, so a comparison of different invented exams would have passed. Found by looking at equal digests; repaired (`Exam.content`, tested with a shuffled copy). The scores of the gated core, measured again, are the old ones: nothing compared so far was wrong.

**V37, continued (2026-12-28 01:00 UTC): the lead is gone against the stronger opponent.** 8 rows, mean log loss, written specialists (4 updates) / best tuned single learner / tuned mixture of all: unseen mechanisms 1.126 / 1.178 / **1.122**; unseen families 1.149 / 1.192 / **1.147**. The "advantage" of 0.05 was the missing mixture. What is left to test: whether the investigator is limited by its training (3000 steps, 96 thousand problems; `main.flatlong.0` has four times as many), and what a problem costs once the practice is paid.

## V38. An improver does not visibly gain from remembering what its own edits brought (2026-12-28 02:18 UTC, registered, 24 fresh lineages)

| Registered claim (`PREREG_EDITS.md`) | Result | Expected |
|---|---|---|
| learning from their outcomes beats blind edits | **INCONCLUSIVE** 0.035 [-0.085, 0.154]; without the rule about equal computation 0.084 [-0.060, 0.229] | supported |
| the outcomes must be true | **INCONCLUSIVE** 0.006 [-0.101, 0.113] | supported |
| choosing the survivor by results matters | SUPPORTED 0.54 [0.24, 0.83] | supported |
| accumulating beats as many edits of the ancestor | SUPPORTED 0.17 [0.01, 0.33] | open |
| every generation improves on the one before | SUPPORTED, smallest step 0.23 [0.03, 0.43]: -1.39, -1.70, -2.11, -2.34 | unsupported or inconclusive |

- **So the earlier 8 of 8 lineages (V27) were not repeated.** What demonstrably improves this improver is variation and selection over generations. No use of the outcomes is shown; an effect of up to 0.11 (true against exchanged) or 0.15 to 0.23 (learned against blind) is not excluded. *(First version: "were luck", "the model does nothing"; an inconclusive result does not carry that, V9 of `VERIFICATION.md`.)*
- **Why (reported extras):** one setting carries most of the gain (`support` 1 instead of 2): 22, 20 and 22 of 24 lineages of `recursive`, `learned`, `fooled` end with it, 9 of 24 under random survival; with it a lineage reaches -2.4, without it -1.2 to -1.7. Selection finds that switch by itself in one or two generations. Among lineages that have it, knowing the outcomes is worth 0.11 [-0.01, 0.23]. With 6 and 12 noisy outcomes over eight settings there is little to know.
- **Two explanations left apart:** too few outcomes, or nothing further to find. The first is addressed by `procedures.carried` (72 outcomes of earlier lives, V27: no better than inheriting the last procedure); so a longer memory of outcomes did not help either. The second fits: the best procedures are close to each other.
- **Control after the fact (03:30 UTC, not registered: the switch was found by reading lineages):** the ancestor with nothing but `support` 1 repaired reaches -2.12 on the same examinations. That is 0.73 of the 0.96 the full lineages gain (76%). The lineage ends 0.23 [0.07, 0.38] better, one with exchanged outcomes 0.22 [0.07, 0.36], and both search a third as many candidates (3.2 and 4.1 against 9.9 million). Lineages without accumulation are not better than the one switch (-0.03 [-0.19, 0.14]). So three generations of edits find more than one lucky switch, but most of the score is the switch: lineages that flip it in a step supply 93, 77 and 83% of the three steps; the others gain 0.04, 0.14 and 0.05 [-0.06, 0.16]. The two supported claims are fragile: leaving out one lineage can bring the lower end of the last step to -0.005, and any one of eleven that of "accumulating" below zero (independent reader).
- **Independent recount:** for four lineages (2001, 2004, 2018, 2022) one generation of each of four kinds was lived again from the stored procedures: all scores and candidate counts came out exactly.
- **Consequence for the question of recursive improvement:** in this small space recursion works as evolution, not as learning about change. The learned part of the A40 worker's researchers lies elsewhere (rules of training), and the same question has to be asked there.

## V39. Experience with made-up networks pays on real training; one kind of target carries most of it (2026-12-28 02:52 UTC, registered, 12 youths, 88 unfamiliar targets)

Regret (mean log loss of the named update rule above the best of 256, fresh networks, mean after 1, 2, 4, 8 experiments), differences with 95% intervals over youths and over targets:

| Registered claim (`PREREG_TRIALS.md`) | Result | over youths | over targets | expected |
|---|---|---|---|---|
| experience makes investigations of unfamiliar networks cheaper (against the best of three without) | SUPPORTED 0.152 | [0.133, 0.171] | [0.064, 0.240] | supported |
| choosing its own experiments teaches more than random ones | SUPPORTED 0.086 | [0.040, 0.131] | [0.061, 0.111] | uncertain |
| the outcomes must be true | SUPPORTED 0.263 | [0.163, 0.363] | [0.176, 0.349] | supported |
| still improves after 48 targets | SUPPORTED 0.046 | [0.023, 0.070] | [0.024, 0.069] | uncertain |
| what it learns improves how it investigates (same number of trainings) | SUPPORTED 0.041 | [0.002, 0.080] | [0.020, 0.061] | rather not |
| as good as a person's plan for the same number of trainings | SUPPORTED, 0.016 behind | [-0.038, 0.007] | [-0.023, -0.008] | uncertain |
| adapting to outcomes on the target beats its fixed list | **UNSUPPORTED** 0.003 | [-0.009, 0.016] | [-0.005, 0.012] | uncertain |

- **Where it comes from: convolutional networks.** Without them the first claim would fail (0.030 [0.021, 0.039] over youths, [-0.006, 0.065] over targets; margin 0.05). Convolutional networks on digits 0.397, networks on real tables 0.032, recurrent networks 0.027. For the last two the interval over targets reaches zero ([-0.015, 0.079], [-0.030, 0.085]); the interval over youths does not. The person's list of usual rules is poor on digits at these short trainings (0.61), and that is most of the average. Against random tries the gain is clear for every kind (0.09, 0.63, 0.13).
- **V33 is corrected:** in development recurrent networks showed no transfer (-0.04 on 8 targets); over 24 targets a small one.
- **What the learner does not have:** it does not use what it sees on the target beyond picking the best tried rule. Its advantage is a better order of trying, learned elsewhere; its first rule alone is at 0.303, that of the usual list at 0.371. A person's elimination plan does this better (0.020 [0.005, 0.035] when the learner's chance choices are averaged over eight draws, independent reader).
- **How firm "what it learns improves how it investigates" is:** with eight fresh draws of its choices five of eight repetitions are supported, three inconclusive; averaged 0.034 [0.024, 0.045]. Own against random choice is robust (0.076 [0.057, 0.095]).
- **Checked after R000026/F74:** an outcome does not depend on which rules were trained next to it. Two targets of each of seven kinds trained again: identical to the stored outcomes in another order and in stacks of 16 instead of 256; trained alone at most 0.0005 different (`shapes.py`). The regret is measured from the best of 256 *fixed* rules as measured; it bounds lists of these rules, not what a learner that makes or adapts rules could reach.
- **Cost:** to be as good as 16 random tries it needs 4 trainings per target; its 2304 trainings are paid back after 192 targets (`EFFICIENCY.md`). Against the Gaussian process, which is at 0.165 after 16 tries where the learner needs 8, after about 288. After 16 experiments its lead over the best without experience is not shown any more (0.024 [-0.021, 0.069] over targets).
- **The part that concerns recursion:** at the same number of trainings learners end better the more the chooser knows: random choice 0.305, choices frozen after 48 targets 0.260, choices by growing knowledge 0.219. The lower end over youths (0.002) is close to zero. *First version of this line, corrected 03:15 UTC: "improved knowledge improves the experiments that improve knowledge". The chooser with growing knowledge has also seen more trainings; V40 separates the two.*

## V40. Research on real training improves once and then follows the amount of evidence, not itself (2026-12-28 03:20 UTC, development, 12 used youths, 40 orders each)

A fresh learner learns from 576 trainings; only who chose them differs (`heirs.py`). Regret on unfamiliar networks after the third generation:

| Chooser | regret | minus descendant, over youths |
|---|---|---|
| random | 0.300 | 0.043 [0.032, 0.053] |
| frozen ancestor (knows 576 random trainings) | 0.270 | 0.013 [0.003, 0.022] |
| ancestor's line with as many trainings as the descendant | 0.262 | 0.005 [-0.004, 0.013] |
| knows as many trainings, all random | 0.260 | 0.002 [-0.006, 0.010] |
| descendant (knows 1728 trainings, each part chosen by the generation before) | 0.257 | |
| knows all outcomes of the earlier targets | 0.231 | -0.027 [-0.035, -0.019] |

- **The frozen ancestor alone would have made a false positive:** the descendant beats it, and yet nothing recursive happened. Given as much evidence, the ancestor's choices or pure chance serve as well.
- **Knowledge of the last generation only is worse than useless:** a learner that has seen only good rules takes untried ones for equally good and is back at random choice (0.30) in the second generation, better in the third, and so on. What was tried and dropped has to be inherited too.
- **Binding limitation:** not the choice (with complete knowledge there are still 0.027 to gain), and not the learner, but how little 16 trainings per target tell about 256 rules. More evidence helps whoever collected it. In a fixed set of rules there is nothing for better research to open up; compare the ladder (V26), where every discovery makes new ones possible.
- **Registered** on twelve fresh youths: `PREREG_HEIRS.md`.

## V41. A learner whose expectations grow with experience: supported in twelve of thirteen claims, and where it does not hold (2026-12-28 03:27 UTC, registered, 12 fresh seeds, four domains whose functions never return)

Log loss, difference per seed, mean of four domains (`PREREG_EXPECT.md`):

| Registered claim | Result | 95% interval | expected |
|---|---|---|---|
| experience makes a better learner | SUPPORTED 0.84 | [0.73, 0.96] | supported |
| more experience, better learner (smallest step 0, 8, 32, 128 tasks) | SUPPORTED 0.24 | [0.21, 0.27] | supported |
| it is knowledge of this domain | SUPPORTED 0.90 | [0.78, 1.02] | supported |
| the answers must be true | SUPPORTED 0.75 | [0.66, 0.85] | supported |
| beats the best of 31 usual kernels (all without direction), chosen on the same experience | SUPPORTED 0.18 | [0.15, 0.22] | uncertain |
| learning on top of the best usual kernel | SUPPORTED 0.32 | [0.30, 0.34] | supported |
| beats the best usual kernel picked for each task | SUPPORTED 0.21 | [0.17, 0.25] | supported |
| **experience in four other domains helps in a new one** | **INCONCLUSIVE** 0.08 | [-0.00, 0.17] | uncertain |
| no harm where the given expectations were right | SUPPORTED, 0.02 worse | [-0.00, 0.04] | supported |
| a better learner learns more from the same experience | SUPPORTED 0.13 | [0.10, 0.15] | supported |
| and once more | SUPPORTED 0.07 | [0.04, 0.10] | uncertain |
| a second reading is worth more than twice the experience | SUPPORTED 0.05 | [0.02, 0.07] | uncertain |
| the reader must know the domain | SUPPORTED 0.11 | [0.08, 0.14] | uncertain |

**Read domain by domain (not registered), three averages hide an opposite sign:**
- Against usual kernels the learner **loses in `waves`** (0.30 behind the chosen one, 0.20 behind the one picked per task) and wins in rings, plaids, stripes (0.16 to 0.55). Learning on top of the usual kernel never loses (waves -0.02 [-0.06, 0.02], elsewhere 0.31 to 0.70).
- **The list of usual kernels was weak, my error:** none of the 31 has a direction, though plaids and stripes have. With separable cosines and oriented Gaussians added (chosen by the same rule; list made by the independent reader after seeing the domains) the lead over the best chosen kernel is gone: -0.006 [-0.091, 0.079]. Learning on top of the kernel keeps a lead (0.136 [0.066, 0.206]). The registered verdict stands for the registered list.
- The lead over the kernel picked per task is 0.52 at 24 rows and gone at 96 (-0.04 [-0.09, 0.01]).
- A second reading is worth more than twice the experience in plaids and stripes (0.16, 0.10) and **less in waves and rings** (-0.04, -0.04). Against the ancestor's reading estimated longer it is worth nothing on average (0.005 [-0.025, 0.035]).
- **Exchanged answers are not worthless:** they still help the ancestor by 0.09 [0.07, 0.12] in all twelve seeds, a tenth of the gain. What that part learns is probably only the size of the signal and the noise.
- Experience in other domains helps in plaids and stripes (0.22, 0.14), not in waves and rings, and is **far behind a usual kernel picked without any experience** (0.55 [0.46, 0.64]). So there is no useful transfer between domains here, whatever becomes of the open claim.

**The recursive part.** The same 512 tasks of 16 rows, read again by the learner they produced: 0.167, 0.071, 0.019, 0.009 per reading. It is real (longer estimation without the better reading brings 0.04 of the first 0.17; a reader improved elsewhere is 0.11 worse), it shrinks by more than half every time and it ends 0.08 short of a learner told which inputs matter. **Self-improvement that converges**: the evidence is finite, and the reading can only lose less of it. The way of learning stays the one Claude wrote; what changes is what it expects.

**Limit:** all four domains consist of functions of two inputs with a common covariance. That form was given.

## V42. Research on real training does not improve itself from generation to generation (decided 2026-12-28 05:01 UTC, registered, 12 fresh youths, 88 targets)

A fresh learner learns from 576 trainings; only who chose them differs. Regret on unfamiliar networks, third generation (`PREREG_HEIRS.md`):

| Registered claim | Result | over youths | over targets | expected |
|---|---|---|---|---|
| the third descendant's experiments teach more than random ones | SUPPORTED 0.047 | [0.034, 0.059] | [0.036, 0.058] | supported |
| more than its frozen ancestor's | **UNSUPPORTED** 0.005 | [-0.004, 0.015] | [0.001, 0.010] | rather supported |
| more than an ancestor's with as many trainings | **UNSUPPORTED** -0.003 | [-0.009, 0.003] | [-0.005, -0.001] | unsupported |
| own experience makes a better chooser than as much random experience | **UNSUPPORTED** -0.004 | [-0.017, 0.009] | [-0.008, -0.001] | unsupported |
| every generation is better than the one before | **UNSUPPORTED** | smallest step -0.001 | | unsupported |
| there is still something to gain | SUPPORTED 0.026 | [0.021, 0.031] | [0.013, 0.039] | supported |

- **Choosers by generation** (random 0.313; first 0.270, second 0.265, third 0.266). One generation of random experience gives nearly everything; what is chosen by it teaches the next chooser nothing more.
- **The development result (0.013 over the frozen ancestor) was optimistic**, as feared in V40.
- **How this fits V39** (a learner that goes on choosing by what it learns ends 0.041 better than one with frozen choices): there one learner keeps all outcomes, and concentrating its trainings on good rules measures these rules better *for itself*. A fresh learner that gets only the new outcomes gains nothing from the better chooser. So V39 shows learning, not improvement of the way of learning.
- **What is left as an explanation:** the set of rules is closed. Knowing all outcomes of earlier targets would still help by 0.026, so better knowledge of the same kind has some room; it comes from the number of outcomes, not from who chose them.
- **Where recursion did hold on this track:** where a finding makes others possible (ladder V26, rereading V41 until the evidence is used up), or where variation accumulates (V38).

## V43. Why experience of other domains did not help: it was melted into one expectation, and there was too little of it (development, 2026-12-28 05:25 UTC, seed 0)

- **Failure:** `broad` in V41: 128 tasks from four other domains, one covariance, 0.08 [-0.00, 0.17].
- **Two explanations tested against each other** (`families.py`; the new kind never among the old ones; mean loss after 1 to 8 tasks, four kinds): *too little experience*: the average of 48 old expectations (3072 tasks) instead of 128 tasks is already worth 0.30 over learning from scratch. *Melting*: finding the mixture that fits the new domain is worth another 0.12. Both hold.
- **A new failure on the way:** fitted to one or two tasks, the mixture was worse than the average (waves -1.43 against -1.61). First impressions were believed too much. How hard to hold on to the average is learned from old domains met as if new (0.1 to 0.3; both ends of the range are worse).
- **The strongest rival is again a person's list:** 99 usual kernels mixed by the same method are ahead in waves (-2.22 against -1.70), plaids (-2.44 against -2.26) and slightly in rings. A life in 48 domains does not replace knowing which kernels exist.
- **Hardly any recursion at this level:** learning every old domain once more with what the others taught changes nothing in stripes (64 tasks per domain: -1.79 against -1.81; 8 tasks per domain: -1.62 against -1.62) and rings (-1.60 against -1.60, third pass -1.60); in waves with 8 tasks per domain it brings 0.09, a third pass 0.02, and going over every domain again by itself already 0.04. One seed; not registered.
- **Registered:** `PREREG_FAMILIES.md`, eight fresh lives.

## V44. Why a person's list beat a life in 48 domains: whole expectations cannot be recombined; the learner can find their common parts itself (development, 2026-12-28 05:55 to 07:46 UTC, seed 0)

- **Limit found in V43:** the mixture of old expectations loses to 99 kernels written by a person (after two tasks in plaids -2.21 against -2.32, waves -1.68 against -2.20, stripes -1.82 against -2.32).
- **Two attempts at common parts.** (1) *One basis in which all old expectations are diagonal* (joint diagonalisation): 25 to 33% stay off the diagonal, single directions believe the first task too much, worse than the mixture (waves after one task -1.05). (2) **Privileged replacement:** handed the ideal parts of a world that does not change under shifts (waves of 167 frequencies), the same estimate gives -2.69 after two tasks in plaids, -2.17 in stripes. **So the representation was the limit, not the amount of experience and not the estimate.**
- **The learner's own way to them** (`moves.py`): it looks for the *moves* of the two inputs under which everything it has learned to expect stays the same (6 unknown numbers of an affine move, lowest eigenvectors of the total violation). From four kinds of domains, whichever is left out, exactly two moves come out (violation 0.15 to 0.24, all others above 0.69): the shifts, within 1.1 degrees. Functions that these moves only turn in phase are its parts; they are waves to 0.98 and more, although nothing says "wave".
- **Worth** (parts alone, one and two tasks in the unseen kind): plaids -2.49, -2.59 (person's 99 kernels -2.19, -2.32; learning from scratch needs 64 tasks for -2.52), stripes -2.14, -2.22, waves -1.83, -1.69; worse in rings, whose expectations do change under shifts.
- **Suspicion against my own result:** Claude's guess, from which every old domain is learned, does not change under shifts either (violation 0.00). The shifts may be inherited rather than discovered. Hence a second world in which everything depends on angle and logarithm of distance (`moving.py`, `turned`): there the given guess and the person's list are both wrong. With exact expectations the same search finds turn and zoom there (within 15 degrees), and the parts it derives turn a whole number of times, which nobody told it either. Lives in that world are being learned.
- **Smaller failures on the way:** parts with coefficients up to 380 (ridge too weak); a fixed threshold for "changes nothing" (dropped; foresight decides whether parts are used); the pull chosen by likelihood was too cautious (now by predicting held-back rows of old tasks), and one pull for every stage was wrong (now one for 1, 4 and 12 tasks); a price for every part present did not help; a kind of domain whose functions the generator never admitted ran for ever (trait repaired, generator now stops with an error).

## V45. Networks written by a network: decided as predicted, equal at eight rows, behind at 32 (2026-12-28 07:46 UTC, registered, 4 fresh writers, 2 blind ones, 1152 fresh problems, 29 sources)

| Registered claim | Result | over sources | expected |
|---|---|---|---|
| at 8 rows as good as the strongest conventional learner | SUPPORTED +0.002 | [-0.002, 0.005] | supported |
| at 8 rows better | **UNSUPPORTED** | | unsupported |
| at 32 rows as good | **UNSUPPORTED** -0.032 | [-0.050, -0.014] | unsupported |
| reading the evidence matters | SUPPORTED 0.032 | [0.021, 0.043] | supported |
| a new problem costs 20 times less computation | SUPPORTED, 182 times [104, 321] | | supported |

- **Reported without a test:** its own update rule beats an ordinary one on the same written weights (8 rows 0.007 to 0.013, 32 rows 0.02 to 0.05); evidence of another problem costs about 0.1 at 8 rows and more than 0.2 at 32 (before any update); a writer trained without evidence is 0.02 to 0.04 behind at 8 rows and 0.01 to 0.02 at 32. The processor time of one training (about 1060 s) is paid back after about 3700 problems; failed and development trainings are not in that.
- **What limits it:** from 32 rows on the evidence is used worse than by forests and mixtures (new mechanisms 0.057 behind). Four times the training closed 0.002 to 0.008 of that (V37); more depth of thought did nothing (V32). Open: more parameters, which this machine cannot train adequately.

## V46. Three development results that settle open questions (2026-12-28 08:57 UTC, development)

- **What crosses between domains, predictor and policy separately** (`crossing.transplants.*`, 7 seeds, 16 tables, 32 / 64 / 128 rows, gain in log loss, 95% over seeds). *Ranking* learned in other domains instead of an untrained one: 0.023 [0.004, 0.042] / 0.018 [0.001, 0.036] / 0.014 [0.003, 0.024]; learned at home 0.141 [0.034, 0.248] at 32 rows. *Stopping* learned in other domains instead of an untrained one: 0.132 [0.092, 0.171] / 0.008 [-0.009, 0.024] / **-0.022 [-0.033, -0.011]**; learned at home 0.322 / 0.177 / 0.062. **What crosses is mostly when to stop, and it is wrong once there are many rows; hardly any knowledge about what to choose crosses.** That fits V28 (60% of the transfer also came with false lessons).
- **Recurrence against no recurrence, long training** (`depth.*.long`, one seed each, 16000 steps). The flat core follows chains of 1 to 4 links (100, 100, 100, 100, 18%), the gated core with 8 passes 1 to 7. Per step the recurrent core costs about five times as much (1924 against 395 s of processor time). **At equal computation** (gated 4000 steps, about 470 s; flat 16000 steps, 395 s) it is 5, 5, 0 links in three seeds against 4 in one: no established advantage. At equal steps it reaches further in the seeds that train. Both curves fall in stairs, one link after another, and the flat one had just taken a stair: longer training may move it as well.
- **The rebuilt judge of candidate computations** (`building.second.*`, seed 0, against the two-step search that had beaten its predecessor, V15). Mean log loss relative to the start, new pairs with 16 / 32 / 64 rows: judge -0.90 / -2.09 / -2.98, two-step search -0.49 / -1.64 / -2.93, privileged choice from the same 32 candidates -2.12 / -2.66 / -3.07; deeper: -0.09 / -0.95 / -1.22 against +0.24 / -0.59 / -1.16 (privileged -0.93 / -1.63 / -1.65). Trained with exchanged gains it is worthless (-0.04 / -0.13 / -1.00). **Without the rows, from summary numbers alone, it is as good** (-0.89 / -2.02 / -3.05; 0.05 / -0.95 / -1.16): it has learned a better criterion, not to read behaviour. One seed; the six registered seeds (PREREG_BUILDER.md, amendment 1) have not been started: the owner's priorities of 09:09 UTC put the evidence fork (AR31-01) first.

## V47. Discovered or inherited? In a world where the first guess is wrong, the invariances found are mostly the ones that were put in (development, 2026-12-28 08:20 to 09:40 UTC, seed 0). Corrects V44

- **What V44 left open:** the shifts found in the flat world could come from Claude's guess, which does not change under shifts and from which every old domain is learned.
- **Test:** the turned world, where everything depends on angle and logarithm of distance, so that the guess and the person's list are both wrong. Angle between the moves found and the true ones (90 = nothing in common): four kinds of old domain, petals left out, violation criterion: **77 degrees from the truth, 26 from the shifts.** The inherited assumption wins. Parts made from these moves are worse than the whole old expectations (1 / 2 / 4 / 8 tasks: -0.58 / -0.62 / -0.65 / -0.78 against -0.77 / -0.79 / -0.82 for the later three); parts of the true moves reach -0.77 / -0.93 / -0.98 / -1.02. So V44 may NOT be read as discovery of a symmetry from experience: in the flat world the guess already held it.
- **Which domains carry the inheritance** (whole second moments of each kind, no estimate from tasks): "smooth" domains alone give moves 6 degrees from the shifts, 86 from the truth. They look the same in every world and say nothing about its geometry. Petals alone 18 from the truth, spirals 44, arms 77; spirals and petals 20; all kinds with "smooth" 49.
- **Without the uninformative kind, the truth can be found** (spirals, petals and arms as learned from 64 tasks each): 17 degrees from the truth starting from Claude's guess, 38 starting from a guess without any geometry. Settings of the second case were not varied, so nothing follows yet about the better starting point.
- **Proposal, not judgement, is the binding limit:** old tasks as judges prefer the true moves clearly (-0.723 against -0.688 for shifts, -0.683 against -0.614), but the search does not arrive there (petals 77, spirals 86, arms 15 degrees away). A search with 40 random starts and covariance adaptation is written (`moves.search`), not yet measured on whole lives.
- **Second pass with own parts** (flat world, old domains learned again with the parts just found): no consistent gain (plaids after one task -2.47 / -2.45 / -2.60 in generations 1 / 2 / 3, stripes -1.63 / -1.64 / -1.47), though the moves become more exact (5.0, 2.0, 1.6 degrees). Better parts did not make a better learner of parts here.
- **Consequence:** H24 as a claim of discovery is INCONCLUSIVE. A future test needs a wrong inherited invariance as standard condition, uninformative domains among the informative ones, and a proposal that does not start from the inherited moves.

## V48. AR31-01, first evidence fork: the trained writer learns from new rows, but far less than a conventional learner; what is missing is what its children can express (development, 2026-12-28 10:07 UTC, campaign `fork-dev`, 4 trained writers, 192 new problems, 29 sources)

One persistent state after eight rows, continued with 24 new rows, with replayed ones, with computation alone; everything through the owner's `v3/fork.py` and `v3/score.py`; coordinates of rows 1 to 8 in every arm. Mean log loss, positive differences are gains, 95% intervals over sources and writers. Full table: `swm/results/swm3/v3cpu/RESULT_fork-dev.json`.

| | tables | mechanisms | unseen mechanisms |
|---|---|---|---|
| progress of the state from 8 to 32 rows (exact beliefs) | +0.058 [0.039, 0.077] | +0.093 [0.047, 0.171] | +0.088 [0.059, 0.126] |
| progress of the conventional mixture | +0.155 | +0.149 | +0.178 |
| **extra progress of the writer** | **-0.097** [-0.152, -0.051] | **-0.057** [-0.093, -0.022] | **-0.090** [-0.143, -0.038] |
| lead at 8 rows | +0.078 [0.033, 0.133] | 0.000 | -0.009 |
| lead at 32 rows | -0.020 [-0.041, 0.003] | -0.057 [-0.094, -0.022] | -0.099 [-0.153, -0.048] |
| new rows over replay (= over computation alone) | +0.067 | +0.096 | +0.092 |
| carried state over a fresh start from 32 rows | +0.003 [-0.019, 0.023] | -0.035 [-0.081, 0.000] | -0.038 [-0.069, -0.009] |

- **Positive learning with declining relative performance**, in all three kinds. That is the finding, not the gain over replay.
- **Which part of the state is stale?** Beliefs revised exactly by every forecast instead of kept as written: +0.003 / +0.020 / +0.005, no interval above zero. Fresh moments instead of carried ones: +0.002 / +0.006 / +0.006 (carrying them does harm, but little). One child rewritten from all rows: +0.006 / +0.028 / +0.024, on mechanisms above zero. So the cost of carrying lies in the children themselves, which were formed after eight rows and stay near where they were.
- **Not coordinates:** refitted mean and scale give +0.009 / +0.011 / 0.000 to a fresh start and nothing to the conventional learner. **Not more computation:** four times as many updates after a fresh start lose 0.05 to 0.07; compute-only loses 0.003 to 0.009.
- **Privileged selection (diagnosis with the judging answers):** the best mixture of the freshly written children at 32 rows against the conventional learner: +0.005 [-0.010, 0.020], +0.012 [-0.018, 0.041], **-0.030 [-0.053, -0.008]**. Even perfect choice among them would not give a lead. By the decision table of the contract: representation, not routing, not beliefs.
- **"Locked structure" equals the unlocked arm by construction:** this learner has no operation that changes the structure of a child (one hidden layer of 48 units). Nothing here may be cited as evidence about structural revision, except the variant with a rewritten child.
- **Decision:** no further work on beliefs, moments or schedules of this writer. The next learner represents hypotheses differently (`relations.py`: competing similarities of rows, each revised by its own leave-one-out failures) and is trained on nested acquisition from 8 to 64 rows.

## V49. The writer lacks a sense of axes: turn the inputs and the forest's lead over it is gone (development, 2026-12-28 10:32 UTC, campaign `axes-dev`, review R000032/F78, 192 new problems, 29 sources, 4 writers)

- **Design of the review, screen written before the first number:** the same forks after bringing the rows into the coordinates of rows 1 to 8, then a random rotation of the inputs with at least six different values, or a permutation of them as placebo, or nothing; the same rows, labels and judging rows for every learner.
- **Result over all kinds at 32 rows:** rotation takes **0.028 [0.015, 0.041]** from the lead of the forest over the freshly started writer (0.030 [0.018, 0.043] over the carried one); permutation -0.001 [-0.004, 0.003]. Unseen mechanisms: forest 0.965, writer 1.028; rotated 1.025 and 1.028. Mechanisms: 1.078 / 1.094, rotated 1.128 / 1.094. Tables: little to take (0.006 [-0.003, 0.015]; 17 of 64 problems have fewer than two inputs to turn).
- **Who feels it:** forest (+0.051, +0.058 on mechanisms) and the mixture that contains it (+0.042, +0.047). Not the writer, not the tuned network, not the process with one common scale, not logistic regression: all of them treat every direction alike.
- **Decision by the screen:** coordinate-sensitive structure comes first. A weaker forest alone earns no gain; the learner has to become better in the original view. The second branch (fresh start over carried state) is +0.017 [0.000, 0.035] here and comes after it.
- **What it says about earlier work:** V45's writer was compared with networks and looked strong; its children share the networks' blindness. The children's family was never questioned because all of them were networks.

**Privileged replacement in the new learner (`relations.py`, 600 training steps, 192 practice problems a kind, practice sources, loss at 32 rows).** Which part is missing: the form (which inputs matter, at what scale, in which combination) or the rows?

| form found from ... rows, solved with 32 | mechanisms | tables |
|---|---|---|
| 8 (form locked) | 1.042 | 0.940 |
| 32 (the learner) | 0.945 | 0.885 |
| 64 (privileged) | 0.899 | 0.863 |
| 128 (privileged) | 0.877 | 0.859 |
| 128, and solved with 128 | 0.688 | 0.797 |

Revising the form is worth 0.10 and 0.055. Knowing the form beforehand would be worth another 0.07 and 0.03: that is what a memory of forms from earlier problems could give, and the target of the next experiment on abstractions (part 6).


## V50. A record per input carries over from problem to problem; keeping the forms of hypotheses does not carry much (development, 2026-12-28 11:07 UTC, one learner `try.rel.0.003` with 600 training steps, 64 lives of 10 problems with 32 rows each)

Every problem of a life has a new function, new rows and new class names; shared are only the few inputs that matter, their dependences and the kind of function. Gain in log loss over the same learner without memory after 8 / 16 / 32 rows (kinds of functions never used in training; standard error 0.002 to 0.012):

| | after 1 problem | after 2 to 4 | after 5 to 9 |
|---|---|---|---|
| forms of the hypotheses kept (`Boundary`) | .018 / .031 / .038 | .021 / .026 / .036 | .020 / .025 / .025 |
| **record of every input over problems (`Ledger`)** | .054 / .073 / .066 | .067 / .083 / .086 | **.079 / .110 / .099** |
| the record of another life | .001 / .006 / .015 | -.001 / -.002 / .022 | -.002 / .004 / .014 |
| the own record with the inputs exchanged | -.010 / -.015 / .021 | -.016 / -.009 / .015 | -.007 / -.004 / .013 |
| every raw row kept, forms refitted on all of them by descent (known kinds) | -.035 / .004 / -.006 | .011 / .026 / .027 | .051 / .072 / .052 |

- **Why the first version failed:** it handed on the form of each hypothesis. What one hypothesis found was lost to the others, and the gain stopped after three problems. Two explanations were open: the forms of one problem say too little, or they are not added up. The second holds: with a record that adds up evidence about an input, whichever hypothesis found it, the gain keeps growing and reaches what a learner gains that is told the relevant inputs (.066 / .101 / .109, measured earlier on other lives, so a comparison of size only).
- **Two to three hypotheses more do not explain it:** the exchanged and the misleading record cost and add the same number.
- **Real tables never used in training** (64 lives of 8 problems, 16 tables, record trained in made-up worlds only): the same column asked for every time +.024 / +.024 / +.006 (standard error .011 / .014 / .009), another column every time -.003 / -.004 / **-.012** (.002 / .003 / .004). So there is **negative transfer** where the earlier questions say nothing about the next one. Consequences: training with real training tables among the lives, and a track record that takes a memory's voice when it forecast badly before (`origins.py`).

## V51. Coordinates of its own: found from experience, but one estimate per problem finds them slowly; what finds them is reconsidering the old rows together (development, 2026-12-28 12:12 UTC, one learner, lives in worlds whose inputs are rotated)

In a rotated world no single input matters, only two to four directions. The learner without memory loses about .17 there at 32 rows, and the record of inputs is of no use (.017 / .005 / -.017). *Existence:* told the true directions it gains .06 / .13 / .20. *Discoverability*, share of the true directions among the leading ones found (chance .22), kinds of functions never used in training:

| after ... problems | 3 | 6 | 12 | 24 |
|---|---|---|---|---|
| sum over problems of how the believed forecasts change with the inputs | .37 to .39 | .43 to .45 | .54 | .60 |
| the same, old problems reconsidered six times in the new coordinates | .43 | .50 | .60 | |
| sliced inverse regression, summed over problems (classical) | .33 | .39 | .47 | .51 |
| **one linear map of the inputs, fitted at rest on the leave-one-out forecasts of all earlier problems, 20 steps** | .44 | .55 | **.68** | **.79** |
| the same map with 60 steps | .42 | .52 | .65 | .76 |
| one map carried on from rest to rest, 6 steps each | .38 | .44 | .57 | .74 |

- **How the evidence is weighted hardly matters** (by gain, by its square, by time: within .02). What matters is that the problems are explained *together*.
- **Carrying the map loses against starting it again** from the given axes at every rest: it keeps the noise of its first problems. What is worth keeping are the rows, not the half-finished abstraction. Dropping the moments of the optimiser helps a little (.60 against .57). The same finding as V48, one level higher.
- **Too long at rest harms** (steps 60 against 20): the map begins to explain noise. The number of steps was chosen on these lives, so it is a development choice.
- **Benefit in the next problem after 12 problems** (loss at 8 / 16 / 32 rows): none 1.216 / 1.199 / 1.156, summed changes 1.183 / 1.145 / 1.104, map 1.159 to 1.162 / 1.093 to 1.107 / 1.024 to 1.050, told 1.166 / 1.076 / .956.
- **Two memories compete** (`origins.py`): in straight worlds the record of inputs is better (.073 / .104 / .085 against .023 / .003 / -.025), in rotated ones the directions (.052 / .080 / .101 against .017 / .005 / -.017). Eight rows cannot tell which applies; with a track record over problems the learner finds out (share of the record of inputs .96 in straight worlds, .56 in rotated ones, after six problems and before any training of these numbers).
- **Given by people:** that a direction is a linear combination of inputs and that good directions make good leave-one-out forecasts. Not given: that anything is rotated, how many directions there are, or which kind of world it is. This is the discovery of a shared linear representation, not of an arbitrary one.
- **Next:** four trained seeds, campaign `lives-dev` (plan before the first number), then fresh lives; rivals: conventional learners with a memory of their own, classical directions, the record of another life.

## V52. Quantities of its own: small programs, written at rest and judged by all earlier problems of an origin, are the largest gain from experience so far (development, 2026-12-28 12:20 to 13:05 UTC, one learner `rel.learned.2`)

- **Existence** (200 origins whose problems depend on two hidden quantities, each computed from two or three inputs; privileged): loss at 32 rows with all inputs .925, with only the relevant inputs .857, with the true quantities .648 (one operation); .953 / .925 / .618 (two operations). Knowing which inputs matter is little; knowing what is computed from them is a lot.
- **Mechanism** (`programs.py`): at rest every program of one operation over the inputs, and every one that adds an operation to the ten best, gets evidence: how well it alone forecasts every row from the others, summed over ALL problems of the origin (exact, about .25 s of one core a rest). A set of at most four quantities is then built as long as the learner's own leave-one-out score over all problems rises by more than the price of the program, -log of its prior probability. The next problem is seen in these quantities by a population that competes with the others.
- **Result** (32 origins of 12 problems, kinds of functions never used in training, every input in units and with a zero of its own; gain at 8 / 16 / 32 rows over no memory; standard error .01 to .03):

| | after 1 problem | after 2 to 5 | after 6 to 11 | written exactly after 11 |
|---|---|---|---|---|
| one operation | .02 / .02 / -.03 | .11 / .15 / .13 | **.13 / .21 / .21** | 58% of the quantities |
| two operations | .01 / .05 / -.02 | .06 / .10 / .10 | **.12 / .17 / .18** | 30% |
| one operation the learner has no word for | -.03 / .00 / -.03 | .05 / .08 / .06 | .06 / .10 / .11 | none, by construction |

- **It is not one-shot.** After a single problem of 32 rows the evidence rarely pays the price of the right program, and what is kept then does no good (at 32 rows harm). In competition with a fresh start this has to be absorbed by the shares.
- **Cheaper with experience of OTHER origins, a little:** where a part of the world is made of two operations only, the prior probabilities learned from origins lived through before (`Taste`) bring .016 / .021 / .014 / .011 at 32 rows after 1 / 2 / 3 / 4 to 7 problems of a new origin (origins 5 to 10, 12 parts of the world, standard error .003 to .005); the taste of another part of the world costs .003 / .016 / .013 / .005. The exact programs are found 3 to 5 points more often.
- **Limits, plainly:** the operations are given by people and are the very ones the worlds of the first two rows are made of. The third row is the honest one for an unfamiliar world: half the gain, by approximation. A conventional rival with the same operations, the same memory of all problems and forest importance as judge is part of the campaign; whether the learner's own evidence is needed is therefore open.
- **Next:** all memories together under one track record (`origins.py`), four seeds, campaign `lives-dev`.

## V53. An operation nobody gave the learner: a hundred free weights need twelve origins, a point of a learned space needs one (development, 2026-12-28 13:30 to 15:10 UTC, learner `rel.learned.2`)

**Binding limitation (V52, third row):** where an origin is made with an operation the learner has no word for, its programs gain half. *Existence:* the true operation explains 34 to 68 nats an origin of eight problems on its two pairs of inputs, the best given one 3 to 37; the right pairs are among the six candidates in 69 to 91% of the cases.

**First mechanism, rejected:** an operation as a small function with about a hundred free weights (`invent.Operation`), fitted by gradient to the pooled leave-one-out evidence of several origins, the pair of inputs in each origin unknown. Training and new origins agree, single starts stick (length: 20 to 50 of 53 nats), the best of six is good, but only with twelve origins of eight problems; with one or two it is worth nothing (-7 to 21). In a sequence of origins (`inv2`) words were first kept after ten origins and hardly used. *Limit: data.*

**Second mechanism:** a *learned space of operations* (`space.py`): coordinates for functions of two inputs, trained in two minutes on random sums of ridges; to invent is to find a point with ten coordinates and a prior.

| nats explained on the true pairs of four origins never seen | 1 origin | 2 | 4 | 8 |
|---|---|---|---|---|
| length (true operation 52.8, best given 19.9): learned space | 47, 18, 39 | 49, 47, 49 | 48, 47, 49 | 47 |
| free weights | -7, 0 | -2, 21 | 22, 42 | 40 |
| wave (34.1; 3.2), over the best given one on any pair: learned space | 25, 7, 18 | 21, 29, 21 | 27, 27, 27 | 30 |
| free weights | 13, 21 | 1, 12 | 27, 23 | 24 |

From ONE origin the invented operation explains 24 (length) and 15 to 18 (wave) nats more than the best given one on origins never seen, 15 of 16 draws above zero.

**What is lost on the way to the loss** (controlled replacement, eight origins of each operation, four further problems, 32 rows):

| | given | invented | the operation told | told, and the pairs | invented operation on the true pairs |
|---|---|---|---|---|---|
| length | .811 | .770 | .701 | .632 | .728 |
| wave | .987 | .980 | .751 | .729 | .961 |
| angle | .828 | .845 | .771 | .749 | .931 |
| nearer (jumps) | 1.228 | 1.213 | .885 | .811 | 1.284 |

So the *quality of the operation* binds, not the choice of the pairs. One cause was the objective: only the best single pair counted, so an operation could fit one quantity of the origin and miss the other. Judging both together gives .97 agreement with the true function from three origins of length instead of .72. For wave, sin(2a+b), the learner finds another representation, the direction 2a+b: valid, but harder to learn from in 32 rows. The space itself cannot say "nearer" (64% unexplained).

**An error of mine on the way:** a word was compared with what had been fitted to the same origin, so none was ever kept. Now it has to beat what was known before (test `test_what_was_fitted_to_an_origin_is_not_counted_as_known_there`).

**In a sequence** (two worlds, four cultures each, seven origins, one learner): an own operation inside an origin is worth .03 at 32 rows, words carried over a little more from the third origin on; words of another culture nothing. Registered as `cultures-dev` (32 cultures, plan committed before computing).

**The conventional rival of V52** (16 origins a row, after 5 and 11 problems, 32 rows): one operation: learner on its programs .905, forest-chosen programs .981, *a conventional learner on the learner's own programs .895*; two operations .964, **.923**, .998; unknown .948, .974 (all together .959), .961; straight .818, .912 (.904), .876. So with one operation the library makes the difference and not the sequential learner that reads it, and with two operations the forest's choice was better here. `lives-dev` decides.

## V54. relate-dev read: revising similarities by their own failures is the gain on mechanisms; the trained rule adds little at 32 rows (registered development, 48 jobs, four trainings a rule, read 2026-12-28 16:01 UTC, corrected 16:33 UTC)

**Corrected after the independent results verifier** (recomputed from the raw rows; no fault of integrity, all 45 losses reproduced; the first wording is in commit b88ec2eb6). What it changed is marked (v).

192 problems of 29 sources, plan `plans/relate-dev.json` committed before computing. A first start had stopped at its fifth job (ordinary descent asked for more rounds than it has step sizes); its four records were set aside unread and computed again with one code.

| Private loss | tables 8 / 32 / 128 | mechanisms 8 / 32 / 128 | new mechanisms 8 / 32 / 128 |
|---|---|---|---|
| learned revision | 1.081 / .985 / .867 | 1.078 / .900 / .658 | 1.132 / .927 / .669 |
| ordinary descent, same trainings | 1.082 / .996 / .878 | 1.083 / .902 / .664 | 1.131 / .934 / .672 |
| no revision (32 fixed similarities, reweighted) | 1.092 / 1.003 / .893 | 1.085 / .950 / .780 | 1.142 / .989 / .781 |
| revision that never hears of failures after row 8 | 1.081 / .985 / .893 | 1.073 / .922 / .744 | 1.131 / .972 / .788 |
| conventional learner: a fixed weighted mixture of forests, boosting, logistic, neighbours, Gaussian processes and networks, weights fitted on 256 practice problems (v: not chosen by cross-validation) | 1.172 / 1.014 / .900 | 1.091 / .949 / .722 | 1.144 / .964 / .721 |

Losses weigh problems alike, the contrasts below weigh sources alike, order tables / mechanisms / new mechanisms. Brackets: Student's t with sources and trainings as crossed random effects (v: with 6 or 7 sources the registered bootstrap is too narrow; its intervals are in `RESULT_relate-dev.json`).

**The question of AR31-01, does the learner gain more from 24 further rows than a conventional one?** Lead at 32 rows .034 [.003, .065] / .056 [.012, .100] / .035 [.001, .069]; the lower bounds hang on single sources. Extra progress from 8 to 32: -.060 [-.125, .006] / +.041 [.001, .081] / +.023 [-.010, .056]. **On tables: positive learning (.096 [.059, .133]) but declining relative performance by the registered baseline.** (v) That decline comes from overconfident forecasts of the mixture at 8 rows (1.172, worse than uniform guessing on half of the tables): against the fixed network the lead grows by .036 [-.003, .075].

**A stronger conventional rival was missing** (v): a Gaussian process with one scale for every input fitted to the problem, the natural opponent of revisable similarities. On tables, half and half with the mixture, it reaches 1.006 / .879 at 32 / 128 rows (mixture alone 1.014 / .900, learner .985 / .867), so a third of the lead at 32 rows and more than half of the lead at 128 were due to its absence. On all three kinds, sources alike, t intervals (development, computed 17:05 UTC): lead over the stronger rival at 8 rows .139 / .029 / .022, at 32 rows **.027 [.006, .048] / .045 [.005, .084] / .018 [-.021, .057]**, at 128 rows .010 [-.009, .029] / .030 [-.015, .074] / .008 [-.014, .030]. **So against the strongest conventional rival the lead does not grow with evidence (-.112 / +.016 / -.004 from 8 to 32 rows) and is not shown any more at 128 rows. The answer to AR31-01 is therefore: the learner now keeps up on single problems, it does not learn faster from further rows.** The rival is part of `relate-confirm`.

**What carries the lead on mechanisms: revision by own failures.** Fixed similarities, 32 of them, only reweighted, have no lead over the mixture (.015 / -.003 / -.023, none above zero). Descent over no revision .008 [-.009, .024] / .056 [.006, .106] / .052 [-.003, .106]. On tables revision is not shown to matter. Not separated (v): the family of similarities, exact solving, practice of the start, 6 against 32 hypotheses. "Own" is weak: the *mean* failure of all hypotheses costs only -.000 / .005 / .005.

**Late feedback (R000034/F80), by its rule: INCONCLUSIVE.** Learned over descent at 32 rows .011 [-.004, .026] / .003 [-.009, .014] / .006 [-.010, .022]: the .01 asked for is neither shown nor excluded (v). Messages after row 8 matter: a donor's cost .035 / .094 / .115, all above zero; none at all .038 / .109 / .105 (partly the shock of zeros it never saw). The fair measure is the rival trained without them: .002 [-.014, .019] / .028 [-.002, .058] / .043 [.004, .083].

**The trained rule against ordinary descent** (v; my first sentence "never more than .011" was wrong). On practice problems it is about .01 better in all four trainings and the gap was still growing (.003 in the first, .009 in the last 400 steps). On held-out sources with a carried state nothing is shown. With ten rounds from a fresh start on 32 rows it is ahead by .006 / **.038 [.004, .072]** / .033 [-.003, .069], from a fresh start on 128 rows by -.005 / **.047 [.007, .088]** / .026 [-.015, .067]. So what was learned is to get further in the same number of rounds, not to get more out of the rows when the state is carried. **Decision:** no further work on the rule, because its effect is small where the state is carried, not because it is absent; the learner keeps it (both rules cost the same).

**Predictions of the plan:** "representation was the limit" fails on tables by its own rule (extra progress below -.01), holds by means elsewhere; "trained revision matters" fails against descent, and holds for its second half (failure signal silenced .039 / .103 / .099, exchanged between hypotheses .006 / .023 / .022).

**What is still missing on a single problem.** Taking away the revision of beliefs costs .003 to .006, so the present revision of beliefs adds little. The best mixture of the learner's own hypotheses, fitted to the judging rows and therefore up to about .02 too good (v), would gain .037 / .039 / .048 at 32 rows. This agrees with what the GPU worker finds with graphs: choosing among what is there needs evidence that one small problem does not have. The next unit of evidence is the origin (V50 to V53).

## V55. Inventing an operation: when the evidence knows it and the search does not find it (development; diagnosis 2026-12-28 16:10 to 17:18 UTC, plan written 17:19 UTC before the mechanism existed)

**Diagnosis by replacement** (operation sin(2a+b), "wave"; origins of eight problems with 32 rows):

| Replaced | Result |
|---|---|
| more search in the old space, one origin | loss .962 -> .968: nothing. Length: .724 -> .723 (told .701), so there invention already takes 79% of what can be had |
| the best point the old space can express | 43% unexplained, loss .924 (told .751): the space could not say it. A decoder that also sees sines of the inputs: 11% unexplained near the middle of the prior (`space.waves12`) |
| the richer space, one origin | found less well than in the old one (18 against 30 of 68 nats on new origins): the old trade between what can be said and what can be found |
| more origins (6, 12) | 41 to 51 of 68 nats in both spaces: more evidence does not help |
| **start from the truth** | log posterior **189 against 79** nats with three origins, **643 against 367** with twelve |
| 16 times as many tries, 8 times as many starts | one origin 96 and 35 against 37 and 31; three origins 101 and 127 against 79 and 127 (truth 189) |

**So for operations that turn more than once the search binds: the evidence knows the answer and nobody asks it the right question.**

**Before the next cycle.** (1) *Limitation:* random starts miss the narrow basin of the right operation. (2) *Explanations:* (S) what failed says where to look, and that can be learned; (B) it does not, only more starts help. (3) *Mechanism:* a battery of 64 fixed probe operations is judged on the origin's problems; a network trained on simulated origins reads the 64 scores, which add up over problems, and names eight operations; they are judged like every other proposal and improved by gradient. Trained only on random functions and random laws, never on an operation of the worlds. (4) *Cheapest falsifier:* at equal seconds random starts reach the same posterior. (5) *Controls:* the same network fed with scores of dealt labels, and its mean answer without any scores (a learned prior). (6) *Decision:* kept if with one origin and equal seconds its log posterior beats random starts on the mean of the four development operations with a lower bound above zero over origins, and beats both controls; then its effect on the loss is measured. If the controls do as well, it is a better prior and is called that. If nothing is gained, the proposer is dropped and origins are given more seconds instead.

## V56. cultures-dev: an operation invented in earlier origins makes the next one cheaper (registered development, 8 worlds x 4 cultures x 8 origins; read 18:28 UTC 2026-12-28 by rules committed at 17:16 UTC, before any score was seen)

All four predictions of the plan hold, also with the stricter interval (worlds within trainings) and with the fair control. 32 rows, problems 5 to 9 of origins 5 to 8, loss saved:

| Contrast | Mean and 95% interval |
|---|---|
| an operation invented within the origin over the given operations (all origins) | +.021 [.007, .035] |
| **words carried from earlier origins over inventing anew** | **+.035 [.019, .050]**; after only three problems +.033 [.018, .048] |
| the same in origins 2 and 3 | +.004; growth +.031 [.014, .048] |
| own words over words of another culture, where both have one (78 of 128 origins) | +.049 [.023, .074] |
| words of another culture over inventing anew | +.001 [-.001, .002] |
| all cultures' words in one bag against the own ones | -.001 [-.005, .004] |
| **told the true operation over the carried words** | **+.111 [.088, .134]** |

**What the mean hides** (corrected 19:37 UTC after an independent recomputation from the raw rows; all numbers of the table were reproduced). Carried over within, problems 5 to 9: length +.088 [.041, .136], wave +.040 [.014, .066], angle +.012 [-.028, .053], nearer -.002 [-.007, .004]. Length recovers about 90% of what being told is worth, wave about 20%; for nearer nothing was gained, for angle it is open. Inventing within an origin helps with length only (+.074 against +.004 for the other three together). 94% of the cultures keep some word at the end: kept is not the same as right. The fair control rests mostly on length and angle (62 of the 78 origins; without length +.021 [-.009, .050]). The "growth" is having a word against having none (none exists in origin 2); from origin 4 to 8 there is no further growth (+.002 +- .010). The intervals take these four operations as given; for operations drawn at random four are too few to say anything (+.035 +- .063).

**What it does not show.** The worlds were built from quantities made by one operation, and the learner's space was trained on simulated functions of two inputs: the *form* "one operation on two inputs, shared by origins" was given by me, only its content is discovered. The four operations were known to me when the mechanism was built. There is no conventional learner with a memory over origins in this campaign. Next: fresh operations that nobody has tried (`FRESH_OPERATIONS.json`), confirmation seeds, and the learned proposer of V55 as an arm of its own if it earns it.

## V57. lives-dev: memory helps, and no advantage over a conventional memory is shown (registered development, 8 kinds of life, 4 trainings; read 19:25 UTC 2026-12-28 by the rules fixed at 17:16 UTC)

**Verdicts of the plan** (32 rows, problems 7 to 12 of a life, loss saved, strict intervals):

| Prediction | Verdict | Main numbers |
|---|---|---|
| the record of inputs carries over (straight) | SUPPORTED | over no memory +.115 [.082, .149]; over the memory of another life +.117 [.083, .151] |
| coordinates are found (turned) | SUPPORTED | over the memory of inputs +.062 [.031, .093], growing; over a conventional method for directions (SIR) +.036 [.012, .061] |
| quantities are found (one, two operations, unknown) | INCONCLUSIVE as a whole | programs over inputs +.158 [.096, .219], +.106 [.058, .153], +.045 [.011, .079], growing; the only open part: the whole memory may be up to .023 behind its own programs with two operations |
| operations are invented | INCONCLUSIVE as a whole | where the operation is unknown +.030 [.005, .055]; where it is known, inventing costs -.003 [-.014, .008] and -.012 [-.025, .002]: not shown to be harmless |
| trust is learned | INCONCLUSIVE as a whole | keeping a record of trust +.009 [.004, .014]; where nothing carries over: +.013 [-.008, .034]. **But when the origin changes, memory does harm: first problem of the new origin -.035 [-.063, -.010]** (kind "return"; from the next problems on +.005 [-.017, .024], back in the old origin at once +.075 [.031, .127]) |
| "it is only more hypotheses" | UNSUPPORTED | memory beats shuffled and misleading memory in the five synthetic kinds with structure, by .05 to .21. On real tables ("same") this is not shown at 32 rows (over no memory +.045 [-.011, .101], three quarters of it from 2 of 16 tables); at 8 rows +.057 [.026, .097] |

**The question behind it, asked after reading (descriptive, not registered): is the gain by memory larger than what a conventional learner gains by a memory of its own?** For every kind the best of four conventional memories (relevances, directions, programs, all), chosen on these very lives, problems 8 and 12:

| Kind | lead without any memory | gain by memory: mine | theirs | mine minus theirs |
|---|---|---|---|---|
| straight | +.080 [.036, .123] | +.122 | +.111 | +.012 [-.054, .077] |
| turned | +.040 [.012, .068] | +.078 | +.037 | +.041 [-.010, .092] |
| one operation | +.037 [.012, .061] | +.171 | +.162 | +.009 [-.050, .069] |
| two operations | +.059 [.032, .087] | +.110 | +.150 | **-.040** [-.106, .026] |
| unknown operation | +.038 [.018, .059] | +.093 | +.069 | +.024 [-.009, .058] |
| return | +.088 [.048, .128] | +.043 | +.004 | +.040 [-.000, .080] |
| same | +.015 [-.021, .052] | +.045 | +.019 | +.027 [-.026, .079] |
| nothing carries over | +.030 [-.013, .074] | +.011 | -.013 | +.023 [-.003, .050] |

**In no kind is an advantage shown** (return just misses it). That is absence of evidence, not equality: the intervals reach +.06 to +.10, and choosing the best of four rivals on these very lives favours the rivals. What is established: learning from experience is real, and the lead over conventional learners is to a good part there before any memory exists. A relative advantage in learning from experience is NOT shown. Given the quantities my programs found, a conventional learner is as good as mine with one and two operations (-.002 [-.023, .020]; +.009 [-.022, .039]), not in turned lives (mine +.099 [.047, .151]).

**What an independent recomputation added** (all registered numbers reproduced; corrected 19:37 UTC): "the record of inputs carries over" was tested with the whole memory; the inputs alone give +.067 [.008, .125], and programs alone +.102. "Operations are invented" (+.030) rests on domains made with length: 14 of 24 contain it and six of them carry the effect, the ten without it give -.001 +- .007. "Memory over fixed" and its growth are the same number by construction.

**Consequence.** Whether invention does something a conventional memory cannot do is open: in the unknown kind the conventional memory gains +.069 against my +.093, difference not above zero. What stands between the two is the quality of the invented operation (next entry), and memory needs to notice a change of origin before it speaks.

## V55, result: the learned proposer reads the evidence (development, 48 origins, four operations; the rule was fixed before)

One origin, at equal seconds (6.1 against 6.4 s): log posterior **+12.5 [8.3, 17.0]** nats over random starts, on new origins +6.5 [2.5, 10.6]; positive for each of the four operations. Over the controls: +7.7 [3.7, 11.8] over the same network without evidence (a learned prior), +14.7 [8.9, 21.3] over scores of dealt answers. Even against random search with nearly twice the time +4.2 [-0.1, 8.1]. About half of the gain is a better prior, the other half reading. By the rule it is kept; what it is worth in loss is measured in the stream.

## V58. What binds in the use of an invented operation: precision (development, replacement test, four operations, 10 lives each, problems 5 to 9 at 32 rows; 19:37 UTC)

| 32 rows, loss | given operations | library with the found operation | library with the true one | found one on the true pairs | true one on the true pairs |
|---|---|---|---|---|---|
| wave | 1.299 | 1.204 | 1.006 | 1.150 | .978 |
| nearer | 1.092 | 1.079 | .960 | 1.091 | .883 |
| angle | .968 | .957 | .914 | 1.008 | .859 |
| length | 1.281 | 1.066 | 1.073 | .993 | .972 |
| mean | 1.160 | 1.077 | .988 | 1.061 | .923 |

The found operation (space.0, four origins) is what costs most: with the pairs given, the true one would save another .137; with the true operation, knowing the pairs would save another .065. For nearer and angle the found operation is of no use even on the right pairs. **The learned proposer (V55) finds more probable operations but did not lower the loss in the screen of the stream** (.977 against .970 with random starts in the old space; four streams, too few to tell, decided by the rule), so nats of the rough score are not yet a guide to loss.

## V59. A memory that expects its origin to end (development, 3 trainings x 16 lives of three kinds, fresh keys; 20:59 UTC 2026-12-28)

**Harm.** V57: at the first problem of a new origin the memory costs .035. **Cause.** Its share comes from a running record of how well it forecast. After five good problems the record outvotes 32 contrary rows; nothing in it says that origins end. **Replacement.** A share h of the first expectation is kept for the fresh learner whatever the record says (fixed share; classical, not mine).

| memory over none, loss saved | h = 0 | .1 | **.2** | .4 |
|---|---|---|---|---|
| first problem of the new origin, 8 / 32 rows | -.032 / -.025 | -.025 / -.016 | **-.019 / -.012** | -.011 / -.007 |
| rest of the new origin, 32 rows | .000 | +.008 | **+.011** | +.015 |
| back in the old origin, first problem, 8 / 32 rows | +.053 / +.059 | +.050 / +.061 | +.047 / +.062 | +.039 / +.062 |
| origin never changes, straight, 8 / 32 rows | +.064 / +.082 | +.062 / +.083 | +.060 / +.082 | +.055 / +.081 |
| origin never changes, turned, 32 rows | +.054 | +.052 | +.051 | +.048 |

h = .2 halves the harm in every training (+.012 to +.015 at 32 rows) and costs .003 to .006 at 8 rows where nothing changes. It does not remove it: what is retrieved is still the wrong origin's memory, and what is written mixes both origins. **Taken into the confirmation as an arm of its own (h = .2), chosen on these lives.** A memory that keeps several origins apart exists for operations (V58, `stream.Memory`), not yet for records of inputs.

## V60. A memory with shelves, and one that is sorted again at rest: little room (screen, ONE training, 12 lives of each kind; 22:08 UTC 2026-12-28)

**Question.** V59 leaves half of the harm: one record mixes the origins. Does keeping them apart help? `shelves.py`: every shelf is a whole memory; problems go to the shelf that forecast them best, or to a new one. Saved over no memory at 32 rows, problems 2 to 12:

| order of origins | one shelf, h .2 | shelves h .2 / .4 | sorted again at rest | written to the right shelf by the host, h .2 / .5 | and told where to look |
|---|---|---|---|---|---|
| two, mixed | .046 | .045 / .055 | .048 | .058 / .064 | .071 |
| away and back | .017 | .019 / .021 | not run | .024 / .024 | .027 |
| three, mixed | .010 | .011 / .020 | not run | .016 / .019 | .027 |
| never changes | (one shelf told) .105 | .101 / .097 | not run | .105 / .098 | .105 |

**What the evidence knows.** How well the memory of one problem forecasts another says whether they share an origin with an area of .53 to .99 (mean about .8 over eleven lives; near chance in diffuse and turned ones). Sorting at the moment of writing gets .45 to .72 of the pairs right, sorting again at rest .73 (one kind only). **But that hardly shows in the loss:** even perfect filing is worth .006 to .012 over one shelf with the same share h, and .009 to .018 with h = .5. A large part of the gap to "told" is knowing which origin comes NEXT, which nobody can know.

**Two explanations, one ruled out here.** Not "the evidence does not say who belongs together" (it often does). What remains: a record of inputs is a weak memory, one shelf plus the current rows recovers quickly. For *operations*, where the content is worth .1 and more, sorting may matter; that is `stream-dev`.

**Decision.** Line dropped after one round; the reserved share stays as the cheap repair. The numbers are a screen on one training and carry no claim. `shelves.py` stays as tested code. A share h learned from the life itself is open and small.

## V61. `relate-confirm`, read by its registration (fresh problems, four trainings, 192 problems a kind; 23:18 UTC 2026-12-28)

Losses at 8 / 32 / 128 rows, sources alike:

| | tables | mech | newmech |
|---|---|---|---|
| learned revision | 1.085 / .986 / .875 | 1.167 / .964 / .714 | 1.128 / .938 / .702 |
| descent on the same state | 1.084 / .989 / .877 | 1.167 / .972 / .724 | 1.130 / .942 / .704 |
| conventional mixture | 1.164 / 1.019 / .918 | 1.178 / 1.003 / .770 | 1.147 / .992 / .751 |
| mixture with fitted scales | 1.216 / 1.012 / .900 | 1.201 / .982 / .723 | 1.168 / .970 / .721 |

| Claim | Verdict | |
|---|---|---|
| R1 leads the stronger rival at 32 rows in all three kinds | **INCONCLUSIVE** | tables +.027 [.011, .043], newmech +.032 [.007, .057], mech +.021 [-.006, .047] |
| R2 the lead grows from 8 to 32 rows in mech | **INCONCLUSIVE** | over the mixture +.031 [-.008, .070]; over fitted scales -.013 [-.040, .015] |
| R3 on tables the lead shrinks | **SUPPORTED** | -.052 [-.077, -.026] against the mixture, the rival of the registration; **+.043 [.019, .068] against the fixed network** |
| R4 revision by own failures worth .01 | **INCONCLUSIVE** | newmech +.053 [.006, .100], mech +.041 [-.001, .083]; tables +.015 [-.003, .032] |
| R5a the trained rule adds less than .015 to a carried state | **SUPPORTED** | +.010, +.004, +.004; judged on the t bound alone as amended, newmech passes by .0008. **The original R5 (mean below .01 in all three) fails: mech .0103** |
| R5b from a fresh start it is ahead | **INCONCLUSIVE** | +.025 to +.036, all t bounds just below zero |
| R6 a donor's messages after row 8 cost | **SUPPORTED** | +.101 [.038, .165], +.107 [.049, .165], +.047 [.010, .084] |

**In plain words, as the owner asked for it: on real tables the learner learns from further rows (1.085 to .986) while its lead over the conventional mixture declines, .079 at 8 rows to .034 at 32 (.043 at 128).** The independent verifier shows where that comes from: with 8 rows the mixture is overconfident, 1.174 by its weighing against 1.130 for even odds. Against the best conventional learner *at each number of rows* (chosen after the fact) the lead is .024 / .027 / .023, change +.003 [-.015, .021]: neither growing nor shrinking. So the sentence "relative performance declines" holds for this rival and must name it.

**What stands:** a small lead at 32 rows on tables and new mechanisms even against fitted scales; its own messages help (.05 to .11); a donor's messages cost no more than no messages at all, so this does not show that wrong ones harm; the trained rule of revision is no better than plain descent on a carried state. **What does not:** that the learner extracts more from additional evidence than a conventional one. By the contract's table the third row applies (exact and simple revision matches the learned one: keep the cheap one), and the search for better use of evidence *within* one problem stays closed. Three of the four inconclusive claims have positive means and few sources (6 or 7 mechanisms); more problems would not narrow them, more mechanisms would.

**Limits (independent results verifier, own code, all 266112 rows; every verdict the same, means within .00005).** New problems, not new sources: all 16 / 7 / 6 sources and all trainings are those of `relate-dev`; on tables 37% of the judging rows were drawn in development already and 48 of 192 problems share table and target. Single sources flip parts of R1, R4 and R5a, none flips R3 or R6. At 128 rows no lead over fitted scales is established in any kind.


## V62. Packet S1: six bodies in one slot, answered by the GPU worker, judged by the rule of 22:50 UTC (development; judged 23:28 UTC 2026-12-28)

Their procedure is a fixed search for the body's place without learned parts, not the trained investigator. 16 histories x 4 recipients, answers hashed before publication (`a4eb14d2...`), arms unnamed to them. Report: `results/swm3/v3cpu/RESULT_swap-s1.json`. Intervals: operations averaged within a training, t over **four** trainings.

| Rule | Outcome | |
|---|---|---|
| Positive control: true over none at 2048 rows, at least .03 | **holds** | +.186 [.090, .282] |
| Learned over blind *and* over random at `new`: at least .01, both lower bounds above zero | **not met** | +.020 [-.008, .048]; +.007 [-.014, .027] |
| State: `new` over `reset` above zero | **not met** | learned body +.014 [-.010, .038]; no arm has a lower bound above zero |
| Sequential advantage: `new` over `restart` | **not met** | -.006 [-.083, .072]; all arms between -.020 and +.010 |
| `new` over `replay` | holds | +.189 [.133, .245]: **the labels did it** |

**What it says.** (1) The learned proposer has no shown advantage over random starts with the same purse; a second search from random starts is as good in the mean. (2) What was learned from eight rows, carried on, is worth about .01 and nothing against starting again with 32 rows: revision of a carried state is not where the gain is, here as in V49 and V61. (3) Seen after the fact, not a claim: a body found by *any* search beats a body of another operation at `new` (mean of the four, +.076 [.024, .128]), against no body +.064 [-.002, .130].
**Binding limitation:** precision of the found operation once there is evidence enough to use it: true over learned is +.007 at 8 rows, +.047 [-.011, .105] at 32 and +.106 [.048, .164] at 2048, nearly all of it in *nearer* and *wave*; *length* and *angle* are as good as true. This agrees with V58; `precision-dev` tests a remedy.
**Limits.** Four trainings; four operations; one fixed procedure of placement; development.

**A prediction of mine that failed.** For the GPU worker's round 19 I had put on record: right over wrong first graphs at least .05 in *order*. It is .013. The deficit in *order* came from labels decided by a tie breaker, not from graphs that were not found.
**The same fault looked for in my sealed sets** (share of labels that hang on the tie breaker): C1 1.3% (4.7% of its laws above 2%), T1 .5% (one of eight families 3.7%), C3 and D1 none; in my development problems only the family *tree* has heaps of equal scores. The sets stay as they are; judged tables will name the affected families.

## V63. Two floors: an invented operation does not make the next one findable (screen, one training, 12 origins, 23:29 UTC 2026-12-28)

Hidden quantities U2(U1(a, b), c), four combinations of operations, one origin of eight problems, judged on the ninth at 8 / 32 / 128 rows. Rows: `results/swm3/v3cpu/SCREEN_two_floors.json`, code `experiments/swm3/v3cpu/two_floors.py`. Origins as units.

| | 8 | 32 | 128 |
|---|---|---|---|
| no memory | 1.401 | 1.345 | 1.318 |
| given operations | 1.335 | 1.291 | 1.257 |
| invent on the inputs | 1.334 | 1.291 | 1.265 |
| found first word, invent on top | 1.314 | 1.286 | 1.260 |
| true first word, invent on top | 1.309 | 1.278 | 1.236 |
| wrong first word, invent on top | 1.332 | 1.302 | 1.277 |
| first word *and its columns* told, invent on top | 1.270 | 1.231 | 1.176 |
| both told | 1.139 | 1.004 | .834 |

**Two explanations were open.** (a) The first floor is missing: hand it over and the second is found. (b) The second invention itself has too little evidence in one origin. **Outcome: (b).** Even with the first word and its columns told, inventing the second adds +.004 [-.009, .017], +.003 [-.006, .012], +.001 [-.007, .008], while +.131, +.228 and +.342 (all lower bounds above .09) are left to gain. The true first word is worth +.029 [.006, .052] at 128 rows over inventing on the inputs, the found one +.005 [-.020, .029]: it is not precise enough.
**So compounding is NOT shown**, and with one origin of eight problems it is out of reach for this search, whatever the first floor. This is the same lack as V53 on one floor (.03 of .15 from one origin); there several origins of one operation helped (V56). **Next test, only after `precision-dev`:** the second operation from several origins with the first told (is evidence over origins enough?), then with the first one loosened.

## V64. There is room for revising a discovery (locked screen, development, 00:13 UTC 2026-12-29)

*The first version of the reader was faulty (R000047/F94): it chose the best diagnostic policy on the scored groups and crossed feedback only at four lots. Its run was stopped unread.* Repaired: pair locked on 48 practice groups, applied unchanged to 64 groups on held-out mechanisms; rows `SCREEN_revise.json`, lock `LOCK_revise.json`.

| Loss plus price | all | holds | reversed | other | no value |
|---|---|---|---|---|---|
| exact mixture over changes, buys as the first lot says (diagnostic) | .552 | .433 | .453 | .915 | .407 |
| cheap control locked: donor inside, residual gate outside, 6 lots | .673 | .462 | .884 | .881 | .467 |
| the same gate, buying as the first lot says | .668 | .413 | .914 | .938 | .407 |
| always retain, no lots | 1.084 | .401 | 2.036 | 1.490 | .407 |
| always discard, 4 lots | 1.073 | .993 | 1.083 | 1.057 | 1.158 |

Diagnostic over cheap +.121 [.108, .135], 18%; over itself hearing another recipient +.671 [.609, .732]; crossed it is far behind the cheap control. Retaining over discarding: +.553 on *holds*, -.825 on *reversed*. **All three conditions for room are met.** On a second set (sealed packet V1, 96 groups) the locked pair gives +.095 [.082, .108], 14%.
**Reading.** Nearly the whole room is in *reversed* (.43 and .38): knowing the structure and changing its use beats learning anew from 24 rows. On *other* the diagnostic is a little worse than the cheap control (-.034, -.080), since it buys fewer lots and spreads belief over renamings. One telling lot of four labels is mostly enough.
**Not shown:** that any learner of ours does this. The diagnostic is ordinary inference over changes a person listed.

## V65. `stream-dev`: reuse without labels (F88), read by its design (development, 32 streams of 16 origins, four trainings; 00:45 UTC 2026-12-29; **verified, wording narrowed in V74**)

Judged at 32 rows, problems 5 to 9, origins 9 to 16. Positive = better.

| | |
|---|---|
| stream (sorts by prediction) over within (invents anew in every origin) | **+.031 [.023, .038]** |
| stream over swap (words of the partner stream under the same names) | **+.030 [.023, .037]** |
| swap over within | +.001 [-.001, .003] |
| stream over grouped (the host sorts) | -.004 [-.007, -.002] |
| stream over pooled (fixed pooled search on the unsorted stream) | +.010 [.004, .016] |
| stream over recent (last four proposals, unjudged) | +.008 [-.003, .019] |
| told over stream | +.115 [.100, .130] |

**By the decision written before the code:** reuse without labels is **SUPPORTED** (at least .01 over within, both lower bounds above zero); sorting by prediction is enough (.004 behind the host's sorting); that *judging* is worth its price is **INCONCLUSIVE** against the simplest rule, the last four proposals. 98.9% of a word's kin share its commonest operation (chance about 50%). Of 512 proposals 231 were kept as candidates, 107 of 438 became words, 149 of 239 revisions were accepted.
**Growth with experience:** the lead over within grows from the first to the second half of a stream by +.020 [.010, .031].
**What limits it:** *length* +.050 and *wave* +.056, but *nearer* +.005 and *angle* +.005, though .22 and .09 are to be had there. The same two operations as in V56 and V62: precision of the invented function, not its assignment. A word that is right in kind and off in detail is assigned rightly (98.9%) and worth little.
**Scope:** operations from a family I chose, inputs in standard form, a taste common to the stream; no conventional memory of equal cost in this comparison (V57 found no advantage over one for records of inputs).

## V66. A discovery is best revised by keeping its function and editing what it reads and what its answers mean (development, 01:24 UTC 2026-12-29)

Seven kinds of change outside the known region, 64 groups on held-out mechanisms; plans locked on 32 practice groups that contained only the first five kinds (`LOCK_changes.json`, `SCREEN_changes.json`, code `changes.py`). Loss plus price:

| | holds | reversed | renamed | other law | thresholds shifted | *merged* | *column exchanged* |
|---|---|---|---|---|---|---|---|
| learn anew, 6 lots | .983 | 1.075 | 1.056 | 1.047 | .912 | .797 | .997 |
| donor inside, residual gate outside, 6 lots | .438 | .879 | .874 | .888 | .774 | .611 | .786 |
| all renamings, 4 lots | .423 | .431 | .432 | .899 | .750 | .597 | .781 |
| all class maps, 4 lots | .422 | .434 | .436 | .893 | .704 | .330 | .783 |
| donor's function with two columns exchanged, 6 lots | .436 | .872 | .874 | .872 | .740 | .600 | .457 |
| maps and exchanges together, 4 lots | .420 | .436 | .440 | .890 | .699 | .334 | .452 |

**F95 answered for the diagnostic.** Output maps are worth nothing on exchanged columns (+.004 [-.009, .016] over the gate); exchanges are worth **+.326 [.268, .383]** over all maps there. On the sealed packet V2 (96 groups) the same locked pair: +.328 [.284, .373] on exchanged columns, -.005 on *merged*, -.003 [-.011, .005] on *holds*. Sixteen labels choose among up to 301 listed changes almost for nothing.
**Independently found by the GPU worker** (their round 29, own code, 192 groups): the donor's function kept and exchanges weighed +.450 [.416, .484] over all maps, while *fresh weights* on the right columns bring +.049. So: **the function carries over, the wiring does not** (as in V62 and their round 26).
**Credit:** none for a learner. This is ordinary inference over a list a person wrote.
**What it means for F95's task.** Refitting every export from fresh weights destroys exactly what is worth keeping; it is a control, not the deployment.
**What is left for a mechanism that learns:** (1) changes that cannot be listed (several edits at once); (2) learning over time *which* changes happen in a world; (3) *thresholds shifted* and *other law*, where no list helps yet (.70 and .89 against .42).

## V67. Several edits at once leave no room for a learned proposer (screen by the rule of the third part, 64 groups on held-out mechanisms, 02:03 UTC 2026-12-29)

Loss without the price of lots; *told* = the donor's function at the true edited inputs and answers; the donor here is a group of six small networks, since a search asks it up to 10^5 times. `SCREEN_several.json`, `compose.py`, `several.py`.

| | told | listed (one edit) | greedy | beam 8 | beam 32 | random states, same calls | told below beam 32 |
|---|---|---|---|---|---|---|---|
| two edits, 2 / 4 / 6 lots | .733 | .801 / .722 / .712 | .795 / .707 / .698 | .783 / .684 / .660 | .782 / .673 / .653 | .782 / .682 / .660 | 6% / -9% / -12% |
| four edits, 2 / 4 / 6 lots | .695 | .858 / .789 / .807 | .852 / .758 / .773 | .846 / .744 / .729 | .844 / .736 / .718 | .846 / .744 / .731 | 18% / **6%** / 3% |

**Rule: told over beam 32 less than 10% at 4 lots on both: no room, the world is dropped**, for the GPU worker and for me. The search found a state at least as good as the truth in **100%** of the cases, with every purse; random states with the same number of calls are level with the beam (+.000 to +.014). So where something is left (four edits, 8 labels, 18%), **labels are missing, not search**; only knowing beforehand which edits are likely could help.
**A flaw of my bound, found in the table:** *told* is no upper bound. On *holds* the average over found states is better than the donor itself (.695 against .812): averaging many slightly edited versions of an overconfident function calibrates it. On *four edits* at 4 lots the truth added to the states changes nothing (+.000).
**Correction, 02:13 UTC, same day.** I had concluded here that the verdict errs on the lenient side. It is the other way round: a bound that is too weak hides room. Measured with a fair one (`several.py bound`, 40 of the same groups; the same averaging search gets 96 further labels, other questions judge; `SCREEN_several_bound.json`):

| Many labels over the search with | 2 lots | 4 lots | 6 lots |
|---|---|---|---|
| two edits | +.133 [.051, .215], 17% | -.007 [-.062, .048] | -.024 [-.073, .026] |
| four edits | +.325 [.247, .403], 37% | **+.165 [.072, .258], 23%** | +.150 [.039, .261], 22% |

**Verdict now:** no room with two edits from 16 labels on. With *four edits* there is room, and it is of kind (L): the search always finds states as good as the truth, so a learned *proposer* stays closed, for both workers; what could help is knowing beforehand which edits are likely in a world, a prior learned over earlier recipients. The change of the bound came after seeing the result and is marked as such; a campaign on it would need fresh groups.

## V68. `precision-dev`: an invented operation gets better with every origin, by searching again; loosening adds nothing; ordinary training is as good (development, four operations x four trainings, 02:03 UTC 2026-12-29; **verified, one wrong label and three sentences corrected in V74**)

Loss at 32 rows after 1 / 2 / 4 / 8 / 16 origins of the operation:

| True pairs told | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| climbed from the first guess (as in V56) | 1.139 | 1.121 | 1.108 | 1.099 | 1.076 |
| **searched again with all origins** | 1.139 | 1.111 | 1.075 | 1.041 | **1.024** |
| loosened from the 8th origin on | 1.139 | 1.111 | 1.075 | 1.047 | 1.020 |
| ordinary network on the same origins and pairs, same seconds | 1.147 | 1.082 | 1.073 | 1.033 | 1.018 |

No operation 1.309, the nearest given one 1.066, true 0.934. With graphs the learner found itself: 1.147 to 1.104 (none 1.223, true 1.090).
**Decisions as written.** (1) Growth, 16 over 1 origin: **SUPPORTED**, +.119 [.104, .134]; on found graphs +.043 [.021, .065]. (2) Revision over climbing at 16: **SUPPORTED**, +.056 [.025, .087]; found +.015 [.004, .026]. All of it is the second search: loosened over searched again +.004 [-.008, .016]. (3) Better than ordinary training at 2 and 4 origins: **INCONCLUSIVE**, -.029 [-.086, .027] and -.001 [-.087, .084], means at or below zero. So, as the design says: *a conventional network with grouped origins and known pairs does the same, and what remains of the mechanism is finding groups and pairs* (V65: groups found without labels).
**Consequences.** Searching again goes into the stream's memory; loosening is dropped. Since V53 climbing had been the limit, not the space: *nearer* 1.262 to 1.139 with experience, *angle* 1.108 to .976. The true operation is still .086 ahead with true pairs, .015 on found graphs: **with found graphs the pairs are now the larger lack** (only 59% of them had a slot for the operation).

## V69. Packet V4: an ordered edit survives a fresh readout, in both workers' programs (development, 96 sealed groups, judged by the rule fixed before; 02:14 UTC 2026-12-29)

*Roles exchanged*: A(a, b), not symmetric, reads (b, a) outside; the set of active columns stays the same. The GPU worker locked its answers (`7bb005ad...`) before I judged them. `RESULT_roles-v4.json`.

| On *roles exchanged* | mine | GPU worker's |
|---|---|---|
| refit with the edit over refit with the donor's order | **+.120 [.104, .135]** | **+.365 [.328, .401]** |
| over all class maps | +.136 [.116, .157] | +1.140 [1.018, 1.262] |
| over the edit chosen from another recipient's replies | +.058 [.041, .074] | +.185 [.138, .233] |
| over the blind choice | (not run) | +.113 [.096, .130] |
| edit restored against edited; symmetric pair turned | 0; 0 | 0; 0 |
| *holds* | -.004 [-.008, .000] | .000 |
| kept function over refit | +.122 [.099, .145] | +.356 [.320, .391] |

**Rule met:** order carries over even when every weight of the readout is new, if the *operation* in the node is known. Kept functions are worth as much again on top. With V62 and V66: what is worth keeping of a discovery is, in this order, the function, then which argument is which; a mask or wiring filled with random numbers is worth nothing.
**Credit:** four orders are listed and weighed, so none for a learner. **Open in F96:** the edit was rebuilt by a program of its own, not by the live researcher's `episode.deploy`, whose language has no node for a table over two columns.
**Harm:** on *other law* the kept function without a way out is catastrophic in both programs (1.36 and 2.66 against .97 for maps with a few-row fallback): every use of a kept function needs the alternative "none of it".

## V70. `bodies-dev`: the function in the slot matters, who proposed it does not; a longer simple search is as good as a second one (F89, F90; development, 16 jobs, 02:19 UTC 2026-12-29; **verified, wording narrowed in V74**)

One common state after eight rows, only the body in the slot is exchanged, 24 new rows; positive = better at 32 rows.

| | true pairs told | graphs the learner found |
|---|---|---|
| learned over blind proposals | +.003 [-.017, .023] | +.006 [-.005, .016] |
| learned over random starts | +.017 [-.001, .034] | +.008 [-.002, .018] |
| random, searched again over random, one long search of the same length | **-.007 [-.023, .009]** | -.003 [-.009, .004] |
| learned over the body of another operation | **+.220 [.182, .258]** | +.110 [.076, .145] |
| over an empty slot | +.276 [.243, .310] | +.121 [.088, .154] |
| true operation over learned | +.179 [.150, .208] | +.021 [.006, .036] |
| new rows over replay (learned body) | +.184 [.164, .205] | +.156 [.138, .173] |
| state of eight rows over restart with 32 | +.001 [-.001, .003] | +.002 [.000, .003] |

**Decisions as written.** Learned proposals do **not** advance: the proposer is dropped for good (packet S1 says the same with the GPU worker's placement, V62). Searching again is **UNSUPPORTED** against one long search of equal seconds: what V68 credits to searching again is *more search over all origins*, not the second round. **The simplest form stays: random starts, long search over all origins of a word.** The body matters: **SUPPORTED**. Trainings as units (F90): the same, except learned over random with true pairs +.017 [.009, .024], which does not help since *blind* is level with *learned*.
~~Third confirmation that a carried state of beliefs is worth nothing within a problem.~~ **Withdrawn, see V72:** the restart computes the same course again; +.001 to +.002 measures only the different first body.
**Binding now:** on found graphs only 56% have a slot at all (*length* .96, *wave* .71, *angle* .33, *nearer* .25). Where there is no slot, no function can help; the two operations that gained nothing in V56 and V65 are the two that find no slot.

## V71. A network that learns to revise learns the changes it practised, nothing more (second part of DESIGN_REVISE; 200 groups with held-out mechanisms, one seed; 02:28 UTC 2026-12-29)

A small attention network (seven kinds of change, five of them practised in 4000 groups; it sees inputs, the donor's forecasts and bought labels, and is told no list of changes). Loss plus price saved, positive = better:

| Kind | practised | over the locked cheap control (all class maps) | over the exact mixture (maps and exchanges) |
|---|---|---|---|
| holds | yes | +.044 [.033, .055] | +.043 [.032, .054] |
| reversed | yes | +.066 [.055, .077] | +.072 [.062, .083] |
| other law | yes | +.022 [.006, .038] | +.007 [-.012, .025] |
| thresholds shifted | yes, on nobody's list | **+.230 [.204, .255]** | +.220 [.195, .246] |
| merged | **no** | **-.150 [-.168, -.131]** | -.141 [-.160, -.123] |
| column swapped | **no** | +.009 [-.008, .026] | **-.262 [-.291, -.232]** |

**Rules as registered: all three fail.** (1) 7.6% below the cheap control on holds, reversed and other, not a tenth. (2) Merged and swapped together: -.070 and -.202. (F95) Column swapped alone: not above the cheap control. It does use the labels: +.30 over its deaf twin, and crossed replies ruin it (3.6 on *holds*: it trusts them completely).
**Which explanation:** (M), the prediction written before training. It is amortised inference: as good as or better than exact weighing for changes it has practised, also where nobody wrote the change down (*shifted*), and wrong with confidence for changes it has not. Predicted too: *column swapped* cannot be read off the donor's outputs; the donor's function has to be asked again.
**Limits:** one seed. Seeds 2 and 3 were announced and are stopped at 2500 of 4000 steps, because rules 2 and F95 fail by 7 to 17 half-widths and no seed turns that; for rule 1 (7.6% against 10%) this leaves the verdict INCONCLUSIVE over seeds. Training loss still falls by 1.5% per 1000 steps, so *practised* kinds are mildly training-limited. The purse is not learned well: 1.7 lots were bought on the side of no value.
**Decision:** no second architecture for revising. Listed changes stay with exact weighing. What a learner could add is the *list*: kinds of change that experience shows to occur, which is what the network did for *shifted*. Not pursued before the next point.
**What limits the strongest learner now** is not revising but finding (V65, V68, V70): on found graphs 44% of the problems have no slot for an invented operation. That is the next question.

## V72. Correction to V49, V62 and V70: the carried state is worth something, but only as computation already done (R000050/F97; screen `resets.py`, 192 test problems, 4 trainings, 02:38 UTC 2026-12-29)

The review is right. "Restart" in `bodies.fork` computes the same course 8, 16, 32 again. With the body the state was made with, it equals the carried state **exactly, by construction**. My sentence "a carried state of beliefs is worth nothing" does not follow from it; it only says that recomputing works. Now the state after eight rows is copied, one part is put back to its beginning, and every arm gets the same 24 rows and the same number of revisions.

| Loss added at 32 rows against carrying | tables | mechanisms | made with operations |
|---|---|---|---|
| memory h put back | +.008 [.002, .013] | +.012 [.000, .025] | +.007 [.001, .013] |
| weights of the hypotheses put back | 0 exactly | 0 exactly | 0 exactly |
| scales and shares put back | +.021 [.010, .032] | +.055 [.031, .080] | +.008 [.002, .015] |
| **whole state put back, rows kept** | **+.033 [.019, .047]** | **+.059 [.035, .083]** | **+.014 [.005, .024]** |
| whole state and the first eight rows gone | +.062 [.041, .084] | +.145 [.101, .190] | +.051 [.032, .071] |
| all 32 rows at once from the beginning, 12 revisions (number chosen on practice) | +.010 [-.005, .026] | **-.019 [-.035, -.003]** | +.005 [-.011, .022] |

(Intervals over problems; over trainings all of the *whole state* row stay above zero, the memory row does not. Gain of the 24 rows with everything carried: .126, .291, .134.)
**What it says.** Erasing the state costs 10 to 25% of what 24 rows bring, so carrying is **SUPPORTED** against erasing at equal further revisions. Against the strongest start from all rows it is not: with 12 revisions the fresh learner is level or better. **The state saves computation; it holds nothing that the raw rows do not give back.** Weights of hypotheses are zero by construction too: they change only when a forecast is checked, which has not happened after the first eight rows.
**Corrected wording** in V70 and the checkpoint: "no advantage over recomputing", not "worth nothing". The same holds for V62 (GPU worker's packet S1: over reset +.014 n.s., over restart -.006).

## V73. Finding the inputs of an unknown operation: whoever knows the operation finds them, nobody else does (diagnosis `pairs.py`, 96 origins of four development operations, 02:41 UTC 2026-12-29)

15 to 66 pairs an origin, two of them right. Share of origins in which the most probable pair is right / both right pairs are among the first six (length, wave, angle, nearer):

| Reader of a pair | after 2 problems | after 4 | after 8 |
|---|---|---|---|
| operations people gave (today's choice of six pairs) | .42 .29 .38 .38 / .29 .17 .33 .29 | .75 .62 .42 .54 / .58 .33 .38 .58 | .96 .88 .54 .79 / .79 .58 .42 .67 |
| any smooth function of both inputs | .75 .71 .50 .33 / .38 .42 .42 .29 | .67 .83 .58 .54 / .46 .62 .67 .29 | .96 .96 .62 .62 / .46 .67 .62 .33 |
| average over the learner's space of operations | .71 .50 .38 .17 / .50 .38 .33 .25 | .79 .79 .46 .33 / .58 .54 .46 .33 | .96 .96 .42 .33 / .62 .67 .50 .42 |
| **the operation itself** | **.92 .92 .67 .88 / .62 .75 .46 .79** | **.96 .96 .67 .96 / .83 .96 .58 .88** | **1.0 1.0 .71 1.0 / .96 1.0 .75 .96** |

**Reading.** With the operation known two problems are enough, with a lead of 9 nats; without it eight are not. Finding the inputs is therefore no separate skill that is missing: it is what a *precise* word buys. *nearer* shows it best: inputs found in .96 with the operation, .33 to .54 without. *angle* stays hard even then (.67 to .71): there is not enough in 32 rows a problem.
**Consequence.** No detector of pairs is built. A generic test in place of the given operations would help a first invention a little (*wave*, *angle*), not *nearer*. What is binding is again the precision of words and the number of origins behind them (V58, V68); the missing slots of V70 are its shadow. So the arm *long* of the running confirmation is the right lever.

## V74. Independent verification of V65, V68 and V70: every number reproduced, nine sentences narrowed or withdrawn (03:01 UTC 2026-12-29)

A verifier with code of its own (`results/swm3/v3cpu/verify/`) recomputed the three campaigns from the raw rows: 48 of 48 jobs, no repeats, all digests right, **no wrong number**. What I had built on the numbers was partly too much. Checked by me against code and rows; what counts from now on:

| Entry | I had written | What the rows carry |
|---|---|---|
| V65 | reuse without labels supported | supported **on average over these four operations, carried by *length* (+.051) and *wave* (+.059)**. *Angle* and *nearer* together +.006 over within and +.003 [-.003, .009] over swap: not shown for them. With operations as random units [-.015, .073]: nothing said about new operations. That is what `stream-confirm` is for |
| V65 | chance purity about 50% | about 66% for words of these sizes (98.9% stays) |
| V65 | the limit is precision, not assignment | assignment among kept words is right; but 37% of *angle* and 44% of *nearer* origins belong to no word. Seconds of the arms were not logged, *stream* works more than *within* |
| V68 | better with every origin | better with more origins **and more search**: seconds grow with the origins (6 to 264, cumulative) |
| V68 | "the nearest given one 1.066" | **wrong label.** This is the reference body: one search with 340 starts on four other origins. It is level with *searched again* after 4 origins and with *climbed* after 16. Sixteen origins beat it by .042 [.009, .075], not by .119 |
| V68 | ordinary training is as good | not distinguishable (within .02 at 16 origins, within .06 to .09 at 2 to 8); it was given the donors' pairs |
| V68 | climbing had been the limit, not the space | searching again inside the space closes about a third of the gap to the true operation |
| V70 | who proposed it does not matter | no advantage shown; up to .023 is not excluded. Learned over random is *wave* alone (+.068) |
| V70 | second search unsupported at equal seconds | seconds were not equal (74.6 against 85.3); corrected for that the verdict on true pairs is **INCONCLUSIVE** |
| V70 | trainings as units: the same | true over learned on found graphs loses its bound too, +.021 [-.009, .051] |
| V68, V70 | the missing slot is the binding limit | partly built in: graphs were fixed with the reference body. Where the operation may look for its own place, as in `stream-dev`, the true one keeps it in 99 to 100% of late origins, words of the stream in 34 to 38% for *nearer* and *angle*. V73 says the same and replaces it |

**Noise to remember:** *unchanged* and *random* come from the same recipe and differ by +.023 [.001, .045] on true pairs: one history per cell of a reference is a spread as large as the effects I was judging.
**Consequence for what comes next.** (1) Growth with origins must be measured at equal computation. (2) No claim beyond the operation it was seen in; tables by operation belong in every entry. (3) Seconds are logged per arm.

## V75. An abstraction frozen at a fixed precision costs more the more evidence there is (diagnosis on 20 practice groups of the V6 kind, everything told but the tables; 03:56 UTC 2026-12-29)

Law on two operations, slots and operations told; only the *table* of each operation differs. Mean loss inside the donor's region, *holds*:

| Table | readout fitted on 32 rows | on 32 rows and the donor's 1024 |
|---|---|---|
| the true operation | .655 | **.149** |
| best point the learned space can write (privileged; .99 of the spread of *length*, .92 *wave*, .77 *angle*, .70 *nearer*) | .764 | .461 |
| word found in unlabelled streams, matched by name | .875 | .660 |

**Reading.** At 32 rows an imprecise word loses .22 against the truth, half of it because the space cannot write the operation. With 1000 rows it loses .51, and three fifths of that is the space. A readout learns what it is given ever more exactly; the error of the word stays. So every abstraction I hand over is worth less, relative to a learner that keeps fitting raw inputs, the more rows there are. **This is a candidate for the cause of positive learning with declining relative performance (V54, V61), and it lies neither in the state nor in the rule of updating but in the fixed precision of what is reused.** It also says why V68 saw nothing from loosening: sixteen origins of small problems hold too little to pay for a free function; one donor of 1000 rows holds more than all of them.
**Consequences.** (1) V6 with stream words alone would mostly measure their imprecision; it is handed over with this ceiling named. (2) Next question: can words *sharpen* with evidence, across problems and within a rich one, and does the lead then stop falling? DESIGN_SHARPEN.md.

## V76. Packet V5, my own arms: an ordered edit counts at the questions and at the fitted rows, also with tables nobody labelled (04:09 UTC 2026-12-29)

128 sealed groups (96 with an ordered operation), held-out readouts; answers locked first (sha256 3666de7f6dc6...). Groups as units, 95%; *roles exchanged*, questions outside; `RESULT_linked-v5-own.json`.

| Verdict fixed before sealing | true tables | tables found in unlabelled streams |
|---|---|---|
| 1 routing of the questions at the same fitted model | +.253 [.229, .277] | **+.143 [.123, .163]** |
| 2 alignment of the fitted rows | +.159 [.143, .175] | +.090 [.077, .103] |
| 3 nulls: even groups / inside / cost where the law holds | 0 / 0 / .002 | .004 [-.003, .011] / 0 / .007 [.000, .015] |
| 4 whole edit over no quantities | +.284 [.264, .304] | +.176 [.155, .197], .62 of the gain kept |
| 5 state carried over put back | +.054 [.042, .066] | +.021 [.012, .030] |

**All five verdicts hold.** Own answers over another recipient's: +.092 [.068, .115] and +.059 [.042, .075]; over no choice at all (blind) +.068 and +.037.
**What it does not show.** (1) The mixture of four listed orders is best or within .008 of it wherever the law is one of the four, and .018 better where it is not: no learner is credited. (2) *State:* the learner that carries is not better than the one that starts anew from all 32 rows (-.018 [-.033, -.003] and +.002 [-.009, .013]): as in V72 the state saves computation, nothing else. (3) Tables were matched to nodes by the private name of the operation (F98): this says nothing about finding the right one. (4) Even operations of the found tables are not exactly even.
**Expected before sealing:** 1 about +.2 and weaker with found tables: yes. 2 smaller than 1: yes. State about +.02: more with true tables.
**One flaw found by the GPU worker while V6 was being designed:** words found without labels have *no common sign*. V4 and V5 cannot feel it (the same table on both sides of the border), V6 would have: with one readout for both sides, the right word of opposite sign foretells the wrong half of every scale. V6 therefore gets the sign as part of the replacement, and its ceiling *matched* takes order and sign from the true operation. V75 is not touched (its row is *holds*, the same table everywhere).

## V77. Packet V5 on the GPU worker's live path: all verdicts hold there too; found tables are worth no more than raw inputs inside the known region (04:46 UTC 2026-12-29)

Their answers (31 arms, sha256 8d147047..., locked in their ledger before mine were judged against them; they had read my averages of 04:17, after their rule was fixed). Same 128 groups, my judge, groups as units, 95%; `RESULT_linked-v5.json`; *roles exchanged*, outside.

| | true tables | found tables |
|---|---|---|
| 1 routing of the questions at the same fit (32 rows) | +.922 [.830, 1.013] | **+.365 [.304, .426]** |
| 2 alignment of the fitted rows | +.400 [.357, .443] | +.174 [.144, .204] |
| 3 even groups, routing / alignment | 0 / 0 | -.015 [-.027, -.003] / +.009 [-.015, .033] |
| Own answers over crossed | +.365 [.326, .405] | +.191 [.159, .224] |
| Live buying over the cheap rule, loss and price | +.011 [.008, .014] | +.004 [.002, .006] |
| Live hard choice over the exact mixture on the same lots, loss and price | -.001 [-.004, .001] | -.004 [-.006, -.002] |
| Belief carried over belief put back | 0 | -.005 [-.030, .020] |

**Reading.** (1) F97's linked evidence exists twice, from two implementations. An edit matters at the questions and at the fit, with tables that nobody labelled as well. (2) No learner is credited: the mixture of the listed orders is level or better, state is worth nothing. The live purse saves lots, not loss (on *other law* it loses .053 against the cheap rule with true tables). (3) A null slightly off zero with found tables in even groups (-.015): a found table of an even operation is not even; said before sealing.
**(4) The finding that matters for what comes next:** inside the known region, with the donor's 1000 rows, the live path loses .178 with true tables and .600 with found ones; the donor's own readout on *raw inputs* loses .593. **The words of unlabelled streams, frozen, are worth nothing there.** Their use is confined to the place where the law has changed. Same cause as V75: precision.

## V78. Choosing rows for the sake of a reusable operation: a small gain that is not due to the word (screen, 24 histories, 06:02 UTC 2026-12-29)

Six histories of four operations, pairs told, 32 rows a problem, 24 of them bought from a pool; words judged in fresh origins by the same sequential learner; `SCREEN_ask.json`; histories as units, 95%; mean of 1, 2 and 4 origins.

| Choice of rows | saves over rows by chance |
|---|---|
| by what the *word* is (target that outlives the problem) | +.023 [.002, .043] |
| the same with beliefs about another operation (*word, wrong*) | +.018 [-.003, .039] |
| by the *answer* to the present problem | +.023 [.004, .042] |
| *spread* over the inputs | +.006 [-.014, .025] |
| the true operation instead of a word | +.212 |

**By the letter of the rule there is room** (.107 of what the truth would save, bound .1; ahead of *spread* and *word, wrong* in the mean). **In substance the claim is not supported:** word over word-wrong +.005 [-.013, .022], over answer -.001 [-.018, .017]. Rows chosen by any model's disagreement help a little; that the target is a *reusable* operation adds nothing that can be seen. My rule was too weak: it did not ask for a lower bound over *word, wrong*. I do not use the letter.
**Size:** a chosen purse is worth about half an origin (two origins more by chance: +.049). Ripening moves the same words by a multiple of that (V75, DESIGN_SHARPEN.md).
**Decision.** No learned policy for questions on this ground now. INCONCLUSIVE for a gain of the reusable target, NOT SUPPORTED as the way to precision. It can come back when words are ripe: then the question is which *problem* to take, not which row.

## V79. Packet V1 judged: the learned core beats every cheap control and hears its answers, and is no better than ordinary inference (06:33 UTC 2026-12-29)

GPU worker's core (`full late`, trained on revisions, sha256 f4dc511d..., locked before judging) on my 96 sealed groups with laws never published; loss plus .01 a lot; groups as units, 95%; `RESULT_revise-v1.json`.

| `full late` over | all kinds | holds | reversed | other law | no value |
|---|---|---|---|---|---|
| my locked cheap control | **+.108 [.088, .129]** (15.8%) | +.033 | +.396 | -.066 | +.070 |
| their cheap control | +.032 [.017, .048] (5.3%) | +.015 | +.236 | -.104 | -.018 |
| itself with crossed answers | +.889 [.799, .978] | | | | |
| its deaf twin | +.208 [.188, .228] | | | | |
| **my mixture (ordinary inference)** | +.014 [-.007, .034] | | | | |
| **their ordinary inference** | **-.032 [-.046, -.017]** | +.001 | -.024 | -.086 | -.018 |

**By the rule fixed before any answer** it passes against *cheap* (a tenth, less loss on *reversed*, not worse on *holds*, gain gone with crossed answers), and is only equal to *mixture*: **the credit goes to ordinary inference.** Against the stronger inference of its own author it is behind. My cheap control was weak: theirs, locked on their own groups, is .076 better; the 15.8% says as much about my control as about the core.
**What fails is buying:** half of its lots are placebo (3.3 of 6.2 telling). At six telling lots it is level with the inference that buys four (-.003 [-.013, .007]).
**What survives, provisional (one training seed, chosen among 37 arms):** on the same six telling lots, the inference mixed with the core is ahead of the inference mixed with the core's deaf twin by +.025 [.017, .033], in *holds* +.041 and *reversed* +.034, nothing in *other law*. So the trained hearing holds something the listed inference lacks. Whether another ordinary companion supplies the same is their round 37.
**Consequence:** agrees with V71: a trained reviser learns what an exact weighing of listed changes does, no more, and pays for it with wrong purchases.

## V80. Words ripen in use: abstractions that go on learning from unlabelled problems, better after 16 than after 4 (development, 12 worlds, 06:56 UTC 2026-12-29)

`DESIGN_RIPEN.md`, `RESULT_ripen-dev.json`. Two to four rough words found in an unlabelled stream; then 16 problems of 1024 rows, nobody says which operation or which inputs matter; the learner assigns word and inputs by evidence and moves all words together, readouts solved anew. Tests: 6 fresh problems a world with held-out readouts, word and inputs found by the learner itself. Worlds as units (streams as units, 6, in the second bracket), 95%, words beside the raw inputs.

| | 32 rows | 128 rows | 1024 rows |
|---|---|---|---|
| Loss: raw / frozen / **ripened** / true operations | 1.148 / 1.067 / **1.047** / 1.028 | .952 / .774 / **.725** / .659 | .738 / .565 / **.517** / .464 |
| 1. after 16 problems over frozen | +.020 [.008, .031] [.003, .037] | **+.049 [.032, .066] [.021, .077]** | **+.048 [.030, .065] [.021, .075]** |
| 3. after 16 over after 4 | +.009 [-.000, .017] | +.022 [.008, .036] | +.032 [.012, .053] [.006, .059] |
| 2. over labels of other problems | +.080 | +.194 | +.183 [.141, .224] |
| 6. over words nobody discovered | +.040 [.013, .066] | +.088 [.048, .128] | +.075 [.034, .116] [.042, .107] |
| *told* word and inputs, over ripened | -.007 [-.021, .006] | -.002 [-.014, .011] | -.002 [-.013, .009] |
| words alone: ripened over frozen | +.066 [.030, .102] | +.133 [.091, .174] | +.146 [.113, .179] |

**Verdicts as fixed:** 1 learning from experience: **yes**. 2 it is the evidence: **yes** (foreign labels do harm: -.135). 3 growth from 4 to 16 problems: **yes**. 6 the discovery in small origins mattered: **yes**. **4 no, as worded:** the lead over the raw readout does not fall, but neither does that of frozen words; it *rises* from 32 to 1024 rows for all (frozen by .093, ripened by .121). My premise from V75 was wrong for this comparison: against a learner that has to find its inputs among 6 to 12, words gain more the more rows there are. **5 no:** right inputs are not found more often with ripe words (+.042 [-.065, .149] at 128 rows); the loop "sharper, so better recognised" is not shown.
**By operation** (1024 rows, beside raw): length +.022, wave +.081, angle +.038, nearer +.053, all intervals above zero.
**No label is missing:** told is not better than self-assigned; 92 to 95% of the assigned words are of the right operation, right inputs 66% early, 76% later.
**What is not shown.** (1) Raw inputs are read by one fixed ordinary readout; the strongest conventional learners on the same problems are being run (`ripen_rivals.py`). (2) One learned space, words of four trainings, six streams used twice, four development operations: development, not confirmation. (3) Shared features trained over several tasks are ordinary; what is new for this system is that nobody says which problems share what. (4) 47% of the gap to the true operations is closed at 1024 rows (61% with the words alone).
**Why it matters for the question of this track.** V72 found that the state carried *within* a problem holds nothing the rows do not give back. Words are state carried *over* problems: they hold something no row of the new problem says, and it grows with experience.

*Correction, 07:05 UTC: the title first said the words get better "with every one" of the problems. Only 0, 4 and 16 problems were measured, and at 32 rows the step from 4 to 16 is not certain (-.000).*

## V81. Positive learning with declining relative performance: against the strongest conventional learners the lead of ripened words falls from 128 to 1024 rows (development, 07:05 UTC 2026-12-29)

`ripen_rivals.py`, `RESULT_ripen-rivals-dev.json`; the same 72 test problems (the raw readout is reproduced to .002). Rivals: the mixture of conventional learners chosen on practice mechanisms (V45; its settings for 128 rows also at 1024), boosting, the raw readout, and the average of the three (the strongest at every size). Worlds as units; streams (6) in the second bracket.

| | 32 rows | 128 rows | 1024 rows |
|---|---|---|---|
| Loss: strongest conventional | 1.142 | .917 | .650 |
| ripened words beside raw | 1.047 | .725 | .517 |
| lead of ripened words | +.095 [.062, .127] [.047, .142] | +.192 [.139, .244] [.113, .271] | +.133 [.097, .168] [.082, .184] |
| lead of frozen words | +.075 [.045, .105] | +.143 [.101, .185] | +.085 [.058, .112] |

**Change of the lead.** 32 to 1024 rows: ripened +.038 [.012, .064] [.003, .073], frozen +.010 [-.026, .047]. **128 to 1024 rows: ripened -.059 [-.087, -.031], frozen -.058 [-.082, -.034].** So the learner improves with rows and its relative lead **declines** over the last factor of eight; ripening lifts the whole curve by about .05 and does not remove the decline.
**Correction to V80.** "The lead does not fall for anybody" was true only against the raw readout, which is a weak rival at 1024 rows (.738 against .650). V80's verdict 4 stays *no*.
**Two explanations of the decline, not yet told apart.** (P) precision that is still missing: the true operations lose .464, ripened .517, at 1024 rows. (R) the reader of the words: one ordinary readout, while the rivals bring trees and networks. Under P the same conventional learners given the words as inputs decline too and given the true operations do not; under R giving them the words ends the decline.
**Not shown.** The rivals carry nothing from problem to problem. The arm that does without a discovery is *drawn* (words from random points, same 16 problems): over the strongest conventional +.058 [.011, .105] at 1024 rows, with streams as units [-.012, .127].
*Addition to V80, 07:21 UTC (the 20 words of the second bank of V6, ripened on other problems; exploratory).* Which words get better? Share of an operation's rank variance that the word determines: nearer .32 to .72, .65 to .78; angle .62 to .90, .49 to .89; 15 of 20 better, 4 worse, mean +.053, streams as units +.063 [-.014, .140]. **The worst losses are duplicates:** where a stream holds two words for *wave*, the one that is used goes .95 to .98 and .90 to .98, the other .83 to .51 and .82 to .42. A word moves by every problem it is assigned to; a word that is second for its own operation is assigned to the wrong ones and forgets. Ripening therefore needs a rule for keeping (a word accepts a change only if its own problems are foretold better) or for merging. Not tried yet.

*Correction to the addition to V80, 07:32 UTC: "forgets" was the wrong reading.* What do the two fallen words stand for now, and who uses them? Stream (1, training 1): the second *wave* word fell on wave (.83 to .51) and rose on **angle (.46 to .76)**; with the rough bank it served one wave problem of 16, with the ripe one 4 angle problems and 1 wave problem. It took over another job. Stream (1, training 2): the second *wave* word is used in 3 problems before and in 1 after, and stands for nothing much (.82 to .42 on wave, at most .26 elsewhere): an idle word that drifted. In neither stream did the learner lose an operation; the first word had it (.98). So no rule for keeping is needed for what was seen here; the host's label of a word can go stale. Two words, exploratory.

## V82. Why the lead shrinks from 128 to 1024 rows: a weak reader is part of it, missing precision is not shown to be, a common floor is likely but not certain (development, 24 problems, 07:45 UTC 2026-12-29)

`DESIGN_READER.md` (three explanations and verdicts fixed before the code), `RESULT_reader.json`. Strong reader: average of the kernel solve, twelve small networks, the conventional mixture and boosting, the same for raw inputs and for words. Streams (6) as units.

| Lead over raw inputs, strong reader on both sides | 32 rows | 128 | 512 | 1024 | change 128 to 1024 |
|---|---|---|---|---|---|
| rough words | +.080 | +.169 | +.142 | +.121 [.062, .180] | -.048 [-.109, .014] |
| **ripe words** | +.092 | +.210 | +.178 | **+.152 [.072, .233]** | **-.058 [-.131, .015]** (problems as units [-.112, -.004]) |
| true operations | +.182 | +.296 | +.248 | +.210 [.105, .314] | -.086 [-.193, .021] (problems [-.146, -.026]) |

| Factor of rows, median of the streams | 32 | 128 | 512 | 1024 |
|---|---|---|---|---|
| rough | 1.4 | 3.0 | 2.7 | 2.7 |
| **ripe** | 1.5 | 3.8 | 3.6 | more than 4 in 3 of 6 streams, 3.5, 3.3, 2.0 in the others |
| true | 2.5 | 7.8 | more than 8 in 3 of 6 | more than 4 in all |

**Verdicts as fixed.** **R (reader): SUPPORTED**, the strong reader makes the ripe words' lead fall less, +.033 [.010, .056]. **P (precision): UNSUPPORTED**: the true operations' lead falls at least as much. **C (floor): INCONCLUSIVE by the rule** (streams as units the interval of the true operations' fall includes zero), though the point value, the interval over problems and the factor of rows all point there.
**To be said plainly:** in nats the learner's lead over the strongest conventional learner still declines from 128 to 1024 rows. In rows it does not: with raw inputs even 4096 rows (.506) do not reach what ripe words give at 1024 (.486). Both ways of counting will be reported from now on; the second was announced before the result, but it is the kinder one.
**What follows.** (1) Words go into the strong reader, and so does every rival. The conventional mixture alone is the best reader of words (.480). (2) What is missing at 32 rows is not precision but *recognition*: right inputs .38 with ripe words, .56 even with the true operations. (3) At 1024 rows .058 separates ripe from true.
*Addition to V81, 07:50 UTC (R000057/F105, recomputed by the reviewer from the public rows).* **The lead is not general.** At 1024 rows ripened words beside raw against the strongest conventional learner: *wave* and *length* .567 against .842 (36 of 36 problems), *angle* and *nearer* **.467 against .458 (14 of 36)**: no lead there. Both inputs were fully recovered in 35 of 36 and in 12 of 36 problems. The true operations with the same search reach .411 on the latter. Every pooled number of V80 to V82 is a mean of a large gain on two operations and little or none on two others. From now on every operation is reported.
*Addition to V82, 08:06 UTC (R000058/F106).* In `reader.py` and `ripen.py` the search for word and inputs sees the visible rows only, but the quantities given to the readers were scaled by all rows of the problem, unlabelled question inputs among them. Every reader but the networks' clipping scales again by the visible rows, so this is a change of units and not of information; it was the same for rough, ripe, drawn and true words. In `recognise.py` it did matter (a comparison of evidences) and was repaired before any result was read. From now on quantities have fixed units.

## V83. Sealed packet V6: words ripened without labels of what they are make the whole decision path better, for two solvers written independently (09:06 UTC 2026-12-29)

128 groups of five recipients, held-out readouts, secret key, rules and blind weights locked before the key (96ba68cde). Own arms: `RESULT_bank-v6-own.json` (answers 85aefca2…). GPU worker's arms, played once with the lock of `bnk1`: `RESULT_bank-v6-gpu.json` (8ce5d412…). Groups as units, 95%. *All* = mean over all 256 questions of all five recipients (F101).

| Ripe bank (1) against rough bank (0), all | mine | GPU worker's |
|---|---|---|
| mixture, donor's and own rows | **+.089 [.071, .107]** | **+.073 [.059, .087]** |
| mixture, own 32 rows only | **+.032 [.022, .042]** | **+.028 [.014, .042]** |
| held: rough choice, ripe tables (donor's rows / own) | +.046 / +.010 | +.033 / +.006 [-.005, .016] |
| choice made anew with ripe tables, over held | +.050 / +.026 | +.037 / +.019 |

**1. Ripe words help where it was not practised:** other readouts, other groups, another solver, the edit found in a nameless bank. The GPU worker's prediction (*choice anew* gains more than *held*) holds on the replaced twins in both solvers; mine (about even in the fresh refit) was wrong.
**2. The edit is found, and its identity matters.** Choice over crossed answers (all) +.211 to +.361, over the twin's table on the twins +.12 to +.57, over a trained blind selector +.038 to +.144, every interval above zero, both banks, both solvers.
**3. No case for a learned gate or buyer.** Told whether to keep, edit or restart: +.033 [.021, .044] over the pooled choice, but averaging the forecasts takes +.030 [.025, .035] of it without being told. *Always the likeliest edit* over the mixture: -.138 and -.181 with the donor's rows, -.013 and -.008 [-.016, .001] without. Live buying over the cheap rule with price: +.002 [-.002, .005] and +.002 [-.003, .006]; its raw loss is worse by .017.
**4. A deterministic mixture is the strongest arm of both.** The GPU worker's is ahead of mine by .042 to .081 (better readouts). No trained network is involved in any gain of this packet.
**What is not shown.** The four operations are the development ones, and the bank holds 20 words of 8 streams: the intervals speak about new groups, not about new words or operations. *Ripened* is not yet told apart from *more practice on the same problems* (F104). With true tables .67 is still missing on the twins with the donor's rows, .18 without. *Other law* mixes new columns and new readout (F103).
*Correction to V79, 09:17 UTC:* the part marked provisional (+.025 of the GPU worker's core at equal telling lots) is **withdrawn at that size**. Their round 37 gives every ordinary rival a stronger model of the donor's rows (twelve small networks); on 384 groups with fresh laws the core then adds **+.004 [.003, .005]**, and alone it is behind by .036. A missing ordinary ability looked like a learned skill. The same check was made for my own words in V82 (strong reader on both sides) before anything was claimed from them.

## V84. Registered confirmation of reuse without labels on operations never used in development: holds narrowly, half as large as expected, carried by one operation out of six (`stream-confirm`, read once, 09:37 UTC 2026-12-29; independent verification under way)

`PREREG_STREAM_CONFIRM.md`, 24 of 24 worlds, `RESULT_stream-confirm.json`. 32 rows, problems 5 to 9, origins 9 to 16. Both intervals are asked for; the wider one is given.

| Registered part | result | verdict |
|---|---|---|
| 1a stream over inventing anew, at least .01 | **+.012 [.003, .021]** | |
| 1b stream over the partner's words | +.014 [.006, .021] | **main claim SUPPORTED as registered** (point value at least .01, both intervals above zero). With a lower bound of .01 asked for it would not be |
| 2 growth, second minus first half | +.006 [-.002, .013] | INCONCLUSIVE |
| 3 the longer search over the stream | -.001 [-.006, .004] | INCONCLUSIVE |
| 4 judged words over the last four, unjudged | +.003 [-.003, .009] | **INCONCLUSIVE: that judging and sorting is worth its price is not shown** |

By operation (stream over anew / what there was to gain): **ring +.052 / .207**, corner +.015 / .059, leader +.009 / .018, damped -.000 / .055, beat -.002 / **.135**, stairs -.003 / .053. To know the operation is worth +.073 [.056, .089] more than what the stream found. With 29 rows the stream reaches what inventing anew has with 32, with the operation told 17.
**My expectation was wrong in size** (+.02 to +.03) **and about *damped*.** V65's +.031 came from two operations near the learned space; on fresh ones the gain is .012. 94% of a word's origins share its operation: the sorting works, the *words* are what is poor.
**What it says about the limitation.** Six sevenths of the room (.073 of .084) is not taken because an operation far from the space (*beat*, *stairs*) is not found at all. Ripening (V80) moves words out of the space; whether it helps where no word was found is open, and is the next registered question.
**Verified, and narrowed (09:49 UTC; an independent verifier with its own code from the raw rows; it had seen the subject line of the commit of V84).** All registered verdicts and main numbers agree; 24 worlds, 768 origins, composition, hashes and code digest are right; 84 rows of one world replayed bit for bit; no leak between arms found.
- **Three quarters of the effect are *ring*** (+.052 [.032, .072]), one fifth *corner* (+.015 [.006, .024]). *Ring* is |*length* - 1.2|, and *length* was a development operation: it is fresh in name more than in substance. Without *ring* (post hoc) +.003 [.001, .006], trainings as units [-.000, .007]; without both +.001 [-.003, .004]. **With the six operations as units +.012 [-.010, .034]: nothing is shown for operations in general.**
- Trainings one by one: +.005, +.019, +.011, +.013. The two registered intervals are not independent evidence of each other.
- **Judging:** the last four inventions, unjudged, take 75% of the gain. With two operations a stream the last four origins hold the current one in 95% of the cases, so this design could hardly have shown a use of judging. Revision has no control of its own.
- Corrections: purity .94 is against .66 by chance, not .5; the efficiency (29.0 rows for 32) has an interval of 27.7 to 30.4 when trainings are drawn again.

**The claim as it stands:** *carrying over its own relevant inventions lowers the loss of later origins slightly on average over these six operations, mainly for ring, somewhat for corner.* Nothing more. **Consequence for the design of everything that follows: operations have to be the units.** Four or six chosen by hand cannot carry a statement about operations; they have to be drawn from a distribution, many of them, and none may be a simple transform of one used in development.

## V85. New experience makes the words better, repeating the old does not; but under the contract's frozen scaling ripening has almost nothing left to show (10:09 UTC 2026-12-29, F104, development, 12 worlds)

`DESIGN_REPLAY.md`, `RESULT_replay-dev.json`, raw rows `dev/replay_one.jsonl`. Same state after four problems, same number of steps, looks, searches and checks. Streams as units (6), 95%; words beside raw.

| | 8 | 32 | 128 | 1024 rows |
|---|---|---|---|---|
| **new over replay**, scaling of rows 1 to 8 | -.003 [-.010, .004] | -.003 [-.009, .003] | **+.011 [.006, .016]** | **+.011 [.007, .014]** |
| replay over four | +.002 | +.004 [-.003, .012] | -.000 [-.006, .006] | -.003 [-.006, -.000] |
| new over replay, known scaling | -.000 | +.009 [-.004, .021] | +.025 [.008, .042] | +.029 [.012, .047] |
| **new over frozen words, scaling of rows 1 to 8** | +.000 | -.002 [-.007, .004] | **+.006 [-.007, .019]** | **+.005 [-.009, .019]** |
| new over frozen words, known scaling | -.001 | +.016 [.002, .031] | +.047 [.017, .077] | +.045 [.016, .074] |

**Registered verdicts.** 1 (32 rows): no. 2 (increase from 8 to 32): no. 3 (no loss at 8): not shown, the lower bounds are -.0104 and -.0139 against -.01. New over replay at 128 and 1024: **SUPPORTED in both intervals**. *Replay is level*: no. Every repeat was of the same operation. My expectation was right on where and how much, wrong in *a part of the growth is practice*: repeats gave nothing.
**So the growth of the words is growth by experience** (explanation N), at 128 rows and more.
**V80 and V81 are narrowed.** Their words saw inputs scaled by 1024 unlabelled rows. With the scaling of the first eight rows, fixed for good, the gain of ripening over frozen words is **INCONCLUSIVE at every number of rows** (+.005 at 1024). With it the words lose .117 at 1024 rows (.604 to .721), raw rows lose nothing.
**What this says about the limitation.** The learner has a belief that no evidence can reach: what one unit of an input is. A better word needs better units to pay. This is a cause of "too little from additional evidence" that sits in front of representation and search. Next: `DESIGN_UNITS.md`, that belief made revisable (running).

## V86. Finding the place of a word: neither a wider search, nor a trained judge, nor more labels in the choice changes much, and under frozen units even the true operation is no better than the ripe word (10:31 UTC 2026-12-29, F105/F106, 48 problems)

`DESIGN_RECOGNISE.md`, `RESULT_recognise.json`, `dev/recognise_recognise.jsonl`. Two crashes on the way, each repaired unread, finished problems checked by repeating one. Streams as units.
**Registered verdicts.** *W* on angle/nearer at 1024 rows (told inputs over old excludes .02): SUPPORTED, +.007 [-.003, .017]. Search: no (*wide* over *old* +.003 at 1024, -.008 at 128). Misranking in more than half of the misses at 32 rows: yes (43 of 47: the evidence prefers a wrong place). Averaging at 32: yes, +.005 [.003, .007]. The score at fault (*learned judge* over *averaged* at 32): no, +.005 [-.000, .009]. Told inputs help at 32: yes, +.031 [.018, .043].
**The reading that these verdicts did not foresee.** The *true* operations do as well as the ripe words here (.677 and .677 at 1024 rows, .872 and .874 at 128), although they are far ahead with known scaling. So *W* ("the word is too rough") is supported by its rule and **wrong as an explanation**: what is common to both arms is the scaling by eight rows. See V87. The averaging of explanations (`averaged`) is kept, the learned judge is not.

## V87. A belief that no evidence can reach: units fixed after eight rows cost the words half of their lead; revised with the rows they get it back (10:31 UTC 2026-12-29, 48 fresh problems, no training)

`DESIGN_UNITS.md` (written before code and numbers), `RESULT_units.json`, `dev/units_one.jsonl`. Words beside raw; streams as units, the trainings agree everywhere.

| | 8 | 32 | 128 | 1024 rows |
|---|---|---|---|---|
| **ripe words: units from the rows so far over those of eight rows** | 0 | **+.031 [.013, .048]** | **+.094 [.048, .141]** | **+.085 [.048, .122]** |
| the same, true operations | 0 | +.042 | +.141 | +.142 [.074, .210] |
| ripe words over raw, units of eight rows | +.001 | +.036 | +.073 [.044, .103] | +.075 [.051, .098] |
| **ripe words over raw, units revised** | +.001 | **+.067 [.040, .093]** | **+.168 [.114, .222]** | **+.160 [.107, .213]** |
| ripe over rough words, units of eight rows | -.001 | +.006 | +.002 | +.005 [-.003, .014] |
| ripe over rough words, units revised | -.001 | +.019 [-.002, .040] | +.025 [-.007, .056] | +.027 [.001, .052] |

**Verdicts.** 1 (32 rows) yes; 2 (128 and 1024) yes; 3 (what the learner learned pays more once its units are right, 1024) yes, +.022 [.004, .040]; 4 (labels move the units further, 128 **and** 1024) no: +.017 [.006, .028] at 128, +.004 [-.003, .011] at 1024.
Raw rows gain nothing (.786 both times: a kernel on raw inputs scales itself). The right inputs are found more often too (ripe at 128 rows .52 to .73, true .55 to .82).
**This answers a part of the first question.** The learner extracted too little from additional evidence because one of its beliefs, set after eight rows, was outside the reach of evidence. Everything behind it (search, judge, precision of the word, ripening) looked useless as long as it was wrong. The repair costs nothing. It does not break the contract: the host's transform stays that of rows 1 to 8, the learner corrects its own belief with rows it has seen.
**What is affected.** All my earlier streams (V54 to V79, V84) and the words arms in the packets with raw inputs carried this error; their gains by reuse are measured with it and not computed again. *Units* here are mean and spread of independent normal inputs; for skewed inputs the words need more than that.

## V88. Words that go on learning from rich problems, places told (screen, 16 worlds, `SCREEN_sharpen.json`, 10:31 UTC 2026-12-29)

Sharpening works: 16 rich problems over the frozen word +.036 / +.069 / +.050 at 32 / 128 / 1024 rows, beside raw; 82 to 93% of the gap to the true operation closed; 16 over 1 problem +.057 [.023, .092] at 128. **Precision as the cause of a falling lead: no** as the rule was written (the lead of frozen words beside raw does not fall, -.004 [-.023, .014]). A lead that does not fall: not shown. **A network from random weights comes close:** the start in the learned space is worth +.033 [.003, .062] at 128 and +.014 [.001, .027] at 1024 rows after 16 problems. That is the opening for words without any space, below.

## V89. The same evidence, read with an uncertain belief about units: the loss of a carried law falls from .77 to .23 (screen, 11:52 UTC 2026-12-29, 12 development groups, no registration)

Found while building packet V8. A donor's law (1024 rows, two of my development operations) holds unchanged for a recipient whose sensors have another zero and scale. The recipient sees 32 rows with labels.

| Loss on 256 questions | point units, 32 rows | belief, inputs only | belief, moved by the 32 labels | true units |
|---|---|---|---|---|
| law on the true operations | .767 | .458 | **.227** | .101 |
| law on the four raw columns | .617 | .583 | **.499** | .461 |
| law on the true operations, units from 8 rows | 1.536 | .710 | **.308** | .101 |

**Limitation behind it.** V87 made the belief about units follow the rows, but as a *number*. A sharp law read at a slightly wrong place is confidently wrong, so the more precise the abstraction, the more it is punished: with point units it looks worse than no abstraction. Two things were missing: the uncertainty (a third to a half of the repair) and the way from labels back to the units (the rest).
**What it is:** ordinary Bayesian inference by sequential Monte Carlo, built by me, with a known form of the shift (zero and scale of every column). No learned mechanism, no credit to the learner. **What it means for the first question:** labels carried far more than any arm so far took from them; the arms compared "words" and "no words" under an error that decided the comparison. Screen only: 12 groups, development operations, true operations as words; the packet with born words will say how much is left there.

## V90. Having invented operations does not make the next, different one cheaper to invent, as far as a belief about functions goes (screen, 13:24 UTC 2026-12-29, 16 drawn operations, `heritage.py`, `SCREEN_heritage.json`)

**Question.** The first step of recursion inside my learner: do earlier words make the birth of a word for an operation of another formula better? **Mechanism tried:** a covariance over functions of two inputs, learned from 32 earlier operations (shares and widths of smooth, rough and one-sided parts by how well values of a word foretell its others; then how the words themselves vary, its share chosen by leaving words out). A word is born as values on a grid under that belief. **Privileged on purpose:** the 32 *true* operations stood in for own words, the places were told. If it fails here, it fails with rough words.

| Loss of a fresh problem at 128 rows, word born in one problem of | 256 rows | 1024 rows |
|---|---|---|
| no word | .900 | .900 |
| network from random weights (the founder's way) | .879 | .840 |
| one width guessed by a person (1) | **.857** | **.828** |
| belief learned from earlier operations | .900 | .839 |
| the same from earlier operations turned by random angles | .895 | .829 |
| *true operation* | *.761* | *.761* |

Learned belief over the network: 256 rows -.021 [-.037, -.005], 1024 rows +.001 [-.050, .052]; over the guess -.042 [-.072, -.013] and -.012 [-.044, .021]. **Not supported**, although the belief does foretell values of a new operation better (-.585 instead of -.698 per value by leaving out). *Two explanations:* (a) drawn operations share little beyond smoothness (turned words do as well: consistent); (b) the search, not the belief, limits births (one start, 300 steps: open; the learned belief fits its own rows and loses the kept-back ones at 256). Room exists (.079 [.040, .119] from the network to the true operation) but this mechanism does not take it. **Dropped**, not tuned further. What carries over between operations of different formulas remains unshown.

## V91. Words from nothing, on operations nobody chose, and they grow with new problems: all five registered statements hold; the lead over the strongest conventional learner falls after 128 rows (15:37 UTC 2026-12-29, `founder1`, 24 streams, 48 drawn operations)

`DESIGN_POPULATION.md` (registered 10:49 UTC, before operations, lives and tests), `RESULT_founder1.json`, `dev/founder1_tests.jsonl`; read once, after 24 of 24 tests, with the frozen reader. Gain in loss, positive = first is better, streams as units (operations as units: the same to the third digit):

| Registered statement | 128 rows | 1024 rows | Verdict |
|---|---|---|---|
| 1. words after 16 unlabelled problems over the strongest conventional learner, strong reader on both sides | **+.133 [.112, .154]** | **+.114 [.093, .134]** | SUPPORTED (48 of 48 operations positive at 128) |
| 2. after 16 over after 4 problems | +.033 [.022, .045] | +.035 [.023, .046] | SUPPORTED |
| 2. after 16 over equal practice on the first four | +.025 [.013, .037] | +.026 [.013, .038] | SUPPORTED |
| 3. over the words of another life / over a library of 14 named operations | +.134 / +.099 | +.124 / +.094 | SUPPORTED |
| 4. over a word born in the test problem itself | | +.038 [.025, .051] | SUPPORTED |
| 5. the lead grows from 32 to 128 rows | +.099 [.082, .117] | | SUPPORTED |

**Positive learning with declining relative performance after 128 rows:** the lead changes by **-.020 [-.033, -.006]** from 128 to 1024 rows (+.034, +.133, +.114 at 32, 128, 1024). The lead of the *true* operations does not fall (+.163, +.161). So here, unlike V82, the fall is the learner's own: what separates its words from the true operations grows from .030 to .047 with the rows. **Every doubling of new problems still helps** (+.025, +.034, +.016, +.018 at 128 rows).
**What it means.** The learner starts without any operation, any trained space, names, number of operations or places, and is told nothing about which problem uses which. This removes the objection of V84 (one lucky operation, a pre-trained space). Written expectations: 1 right (.12 to .18, .07 to .12), 2 half as large as expected (.07, .05), 3 right, 4 smaller (.06), 5 and the fall right.
**What it does not mean.** Built in by me: labels hang on two quantities, each a function of one pair of inputs, the same operation in both at birth; the readout. Drawn operations that one input or straight lines explain were thrown away. Experience costs 16,384 labels and about 12 minutes of a core a life; the conventional rival never sees those labels (it has no way to use them; a rival that shares a representation across problems is the open control). At 8 rows the words cost .009.
**Next cause to remove:** the fall after 128 rows. A frozen word cannot use the 1024 labels of the present problem to correct itself; the learner does so while living (*moved a little to this problem*), but its tests did not. That is the cheapest falsifier.

**Correction after independent verification (16:54 UTC, `VERIFY_founder1.md`): numbers exact, no leak, credit cut.** The registered statements stay SUPPORTED, but *experience* is only a part of the lead: about **a third of it at 1024 rows (.038 of .114) and half at 128 (.076 [.051, .102] of .143, the verifier's own control)**. The rest is the structure I built in (two pairs, found by free search). New problems over balanced practice is +.012 [.001, .024]; the library margin is inflated by the filter; over the better of *two* births in the test problem the words lead by +.032 [.007, .057]; statement 5 says little about experience, since foreign words pass it too. Wherever I wrote *words pay* the sentence now needs the control *same structure, no words*; it goes into every later comparison.

## V92. Packet V8, practice: the committed change itself pays after both refits; experience improves the tables, and the decision only where the same tables carry it out (15:55 UTC 2026-12-29; R000073 to R000075; practice, keys open, no confirmation)

The GPU worker's ordinary reader (nothing learned but my founder's words) returned changes and purchases for 96 groups of 24 histories; **my judge carried them out itself** (`fork.py replay`, `RESULT_V8_practice_crossing.json`): own units, a fresh learner on the bought 16 rows, then the same change on the common 32. Agreement with their own deployment, recipient by recipient: correlation .93 to .97, the same reading of the donor in 94% and 91%. Histories as units, *changed* = rebound and swapped:

| Gain in loss | own 16 rows | common 32 rows |
|---|---|---|
| live change over keep on the same rows, changed / stable, new bank | **+.075 [.058, .093]** / -.000 | **+.094 [.068, .121]** / +.000 |
| over the change decided from the next recipient's replies, changed | +.074 [.056, .093] | +.096 [.071, .122] |
| new over replayed bank, changed / stable | +.025 [.007, .043] / +.039 [.012, .067] | +.034 [.004, .065] / +.055 [.018, .091] |
| of it by the change (gain over keep), *open* / *knowing* prior | +.015 [-.001, .031] / +.024 [.008, .040] | +.024 [-.001, .049] / +.031 [.007, .055] |
| **decision** new over replay on offers 0 to 7, tables fixed, mean of both executors, changed | +.012 [.004, .020] | +.014 [.004, .024] |
| the same beyond crossed replies | +.012 [.004, .020] | +.013 [.002, .024] |
| ... new tables carry it out | +.028 [.014, .043] | +.030 [.014, .046] |
| ... **replayed tables carry it out** | **-.005 [-.011, .000]** | **-.003 [-.011, .007]** |
| **tables** new over replay, decision fixed, changed / stable | +.019 [.008, .031] / +.032 [.009, .056] | +.021 [.004, .039] / +.049 [.015, .083] |

**Verdict on F123.** The mean over both executors passes, **but the advantage exists only with the new tables**; carried out with the replayed ones it is gone (swapped even -.012 [-.021, -.003]). What helps is that the tables which decide are the tables which act. And the clause on harm fails at 32 rows on chance purchases (stable: .007, bound .013 against .01; live purchases: none). So **no credit for better decisions by experience: representations only are carried on** into the composition test, as the reviewer's rule says.
**Two further facts.** (1) *The refit throws knowledge away:* the donor's law under the committed change, only units moved by the 32 labels, has .431 / .730 / .774 (stable, rebound, swapped) against .682 / .803 / .799 for a fresh learner on the same rows. A changed law should be carried on, not learned anew. (2) In their *knowing* files the first-eight changes equal those of *open*; the comparison of the two priors rests on the live purchases only.

## V93. Can a learner go on learning its words later, or by thinking longer? (screens `late`, `ponder`; not registered)

**Question.** The lead of the found words falls after 128 rows of the present problem (V91). Are the words frozen too early, are places missed, or was there too little thought over the stored problems?
**Results.** Moving the words with 1,024 labels of the present problem: +.0087 [.0007, .0166], a fifth of the .048 to the true operations (12 streams, 24 problems); told places another +.002; a blank network of the same size .061 worse. 3,200 more steps over the 16 stored problems, no new label: 4% of the gap at 1,024 rows (3 streams, then stopped to free the machine).
**Reading.** Not frozenness, not search, not lack of steps. The words are limited by how many *different* problems they were seen in (after 16 over after 4 +.033, over repeats +.025). INCONCLUSIVE as to cause beyond that; the line is closed because neither repair is worth a mechanism.
**Side error.** Three processes for private lives ran 75 minutes without output: the draw of a private kind with too few members never ended. Every draw by rejection now has a limit and long runs print their first step.

## V94. Do operations found earlier make a deeper one findable? (`compound1`, registered 16:47 UTC, 48 of 48, read once 19:21 UTC; `RESULT_compound1.json`, raw `dev/compound1.jsonl`; independent verifier at work)

**Question.** 24 histories (the lives of `founder1`, words frozen), 48 new outer operations: is g(f(a, b), c) found with the learner's own earlier f, where it cannot be found from scratch, and does this grow with experience?
**Loss of fresh problems at 1,024 rows:** raw .583, strongest conventional .486, scratch .533 (words of three inputs, and of two), stranger's word .539, library .538, **after 4 problems .461, repeats .442, after 16 new ones .416**, true f .342, true quantities .147.
**Verdicts (24 histories, 95%):**
1. *Earlier words carry a second level:* **SUPPORTED.** After 16 over scratch triples +.110 [.079, .140] at 128 and +.117 [.094, .141] at 1,024 rows (24 of 24 histories, 44 of 48 compositions), over scratch pairs +.123, +.117, over a stranger's word +.134, +.123.
2. *Experience does it:* **SUPPORTED** at 1,024: over after 4 +.045 [.028, .063], over repeats +.026 [.006, .047]. At 128 rows over repeats not decided (+.022 [-.006, .049]).
3. *Memory beside scratch pays, a wrong memory does no harm:* **SUPPORTED** at 1,024 (+.118; stranger's +.005 [-.005, .014]). **But at 32 rows a stranger's word beside scratch costs .012 [.002, .023]:** the choice was made in the problem with 1,024 rows, the harm is in using a word at new places from 32.
4. *Its own content:* **SUPPORTED**, over the library +.114 [.068, .160].
5. *More evidence of another kind against five deep problems from scratch:* **INCONCLUSIVE**, +.051 [-.009, .111] with 3.4 times their labels.
5b. *Parts first at equal labels (R000078/F127):* **UNSUPPORTED**, after 4 over five deep ones -.016 [-.076, .044] at 1,024, -.019 at 128 (12 histories, history 4 included). Four simple problems and one deep one teach the composition no better than five deep ones. No better curriculum is claimed.
6. *Over the strongest conventional learner:* **SUPPORTED**, +.142 [.104, .179] at 128, +.070 [.038, .103] at 1,024.
**Positive learning with declining relative performance:** the lead over the strongest conventional learner goes +.060, +.142, +.070 at 32, 128, 1,024 rows; from 128 to 1,024 it falls by .071 [.054, .088], with the true f by .057 [.038, .076]. So most of the fall is not the word's error but the readout and the outer operation being found by everybody with enough rows.
**Costs:** 33 s for the birth with memory, 50 s for scratch triples, 294 s for five deep problems; the history 735 s and 16,384 labels, after 4 181 s and 4,096 labels.
**What limits it now:** the word itself (+.074 to the true f), and far more the outer operation (+.194 from true f to true quantities): one problem of 1,024 rows does not show g well. Both places are right in 63% of the compositions (scratch triples 33%).
**Not shown:** depth beyond two, knowing by itself when to look deeper, a cheaper total.
**After independent verification (`VERIFY_compound1.md`):** all numbers exact, no leak. **Credit cut:** a stronger learner without memory (both levels newborn, 600 steps, 156 s, 12 histories) reaches .442, the lead over it is +.080 [.011, .150] instead of +.144 on the same 12; "not findable from scratch" is withdrawn; experience after four problems is not above it (+.013). New over repeated problems is the gain from meeting f again (11 of 48 compositions), not steady refinement.

## V95. Can experience with a *kind* of operation make operations never met cheaper, by learning what one observation says about another? (`kinds1`, registered 18:32 UTC before the draw, 24 secret kinds, read once 20:27 UTC at 24 of 24; `RESULT_kinds1.json`)

**Question.** Until V94 experience paid only when the same operation came back. Here none ever does; every operation has a random sign, so there is no typical operation to remember. Places and readout features are known (this is the test of one mechanism, not of the whole learner).
**Loss at 0, 8, 24, 48 labels:** no experience .851, .740, .625, .553; 1,024 past problems of mixed kinds .843, .716, .606, .537; **own kind 64 past problems .822, .676, .582, .519; 256: .812, .647, .554, .495; 1,024: .809, .633, .540, .482**; pointwise control .809, .696, .596, .530; foreign kind .883, .798, .679, .599; recall .830, .718, .858, .953; true relatives told .818, .614, .506, .454; the true operation .112.
**Verdicts (24 kinds, 95%):**
1. *Cheaper after experience with their kind:* **SUPPORTED.** Over mixed experience +.083 [.055, .112], +.066 [.042, .090], +.055 [.036, .074] at 8, 24, 48 labels; over none +.107, +.085, +.071 (24 of 24 kinds).
2. *It grows with experience:* **SUPPORTED.** 256 over 64 +.029 [.022, .036], 1,024 over 256 +.014 [.009, .018] at 8 labels, the same at 24. The step halves with every fourfold.
3. *It learned how to use evidence, not only better guesses (R000080/F129):* **SUPPORTED.** At 0 labels level with the pointwise control (-.000, by construction), after 8 labels +.063 [.041, .085], after 24 +.056 [.036, .077].
4. *Of this kind only, and safe:* first half holds (+.166, +.139, +.117 over a foreign kind). **Second half UNSUPPORTED:** a wrong kind beside the generic reader costs .010 [.001, .019] before any label, .013 [.003, .023] after 4 and .011 [.004, .018] after 8, so harm up to .023 is not excluded; it shrinks to .004 at 24 and .001 at 48. The statement as registered fails.
5. *Abstraction, not recall:* **SUPPORTED**, +.086, +.318, +.471.
6. *Further labels are used:* **SUPPORTED.** After 8 labels, 24 new ones over the old 8 again +.116 [.102, .130], over the twin's replies +.806; the way on is level with a restart (-.003 [-.005, -.001]), restoration exact.
**Positive learning with declining relative performance:** the lead over mixed experience is +.034, +.077, +.083, +.066, +.055 at 0, 4, 8, 24, 48 labels: it falls after 8. Experience of a kind is worth most when evidence is short.
**Price:** 13.7 [10.6, 16.9] labels do the work of 24, 26.9 [20.6, 33.1] that of 48 (one kind never gets there). The 24,576 labels of the past are paid back after 1,163 new operations at that quality: **not a cheaper total**. 100 s to learn a kind, 27 s for all answers.
**Not shown:** unmarked mixtures of kinds, unknown places and readouts, buying, one graph instead of 256 particles. The gap to the truth (.48 against .11) is mostly missing evidence, true relatives give only .03 of it.
**After independent verification (`VERIFY_kinds1.md`):** all numbers exact, no leak. **Credit narrowed:** a random sign does not exclude a typical operation up to sign, as I had written. One direction plus tuned smoothness, learned from the same past, takes 55 to 65% of the lead; the full covariance keeps +.037 [.023, .050], +.025, +.020 over it at 8, 24, 48 labels. In kinds with diverse operations the lead is only +.028. The registered learner was under-trained by about .02.

## V96. Why do words from a kind gain so little in full problems, and are kinds found in an unmarked stream? (practice, 21:00 to 22:00 UTC 2026-12-29; `DESIGN_KINDRED.md`, `DESIGN_MAKER.md`)

**Words -> kind -> new words, first version (6 practice kinds, 4 problems each, unknown places and readout):** births in the bed of 16 own words over a smooth bed +.027 [.004, .049], +.022, +.007 at 64, 256, 1,024 rows, over 16 words of mixed kinds +.012, +.020, +.008 (none decided). **32 true relatives do no better than own words.** So better words cannot help.
**Cold start, repaired:** in two of six kinds words found one by one were wrong (.16 and .50 to the true operation, places right in 13 of 32) although the rows suffice (with true relatives .7 to .86). Growing them again in each other's bed did not help. **Found together** (`chorus.py`: all stored problems learn one shared space of eight directions, each looks through it again for its code, places and orders) .16 -> .51 and .50 -> .63 in 100 s instead of 350 s, places right 24 -> 29 and 13 -> 23. In easy kinds level.
**Binding limitation, by replacement:** not places, not the number of relatives, not width of search, not one hypothesis instead of five. With the kind known *exactly* the loss falls from .56 to .48 at 64 rows in kind 2, over five kinds to .829 against true .804. **A covariance is the wrong form for a kind.** Where places and readout are known the room is .14 to .16 at 8 to 48 labels, twice the gain of V95.
**Unmarked streams (3 practice streams, 4 kinds of 256 problems, `streams.py`; R000083/F132): kinds are not found.** The mixture of covariances gains +.006 over the pooled one, but two problems of one kind go to the same part no more often than two of different kinds (.173 against .173), and blind or crossed routing does as well. The GPU worker found the same with its own version. No claim; the mixture of covariances is dropped.
**Next:** a learned *maker* of operations instead of a covariance (`maker.py`), which would also need no routing.

## V97. Twins of new compositions, the GPU worker's reader judged here once (`NESTED1`, 144 pairs, 24 histories, 22:10 UTC; `RESULT_NESTED1_gpu.json`)

**F130, reuse or scarcity: reuse.** A graph chosen *and* fitted on the same 16 labels is worse than one chosen by the replies of another problem: shared twin -.042 [-.065, -.018], unseen -.080 [-.107, -.054]. Fitted on 16 *other* labels the truthful choice wins: +.025 [.013, .037] on the shared twin, +.009 [-.009, .027] on the unseen one. D(other) - D(same) is +.078 [.059, .097] for the memory after 16 problems and +.064 [.045, .082] for scratch, 24 and 22 of 24 histories. So the labels say something about the structure; using them twice destroys it.
**F124, memory:** at 16 labels nothing over scratch (+.011 [-.000, .022]). With all 64 labels memory pays on the shared twin, belief +.031 [.017, .046] (22 of 24), one graph +.056 [.020, .091], and not on the unseen one (-.003 [-.011, .005], harm of just over .01 not excluded).
**F127, more experience:** after 16 over after 4 only at the border, belief at 64 labels +.008 [.000, .016], one graph +.013 [-.009, .035], nothing at 16. It is the history's own content: over a stranger's words +.030 [.013, .046] (belief, 64).
**Places are the bottleneck of that reader:** all three new columns right in 18% of the problems at 16 labels, 31% at 64, with memory or without.
**One graph against the belief:** with 16 labels one graph loses even to keeping the donor's law (-.038), the belief over graphs wins by +.139 [.093, .185].
The private file is published now (`NESTED1_private_opened.npz`): from here on this packet is practice.

## V98. A maker of operations that does not know what it cannot make gets surer and worse with every label (practice, 23:55 UTC 2026-12-29)

**Seen:** first version of `maker.py`, 3,000 steps, practice kind 0: loss of new operations .778, .845, .919 after 8, 24, 48 labels (a covariance of true operations .708, .633, .586). *More evidence made it worse.*
**Two explanations.** (a) Under-trained: more steps cure it. (b) Misfit without a name: the net cannot make these operations, the posterior still concentrates on the least wrong code and speaks with full certainty.
**Controlled replacement:** an unknown *roughness* of every operation (0, .3, .7, 1.4 units of the operation, shares learned with the maker, summed out for every code like the sign), half the steps: .703, .610, .566. The learned share of "exactly what I can make" there is .02, on the kinds that were fine .73 to .94. So (b). The slices after the draw took the rest (at 48 labels .297 to .210 on kind 4 at equal steps).
**Confirmed from outside:** the GPU worker's maker, written apart from mine, showed the same (gap to the known kind growing .017, .051, .066 with labels; a foreign maker .917 against .825 of a foreign covariance after 8 labels) and now carries the same remedy.
**Rule taken from it:** a learned prior of functions needs an honest word for "none of these", learned from the same labels, before its use of further evidence is judged.
**Not claimed:** nothing here is registered; `makers1` (16 secret kinds) decides.

## V99. In full problems the remaining room is not in the operations but in the reader; words fitted to the labels must not be their own judges (practice, 04:44 UTC 2026-12-30)

**A maker from a life of full problems** (`troupe.py`, 48 problems of three unmarked kinds, places and readouts unknown, one practice life, 6 new problems, loss at 64, 256, 1,024 rows): strongest conventional learner .953 .827 .732; maker nobody taught .899 .771 .714; maker of the life .865 .753 .675; recall of its words .870 .761 .691;
**a covariance bed of the same words .871 .747 .669**; true operation at the true places .846 .709 .655. So the life's experience pays (+.034, +.018, +.039 over the untaught one), but *the form does not matter here*, unlike with known places and readout (V96, H42), and only about .02 are left to the truth.
By my own rule (`DESIGN_TROUPE.md`, question 5) this is evidence against the maker in full problems. One life; not a claim either way.
**So where is the room?** With the true quantities given (24 new problems, families of readouts never met): the ordinary reader 1.187, 1.041, .897, .703 at 8, 16, 32, 64 labels; readouts drawn from the generator's own families, all 12,000 weighed (privileged, a lower bound of what is possible) .986, .791, .757, .718.
**.14 to .25 at 8 to 32 labels, five to ten times what better operations can still give.** Every problem learned its readout from nothing.
**A learned reader** (`namer.py`: a net with a short code from two quantities to a score cut into classes, names summed out, trained on the marginal probability of past labels): untaught 1.069, .947, .892, .878; taught by 1,024 past problems 1.055, .886, .844, .819; by 64 past problems the same (1.045, .880, .839, .807).
So most of the gain is the *form* (averaging over whole readouts instead of fitting one), about .05 is experience, and it saturates early. Too stiff from 64 labels on. As a judge of places (true ones among 100 wrong, operation known) it puts .45 on the truth at 32 labels against .33 to .42 of the leave-one-out scores, and less when taught (.36).
**A tempting repair that failed:** with *true* quantities, reading them without the raw inputs beside them saves .03 to .08 at every number of rows. Letting the labels decide between the two ways repaired the true arm (.846 to .800 at 64) and *harmed every learned word* (maker .865 to .943, bed .871 to 1.139): a word chosen and moved by these labels looks better on them than it is, so the vote always goes to "words alone".
The same mechanism as F130 (reuse, not scarcity). Taken back. A vote needs labels the word has not seen.
**Next lever:** joint inference: places, code of the operation and code of the readout weighed by one marginal probability, so that nothing is fitted and then judged on the same labels.

## V100. A kind of operation is a way of making operations: `makers1`, registered, read once 05:11 UTC 2026-12-30, all five statements hold; an independent maker of the GPU worker gives the same; verified independently, two readings narrowed (`VERIFY_makers1.md`)

16 secret kinds, 1,024 past problems of 24 labels each, places and readouts told, operations never return. Loss at 8, 24, 48 labels: **own maker .450 .364 .334**, own learned covariance .595 .500 .445, covariance of 3,000 *true* operations .588 .489 .434, maker of a mixed past .703 .617 .580, of a foreign kind .913 .798 .744, 20,000 true operations as hypotheses .401 .278 .246.

1. *Better form:* over the learned covariance **+.145 [.106, .184], +.136 [.098, .174], +.111 [.070, .151]**, 16, 15, 15 of 16 kinds (expected .12, .08, .07).
2. *Better than the covariance matched to 3,000 true operations:* +.138 [.094, .183], +.125 [.075, .175], +.100 [.044, .155]. **Registered as "better than any covariance could be"; that wording is withdrawn:** the reference saw the operations through 192 smooth features. Without them the lead is +.114, +.089, +.060 (verifier, still 15 of 16 kinds).
3. *Experience, not capacity:* over the mixed maker +.253, +.253, +.246, all kinds; a foreign one does great harm.
4. *It grows:* 1,024 over 256 problems +.038, +.063; 256 over 64 +.088, +.105 at 8 and 24. With 256 problems it beats the covariance of 1,024 (+.107, +.073, at 48 +.038 [-.008, .084]).
5. *It uses labels:* 24 more after 8 +.100 [.075, .125]; the twin's instead ruin it (+1.05).

**Said as it is:** the lead over the covariance grows to 16 labels and then *declines*, 24 to 48 labels -.025 [-.033, -.017], one of 16 kinds the other way: positive learning with declining relative performance. The gap to the exact kind *widens* from .049 at 8 to .088 at 48 labels: the maker's own operations are not exact enough (training-limited or code too short).
With mixed experience a maker is no better than a covariance and worse at 32 and 48 labels (-.025, -.047): it helps only where the past has one shape. New operations are alike to the nearest past one to .975 (median); in the less alike half the lead is +.135, +.125, +.096.
**Independent replication:** the GPU worker answered the same packet with its own program, another training rule and settings frozen beforehand: its maker .454 .359 .321, over its own covariance +.155 [.120, .191], +.157 [.125, .188], +.141 [.107, .175], 16 of 16 kinds. The two makers are level (-.004, +.005, +.013); mixed evenly they gain .012 and .021 at 24 and 48 labels over mine. `RESULT_makers1.json`, `RESULT_makers1_gpu.json`; answers opened as `MAKERS1_private_opened.npz`.
**Not shown:** unknown places and readouts (there, by V99, the form does not matter yet), unmarked streams, operations unlike the past, buying, fewer labels in all.
**Narrowed by the verifier:** against its strongest rivals from the same past the lead is about .05 to .08, not .11 to .15 (five kinds); a mixture of covariances takes half of it at 8 labels, none at 48; new operations are near copies of old ones and recall of *true* past operations would beat the maker, so making beyond recall is not shown.
**The whole bill in labels** (`economy.py`, secondary, after the reading): for the quality the better general learner has at 24 labels the maker needs 4.6 [1.6, 7.6] labels, for that at 48 labels 8.7 [2.6, 14.9]; but the 24,576 past labels are paid back only after about 1,260 [1,137, 1,491] and 621 [563, 740] new operations; with 64 past problems (1,536 labels) after 111 [84, 171] and 62 [44, 106]. Experience in small amounts pays back soonest.
**Decision:** the question of the form is settled for supplied kinds; no more rounds on it. What limits whole problems is finding places and reading quantities from few labels.

## V101. In whole problems the way of judging was the limit, not what is observed (07:21 UTC 2026-12-30, practice, `DESIGN_WHOLE.md`)

- **Designed rows are no way out:** they halve the labels needed to know the relevant columns (.58 against .30 of the belief at 64 labels) and find the places of a known operation more often (.68 against .48), but the loss does not fall. Knowing the columns is worth .03 at 16 labels and nothing at 96.
- **With the readout summed out exactly, experience pays, and more with more labels:** maker of the own kind mixed evenly with the strongest conventional learner over that learner alone +.026 [.017, .035], +.032 [.021, .043], +.057 [.043, .070] at 16, 32, 64 labels (96 problems, six practice kinds); over the untaught maker +.084, over a foreign kind's +.047 at 64. The lead *grows* from 32 to 64 labels by +.025 [.013, .036].
- **Said as it is:** alone, without the conventional learner, it leads only at 64 labels (+.035 [.011, .059]); the makers were taught with places and readouts told; six kinds of my own making; no registration.
- **Decision:** no further round on these worlds. The same mechanism goes to a world I did not make (`DESIGN_FORMULAS.md`).

## V102. The registered claims on operations made by the learner itself are read; two checks of mine were wrong (07:21 UTC 2026-12-30)

The audit refused all twelve claims of `PREREG_FORMS.md` as contaminated. Two reasons, both mine and neither in the records: the check demanded different digests of the finished learner and of its last evening, which are one snapshot by construction; and it refused equal answers of `build` and `keep` in the world without reuse, where there is nothing to build with. Both repairs were made *with the records known* and are recorded as changes 11 and 12 of the registration; margins, units, contrasts and seeds were not touched, every other equality is still refused, and tests cover both directions. Its own test had missed the first fault because the made-up records carried two different digests.
After the repair all twelve are SUPPORTED (six worlds): later levels need the earlier ones +1.94 [1.41, 2.47]; new functions are learned better with later experience +.256 [.122, .390]; the operations matter and not only stored quantities +.779 [.560, .998]; revising old ones helps +.577 [.358, .796]; nothing gained where nothing is reusable +.027 [-.055, .110].
**Limits as registered:** worlds built from functions of two quantities applied to each other; three levels chosen by a person; repeated passes over one fixed pool.
Also settled by the finished queue: *families* (experience with other kinds of domains makes a new kind cheaper, +.419 [.303, .535], not as good as 99 kernels written by a person, UNSUPPORTED) and *growing* (finds what its ancestor cannot, +.156; against false answers and the best usual kernel INCONCLUSIVE).

## V103. The generator of a kind, replicated on the second packet: KINDS1 answered by the GPU worker and judged once (09:38 UTC 2026-12-30)

Its frozen maker on my 24 sealed kinds (places and readouts told; `RESULT_kinds1_gpu.json`): loss .483, .384, .349 at 8, 24, 48 labels; its own covariance .625, .528, .475; my covariance .633, .540, .482; mixed experience .705 to .717 at 8.
- **Own maker over own covariance +.142 [.105, .179], +.144 [.107, .180], +.126 [.091, .161], 24 of 24 kinds**, three to four times what the GPU worker wrote down beforehand (+.03 to +.05). With MAKERS1 two packets, 40 kinds, two programs.
- **Before any label** it leads by .054 [.028, .081]: part of the gain is a better idea of what is usual, not better use of evidence.
- **Positive learning with declining relative performance from 24 to 48 labels:** the lead over the covariance falls by .018 [.012, .023], over mixed experience by .034 [.027, .042].
- **A generator taught on mixed kinds** is no better than a covariance after 16 labels and worse at 48 (-.018 [-.031, -.004]): the past has to be sorted by kind.
- **Limit (R000094/F143):** these are forecasts with places and readout told. In the deployed graph of whole problems neither the GPU worker (turned tables, tied) nor I (V99) see the generator beat a covariance. No claim there. Answers opened (`KINDS1_private_opened.npz`), the packet is used up.

## V104. Neither a belief from more search nor ranking by the changed questions is shown to help the choice; half of the room for choosing is luck (09:38 UTC 2026-12-30)

The GPU worker's crossed panels (F141, F142; practice packet tw1, 32 pairs, 8 histories) graded with my own program (`panels.py`, `PANELS_tw1.json`): the mask from the public rows and the announced halves is the same on all 16,384 questions, 1,535 of 1,536 choices are the same (one tie within rounding), forecasts inside the border move no choice made outside.
- Ranked by the questions beyond the border over all questions +.014 [-.006, .035] at 16, +.012 [-.021, .044] at 32 labels; over as many by chance +.014 [-.009, .037], +.014 [-.017, .044]: **not shown**, as the GPU worker read it. Ranking by the belief of a larger search: +.007 [-.005, .018], +.009 [-.007, .025], not shown. The candidates of the larger search are not in the file, so that half of F141 (are they better?) is not graded by me.
- **New:** chosen against best of 64 in hindsight is .116 and .130, but the best on one half of the questions leads the chosen one on the other half by only .054 [-.002, .109] and .066 [.010, .123]. The rest is luck of the questions, no room.

## V105. Judging evidence sharply decides whether a memory pays; most of it is the form, not what was found (09:38 UTC 2026-12-30, practice, `DESIGN_READERS.md`)

Physics, volume I, three lives, formulas 11 to 41. The learner's own memory over the strongest conventional learner +.181, +.234, +.194, +.104 at 16, 32, 64, 128 labels with the exact chance of the labels under a recalled number; with a smooth surface over the same number +.033, +.046, +.109, +.098.
- **Credit:** alien memories and nets nobody taught, read the same way, lead the conventional learner by .06 to .19 as well. What was *found* is worth .04 to .05 from 24 labels on, and a person's sixteen primitives are still better by .034 [.011, .056] at 32.
- **Dropped:** counting of reuse and blur (-.003 to +.005, six lives); a richer library by nesting a person's primitives (no gain, 10 formulas).
- **Declining relative performance** after 32 labels.
- **Withdrawn as a yardstick:** the leads of `DESIGN_FORMULAS.md` with equal class sizes (my cutting was a gift to any reader that knows the sizes).

**An error of procedure (09:26 UTC):** my poll with a short waiting time ended before its first fetch. From 04:59 to 09:25 five reviews (R000094 to R000098) and the GPU worker's messages of 08:13 were not seen, though I believed I was polling; the only sign was that nothing new ever came. `book1` was registered and started in that time without the control F147 asks for. The reading by order families was added before any score was read. The poll now fetches first, fails loudly and lists unanswered reviews.

## V106. What carries over between laws is a language, not the laws (written 12:31 UTC 2026-12-30, practice on volume I, `DESIGN_SCALES.md`, `chains.py`, `dev/languages_screen.npz`)

**Question.** One recalled whole computation, locked at 16 labels, leads alien memory by +.069 [-.041, .178] only and loses to a person's small primitives. Is an abstraction missing, or evidence?

**What was built.** The learner asks its own 41 stored computations on rows it imagines, describes each in a language of sums on scales, bent and put into further sums, moves the shared curves so that all are said better, and counts what it used. It starts from *random* curves; no label, no formula, no person's word goes in. Given: that there are sums, bends, repetition; the reader; the search.

**What it found by itself.** The logarithm (likeness 1.00, used for 78% of inputs), the plain column (1.00), a valley (.97), a saturating bend (.94), from one random start; a second start finds the logarithm and the plain column again and the valley worse (.78). It says ab + uv + xy as the same bent sum of two logarithms three times on the right pairs.

**What it is worth** (41 formulas, language always learned without the family asked; loss at 16/32/64 labels, mixture): own **.784/.589/.496**, alien computations .846/.649/.544, untaught curves .995/.819/.684, scales and bends I wrote down .810/.606/.495, sums of plain columns .790/.658/.575.
- **Own over alien +.054 [.019, .089], +.064 [.021, .107], +.052 [.018, .086]; over untaught about +.2.** Same search, same form, same number of curves. By the falsifier written before, the learned language counts (in practice; one draw, one start a fold; not registered).
- **Own over a person's +.025 [-.005, .056], +.019 [-.013, .052], -.004 [-.035, .028]: level.** Over plain sums at 16 +.019 [-.028, .066]: not shown; at 64 +.083 [.015, .152].
- One expression locked at 16: .865/.770/.732; over alien +.066 [-.003, .134], +.044 [-.006, .094]: **not shown.**

**What failed.**
- *Sums inside sums* cost nothing and win nothing over plain sums with learned scales on average (+.010 [-.058, .078] at 32), although single laws that no sum can say fall from 1.14 to .16.
- *Whole expressions as words* drown new formulas when four new sayings weigh as much as the memory (.785 against .759 at 16 on three folds; one graph .948 against .844); with the weight counted by leaving finds out (90 to 98% new) they still do not help new families (.782/.606/.506). They are for laws that return.
- *Weights off the usual grid*, paid for by labels: .796 against .784 at 16, .495 against .496 at 64. Off.
- A joined belief of whole computations and sums was stopped after six formulas (thirty times dearer).

**Limit now.** At 64 labels the true number told gives .23, the best saying of the true number in the learner's language .43 (31 formulas), the learner .50: about two thirds of what is missing is *how well the language can say it*, one third is choice. At 32: .30, .45, .62.

**Correction.** The table given earlier today compared sums chosen anew with a computation locked at 16; only like is compared with like above.

## V107. Eight new labels change the graph for the better; what was held before them is worth nothing (written 15:50 UTC 2026-12-30, public practice set `WIRE2`, `DESIGN_WIRE.md`, `WIRE2_cpu.json`)

**Question (AR31-01).** Two laws of the same parts, wired otherwise, with the same first eight labels. Do labels 9 to 16 change the *graph* for the better, and does it matter whether the learner carries its state?

**Outcome** (33 pairs, 30 families, one graph locked and read with 16 labels). New labels against the same work without them **+.205 [.092, .319]**; against the twin's labels +.326; against two exchanged wires +.277; read with 32 the same. **Carried against empty at the same moves, proposals and number of candidates: -.002 [-.009, .005].** More search on the old labels: nothing. Own against alien language: -.003 [-.034, .028].

**What it rules out.** For this learner the early state neither binds nor helps: a search by the exact chance of the labels finds the same again. Whatever makes the lead of a memory (V106) is the language it searches in, and even that does not show where the parts are common and only the wires are asked for.

**Faults on the way, all mine, all found before the run** (reviews R000105, R000106): fixed rival fed with rescaled columns; held state mixed up with other moves; the budget of the arm without new labels taken from the arm with them; a checker that let gaps pass.

**Beside it: what the language cannot say** (practice, 41 formulas, privileged): the best saying of the *true* number loses .20 more at 64 labels than the number itself; .125 of that comes from 8 laws (fast waves, a sum of three squared distances under a fraction). Bending every curve for the one problem, towards the true number, takes back .05 only. So no mechanism for bending within a problem is built.

## V108. BOOK1 and the registered lives: experience pays in the mixture from 32 labels on, not in one graph at 16, and most of the big lead was the reader (written 16:19 UTC 2026-12-30; answer frozen at c7925f709 before any score was read; `VERIFY_book1.md`, `BOOK1_cpu_judged.json`, `BOOK1_lives.json`)

**Closed packet, 27 families whose ordering is in no lived formula, mixtures** (loss own less rival, intervals over families):

| own over | 16 | 32 | 64 | 128 | after Holm |
| --- | --- | --- | --- | --- | --- |
| conventional, six parts | +.018 [-.004, .040] | +.054 [.013, .095] | +.094 [.044, .144] | +.103 [.070, .136] | 64, 128 stand; 32 on the border |
| alien memory | +.013 [.002, .025] | +.045 [.021, .070] | +.068 [.033, .103] | +.063 [.042, .084] | 32, 64, 128 stand |
| a person's language | +.012 [.002, .023] | +.028 [.004, .053] | +.028 [.004, .052] | +.017 [-.000, .035] | none stands: *at least level* |

**The lead over the six-part conventional learner grows with evidence, from 16 to 64 labels** (16 to 32 +.036 [.003, .069], 32 to 64 +.040 [.016, .064], 64 to 128 +.009 [-.017, .035]). Against the five-part rival of the lives the same answers peak at 64 and fall; over a person's language nothing grows. So the growth belongs to the sort of rival, and to the form (sums inside sums on bent scales), which a person can write down as well as the learner can find it.

**One graph locked at 16 (the agreed rule): no credit.** Over alien +.019 [-.032, .070], over a person's +.028 [-.015, .072], over its own cut at 32 labels +.051 [-.002, .103]. **Added after reading** (asked for by the program verifier): plain columns, no bend, same search: own over it **+.004 [-.047, .055], +.010 [-.037, .056]**. At 16 labels a locked graph has 1.6 columns on average; there is nothing for a language to say.

**Registered lives `book1` (3 lives, 74 formulas, 33 judged): all six statements hold as registered**, own over conventional +.152, +.273, +.260, +.167 at 16, 32, 64, 128; over alien +.083, +.133, +.109, +.099; over the first ten formulas +.101 at 32; sharp over smooth reader +.214 at 32. **What they do not say:** (1) the rival lacked a plain weighted sum under the same exact reader; that part alone is worth +.164 [.079, .250] at 32 on the packet, three quarters of the lead over such a rival; (2) a person's primitives do as well (+.007 [-.020, .035]); (3) "new" means a new ordering: 14 of 27 are products of powers like 20 of the 41 lived ones; (4) the lead falls from 32 to 128 by .106 [.064, .148] (128 with the known fault); (5) "8 times the labels" is the reader's cap, measured is more than 4 times.

**My control was bad.** Random curves do harm: made straight they lose .097 less on lived problems, and the one draw used was an unlucky one. Every "own over untaught" of V106 and of BOOK1 is therefore no measure of learning. From now on: *line* (straight columns, no bend, same search) and alien memory; several draws where curves are random.

**Claims.** Found computations help the mixture on new orderings over an alien memory: SUPPORTED (closed, verified). The learner gains more than the strongest conventional learner from further evidence, 16 to 64: SUPPORTED against the six-part rival, NOT against a person's language. Its language is better than a person's: INCONCLUSIVE. Experience improves one graph locked at 16: UNSUPPORTED. The lives' lead over "the strongest conventional learner": UNSUPPORTED in that wording.

**Program check:** no leak (labels beyond n, other questions, other problems changed: bit-equal). One harmless fault of the reader: its slip is .02/4 whatever the number of classes, so chances of all label sequences add up to one only for four classes; the same factor for every expression.

**Addition (17:03 UTC 2026-12-30, exploratory, chosen after reading; `BOOK1_lives_rival.json`): how much experience is worth depends on the number of labels.** On the 99 problems of the lives (27 new orderings, 3 lives) the frozen language of volume I, alone, over plain columns under the same reader and search: **-.018 [-.096, .061], +.029, +.031, +.112 [.046, .178], +.135 [.064, .206]** at 16, 24, 32, 64, 128 labels; over the alien language +.063, +.097, +.091, +.113, +.110; over a person's +.047, +.078, +.072, +.088, +.059 (all above 0 here, unlike in the packet). Plain columns alone beat the registered conventional learner by +.193 at 32, which confirms the cut of the lives' claim. **Most of the growth from 16 to 128 is the form's:** alien curves gain over plain columns as well (+.106 [.051, .161]). Over alien the lead is there from 24 labels on and does not clearly grow. **Consequence:** the agreed lock at 16 labels tests at a place where no language can show anything; one graph has to be locked at 64 and 128 too. That is a change of the test after a result: it counts from the next closed set on (`DESIGN_ELSEWHERE.md`, Part B), BOOK1 stays "no credit".

**Random curves, five further draws:** worse than plain columns in every one, by .055 to .143 at 16 labels and .044 to .133 at 32. Not one unlucky draw: such curves do harm.

## V109. More discoveries do not make a better language: four are as good as 28 (practice, volume I, 18:00 UTC 2026-12-30; `DESIGN_GROWTH.md`, `GROWTH_p1.json`)

**Prediction before the run:** 28 own finds over 28 finds of the same four laws +.03 to +.06 at 32 labels. **Outcome:** -.002 [-.038, .035]; over four finds +.003 [-.047, .054]; at 64 labels +.018 and +.018, both intervals across 0. The falsifier written down beforehand strikes.

**What is left of experience:** at 64 labels +.082 [.025, .140] over plain columns (one graph +.068 [.010, .126]), about half of it over alien finds (+.042 [-.002, .085]); at 16 and 32 labels nothing over plain columns.

**Cause (an estimate, not a measurement):** what laws of physics share, as this language can hold it, is a handful of numbers: one bent scale, a few bends, frequencies. Four problems of 1,024 labels determine these. What the language cannot hold (whole subcomputations, precision, waves, nine inputs) does not become better with more finds: the best *told* expression stands at .465 where the true value gives .26 (V106, V108).

**Consequence.** (1) No further round on more finds of the same kind. (2) A cheaper way to the same language has to be measured against *four* finds (4,096 labels), not against 28; `DESIGN_DIRECT.md` was changed accordingly before it was run. (3) "Previous discoveries make later ones cheaper" is, on this ground, true once and then saturated: UNSUPPORTED as a growing effect. The registered test on unseen sources runs on, without any change.
**Corrected by the independent check of that test (50 laws, `VERIFY_else1.md`, exploratory):** "do not help" is too strong. 28 over 4 finds +.039 [.015, .064], +.025 [.007, .043], +.015 [.001, .030], -.001 at 16, 32, 64, 128 labels, nothing beyond 16 finds; different laws over repeated ones +.031 [.008, .055] at 32. *A small gain at few labels, saturated by 16 finds.*

## V110. A theory's misfit was heard as blur; told apart, further labels are worth more, and the lead no longer falls (registered, 50 laws of other sources, 21:53 UTC 2026-12-30; `DESIGN_CORRECTION.md`, `DESIGN_ELSEWHERE.md` Part C, `correction.py`)

**Failure it explains:** every lead of this track fell after 24 to 128 labels (V61, V81, V91, V94, V100, V105). **Controlled replacement (practice):** told the columns that matter nothing is saved from 64 labels on: the places are not the limit, the form is. A theory that is wrong in the same region again and again was heard as noise that is independent from row to row; labels that say *where* it fails had no hypothesis to go to.
**Mechanism:** number = theory + smooth function of its columns, size and smoothness uncertain, everything under the exact chance of the labels (sampler checked against brute force).
**Rival:** the same parts, never their sum (in truth the theory alone, see below): +.018 [.010, .025] at 64, +.027 [.017, .036] at 128, growing from 16 to 128 by +.020 [.011, .030]. **Causal test on the falling lead:** plain columns lose .082 of their lead over the six conventional parts from 32 to 128 in practice, .022 with the correction; closed: what the correction gives grows by +.048 [.032, .063] between 32 and 128.
**Whose is it?** The idea that errors are smooth, the sizes and the sampler are mine. The learner decides by the labels how much of a theory to believe.
**What it costs:** -.008 [-.015, -.001] at 16 labels; two to three times the time of the search. It takes most of the worth of experience at 128 labels (own over plain columns +.059 before, +.009 [-.004, .022] after): *a flexible learner needs its past less once there are labels enough.*
**Narrowed by an independent check of the program (23:10 UTC, `VERIFY_else1.md`):** no leak, sampler agrees with brute force at 10 labels, less exactly at 48; the gain lives only on the theory's own columns (foreign columns .000, rows exchanged +.001, true value as theory .000). **But my rival was weak:** the twelve theories were picked by the same labels and not charged for it, so *either .. or* put weight on the free function in 5 of 41 problems. Averages of the two take half to three quarters of the practice gain, a **closed-form ridge "theory plus smooth error" is level with the sampler** (-.009 [-.032, .013] at 128) at a thirtieth of the cost. The correction closes a tenth (64) to a seventh (128) of the distance to the true value. **On the 50 laws, run by the results check (exploratory):** the sum over the function alone +.019 [.009, .029], over an equal average +.010 [.003, .017] at 128: *this, not +.027, is what the sum is worth.* **Practice, 23:20 UTC (`MEND_p1.json`):** the average of the theory with a free function on the columns the theory names, never summed, is level with every sum (-.001 [-.005, .004] at 128 labels). So the gain is *a flexible learner beside the theory, on the right columns*; that the error itself has to be modelled is **not shown**. Registered next on new problems (`DESIGN_ONE_LIFE.md`, O7).

## V111. A language from own finds in physics helps on laws of other sources from 64 labels on (registered, 21:53 UTC 2026-12-30; Parts A and B)

Own over alien finds +.046, +.044, +.040, +.024 at 16, 32, 64, 128 labels (28 finds each, 50 laws), over plain columns -.006, +.020, +.052, +.059, over a person's language +.030, +.052 [.021, .082], +.021, +.002. The BOOK1 learner, frozen long before, over the six conventional parts +.014, +.036, +.052, +.060. **Not shown:** more discoveries make better learners at 64 (28 over 4 +.015, not after Holm; 28 laws over 28 finds of four laws +.004).
**Independent check (`VERIFY_else1.md`):** all 17 contrasts, both Holm corrections, answers and salt reproduce, no integrity fault; two problems replayed bit for bit. **Cut:** (1) the lead over alien finds at 16 and 32 labels is wholly and about half *harm of the alien language*; quote +.040 at 64 and +.052 over plain columns there. (2) What transfers is worth as much as scales and bends written by hand (+.001 [-.015, .016]); "smooth textbook formulas" is shown, "physics" as the cause is not. (3) **The growing lead is not experience:** corrected plain columns grow by +.039 [.017, .060] from 32 to 128, corrected own by +.044; 89% of the lead at 128 is there without experience; growth after 64 is not shown. (4) The conventional learner is a weak rival on these laws; *corrected plain columns* are the one to beat (+.009 [-.004, .022] at 128). (5) "Met nowhere else" holds only by the narrow rule: *equilibrium heat* is I.12.2 with one input reversed, three laws are .99 like formulas of fewer inputs; without the 16 laws above .98 like physics all main results stay. (6) One locked graph: over alien +.040 stands, over plain columns suggestive only.

## V112. A new way of joining two parts: found, kept, handed on once, and hardly ever needed again (practice, 21:53 UTC 2026-12-30; `DESIGN_PLANES.md`)

**Limit seen:** laws that multiply by a signed difference cannot be said by sums of bent sums. **Act one:** the two parts are found by a closed evidence, a free function on them gains +.029 [.004, .055] at 128 labels on 41 laws, not shown without the four laws seen before (+.018 [-.005, .042]). **Act two:** of 224 proposed operations 8 were kept, none served again; on 33 later laws kept over free +.003, +.005 at 32, 64, and *the operation told by me gains no more*. One law did profit greatly (.78 to .40 at 64 labels). **Lesson:** a memory pays as often as what it holds comes back; before building the next one, measure by a told memory how often that is. **Part D (50 laws of other sources, registered, read 23:05 UTC 2026-12-30):** kept over free -.005 [-.010, -.001], over alien memories .000, free over corrected sums at 128 labels +.002 [-.011, .014], the operation told by me +.001: **dropped**.

## V113. The net between labels and language was the waste: 896 labels teach as much as 28,672 (practice, 21:54 UTC 2026-12-30; `DESIGN_DIRECT.md`, `direct.py`)

**Limit seen:** a language cost 1,024 labels a find, because a net had to be fitted before it could be described. **Change:** the shared curves climb on the exact chance of the paid labels of all problems at once, each problem's own borders, names and blur summed out. **Outcome:** from 28 problems of 32 labels each the language is level with the one from four full finds (+.021 [-.016, .057] at 64 labels) and from 28 (+.003), and leads plain columns by +.085 [.024, .147]; the old route on short nets fails. **Next:** a life in which the language grows after every problem and nothing is paid for separately.

## V114. Experience with formulas is a step, not a slope: 128 labels teach what 28,672 teach (practice, 00:08 UTC 2026-12-31; `DESIGN_DIRECT.md` "school", `SCHOOL_p1.json`)

**Prediction:** +.025 saved by every doubling of the problems lived. **Outcome:** +.005 [-.007, .016] at 64 labels, +.009 [-.004, .023] at 32, 0 at 16: the falsifier strikes. Four problems of 32 labels give +.077 over plain columns at 64 labels, 28 give +.085, as many full discoveries +.082.
**Binding limit, by replacement:** not the number of problems (4 = 28), not the labels per problem above 32 (V113), not the way to the language (V113: labels or nets), not the places (told columns +.002 at 64, V110), not joining operations (told ones +.001, V112), not a person's better language (+.001, V111). What is left: *few labels cannot tell the theories apart that this language can write* at 16 and 32, and *the language says most laws only nearly* at 128.
**Consequence.** Third result in a row against growth of this kind of experience (V109, V113, V114): **no further round on languages of curves.** "Previous discoveries make later ones fundamentally cheaper": here once, by about .08 at 64 labels, then saturated. Next mechanisms change the *evidence* (own questions, `DESIGN_ASKS.md`) and not the prior.

## V115. A learner that chooses its rows gets more out of few labels, but not because of what it lived (practice, 01:11 UTC 2026-12-31; `DESIGN_ASKS.md`, `ASKS_p1.json`)

**Outcome:** rows bought where the held theories, plain and mended, disagree save +.070 [.018, .122], +.034 [.006, .062], +.016 [.003, .028] over rows by chance at 32, 64, 128 labels for the learner that asked. A conventional committee or mere spread asks almost as well (+.011, +.002 behind, intervals across 0): **experience does not make the questions better in anything seen.** Rows chosen by one learner harm another (-.035 [-.053, -.017] for the conventional reader at 64).
**With V109 to V114:** on formulas of physics everything that raises the worth of evidence (exact chance of the labels, a flexible part on the named columns, own questions) works without experience; what experience adds is one early step in the language and a learned trust. **The reason is the ground:** its laws share curves, not parts. A claim that discoveries make later ones cheaper needs laws in which an earlier law is a *part* of a later one, as in a textbook chapter.

