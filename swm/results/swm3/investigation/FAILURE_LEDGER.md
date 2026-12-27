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

## V7. Four defects found by the external review R000005 and its falsifiers (2026-12-27)

A trial leaked into the final training of weight-writing recipients (F14); the primary recursion contrast could not credit the editor (F15); practice without trials was shorter (F16); names were numbered in the order of all rows, judging rows included. While testing the last one a fifth was found: when a candidate problem was rejected, the next attempt drew a new split, so rows that later judged could have influenced a rejection. Now one split per problem and table. All before any confirmatory run; everything trained earlier is developmental.
