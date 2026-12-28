# Report, cycle 2: can a system learn to discover?

Numbers come from sealed records. Verdicts follow rules that were frozen before the confirmation worlds were drawn (`claims.py`, `FREEZE.json`, `DRAW.json`) and are recomputed by `python -m swm2.discovery2.audit --full`. All details, with every number behind a verdict, are in `CONCLUSIONS.md`. `SINGLE_KINDS.md` shows how much each mean rests on one kind of mechanism; it was computed afterwards and changes no verdict.

How to read the numbers: the error is the logarithm of the unexplained share of the variance in a world, so +0.1 is about 10 % less error and +0.69 is half the error. Brackets are 95 % intervals over kinds of worlds, worlds and trainings. The goal "12.5 %" means that at most 12.5 % of the variance stays unexplained.

## 1. Short answer

**The system learns unfamiliar mechanisms from its own experiments, and with experience it becomes cheaper at them in two cases: when it has met the kind of mechanism before, and when a new kind is made of parts it has met. Kinds that share nothing with earlier ones become hardly cheaper, however many it has met. The ability does not carry over to the training of neural networks, and self-improvement is not shown.**

- **Cheaper with experience** (experiments until at most 12.5 % stays unexplained; rules and learners frozen beforehand, all laws of E21 and 12 of the 30 kinds of E18 and E20 written after the freeze of the learner):

| What it met before | without | with | |
|---|---|---|---|
| 16 worlds of the same kind | 5.0 | 2.2 | also 2.1 from an unnamed heap that it sorts itself (E18) |
| 40 other kinds that share parts with the new one | 5.1 | 2.4 | also in larger worlds than any it met, 8.0 to 3.9 (E21) |
| 69 other kinds that share nothing | 5.4 | 4.7 | no better than with 10 (E20) |

- **How large the savings are:** about half of the experiments. That it is at least half was a rule in both cases and is undecided (factors 2.4 [1.7, 3.3] and 2.1 [1.6, 2.9]). Nothing here comes near an order of magnitude.
- **Practice is not included in these numbers.** Charged in full it is paid back after 17 to 70 further worlds of a kind, and after 640 to 2,900 worlds in the case of shared parts (section 6).
- **Where it still falls short:** its memory has a fixed form, one law per channel, which Claude chose. Where the shared parts are smaller than that, the saving shrinks to a factor of about 1.5 (development study). After a life in two environments it trusts familiar parts also where they mislead.
- **Of the 18 conclusions** fixed at the start, two are supported: practice lowers the error on unfamiliar kinds by +0.39 [0.22, 0.57] (9), and a policy learned from simulated branches prepares experiments whose value comes later, in puzzles (4). Three are not supported: transfer from physics to real training (10), lower cost than conventional training when everything is charged (16), savings by orders of magnitude (17). Thirteen are inconclusive. The later confirmations change none of these verdicts, because their rules had been fixed for an earlier learner.
- **About three quarters of what practice taught the network** is what smooth systems have in common (E15). That is why the later learners keep mechanisms and parts instead.
- **Experiments chosen where its own explanations disagree** are worth +0.35 [0.23, 0.47] over random ones. That rule is known and hand-written, not learned (E14).
- **What holds it back most, as far as it could be shown:** laws its functions cannot express, evidence that spoils a belief without being recognised, and a memory whose form it cannot choose itself (sections 4, 5 and 8).

## 2. The 18 conclusions

| # | Question | Verdict | Best measurement |
|---|---|---|---|
| 1 | Learns genuinely unfamiliar laws? | INCONCLUSIVE | own against foreign evidence +2.17 [1.81, 2.52]; 58 % of 24 unfamiliar kinds reach the goal after 12 experiments, two thirds were required |
| 2 | More knowledge from the same observations? | INCONCLUSIVE | against the best strong baseline +0.21 [0.04, 0.45], margin 0.1 |
| 3 | Chooses more informative experiments by itself? | INCONCLUSIVE | against the best fixed rule +0.01 [-0.19, 0.24], against random +0.31 [-0.07, 0.74] |
| 4 | Recognises delayed value? | **SUPPORTED** | +2.23 [2.05, 2.40] against the best one-step choice that knows the truth |
| 5 | Builds representations it did not have? | INCONCLUSIVE | +0.10 [0.00, 0.27] over 24 kinds; adopts something in 21 % of worlds, 3 % with shuffled evidence |
| 6 | One discovery carried to another world? | INCONCLUSIVE | +0.24 [-0.01, 0.55] on kinds with a missing building block |
| 7 | Practice makes acquisition cheaper? | INCONCLUSIVE | 11.6 instead of 13.4 experiments to the goal, log ratio +0.28 [-0.03, 0.63] |
| 8 | Does the advantage keep growing? | INCONCLUSIVE | last step of experience: network -0.01 [-0.05, 0.04], library +0.04 [-0.08, 0.18] |
| 9 | Generalises to structurally unfamiliar kinds? | **SUPPORTED** | +0.39 [0.22, 0.57], better on 83 % of 24 kinds |
| 10 | Transfers between environments? | **UNSUPPORTED** | physics to real training: -0.07 [-0.16, 0.02] with 20 real problems, +0.06 [-0.03, 0.17] with 360 |
| 11 | Simulated learning improves real AI research? | INCONCLUSIVE | log cost ratio +0.09 [-0.03, 0.22] when added to real practice, -0.01 [-0.10, 0.07] alone |
| 12 | Finds a cheaper training algorithm? | INCONCLUSIVE | against tuned AdamW -0.05 [-0.62, 0.53] |
| 13 | Improves its own learner? | INCONCLUSIVE | +0.10 [0.00, 0.20] on unfamiliar mechanisms; random programs +0.07 |
| 14 | Improves its own improvement procedure? | INCONCLUSIVE | +0.09 [0.00, 0.22] against equal practice without self-editing, in two of three lines |
| 15 | Gains over successive generations? | INCONCLUSIVE | +0.03, +0.01, +0.04, every interval touches zero |
| 16 | Cheaper than conventional training, all costs included? | **UNSUPPORTED** | -1.90 [-2.06, -1.74], about 7 times as expensive |
| 17 | Evidence for orders of magnitude? | **UNSUPPORTED** | largest saving factor 1.5 [1.1, 2.3] |
| 18 | Most important obstacle? | INCONCLUSIVE | the missing building block, +0.68 [0.10, 1.12]; three times the evidence gives +0.34 [0.13, 0.53] |

### 1. Does the system learn genuinely unfamiliar laws? INCONCLUSIVE

- **Measurement.** With its own evidence the error is far lower than with evidence from another world, +2.17 [1.81, 2.52]. After twelve experiments 58 % of the 24 unfamiliar kinds reach the goal.
- **Strongest alternative explanation.** Many of the kinds are smooth functions of a few channels, and any flexible regression would learn those. The unpractised version of the same learner gets there with 13.4 instead of 11.6 experiments.
- **Limitations.** It fails where the state is hidden, delayed or chance-driven: `phases` (+0.20), `crucible_scm_delay` (-0.01), `confidence` (-0.18), `crucible_scm_delay_gate` (-0.59), `pendulum2` (-0.66).
- **Next decisive experiment.** The five failed kinds with a learner that keeps hidden states of its own, against the present one, on equal evidence.

### 2. Does it extract more useful knowledge from identical observations? INCONCLUSIVE

- **Measurement.** Against hand-written terms with trained weighing +0.21 [0.04, 0.45], against random functions with trained weighing +0.21 [0.08, 0.35], against the same learner without practice +0.39 [0.22, 0.57]. All three trainings agree (0.19, 0.23, 0.20). The advantage grows with evidence: +0.13 after one experiment, +0.32 after twelve.
- **Strongest alternative explanation.** Half of the mean comes from one kind. On `glycolysis` the hand-written terms end worse than a constant prediction (+2.51 in favour of the system). Without it the lead is +0.11 [0.02, 0.20], and the median kind gains +0.07.
- **Limitations.** Growing with the evidence, the part of the learner that is new here, is worth only +0.04 [-0.02, 0.11] over fixed learned functions once `glycolysis` is left out. Baselines were tuned by the builder of the learner. A Transformer that reads all measurements and a recurrent learner were clearly worse (+0.74 and +0.72), but both were trained too little for a fair comparison: with several times the training they improved on the development kinds from -1.13 to -1.56 and from -1.10 to -1.65 (the learner: -2.1). They stay behind, by less than the confirmation says.
- **Next decisive experiment.** Twice as many kinds of mechanisms, same frozen learners.

### 3. Does it independently choose more informative experiments? INCONCLUSIVE

- **Measurement.** The learned chooser ends as well as the best fixed rule (+0.01) and better than random (+0.31, interval touches zero). Trained on the immediate gain only it is equally good (-0.04 [-0.23, 0.16]).
- **Strongest alternative explanation.** In these worlds nearly every experiment is informative, so there is little to win by choosing. E12 speaks for this: even a planner that knows the truth needs only 1.6 times fewer experiments.
- **Limitations.** Few worlds per kind, twelve experiments at most.
- **Since then.** Choosing where the present explanations disagree beats random choice clearly on newer kinds with the stronger learner (+0.35 [0.23, 0.47], section 5). So there is something to win, and a hand-written rule wins it.
- **Next decisive experiment.** The learned chooser against that rule, with the stronger learner, in worlds where only a small part of the possible experiments shows the mechanism.

### 4. Does it recognise experiments with delayed value? SUPPORTED

- **Measurement.** On chains of three steps with more instruments than it ever practised with: +2.23 [2.05, 2.40] against the best one-step choice that knows the truth, and as good as the written solution. It prepares first in every task. The same network trained on immediate gains fails (+2.5 worse).
- **Strongest alternative explanation.** The puzzles were built so that preparation is necessary. The network may have learned the pattern "instrument first" rather than a general sense of delayed value.
- **Limitations.** Shown in puzzles, not in physical worlds; there delayed value added nothing (conclusion 3).
- **Next decisive experiment.** Tasks in which preparing is sometimes worth it and sometimes a waste, with the difference visible only in the evidence.

### 5. Does it construct representations that were absent from its initial architecture? INCONCLUSIVE

- **Measurement.** Programs invented from the world's own evidence +0.10 [0.00, 0.27]. Something is adopted in 21 % of worlds; with shuffled evidence in 3 %, and those gain nothing.
- **Strongest alternative explanation.** On most of the 24 kinds the network already says what is needed. The average is carried by few kinds: five of 24 gain, and without `scar` (+1.59) the mean is +0.04 [-0.01, 0.12].
- **Limitations.** Programs come from a fixed language of 26 operations written by Claude. "Absent" means absent from the learner, not from the language.
- **Next decisive experiment.** A language from which the needed operation was removed, to see whether it is rebuilt from others.

### 6. Can a discovery from one experiment transfer to another world? INCONCLUSIVE

- **Measurement.** With the invention from world A the error in world B is lower by +0.24 [-0.01, 0.55]; random programs and inventions from other kinds give nothing. `highwater` was invented in 6 of 8 pairs (as `peak(abs(x0))` and equivalents), `lateproduct` in 7 of 8 (as delays), `crossgate` never.
- **Over all 24 unfamiliar kinds** an invention from one world is worth +0.07 [0.00, 0.16] in the next, on 17 % of the kinds.
- **Strongest alternative explanation.** Failure is partly built in: the search proposes programs of two inputs only, `crossgate` needs three. The learner used here also has the fixed noise level described in section 4.
- **Limitations.** "One surprise" means one surprising world with twelve experiments. Three kinds carry the main comparison.
- **Next decisive experiment.** The same comparison with the learner that estimates its own noise, on kinds written after its method is fixed. With that learner the three kinds gave +0.37 [0.00, 0.84].

### 7. Does previous experience improve acquisition efficiency after controlling for prior knowledge? INCONCLUSIVE

- **Measurement.** All learners predict the same before the first experiment. The practised one needs 11.6 experiments to the goal, the unpractised 13.4, the one with a generous library written by a person 13.6. Log ratio +0.28 [-0.03, 0.63] and +0.34 [0.01, 0.70]. Over the whole curve the error is lower by +0.35 [0.13, 0.60].
- **Strongest alternative explanation.** Practice may have tuned smoothness and noise level to this family of simulators rather than taught anything about acquiring mechanisms. This was tested afterwards and is **largely true**: practice on random worlds without any mechanism gives about three quarters of the same advantage (E15, section 5).
- **Limitations.** What was learned as explicit programs in earlier worlds makes the learner worse on average (-0.13 [-0.22, -0.04]), because it trusts them too early. Learned trust in explanations repairs part of it (+0.08 [0.02, 0.14]).
- **Since then.** With learners that keep mechanisms or parts the question was answered with yes in two confirmations (E18, E21) where something is shared, and with no where nothing is (E20).
- **Next decisive experiment.** See section 8.

### 8. Does that advantage persist as previous experience increases? INCONCLUSIVE

- **Measurement.** From 280 to 600 practice worlds the network gains -0.01 [-0.05, 0.04]. The library first harms (15 to 60 worlds -0.15) and then gains a little (+0.04).
- **Strongest alternative explanation.** The curve is flat because the kinds of practice worlds are used up, not because experience is worthless.
- **Limitations.** At most 600 worlds.
- **Since then.** The answer depends on what the experience has in common with the task. Within a kind the advantage grows with every world (E18: 16 against 4 worlds +0.41 [0.26, 0.55]). Across kinds that share parts it grows with every kind (E21: 40 against 5 +0.40 [0.10, 0.70]). Across unlike kinds it does not grow (E20: 69 against 10 -0.04 [-0.15, 0.07]).
- **Next decisive experiment.** Hundreds instead of tens of arrangements, to see whether the curve reaches the learner that is told the kind.

### 9. Does it generalise to structurally unfamiliar mathematical families? SUPPORTED

- **Measurement.** Practised against unpractised, same learner: +0.39 [0.22, 0.57], better on 83 % of 24 kinds, among them simulators written by others.
- **Not the work of one kind.** Without its best kind +0.35 [0.19, 0.53], median kind +0.27.
- **Strongest alternative explanation.** As in 7: a better prior about smoothness and noise. Tested afterwards on 39 kinds (E15, E16): it explains about three quarters of the gain, not all of it. "Generalises to unfamiliar kinds" is therefore true mainly in a modest sense: the learner has learned what smooth systems have in common.
- **Limitations.** Worse on `crucible_scm_delay_gate` (-0.24), `confidence` (-0.14), `phases` (-0.11).
- **Next decisive experiment.** Done: what practice teaches (E15), and practice whose kinds share building blocks with the test against practice whose kinds do not (E20, E21), section 5.

### 10. Does it transfer between independent environments? UNSUPPORTED

- **Measurement.** Starting from physics practice instead of from nothing changes the prediction of real training curves by -0.07 with 20 and +0.06 with 360 real problems. The same numbers in shuffled order do as well with 20 (-0.05).
- **Strongest alternative explanation.** The parts that learned something in physics (functions of pairs of channels) have no counterpart in training curves.
- **Limitations.** One direction, small networks, curves of short trainings.
- **Next decisive experiment.** Carry over how evidence is weighed and trusted, not the functions, and test it where evidence is scarce.

### 11. Does simulated learning improve real AI research? INCONCLUSIVE

- **Measurement.** Cost to a fixed quality in real training: with physics practice added to real practice +0.09 [-0.03, 0.22] in log cost, with physics alone -0.01.
- **Strongest alternative explanation.** The +0.09 may come from longer training in total; physics alone gives nothing.
- **Limitations.** The choice is among training settings, not among ideas.
- **Development study.** With 64 trainings on other problems the picture is the same: how the learner was prepared makes no difference, and it adds nothing to a tuned list of settings (section 5).
- **Next decisive experiment.** None in this form until conclusion 10 changes.

### 12. Can the system discover a training algorithm that reduces actual neural training cost? INCONCLUSIVE

- **Measurement.** The best rule found by the improver costs as much as tuned AdamW on unseen data and architectures (-0.05 [-0.62, 0.53]) and less than tuned momentum (+0.36 [0.04, 0.73]). The searches guided by measurements rediscovered rules that use only the sign of the gradient or a compressed form of its size, for example `sign(-g)` and `tanh(-2.2 g / sqrt|g|)`.
- **Strongest alternative explanation.** Choice among a few finalists on practice problems is noisy; the difference between the three searches may be luck.
- **Limitations.** Six pairs of data and architecture, very small networks.
- **Next decisive experiment.** Choose among finalists with ten times the practice problems, confirm on thirty pairs.

### 13. Can the system autonomously improve its own learner? INCONCLUSIVE

- **Measurement.** Rules it wrote for the integrated learner: +0.10 [0.00, 0.20] on unfamiliar mechanisms. The same search without any practice +0.12 [0.03, 0.23], random programs of the same language +0.07 [-0.01, 0.15].
- **Strongest alternative explanation.** The gain comes from search and measurement, not from anything the improver has learned.
- **Limitations.** Four searches per kind of improver.
- **Next decisive experiment.** Many more independent searches at the same total cost.

### 14. Can it autonomously improve its own improvement procedure? INCONCLUSIVE

- **Measurement.** Starting from an improver that ignores its own expectations, the third self-edited generation beats equal practice without self-editing by +0.09 [0.00, 0.22]. Measured on damaged versions of three kinds of learners it had never met; on the undamaged ones there is no difference (+0.01 [-0.03, 0.05]). The three lines give +0.16, 0.00 and +0.11, and all three were required to gain. Starting from the best improver a person wrote: +0.03 [-0.02, 0.11].
- **What it found by itself.** In two lines it started to use its expectations when choosing, for example `screen = relu(x3) + x0` (independent test +0.44 ± 0.13). A person had known this edit to help; the system had not been told.
- **Strongest alternative explanation.** It closes a gap that was left open on purpose. Where a person had already closed it, self-editing finds nothing.
- **Limitations.** Three lines. A fixed structure written by a person, with ordinary practice, is at least as good: the self-edited improver is at -0.03 [-0.14, 0.06] against it.
- **Next decisive experiment.** Ten lines from the same start, and a start in which several different gaps are open at once.

### 15. Do gains continue across successive generations? INCONCLUSIVE

- **Measurement.** +0.03, +0.01, +0.04 for the three steps; every interval touches zero.
- **Strongest alternative explanation.** One useful edit per line, found at a random generation, looks like slow progress.
- **Next decisive experiment.** As in 14.

### 16. Does the system outperform conventional training after all costs are included? UNSUPPORTED

- **Measurement.** Counting only the training runs +0.27 [-0.14, 0.79] in log cost; with the learner's own thinking -0.98 [-1.76, -0.11]; with practice and tuning shared over 46 trainings -1.90 [-2.06, -1.74]. One choice costs 1.3 billion multiplications, one real run 0.17 billion.
- **Strongest alternative explanation.** The networks are so small that thinking can never pay. The cost of thinking does not grow with the size of the trained network, so the balance would turn above a certain size. This is arithmetic, not a measurement.
- **Limitations.** Smallest networks only.
- **Next decisive experiment.** The same comparison with runs that cost at least a hundred times more.

### 17. What speaks for or against eventual gains of orders of magnitude? UNSUPPORTED

- **Measurement.** Largest saving a factor 1.53 [1.09, 2.25]. Gains flatten with experience. Even a chooser that always picked the best of the available training schedules at once would save a factor of 2.4 [1.4, 4.2] against the best conventional list.
- **Meaning.** In this setting the ceiling itself is below ten. Nothing here speaks for orders of magnitude; the setting could not have shown them in real training.
- **Since then.** Small sequence rules were learned with less error at 1/67 of the CPU time of a trained Transformer or GRU (E19). This is no evidence for the idea of this project: the learner without any practice saves as much, because it calculates instead of descending gradients. Experience itself saved at most a factor of 2.4 in experiments.
- **Next decisive experiment.** A setting whose measured ceiling is far above ten.

### 18. What is the most important obstacle? INCONCLUSIVE

- **Measurement.** Gains when one part is replaced by a privileged one: missing building block +0.68 [0.10, 1.12]; three times the evidence +0.34 [0.13, 0.53]; better choice of experiments +0.31 [-0.07, 0.74]; twice the training +0.01 [-0.01, 0.02].
- **Strongest alternative explanation.** The first number comes from three kinds that were selected because a building block is missing. For ordinary unfamiliar kinds scarce evidence may matter more.
- **Since then.** Being told the kind of a world saves a factor of 4 to 7 in experiments (E17, E21), more than any repair of the learner. What is missing is mostly knowledge that could have been kept.
- **Next decisive experiment.** See section 8.

## 3. The six capabilities

| | Capability | State |
|---|---|---|
| A | Learning a world | works on most unfamiliar kinds, fails on hidden, delayed and chance-driven state |
| B | Learning to investigate | delayed value learned in puzzles; in physical worlds as good as the best fixed rule |
| C | Learning to learn | experience halves the experiments where the new shares a kind or parts with the old (E18, E21), not where it shares nothing (E20) |
| D | Inventing representations | real inventions in a minority of worlds, useful where a building block is missing; keeps laws of kinds and of parts, but the form of the memory is given |
| E | Improving the learner | gains, but no more than search without practice |
| F | Improving the improver | two of three lines closed a gap by themselves; no advantage over the best improver a person wrote |

## 4. What prevents it: the diagnosis

The confirmation named the missing building block as the largest measured limit. Experiment E11, registered afterwards (`later.py`, `seer.py`, 300 jobs on 11 development kinds), asks why the system's own inventions are worth less than a person's program. It cannot change any verdict above.

| Explanation | Test | Result |
|---|---|---|
| The search is too small | four times the candidates | +0.01 [-0.03, 0.03] |
| Only programs of two inputs are proposed | three inputs | -0.01 [-0.10, 0.05] |
| Proposals are blind | a recogniser that learns from errors it dreams up which operation is missing | learned well (2.1 bits on kinds left out, 0.0 with exchanged dreams), but no better inventions: +0.02 [-0.06, 0.12] |
| Too little evidence | experiments chosen to test the system's own suspicions; three times the experiments | evidence for the right program rises from 3.8 to 16.2 (threshold 7.6), three times the experiments raise adoption from 43 to 82 %; value in the next world unchanged in both cases (-0.01 [-0.13, 0.13] with three times the experiments) |
| One world cannot show what is general | carry eight suspicions, let the next world decide, measure in a third | -0.01 [-0.11, 0.10] against one tested invention |
| **The learner does not notice the surprise** | offer the right program as the only candidate to a learner with fixed noise and to one that estimates its noise | **shown**: with fixed noise it counts for nothing although it explains 40 to 75 log units on both halves of the evidence; on the same 44 worlds it is accepted 13 against 20 times |

With the strongest learner, which estimates its noise, the distance between its own inventions and a person's program is only 0.03 to 0.13 on these kinds. Repairing the invention step alone can therefore not bring much more there.

**Would better experiments help? (E12, 88 development worlds.)** A planner that tries every candidate experiment in the real world and keeps the best knows after one experiment as much as random choice after four. Counted in experiments to the goal the factor is only 1.6; before the test 3 had been required for training a policy on these worlds. The planner's lead shrinks as soon as ordinary experiments follow.

**Why does a lead shrink? Because beliefs do not only get better with evidence.**

| Explanation | Test | Result |
|---|---|---|
| Each new belief is just a noisy estimate | mean of the last beliefs | +0.04 [-0.04, 0.12] |
| The learner weighs its explanations wrongly | take the best explanation, chosen with knowledge of the truth | +0.23 [0.10, 0.41] |
| **Single experiments spoil the belief** | leave out the right one, chosen with knowledge of the truth | **+0.37 [0.23, 0.55]**; the learner's own test, whether an experiment helps to predict the others, does not find it |
| **It checks itself only where it is good** | error by length of the prediction | experiments last 24 steps, questions 36: -2.80 in steps 1 to 12, -1.96 in 13 to 24, -1.35 in 25 to 36 |

**The repair (E13).** In practice worlds the system forms several beliefs from experiments whose last third was cut off, predicts its own later, uncut experiments with each of them, and learns from the errors which belief deserves trust for which question. No answer key is used. On 112 fresh development worlds this gave +0.10 [0.04, 0.16] over the present belief, of +0.25 that the best of the same beliefs would give. More signs, larger networks and longer training did not raise it. Section 5 has the independent test.

Three principles came out of the development and hold in several experiments:

- **Explain first, grow afterwards.** A flexible part that is sized before an explanation is sought swallows what the explanation should say. Reversing the order was worth +0.38 [0.15, 0.71] on development pairs; on the confirmation pairs +0.12 [-0.08, 0.35].
- **Surprise needs a noise level of one's own.** See the table.
- **An improver can only learn where something can be won.** On finished learners there was nothing to find; on deliberately damaged ones it learned what a change is worth, and that carried over to learners it had never met (+0.11 [0.02, 0.22] over the same practice with exchanged results).

## 5. The second confirmation (E14)

Methods, weights, five rules and the judging code were frozen first (commit `a631689`), then 18 new kinds of mechanisms were written (`newkinds.py`: a gear with play, a sandpile, a blackout that spreads, a laser, a voter and others), then the worlds were drawn from the hash of that commit. 144 worlds, no learner had run on any of them. It decides these five questions and changes none of the 18 verdicts.

| | Question | Verdict | Measurement |
|---|---|---|---|
| S1 | Does trust learned from own experiments make beliefs better? | **SUPPORTED** | +0.10 [0.04, 0.19]; against the same training with exchanged signs +0.07 [0.02, 0.11] |
| S2 | More than the median of the beliefs, a known technique? | INCONCLUSIVE | +0.04 [-0.0004, 0.08] |
| S3 | Are experiments better where the present explanations disagree? | **SUPPORTED** | +0.35 [0.23, 0.47], on all 18 kinds |
| S4 | Both together, more than +0.1? | **SUPPORTED** | +0.41 [0.27, 0.55] |
| S5 | Does practice help on kinds that did not exist when it took place? | **SUPPORTED** | +0.72 [0.47, 1.00], on all 18 kinds |

- **In experiments** (looked at afterwards; geometric mean until 12.5 % is reached, 24 if never): 8.5 without practice, 4.6 with practice, 3.4 with practice, chosen experiments and learned trust. That is a factor of 2.5 [1.9, 3.3], of which practice gives 1.8 [1.4, 2.5].
- **What S1 is worth.** The gain comes mostly from three of 18 kinds; the median kind gains +0.03. The learned part has no secured advantage over simply taking the median.
- **What S3 is not.** Choosing where explanations disagree is an old idea written down by Claude. The system supplies the disagreeing explanations, not the rule.
- **What none of it changes.** After twelve experiments 72 % of the kinds reach the goal, with or without choice and trust.

### What does practice teach? (E15, E16)

The advantage of practice is the best-supported result of this cycle, so its strongest alternative explanation was tested: practice may only teach what smooth systems have in common. The same learner was trained on 40 kinds of random smooth worlds that contain no mechanism, and once more with only the numbers of its prior being trained, no functions. Test: 270 worlds of 39 kinds nobody had practised on.

| Practice | Gain over no practice | Behind real practice by |
|---|---|---|
| real mechanisms | +0.66 [0.48, 0.87] | |
| random smooth worlds | +0.51 [0.34, 0.71] | 0.15 [0.06, 0.25] |
| only the numbers of the prior | +0.46 [0.27, 0.67] | 0.20 [0.06, 0.34] |

- **About three quarters of what practice gives is knowledge about smooth systems in general.** A quarter comes from mechanisms; that part is real but small. On the first 18 kinds alone both differences were undecided; 126 further worlds, judged by the same rules on their own, decided them (+0.18 [0.06, 0.33] and +0.23 [0.06, 0.43]).
- One arm of the first version was invalid (a control "without learned functions" had some after all) and was replaced by E16.

### What would knowing the mechanism be worth? (E17)

A privileged learner is told the kind of a world and has to find only the numbers of its law. Experiments to the goal:

| | no practice | random worlds | practised | told the kind |
|---|---|---|---|---|
| 40 practice kinds, new laws | 9.6 | 6.5 | 5.3 | 1.4 |
| 18 kinds of E14 | 8.0 | 4.6 | 4.6 | 0.7 |

- **The practised learner saw 60 worlds of each of these 40 kinds, and the next one still costs it 5.3 experiments.** Knowing the kind would save a factor of 3.8 [2.6, 5.6]. The learner does not keep mechanisms; it has no place for them.
- Before the test a factor of three had been set as the condition for building a learner that keeps them.

### A learner that keeps mechanisms (E18, third confirmation)

E17 said what is missing: a place where a whole mechanism is kept. The new learner has one.

- **What it keeps.** Every kind of world it has met becomes a small space of whole laws. Inside such a space the law of a new world is found by exact calculation in milliseconds, including which channel plays which role.
- **How it recognises.** It compares how well each kept kind and its general belief explain the first measurements. How far to trust each is learned from its own later experiments, as in E13.
- **How it sorts.** Nobody has to name the kinds. From an unlabelled heap of worlds it forms groups by asking which worlds explain each other.

Learner, trust, eight rules and judging code were frozen (commit `28bacaa4`), then twelve more kinds were written (`newerkinds.py`), then worlds were drawn: 150 worlds of 30 kinds, 18 from E14 and the 12 new ones, plus 80 new worlds of the practice kinds.

| | Question | Verdict | Measurement (log ratio of experiments to 12.5 %, unless noted) |
|---|---|---|---|
| K1 | Cheaper in kinds it practised on? | **SUPPORTED** | +0.76 [0.51, 1.00]: 5.0 to 2.35 experiments |
| K2 | No harm in kinds it never met? | **SUPPORTED** | error +0.11 [0.03, 0.20] |
| K3 | Does it acquire a new kind by meeting it? | **SUPPORTED** | 16 worlds against none +0.81 [0.51, 1.12] |
| K4 | Does it keep getting cheaper? | **SUPPORTED** | 16 worlds against 4: +0.41 [0.26, 0.55] |
| K5 | Without being told the kinds? | **SUPPORTED** | +0.87 [0.66, 1.09] against no memory of the kind |
| K6 | Does the sorting matter? | **SUPPORTED** | against groups of random worlds +0.40 [0.26, 0.54] |
| K7 | Better than the network that goes on practising on the same worlds? | **SUPPORTED** | error +0.66 [0.21, 1.13], 12 kinds drawn by lot |
| K8 | At least half of all experiments saved? | INCONCLUSIVE | factor 2.4 [1.7, 3.3]; the interval had to lie above 2 |

Experiments to the goal in the 30 new kinds, by the number of worlds of the kind met before:

| practised learner | 0 | 1 | 2 | 4 | 8 | 16 | heap sorted by itself |
|---|---|---|---|---|---|---|---|
| 5.3 | 5.0 | 4.3 | 3.5 | 2.9 | 2.4 | 2.2 | 2.1 |

- **This is the clearest progress of the cycle.** The cost of a mechanism falls steadily with every earlier meeting, in kinds written after the learner was finished, and the learner finds out by itself what belongs together. The twelve newest kinds gain as much as the others (+0.99 [0.50, 1.46]).
- **It is cheap.** Learning a kind from an unsorted heap took about 100 CPU seconds, the further practice of the network 960 per kind.
- **How it works.** One experiment is enough to recognise the kind in 95 % of worlds after 16 earlier ones, in 40 % after a single one. The learned trust is worth +0.23 [0.08, 0.39] over following the best-fitting kind.
- **A mechanism it has never met is hardly cheaper than before** (5.3 to 5.0), and that does not change with more experience (E20, 150 further worlds, rule fixed beforehand): with 0, 10, 20, 40 and 69 *other* kinds in memory the first world of a kind costs 5.4, 4.6, 4.5, 4.7 and 4.7 experiments. A memory is worth a little, +0.12 [0.01, 0.27], more memory nothing, -0.04 [-0.15, 0.07]. **The learner acquires kinds; it does not acquire the ability to acquire unlike kinds faster.** That is the part of the research question that stays open.
- **The worlds help.** They come in separate kinds because a program makes them so. If mechanisms blended into each other, a memory of kinds would have less to hold on to. Simple statistics told the right number of kinds already sort the heaps fairly well (agreement 0.74 to 1.0; the learner 0.94 to 1.0 without being told).
- **Where it fails.** After 16 worlds still no gain on `climber` (worse, 0.4 times), `siphon`, `tideclock` and `shaken`. 80 % of the kinds reach the goal after twelve experiments, 63 % without the memory.
- **Known ideas used.** Mixtures of linear models, Bayesian model comparison, clustering by mutual prediction. The language of spaces, the sorting and the signs used for trust were designed by Claude; the spaces, groups and trust were learned.

### Kinds never met, made of parts that were met (E21, fourth confirmation)

E20 left the main part of the question open: remembering kinds does not make *unlike* kinds cheaper. There the kinds had nothing in common. In E21 every kind is a new arrangement of a few laws of single channels, and the learner keeps laws channel by channel.

- **What it is told:** which practice worlds belong to the same kind. **What it is not told:** that there are parts, how many, what they are, or how a new world is wired.
- **What it learns besides the laws:** how readily to believe in a familiar part. It treats each kind it remembers as if it had never met it and looks at how well its own later experiments are predicted.
- **Test.** Learner, eight rules and rival were frozen (`767e6a46`). Then three alphabets of ten new laws each were written (mechanics and flow, life and chemistry, signals and decisions), then worlds were drawn. For each alphabet: 40 practice arrangements with 16 worlds, 10 arrangements that never occurred, 5 larger ones with five channels instead of three.

| | Question | Verdict | Measurement (log ratio of experiments to 12.5 %, unless noted) |
|---|---|---|---|
| P1 | Are kinds never met cheaper with 40 known arrangements than with none? | **SUPPORTED** | +0.75 [0.44, 1.06]; against the practised learner +0.89 [0.59, 1.20]; all three alphabets (+0.84, +0.71, +0.70) |
| P2 | Does more experience make them cheaper? | **SUPPORTED** | 40 against 5 known: +0.40 [0.10, 0.70] |
| P3 | Is it parts, not whole kinds? | **SUPPORTED** | against recognising whole kinds +0.45 [0.19, 0.71] |
| P4 | Better than more practice on the same 640 worlds? | **SUPPORTED** | error +0.56 [0.37, 0.75] |
| P5 | Also in larger worlds than any it met? | **SUPPORTED** | +0.72 [0.19, 1.32] |
| P6 | Does it matter that the parts are the right ones? | **SUPPORTED** | against parts of unlike kinds +0.95 [0.64, 1.27] |
| P7 | No harm where nothing is shared? | **SUPPORTED** | error 0.00 [0.00, 0.00], see below |
| P8 | At least half of the experiments saved? | INCONCLUSIVE | factor 2.1 [1.6, 2.9]; the interval had to lie above 2 |

Experiments to the goal in kinds never met, by the number of *other* arrangements known:

| | 0 | 5 | 10 | 20 | 40 | network that practised on the same worlds | told the kind |
|---|---|---|---|---|---|---|---|
| three channels, as practised | 5.1 | 3.6 | 3.0 | 2.9 | 2.4 | 4.3 | 1.4 |
| five channels | 8.0 | 5.6 | 4.6 | 4.2 | 3.9 | 6.5 | |

![Experiments needed after earlier experience](figures/memory.png)

- **This answers a part of the research question with yes.** In an environment whose mechanisms share parts, the learner gets cheaper at mechanisms it has never met, the more so the more it has met. It gains on 25 of 30 kinds, the median kind as much as the mean, and without the best kind the gain is +0.71. The memory costs 610 to 750 CPU seconds per alphabet, the rival's further practice 3,600.
- **P7 holds only trivially.** In a life among unlike kinds the learner finds out that familiar parts are not to be trusted and stops using them at all, so it behaves exactly as without them.
- **Its main weakness: it cannot tell the two situations apart from world to world.** After a life in *both* environments it trusts familiar parts everywhere. In worlds of shared parts that costs nothing (+0.70 [0.38, 1.02] against no memory), in unlike worlds it does harm: error -0.35 [-0.54, -0.19], 6.8 instead of 5.2 experiments. A trust learned per world was tried afterwards on development worlds. It removes most of the harm (+0.13 [0.03, 0.23]) without cost elsewhere, but a fixed cautious mixture does that as well (+0.05 [-0.05, 0.14] between them). Recognising the environment from the evidence is therefore **not** shown.
- **The worlds were made for this.** Each channel obeys exactly one law of a small set, and the learner's memory has the same form: one law per channel. Claude chose both. A development study afterwards made the shared parts smaller than what the memory keeps: every channel follows the *sum* of two shared laws. With sums that never occurred, only their two laws did, 40 known arrangements still help, but less: 4.7 to 3.2 experiments (error +0.45 [0.23, 0.69]; parts of unlike kinds -0.19 [-0.40, 0.01]; 20 worlds of 10 kinds, not confirmed).
- **Known ideas used.** Reusing modules in new combinations and choosing between them by Bayesian evidence are known. The parts, their number of uses and the readiness to believe in them were learned; the form "one law per channel" was not.

### Sequences: accuracy for little computation (E19)

A small Transformer and a small GRU were trained from scratch on eight demonstrations of an unfamiliar rule; the practised learner digests the same eight in closed form. 60 worlds of the same 30 kinds, rules written before the first run.

| Eight demonstrations | Error | CPU seconds per rule |
|---|---|---|
| better of Transformer and GRU, chosen by held-out demonstrations | -2.05 | 14.9 |
| the learner without any practice | -2.08 | 0.35 |
| **the practised learner** | **-2.52** | **0.24** |

- **B1 SUPPORTED:** better by +0.47 [0.05, 0.87] at 1/67 [1/77, 1/59] of the CPU time. **B2 SUPPORTED:** practice lowers the error by +0.43 [0.17, 0.73]. **B3 INCONCLUSIVE:** fewer demonstrations to 12.5 %, log ratio +0.32 [-0.11, 0.74].
- **The saving of computation is not an achievement of learning to learn.** The unpractised learner has it too. It comes from exact calculation instead of gradient descent, which is a known method. Practice buys accuracy.
- **With 32 demonstrations the lead is gone** (GRU -3.12, practised learner -2.91). Practice (2,536 CPU seconds) has paid for itself after 173 rules. The kinds differ widely, from +2.3 (`turntable`) to -2.5 (`windup`).

### Development studies

These studies ran on development worlds. They guided the work and decide no verdict. All 1,304 development jobs are complete. With the last jobs three statements of earlier drafts changed; section 9 names them.

| Study | Result |
|---|---|
| **Changing laws and bad evidence** (E1, 99 worlds per case) | Detecting outdated evidence channel by channel is worth +0.58 [0.41, 0.76] when the whole law changes and +0.41 [0.27, 0.54] when one part does, and costs nothing when nothing changes (+0.01 [-0.03, 0.05]). Knowing exactly which evidence is outdated would give +1.18 and +0.64. **No single rule works everywhere:** when only one run is faulty, judging whole runs is right (+1.09 [0.60, 1.63]); when the old law returns, keeping separate regimes (+0.32 [0.19, 0.47]) or judging whole runs (+0.31 [0.11, 0.56]) helps, channel by channel hardly (+0.05 [-0.07, 0.20]). All of these rules were written by Claude |
| **Growing without breaking** (E1, 48 worlds of 8 kinds) | Attaching new parts changes no earlier prediction by more than 1e-12. What was invented from the world's own evidence helps (+0.31 [0.01, 0.82], +0.45 [0.03, 1.07] and +0.50 [0.02, 1.22] in three learners); from another world's evidence -0.03 to +0.01, from shuffled evidence or noise nothing is adopted. The gain comes from `longecho` and `tripwire`; three kinds gain nothing |
| **Does it know what it does not know?** (E4, 44 worlds) | Learned kernel: its stated 80 % ranges hold 74 to 76 % in worlds drawn from its own model, and in the test worlds 81 % after one experiment, 74 % after twelve. It becomes slightly too sure as evidence grows |
| **What limits accuracy with plenty of evidence?** (E4, 44 worlds) | From 12 to 48 experiments the learned kernel still improves (+0.50 [0.21, 0.95]); fixed functions much less (+0.18 [0.05, 0.32]). Perfect sensors add only 0.02 to 0.04 |
| **Variety against volume** (E5, three trainings each) | Same number of worlds, more kinds: -2.02, -2.08, -2.15, -2.16 with 5, 10, 20, 40 kinds. Variety helps and is used up at about 20 kinds, for this learner |
| **Preparing experiments** (E2, 300 puzzles per size, 88 worlds) | The policy trained on simulated branches equals the written solution on puzzles of two and three steps, and with more instruments than in training it reaches 4.1 and 4.0 of 4.1 and 4.2. Trained on immediate gains, it fails (1.1 to 1.8). In physical worlds all five trained policies beat random choice (+0.17 to +0.20, each interval above zero). Against the hand-written rule "take the experiment that is expected to make the answer most certain" they are +0.10 to +0.14 ahead, for three of the five undecided. **Looking several steps ahead adds nothing there:** training on immediate gains is as good. With 32 instead of 8 candidates to choose from +0.17 [0.02, 0.32]. A one-step planner that knows the truth is +0.44 [0.24, 0.63] ahead of the rule |
| **One surprise** (E3, 22 pairs) | Delays and latches are invented in 16 of 16 pairs and are worth almost as much as the right program (+1.67 of 1.77, +0.72 of 0.77). A switch between two delayed signals is found in 1 of 6. After a life of 240 worlds the learner finds less that is new: something in 5 of 12 pairs, worth +0.16 [-0.02, 0.55] in the next world, the right program +0.30 [-0.07, 0.76] |
| **A life with programs** (E3, three lives of 240 worlds, 66 worlds of 11 kinds) | **Experience made the learner worse:** -0.15 [-0.26, -0.05] against the library it was born with. The inventions are not to blame, the life without inventing is as bad (-0.15 [-0.24, -0.08]). After a life with shuffled evidence, in which hardly anything seems useful, there is no harm (+0.01 [-0.02, 0.05]). So the harm comes from trusting often-used programs too early. This is what led to learned trust (E13) and to laws kept whole (E18) |
| **Physics and training curves** (E6, three trainings each) | Practice in physics alone is worse than an untrained start with 20 real curves (-0.13 [-0.25, -0.02]). Added to 20 real curves it harms (-0.09 [-0.14, -0.04]), added to 360 it changes nothing (+0.00 [-0.05, 0.05]). The same amount of additional *real* curves gives +0.10 [0.05, 0.16]. Learning real curves afterwards costs part of the ability in physics (up to -0.41 [-0.50, -0.31]); practising both mixed keeps it |
| **Choosing training settings** (E7, 64 trainings) | Cost to reach the quality, in full AdamW runs: step size tuned on practice problems 1.3; list of step sizes and schedules tuned on the same problems 1.7; random settings 3.8; always picking the right setting at once 0.4. The system's own choice costs 5.0 to 5.9; when it starts from the first one or two entries of the tuned list, 1.9 to 2.0. **It adds nothing to the list**, and it makes no difference whether it was prepared by physics, by real curves, by both or not at all. Perfect choice would save a factor of 3.2 [2.3, 4.7] over tuned AdamW. That is the ceiling for any chooser here |
| **Improving learners** (E8, four searches each) | The improver raises the integrated learner by +0.25 [0.12, 0.37], a search with uniform choice by +0.13 [0.08, 0.20], difference +0.12 [0.00, 0.21]. On six simpler learners the difference lies between -0.04 and +0.10 and is always undecided. With exchanged measurements the search makes nearly every learner worse, so the gains do come from what was measured |
| **Can an improver be improved?** (E9, 216 damaged and 48 finished learners) | Not on finished learners: twelve changes written by hand and 24 random ones, each measured 12 times, contain no useful one (spread of true effects 0.00 and 0.03, noise 0.09 and 0.05). On deliberately damaged learners practice is worth +0.31 [0.14, 0.48], +0.40 [0.25, 0.57] and +0.45 [0.28, 0.62] with 15, 60 and 360 problems. The same practice with exchanged results gives +0.11 [0.02, 0.22], so +0.33 [0.17, 0.50] comes from what was really measured. On finished learners the practised improver is +0.05 [0.01, 0.10] ahead |
| **Cost against experience** (E10, 48 worlds of 11 kinds, three lives) | Experience lowers the error of the network (+0.54 [0.21, 0.97] after 600 worlds) but not surely the number of experiments (18.0 to 16.9, difference 1.5 [-0.8, 4.1]). From 40 to 600 worlds it gains hardly anything (+0.09 [-0.02, 0.20]), the library of programs from 15 to 240 nothing (-0.01 [-0.13, 0.12]). A learner that picks its practice worlds by its own progress does better than one that takes them as they come (+0.30 [0.12, 0.50]), but no better than one without a life. Remembering single worlds instead of programs: 15.8 experiments after 15 worlds, 14.8 after 960 |
| **Sequences** (E4) | With 8 demonstrations the learner that may invent programs leads (-2.65; GRU -2.14, Transformer -1.92); with 32 it is about as good as the GRU (-3.03 and -2.88) |

## 6. Cost

124.4 CPU hours on one ordinary machine, no GPU, no money (`COSTS.md`, by category and experiment). 3,369 runs, of which 94 failed (0.4 hours): they were repeated, or 14 of them withdrawn before any result, because `switchyard` had suitable worlds for six pairs only and twelve jobs were registered again under another name. Not in the ledger: prototypes and tests.

| Part | CPU hours |
|---|---|
| training of networks | 53.0 |
| evaluation | 35.5 |
| search for programs, rules and edits | 27.0 |
| real training of small networks | 4.2 |
| simulated branches, practice, worlds | 4.8 |

**When does practice pay for itself?** Computed afterwards from the tables of section 5. Every practice world costs 12 experiments; they are charged in full, as if the practice had no use of its own.

| What is kept | Practice | Saved per new world | Paid back after |
|---|---|---|---|
| a kind, met once | 12 experiments | 0.7 | 17 more worlds of the kind |
| a kind, met 4 times | 48 | 2.1 | 23 |
| a kind, met 16 times | 192 | 2.8 | 70 |
| parts, 5 arrangements | 960 | 1.5 | 640 worlds of new arrangements |
| parts, 40 arrangements | 7,680 | 2.7 | 2,900 |
| parts, 40 arrangements, larger worlds | 7,680 | 4.1 | 1,900 |

- **None of the tests here was long enough to earn the practice back.** Experience pays only for a learner that meets many more worlds than it practised on, or whose practice worlds were worth learning anyway.
- **More practice saves more per world but is paid back later.** Whoever expects few new worlds should practise little.
- **In computation** the memory is cheap: about 100 CPU seconds for a kind, 610 to 750 for an alphabet of parts, against 960 and 3,600 for further practice of the network on the same worlds.
- **For real training of neural networks** the balance is negative (conclusion 16).

## 7. What the system found and what Claude built

- **Found by the system** (extracted from the records without selection, `AUTONOMOUS.md`): the programs invented in worlds (delays, latches, running peaks, gates), the libraries of its lives, the training rules, the edits of its own improver, all with the rejected candidates.
- **Built by Claude:** the learners, the language of programs, the order "explain first", the practice on damaged learners, the starting programs of the improver, the experiments, the diagnosis in section 4. None of this is an achievement of the autonomous learner. `HYPOTHESES.md` keeps the two histories apart.
- **Known ideas used:** Gaussian processes, learned kernels, program induction with a growing library, recognition models trained on dreamt programs, successive halving, sign-based optimisers. No novelty is claimed for them.

## 8. The next decisive experiment

**What stands between this system and dramatically cheaper learning?** Two things, as far as the experiments show.

1. **It cannot choose the form of what it keeps.** Experience pays where the memory's form fits the environment: whole kinds (E18), one law per channel (E21). Where the shared parts are smaller, the gain falls from a factor of 2.1 to about 1.5; where nothing in that form is shared, it is gone (E20).
2. **The worlds leave little room.** A learner without memory needs about 5 experiments, one that is told the kind 1.4. No learner could show a factor of ten here.

**The experiment.** An environment in which a learner without experience needs at least 50 experiments and one that knows the parts fewer than 5. Its mechanisms are built from shared parts on two levels, parts of parts. Practice on 10, 30, 100 and 300 kinds. Four learners get the same evidence: no memory, memory of whole kinds, memory of channel laws, and a new one that splits the laws it has learned into smaller recurring pieces and decides by its own later predictions which size to keep. A learner that is told the parts gives the ceiling. The laws are written after the freeze.

| Result | Meaning |
|---|---|
| The self-splitting learner beats the memory of channel laws, and its cost keeps falling up to 300 kinds, by more than a factor of ten in total | experience can make learning dramatically cheaper; the form of the knowledge was the obstacle |
| It is no better than the memory of channel laws | finding the form is the unsolved part; more experience does not replace it |
| All stop below a factor of three although the ceiling is above ten | keeping parts is not enough, whatever their size |

**First step.** Check the environment before any learner is built: 50 and 5 experiments must be measured, not assumed. Two earlier plans here failed at exactly such an assumption (E12, conclusion 17).

## 9. Deviations, defects and negative results

- **Amendment of the freeze.** 19 jobs crashed at the start of the third block, because an architecture used only in the confirmation had never been run with several copies. Fixed before any result of that block existed; no finished record used the module; the draw was kept (`FREEZE_1.json`, `FREEZE.json` key `amendments`, `superseded/amendment_1/`).
- **Looked at incomplete results.** Claims 13 to 15 were computed once by hand with two of three new learners. Rules were frozen and nothing was changed.
- **Changed before the freeze.** The arms of claim 7 were replaced by the strongest learner after a rehearsal had shown that an older one was being judged. The margins stayed.
- **Defects of the first cycle** with evidence and results after correction: `PREVIOUS_EXPERIMENT_AUDIT.md`.
- **Second confirmation.** Its jobs were first refused by the recorder because of an unknown label, before any world was made; the label was set outside the frozen files. In one new kind the defining event hardly ever happened; its threshold was corrected before the draw, without any learner having run.
- **Third confirmation (E18).** One training job of the rival crashed on rounding before any exam had run; it was repeated with a guarded calculation outside the frozen files (`mend.py`). Rules K3 and K5 had been made stricter before the freeze. The kind `old_power` was left out from the start, because its worlds cannot be used.
- **E20.** My first evaluation averaged control networks into the learner and reported harm. It contradicted K2, which is how the error was found. The rule was not changed; the evaluation was corrected and has a test.
- **E21.** Three of the thirty new laws were corrected before the draw because they grew without bound; only a test of the laws themselves had run, no learner.
- **Statements that changed with the last development jobs.** An earlier draft said that no trained policy beats the hand-written rule in physical worlds (11 worlds; with 88 they are slightly ahead), that practice of improvers with exchanged results is worth exactly nothing (one of three trainings; with all three +0.11), and that practice in physics makes no difference with 20 real curves (one training; with three it harms). No verdict rested on them. They show how little the first tenth of a study says.
- **An abandoned plan.** Section 8 once proposed to train a policy for the first experiments, provided a privileged planner needed at most a third of the experiments. It needed 1/1.6 (E12). The policy was not trained.
- **Failures and what was learned from each:** `FAILURE_LEDGER.md`.
- **Human comparison:** not tested. No human reference number is given.

## 10. Deliverables and reproduction

`DELIVERABLES.md` says for each of the 30 deliverables whether it exists, which records prove it, and what is missing. Traces of real investigations are in `TRACES.md`.

```
PYTHONPATH=src python experiments/swm3/discovery2/run.py go "A0.*,E*,G.*,C[0-9]*,TRACE.*" 4   # runs whatever is missing
PYTHONPATH=src python -m swm2.discovery2.audit --full                                          # verdicts, repeated jobs, broken implementations
PYTHONPATH=src python -m swm2.discovery2.later                                                 # jobs registered after the freeze
PYTHONPATH=src python -m swm2.discovery2.report                                                # tables, figures, traces, costs
```

| Archive (outside git) | Bytes | SHA-256 |
|---|---|---|
| `discovery2_records.tar.xz` | 174,403,196 | `5bce0cb8f5690b55fe1bd9a278c98eeb73a55fb62c4a47a643cc5b19448f1b97` |
| `discovery2_records.tar.xz.packs.tar.xz` | 320,521,972 | `51a5076dea326a164cd661e1c4e1cb1cf8621891576d8652b5ef09a4805312f0` |

The first holds every record and all checkpoints below 12 MB, the second the 30 large packs of worlds, which the commands above also rebuild. **Test in an empty folder: passed.** Seven jobs repeated from nothing gave the archived numbers exactly; audit and all four confirmations gave the same verdicts.

The archive with all records and checkpoints is outside git; `MANIFEST.json` lists every file with size and hash, `CLEAN_CHECKOUT.md` the test of the archive in an empty folder.
