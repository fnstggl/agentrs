# What experience changes in a paired investigation

[Locked design](https://github.com/fnstggl/agentrs/blob/dc3f006efe6ad3c95031e60c7c5db38c9e453dc1/evidence/transfer_twins_plan.md) · [Production call for this experiment](transfer_twins.cjs) · [Original paired contrasts](node_original/transfer_twins_results.json) · [Replay contrasts](transfer_twins_results.json) · [Mechanism challenge](check_transfer_twins.cjs)

**The learner used replies to revise the programs it deployed. Its method of selecting the questions failed the locked comparison.** This experiment uses a fixed procedure for learning and asking, with execution on unseen compositions. A benefit from feedback does not by itself demonstrate invention of a new structure.

For each of 48 independent histories, learn two alternative decision surfaces from four indirect tasks each. Each has 40 candidate variants. Apply all 80 to the same 576 deeper graphs. The recipient starts with eight measurements for which two hidden mechanisms agree exactly. The worlds have the same graph, nuisance readout, inputs, noise and offers. They need different surfaces in general. Keep both histories with no difference on the offers. Truth at the grading inputs stays hidden from the investigator.

Before each of eight purchases, sample 64 fitted explanations. Favor a measurement separating pairs which also disagree elsewhere. Discount extreme differences. The rule sees only unlabeled offers and the replies it has purchased so far. The selection formula is supplied. From the revised distribution at 16, export 16 programs containing executable gates and wiring. Refit each after serialization, first on the actual 16, then on all 32 without changing the programs. Score on 96 independent questions per recipient.

| Buyer or intervention | Own 16 | Same 32 after commitment |
|---|---:|---:|
| Predictive disagreement across offers | .011221 | .011006 |
| Maximum variance | .011413 | .011160 |
| Uniform random ordering | .012453 | .012759 |
| Plan once at eight | .011596 | .011351 |
| Other twin guides purchases, own replies for decisions | .011588 | .011453 |
| Empty practice prior, same purchases | .047495 | .043538 |
| Same purchases, other replies for decisions | | .028848 |
| Entire program set from other twin | | .029771 |
| Full restart from all 32 | | .011041 |

* **Learning.** Mean error fell from .023947 to .011221. The paired gain was .01273 [.00644, .01999]. Fifteen of 96 recipients got worse. Refitting the original programs on the same 16 instead of revising them cost .01841 [.00828, .03327].
* **Decision.** On the same 32-row refit, substituting replies at fixed purchase IDs cost .01784 [.00845, .02939]. Swapping the whole exported set cost .01877 [.00901, .03071]. In both comparisons the readout always sees correct labels. These interventions measure the effect of choosing a different computation.
* **Memory.** Removing the learned surface bank and using an uncertain quadratic prior at equal candidate count cost .03627 [.01532, .06649] at 16 and .03253 [.01477, .05732] after the common refit. This comparison changes both experience and representation family. It cannot isolate experience alone.
* **Investigation.** Buying changed with replies in 42 of 48 histories, including a different unordered set in 39. The gain over crossing only what the buyer heard was .00037 [−.00028, .00102] at 16. Against variance it was .00019 [−.00042, .00113]. Against random it was .00123 [−.00214, .00460]. These differences are unresolved. The 32-label restart comparison was also unresolved. There is no basis for claiming a twofold savings in evidence.
* **Scope.** The final mass favored the correct context in 79 of 96 cases using a strict greater-than-half rule for the second context. The split types both came from practice. Conditioning the first eight inputs on agreement is a targeted diagnostic, not a population estimate. There is no trained blind research policy here. The fixed batch rule is blind to subsequent replies only when choosing the questions.

## Does this require choosing a different graph?

We repeated program inference using only the modal tree from the eight-row export for every later candidate. On common refits its loss was .021217 versus .011006 with free wiring, a gap of .01021 [.00269, .02073]. Keeping more than one graph available appears useful. This intervention also removes model averaging over trees. It does not isolate learning to invent a graph.

With the single tree enforced, replacing the replies still cost .01725 [.00785, .02874], close to the unrestricted .01784. Even the cheap choice between only the two practice means on that tree had a .01531 crossing effect, though its absolute error was .02674. In 84 of 96 unrestricted decisions the multiset of tree IDs stayed identical when substituting replies on the same purchases. **The feedback effect alone cannot establish learned wiring.** Deciding which fitted gate to apply suffices to produce a large effect. These comparisons were designed after seeing results and use the same data.

The variance buyer selected exactly the same eight-element set as the proposed rule in 37 cases. Crossing the buyer changed that set in 78 cases yet gave a small uncertain loss difference. Drop the current question heuristic as a research priority. The informative contrast is a case where neither previously learned surface is sufficient and the old wiring cannot be rescued by changing the gate.

## Cost and verification

The original Node run took 89.80 seconds summed across histories, including 38.16 seconds for host preparation and shared training. Each history consumed 256 direct component examples plus 256 indirect practice examples. Each recipient used eight initial and eight selected labels before the common additional 16. The common refit and restart must be charged separately from early deployment. Across the original experiment training used 2,654,208 candidate fits. The seven nine-prefix runs, same-ID intervention and restart per recipient used 287,539,200 candidate fits in total, plus 41,472 fresh readouts. This includes the controls and unsuccessful investigations. A single live trajectory uses 414,720 candidate fits. Feature tables are cached. Cheap comparators could skip intermediate fits. No equal wall-time or human comparison is implied.

**Correction after recovering the original records.** The table above uses the [Node 24.24.0 run](node_original/), which included the Python reader and five rejected corruptions. The V8 replay in the parent directory (758.90 seconds) uses the same source and seeds. My original statement that every primary interval agreed was incorrect. All intervention trajectories except the variance control matched in their selected IDs. In eight variance trajectories the first divergent decision had variance below 3e−30 in both runtimes. Rounding decided which of several effectively identical scores won. At 95725 on the second twin alone that changed loss by .03883. At 16 the V8 variance error was .011009, giving an info advantage of −.000212 [−.000501, −.000010]. At common 32 it was .010848, advantage −.000158 [−.000422, .000015]. Both versions fail the registered acquisition criterion. Neither is independent replication. Future tests should define ties prospectively. The Node mechanism check took 54.38 seconds. Its V8 reconstruction (317.56 seconds) recomputed the live and wrong-reply outcomes without the stored answers and checked restoration. All 96 pairs match the archived records exactly. Use the Node checker below to compare the forecast traces as well. The interval code matches the prior NumPy reader on the inverse test and the original twin summaries. These are checks of our own work.

Run the 12 batches from the design in a clean checkout for reproduction. To verify the archived original without regenerating, use the files under node_original instead of the parent for the 12 batches and check output. For a freshly generated set use

```bash
node evidence/check_transfer_twins.cjs $(printf 'evidence/transfer_twins_%d.jsonl ' {0..11}) > evidence/transfer_twins_check.jsonl
python evidence/audit_transfer_twins.py
```

The Python reader reports each comparator as absolute loss, paired gain, lower and upper limits, gain omitting the best history, wins and pass flag. The [JavaScript reader](audit_learning.cjs) gives those values names. The two formats differ. The unit of uncertainty is the history, with twins averaged before resampling.

[Batch 0](transfer_twins_0.jsonl) · [Batch 1](transfer_twins_1.jsonl) · [Batch 2](transfer_twins_2.jsonl) · [Batch 3](transfer_twins_3.jsonl) · [Batch 4](transfer_twins_4.jsonl) · [Batch 5](transfer_twins_5.jsonl) · [Batch 6](transfer_twins_6.jsonl) · [Batch 7](transfer_twins_7.jsonl) · [Batch 8](transfer_twins_8.jsonl) · [Batch 9](transfer_twins_9.jsonl) · [Batch 10](transfer_twins_10.jsonl) · [Batch 11](transfer_twins_11.jsonl)
