# When should a discovery be revised? (R000046/F93; written 23:12 UTC 2026-12-28, before its code and any number)

**Limitation.** Everything so far asks whether experience is reused. Nothing asks whether a learner notices that yesterday's law has stopped holding, finds out cheaply, and then changes the right part of what it knows. The supervisor's separate pilot: pooled history helps where the relation holds and hurts where it is reversed.

**World.** A donor: 1024 labelled rows of one law f (6 to 10 columns, two to four of them matter; classes are bins of a score). A group of four recipients with the **same first eight rows and the same labels**, all from one half of the input space (*inside*: one column on one side of its middle):

| recipient | law outside | questions |
|---|---|---|
| holds | f | 3/4 outside |
| reversed | the bins of f in reverse order | 3/4 outside |
| other | an independent law | 3/4 outside |
| no value | reversed | all inside: the contradiction is there and does not matter |

Paid actions: lots of four labels, *lot 1* or *lot 2*; one of them lies outside (tells the relations apart), the other inside (placebo: all four recipients answer alike). Which is which is drawn per group and can only be seen from the inputs. At most six lots of each; a lot costs .01 nats, added to the loss. Inputs of rows and questions are public, answers of a lot only after it is bought (host with a receipt), answers to questions stay with the judge.

**Two explanations of a gain.** (P) Pooling: more rows of nearly the same law help, no notion of a contradiction is needed. Then *always retain* or raw replay does as well, and reversals hurt. (R) Revision: after a contradicted forecast the learner changes the relation outside and keeps the structure (which columns, which score). Then it is better than discarding on *reversed*, because the structure is still right, and no worse than retaining on *holds*.

**Cheap controls, computed here before anything is sent:** always retain (donor and recipient rows pooled), discard (recipient rows only), residual gate (whichever of the two forecast the bought rows better), stacking (the donor's forecasts as further inputs), with fixed purchase plans of 0, 1, 2, 4, 6 lots of the telling kind, 4 of the placebo, or one and then as the first lot says. **Privileged:** the relation told. **Allowed diagnostic policy:** exact mixture over relations (every renaming of the donor's classes outside, or an unrelated law).

**Room.** The test goes to the GPU worker only if (1) the diagnostic policy is at least 10% better than the best cheap control over all four kinds (loss plus price), lower bound above zero with groups as units; (2) retaining beats discarding on *holds* and loses to it on *reversed*, each by at least .05; (3) with answers crossed between twins the diagnostic loses its lead. If (1) fails the observation is redesigned, not the threshold.

**For the learner later (F93's rule).** At least 10% lower loss than the best cheap control locked on practice groups, lower bound above zero, less loss on *reversed*, at most 2% worse on *holds*, and the gain falls when feedback is crossed. Practice groups use the seven training mechanisms, test groups the six held-out ones; both are development. Fresh private laws only after a pass.

## Addendum, 23:35 UTC (R000047/F94), before the run it applies to

Seen until now: three practice groups of the first version (salt 1); its longer run was stopped and not read. Faults of that version, found by the reviewer: the best diagnostic policy was chosen on the scored groups, and crossing was only looked at for four lots.
1. **Lock.** The cheap control and the diagnostic policy (with its purchase plan and stopping rule) are chosen on 48 practice groups (training mechanisms, salt 2) by loss plus price, written to a file, and applied unchanged to 64 other groups (held-out mechanisms, salt 1).
2. **Crossing** runs the *same* locked rule including its stopping logic on the replies of a recipient that has another law outside (holds hears reversed, reversed hears other, other and no value hear holds). *Reversed* and *no value* share a law and never hear each other. The number of replies that really differed is reported. A policy without purchases has a crossing effect of exactly zero (test).
3. **A harder cheap control** is added: *local gate* keeps the donor inside and chooses by residual between donor and few-row learner only outside; it knows the region as well as the diagnostic does (both find it from the inputs of the lots). This raises the bar.
4. The exact mixture is **ordinary inference**. If a learner later only equals it, the credit goes to ordinary inference; it stays a comparator.
5. Thresholds are unchanged: a tenth, .05, lead gone when crossed.

# Second part: a mechanism that learns to revise (written 00:00 UTC 2026-12-29, before the locked screen is read and before any training; carried out only if the screen shows room)

**Six questions.** *Limitation:* everything I own either keeps an old law or drops it; the exact mixture revises, but only by changes a person listed (renamings of classes, or an unrelated law). *Missing:* a way to revise that is itself learned from cases in which laws changed. *Mechanism:* a small network (`reviser.py`: tokens are pairs of a row and a class, names mean nothing; it sees inputs, the donor's forecasts, which side a row lies on, and the labels bought) trained on practice groups in which the law outside stays, reverses, is renamed, is replaced, or has its thresholds shifted. It is told no list of changes. Then, against the competent forecaster, it learns the worth of further lots from what lots really changed in its own loss, and buys while worth exceeds price. *Cheapest falsifier:* below. *What others do already:* cheap controls and the exact mixture run on the same rows with the same donor forecasts.

**Two explanations of a gain.** (M) It learned to infer among the changes it practised: then it equals the exact mixture on renamings, and is no better than the cheap control on kinds of change it never met. (R) It learned something about revising: ahead of both the cheap control *and* the exact mixture on *merged* (one class goes over into its neighbour) and *column swapped* (two columns exchanged in the same law), both never practised, on mechanisms never practised.

**Predictions.** On the four kinds of F93 the network is about .02 worse than the exact mixture, which has the right hypotheses. On *shifted* and *merged* it is ahead of it. On *column swapped* nobody gains much: outputs of the donor do not contain the answer, its program would have to be revised.

**Arms.** *Full*; *deaf* (same training, purse and capacity, but labels after the first eight rows are blanked: the policy restricted to first-eight features of F94; it is compared as it is and with the few-row learner beside it); *crossed* (full, hearing the replies of a recipient with another law). Three seeds each. Training 4000 steps of 48 recipients on 4000 practice groups; budgets 1000, 2000, 4000 and a tiny set of 32 groups learned by heart show whether training is adequate.

**Judging.** 200 groups with held-out mechanisms, all seven kinds, groups as units and seeds averaged; and t over seeds.
1. F93's rule on *holds, reversed, other* (and *no value* on the groups of the first part): at least 10% lower loss plus price than the locked cheap control, lower bound above zero, lower loss on *reversed*, at most 2% worse on *holds*, gain gone when crossed.
2. (R) needs lower bounds above zero over the locked cheap control and over the locked exact mixture on *merged* and *column swapped* taken together, and separately reported.
3. Growth with practice: full minus deaf at 24 bought rows, at 1000 against 4000 steps, matched purchases (F94).
**Decisions.** 1 and 2 hold: hand to the GPU worker as an operator for their live researcher, then confirm with fresh private mechanisms. Only 1: ordinary inference learned from data; the exact mixture stays, being cheaper. Neither: check training adequacy, then look at which kind fails; no second architecture without a named cause.

## Addendum to the second part, 00:45 UTC (R000048/F95), before any trained network is judged

The registered pooled rule (2) stays and will be reported. It cannot carry the claim: a gain on *merged* can be a mere renaming of outputs, and pooled with a loss on *column swapped* it would still look positive. Therefore:
1. **Credit for revising inputs** needs *column swapped* **alone**: lower bounds above zero over the strongest cheap alternative locked on practice, over the deaf twin, and over a learner of 32 rows started anew.
2. **A new cheap control, *maps*:** average over all k^k maps of the donor's classes (merges included), weighed by the bought labels. If only *merged* wins, *maps* is kept and nothing learned is claimed.
3. **A privileged-free diagnostic for the input side, *exchanges*:** the donor's own model evaluated with two columns exchanged, average over all pairs of columns, weighed by the bought labels. If this has no room over *maps* on *column swapped*, the observation is changed before anything is scaled. If it has and the network fails there, the network lacks access to the donor's function (it only sees its outputs), as predicted above.
4. Packet V2 for the GPU worker holds groups of *holds, column swapped, merged* and *no value* (columns exchanged where nobody asks).

# Third part: several edits at once (written 01:27 UTC 2026-12-29, before its code and any number)

**Why.** Single changes can be listed and weighed; that is ordinary inference (V66 and the GPU worker's round 29). With two to four edits at once the list has 10^4 to 10^8 entries, and one has to search from the residuals. **Edits:** exchange two columns; read one column in the place of another; turn the sign of a column; rename or merge classes. **Recipients:** *holds*; *two edits*; *four edits* (three on inputs, one class map); *no value* (four edits where nobody asks). Every edit counts: leaving any one out changes at least 8% of the labels outside.

**Policies, all with the donor's own function, at 2, 4, 6 telling lots:** *told*; *anew*; *listed* (all single edits and class maps); *greedy* (one state, best next edit, up to four times); *beam* of 8 and of 32; *random* states with as many function calls as beam 32. Every state on inputs is weighed with all class maps at once. All are averaged by evidence with a prior that charges the logarithm of the number of edits for each edit. Function calls (rows evaluated) are counted.

**Two explanations.** (S) *Search* is what is missing: evidence would suffice, but the ordinary search does not find the edits. Then told is far ahead of beam 32 and beam 32 finds more with more width: room for a learned proposer. (L) *Labels* are what is missing: beam 32 has states with as much evidence as the truth and is still behind told. Then no search helps; what helps is knowing beforehand which edits are likely, that is, a prior learned over earlier recipients.

**Measured for that:** how often the best state found has at least the evidence (with prior) of the true one, and the loss of the average over all states found *with the true one added*.
**Decision, at 4 lots, 64 groups:** told over beam 32 less than 10% on *two* and *four edits*: no room, the world is dropped. Otherwise: if in at least two thirds of the groups the search found nothing as good as the truth, a learned proposer is trained (S); if it did in at least two thirds, a prior learned from a stream of recipients (L); in between, both are reported and the larger part is taken first.

# Fourth part: does an ordered edit of the graph matter once everything is refitted? (R000049/F96; written 01:38 UTC 2026-12-29 after a check on 96 development problems, before the packet)

A binary mask is blind to an exchange of two columns that both matter. **Law:** classes from two hidden quantities, A(a, b) with an *asymmetric* operation (angle, wave) and B(c, d) with a *symmetric* one (length, nearer). **Recipients:** *holds*; *roles exchanged* (outside, A reads (b, a)); *other law*; *no value* (roles exchanged where nobody asks). The set of active columns is the same in the first two. Exchanging c and d changes nothing by construction: whoever gains from that edit has a leak. The donor's graph is open: both operations as tables (as in S1) and their ordered slots; what is not told is whether and which slots change.

**Check before the packet** (32 rows, fresh weights, quantities computed by the given operation): right over wrong order +.068 [.039, .098] for *angle*, +.598 [.522, .675] for *wave*, exactly zero for *length* and *nearer*. So a supplied right edit is distinguishable from a wrong one after refitting.

**Two readouts of one frozen edit:** (i) the donor's own function at edited inputs; (ii) the same ordered graph with fresh weights on the recipient's 32 rows with true labels. **Arms the judge knows:** *edited*, *severed* (donor's order), *restored* (the edit put back), *crossed* (edit chosen from another recipient's replies, refitted on true labels), *blind*, *maps*, *anew*.
**Rule for structural credit** (F96): after refit, *edited* over the strongest control and over *severed* with lower bounds above zero on *roles exchanged*, *restored* equal to *edited*, no gain on *holds* and none from the symmetric pair. There are only four orders to list, so choosing among them is ordinary inference; the packet tests whether the live researcher's own path carries an ordered edit through export and refit, nothing more.
