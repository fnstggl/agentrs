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
