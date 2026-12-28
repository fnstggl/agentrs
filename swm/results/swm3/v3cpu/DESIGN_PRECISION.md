# Does an invented operation become more precise with experience, and faster than an ordinary network would? (written 20:50 UTC 2026-12-28, before the campaign's code)

**Where this comes from.** V58: the precision of the invented operation is what costs most in the next problem. Two reasons were seen on old development origins. (1) The first search misses the right place although the evidence knows it; a second search with the pairs known helps (wave, nearer). (2) The learned space has a ceiling (nearer: best point .920, truth .836). A free correction beside the point, fitted on twelve origins with a prior that keeps it small, went through the ceiling (.922 to .881) in four seconds; on one or four origins it does nothing or harm. For angle neither helped: the search sits in a wrong place.

**Mechanism.** An operation has three ages. *Found*: one origin, inside the learned space, where the prior does most of the work. *Searched again*: from the second origin on, all origins judged together on their known pairs. *Loosened*: from four origins on, point plus a free function (300 random cosines of all scales, normal prior on their weights), so that evidence can say what the space cannot.

**Experiment.** For every operation and trained learner one history of 16 origins. After 1, 2, 4, 8 and 16 of them a body is made by each arm and exchanged in the recipients' common state exactly as in DESIGN_BODIES.md (6 other origins, 5 problems, true pairs and found graph).

| Arm | |
|---|---|
| climbed | revision by gradient from the first find (what `stream-dev` and `cultures-dev` do) |
| again | second search at every doubling |
| loosened | second search, then the free correction |
| **network** | the conventional way: a network of two inputs with free weights, no learned space, trained by gradient descent on the same evidence of the same origins **with the pairs given to it** and the best of several starts by that evidence, for at least the seconds of *loosened* |
| true, unchanged | as before |

**Two explanations.** (E) Experience makes the representation better, and the prior from practice makes it better sooner: the loss of *loosened* falls from 1 to 16 origins, stays below *climbed*, and below *network* at few origins; at 16 origins the network may catch up. (F) What is learned after the first origin is negligible, or an ordinary network does the same from 4 origins on: then the learned space is only a good starting point for the first origin.

**Decisions** (32 rows, new; true pairs for the mechanism, found graphs for its use; four operations averaged within a training, t over four trainings, R000043/F90). (1) Growth: loosened at 1 origin minus loosened at 16 at least .02, lower bound above zero. (2) Kept as revision: loosened over climbed at 16 origins at least .01, lower bound above zero. (3) Better than ordinary training: loosened over network above zero at 2 and 4 origins; at 16 whatever comes is reported. If (3) fails, the claim is "a conventional network with grouped origins and known pairs does the same", and what remains of the mechanism is finding groups and pairs. With four trainings these intervals are wide; what is not decided stays exploratory.

**20:55 UTC, before the plan.** The rest of the screen came in: a free correction from four origins costs a little (nearer .922 to .915, angle .875 to .898, wave 1.060 to 1.068, length .874 to .878), from twelve it gains where the space is the limit (nearer .922 to .881) and is even elsewhere (angle .876 to .873, wave 1.051). It is therefore added from the **eighth** origin on, scale .3. The network's seconds are those of the stage of *loosened* at the same number of origins, at least three starts of 300 steps. In the campaign the second of the two given pairs is another pair of the origin's inputs if the origin has only one true pair.
