# A world I did not make: does what was found in some formulas of physics make others cheaper? (`formulas.py`, `values.py`; written 07:10 UTC 2026-12-30, first practice running, nothing registered)

**Why.** All registered gains so far (V91, V94, V95, V100) were measured in worlds whose operations, kinds and readouts I wrote. What returns between problems there was put there by me. In the public list of 74 formulas of Udrescu and Tegmark (2020, "AI Feynman") nature and the authors of a textbook decided what returns.
**World.** One problem: the inputs of one formula (2 to 9), each uniform between 1 and 5 as in the public list, in units of their own, among 2 to 5 columns that do not matter, in any order; the formula's value cut into 2 to 5 classes of any sizes alike by rank, names of the classes shuffled, noise 0, .1 or .3 of a standard deviation. The learner is not told which formula it is, whether it was met before, which columns matter or how many.

## The six questions

1. **What exactly is missing?** At 32 labels the strongest conventional learner loses .83 (every second one of the 74 formulas: 37); told the columns that matter .71; told the formula's value .42; at 256 labels still .45 against .18. The room is in the *computation*, not in the columns.
2. **Two explanations.** *(a) Nature reuses computations:* what was found in earlier formulas, tried on other columns, takes a good part of the room, on formulas never met as well. *(b) Only repetition pays:* a stored computation helps where the very same one returns and nowhere else.
3. **What each foretells.** (a) a lead on formulas whose equal is not in memory, falling with their likeness to the nearest one stored but not to zero; (b) a lead on returning formulas only, none or harm on the others.
4. **Mechanism.** From one rich problem (1,024 labels) a small net finds the one number the classes are cut from, and the columns that matter; it is stored by rank (*propose, validate on held-out rows, retain*). In a problem with few labels every stored computation is tried on the columns, alone or with a smooth remainder of the same columns, under one exact evidence that also pays for the number of ways to place it (*retrieve, apply*). Forecast alone and mixed evenly with the strongest conventional learner.
5. **Controls.** The same mechanism with a memory of computations found in *alien* problems (random smooth functions of as many inputs, same labels); memory without the asked formula and all that order rows alike (likeness above .99 under some order of the inputs); true formulas instead of found ones (privileged); value told (ceiling).
6. **Falsifier.** On formulas without an equal in memory no lead over the strongest conventional learner, or none over the alien memory.

## Room, before any learning (41 formulas of volume I, true formulas as memory; gain over the strongest conventional learner, both mixed evenly with it)

| | 16 | 32 | 64 labels |
|---|---|---|---|
| all formulas known, which one is not told | +.128 [.077, .180] | **+.236 [.173, .299]** | +.268 [.202, .333] |
| the asked one and its equals taken out | +.072 [.036, .107] | **+.115 [.075, .154]** | +.124 [.081, .167] |

Belief on the right formula .24, .68, .80. Both explanations are alive; (a) has about half of the gain of repetition *if* the past is known perfectly.

## Rules

Practice on **volume I** only (41 formulas). Volumes II and III (33 formulas) serve for one registered reading of a frozen learner that lived through volume I, then a list of formulas I have not written down yet. Said openly: the conventional learner, the columns told and the value told *were* run on every second formula of all volumes (the numbers under 1.), and the formulas are public, so I know them; no learner with a memory has been run on volumes II and III.
Units of inference are formulas. Always reported: likeness to the nearest stored one, returning formulas apart, every formula, the whole bill in labels, and the change of the lead between 16, 32 and 64 labels.
**Limits known beforehand.** Every input has the same range in every problem, so a stored computation needs no correction of units; the readout is by rank, which suits a learner that looks for one number; 41 formulas are few.

## Practice on volume I (08:16 UTC 2026-12-30)

**A number is found.** From 1,024 labels a small net finds the value behind a formula with a rank likeness of .987 in the median (.89 in the mean), the right columns in three of four problems; where there are only two classes the order far from the cut cannot be known.
**First screen, all 41 formulas stored, even mixture with the strongest conventional learner, gain at 16, 32, 64 labels:** own memory +.088 [.010, .166], +.240 [.178, .301], +.210 [.165, .254]; the asked formula and its equals taken out +.015, **+.123 [.078, .167]**, +.114 [.080, .148]; alien memory -.035, +.068, +.070; own without equals over alien +.050 [-.004, .103], +.055 [.028, .082], +.044 [.020, .068]. At 16 labels the memory alone is far too sure (-.19).
**Recall with edits** (`edits.py`): inputs may stay empty (a part of a stored computation) and one column may be joined to its number (a larger computation). First 21 formulas, equals taken out: .876 to .855 at 32, .705 to .658 at 64 labels.
**One life through the book** (`book.py`, `formulas_life.py`): every formula met once in the order of the book, forecast from its first labels, then lived, scored, stored; the trust in the memory and in each ordinary learner is learned in the same life. Two lives, formulas 11 to 41, 28 of 31 without an equal in memory:

| over, at 16, 24, 32, 64, 128 labels | |
|---|---|
| the conventional learner with a trust of its own | +.024 [.005, .042], +.039, **+.060 [.028, .091], +.100 [.071, .129], +.084 [.062, .106]** |
| a memory of alien computations | +.004, +.015, +.030 [.006, .053], +.032 [.012, .052], +.033 [.016, .051] |
| nets nobody taught | -.003, +.001, +.024 [-.002, .051], +.043 [.019, .066], +.032 [.014, .050] |
| **a person's sixteen primitives** | -.009, -.025, -.019 [-.042, .004], **-.038 [-.056, -.020]**, -.012 [-.029, .006] |
| the first ten formulas only | +.012, +.010, +.023 [-.004, .050], +.018 [.004, .033], +.012 |
| the true formulas as memory over own | +.012, +.034, +.006, +.037 [.014, .061], +.032 |

**Said as it is.** More than half of the gain is the *form* (one number, few columns, a smooth remainder, edits), which I built and which works with nets nobody taught; what was *found* is worth about .03. Sixteen primitives written down by a person do better than twenty to forty computations found by the learner.
**Changes before registration, for reasons given here and not tuned:** (1) `Habit` counts which item and which part of it was used, smoothed twice, so that parts used again and again become likely; ablation *no habit*; (2) a second pass: every formula once more, as another problem, when each was met exactly once: how much is one encounter worth, counted in labels; (3) wider search with many labels.
**Packet BOOK1** (`formulas_packet.py`): the same world closed for the GPU worker's researcher: 41 lived problems, 107 asked ones in one shuffled order, no names. Mine is answered by the same frozen learner.
