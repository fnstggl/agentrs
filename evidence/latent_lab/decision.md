# D09 • rival creation worked locally, investigation failed

Old model: the answer depends only on the current symbol and the
previous symbol, with a separate start. An entire alternate register
program had to agree with the paid history and predict the full reply
to a new 12-press experiment before seeing it. The first correctly
challenged distinction had to survive deployment and beat its own
removal after both refits. See screen.md and lock.md.

All eight grapheme starts were consistent with the old representation.
On 7/8, a new rival predicted the complete measured reply, the very same
edit was selected and its removal reduced the number of correct held
streams at both fits. The eighth got the critical bit but missed the
full reply. Only nine of 170 local dissent forecasts were confirmed.
Only 2/8 word starts were consistent at the outset, neither produced
a strict witness. These devices permute letters on two fixed alphabets.
Eight permutations are not eight independent discoveries. The training
mechanisms overlap. The register vocabulary, search and challenge score
are engineered. Only the prior over transition roles came from practice.

## Why the learning algorithm loses

The acquisition score in latent.js gives a new uncovered pair 1 point.
A possible disagreement on an already observed pair gets 1 plus a
positive log-weighted bonus. The penalty for spending the entire budget
on conjectures while ignoring elementary cases is zero. The initial
permutations exclude immediate repeats. A key with no observations
backs off to the majority at that symbol. On both simple controls this
made every adjacent repetition wrong. The learner left 56 of 336
pair/start cells unseen across eight runs of each control, including
all 48 repeats. It got 11/1,024 whole streams right. Spending on missing
cells first got 1,024. All 4,032 missed bits per control were repeats.
Errors on unseen cells account for 1,002/1,301 grapheme errors and
1,528/2,231 word errors. Even assigning the best binary head with
knowledge of held answers cannot repair any of the bit errors at 16.
This oracle lower bound on error uses the minority count in each
of the two frozen feature bins. It is diagnostic only.

| Correct 24-press streams out of 1,024 | Grapheme | Word | Keep | Relabel |
|---|---:|---:|---:|---:|
| Live, same graph at 16 and 32 | 306 | 135 | 11 | 11 |
| Remove first challenged register or first edit | 290 | 120 | 11 | 11 |
| Untrained prior | 366 | 228 | 286 | 286 |
| Frozen investigation | 305 | 87 | 11 | 11 |
| Passive later evidence | 544 | 440 | 848 | 848 |
| Buy missing pairs first | 532 | 484 | 1024 | 1024 |
| Rebuild from the same 16 | 306 | 135 | 11 | 11 |
| Rebuild from the same 32 | 743 | 706 | 1024 | 1024 |
| Known library on live 16 or 32 | 1024 | 1024 | 1024 | 1024 |

One initial word delivers 12 labelled actions, so 16 words mean 192
readings. The bit counts and final positions are separate in summary.json.
Each triplet is whole streams, correct bits, correct final bits. The
uniform arm reruns acquisition. Do not attribute the entire live gap
to ranking. Sham and restoration reproduced every score. The cold
reconstruction is structurally equivalent by design. These are strong
negative results. Retire the boundary source. Hold G2 and all later gates.

## Execution

Code frozen at b24102f76a7f00ebe1f88ddc81122942a83ec3f9. The concurrent
branch advanced independently before result publication. Search and
grading executed in separate V8 invocations, using the saved acquisition
data. check.js replays every recorded word and alternative, checks the
covered-pair predictions, recalculates fitted heads and compares D01-subset
execution to the direct recurrence. It shares the service and grading
implementation. Each graph and head was reloaded locally. No clean child
process or independent confirmation. The executor was offline. The JS
runtime used Intl.Segmenter with English locale. Unicode versions can
differ. The CommonJS entry point is supplied for Node replay. The Node
CLI itself has not been run here. No matched all-in efficiency claim.
The raw acquisition files pair kinds 0/1 in part a, 2/3 in part b.
