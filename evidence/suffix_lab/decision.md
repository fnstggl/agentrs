# D09 decision • retire this source, retain the conventional solver

Development only. Frozen code 8ce95a63. All 96 cases retained.
An independent table calculation within the same project replicated
2,336 fresh fits and checked the locks. The replay shares the oracle
and compiler. The carry product check uses separate reference dynamics.
There is no independent sign-off or confirmation.

## Whole sequences correct, out of 2,048 per row

A sequence has 36 actions. A paid word supplies 12 actions and 12 labels.
Sixteen devices per row, paired by seed. The first column scores
the deployment chosen at or before 16, freshly fitted at both 16 and 32.
Other columns allow new structure. Eq uses ordinary merge on failure.

| Source | Lock 16 and 32 | Cold 16 | Cold 32 | Eq 16 | Eq 32 | Pilot 16 |
|---|---:|---:|---:|---:|---:|---:|
| Integer | 2048 | 2048 | 2048 | 2048 | 2048 | 341 |
| Unicode | 793 | 914 | 1461 | 914 | 1461 | 914 |
| Keep | 2048 | 2048 | 2048 | 2048 | 2048 | 2048 |
| Inverse | 2048 | 2048 | 2048 | 2048 | 2048 | 2048 |
| Unseen positive weights | 1920 | 1920 | 2048 | 2048 | 2048 | 0 |
| Same weights with hidden output memory | 2048 | 2048 | 2048 | 2048 | 2048 | 0 |

On output memory every selected operation had the two-state carry table
and toggle code 8. With the transform disabled, whole-stream accuracy
fell to zero even at 32. The edge cut left 1,558 correct, so it did
not erase the entire gain over the pilot. Relabeling states or restoring
the transition recovered 2,048. Independent carry and history recurrence
proves the intact graph on all finite words for all 16 devices, and
finds counterexamples to every cut. The full conventional solver is
also exact. On Unicode, final-bit scores at 32 were 1943 for the lock
and 2011 for cold, hiding much of the whole-stream difference.

The program searches under a strong assumption. A latent signal is an
associative combination of delayed effects. A two-bit history can toggle
the output via any Boolean table. Reversibility, associativity and
behavioral deduplication reduce the 130 operations to two, XOR and
addition with carry. The new variants are inside the supplied grammar.
This is structural recovery. It cannot establish open-ended invention.

## Why carrying evidence failed to confer an advantage

The solver caches eliminated candidates and extends surviving graphs.
For each new sample it can either reject the graph or keep it unchanged.
With full coverage, each tap is uniquely determined under each assumed
operator and transform, by causal inversion from earlier taps. A conflict
is permanent. If a first symbol is missing, it defers. Thus an unlimited
cold run using the same grammar recovers the same feasible set, apart
from record ordering. Both use the same tie break. Every revised graph
was byte-identical to its reversed restart at 16 and 32 (192/192).
This is a reason to reject this approach to demonstrating a quality
advantage. A compute advantage would need separate matched measurements.
Timers here are partial, exclude deployment and some rejected work, and
do not warrant any such claim.

On positive weights seed 5103, symbol 0 occurred 45 times in 192 paid
positions but never first. The learner chose random (predicted .822,
balance .813). recover returned partial for all 32 hypotheses. Ordinary
merge got 0/128. Balanced and pilot probes both got 128/128. Even-pivot
equation solving recovered weights [13,11,4,12] from the same random data.
The failure lay in the inversion algorithm as well as acquisition.

## Learned buyer versus simple coverage

Buyer utility is whole-word success minus .01 per extra word after eight.
Scores below exclude any later compulsory evidence. Word totals cover
16 devices each. The fixed rule stops on a complete inversion and balances
initial symbols otherwise.

| Unseen source | Learned utility / words | Blind | Swapped | Fixed rule |
|---|---:|---:|---:|---:|
| Positive | .8625 / 248 | .9075 / 176 | .9075 / 176 | .9700 / 176 |
| Output memory | .9700 / 176 | .9025 / 184 | .9450 / 216 | .9700 / 176 |

No positive lower bound over every rival is possible. The cheap rule
also beat learned choice on Unicode (.5051 vs .3322). Keep and inverse
showed zero observed accuracy harm. Sixteen devices cannot establish
the required two-point harm bound. No learned-buyer credit. No G2
pass. Keep stages E through H gated. Drop this proxy after two rounds.

## Replay

From evidence, run the following. Execution times vary.

    base64 -d suffix_lab/train.xz.b64 | xz -d >suffix_lab/train.jsonl
    cat suffix_lab/final.xz.b64.* | base64 -d | xz -d >suffix_lab/final.jsonl
    python -m suffix_lab.recheck suffix_lab/final.jsonl suffix_lab/train.jsonl | cmp - suffix_lab/verdict.json
    python -m unittest suffix_lab.test_pilot suffix_lab.test_mixed

The replay refits the training policy and verifies decisions using logged
features. Rerun python -m suffix_lab.final to reconstruct acquisition
and the clean VM evaluations. Do not use these public cases as fresh data.
