# G2 stays open after 576 development cases

[Parser registration](refine_plan.md), [context registration](context_plan.md), [segmentation registration](segment_plan.md). Each block has its own fresh devices. Compare arms within a block. The displayed accuracy is agreement on the final display over all 268,435,456 length-14 inputs, counted by two recurrences. Exact recovery requires equality on every finite input, including short prefixes. One observation here is a whole command sequence. At 16 the learner has already seen 144 displays, counting resets.

## What improved

The [parser reader](lab/refine.py) can backtrack after a bad early merge and purchase words on which consistent explanations disagree. On the 36 depth-two recipients, exact recovery improved from 9 to 20 at 16 words. Paired 95% interval for the difference was +18.9 to +41.2 percentage points across histories. But 18 were recovered even without the explicit alias incentive. That contrast includes zero, and wide cold search matched the 20. At 32 the frozen live graph recovered 27, fresh reconstruction 36. The static library solved all 64 escapes. Keep and relabel showed no harm. In the transaction task 57 of 64 perfectly fit at 16 yet none was exact. See [all results](refine_result.json).

A [context tree](lab/context_graph.py) with learned functions between visible states had no feasible hypothesis for 51 of 64 fresh transactions at 16. It scored .574 versus .671 for wide search and .662 with random questions. Aggressively exposing contradictions can hurt when every model left is wrong. On remappings it achieved .907, with only 23 of 64 exact. [Full context results](context_result.json).

The [segmented program](lab/segmented.py) also infers an early exit command and which histories share an action map. These are engineered degrees of freedom added after observing failure. Wiring is estimated from the transcript. This is within-family development.

| At 16 sequences | Transaction | Remapping |
|---|---:|---:|
| Previous learner | .607 | .907 |
| New solver on previous purchases | .883 | 1.000 |
| New solver on random purchases | .830 | .971 |
| New solver on own purchases | .945 | 1.000 |
| Same observations, no early exit | .617 | 1.000 |
| Same observations, no sharing | .949 | .912 |
| Edited edge cut, refitted | .753 | .784 |
| Cold reconstruction | .945 | 1.000 |

The two primary contrasts survived. On transactions the improvement versus disabling early return had interval +.303 to +.354. On remappings sharing gave +.055 to +.126. Only the transaction task benefited from the new buyer over the old buyer with the same solver. Fresh refitting at 32 recovered 14/64 and 64/64 exactly. Rebuilding the structure at 32 recovered 42/64 and 64/64. See [all arms and costs](segment_result.json). The same algorithm applied to the same transcript at 16 ties by design. No efficiency or retention claim.

## Why 53 wrong graphs could fit every observation

In [a separate post-hoc audit](lab/segment_diagnose.py), the true kind of context survived search for all 64. The unrefitted compiled predictor was exact on 14. Of the 50 errors, 47 first diverged at a map entry for which this caller was unobserved and multiple equally weighted alternatives predicted different destinations. In three cases the solver picked a coarser partition. Refitting altered six behaviors and left 11 exact. In 48 of the final 53 failures a three-command witness sufficed, in five it took four. For instance on 41000000, commands 2,0,3 should change the display from 2 to 3. The export changes it to 0.

The same 16 transcripts each uniquely determine the answer **if given** the true form of the transaction protocol and searching its six acknowledgment permutations. This privileged diagnostic never participates in the gate. The evidence can identify the mechanism under a relational model. The current edge-wise prior separately estimates each mapping, so it misses that a discovery about one transition can constrain another. [All shortest witnesses](segment_diagnosis.json). Retire the parser, transaction and remapping cohorts as optimization targets. Test whether the learner can discover relations between transitions from experience on other structures. Keep E–H locked.

## Replay

From evidence/ with Python assertions enabled, use three empty directories. Concatenate numbered parts in lexical order. The archives include all original timings. Regenerated trials can differ in timed search. Only use the published synthetic data.

```sh
mkdir -p /tmp/{refine,context,segment}90
for x in refine context segment; do
  cat "${x}"_archive.txz.b64* | base64 -d | tar -xJf - -C "/tmp/${x}90"
done
python -m lab.refine_report /tmp/refine90 | cmp refine_result.json -
python -m lab.context_report /tmp/context90 /tmp/refine90 | cmp context_result.json -
python -m lab.segment_report /tmp/segment90 | cmp segment_result.json -
python -m lab.segment_diagnose /tmp/segment90 | cmp segment_diagnosis.json -
python roadmap.py next development.jsonl
```
