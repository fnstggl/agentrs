# Disagreement was abundant. Correct explanations were scarce.

[Prior study](spool_decision.md) · [Locked design](spool_probe_plan.md) · [Buyer](lab/spool_probe.py) · [Caller](lab/spool_followup.py) · [Results](spool_probe_result.json) · [Support audit](spool_probe_audit.json)

**G2 remains open. Retire buffer optimization.** Eight fresh practice histories with 20 recipients each including 64 harder cases. At each purchase, the new planner follows pairs of proposed circuits backwards from their visible output, then constructs a prefix that separates the two predictions. A chosen sequence costs ten key presses and reveals the full output trace. The original planner scores 32 random sequences with the same disagreement rule. Its choice is adaptive. Both planners have 8 setup sequences and 8 purchases, then 16 passive follow-ups. The benchmark was designed here and has few independent mechanisms. It is not a general software benchmark.

## Primary result failed

All-input equivalence at 16 after refitting the shared output projection. Each group has 32 recipients.

| Method | Short | Long | Splice |
|---|---:|---:|---:|
| Choose among random sequences | 32 | 18 | 10 |
| Synthesize disagreement sequences | 32 | 17 | 11 |
| Permute synthesized prefixes | 32 | 12 | 8 |
| Synthesize without retaining survivors | 32 | 18 | 8 |
| Rebuild on synthesized observations | 32 | 18 | 11 |
| Rebuild at 32 including later observations | 32 | 32 | 24 |

The 95% paired whole-history intervals for exact gains over random were [−34.38,+31.25] and [−31.25,+37.50] points on long and splice. Against shuffled prefixes they were [−12.50,+43.75] and [−25.00,+40.63]. The broad intervals preclude an equivalence claim. The new planner selected a synthesized slot on 351 of 512 hard decisions. All 64 hard transcripts differed from the original. Disabling retention of correctly predicting candidates changed 34 of 64. Dropping retention at fixed transcript in the earlier study tested a different causal link.

The corresponding live final-display accuracies at length 14 were 94.68% and 94.81%, versus 95.26% and 94.74% for the cold solver on the same 16 observations. At 32 the same live graphs still solved only 17 and 11 exactly. Removing output sharing left zero exact hard solutions at either point. At 16 accuracy then fell to 77.17% and 80.13%. Keeping every output weight separate can assign arbitrary defaults to unvisited states. The shared-decoder assumption matters enormously. The edge intervention removed every exact structural solution, yet on long the remaining shared accuracy of 78.28% exceeded the small library's 77.41%. Restoration was exact. Keep and relabel stayed exact on 64 of 64. Equal quality per unit of all-in computation remains unestablished.

## Why did this fail?

The exploratory [diagnostic](lab/spool_probe_audit.py) checks each forecasting graph against all reachable host states only after scoring. Of 512 hard purchases, 505 had disagreement, 245 had no complete matching forecast, and just 66 included an exactly correct circuit. An incorrect graph can predict a particular probe correctly. Of the 36 failed recipients, 19 lacked any correct finalist and 17 had an exact finalist that lost selection. Ten had an exact circuit at some point before deployment. Counting distinct guesses equally and favoring short circuits are engineering choices. The data do not establish that changing either alone will fix the problem.

The useful finding from the buffer studies is that applying hidden consistency constraints while constructing circuits improved both shared and flat refits. A strong fresh solver uses that same inference. No evidence here justifies a strict advantage of carrying a search over replaying every update. Do not narrow the restart baseline to obtain a pass. A different scientific question is whether the learner can acquire the representation language itself. On a separately authored source, hold the transcript fixed, transplant only a learned proposal procedure, compare coverage of correct executable graphs before ranking against equivalent practice with an unmodified procedure, and require improvement to survive a new readout and equal-budget reconstruction. Keep the replay identity as a control. No later stage opened.

## Reproduce from evidence/

The code and plan were frozen at a8392f59 before the panel. The verifier recomputes practice memory, replays the target policy using recorded replies, checks each forecast backwards, verifies the deployed program in isolation at both budgets and checks terminal scores with state-pair counting. This is internal verification. No measurements were taken from sealed runs.

```sh
d=$(mktemp -d)
cat spool_probe_archive.txz.b64.* | base64 -d | tar -xJf - -C "$d"
for h in {20..27}; do mv "$d/grade$h.jsonl" "$d/saved$h"; python -m lab.spool_probe_verify "$d" "$h"; cmp "$d/grade$h.jsonl" "$d/saved$h"; done
python -m lab.spool_probe_report "$d" | cmp spool_probe_result.json -
python -m lab.spool_probe_audit "$d" | cmp spool_probe_audit.json -
```

For a new copy use python -m lab.spool_followup DIRECTORY HISTORY in one empty directory for histories 20 through 27. CPU times vary. No stage marker or earlier result changed.
