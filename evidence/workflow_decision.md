# G2 remains open. The buyer helps, the retained search can be reconstructed.

[Locked design](workflow_plan.md) · [Learner](lab/workflow.py) · [All arms](workflow_result.json) · [Blind schedule and crosses](workflow_challenge.json) · [Membership](workflow_retrieval.json) · [Failure analysis](workflow_forensics.json)

One panel of 320 development devices. Results below are mean final-display accuracy (%) over all 4^14 command sequences per device after fresh readout fitting. Each column has 64 recipients under eight practice histories. A sequence provides multiple observations. The 16-word panel contains 128 commands and 144 readings, including resets. At 32 these numbers are 320 and 352. Keep and relabel were solved exactly by live on all 128. No human comparison.

| Arm | Loop | Branch | Disjoint signatures |
|---|---:|---:|---:|
| Source at 8 | 50.55 | 45.67 | 51.83 |
| Fixed library at 16 | 58.99 | 50.84 | 61.13 |
| Random buying | 83.80 | 67.88 | 82.65 |
| Disable disagreement in scoring | 85.11 | 66.81 | 80.51 |
| Trained fixed schedule | 93.27 | 79.58 | 90.43 |
| Freeze search at 12 or repeat preceding four, identical fit at 16 | 87.47 | 66.67 | 81.40 |
| Marginal prior, live observations | 96.28 | 61.97 | 96.31 |
| Retain only membership, live observations | 96.93 | 86.21 | 95.45 |
| Live at 16 or cold replay at 16 | 97.20 | 85.84 | 95.57 |
| Cut first edited edge | 69.82 | 59.37 | 69.72 |
| Best-first reconstruction at 16 | 98.22 | 89.42 | 94.95 |
| Same live graph, refit at 32 | 97.47 | 86.16 | 95.88 |
| Rebuild chronologically at 32 | 99.63 | 98.03 | 98.41 |

## What survived

The [additional acquisition test](workflow_blind.md) gave live minus trained schedule paired 95% intervals of +2.43 to +5.47, +1.70 to +11.25 and +3.48 to +6.85 percentage points at 16. Both use identical chronological inference. The [last four words](workflow_audit.md) also improve construction over both impaired controls at both refits. No target answers were required to replay all 2,560 recorded decisions, given the purchased replies. All 640 live exports checked in fresh interpreters. This is internal verification. A fixed disagreement formula, a forced budget and supplied action coordinates underlie the result. It does not demonstrate learning when to stop.

Whole-history paired resampling, 20,000 draws, only eight groups. These are development intervals without multiplicity correction. The predeclared joint-over-marginal test fails on loop. The membership-only diagnostic gives frequency minus list intervals spanning zero in all three groups. On foreign signatures even the batch uniform prior scored 97.49%. A learned list pruning familiar combinations is sufficient to explain much of the result. Membership and crossing the buyer with the second solver were exploratory.

## What failed

Even on identical data a second solver wins on two strata at 16. The edge intervention hurts but leaves a lead over the library. Other entry edges can still reach the new states. Restoration is exact. Renewing the graph on the full 32 exposes damage from a premature structural freeze. This is a diagnostic only. D06 still requires the same graph. Retain best-first as a comparator, including its cap and fallback.

Chronological reconstruction, starting empty with the same memory, builds the identical graph on all 320. For a deterministic update F, induction on the ordered replies reconstructs every state from the same starting state. This also holds for reproducible random keys. When a cold solver can replay all those updates under the same total allowance and skip buying, a strictly positive live advantage over that solver is impossible. This argument does not apply to a separate deadline after an edit, a different acquisition policy or a different memory condition. None replaces the original gate. Timings in the records are partial CPU costs. Solvers given the transcript do not pay the live buying cost. No all-in efficiency result.

## Where the errors occur

An exploratory [post-deployment check](lab/workflow_forensics.py) reproduced every structural population hash and checked all reachable state pairs. At 16, 86 of 192 are exactly correct. Of 106 errors, 17 had an empty final beam, 48 had no exact default completion before or after refit, 16 selected an exact program whose readout failed on refit, 16 missed another exact refitted candidate, and 9 had only a different pre-refit exact candidate. Absence here is relative to deterministic completion of survivors. It does not prove absence from the hypothesis class.

In an overlapping test, 73 of the 106 failures admit a second legal controller with the same signatures, same number of latent modes and a different routing row consistent with every paid reading. On branch this is 44/50. Another nine exact successes are ambiguous too. This is a lower bound based on one-row changes only. It does not determine the statistical probability of each explanation. Every discovered pair can be distinguished within ten commands. For branch 52000000, routing row 3 can be [4,4,1,3] or [4,1,1,3]. Commands [3,1,2,1,0] predict final display 0 versus 1. This uses privileged host information only after scoring. Test whether a buyer can generate such probes from observed data alone on fresh devices.

## Reproduction from evidence/

The pilot and fixtures are separate. The original report assertion compared the first post-reply population across distinct worlds and halted. Corrected to compare all pre-purchase fields, excluding only after and size. Scores, decision rules and runs unchanged. The later membership and host checks were added after seeing the panel.

```sh
d=$(mktemp -d)
cat workflow_archive.txz.b64.* | base64 -d | tar -xJf - -C "$d"
for set in cross list why; do base64 -d workflow_$set.txz.b64 | tar -xJf - -C "$d"; done
python -m lab.workflow_report "$d" | cmp workflow_result.json -
for set in challenge retrieval forensics; do
    python -m lab.workflow_$set "$d" | cmp workflow_$set.json -
done
```

To regenerate in a new empty directory, run each module with directory and history index 0 to 7, in order workflow_study, workflow_verify, workflow_audit, workflow_blind, workflow_challenge, workflow_retrieval, workflow_forensics. CPU measurements will vary. All original gate decisions and negative runs remain in force. No next stage.
