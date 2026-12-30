# G2 hold. Retire workflow optimization.

[First study](workflow_decision.md) · [Plan](separating_plan.md) · [Buyer](lab/separating.py) · [Deployment](lab/separating_study.py) · [Results](separating_result.json) · [Host audit](separating_audit.json)

A new set of 320 synthetic recipients, eight fresh histories with eight base devices each, five variants per base. Same first 14 sequences including six active purchases. Two final paid words per arm. The new buyer redirects links, changes responses and splits a state to propose alternatives matching every observation. It searches the product of a pair of controllers for a shortest observable disagreement up to length ten. Its score rewards the share of rivals contradicted if the leader is right and coverage of unseen readout states. Only observable trajectories enter the buyer. Each variant uses the original chronological reader. There is a separate best-first cross on each transcript.

## Preregistered development decision

Primary group, 64 branching devices. Accuracy is mean final-display accuracy over every length-14 word. Exact requires equality on every finite word from reset. Same graph frozen at 16 with a fresh readout for each budget, except the separate full restart.

| Method | Exact at 16 | Accuracy at 16 | Exact at 32 | Accuracy at 32 |
|---|---:|---:|---:|---:|
| Original | 14 | 85.58% | 17 | 86.02% |
| Construct rivals | 16 | 86.25% | 16 | 86.39% |
| Disable rival score | 9 | 83.81% | 10 | 83.92% |
| Coverage only | 9 | 83.81% | 10 | 83.92% |
| Original purchases, best-first | 16 | 89.09% | 21 | 89.65% |
| Rival purchases, best-first | 19 | 87.28% | 19 | 87.40% |
| Rival purchases, first edge cut | 0 | 61.50% | 0 | 69.15% |
| Rival purchases, full chronological rebuild at 32 | | | 41 | 96.49% |

Compared with original at 16, paired history 95% intervals in percentage points are −3.13 to +7.81 exact and −2.59 to +3.54 accuracy. Compared with coverage, +6.25 to +15.63 exact but −0.56 to +4.99 accuracy. Eight histories only, 20,000 paired resamples. The mechanism fails the joint rule. Partial CPU for the two final branch decisions and updates averaged 140.8 ms versus 76.6 ms original, excluding common prefix, environment, deployment, evaluation and prior practice. No matched compute claim.

At 16 exact solves increased from 41 to 52 on loop, and 20 to 25 on disjoint signatures. Final-display accuracy shifted 98.64% to 98.79% and 92.90% to 93.39%. All 128 no-change and relabel cases stayed exact. These secondary results do not replace the primary test.

## Why it did not solve the problem

In the exploratory host analysis, before the fork, 61 of 64 branching devices had a second legal routing with the same signatures and every observed answer. Hold one such rival per device fixed, choosing a shortest separating witness without looking at later answers. The new buyer's final two purchases ruled out 33 of those 61 alternatives. Original ruled out 35. This is one witness per device, not the whole uncertainty set. Afterward 45 of 48 inexact rival deployments still had a legal alternative. Identifiability is a real issue even inside the generating family. It does not prove a different wiring caused every error.

The actual algorithm has a second problem. On 24 of 128 branch decisions no population was left, so a random word was used. On another 34, no prediction in the proposed panel matched the entire paid reply. In 36 cases a nonleading candidate got the reply right when the leader did not. No immediate empty population followed those 36. This does not establish that the successful rival survived. In construct(), rivals affect the question and are discarded. In buy(), extend() updates the previous pool. Many plausible edits change one response on a cloned state. Counting them equally can prioritize redundant or irrelevant differences. The hardware-independent conclusion is limited to these choices and this generator.

Every chronological cold restart reproduced the same graph from the same data. The first edge cut is destructive, and the edit sequence restores the graph exactly. This study does not rerun the library comparison or establish D09. A full restart at 32 changes the graph and wins decisively on branching devices. Keep this as an engineering reference. The original 16-to-32 freeze remains mandatory.

## Decision

Retire this proxy after two substantive studies. Do not spend another round ranking nearby mutations. In a new independently specified source, the falsifiable change is to let the reader retain and execute the challengers that made a paid prediction, grouping them by future behavior. Compare against discarding those exact same challengers with the complete transcript held fixed, including cold reconstruction with the same constraints. Measure whether correct alternatives survive, then whether they win after refit. Keep the separate chronological identity check. A claim of strict improvement over any equal-total-work restart including exact replay is impossible when the procedure is fully replayable. Resolve that experimental distinction explicitly before using a narrower restart class. No change to the gate or ledger.

## Reproduction

Code frozen at ebf85ad before panel generation. Cases in test_separating.py use other seeds. Every arm reconstructed with recorded replies only and matched the recorded policy events, graph and non-timing counters. Grading used forward and backward path counts. The 640 live deployments used isolated interpreters. Internal verification, no external replication. To repeat from evidence/ with assertions enabled:

```sh
d=$(mktemp -d)
cat separating_archive.txz.b64.* | base64 -d | tar -xJf - -C "$d"
python -m lab.separating_report "$d" --replay | cmp separating_result.json -
python -m lab.separating_audit "$d" | cmp separating_audit.json -
```

Regenerate with python -m lab.separating_study DIRECTORY HISTORY for history indices 10 through 17 using one new directory. Times vary. Figures in the JSON report give differences in fractions relative to each matching reader (rivals minus arm, or rivals_batch minus batch arm). Counterfactual routing checks apply to the three structural groups only.
