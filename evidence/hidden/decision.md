# G2 remains open. Retire this pilot.

A register can be inferred without assuming that the last answer is the
state. The old visible latch cannot fit any of the eight changed tapes
at 16 or 32, even allowing every action assignment and both start bits
(wire.restart). All eight simple controls were solved for every possible
finite stream by 16. This is a development result on four related
histories, not generalization across independent sources.

Correct complete streams of 24 readings, 128 per device, 512 per class.
Each purchase supplies a reset and 12 labelled steps. Missing scores zero.
The aligned cold solver uses exactly the same donor and paid words.
Every live/cold score below also ties per device, including the failure.

| arm | binary | ternary |
|---|---:|---:|
| passive continuation 16 | 365 | 45 |
| live 16 | 368 | 78 |
| cold 16 | 368 | 78 |
| reverse 16 | 368 | 76 |
| wider cold 16 | 368 | 78 |
| replace new register read with zero 16 | 0 | 1 |
| sham or restored 16 | 368 | 78 |
| live 16 frozen and refit at 32 | 368 | 78 |
| passive revised 32 | 447 | 347 |
| live revised 32 | 484 | 321 |
| cold, reverse or wider new 32 | 484 | 321 |

The post-16 gain requires reopening the graph. A two-entry output refit
alone yielded zero. Only 2/8 live graphs at 16 and 4/8 revised graphs at
32 are exact by reachable product exploration. One ternary deployment
(401) was missing at both checkpoints. All its failures count. A flat
200k-node rebuild at 32 got three binary systems exactly. Holding the
16 graphs, simple keep and relabel were each 512/512 even without growth.

## Why further output fitting fails

Every inexact exported live or revised model has a distinguishing word
whose entire route uses already visited addresses. At 16 on device 401
binary, 05 and 55 bring the program to the same pair of register values
(2,0). A following 0 must produce 1 and 0 respectively. The second
case was purchased. No readout of those registers and command can
satisfy both. collision.py pairs each shortest counterexample with a
paid prefix and computes the minimum possible number of errors even
using all test labels to choose an arbitrary output at each address.
On the seven changed devices with working exports, 1538 of 1680 wrong
bits at 16 and 165 of 171 after revision at 32 are unavoidable unless
the state update or input to the output changes. This conditional
diagnostic excludes the absent device. It is never used for selection.

A binding is an action assignment to a learned control fragment.
refine.js returns only the first internally consistent wiring per
binding. study.js merge offers a second completion by changing missing
entries only. Two wirings can fit every label yet disagree on how
observed transitions compose. In 24 of 32 ternary purchases every
offered complete forecast was wrong. One other purchase fell back to
passive. All four teachers contained a correct quotient. The five-state
selection in 401 refines the correct three-state partition. This does
not establish that selecting the larger one caused its failure.

## Cost and veto

The live cache reuses refutations, but a cold search sees more
constraints at once. Across the four ternary cases cumulative live
search and planning through 32 took 9.75 process CPU seconds versus
0.24 for cold reconstruction on supplied words. These are descriptive
single-run timings. The latter excludes buying and the former includes
it. Donor work, deployment and validation are separate. No matched
all-in efficiency claim. See work.txt and the individual receipts for
rejected branches, timeouts and CPU. The buyer is engineered and uses
a fixed horizon. Neither learned selection nor the independent G2
controls are satisfied. No stage advancement or further device panel.

## Reproduction

From this directory run node test.js and node check.js. Recreate the
two passive runs with node passive.js and node rebuild.js redirected
to their respective JSONL paths in a scratch copy, then python -I
audit.py and python -B rescore.py. Use an empty output directory copy
without pilot*.json or teacher*.json for node pilot.js (exclusive
creation). Timings vary. node replay.js checks the 128 active decisions
against the stored commitments. python -B confirm.py emits verified.jsonl
from the saved runs, using a fresh isolated Python interpreter per
available graph and head fit. python -B report.py emits findings.txt,
python -B collision.py emits collisions.jsonl and python -B work.py
emits work.txt. Grade generation succeeded with 415 actual deployments.
The initial diagnose.py aggregation stopped on absent ablation keys
for the missing graph (incomplete.txt). report.py explicitly includes
the six unavailable ablations as missing in 480 scheduled slots without
inventing executions. No test label, hidden ID or verdict enters study.js.
