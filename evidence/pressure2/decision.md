# A change in questions, a tie with reconstruction

Hold G2. Retire the pressure bank after the two planned rounds. No human comparison, recursion or independent external replication. No promotion to E.

Study frozen at 3cb972330168ee11a04ea4f65e19d9279e7c3495. All 16 paired histories, 80 devices. A trace contains 32 commands with a gauge reading at every step. Thus 16 traces cost 512 readings, not 16 scalar examples. The solver starts with the ordinary switch dynamics, a count decomposition and an engineered finite-state search. It learns the wiring, exceptional component and local transition table. No named fault template in that search. It uses a designed controller and a fixed purchase horizon. This is limited program synthesis, not evidence for a general learned research policy.

## Primary result

Each entry uses the same 384 free control readings per device. Single exported graph locked after 16, fresh map at both endpoints. Restart is free to reconstruct using all acquired evidence at each horizon. All differences in the last column are percentage points against that restart. Intervals are paired over wirings.

| Fault | Traces | Live % | Restart % | Fixed % | Cut % | Live minus restart with 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Confirm | 16 | 100 | 100 | 97.07 | 98.14 | 0 [0, 0] |
| Confirm | 32 | 100 | 100 | 98.14 | 98.14 | 0 [0, 0] |
| Retry | 16 | 99.54 | 99.59 | 94.42 | 95.26 | -0.05 [-0.15, 0] |
| Retry | 32 | 99.54 | 99.79 | 95.26 | 95.26 | -0.24 [-0.73, 0] |
| Lag | 16 | 99.84 | 99.84 | 95.56 | 96.39 | 0 [0, 0] |
| Lag | 32 | 99.84 | 100 | 96.39 | 96.39 | -0.16 [-0.49, 0] |

Every lower bound vs frozen is positive. Every lower bound vs restart fails. The 16 further traces changed no live score. Of 48 fault cases, 45 had exactly the same exported graph bytes for live and restart at 16. Cutting one memory transition while preserving its immediate output hurt each fault with positive paired lower bounds. The cut retained an advantage over the frozen library at 16, failing the stronger destruction requirement. All 48 restorations recovered the bytes. Harm on keep and reverse was zero, including both empirical upper bounds. No conditional rescue.

## Exact behavior for all finite control sequences

Each cell counts devices out of 16. These counts use reachable-state verification with the frozen output fit at 16. The crossed arm restarts at 16 using the other fault's experiment choices with this recipient's actual replies. The blind script had limited practice and is a weak control.

| Fault | Live | No alternative destinations | Blind | Restart 16 | Crossed restart 16 | Restart 32 | Cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confirm | 16 | 13 | 5 | 16 | 16 | 16 | 0 |
| Retry | 15 | 15 | 2 | 14 | 8 | 14 | 0 |
| Lag | 15 | 13 | 4 | 15 | 14 | 16 | 0 |

The three kinds are paired within 16 histories, not 48 independent samples. No fault has a strictly positive exactness lower bound for live over removing the new alternatives. Over the wrong acquisition schedule only retry shows a positive secondary exactness interval (+37.5 points [6.25, 68.75], unadjusted). No general feedback advantage inferred. Policy, solver and seeds changed relative to the first study. The comparison between rounds cannot isolate a treatment effect.

## Two failures, one ambiguity

Both wrong live graphs occurred on 319420. The wiring was right. The affected chamber was wrong. All 512 training outputs agree with the true system. In the final four paid traces, both rival chambers received exactly the same local event stream. The last 16 passive traces reveal 20 errors per device after the graph has been frozen. See failure.log. The implementation in pressure_questions.variants changes destinations inside the incumbent cell and generate designs suffixes there. Once a competing placement disappears, testing that cell more thoroughly may leave the real alternatives indistinguishable.

A post-hoc general counterexample constructor (lab/placement_witness.py) relocates the generated subgraph to each other component. It uses the joint command alphabet and breadth-first search over just the displaced and retained states. No simulator, recipient label, true fault or learned-law ID goes into word construction. In each failure, precisely one move still matched all observations. On [8720, 0, 8720], the two candidate predictions are [2, 0, 1] and [2, 0, 2]. On the original independently recorded counterexample [9024, 288, 9024], the relocated version predicts the true final 1 instead of 2. This is a constructive non-identifiability certificate for the purchased evidence. It is not an extra experiment credited to the original graph. It does not prove relocation solves every other sequence, particularly for retry. No third pressure study.

## Accounting and interpretation

275 distinct VM deployments counted within devices. The independent regrade checked 309 distinct graph and head pairs within device including crossover, recomputing the shortest failure length under a second command partition. The study consumed 49.00 parent plus 27.76 child CPU seconds including practice, controls, failed search and checking. Regrade and crossover added 10.29 seconds (1.13 on the 48 extra pooled fits). On fault devices the live procedure including acquisition used 7.46 CPU seconds versus 0.96 for pooled fitting alone. These scopes differ and timing is host-specific. No all-in speed claim. Rejected search attempts are included in logs. The first audit smoke failed from an argument count mismatch, fixed in the reader before auditing the trial. No measurement was regenerated. Both logs and the original reader are preserved.

A complete ordered transcript can be replayed with the same initial state and procedure. A faster solver using it can reconstruct a graph that was hard to discover from passive evidence. The practical value of the acquisition policy and the incremental value of carrying the reasoning state are separate. Keep the strong pooled solver. The next independent system should allow multiple simultaneous changed components and measure the value of retaining transferable structure under a fixed total work cap. Carry across competing locations as well as local laws. Supply the same learned memory and ordered transcript to cold controls. No advantage may be credited for withholding these.

## Recheck

From evidence run python -m lab.pressure_read pressure2/main NEW_DIRECTORY to replay the checks and write a separate set of crossed results. Run python -m pressure2.confounded and python -m pressure2.witness for the two diagnostics. Timing fields vary. Read plan.md for thresholds and report.json for every comparison. The regression logs refer to the selected suite only.
