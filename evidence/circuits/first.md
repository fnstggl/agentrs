# One more discriminating question was needed

Development screen only, no promotion. Eight simulated circuits and eight rewired twins. The host independently solves nodal equations with NumPy. Each scalar meter reading is rounded to six decimals after an unknown affine calibration. Ten switches have two settings each. Wires 0 and 1 move together for the first eight tests. Pairs were required to differ meaningfully somewhere in the domain. The host and learner were written by the same developer.

[Initial random search](screen.log) found a canonical graph matching the host in two of eight at each budget using 20,736 trees per fit. That screen used one side and passive measurements. It is not a matched comparison. Next, five scalar calibration readings per two-input device drove enumeration of arithmetic expressions, rejecting 1,724. It yielded addition and the reciprocal of a sum of reciprocals. The solver enumerates 4,624 ten-input shapes built from the two induced operators, using associativity and commutativity, then infers the placement of knobs. This is a constrained symbolic grammar. The generative assumption that every input is used once was supplied. The physically equivalent response of a circuit need not determine its literal wiring.

The first printout [shape.log](shape.log) used row 1 as the high anchor for normalization over the entire domain. This was wrong for a full domain in binary order. Its fit used the correct anchors. The [correction](check_again.py) uses the last row for the full domain. Both printouts retained. One problem still had a 6.94% discrepancy.

[Live pilot](pilot.jsonl) used seven individual changes, then the largest disagreement between complete responses. The shape search discards equivalent placements under symmetry. At 16 it locked a local lookup computation tree in the original D01 VM. The output was an affine least squares head, fitted again at 32 on the same VM. A child interpreter ran all 1,024 settings. A cut clamps one input of the last combining operation to code zero. Restoring recovers all VM bytes and predictions. Cold inference knows the same operators and shape catalogue, uses the same rows, processes the most restrictive changes first, and can rebuild at 32.

| Within 1% of full range on 992 unseen settings | 16 | 32 |
| --- | ---: | ---: |
| Continuing | 98.02% | 98.02% |
| Pooled reconstruction | 98.02% | 100% |
| One connection clamped | 7.37% | 5.99% |

At 16 one of 16 failed. [Why](audit.jsonl). In pair 134 four distinct responses still fit at 15. Across every legal next setting, at least two can produce the same reading to meter precision. Even the best worst-case question could leave two. At setting 269 they predicted 20.19504, 18.02537, 19.65262, 19.65262. One twin got the repeated answer. Refitting the selected wrong graph did not help.

[Post-hoc repair](early.jsonl). Start considering complete configurations one purchase sooner, at 14. Minimize worst remaining ambiguity among distinct responses. Now the ambiguous twin gets to test setting 293 after 269, distinguishing 20.19504 from 18.02537. Every full-domain error is below 0.000015% of full range for both continuing and cold fits at 16. The latter is given the same settings. This is an internal diagnostic, not independent evidence for acquired experimental strategy. The first six probes are scripted, the rest use a designed rule. The cold algorithm can derive the same hypothesis from the readings. Stop the series-parallel screen here. Further trials on this task cannot supply the required advantage over reconstruction. No all-in resource or transfer claim.

From evidence, run python -m circuits.screen, circuits.check_shapes, circuits.check_again and circuits.live as modules, then circuits.diagnose, circuits.early and circuits.summarize on the published logs. Tests use python -m unittest test_circuit. Each stage prints its results. CPU times vary. The search counters omit some host and deployment work. The early probe diagnostic uses the recorded meter and new in-process simulated replies. Retain the original development ledger and all holds.
