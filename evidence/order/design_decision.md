# Event-order study closed. Keep variance scoring over ordinary offers

[Registration](https://github.com/fnstggl/agentrs/blob/357a23ac10d4d2d7043a2c7ebdfe4d675bec6f68/evidence/order/design_plan.md) · [Records](design_results.json) · [Failure](design_errors.json) · [First study](decision.md)

**G2 remains open.** The new buyer was allowed to construct half of its 32 offers per purchase. It interleaved sampled explanations, filled in the remaining positions and queried the input that split its forecasts most evenly. The previous active buyer applied the same scoring rule to 32 random offers. In 16 fresh histories, the new buyer often used its extra ability (185 of 256 decisions on the crossed tasks), but the primary comparison failed.

| One broken connection, 32 jobs | 16 words | 32 words | Exact at 32 |
|---|---:|---:|---:|
| First constructed offer |92.81%|94.24%|19|
| Precommitted after opening |96.06%|96.06%|24|
| Active, all offers random |99.32%|99.59%|31|
| Active, half constructed |99.43%|99.68%|31|
| Fewest unsupported links on those observations |99.43%|99.68%|31|
| Full batch search on those observations |99.43%|100%|32|
| Bypass second required event and refit |82.94%|84.22%|0|
| Restore and refit |99.43%|99.68%|31|

The 16-word difference against random offers was +0.11 percentage points [0.00,0.33]. Against the stronger precommitted schedule it was +3.37 [0.81,5.78]. The latter fell short of a positive lower bound on the original panel. At 32 the respective differences here were +0.09 [0.00,0.27] and +3.62 [1.37,5.85]. Intervals resample the 16 histories, keeping both twins together. Fixed-budget development diagnostics with a supplied host and action generator. Each score averages 512 independent test words per job. Output votes are refit at each cap. The cold baseline may reselect. Both active systems were exact on all 128 other jobs, including three and four linked events, unchanged cases and output inversions.

## Failure mechanism

The two buyers each failed on one member of the same pair in history 87206. They failed on different members. Only 20 of the 32 live transcripts uniquely specify the pattern within the supplied grammar at 16. Three had a tie at the top. In the one incorrect live export, ten programs remained. Both 8369 and 8374 were equally likely. The ranker selected 8369 by lexical order. Choosing the query nearest a 50/50 split over all predictions did not settle this particular tie. The answer at 20 contradicted 8369. A frozen monitor cannot repair that transition by assigning different output labels. As a diagnostic after grading, 83699999999999999999 separates the candidates. This word was never fed back. See check_design.py, which reconstructs every live prediction from the original observations and independently infers the edges.

## Limits and decision

Every target fits a supplied family of 5,850 possible sequences with a label flip. The partial-match rule and state machine compiler were written by the researcher. The live structure is executable and the edge matters. Every live choice on the crossed jobs is replicated by the cheap rule using the same data, and the full fixed library ties or wins. No claim of autonomous representation invention. The active buyer made 3,958,444 candidate-word checks on the crossed jobs, plus 129,772 rankings and 65,570 sampling search steps. The previous active buyer made 4,049,326 checks and 132,897 rankings. Batch enumeration consumed 508,141 and 851,740 checks given the transcripts at the two caps. Neither these counters nor the number of labels imply a matched end-to-end advantage.

Keep the simpler offer mechanism. Retire the event-order proxy, including the failed pilot and both panels in the record. A discriminating successor must require structure outside the initial fixed family and compare against a cold solver able to generate the same structure. Exact replay remains a separate obstacle under the original gate. A deterministic solver with the same state, randomness, observations and full work allowance can reconstruct all updates. A strict gain against that particular solver cannot be inferred from a tie. The original thresholds remain in effect. No E-H work released.

## Reproduction

Run from evidence/order with Node 24.24 and Python 3.12. Each history has its own file. To regenerate, run node design.mjs H for H from 87201 through 87216. On executor reconnection the first Node audit of the previous panel failed because importing order.mjs also launched its command-line handler with the argument audit. Restricted both CLI entry points to import.meta.main. No learning code, thresholds, seeds or results changed. The previous three reports reproduced byte for byte, as did all 16 new acquisition logs and their summary.

```sh
node design.mjs summary 872*.json | cmp - design_results.json
python check_design.py | cmp - design_errors.json
node export.mjs 870*.json 872*.json | python verify_vm.py | cmp - vm_checks.json
```

For each saved decision the export command recompiles the selected pattern and its saved two votes. The verifier sends only that serialized program into an isolated Python process running the repository VM. It checks the complete transition and output table on all ten symbols from every reachable state, and verifies restored graphs and frozen live topology. This checks deployed semantics across runtimes. It cannot establish independent generalization to a different source or exclude a shortcut in the supplied grammar.
