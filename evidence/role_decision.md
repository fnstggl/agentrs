# G2 stays closed. Rebuilding helps, but search can explain most of the gain.

[Registered experiment](role_plan.md) · [Learner](lab/roles.py) · [Caller](lab/reg_final.py) · [All records](role_fixed.jsonl.gz.b64) · [Scores](role_scores.jsonl) · [Paired intervals](role_result.json) · [Independent scoring code](lab/role_report.py) · [Related GPU and CPU patch tests](fixes89/README.md)

## What changed

The code now learns recurrent wiring patterns from earlier inferred devices. It removes the original command names and tries every permutation of the internal bits to produce a canonical structure. A pattern needs two past occurrences to enter memory. The editor proposes new bindings to commands, swaps roles or changes individual connections. It can also grow or delete a bit. We supplied the grammar and the search rule. One of eight histories learned no three-bit pattern. Every history stayed in the analysis.

A previous result exposed two distinct problems. In the [first panel](register_decision.md), 21 of 32 three-bit machines fit all observed answers, yet only three matched the true device on every input. Even among the training-perfect machines, most were observationally ambiguous. On 11 machines the search failed to find even a training-perfect answer. When two histories map to one address, a readout refit must assign both the same output. No number of weight updates can reconcile contradictory labels at that address. A new state or different transition can.

The new editor invalidates the population on each receipt and forbids export without a refresh. Its deployment graph at 16 is left alone. A separate branch continues updating after 16. The experiments use 32 devices per condition across eight prior histories. All numbers are terminal accuracy on new synthetic sequences. Each sequence exposes many outputs. Budgets 16 and 32 mean 144 and 336 displayed labels. The work on these sequences does not estimate performance on the workers' NESTED2 data.

## Original comparison

| Method | New bindings 16 | 32 | New combination 16 | 32 |
|---|---:|---:|---:|---:|
| Current graph frozen at 16 | .8662 | .8877 | .7479 | .7511 |
| Remove one learned binding | .7119 | .7223 | .6562 | .6649 |
| Fixed switch library | .5289 | .5369 | .4097 | .4180 |
| Same-memory cold search, 25 rounds | .9003 | .9203 | .7819 | .7909 |
| Same-memory cold search, 50 rounds | .9392 | .9525 | .8922 | .8951 |
| Cold search without memory, 25 rounds | .8615 | .8726 | .7786 | .7925 |

The live search spends 16 of 25 rounds before the last acquisition, leaving nine rounds with the full 16 sequences. Cold search uses the entire transcript in every round. The full proposal-count comparison fails at both endpoints. Cutting a binding causes a drop but leaves a substantial advantage over the small library. Restoration is exact. Keep and relabel score 1. For the 25-round cold reader, memory at 32 adds 4.77 points [1.45, 8.08] on new bindings but -0.16 [-5.54, 4.96] on new combinations. This is a prior on reusable layouts. No evidence of general invention from the memory contrast.

## Which evidence actually matters?

Every intervention clones the same 24-sequence state. The selection rule scores the entire candidate panel with the same true 32 sequences. Each winner gets a new output table fit on those 32.

| Proposal evidence | New bindings | New combination |
|---|---:|---:|
| Stop generating at 24 | .9496 | .8516 |
| Five rounds with incorrect final answers | .9161 | .8916 |
| Five rounds repeating the previous eight | .9669 | .9060 |
| Five rounds with the actual last eight | .9703 | .9163 |
| Restore the actual last eight | .9703 | .9163 |
| Start over with all 32, 35 rounds | .9871 | .9775 |

The true update changes the chosen graph versus stale on 11 and 22 of 32 devices. It beats stale by 2.07 [0.99, 3.41] and 6.47 [4.41, 8.83] points. Versus repeat the corresponding advantages shrink to 0.34 [0.04, 0.73] and 1.03 [-0.68, 2.97]. The second interval includes zero. This fails our joint criterion. Against the full restart, continued search loses by 1.68 and 6.12 points. On the new combination only 14 continued machines are equivalent for every possible sequence versus 26 on restart. At 16 only four live machines were exact. We checked 896 clean interpreter deployments, verified the four update histories and recomputed all ranks in the final panels and every score. The verifier does not reconstruct every intermediate discarded candidate.

## Cost sensitivity after seeing the results

[Code](lab/reg_cost.py) · [Rows](role_cost.jsonl) · [Bracketing comparisons](role_cost.txt). A proposal costs more when it must traverse all 32 sequences. The updated arm spends 9,197,568 padded register transition slots including forecasts and final ranking. Full cold spends 18,627,840. At 17 and 18 cold rounds the costs bracket the continued search. On new combinations cold accuracy is .8334 and .8453, giving the continued algorithm a 7.09 point gain [3.42,11.17] even at 18 rounds. New bindings show no reliable gain. At 16 neither condition has a reliable advantage at either bracket. These are post hoc operation counts. They omit costs such as generating and canonicalizing candidates, historical source discovery, ranking arithmetic and interpreter overhead. No end-to-end efficiency claim.

## Decision

Preserve the failures. Hold E through H. Retire these flag tasks after two rounds. Retain cold reconstruction as the quality reference. Test whether the editor can generate a discriminating short sequence from a pair of conflicting histories on unseen protocols and predict which internal states must split. A learner that has identified the correct computation should retain its advantage after all names and fitted outputs change. Keep the equal-memory restart with access to the same transcript and an independently measured total budget.

## Replay

From evidence/ with single-threaded NumPy. The first pipeline audits the archive in isolated interpreters. The second prints the post hoc counts. To regenerate individual rows, run `python -m lab.reg_final 13000 /tmp/new13000.jsonl` through seed 13031, each to an unused path.

```sh
base64 -d role_fixed.jsonl.gz.b64 | gzip -dc | python -m lab.role_report | python -m lab.role_report summary | cmp - role_result.json
python -m lab.reg_cost report < role_cost.jsonl | cmp - role_cost.txt
python -m unittest test_roles test_registers test_latch test_latch_verify test_partition_buy test_relay_grow test_relay_verify test_structure_gate
python roadmap.py next development.jsonl
```
