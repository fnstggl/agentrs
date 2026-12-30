# Local counterexamples did not recover the missing dynamics

[Plan](edge_plan.md) · [Challenger](lab/edge_challenge.py) · [Checks](lab/edge_check.py) · [Results](edge_results.json) · [Failure location](edge_misses.json) · [Regression tests](test_distinctions.py)

Retire the editing task and reject the local challenger as the default experimental policy. The prespecified rule required it to beat both coverage buyers at 16 and 32 on all three operations. It failed on each. These are eight different key, observation and setup draws per mechanism. This is a test of a particular algorithm on a small software task. It cannot establish generalization beyond that setting.

| Changed operation | Challenger 16 | Same menu, coverage 16 | Cheap coverage 16 | Challenger refit 32 | Cold reconstruction 32 |
|---|---:|---:|---:|---:|---:|
| Overwrite | 60.88% | 60.93% | 57.87% | 61.19% | 73.2% |
| Insert | 79.03% | 78.72% | 81.98% | 79.33% | 89.1% |
| Erase | 78.02% | 82.09% | 68.49% | 78.02% | 94.9% |

All three buyers reached 100% on keep and relabel at both budgets. The two coverage buyers use their own trajectories. The matched version constructs the same types of rivals and options for each history as the experimental buyer, then ignores disagreement. The cheap version uses random words and coverage alone. In contrast, both cold readers get the exact live evidence. At 16 a fresh reconstruction matches the live graph on every device. At 32 the reconstruction uses the additional observations for structure as well as fitting. The batch merger on these same 32 sequences reaches 70.2%, 90.4% and 98.1%. The live arm spends more measured CPU time on these three groups than either coverage buyer. All costs are partial.

## What changed

A generated rival redirects a transition or splits a state and attaches an exceptional transition. Every rival must fit all past observations and give a different prediction from the incumbent on a realizable input of at most ten commands. Breadth-first traversal of the two machines constructs a shortest such input. The experiment tests that input with a random continuation or chooses from a random pool. The learner sees no cursor, code, mechanism name or future answer. The graph edit vocabulary, scoring rule and search procedure are supplied.

On the 24 changed recipients, the chosen experiments separated forecasts at 192 of 192 decisions. This solved the previous diagnostic of unanimous forecasts. It did not solve the task. Every graph fitted the observed traces at 16. No live graph was correct on all possible words on a changed recipient, at either readout budget. Removing an edge still helped insertion at 32. The simplest surviving explanation is that disagreement about a local edit fails to supply the right state update elsewhere.

## Where the predictions broke

The following split is post-hoc. The first differing prediction came after a mean of 3.01 commands. At 29 choices all candidates already failed before that point. At 20 more, all remaining candidates failed on the differing command itself. At 113 a candidate was still right through the disagreement but no candidate survived the rest of the word. In 30 cases at least one rival or the incumbent predicted all ten outcomes. This last criterion is demanding. A later mistake does not erase information gained earlier. It shows why merely producing disagreement is insufficient. The buyer scores how many distinct forecasts it can split, without estimating the downstream value of a surviving graph.

For example, on overwrite seed 82001 the shortest error after the 16 observed words was button 0 twice. From reset the graph predicted 1, 0, 0. The host returned 1, 0, 2. Both purchased words starting with 0 took a different second action. The measurements can constrain the transition after a 0 in another context, but did not force the correct transition here.

## Verification and decision

An independent walk confirmed each graph edit, recomputed the first disagreement for every submitted rival, replayed the offered words and purchase scores, verified training consistency, executed all three exported graphs in isolated interpreters at both budgets and counted final-display accuracy exactly over all length-14 words. It checked all finite words by the reachable product, including recorded shortest failures. The software regression suite ran 46 tests successfully. This is a separate checker in the same project, not third-party replication.

G2 stays open. Neither retaining constraints nor locally editing a completed machine has produced an advantage over reconstructing from scratch. Stop optimizing this hand-built task. The next useful intervention is to learn a reusable transition shared across many latent states. A single piece of evidence should repair several previously unseen contexts that depend on the same operation. Withhold the repaired contexts entirely during fitting. Compare a shared edit with independently rewired transitions, same-data reconstruction of the shared operation, and an equally experienced fixed editor. A role for experience must survive those comparisons.

```sh
d=$(mktemp -d)
cat edge_trials.xz.b64.* | base64 -d | xz -d > "$d/edges.jsonl"
python -m lab.edge_check "$d/edges.jsonl" > "$d/check.jsonl"
cmp "$d/check.jsonl" edge_checked.jsonl
python -m lab.edge_read "$d/check.jsonl" | cmp - edge_results.json
python -m lab.edge_misses < "$d/edges.jsonl" | cmp - edge_misses.json
python -m unittest test_distinctions test_meter test_graph test_export test_propose test_posterior test_dissent test_refit test_structural test_integration test_structure_gate test_stream_batch test_stream_edit test_stream_synth test_stream_verify test_spool test_spool_probe
# Optional regeneration into an empty directory. Timings vary.
python -m lab.edge_trial "$(mktemp -d)"
```
