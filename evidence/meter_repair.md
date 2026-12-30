# Keeping ambiguity solved the line failures. Restart remains competitive.

[Plan](meter_repair_plan.md) · [Original panel](meter_decision.md) · [Repair](lab/meter_repair.py) · [Independent score reconstruction](lab/meter_repair_check.py) · [Results](meter_repair_results.json) · [Raw replay](meter_repair.txz.b64)

This is a post-hoc experiment on the same 160 devices, reusing exactly the questions already asked. Each arm sees the same command sequences, reset and replies. This isolates interpretation of evidence. A changed live buyer would generate different observations. The intervention supplies neither the host rules nor a preferred counting code.

## Cause

In lab/meter.py, align maximizes agreement of encoded transitions after a shared two-key context. Each row is a permutation, so an effect can always be decoded from its starting symbol. The first row fixes the effect names. Two histories admitted eight maximum-scoring tables even after that normalization. The original argmax silently committed to the first. choose_code then decided whether to use that table or literal readings at eight. It could never switch to one of the seven other maxima. No amount of reranking the resulting graphs can recover a proposal missing from the panel.

The new learner carries the entire set of best encodings. After each answer it counts inconsistent effects conditional on one and two keys within this recipient. If the encoding changes it discards proposals using the previous meaning of an effect. A separate change reserves 1,000 of 1,800 expansions for the last search. This leaves 100 at each earlier search. No extra labels are bought. The reranking and graph compiler stay fixed. Computing the set and rescoring it costs work. Expansion limits alone do not equate all computation.

## Intervention results

Accuracy at 16 sequences, averaged over 32 devices per row. Each test word has 14 commands. The last column rebuilds from all 16 sequences with the same final encoding and a single search cap of 1,800.

| Device | Original replay | Keep ties | Delay search | Both | Rebuild |
|---|---:|---:|---:|---:|---:|
| CSV | 66.04% | 70.40% | 70.55% | 74.42% | 75.50% |
| Line splitting | 81.90% | 100% | 81.90% | 100% | 100% |
| Trailing runs | 89.13% | 89.13% | 92.23% | 92.23% | 93.13% |
| Keep | 100% | 100% | 100% | 100% | 100% |
| Relabel | 100% | 100% | 100% | 100% | 100% |

On lines all six failed searches were rescued by retaining ties. Delay alone rescued none. Only histories 0 and 5 were affected. The history bootstrap interval for the improvement touches zero. On CSV the number of empty panels fell from 9 to 7 with ties, 3 with delay and 2 with both. The live-replay versus rebuild gap after both changes was −1.08 points [−2.18, 0.13] on CSV, zero on lines and −0.89 [−2.93, 1.24] on runs. CSV used 29,731 expansions across devices with both changes and 25,169 on rebuild. After refitting the frozen graphs on 32 observations, CSV reached 75.81% versus 76.93% for the 16-sequence rebuild refitted at 32, and 81.65% for a new cycle solve on all 32. The intervals are descriptive on reused data.

The cold repair's final-symbol counts differed from cold cycle only on CSV seeds 66300400 and 66300403, both from one history. There the fitted cycle search returned no graph. This is too little evidence to infer general structure. On line splitting the repaired cold code always matched cycle subtraction after renaming the effects. No independent gain over the strong restart emerged.

## Decision

Keep ambiguity in the reusable code and retain a cold solve as incumbent. Retire the meter proxy. A useful graph can be learned on some recipients, but the learned change code mostly describes a display convention. A second failure is architectural. revision carries completed graphs which exactly predicted the entire reply. A contradiction deletes the graph without preserving the partial constraints it got right. The expensive prefix search still starts over. The next design should retain constraints on which histories must remain distinct even after an incorrect graph is discarded. Compare retained constraints to rebuilding the identical constraints, as well as to independent cold inference. Assess savings separately from quality. G2 has not passed.

## Verification and reproduction

The original replay regenerated all 160 live graphs and expansion counts. The separate checker applied every edit stream, fitted readouts using only the allowed prefixes and checked each graph in isolated interpreters at both budgets, 1,600 program checks. Every terminal hit count is retained. The first unit-test invocation had two harness errors. A structural test file was absent from the development checkout and the new fixture bypassed JSON serialization, leaving tuples where the verifier expects lists. Restoring the existing repository test and serializing the fixture resolved these. No trial changed. The 40 tests below then passed.

Decode the original panel as described in meter_decision.md into an empty directory D. The SHA-256 of the decoded repair archive is 6ca58d2a24d353ef18dfc891132524f50ada75c3cb1aedbb9a24e54b1d4e261a. To check stored records run from evidence with D set.

```sh
base64 -d meter_repair.txz.b64 > "$D/repair.txz"
sha256sum "$D/repair.txz"
tar -C "$D" -xJf "$D/repair.txz"
python -m lab.meter_repair_read "$D" | cmp - meter_repair_results.json
v=$(mktemp -d)
cp "$D"/trial*.jsonl "$D"/scores*.jsonl "$v"
for i in $(seq 0 7); do
  python -m lab.meter_repair "$v" "$i" && python -m lab.meter_repair_check "$v" "$i" || exit 1
done
# Timings differ. Compare per-device hit counts and graph data.
python -m lab.meter_repair_read "$v"
python -m unittest test_meter test_graph test_export test_propose test_posterior test_dissent test_refit test_structural test_integration test_structure_gate test_stream_batch test_stream_edit test_stream_synth test_stream_verify test_spool test_spool_probe
```
