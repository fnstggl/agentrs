# A fixed disagreement rule beats the learned buyer on hidden states

[Design frozen at 83aa15f](dialogue_plan.md) · [Buyer](lab/dialogue.py) · [Caller](lab/dialogue_run.py) · [Results](dialogue_summary.json) · [Fits](dialogue_train.jsonl) · [Verification](lab/check_dialogue.py) · [Example traces](dialogue_0_nested.jsonl)

After 8 initial measurement sequences the editor generated inputs by searching pairs of candidate programs for a distinguishing sequence. Every two observations the candidate set was rebuilt. At 16 the editor froze a single program, dropped all output weights and deployed a fresh fit. At 32 it could refit the same program. In a separate diagnostic it could also reopen the graph. Eight histories, 16 paired fresh recipients per history per family. This is a development test in the same synthetic device generator.

| Buyer or intervention | Two redirects, accuracy | Exact /128 | New hidden state, accuracy | Exact /128 |
|---|---:|---:|---:|---:|
| Before buying | .88114 | | .83179 | |
| Random | .94782 | 74 | .90742 | 16 |
| Trained, blind to new replies for buying | .96479 | 86 | .92349 | 19 |
| Trained, with feedback | .98363 | 107 | .94481 | 41 |
| Coverage | .97730 | 97 | .93837 | 33 |
| Fixed disagreement on random offers | .98309 | 103 | .95584 | 54 |
| Fixed disagreement with generated offers | .98516 | 108 | .96108 | 62 |
| Same fixed program, fresh outputs at 32 | .98516 | 108 | .96123 | 63 |
| Rebuild from all 32, same fixed buyer data | .99808 | 124 | .98545 | 88 |

Accuracy is the fraction of all length-nine terminal predictions correct. Exact means agreement for every finite input, including prefixes. Unless stated otherwise rows are at 16. See the results file for the full 32-trace curves, the cut and the stronger restart. Both lead policies kept the original structure on all 256 unchanged and relabel cases, reaching perfect accuracy.

**Feedback helps.** Learned minus blind at 16 was +.01884 [.01162,.02610] and +.02132 [.01216,.03048]. The blind twin shared the learned price predictor but used only initial proposals and visits for buying. Each reader fit actual replies. This comparison measures the effect of allowing the buyer to update. The blind policy was not separately optimized.

**The added machinery fails the stronger test.** On hidden-state changes fixed disagreement beat the learned buyer by .01628 [.00519,.02826]. The advantage of generating probes over using random offers under the same fixed rule was .00208 [-.00179,.00668] and .00524 [-.00063,.01068]. Do not claim it. Fixed disagreement picked a synthesized word on 298 and 470 of 1,024 opportunities. The learned policy stopped early on 56 and 40 recipients. The host filled all slots passively. Dropping the linear buyer and further tuning of generated offers is warranted. Retain fixed disagreement with the random pool as cheap default.

**G2 fails.** The first binding cut erased .15574 and .12713 of the fixed rule's scores at 16. Full restoration was exact. A cold synthesis with all 15,000 expansions available recovered the very same graph as the fixed arm for every structural recipient. Its learned counterpart matched in 255 of 256. The final solver reads the entire transcript again. With the same inputs, restarting that solver from scratch can reproduce the answer. Carrying a better experiment transcript is useful, but this design cannot establish an advantage of retained program search.

**Accounting.** At 16, every arm received 40 initial and 48 paid commands. At 32 it had another 112. Per history training used 384 probe trials, 128 initial sequences and 1,024 validation sequences. Training took 1.60 CPU seconds total. Nested acquisition plus synthesis across 128 cases took 7.64 s learned, 9.18 s fixed, 8.57 s pool. The pool control still generates then discards synthesized options. The random baseline ranks then ignores its alternatives. The logs count rejected and unvisited search work. CPU times exclude the subsequent evaluator, analysis, validation replay and control fits. No total cost advantage is asserted.

**Verification.** Reconstructed actions, fresh assignments, all terminal and exact scores, edge cuts and restoration on all 512 records with a separate scoring implementation. Also retrained the eight prices and replayed every policy, checking all action receipts, measurements, graph fields and counters apart from CPU time. Each receipt hashes the preceding data, menu, scores and selected forecasts before the device responds. The replay shares the generator and policy implementation. No external replication.

```sh
# From evidence/ with single-threaded BLAS
python -m unittest test_dialogue test_witness test_retain test_fieldgate test_coldmerge test_patchbay
python -m lab.check_dialogue .
python -m lab.dialogue_run . | cmp dialogue_summary.json -
for i in $(seq 0 7); do python -m lab.check_dialogue . "$i"; done
```

The next discriminating question within D is whether prior tasks teach an abstract edit that transfers to new machines with different state identities and labels. Compare to a cold solver with the identical prior, and separately to symmetric data ablations to isolate prior learning. Keep Stage E closed.
