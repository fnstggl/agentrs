# What carrying evidence bought

[Plan and pre-grade implementation](https://github.com/fnstggl/agentrs/tree/58d32f9291c44fca7fe5f982dd071c2b6264b2cb/evidence) · [Results](pairing_results.json) · [Traces, including failed attempt](pairing_trials.tar.xz.b64) · [Earlier gate](g2_decision.md)

**G2 failed.** Active investigation helped when the old grouping was useful. Keeping a probability distribution over all possible groupings did not beat reconstructing it. The more serious failure is that the true grouping was in the search space for all 32 recombinations, yet the learner chose both correct partitions on zero of them.

Each result below is accuracy on the 16 pairs where *neither* item appeared in the current job's observations. Both items appeared in earlier historical experiments. The 16 and 32 columns for the live arm use exactly the same executable structure with newly fitted output tables. The cold arms may reselect from their own search at each cap, given the identical live observations.

|Method|Familiar roles, 16|32|Recombined roles, 16|32|
|---|---:|---:|---:|---:|
|Open-loop purchases from the eight-label snapshot|83.89%|83.11%|64.45%|61.91%|
|Random purchases|68.46%|68.55%|59.96%|59.77%|
|Single-cut library|80.27%|72.95%|63.09%|65.63%|
|Full batch, uniform within depth|86.33%|95.90%|69.92%|86.52%|
|Full batch, same prior|94.43%|99.02%|66.41%|83.40%|
|Live posterior and active purchases|94.43%|93.16%|66.41%|67.97%|
|Sever a routing bit and refit|72.36%|68.95%|63.67%|64.84%|

On familiar roles at 16 the live gain over open-loop was 10.55 points [6.93,14.65]. For recombinations it was 1.95 [−5.66,12.11]. Against a flat prior at 16 the experience bias helped on familiar roles by 8.11 [5.57,10.94] but hurt on recombinations by 3.52 [0.20,6.64]. At 32 the same-prior restart beat live by 15.43 [11.72,19.14] on recombinations. Both unchanged and inverted controls reached 100% for live and restart at both caps. Intervals are paired development bootstraps over eight histories. No confirmatory inference.

With the structure frozen at 15, adding observation 16 corrected 17 unseen predictions with zero reversals on familiar roles, but 11 right and seven wrong on recombinations. The graph can spread a correction or spread an error. The cut also damaged the unchanged and inverted cases. That is evidence for reliance on the routing path, insufficient to isolate invention. Of 64 familiar problems, 26 recovered both actual partitions. Knowing which pairs would be queried permits correct target answers even with the wrong partition elsewhere. The graph language and closure bias were engineered. The space of up to 2,116 partitions of pairs is enumerated, not learned architecture search.

## Failure and checks

An initial run completed 114 of 128 acquisitions. Two histories stopped at a numerical consistency assertion. Those rows, tracebacks and the first deviations are in v1/ in the archive. A cell updated by multiplying and renormalizing posterior probabilities can lose support for a contradictory answer. The largest reproduced deviation was .00093734. The correction stores the signed count per cell and converts to log odds. Replayed the full panel without changing any families, actions available, prior, prices or thresholds. The final run requires absolute error below 1e-12 without relative tolerance in both posterior tables and graph weights at 16, plus byte-identical graph reconstruction. No new seed substituted. A regression test gives 32 agreements then 32 contradictions.

1,280 readout deployments were recomputed in separate clean Python interpreters grouped by recipient, then checked against independent majority counts on all 256 pairs. The split fit uses the second block only. Absolute timings are partial process CPU seconds across all recipients. The active eight decisions and selection took 13.10 s, the open-loop schedule 13.16 s plus .57 s for updates and selection, and the cold calculation on live records just .53 s with the existing space. Generation, extra comparators and verification are separate. Do not infer matched all-in savings. The first version did not log the time of interrupted attempts. No timing claim on GPU.

The next test should distinguish a wrong prior from a failure to ask questions that would falsify the preferred grouping. Hold out combinations, swap the buyer independently of the reader, retain a fallback that can reject grouping, and measure the actual price of recovery. A replay can always reconstruct this finite posterior. Re-executing the same update from the same memory is a useful integrity check, never evidence that history improved the update algorithm.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from evidence. Use an empty directory. For fresh acquisitions use another empty directory and run python -m lab.pairing_run SEED DIRECTORY for each of the eight seeds. Timings and resource counters vary.

```sh
d=$(mktemp -d)
base64 -d pairing_trials.tar.xz.b64 | tar -xJf - -C "$d"
python -m lab.pairing_check "$d"/h*.jsonl | cmp - "$d/check.jsonl"
python -m lab.pairing_read < "$d/check.jsonl" | cmp - pairing_results.json
python -m unittest test_pairing
```

For [the independent toy audit](pairing_practice.json) use python -m lab.pairing_trace DIRECTORY with only [toy_answers.npz and toy_graphs.npz](https://github.com/fnstggl/agentrs/tree/21281b7f650373d12eed67350805006ea69b20c2/swm/results/swm3/v3/practice_twins). The script verifies both Git blob IDs. Comparing float32 gains directly with float16 worth failed (maximum difference .00006443). Every reached value agrees at the lower exported precision. An initial assumption of a single mutation also failed. There was one changed graph cell per batch, at pairs 0 and 3. The audit finds both and rejects an understated 17-label arm. All six twin pairs agree on initial weights, rival forecasts, gain and stop-at-eight graphs. Raw initial particles are absent. The second batch reused cached readings. This is a wiring result only.
