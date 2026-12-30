# Better questions fixed many simple edits. Rebuilding still wins on hard ones.

[Registration](https://github.com/fnstggl/agentrs/blob/9f76579a5221dfe2b3c008864ee008922c720c1e/evidence/rack_followup.md) · [Measurements](rack_followup.json) · [Independent implementation of enumeration](lab/rack_audit.py) · [Analysis](lab/rack_compare.py) · [First panel](rack_decision.md)

**G2 failed. Retire this proxy.** Preserve both openings and the batch reader. On 144 new jobs, run both opening policies with both buyers for 576 transcripts. The only intervention between opening arms is the first eight journeys. The commands may now combine two uncertain actions. The designer simulates all proposed questions on a sample of possible circuits and greedily reduces collisions among their reply patterns. It uses no target answers. This search rule was engineered. Subsequent choices use the same fitted buyer. The first eight lengths and later budget are matched. Actual follow-up words can differ. All measurements are development results.

|Change|Original exact at 16|Designed exact at 16|Designed accuracy 16 and 32|Restart accuracy 32|Restart exact at 32|
|---|---:|---:|---:|---:|---:|
|Keep|24/24|24/24|100%|100%|24/24|
|Invert|24/24|24/24|100%|100%|24/24|
|Sensor|24/24|24/24|100%|100%|24/24|
|Wire|13/24|24/24|100%|100%|24/24|
|Interaction|19/24|23/24|99.48%|99.48%|23/24|
|Double|3/24|7/24|83.98%|97.36%|19/24|

Exact means equal on every finite command sequence by reachable paired states. Accuracy is on 128 longer sequences per job. Each batch restart at 16 reproduced the online result directly from observations. It used the same precomputed opening index and deterministic prior, with no online search history. At 32 on doubles it won by 13.38 percentage points [9.21,17.22]. No later stage opens.

## Which link worked?

* Under the true double-edit distribution, the mean theoretical ceiling on exact recovery with eight subsequent binary experiments rose from 40.50% to 79.61%, +39.11 [37.17,40.51] points. This counts the maximum number of distinct devices that any such decision tree could distinguish. It does not show achievable accuracy.
* Actual exact recovery rose 16.67 [4.17,29.17] points. Both exploratory primary bootstrap criteria passed. Only four of eight histories gained one exact recovery, the rest tied. A post-hoc two-sided sign flip over whole histories gives .125 under exchangeability. The result is fragile. Longer-word accuracy gained 3.32 [−3.94,11.26] points. No reliable gain on that measure.
* Even granting the correct family, the 16 answers left multiple compatible double edits on 17/24 jobs, up to 65 alternatives. One of seven uniquely determined within that family lost at selection across families. The exact program was always available in the full search. There were no cases of a correct selected transition table being lost to output fitting. The selected program was committed too early for the available information. Weight refitting cannot undo a wrong update.
* Removing the first chosen update after the designed opening cost 12.63 [4.75,21.48] points on doubles at 16. Restoration recovered every output. Live beat the one-edit library there by 16.28 [3.94,27.77] points but beat blind purchases by only 2.18 [−5.63,10.58]. Grammar-wide frozen enumeration can reproduce the direct restart. The controls on keep and relabel have zero harm. Costs and all other arms are in the archive. 
* Designed openings reduced simulated candidate transitions during active acquisition from 4.33 billion to 479 million across 144 jobs. That part took 32.17 vs 9.84 CPU seconds. Caching and the design search cost extra. Both opening sets plus training used 2.73 billion prior simulation steps combined. Live journeys cost 92,212 vs 92,674 commands. Generating both panels with controls took about 172 process CPU seconds in total, peak process RSS 94,684 KiB. Separate post-run enumeration cost about 40 CPU seconds. No all-in speed or equal-compute advantage is established.

## Verification

Whole-history paired intervals, 20,000 draws. Each summary array is new mean, reference mean, difference, lower, upper, worst new history. Unless the key says online minus a named comparator, the reference is the original opening. Timers and counters marked combined or practice are shared by both cost sections, count once. Raw files include every choice, report, program digest and time. The checker uses the host and graph compiler and a separate hypothesis enumerator. This is an internal audit. No independent external confirmation.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
cat rack2.txz.b64.* | base64 -d | tar -xJf - -C "$d"
for f in "$d"/rack2/*/*.jsonl; do python -m lab.rack_audit "$f" | cmp - "${f%.jsonl}.check"; done
python -m lab.rack_compare "$d/rack2" | cmp - rack_followup.json
python -m unittest test_rack_opening test_rack_edit test_rack_host test_predictive
~~~

For a new acquisition create old and new subfolders in an empty directory and run python -m lab.rack_opening H DIRECTORY for H 85201 through 85208. Generate each .check as in the first study. Use --rows after the directory in rack_compare for per-job oracle counts. Keep generated files separate from the archives.
