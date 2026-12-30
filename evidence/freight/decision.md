# The generated graph preserves the needed distinctions. The simple buyer wins.

[Plan](plan.md) · [Initial trial code](https://github.com/fnstggl/agentrs/commit/f6748d8999209729fbe970b388b35e322a69dce7) · [Main results](results.json) · [Unseen changed inputs](selection.log) · [Cheaper deployment](direct.py)

Hold G2. Keep the minimal-cause deletion buyer and the one-gather full resolution table. The learned size prior lost to a flat prior. The generated body improves over early commitment, but full raw addresses and a clean reconstruction match it. Stage E stays closed.

32 synthetic shuffled network histories, 224 jobs. The primary 128 edits add paths. Each query supplies a single reachability bit. Every buyer sees the same eight initial switches. Transfer starts from a donor learned by querying the old network. Verify the donor's causes then buy experiments where the weakest and strongest monotone completions give opposite answers. The adaptive policy scores expected reduction in unresolved addresses with a learned size histogram. The proof heuristic tests maximal uncertain configurations, then attempts to remove one link at a time below the smallest new positive example.

| Percent on common unseen inputs | 16 | Final cap 32 | Exact jobs at final cap |
|---|---:|---:|---:|
| Donor with fitted labels |98.17|98.17|0|
| Commit greedy program at 16 |91.20|86.85|0|
| Learned size prior and new graph |98.17|99.68|114|
| Full resolution on same observations |98.17|99.68|114|
| Fresh restart |98.17|99.68|114|
| Blind fixed plan |98.17|98.41|11|
| Flat size propensity per candidate cause |98.17|100.00|125|
| Direct witness minimization |98.53|100.00|128|

At 32 the paired improvements in points over early commitment +12.83 [11.01,14.71], replay +1.52 [1.31,1.71], blind +1.27 [1.01,1.52] and coverage +1.52 [1.31,1.71] clear zero. Stop at the loss to direct deletion, −0.32 [−0.49,−0.16]. Intervals resample whole histories. Flat propensity also wins. On the moved-edge stress condition (32 jobs), withdrawing a contradicted donor and using the learned prior reached 100% on common unseen inputs. Unchanged and inversion controls were exact.

## The test mask matters

Only 435 of 1,964 input changes survive exclusion of every buyer's full history. Only 52 of 128 jobs have even one such input remaining. The donor fails every change yet scores 98.17%. Here are the post-hoc counts of changed settings still untested by each buyer at each cap. Denominators differ so these are descriptive. The full grid and common intersection remain in the registered results.

| Changed and not yet purchased | 16 correct | Final correct |
|---|---:|---:|
| Learned prior |16/1669|1094/1260|
| Flat |28/1661|1248/1251|
| Blind |0/1633|159/1386|
| Direct deletion |373/1666|1365/1365|

124/128 acquired a positive input sharing the donor's negative activation with the blank by 16. The change was frequently detected without learning which smaller sets suffice. Disconnecting the first new positive terminal transition loses 2.78 [1.74,3.89] points at 32, and can affect multiple raw inputs. There is no corresponding edge in four cases. All restorations return the same bytes.

## Exactly what was preserved

At 16 a positive input entails every superset, a negative input rules out every subset. The upper and lower assigned cells each need one output. Every remaining mask needs a distinct address if we want to guarantee capacity for **all** consistent monotone functions with a label table. For distinct undecided x,y choose one not contained in the other. Add its upward closure to the lower prediction. This is a consistent function separating the pair. The lower and upper predictions also separate each free cell from either forced class. The compiled diagram realizes this minimum for this type of head. It retained 60.46 labels on average instead of 256. All 224 jobs have zero unavoidable errors given their frozen addresses. The 166 primary errors by 32 reflect missing positive witnesses and the negative default on unresolved cases.

This is not a memory-efficiency result. Serialized graphs cost 5412 bytes on average vs 6859 bytes for an identity diagram. A direct gather takes just **569 bytes** and two nodes. The post-hoc fresh VM check reproduces the whole-grid error counts at both caps on every primary job. A smaller count of adjustable labels is not sufficient evidence of cheaper deployment.

## Audit

Run python -m lab.freight_trial EMPTY_DIR 87110 87142 with an empty destination, then python -m lab.freight_read EMPTY_DIR. From evidence run python -m freight.selection and python -m freight.direct on the published rows. The independent reader derives the path masks algebraically, verifies measurements, closure counts, address sufficiency, errors for the live, direct, donor, greedy commitment, restart, cut, replay and restored programs. Other buyers' VM scores come from the trial. This is internal verification only. Trial used 39,859 practice and 987 calibration labels, 5,749 active labels plus other arms, 2,833 within-job distinct programs, 17.76 parent and 19.55 child CPU seconds. Timing excludes design and separate audits. No speedup claim.

Next decision: the simple proof heuristic reaches the endpoint but discovers almost all changes late. Compare explicitly optimizing the cost of identifying a minimal cause with the current objective of reducing undetermined addresses. Preserve strong controls at both caps. No additional tuning after that.
