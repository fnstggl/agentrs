# Retire both sources. Better ranking alone cannot win here

**G2 remains open.** Do not run another sweep of acquisition or ranking
on these tables. Four overlapping permutations per table, one fitted
editor, no intervals or transfer claims. All scores below count test
decisions with repeats. Divisors are 312 on Iris and 424 on Wine.

| Fixed acquisition | Iris 16 | Iris 32 | Wine 16 | Wine 32 |
|---|---:|---:|---:|---:|
| Staged generation |286|286|386|386|
| Same prior, search from all 16 |297|297|384|384|
| Search from all 32 | |293| |399|
| Crediting saved predictions |276|276|387|387|
| Same archive without prediction credit |285|285|384|384|
| Reconstruct past scores on entire archive |287|287|382|382|
| Raw centroids fit on all available |278|277|390|403|
| Conventional best by table and cap |294|299|391|413|
| Hindsight best in staged archive |299|299|397|397|

[Criteria](plan.md) and [comparison](passive.md) were fixed before
the passive screen. Conventional best is a descriptive envelope of
named rivals, not a deployable policy that knows which wins. Linear
SVM and shrinkage LDA led at 16. Extra Trees and RBF SVM led at 32.
The original 8-label conventional peaks were 257 and 355 respectively.
The near schedule, reverse, random, plain, uniform and no-splice scores
and CPU are in [passive.txt](passive.txt). A 120-attempt allowance is
not equal all-in compute. The staged path used about 0.714 CPU seconds
over the eight fits vs 0.572 for a pooled fit on 16 and 0.552 on 32,
excluding common costs. No speedup. The ties and losses veto the panel.

## Where do better candidates disappear?

The original staged path reaches the best possible class assignment
of its three bins in all eight splits even at 16. The next 16 labels
change none of its test predictions. A deterministic head cannot
separate two rows after both have been mapped to one slot. Taking the
largest count in each slot of the held contingency table and summing
gives an upper bound for every deterministic head on that slot alone.
This includes arbitrary relabeling, even with the test labels supplied.

[ceiling.py](ceiling.py) checked the commitments, reproduced every
earlier hindsight score and repeated that bound for each distinct
generated coordinate program within each split, centers always fitted
with the same first 16. There were 428 and 441 program instances
respectively. Deduplication is by structure within a split, not
functional uniqueness. Independently choosing the best program per
split and the best label for each slot still gives 299 and 397. At
32 that ties Extra Trees on Iris and trails the SVM by 16 on Wine.
This is a bound on the observed passive archive, not the whole grammar
or what another generator could reach. The best single final surviving
candidate per split gets only 292 and 389. Improving retention could
help but cannot overturn this result on its own.

## The learned investigator did change what it asked

[Second diagnostic](second.md), [results](readout.txt). The C08 branch
trained on disagreement made different purchases from its reduced
control on all eight splits. Both took all eight opportunities at a
price of .001 each. Neither demonstrated selective stopping. The reduced
fit still has density and distance, but its encoder drops the three
features from current forecasts. Programs are regenerated jointly
with asking, so the comparison includes downstream search changes.

| 16 geometry, same scores at 32 | Iris | Wine |
|---|---:|---:|
| Trained buyer, original selector |289|391|
| Reduced buyer, original selector |285|383|
| Farthest first, original selector |283|383|
| Trained buyer, online credit |278|387|
| Reduced buyer, online credit |285|383|
| Farthest first, online credit |283|378|

The 12 extra correct predictions for the original selector do not
survive as a general benefit. With credit, the trained path is three
behind the reduced path in aggregate. The trained path with original
selection also loses on Iris to plain ranking on the same observations.
On fixed data changing only the center weights in the credit arm at
32 moved 276 to 279 and 387 to 404. This is outside the registered
head. Even that diagnostic is behind the strongest conventional rival.
A promising alternative to explore in a future design is an executable
graph that creates independently refittable distinctions while it is
still uncertain which separations will matter. Charge every additional
output slot equally to all controls and preserve the old three-slot
gate result. No result here justifies a new claim or stage.

## Reproduction

Use Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.0, from
this directory on the evidence branch. Use PYTHONPATH=.. and one thread
for OpenBLAS and OpenMP. scikit-learn warned that a class had one
sample in some LDA baseline fits. Results retained. CPU counters vary.
Sources for the passive experiment were frozen at ce4fb4d and the
diagnostic at 3b9696e. The two tables stay in the installed package.

    cat parta.jsonl partb.jsonl > passive.jsonl
    base64 -d receipt.txt | xz -dc > diagnostic.jsonl
    python verify.py passive.jsonl
    python readout.py diagnostic.jsonl
    python ceiling.py | cmp - ceiling.jsonl

For a full reproduction run tables.py and fit.py, then screen.py
and diagnose.py in sequence redirecting stdout to new files. The latter
two reconstruct practice and check the archived log. diagnose.py
also reads the passive file. Diagnostic receipt SHA-256 is
68316776a44c47ddd5f5c2093f19dd4a68a790f8188cb20841a44d7c5dfcbc85.

We verified 176 passive and 544 diagnostic graph/head pairs, including
failed alternatives and repeated structures. The reader rebuilds split
indices, calibrations, class counts, bounds, D01 scores and predictions.
It checks every requested action against the logged scores or coverage
criterion and each forecast against the saved parents. This is an
internal replay using the same compiler, no independent sign-off.
The candidate generators, interpreter vocabulary, training distributions,
features, fees and schedules were engineered. The program scorer, reusable
two-operation preferences and purchase values came from practice.
