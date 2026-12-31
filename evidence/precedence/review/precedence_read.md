# Reading the priority editor records

Use one thread and project Python from the evidence root. The commands print canonical JSON for the named receipts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest precedence.review.test_precedence_read precedence.review.test_precedence_practice
python -B -m precedence.review.precedence_math --buyers plain review probe active
python -B -m precedence.review.precedence_read
python -B -m precedence.review.precedence_read --stage rivals
python -B -m precedence.review.precedence_practice
python -B -m precedence.review.precedence_read --stage learn --buyers plain active
python -B -m precedence.review.precedence_read --stage preserve --buyers plain active
python -B -m precedence.review.precedence_bank
```

In order, the readers produce `precedence_math.json`, `precedence_read.json`, `precedence_rivals_read.json`, `precedence_practice.json`, `precedence_learn_read.json`, `precedence_preserve_read.json` and `precedence_bank.json`. Learned and Preserve require regenerated checkpoints in `work/.cache/precedence/practice/{0..7}/{100,1000,10000}.json` from the practice trainer, or pass its practice directory via `--cache`. Missing checkpoints fail the check. These readers check consistency against the public snapshot digests.

## What makes editors distinguishable?

For a structural dictionary, the second tick after x indicates exactly the inverse key. With the same inverse pairing, x,y,x separates Protect and Promote when y reverses x. Within one policy consider three distinct keys without an inverse pair. They conflict on tick three exactly when they form a directed triangle. Every ordering of that cycle suffices.

Collapse inverse pairs. Two undirected edges share a vertex exactly when they occur in a triangle. Thus the tests reconstruct the graph of incidence. A clique of five edges must be a star. Without a common endpoint, two intersecting edges force the third to complete a triangle, leaving no fourth edge. The six stars recover the six item names up to relabeling. On any triangle, preserving directed cycles requires either reversing all three edges or none. Triangles sharing edges connect the entire graph, so the only remaining choice is global reversal.

Transposing every relation preserves Protect under any script. For Promote, the commands a→b,b→c,c→a,a→b give 0010 and give 0011 after transposition. No shorter word distinguishes those two layouts. The third step is the earliest possible disagreement after a repair and every two-command conflict is an inverse pair with identical third-tick behavior under global reversal. Consequently the exact alias counts including self are 1,440 for Protect and 720 for Promote. The consumer checks each selected legal permutation against both actions. It finds and executes a shortest distinguishing prefix when one exists. Pad any such prefix to 24 with zeros. Comparisons concern deterministic internal behavior before sign and noise.

## How much does a paid prefix rule out?

No legal dictionary has zero likelihood. The evaluator enumerates the installation and all 435 swaps of two keys. For Promote it also includes their global reversals. These classes are distinct because the product of any two single swaps moves at most four keys. A nonidentity renaming moves at least 18 arcs, and a renaming combined with reversal moves at least 24. The reader checks all 1,440 actions.

With E disagreements against the direct output among T paid bits, likelihood after marginalizing sign is proportional to 9^E + 9^(T−E). Conditioning on a response-only query policy preserves this likelihood ratio along an observed path. Within the same policy and a uniform dictionary prior, each class has equal prior weight. Dividing the installed likelihood by the enumerated sum gives an upper bound on its posterior share. The report includes the complementary lower bound separately because binary64 can round an upper bound to one. This calculation uses the statistical model per case, without conditioning on generator seeds or pooling coupled cases. It cannot certify uniqueness, predictive error, or performance on other installations.

The best alternative in the receipt minimizes paid errors over polarities, then internal differences and then list position. It never uses evaluation words for selection. The first 16 Plain orders in Protect 773403 give exactly the same internal decisions after swapping keys 10 and 18. Review 773401 has such a swap at 3 and 21 and Probe 773400 at 4 and 9. The three pairs disagree on 568, 565 and 549 future ticks respectively. If restricted to either member of one such pair with equal prior and common known polarity, the minimum conditional expected mistakes on those scripts equal half the disagreement count. These are evaluator-selected examples.

Each of 16 changed Active prefixes at 16 has at least three distinct local alternatives agreeing even on clean outputs. The first such alternative in each case yields a two-hypothesis upper bound on conditional mean Q from .956 to .975. These examples alone do not exclude .95. At 32 the installed dictionary had strictly greater likelihood than every local alternative on all four schedules.

## Scope

The simulator stores reflexive successor sets. On promotion it clears the incoming column, restores the diagonal and adds the outer product of predecessor and successor sets. Tests compare direct transitive closure over all five-command histories on three items and longer synthetic histories. Other checks exercise early witnesses, aliases, noise, a tied head, caps, graph bytes and mask corruption.

The reader regenerates installations, responses, display noise and goals. It verifies Plain, Review and Probe choice sequences and their pre-reply logs. For Active it checks prefix commitments, control tests, menu membership, chosen utility given recorded forecasts, adaptive branches and counters. It does not regenerate every Active forecast or prove maximality. It checks all 1,536 archived Rival finalists and their selection. Native population search is taken as given. In the native Promote search a diagonal bit may remain after repair. Only off-diagonal entries are queried and a reflexive endpoint is always included in each extension, so this does not affect reports.

The fit reader reconstructs the two control losses, checks every reported restart endpoint and selects by the first minimal paid loss. It does not replay intermediate search draws. For each distinct graph per case it checks canonical bytes, tables, charged operations, D01 batch behavior on all paid and goal scripts plus fixtures, and three scalar executions. The shared interpreter is compared to the independent simulator. It refits the sign on each prefix, checks feature collisions, paired hits, exact scripts, final 12 ticks, masks and digests. Reported costs are checked for arithmetic and eligibility. They cannot establish historical timing or process isolation.

Group totals use eight paired histories in archive order. Internal errors count clean feature differences before display orientation. Matching-key columns maximize agreement over relabelings in each direction, with −1 per row outside the two structural layouts. Frozen and fresh outcomes at 32 use distinct release rules. Exposure counts on rivals reuse the same tapes.

## Learned paths and retention

The practice reader regenerates every public support word and probe, permutation, mixed repair mask and noise stream on all 80,000 devices. The simulation checks all 1,600 support and answer hashes and likelihood tables, 144,960,000 replies and 222,400,000 moves. For the probe channel, opposition forces a second-tick conflict and only promotion then forces a third conflict on immediate return. Otherwise either two or three inverse continuations conflict. The exact count polynomial for k true conflicts among n is (1+9z)^k (9+z)^(n−k) divided by 10^n. The reader compares the numerical channel to its integer coefficients. The loss uses these count likelihoods with an estimated sign. A wrong sign has probability about 8.39e−10 with fair orientation. None occurred.

I found no direct identifier or true transition label in the feature and update paths. Controls use the same histories. The blind variant removes support answers from features but still uses their sign to orient the supervision. The reader checks all 80 features in both variants for 48 batches of 50 across all eight histories, including the first and last two per history. Use `--all-features` for the slower exhaustive option. It checks initialization predictions, first losses including the shifted targets, recorded snapshot linkage and the bills. Later predictions and optimizer updates during practice are taken as recorded. The reported pre-update losses include a fixed four-class comparator with probabilities proportional to 24,12,1,1 and an examiner-only known-class score. For the last 1,000 devices per history, average loss was 4.4601 for live, 4.5771 for the fixed comparator. This measures count forecasts on smaller orders.

At deployment the reader independently reconstructs features, pre-search probabilities and all starting and final candidate values from the supplied weights. The guide score depends only on whether zero, one or two ordered endpoint matches exist. It cannot tell either layout from the global reversal on Promote. Whole-script loss can. For Preserve it verifies the same starts under crossed objectives and recomputes the .35-weighted score. Numerical comparisons use 1e−6 tolerance and the recorded first minimum for ties. The maximum discrepancy was below 7e−13. Internal accepted-move histories were not regenerated.

The fixed-topology direct-edge cut improved 31 of 32 changed initial cases, adding 3,847 correct ticks on Plain and 3,188 on Active. Preserve cut gains were 3,740 and 2,546. No fitted orientation changed. These comparisons show that propagation was often costly under the fitted bindings. The reader also verifies the renamed sham, restoration and repeated runs. The separate bank check covers 5,120 candidate occurrences from the original logged banks, including unchosen options. It uses paid orientation and treats best future agreement solely as a coverage diagnostic.
