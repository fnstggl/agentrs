# Reading the sixth buyer and the specialized fits

I used published development records. These checks do not provide gate approval. From the evidence directory the following commands reproduce atlas_basic.json, atlas_near.json, atlas_deep.json and bench_atlas.json respectively after the tests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest reserve.review.test_bench_atlas
python -B -m reserve.review.bench_check atlas
python -B -m reserve.review.bench_ambiguity atlas
python -B -m reserve.review.bench_deep atlas
python -B -m reserve.review.bench_atlas
```

The [earlier readers](bench_initial.md) reconstruct 400 regular and control grades, local ambiguity and 240 [longer grades](bench_search.md) on the sixth tape. For the specialized fits I checked 960 programs and 1,440 grade records across all six schedules, including fresh heads and the distinction between frozen and cold 32. All met the caps according to the records. The 928 programs outside the specialized branch reproduce their contraction counterparts byte for byte. Those identical programs are additional checks on common data. They contribute no independent trials.

## Sufficient restrictions and a complete final check

Only Fill can accept both copies in the first pair of the third Atlas session. Given an already saturated set of benches U, presenting an edge twice accepts exactly the number of endpoints outside U. The admitted jobs must still use every bench in U since their choices lie entirely in U. New admissions can occupy all fresh endpoints of the edge independently. We can replay this enlargement with exactly its admission count of copies. This inductively creates the same saturated prefix after removing all rejected copies.

A fresh pair placed before this compressed template occupies both its endpoints. At each block the decrease in admissions is precisely the number of those endpoints in that block. Indeed, all earlier vertices and both test endpoints are saturated, and the only possible new placements lie among the fresh vertices of that block. This argument also covers a test edge already present in the template.

My reader rebuilds every discovery and block choice from previous displayed decisions. Each positive discovery introduces an anonymous block of the measured size. Its vertices can be named consecutively by a permutation. At the first singleton extension from width two, either old endpoint can be called zero, as those two names had only been assigned to the first block. All private names remain immaterial. Domain restrictions use only measured intersections with these blocks, with occupied pairs of forced labels removed by injectivity. Thus each feasible history has at least one representation after the restrictions. Later observations can only filter these possibilities.

At the first disagreement stage on each Fill tape I enumerated the entire product of the remaining domains without native pruning, discarded assignments reusing any pair, and checked all prior bits with the [independent Hall interpreter](hall.md). I then filtered by the actual next reply one at a time. This reconstructed the 22 claimed complete pre-reply forecast banks, their selected question scores and the eight complete 32 fits. The reader checks that each selected graph minimizes total bit disagreement on the 192 proxy sessions among retained entries, allowing ties. The synthetic stream is regenerated separately and never uses goal words. All eight 16 fits were truncated. Earlier calls include 14 node stops, and two additional fallbacks to rank search after the openings.

## What is identified

The solver groups assignments by bench names in first-appearance order, traversing each pair in sorted order. A renaming can reverse a pair and change that code. I separately group by the sorted multiset of ten incident-class sets. Two such multisets coincide exactly when a permutation of bench names maps one assignment to the other. The all-session characterization of Fill in hall.md gives a distinguishing word when the multisets differ. The following counts use only paid replies through 32.

| Group | Bank entries | Distinct behaviors |
|---|---:|---:|
| 388700 | 1 | 1 |
| 388701 | 1 | 1 |
| 388702 | 4 | 2 |
| 388703 | 2 | 1 |
| 388704 | 4 | 1 |
| 388705 | 16 | 8 |
| 388706 | 2 | 1 |
| 388707 | 1 | 1 |

For each behavior, the number of bench labelings is ten factorial divided by the product of factorials of the multiplicities of equal incident-class sets. All final orbits here have size ten factorial. Under an ideal uniform injective pair assignment and an adaptive design determined only by the paid history, both remaining behaviors for 388702 have equal conditional weight. The same holds for the eight on 388705. This is a finite-law calculation. The eight development seeds and the two linked regimes do not represent independent posterior experiments.

The cold first choice exactly matches truth in all eight Fill groups. In 388702 another paid-consistent behavior disagrees on [3,3,23,23] and loses 35 of 3,072 scored decisions. In 388705 the proxy medoid disagrees with truth on [3,3,4,4] and loses 74 scored decisions. These two groups explain why a perfect first-choice score cannot establish identification. The post hoc use of truth, existing goals and distinguishing words only diagnoses the completed measurements.

I checked the deployment bytes, data, recorded tariff and cost relationships. I did not replay every randomized schedule candidate, search path, truncated forecast bank or tie order. Complete-bank forecast checks evaluate the recorded question without certifying that the proposal attained the best possible split. CPU and memory observations are accepted as records, without independent authentication.
