# Independent readback of the late contradiction experiment

The forty reserve records use the original eight practice indices and exactly the eight new installation keys offset by 2,000. The reader verifies these identities separately. It regenerates all 1,280 paid orders, final counts, pre-reply seals, 448 adaptive menu decisions and their 8,172 compatible covers. The shared evidence costs 6,400 moves, 30,720 availability settings and 10,240 displayed counts. Each control still has a full nominal horizon. Its repeated or substituted orders reuse already acquired observations.

The branch reader reconstructs every 16, 24 and 32 prefix independently, including all repetitions and the last-eight replacement. It rebuilds all 144 nontrivial joint banks from the corresponding masks and replies. It verifies their synthetic forecasts, complete paid agreement, selected ranking indices and bytes, and checks the parameter identity against the original practice pairing. It replays the conventional projection at 32. The forecast loss ranking within a learned bank is taken as given. No learned weights or training targets are read. All three interventions on the frozen graph are reproduced. In particular the cut replaces every previous-choice selection with the freshly computed choice on both outcomes, while retaining the state and table charges.

The independent simulator and the shared D01 interpreters agree at every tick checked, with batch execution over all words and scalar spot checks. The reader recomputes all eight rotation losses on each branch's own prefix and the two field strata. It verifies 520 artifacts and 720 grades. Sharpening the stored time charges with the separate cold-start sensitivity adds the maximum recorded table setup time on every non-bypassed learned path, including the intervened frozen paths. All grades remain eligible, with maximum adjusted CPU below 1.402 seconds. These recorded measurements do not certify timing or process isolation.

## Results

The opening singleton fixes the only rotation that can explain the whole prefix. Every frozen fit matches up to 16, so the first row contradicting the calibrated prediction also rules out an exact fit with any other allowed head. The Static first-error orders are 18, 17, 17, 18, 17, 25, 17 and 22 in group order. Every Sticky record first fails at 17. The other 24 records remain perfect.

Only Static group 1013205 first fails after 24. At 32 the learned restart and conventional projection both hit 1,536 votes in that case, compared with 1,504 frozen, 1,504 suppressing the last eight, 1,498 repeating the original sixteen and 1,462 filling with the initial singleton. This is a single case.

| 32-order readout, out of 12,288 votes | Static | Sticky |
|---|---:|---:|
| Frozen, sham or restore | 11,654 | 11,785 |
| Cut | 11,654 | 9,862 |
| Reopen or audit | 12,280 | 12,288 |
| Conventional | 12,273 | 12,288 |
| Repeat | 11,742 | 11,796 |
| Empty | 11,579 | 11,788 |
| Suppress final eight | 12,070 | 12,259 |

Repeat and Empty yield byte-identical sampled banks within each of the 32 changed deadline comparisons. Their chosen indices coincide in only eight. Repeating different observations changes the forecast weighting even when compatibility is unchanged. Reopening uses a fresh restart. These differences do not isolate a retained optimizer state. The cut tests reliance on the supplied memory mechanism. The schedules share eight groups, and the late cohort is selected by its observed contradictions.

## Reproduction

Run from the evidence directory. The readers use the earlier independent nomination and projection helpers. The standard library must reproduce the registered shuffle.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
r=assortment/review
scratch=$(mktemp -d)
for name in random scan
do
  c++ -std=c++17 -O3 -shared -fPIC "$r/read_$name.cpp" -o "$scratch/read_$name.so"
done
export ASSORTMENT_READ_RANDOM="$scratch/read_random.so" ASSORTMENT_READ_SCAN="$scratch/read_scan.so"
python -B -m unittest assortment.review.test_read_delay
python -B -m assortment.review.read_arrival | cmp - "$r/read_arrival.json"
python -B -m assortment.review.read_delay | cmp - "$r/read_delay.json"
```
