# Session and service readback

Run from the evidence root with the project Python. The four reports print canonical JSON in order for `residency_read.json`, `residency_rivals_read.json`, `residency_bounds.json` and `service_read.json`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest residency.review.test_residency_read
python -B -m residency.review.residency_read
python -B -m residency.review.residency_read --stage rivals
python -B -m residency.review.residency_bounds
python -B -m residency.review.service_read
```

## Outcomes

All 160 paid histories, 3,040 releases including oracle records, 4,640 primary and rival grades and 960 further service grades matched. The 5,120 purchases cost 92,160 moves for 81,920 requests and replies. Rival and service reuse paid rows. No recorded cap miss occurred. The eight groups share conditions across methods and schedules.

Fresh Rival at 32 recovered every size and policy in all 16 changed cases on each of Adapt and Active. Fresh Center also recovered all 16 on Adapt. On Active it missed Arrival in group 752106 with 239 thirds of error despite unique support for the true sizes. The corresponding floor for that program is also 239.

At 16, changing a single size yields a compatible and behaviorally distinct program on 16, 16, 16 and 13 of the 16 changed tapes for Browse, Cycle, Adapt and Active respectively. At 32 the counts are 16, 14, 8 and 0. Every reported example changes at least one measured future tick. The local diagnostic inspects all 80 one-size and 3,040 two-size neighbors of the known source. It distinguishes compatibility, same likelihood and compatibility even at the actual session capacities. Failure of this local search leaves other alternatives unresolved.

## Identification

The readback keeps an inclusive suffix size per resident and capacity. An Arrival miss increases all prior distances. Recent moves each request to the newest position, increasing only distances of newer residents on a hit. Independent tests compare this to explicit evictions.

In a fixed policy, equality of the number of fitting capacities for each triple and quadruple suffices for identical behavior. Fit is monotone in capacity, pairs always fit and five items never fit. Thus the same ordered suffix survives each update by induction. Any distinguishing subset gives a separator by requesting its members once and then repeating the first. Pad to 16 with zeros and compare at that repeat. The policy separator starts with `0 1 0 2 0 3 0 4 0` and uses the same padding.

For Arrival use the insertions since the requested item's latest insertion, inclusive. For Recent use distinct items since its last request, inclusive. A hit sum P must fit, a miss sum M must overflow. Excluding first requests and forced cases leaves an exact linear system per order with P ≤ 18, M ≥ 17 and P + 1 ≤ M for every hit/miss pair. These conditions guarantee a nonempty integer interval of capacities. Their interval lengths multiply to the likelihood numerator over 3 raised to the order count. Treating hits and misses independently would give incorrect support.

The bounded enumerator tightens integer boxes by each signed inequality, rejects infeasible boxes, splits an unresolved coordinate or enumerates an entirely feasible box. All Cycle, Adapt and Active searches at 32 exhausted within the 4,000-node and 8,192-assignment limits per mode. The opposite policy was impossible throughout. Cycle had 2–6,499 solutions. Active had exactly one in every case. Adapt counts in group order were 2,1,2,1,2,1,1,3 for Arrival and 2,1,2,1,2,1,1,9 for Recent. Each actual Adapt assignment maximized likelihood, sometimes jointly. In the last Recent case its conditional share was only 0.3934. Exact recovery here cannot establish universal identification.

For support up to 128 the receipt counts exact aliases including the source. Up to 20 it also computes a per-tick posterior median on the fixed future inputs. Its expected Q bounds conditional mean performance under the independent uniform size and capacity model within the law. Individual realizations can score higher. These diagnostics use evaluator information only after fitting.

## Coverage and limits

The reader checks archive membership, canonical bytes, hashes, size and gather bills, goal generation, display orientation, independently refitted heads, feature medians, packed absolute errors, tail, exact sessions and eligibility. D01 uses shared lab integer batch execution with three scalar checks per distinct release within a case and separate suffix arithmetic. It replays Browse, Cycle and Adapt including 2,293,760 Adapt candidate orders. Active choices and rival search are inputs. It verifies selected primary objectives and likelihoods, fully redoing the 96-start Center search on fresh Adapt and Active at 32.

Service replays retained state hashes and byte counts, reduced searches, failed cache checks, incremental constraint parity, cumulative build and head costs, and grades. It checks supplied full Center decisions against objectives and overlapping primary releases. Retain, Erase, Cache and Incremental met Q ≥ .95 at every requested deadline in 30/40 cases each, Fresh in 27/40. No cache hit occurred. Final had a single deadline. Historical times and memory are recorded measurements. This audit checks their arithmetic and eligibility only.
