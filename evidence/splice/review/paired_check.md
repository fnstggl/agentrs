# Independent review of paired-history deployments

The review reads [selection commitments](../selection.json), regenerated local fit records, [posterior diagnostics](../votes.json), and [graded cases](../outcomes.json). It uses a separate device and word generator derived from the earlier [terminal-bit review](terminal_check.md). Its only shared runtime for executing the selected updates is D01. It does not invoke model training or the beam generator.

Run from the evidence directory with the original Python and NumPy versions and a C++17 compiler. The full command requires locally reproduced `splice/.cache/fits` records. The fixtures need no training artifacts.

```sh
PYTHONPATH=. python -B splice/review/test_paired_check.py
PYTHONPATH=. python -B splice/review/paired_check.py | cmp - splice/review/paired_check.json
```

## Coverage

All 192 fit commitments and prefix digests matched. The reader checked the selected bytes or recorded absence in 2,496 export slots and all 3,744 grades. There were five empty pools, all rebuilt controls at 32, each charged zero. Repeated selections of identical bytes within a fit can share execution. For every nonempty selection it checked all paid and held terminal states against direct simulation, fitted the majority independently and replayed the identical early transition bytes with the later head.

All 358,580 search and merger members fit their paid bits. For 1,536 search pools with archived input signals the reader also reproduced the original floating-point score digests for 315,380 candidates and checked ordering. The pooled policy's separate shortest-first signals are absent. That policy still received the full deployment and behavior checks. All 3,072 comparisons changing the score on the same completed pool matched. The checks cover submitted candidates. They do not certify the unobserved generation order, partial beam states, completeness of proposal generation, timing or process isolation.

The posterior counter ran separately for the two caps with paid rows and unlabelled words. It reproduced all 384 support counts and exact forecast histograms by digest, and all 192 equal-prior mixture votes. The three-state diagnostic had 26 empty supports. No missing diagnostic received a predicted bit. A posterior vote is a per-word decision outside the single-register deployment comparison.

## Forecasts

Each known suffix set includes the current reply. A pair is counted once when i exceeds j and every jointly known reply through two more events agrees. The reader forms the target from all 12 future outcomes and checks it against full product reachability. Each unpaid history and suffix combination contributes once. Different prefixes can produce the same word.

| Paid | Eligible pairs | Disagree | Unpaid suffixes | Distinct unpaid words within cases | True pair MSE | Prior pair MSE | True future MSE | Prior future MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 7,754 | 1,346 | 17,262 | 15,234 | 0.13626 | 0.14531 | 0.12862 | 0.21725 |
| 32 | 32,180 | 5,923 | 34,041 | 29,732 | 0.13561 | 0.15124 | 0.12113 | 0.21724 |

All six sets of forecast error sums matched. The table divides pooled sums by the corresponding number of eligible targets. The test cases were used only in grading.

## Selection and behavior

The reader treats an edge as emitting the destination bit. It minimizes this transducer by successive splits on emission and successor class, then numbers reachable classes in discovery order. Two equal signatures answer every nonempty word alike. This accounts for redundant states and an initial bit that might never be read. Counts below sum distinct behaviors *within each case*, using its fitted readout.

| Full learned search | Tables | Behaviors | Hits | Best in hindsight | Truth present | Truth selected | Perfect on sample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 24,216 | 14,669 | 5,388 | 5,940 | 63 | 32 | 35 |
| Frozen with 32 labels | 24,216 | 14,029 | 5,440 | 5,941 | 64 | 33 | 37 |
| Rebuilt at 32 | 18,610 | 8,689 | 5,775 | 6,065 | 81 | 41 | 43 |

Each row covers 96 cases and 6,144 bits. The hindsight computation uses the best submitted transition table on those same held words with the prescribed head. It supplies no legal selection rule. Switching only the decision on the full learned bank to the paired-disagreement term gave 5,506 hits at 16 and 5,779 on the rebuild. Conventional merging achieved 5,608, 5,610 and 5,867 across the three rows. Better forecast calibration by itself did not close the deployment gap.
