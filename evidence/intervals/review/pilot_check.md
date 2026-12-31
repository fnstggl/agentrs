# Replaying interval decisions and grades

Use a fresh destination to unpack the historical files. From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m intervals.archive unpack intervals/.cache/public
python -B -m unittest intervals.review.test_pilot_check
python -B -m intervals.review.pilot_check intervals/.cache/public | cmp - intervals/review/pilot_check.json
```

## Evidence and decisions

The [reader](pilot_check.py) takes the supplied native compatible programs and masses as given. It checks the nine source manifests against the execution commitments. It checks reuse of dense acquisitions from [visibility](interval_check.md), the committed fixed schedule and all active menus. The fixed probes are read from the original locked file. Estimated entropy is on the exposed shortlist after merging coincident signed sequences. Prefix commitments and choice replay establish consistency with the saved information. They cannot independently timestamp its availability. Timing fields are checked for coverage and numeric range. The summary includes historical CPU totals.

For native selection the reader draws the corresponding 512 proxy logs using MT19937, re-scores terminal agreement and reconstructs distance-based selection and cluster weights when compatible lists are available. At the two graded budgets the ordered pooled lists supply the input order for exact ties. For interim fits only the returned order is available to break exact ties. When interim lists were truncated, omitted candidates preclude replaying their original native order. Exposed costs, signs, forecasts and active decisions remain checkable.

The separate [NumPy implementation](slates.py) enumerates the 3,075 one-to-three-leaf expressions with commutative ordering. It recalculates the six raw costs, the entire 2,592-member fixed slate, each restart, every replacement and all twelve possible wiring choices at wiring steps, stopping on the specified strict-improvement rule. Each slate is compared through both signed costs' complete recorded digest and the chosen move. The implementation broadcasts the unchanged trajectories across replacement rows, keeping states separate. All totals and both costs per log fit in signed 16-bit integers at the eight-tick horizon. Costs are widened before summing over logs.

Actual deployment uses the original compiler and the [separate packed interpreter](../../rollup/review/rollup_math.py), checked against independent prefix arithmetic. The reader checks raw bytes, measured replies, both orientation errors, signed answers and all scores. Execution is cached within one tape for identical trees. Each score key specifies arm and selection cap, then the sign-fit cap. Controls pool keep, inversion and route.

For the posterior decision the reader sorts joint keys of goal index and possible terminal answer, sums integer mass for each key and assigns each program its corresponding mass at every terminal. Selection uses only the 2,048 mock logs. On true goal inputs each compatible prior gives a conditional expected score for the chosen program, the maximum over the supported set of single programs and an upper bound obtained by optimizing each terminal independently. The [receipt](pilot_check.json) labels these chosen, first and ceiling respectively. These averages weight cases equally. They rely on valid compatible sets, the single-device marginal prior and no extra information about related devices. They give conditional means. A particular device's accuracy can exceed or fall below them.

## Scope and observations

The original and unpacked copies matched on all 810 records and manifests, including the earlier visibility material. The reader checked 240 acquisition tapes, 480 decisions at graded caps and 480 grade records. Two buyers each made 2,560 purchases. Combined new charges were 5,120 resets, 245,760 settings, 81,920 tokens and 40,960 replies. Dense reused 2,560 previously measured logs. All 320 active menus matched. Of these, 280 had unanimous forecasts on every option. Fifteen early native rankings could not be reconstructed from full candidate inputs, 13 at eight purchases and two at twelve. Every graded choice, including the tenfold comparison, could be reconstructed. The 480 full-support decisions all had resolved signs. This audit does not reconstruct the native compatibility counts, prove their completeness or evaluate how the fixed probes were designed.

All 8,775 optimizer moves agreed. The replay covered 22,947,345 evaluated assignments and replacements over 4,374,559,360 paid tick comparisons, plus 2,880 separate raw comparisons. These are computations on the same evidence. Rejected and unchanged choices remain included.

| Buyer | Local at 16 | Local fresh at 32 | Native at 16 | Native fresh at 32 | Pooled at 16 | Pooled fresh at 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1,598 | 1,735 | 4,082 | 4,083 | 4,083 | 4,082 |
| Fixed | 1,098 | 1,825 | 4,044 | 4,087 | 4,042 | 4,086 |
| Active | 1,507 | 2,274 | 4,091 | 4,092 | 4,091 | 4,092 |

Each entry counts structural terminals out of 4,096. The same three methods were perfect on the 6,144 control terminals per buyer. On active, the frozen local, native and pooled programs retained their terminal scores at 32. The tenfold active fit matched ordinary native totals. Only Cascade groups 2 and 10 retained active posterior disagreement at either cap. Across all 80 active cases, the pooled decision's conditional mean was 99.94015% at 16, against a per-terminal bound of 99.94141%. At 32 the pooled choice reached the conditional bound of 99.95964%, despite missing four actual terminals. This observation has no gate authority.
