# Results: policy learning from score feedback on ServeLearnBench (`p3x_slb_policy_m1`)

Pre-registration: `p3x_slb_policy_PREREG.md`. banking_l1 window 0, 84 serving + 41 test tasks (16 Hidden, 25 Fully
Specified), ds-flash, no skills, one repetition. No infrastructure failures (0 non-ok rows).

| arm | Hidden (full/16) | Fully Specified (full/25) | serving mean | exec turns / test task | exec prompt tokens / test task | cost / test task | learning cost / serving task |
|---|---|---|---|---|---|---|---|
| R0 plain | 0.0 (0) | 88.0 (22) | - | 10.37 | 17,949 | $0.00064 | - |
| R1 notes | 0.0 (0) | 92.0 (23) | 0.702 | 9.22 | 20,666 | $0.00059 | $0.00017 |
| R2 | 0.0 (0) | 100.0 (25) | 0.726 | 7.15 | 13,284 | $0.00043 | $0.00209 |
| R2P = R2 + policy learning | 62.5 (10) | 100.0 (25) | 0.738 | 5.80 | 11,615 | $0.00037 | $0.00205 (policy call $0.000085) |

Paired on the test task, task bootstrap 95% CI (10,000 resamples), points:
- Hidden: R2P - R2 = +62.5 [+37.5, +87.5]; R2P - R1 = +62.5 [+37.5, +87.5] (n = 16).
- Fully Specified: R2P - R2 = 0.0 [0.0, 0.0]; R2P - R1 = +8.0 [0.0, +20.0] (n = 25).

Serving score by block of 12 (all tasks): R1 .83 .67 .75 .67 .50 .75 .75; R2 .83 .67 .83 .67 .67 .67 .75;
R2P .83 .67 .83 .75 .50 .75 .83. Hidden serving tasks at full score: R1 0/22, R2 0/22, R2P 3/22 (blocks 4, 6, 7).

## Verdict by the pre-registered rule
"Partial": R2P Hidden is 62.5, below the 85 target, and R2P - R2 has a CI lower bound above 0. The component makes
the new architecture learn part of the hidden policy where it learned none; it does not reach our older
integrations (v1 94.4 over three runs, v2 pilot 100). No Fully Specified cost.

## Where the six Hidden failures of R2P come from
- 4 card requests of one family: its rule was never induced in this run. The deciding field comes from a lookup the
  executor skipped in most serving episodes of that family, so the rows lacked it; one exploratory decision
  scored full, but a single-row rule over an incomplete row did not survive. (In development run 5 the same rule
  was induced and all 10 Hidden card tasks scored full.)
- 2 transfers: the counterparty had failed once only, below the two-failure evidence a region needs, so the
  request was sent to the written policy.

## Exploratory: window 1 (policy changes), R2P continued from the measured system (`p3x_slb_policy_w1`)
Hidden 16.7 (4/24), Fully Specified 100.0 (23/23); serving by block of 12: .92 .67 .67 .92 .83 .75 .67; Hidden
serving tasks at full score 14/32. One policy-change cut, one rule at version 2; 9 exploratory decisions (5 new,
3 of them full score). Re-testing window 0 on the same frozen snapshot in this run gave Hidden 50.0 (8/16) against
62.5 in the measured run: two tasks of executor variance at test time on an identical store.

## Limitations
One repetition; n = 16 Hidden tasks; the window-0 test set was seen in five development runs (Hidden 6.2, 18.8,
81.2 in the three complete ones), so the run-to-run spread of this component is large and 62.5 is one draw.
The notes baseline here is one call per task; the v1 notes baseline that scored 83.7 worked on blocks of 12.

Spend (ledger, run ids `p3x_slb_policy_*`): development 0.91, measured 0.60, window 1 0.31; total 1.82 USD.
